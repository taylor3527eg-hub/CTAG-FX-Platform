# Copyright (c) 2024
# Manuel Cherep <mcherep@mit.edu>
# Nikhil Singh <nsingh1@mit.edu>

# Modifications Copyright (c) 2026
# Jo Geonung <taylor3527eg@gmail.com>


# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
import yaml
import random
# ==========================================
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
# ==========================================
import fcntl
from utils.softfilelock import MySoftFileLock
fcntl.flock = MySoftFileLock
import numpy as np
import pandas as pd
import torch
import jax
import flax
import evosax
import hydra
import soundfile
import synthax
import logger
import hashlib
from datetime import datetime
from tqdm.auto import tqdm
from jax import numpy as jnp
from torch.utils.tensorboard import SummaryWriter
from omegaconf import OmegaConf
from hydra.utils import instantiate
from synthax.synth import BaseSynth
from embedding import BaseModel
from config import Config
from utils.random import PRNGKey
from utils.hparam import get_hparamdict
from utils.misc import load_prompts, print_config


config_store = hydra.core.config_store.ConfigStore.instance()
config_store.store(name="base_config", node=Config)


def _safe_load_preset_params(preset_path: str) -> dict:
    """
    CTAG preset YAMLs often contain Python/JAX object tags above `params:`.
    We only need the plain `params:` block, so load just that section safely.
    """
    with open(preset_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    start = text.find("\nparams:")
    if start == -1:
        start = text.find("params:")
    if start == -1:
        raise ValueError(f"Cannot find 'params:' block in preset: {preset_path}")

    data = yaml.safe_load(text[start:])
    if not isinstance(data, dict) or "params" not in data:
        raise ValueError(f"Preset YAML does not contain a valid 'params' mapping: {preset_path}")

    return data["params"]


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: Config) -> None:
    OmegaConf.resolve(cfg)
    cfg_yaml = OmegaConf.to_yaml(cfg)
    #print_config(cfg)

    ##############################################
    # Seeding
    ##############################################
    PRNG_key = PRNGKey(cfg.system.seed)

    ##############################################
    # Load model
    ##############################################
    try:
        model = instantiate(cfg.model.model)
    except Exception as e:
        oom_error_type = getattr(torch, "OutOfMemoryError", None)
        oom_like = (oom_error_type is not None and isinstance(e, oom_error_type)) or (
            "out of memory" in str(e).lower()
        )
        requested_device = str(getattr(cfg.system, "device", "")).lower()
        if oom_like and requested_device == "cuda":
            print("⚠️ CLAP model CUDA OOM. Falling back to CPU for embedding.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model = instantiate(cfg.model.model, device="cpu")
        else:
            raise

    ##############################################
    # Initialize synthesizer, JIT once
    ##############################################
    synth = instantiate(cfg.synth.synth)
    batch_size = cfg.synth.synth.config.batch_size
    cfg.synth.synth.config.update({"batch_size": 1})
    test_synth = instantiate(cfg.synth.synth)
    synth_apply = jax.jit(synth.apply)
    test_synth_apply = jax.jit(test_synth.apply)

    # Get initial parameters to initialize algorithm
    # If +init_presets='path' is provided via command line, execute genetic injection
    use_injected_init = "init_presets" in cfg and cfg.init_presets is not None
    if use_injected_init:
        print(f"\n🧬 [A&R-CTAG] Injecting Genetic Diversity...")
        # Split paths separated by '|'
        preset_paths = cfg.init_presets.split('|')
        print(f"   -> Mixed genes: {len(preset_paths)} presets")

        rag_ratio = 0.50
        rag_count = int(batch_size * rag_ratio)
        random_count = batch_size - rag_count
        print(
            f"   -> Population mix: "
            f"{rag_count} RAG / {random_count} random"
        )

        # Preload all selected presets in advance
        loaded_presets_data = []
        for path in preset_paths:
            loaded_presets_data.append(_safe_load_preset_params(path))
        # Helper for converting to JAX arrays (same logic as before)
        from flax.core.frozen_dict import freeze
        def recursive_array_convert(d):
            new_d = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    new_d[k] = recursive_array_convert(v)
                else:
                    # If a value is scalar, wrap it as 1D; if list, keep as-is and convert
                    val = v if isinstance(v, list) else [v]
                    new_d[k] = jnp.asarray(val, dtype=jnp.float32)
            return new_d

        # 1. Initialize full population randomly first
        params = synth.init(PRNG_key.split())
        
        # 2. Flax parameters are immutable (Frozen), so direct modification is cumbersome.
        #    Therefore, convert each single-batch preset into a Flax object first.
        frozen_presets = []
        for p_data in loaded_presets_data:
             frozen_presets.append(freeze(recursive_array_convert(p_data)))
             
        # 3. Parameter merging
        #    - First block: exact RAG preset seeds
        #    - Second block: pure random seeds for exploration
        
        flat_random = flax.traverse_util.flatten_dict(params)
        flat_presets = [flax.traverse_util.flatten_dict(fp) for fp in frozen_presets]
        
        new_flat_params = {}
        for key, val in flat_random.items():
            # val shape is (batch_size, ...)
            mixed_values = []
            
            for i in range(batch_size):
                if i < rag_count:
                    preset_idx = i % len(flat_presets)
                    if key in flat_presets[preset_idx]:
                        origin_val = flat_presets[preset_idx][key][0]
                    else:
                        origin_val = val[i]
                else:
                    origin_val = val[i]
                    
                mixed_values.append(origin_val)
            
            # Convert the list back to a JAX array with shape (100, ...)
            new_flat_params[key] = jnp.stack(mixed_values)
            
        # Reconstruct the original parameter structure
        params = flax.traverse_util.unflatten_dict(new_flat_params)
        print("✅ Genetic Diversity Injection Successful!\n")

    else:
        print("\n🎲 [A&R-CTAG] No preset provided. Starting from Random Noise.\n")
        params = synth.init(PRNG_key.split())


    fparams_dict = flax.traverse_util.flatten_dict(params)
    initial_fparams_array = jnp.concatenate(
        [x.reshape(batch_size, -1) for x in fparams_dict.values()],
        axis=1
    )
    init_paramsdict = test_synth.init(PRNG_key.split())
    finit_paramsdict = flax.traverse_util.flatten_dict(init_paramsdict)
    init_params = flax.traverse_util.unflatten_dict(dict(zip(
        finit_paramsdict.keys(),
        [x.squeeze() for x in finit_paramsdict.values()]
    )))

    reshaper = evosax.ParameterReshaper(init_params)
    reshape = jax.jit(reshaper.reshape)

    ##############################################
    # Load prompts
    ##############################################
    #prompts = load_prompts(cfg.general.prompts)
    raw_prompts = cfg.general.prompts
    if isinstance(raw_prompts, str):
        prompts = [raw_prompts] # Force into list format, e.g., ['guitar sound']
    else:
        prompts = raw_prompts
    ##############################################
    # Calculate text embeddings once
    ##############################################
    # [CLAP bug workaround] If only one prompt is provided, pad to two prompts temporarily
    if len(prompts) == 1:
        # Append a dummy prompt to make it length 2
        dummy_prompts = prompts + ["dummy string for clap bug"]
        # Compute embeddings with two prompts (avoids the error)
        full_embeddings = model.embed_text(dummy_prompts)
        # After computation, slice away the dummy entry and keep the real embedding
        text_embeddings = full_embeddings[:1]
    else:
        # If there are already 2+ prompts, process normally
        text_embeddings = model.embed_text(prompts)
    ##############################################
    # Iterate over prompts
    ##############################################
    current_datetime = datetime.now().strftime("%a-%b-%d-%Y_%I-%M%p")

    pbar = tqdm(prompts)
    best_fitnesses = []
    for i, prompt in enumerate(pbar):

        safe_name = prompt
        if len(safe_name) > 50:
            # If longer than 50 chars, truncate and append a hash (avoid collisions)
            short_hash = hashlib.md5(safe_name.encode()).hexdigest()[:6]
            safe_name = safe_name[:50].strip() + "_" + short_hash
        
        # Remove spaces and special characters
        safe_name = safe_name.replace(" ", "_").replace("/", "_").replace("'", "").replace('"', "").replace(",", "")
        
        pbar.set_postfix({"prompt": prompt[:20] + "..."}) # Keep on-screen display short

        pbar_runs = tqdm(range(cfg.experiment.n_runs), leave=False)
        for run in pbar_runs:
            pbar_runs.set_postfix({"run": run})

            ##############################################
            # Reinitialize synth per run
            ##############################################
            if use_injected_init:
                fparams_array = initial_fparams_array
            else:
                params = synth.init(PRNG_key.split())
                fparams_dict = flax.traverse_util.flatten_dict(params)
                fparams_array = jnp.concatenate(
                    [x.reshape(batch_size, -1) for x in fparams_dict.values()],
                    axis=1
                )

            ##############################################
            # Create the logs and results directories
            ##############################################
            base_dir = os.path.join(
                cfg.strategy.name,
                safe_name,
                cfg.model.name,
                cfg.synthconfig.name,
                cfg.synth.name,
                "run-%d_%s" % (run, current_datetime)
            )

            log_dir = os.path.join(cfg.logging.log_dir, base_dir)
            results_dir = os.path.join(cfg.logging.results_dir, base_dir)
            experiment_dir = os.path.join(
                cfg.experiment.experiment_dir,
                current_datetime,
                safe_name 
            )

            os.makedirs(log_dir, exist_ok=True)
            os.makedirs(results_dir, exist_ok=True)
            os.makedirs(experiment_dir, exist_ok=True)

            with open(os.path.join(results_dir, "cfg.yaml"), "w") as outfile:
                outfile.write(cfg_yaml)

            writer = SummaryWriter(log_dir) if cfg.logging.use_tensorboard else None

            ##############################################
            # Run optimization
            ##############################################

            # Initialize strategy
            strategy = instantiate(
                cfg.strategy.algorithm,
                popsize=cfg.general.popsize,
                num_dims=reshaper.total_params
            )

            es_params = strategy.default_params
            es_params = es_params.replace(**dict(cfg.strategy.evoparams.items()))
            state = strategy.initialize(
                PRNG_key.split(),
                es_params,
                fparams_array
            )

            history = []

            # Optimization loop
            pbar_inner = tqdm(range(cfg.general.iter), leave=False)
            for t in pbar_inner:
                ##############################################
                # Generate batch of parameters
                ##############################################
                synth_params_array, state = strategy.ask(PRNG_key.split(), state, es_params)

                ##############################################
                # Synthesize sound and evaluate the similarity
                ##############################################
                synth_params_reshape = reshape(synth_params_array)

                fitness = evaluate(
                    synth_params_reshape,
                    synth_apply=synth_apply,
                    synth=synth,
                    prompt=text_embeddings[i],
                    model=model
                )
                # Make sure CLAP score is in [0, 1] since it gets out of bounds sometimes
                fitness = jnp.where((fitness < -1) | (fitness > 0), 0, fitness)

                state = strategy.tell(synth_params_array, fitness, state, es_params)

                # Save best fitness for logs and history
                best_fitness = float(state.best_fitness)
                pbar_inner.set_postfix({"fitness": best_fitness})
                history.append({"best": best_fitness})

                if cfg.logging.verbose:
                    logger.verbose(
                        t,
                        cfg.general.iter,
                        best_fitness
                    )

                ##############################################
                # Produce audio for best parameters
                ##############################################
                best_member_params = reshape(
                    jnp.expand_dims(
                        state.best_member,
                        axis=0
                    )
                )
                audio_best = test_synth_apply(best_member_params)

                ##############################################
                # Log audio and synthesis parameters
                ##############################################
                if cfg.logging.write_audio and (t % cfg.logging.logevery == 0):
                    logger.log(
                        test_synth,
                        best_member_params,
                        audio_best,
                        results_dir,
                        t,
                        kind="best",
                        samplerate=int(synth.sample_rate)
                    )

                ##############################################
                # Log scalars and audio TensorBoard
                ##############################################
                if cfg.logging.use_tensorboard and (t % cfg.logging.logevery == 0):
                    if cfg.logging.write_audio:
                        writer.add_audio(
                            "audio/best",
                            np.asarray(audio_best.squeeze()),
                            global_step=t,
                            sample_rate=int(synth.sample_rate),
                        )

            hparamdict = get_hparamdict(
                cfg,
                prompt=prompt,
                **es_params.__dict__
            )

            if cfg.logging.use_tensorboard:
                writer.add_hparams(hparamdict, {"hparam/fitness": best_fitness})
                writer.flush()

            ##############################################
            # Write audio for experiment
            ##############################################
            audio_outpath = os.path.join(
                experiment_dir,
                "%s_%.3d_%.4f.wav" % (safe_name, run, best_fitness)
            )

            params_outpath = os.path.join(
                experiment_dir,
                "%s_%.3d_%.4f" % (safe_name, run, best_fitness)
            )

            for k, v in state.__dict__.items():
                v = np.asarray(v)
                if isinstance(v, (type(jax.typing.ArrayLike), str)) and v.ndim == 0:
                    writer.add_scalar(k, v, global_step=t)
                elif cfg.logging.log_embeddings:
                    writer.add_embedding(np.atleast_2d(v), tag=k, global_step=t)

            soundfile.write(
                audio_outpath,
                np.asarray(audio_best.squeeze()),
                int(synth.sample_rate),
                subtype="PCM_24",
            )

            synthax.io.write_synthspec(
                params_outpath,
                test_synth,
                best_member_params
            )

            best_fitnesses.append(best_fitness)

        ##############################################
        # Write history to csv
        ##############################################
        pd.DataFrame(history).to_csv(os.path.join(results_dir, "history.csv"), index=False)

    return sum(best_fitnesses)/len(best_fitnesses)



@torch.inference_mode()
def evaluate(
        synth_params: flax.core.frozen_dict.FrozenDict,
        synth_apply: flax.linen.apply,
        synth: BaseSynth,
        prompt: torch.Tensor,
        model: BaseModel
):
    """Synthesize sound from text and calculate the similarity with the prompt.

    Args:
        synth_params (flax.core.frozen_dict.FrozenDict): Synthesizer parameters.
        synth_apply (flax.linen.apply): The (potentially JIT compiled) synthesis function.
        synth (BaseSynth): Synthesizer (subclass of AbstractSynth).
        prompt (torch.Tensor): Prompt (as embedding vector).
        model (BaseModel): Model to embed audio (currently should be CLAPModule or ImageBindModel).
    """
    # Generate audio for each
    audios = synth_apply(synth_params)
    audios_torch = torch.from_numpy(np.asarray(audios)).to(model.device)

    # Calculate all audio embeddings
    prompt = torch.atleast_2d(prompt)
    audios = torch.atleast_2d(audios_torch)

    audio_embeddings = model.embed_audio(audios, int(synth.sample_rate))

    # Calculate the similarity with the prompt
    similarity = audio_embeddings @ prompt.T
    similarity_jax = jnp.asarray(similarity.cpu())

    # Return the similarity score, as evosax minimizes the loss function
    return -similarity_jax.squeeze()

if __name__ == "__main__":
    main()
