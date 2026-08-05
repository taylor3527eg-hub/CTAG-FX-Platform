# Copyright (c) 2026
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

import argparse
import json
import os
import sys
import yaml
from sentence_transformers import util


def _safe_load_preset_params(preset_path):
    """
    Preset YAMLs may contain Python/JAX object tags above `params:`.
    Only load the plain `params:` section safely.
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


def _first_float(value):
    if isinstance(value, list):
        if not value:
            return None
        value = value[0]
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _format_float(value):
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def _top_named_values(module_dict, candidate_keys, top_n=2):
    scored = []
    for key in candidate_keys:
        if key in module_dict:
            value = _first_float(module_dict[key])
            if value is not None:
                scored.append((key, value))
    scored.sort(key=lambda item: item[1], reverse=True)
    return ", ".join(f"{name}:{value:.2f}" for name, value in scored[:top_n])


def summarize_preset_params(preset_path):
    """
    Build a compact parameter summary so the reranker can reason about the
    preset's actual synth structure instead of relying on the title alone.
    """
    try:
        params = _safe_load_preset_params(preset_path)
    except Exception as e:
        return f"param_load_failed: {e}"

    sections = []

    keyboard = params.get("modules_keyboard", {})
    if keyboard:
        sections.append(
            "keyboard("
            f"pitch={_format_float(_first_float(keyboard.get('midi_f0')))}, "
            f"duration={_format_float(_first_float(keyboard.get('duration')))}"
            ")"
        )

    for module_name in ("modules_adsr_1", "modules_adsr_2"):
        module = params.get(module_name, {})
        if module:
            short_name = module_name.replace("modules_", "")
            sections.append(
                f"{short_name}("
                f"a={_format_float(_first_float(module.get('attack')))}, "
                f"d={_format_float(_first_float(module.get('decay')))}, "
                f"s={_format_float(_first_float(module.get('sustain')))}, "
                f"r={_format_float(_first_float(module.get('release')))}"
                ")"
            )

    for module_name in ("modules_lfo_1", "modules_lfo_2"):
        module = params.get(module_name, {})
        if module:
            short_name = module_name.replace("modules_", "")
            sections.append(
                f"{short_name}("
                f"freq={_format_float(_first_float(module.get('frequency')))}, "
                f"depth={_format_float(_first_float(module.get('mod_depth')))}, "
                f"shape={_top_named_values(module, ['sin', 'tri', 'saw', 'rsaw', 'sqr'], top_n=2) or 'n/a'}"
                ")"
            )

    for module_name in ("modules_vco_1", "modules_vco_2"):
        module = params.get(module_name, {})
        if module:
            short_name = module_name.replace("modules_", "")
            sections.append(
                f"{short_name}("
                f"tuning={_format_float(_first_float(module.get('tuning')))}, "
                f"shape={_format_float(_first_float(module.get('shape')))}, "
                f"depth={_format_float(_first_float(module.get('mod_depth')))}"
                ")"
            )

    mixer = params.get("modules_mixer", {})
    if mixer and "level" in mixer and isinstance(mixer["level"], list) and mixer["level"]:
        levels = mixer["level"][0]
        if isinstance(levels, list):
            compact_levels = "/".join(f"{float(v):.2f}" for v in levels[:3])
            sections.append(f"mixer(levels={compact_levels})")

    mod_matrix = params.get("modules_mod_matrix", {})
    if mod_matrix and "mod" in mod_matrix and isinstance(mod_matrix["mod"], list) and mod_matrix["mod"]:
        mod_values = []
        first_block = mod_matrix["mod"][0]
        if isinstance(first_block, list):
            for row in first_block:
                if isinstance(row, list):
                    mod_values.extend(float(v) for v in row if isinstance(v, (int, float)))
        if mod_values:
            mod_values.sort(reverse=True)
            sections.append(
                "mod_matrix(top="
                + "/".join(f"{value:.2f}" for value in mod_values[:3])
                + ")"
            )

    return " | ".join(sections[:8]) if sections else "no_param_summary"


def rank_preset_candidates(user_input, queries, candidates, k, client, rag_model):
    """
    Re-rank title-based retrieval candidates using actual parameter summaries.
    If the LLM call fails, fall back to an embedding score on title+summary text.
    """
    if not candidates:
        return []
    k = min(k, len(candidates))

    combined_query = " | ".join([user_input] + list(queries))
    for candidate in candidates:
        candidate["param_summary"] = summarize_preset_params(candidate["path"])

    candidate_texts = [
        f"{candidate['title']} | {candidate['param_summary']}"
        for candidate in candidates
    ]
    query_embedding = rag_model.encode(combined_query, convert_to_tensor=True)
    candidate_embeddings = rag_model.encode(candidate_texts, convert_to_tensor=True)
    fallback_scores = util.cos_sim(query_embedding, candidate_embeddings)[0]

    for idx, candidate in enumerate(candidates):
        candidate["fallback_score"] = (
            0.65 * candidate["retrieval_score"] + 0.35 * float(fallback_scores[idx])
        )

    try:
        prompt_lines = []
        for idx, candidate in enumerate(candidates, start=1):
            prompt_lines.append(
                f"{idx}. title: {candidate['title']}\n"
                f"   retrieval_score: {candidate['retrieval_score']:.4f}\n"
                f"   param_summary: {candidate['param_summary']}"
            )

        system_prompt = """
        You are validating synth preset candidates for initializing an evolutionary search.
        Judge both semantic title fit and whether the parameter summary plausibly supports the requested sound.
        Prefer presets whose title and parameters agree.
        Penalize presets whose title sounds relevant but whose parameters suggest a different sound.

        Return strict JSON only in this format:
        {"selected_indices":[1,2,3,4]}

        Rules:
        - selected_indices must contain exactly K distinct integers.
        - Order them best to worst.
        - If several candidates seem similar, prefer the one with stronger parameter plausibility.
        """

        response = client.chat.completions.create(
            model="gpt-4o",
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Target sound: {user_input}\n"
                        f"Retrieval queries: {json.dumps(queries, ensure_ascii=False)}\n"
                        f"K: {k}\n\n"
                        "Candidates:\n"
                        + "\n\n".join(prompt_lines)
                    ),
                },
            ],
        )

        content = response.choices[0].message.content.strip()
        json_start = content.find("{")
        json_end = content.rfind("}")
        if json_start == -1 or json_end == -1 or json_end < json_start:
            raise ValueError("LLM reranker did not return a JSON object.")

        parsed = json.loads(content[json_start:json_end + 1])
        selected_indices = parsed.get("selected_indices", [])
        if not isinstance(selected_indices, list):
            raise ValueError("selected_indices is not a list.")

        chosen = []
        seen = set()
        for raw_idx in selected_indices:
            idx = int(raw_idx) - 1
            if 0 <= idx < len(candidates) and idx not in seen:
                chosen.append(candidates[idx])
                seen.add(idx)
            if len(chosen) == k:
                break

        if len(chosen) == k:
            return chosen
        raise ValueError("LLM reranker returned too few valid candidates.")

    except Exception as e:
        print(f"⚠️ Preset rerank fallback: {e}")
        ranked = sorted(candidates, key=lambda item: item["fallback_score"], reverse=True)
        return ranked[:k]


def _build_cli_parser():
    parser = argparse.ArgumentParser(description="Rank preset candidates.")
    parser.add_argument("--request", required=True, help="JSON request file path.")
    parser.add_argument("--response", required=True, help="JSON response file path.")
    return parser


def _recursive_array_convert(data, jnp):
    converted = {}
    for key, value in data.items():
        if isinstance(value, dict):
            converted[key] = _recursive_array_convert(value, jnp)
        else:
            wrapped = value if isinstance(value, list) else [value]
            converted[key] = jnp.asarray(wrapped, dtype=jnp.float32)
    return converted


def score_preset_candidates_with_clap(scoring_prompt, candidates, device="cpu"):
    if str(device).lower() == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["JAX_PLATFORM_NAME"] = "cpu"
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    import numpy as np
    import torch
    import jax
    import flax
    from jax import numpy as jnp
    from flax.core.frozen_dict import freeze
    from synthax.config import SynthConfig
    from synthax.synth import Voice
    from embedding import CLAPModel

    if str(device).lower() == "cpu":
        jax.config.update("jax_platform_name", "cpu")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(base_dir, "checkpoints", "630k-audioset-best.pt")
    sample_rate = 48000

    model = CLAPModel(
        ckpt_path=ckpt_path,
        enable_fusion=False,
        amodel="HTSAT-tiny",
        tmodel="roberta",
        device=device,
    )
    synth_config = SynthConfig(
        batch_size=1,
        sample_rate=sample_rate,
        buffer_size_seconds=2,
        control_rate=480,
        eps=1e-6,
    )
    synth = Voice(config=synth_config)
    synth_apply = jax.jit(synth.apply)
    base_render_params = synth.init(jax.random.PRNGKey(0))

    prompt_batch = [scoring_prompt]
    if len(prompt_batch) == 1:
        prompt_batch = prompt_batch + ["dummy string for clap bug"]
    text_embedding = model.embed_text(prompt_batch).detach()[:1]

    scored = []
    failed = []
    rendered_audios = []
    rendered_candidates = []

    for candidate in candidates:
        try:
            params = _safe_load_preset_params(candidate["path"])
            preset_params = freeze({"params": _recursive_array_convert(params, jnp)})
            flat_base = flax.traverse_util.flatten_dict(base_render_params)
            flat_preset = flax.traverse_util.flatten_dict(preset_params)
            merged_flat = {
                key: flat_preset.get(key, value)
                for key, value in flat_base.items()
            }
            render_params = flax.traverse_util.unflatten_dict(merged_flat)
            audio = synth_apply(render_params)
            audio_np = np.asarray(audio, dtype=np.float32).reshape(-1)
            if audio_np.size == 0:
                raise ValueError("Rendered audio is empty.")

            rendered_audios.append(audio_np)
            rendered_candidates.append(candidate)
        except Exception as e:
            failed.append({
                "path": candidate.get("path", ""),
                "title": candidate.get("title", ""),
                "error": f"{type(e).__name__}: {e}",
            })

    score_batch_size = 10
    for start in range(0, len(rendered_audios), score_batch_size):
        batch_audios = rendered_audios[start:start + score_batch_size]
        batch_candidates = rendered_candidates[start:start + score_batch_size]
        audio_batch = torch.from_numpy(np.stack(batch_audios)).to(model.device)
        audio_embeddings = model.embed_audio(audio_batch, sample_rate).detach()
        similarities = (audio_embeddings @ text_embedding.T).squeeze(-1).cpu().tolist()

        for candidate, score in zip(batch_candidates, similarities):
            enriched = dict(candidate)
            enriched["clap_score"] = float(score)
            scored.append(enriched)

    scored.sort(key=lambda item: item["clap_score"], reverse=True)
    return scored, failed


def main():
    parser = _build_cli_parser()
    args = parser.parse_args()

    with open(args.request, "r", encoding="utf-8") as f:
        payload = json.load(f)

    scoring_prompt = payload["scoring_prompt"]
    candidates = payload["candidates"]
    k = int(payload["k"])
    device = payload.get("device", "cpu")

    if (
        str(device).lower() == "cpu"
        and os.environ.get("AR_PRESET_SCORER_CPU_READY") != "1"
    ):
        env = os.environ.copy()
        env["JAX_PLATFORMS"] = "cpu"
        env["JAX_PLATFORM_NAME"] = "cpu"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["AR_PRESET_SCORER_CPU_READY"] = "1"
        os.execve(
            sys.executable,
            [sys.executable, __file__, "--request", args.request, "--response", args.response],
            env,
        )

    ranked, failed = score_preset_candidates_with_clap(
        scoring_prompt=scoring_prompt,
        candidates=candidates,
        device=device,
    )

    response = {
        "ranked": ranked[:k],
        "failed": failed,
    }
    with open(args.response, "w", encoding="utf-8") as f:
        json.dump(response, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
