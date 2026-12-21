# Creative Text-to-Audio Generation via Synthesizer Programming (CTAG)

<a href="https://github.com/PapayaResearch/ctag/blob/main/media/logo.png"><img src="https://github.com/PapayaResearch/ctag/blob/main/media/logo.png?raw=true" width="200" align="right" /></a>

![Python version](https://img.shields.io/badge/python-3.11.14-blue)
![Package version](https://img.shields.io/badge/version-0.1.0-green)
![GitHub license](https://img.shields.io/github/license/PapayaResearch/ctag)
[![Website](https://img.shields.io/badge/website-CTAG-red)](https://ctag.media.mit.edu/)

Code for the **ICML 2024** paper **[Creative Text-to-Audio Generation via Synthesizer Programming](https://arxiv.org/abs/2406.00294)**. CTAG is a method for generating sounds from text prompts by using a virtual modular synthesizer. CTAG depends on [SynthAX](https://github.com/PapayaResearch/synthax), a fast modular synthesizer in JAX.

You can hear many examples on the [website](https://ctag.media.mit.edu/). The code to obtain the results from the paper will be found in a different [repository](https://github.com/PapayaResearch/ctag-experiments) (coming soon).

## Installation

This A&R-CTAG checkout uses Python 3.11.14 and pinned packages for Ubuntu 24.04 on Linux x86_64. The setup follows the original CTAG flow of creating a Conda environment, installing Python packages, and downloading a CLAP checkpoint. [Original CTAG installation](https://github.com/PapayaResearch/ctag#installation)

### 1. Create the Conda environment

Use Conda and `wget` from a terminal with access to PyPI and Hugging Face. Run the commands from the project root. Each install command targets `ar_ctag_repro` explicitly.

```bash
conda create -n ar_ctag_repro --override-channels -c defaults python=3.11.14 pip=26.0.1
conda run --no-capture-output -n ar_ctag_repro python -m pip install -r requirements.txt
```

The base installation runs the synthesis engine on CPU. It pins JAX `0.4.23`, the PyTorch `2.0.0` wheel and its CUDA 11.7 libraries, and the A&R retrieval packages. PyPI emits a yanked-release warning for the tested `flax==0.7.1` pin. [Base requirements](requirements.txt)

### 2. Add JAX CUDA 12 support (NVIDIA GPU only)

For GPU runs, first check that `nvidia-smi` lists your GPU. Then install the JAX CUDA 12 plugin and NVIDIA libraries into the same environment. [CUDA 12 requirements](requirements-cuda12.txt)

```bash
conda run --no-capture-output -n ar_ctag_repro python -m pip install -r requirements-cuda12.txt
```

Keep this installation order. The CUDA 11 and CUDA 12 wheels share cuDNN file paths, and the final install supplies cuDNN `8.9.7.29`. The `jax[cuda12]` extra has different cuBLAS requirements from these pins. [JAX 0.4.23 package metadata](https://github.com/jax-ml/jax/blob/jax-v0.4.23/setup.py#L137)

### 3. Apply the Python 3.11 patches

Run this step for both CPU and GPU installations. The patch script fixes the dataclass defaults in SynthAX and Hydra Ax Sweeper. You can rerun it after reinstalling either package.

```bash
conda run --no-capture-output -n ar_ctag_repro python python_patch_ar_ctag.py
conda run --no-capture-output -n ar_ctag_repro python -m pip check
```

### 4. Download the default CLAP checkpoint

The default `clap/audioset-best` configuration needs `630k-audioset-best.pt` (1.86 GB). `wget --continue` can resume an interrupted download. The SHA-256 check uses the checksum published with the checkpoint. [Default model configuration](ctag/conf/model/clap/audioset-best.yaml) · [LAION-CLAP checkpoint](https://huggingface.co/lukewys/laion_clap/blob/main/630k-audioset-best.pt)

```bash
mkdir -p ctag/checkpoints
wget --continue --directory-prefix=ctag/checkpoints \
  https://huggingface.co/lukewys/laion_clap/resolve/main/630k-audioset-best.pt
sha256sum --check <<'EOF'
8053c9775516af2f4902e1e8281e356cc1bf7a85e8b761908170767b77c3f037  ctag/checkpoints/630k-audioset-best.pt
EOF
```

The first synthesis run downloads `roberta-base` from Hugging Face if it is missing from the local model cache. The other CLAP model configurations use the downloads listed in [checkpoints.txt](checkpoints.txt).

## Verify the installation

Activate the new environment and run a one-iteration synthesis on CPU.

```bash
conda activate ar_ctag_repro
cd ctag
JAX_PLATFORMS=cpu python text2synth.py system.device=cpu \
  general.popsize=10 general.iter=1 'general.prompts="short synth pluck"'
```

For NVIDIA GPU runs, use this command from `ctag/` after installing the CUDA 12 requirements.

```bash
JAX_PLATFORMS=cuda,cpu python text2synth.py system.device=cuda \
  general.popsize=10 general.iter=1 'general.prompts="short synth pluck"'
```

Look for a `.wav` and its preset `.yaml` under `ctag/experiments/`. Use `general.prompts` for the sound description and `general.iter` for the number of optimization iterations.

## Run CTAG-FX Platform

From the repository root, copy the [environment template](ctag/.env.example) and set `OPENAI_API_KEY` in `ctag/.env`. You can also export the key in your shell.

```bash
cp -n ctag/.env.example ctag/.env
```

For FX rendering, place your dry input audio at `ctag/ctag_fx/input.wav`. Character-Reinterpretation, Transitional-Character, and A&R-CTAG Output Only use the NVIDIA GPU setup above. A&R-CTAG Output Only saves the synthesized sound and preset.

Start the platform from the repository root.

```bash
conda activate ar_ctag_repro
cd ctag
python ctagfx_platform.py
```

### Run A&R-CTAG directly

The standalone A&R entry point uses CUDA. A&R-CTAG downloads `all-MiniLM-L6-v2` on first use when the model is missing from the cache. From `ctag/`, with the GPU setup complete, run the entry point.

```bash
python AR_ctag.py
```

Add `--run-ctag-fx` to also render the generated preset through CTAG-FX.

Keep `huggingface-hub==0.19.4` with `sentence-transformers==2.2.2`. This Sentence Transformers version imports `cached_download`, which Hugging Face Hub removed in `0.26.0`. [Hugging Face Hub 0.26.0 release notes](https://github.com/huggingface/huggingface_hub/releases/tag/v0.26.0)

## Configuration
We use [Hydra](https://hydra.cc/) to configure `ctag`. The configuration can be found in `ctag/conf/config.yaml`, with specific sub-configs in sub-directories of `ctag/conf/`.

The configs define all the parameters (e.g. strategy algorithm, synthesizer, iterations, prompts). By default, these are the ones used for the paper. You can choose the `model` according to the downloaded CLAP `checkpoints`, an `evosax` strategy available in the configuration, a `synth` architecture and a `synthconfig`. This is also where you choose the `prompts`, the `duration` of the sounds, the number of `iterations`, the `popsize` (population size), the number of independent runs per prompt `n_runs` (not to confuse with the iterations), and the initial random `seed`.

### Hyperparameters

The requirements already pin `ax-platform==0.2.8`. To run a hyperparameter sweep, use the Hydra multirun flag from `ctag/`.

```bash
python text2synth.py --multirun
```

## Acknowledgements & Citing

If you use `ctag` in your research, please cite the following paper:
```bibtex
@inproceedings{cherep2024creative,
  title={Creative Text-to-Audio Generation via Synthesizer Programming},
  author={Cherep, Manuel and Singh, Nikhil and Shand, Jessica},
  booktitle={Forty-first International Conference on Machine Learning},
  year={2024}
}
```

For the synthesizer component itself, please cite [SynthAX](https://github.com/PapayaResearch/synthax):
```bibtex
@conference{cherep2023synthax,
  title = {SynthAX: A Fast Modular Synthesizer in JAX},
  author = {Cherep*, Manuel and Singh*, Nikhil},
  booktitle = {Audio Engineering Society Convention 155},
  month = {May},
  year = {2023},
  url = {http://www.aes.org/e-lib/browse.cfm?elib=22261}
}
```

We acknowledge partial financial support by Fulbright Spain. We also acknowledge the MIT SuperCloud and Lincoln Laboratory Supercomputing Center for providing HPC resources that have contributed to the research results reported within these papers.
