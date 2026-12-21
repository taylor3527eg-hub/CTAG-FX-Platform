# CTAG-FX usage

After [setting up and starting CTAG-FX](README.md#run-ctag-fx-platform), describe the sound you want in the terminal. For a quick first FX run, try `Warm low-gain overdrive with a clear pick attack` and select `2`.

## Choose a mode

| Menu | Mode | Result |
| --- | --- | --- |
| `1` or Enter | Auto | Chooses among modes `2`, `3`, and `4` based on the description. |
| `2` | Prompt-Consistent FX | Generates a YAML effects preset directly from the prompt and renders it on `input.wav`. |
| `3` | Character-Reinterpretation FX | Ranks dataset presets with CLAP, synthesizes a preview, and renders the approved preset on `input.wav`. |
| `4` | Transitional-Character FX | Blends the YAML parameters from modes `2` and `3`, then renders the blended preset on `input.wav`. |
| `5` | A&R-CTAG Output Only | Saves the synthesized WAV and its preset YAML. This mode can run without `input.wav`. |

Auto can prioritize explicit effect words such as `overdrive` or `fuzz`. Select `4` directly when you want a blend.

## Set up synthesis in modes 3, 4, and 5

1. **Gene mix count** defaults to `4` dataset presets. Enter `0` to start from randomly initialized synthesizer parameters.
2. **Prompt mode** appears after the AI interpretation is printed. Choose `1` to score and synthesize with your original text or `2` to use the displayed AI-optimized text.
3. **Iterations** defaults to `100` with preset mixing and `300` when the mix count is `0`. Try `10` iterations for a quick first pass.
4. **Transitional alpha** appears in mode `4`. It sets the weight of the Character-Reinterpretation parameters. At `0` the blend takes its parameters from Prompt-Consistent, while at `1` it takes them from Character-Reinterpretation. The default `0.35` gives those sources 65% and 35% weight, respectively.

### Listen to the Character-Reinterpretation preview

Mode `3` plays the synthesized WAV before applying its preset to your dry input. **The first playback can miss the beginning while the audio output starts up. Press `p` to listen to the same preview again before deciding whether to accept it.**

| Key | Action |
| --- | --- |
| Enter | Accept the preview and render the preset on `input.wav`. |
| `p` | Replay the current preview from the beginning. |
| `r` | Generate another preview with the current settings. |
| `s` | Change the synthesis settings and generate a new preview. |
| `q` | End the run before FX rendering. |

When automatic playback is unavailable, open the WAV at the path printed next to `[Preview] listen to:`.

## Find and reuse results

`[RUN] saved to:` shows the directory for that run under `ctag/runs/`. Its folder name is the run ID, such as `20261221_154550_a1b2c3`.

- **FX modes** save `audio/output.wav` and `yaml/final_injected.yaml` in that directory.
- **A&R-CTAG Output Only** saves `audio/character_reinterpretation_output.wav` and `yaml/character_reinterpretation_source.yaml`.
- **Transitional-Character FX** also saves `yaml/prompt_consistent_source.yaml` and `yaml/character_reinterpretation_source.yaml`.
- **Run details** are in `manifest.json`. If FX rendering stops before writing a WAV, check `logs/console.log`.

To apply a saved FX preset to another input, run this from `ctag/` with your own run ID and input path. The renderer writes a mono 48 kHz WAV to `ctag_fx/outputs/output.wav`.

```bash
run_id=20261221_154550_a1b2c3
python ctag_fx/ctag_fx.py \
  --yaml "runs/$run_id/yaml/final_injected.yaml" \
  --wav /absolute/path/to/dry-input.wav
```

### Compare blend weights

After a mode `4` run, use its two saved source presets to generate variants. From `ctag/`, replace the example run ID and run the sweep.

```bash
run_id=20261221_154550_a1b2c3
(cd "runs/$run_id/yaml" && python ../../../ctag_fx/alpha_sweep/alpha_sweep_replay.py)
```

The script writes `0.25`, `0.50`, and `0.75` presets under that run's `yaml/alpha_sweep_yaml/`. Pass one of those YAML paths to the renderer to hear it on the same input.

## Run A&R-CTAG directly

The standalone A&R entry point uses CUDA. A&R-CTAG downloads `all-MiniLM-L6-v2` on first use when the model is missing from the cache. From `ctag/`, with the GPU setup complete, run the entry point.

```bash
python AR_ctag.py
```

Add `--run-ctag-fx` to also render the generated preset through CTAG-FX.
