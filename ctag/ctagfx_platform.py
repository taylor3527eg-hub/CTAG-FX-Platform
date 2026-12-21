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

# ctagfx_platform.py
# Unified platform: Intent Router -> (A&R-CTAG -> YAML) OR (LLM -> YAML) -> CTAG-FX
#
# Drop this next to AR_ctag.py / text2synth.py, and ensure ./ctag_fx has:
#   - ctag_fx.py
#   - TonexDI_RAW.wav (or change INPUT_WAV in ctag_fx.py)
#
# Usage examples:
#   python ctagfx_platform.py --prompt "Dreamy yet vintage fuzz" --mode auto
#   python ctagfx_platform.py --prompt "toneX DI exactly like mesa recto" --mode prompt_consistent
#   python ctagfx_platform.py --prompt "Super-experimental, bizarre spectra" --mode character_reinterpretation --mix 4 --iter 120
#
from __future__ import annotations

import os
import re
import json
import yaml
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional

# ------------------------------------------------------------
# Run logging (minimal)
# - Creates runs/<timestamp_hash>/ with manifest.json, prompts/, yaml/, audio/, logs/
# - Captures CTAG_DIAG=1 output from CTAG-FX and writes diag_summary.json
# - Stores repro commands (render + character reinterpretation cmd)
# - Does NOT copy input WAV; stores input path only
# - Does NOT store AR_ctag system prompt; may store AI engine prompt (final prompt) if used
# ------------------------------------------------------------
import time
import hashlib
from pathlib import Path

def _make_run_dir(base: str, user_prompt: str) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    h = hashlib.sha1(user_prompt.encode("utf-8")).hexdigest()[:6]
    run_dir = Path(base) / f"{ts}_{h}"
    (run_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (run_dir / "yaml").mkdir(parents=True, exist_ok=True)
    (run_dir / "audio").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    return run_dir

def _write_text(p: Path, s: str) -> None:
    p.write_text(s, encoding="utf-8")

def _write_json(p: Path, obj: dict) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

_DIAG_LINE_RE = re.compile(
    r"^\[DIAG\]\s+(?P<label>\S+)\s+\|\s+DC=(?P<dc>[+\-0-9.]+)\s+\|\s+RMS=\s*(?P<rms>[+\-0-9.]+)\s+dBFS\s+\|\s+Peak=\s*(?P<peak>[+\-0-9.]+)\s+dBFS.*?Clip%=\s*(?P<clip>[0-9.]+)",
    re.MULTILINE
)
_LIMITER_GR_RE = re.compile(
    r"^\[DIAG\]\s+limiterGR\s+\|\s+peak ratio=(?P<ratio>[0-9.]+)\s+\((?P<gr>[+\-0-9.]+)\s+dB\)",
    re.MULTILINE
)
_OUTPUT_WAV_RE = re.compile(r"^\[OK\]\s+Wrote:\s+(?P<path>.+\.wav)\s*$", re.MULTILINE)

def _parse_diag_summary(diag_text: str) -> dict:
    stages = {}
    for m in _DIAG_LINE_RE.finditer(diag_text or ""):
        label = m.group("label")
        stages[label] = {
            "dc": float(m.group("dc")),
            "rms_dbfs": float(m.group("rms")),
            "peak_dbfs": float(m.group("peak")),
            "clip_pct": float(m.group("clip")),
        }
    lim = None
    lm = _LIMITER_GR_RE.search(diag_text or "")
    if lm:
        lim = {"peak_ratio": float(lm.group("ratio")), "gain_reduction_db": float(lm.group("gr"))}
    summary = {"stages": stages, "limiter": lim}
    for k in ["pre_dc","post_dc","pre_tanh","post_tanh","post_dc1","post_dc2","post_lim"]:
        if k in stages:
            summary[k] = stages[k]
    return summary

def _build_repro_cmds(run_id: str, ctag_fx_dir: str = "./ctag_fx", ctag_fx_script: str = "ctag_fx.py") -> dict:
    platform_script = os.path.basename(__file__)
    return {
        "render": f'CTAG_DIAG=1 python {ctag_fx_dir}/{ctag_fx_script} --yaml runs/{run_id}/yaml/final_injected.yaml',
        "rerun_platform": f"python {platform_script}",
    }

def _cmd_list_to_shell(cmd_list: list[str]) -> str:
    return " ".join(cmd_list)

def _hydra_string_arg(s: str) -> str:
    # subprocess list mode does not need shell quoting; JSON quoting gives Hydra
    # one clean string token even when the prompt already contains spaces or quotes.
    cleaned = str(s).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    return json.dumps(cleaned)

def _find_character_reinterpretation_preview_wav(yaml_path: str) -> Optional[str]:
    ypath = Path(yaml_path)
    paired = ypath.with_suffix(".wav")
    if paired.exists():
        return str(paired)

    wavs = sorted(ypath.parent.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if wavs:
        return str(wavs[0])
    return None

def _pick_terminal_audio_cmd(audio_path: str) -> Optional[list[str]]:
    candidates = [
        ["paplay", audio_path],
        ["aplay", audio_path],
        ["ffplay", "-nodisp", "-autoexit", audio_path],
        ["mpv", "--no-video", audio_path],
    ]
    for cmd in candidates:
        if shutil.which(cmd[0]):
            return cmd
    return None

def _play_audio_preview(audio_path: str) -> Optional[str]:
    cmd = _pick_terminal_audio_cmd(audio_path)
    if not cmd:
        return None
    try:
        subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    return _cmd_list_to_shell(cmd)

def _run_ctag_fx_and_collect(run_dir: Path, ctag_fx_dir: str = "./ctag_fx", ctag_fx_script: str = "ctag_fx.py") -> dict:
    env = os.environ.copy()
    env["CTAG_DIAG"] = "1"
    proc = subprocess.run(
        ["python", ctag_fx_script],
        cwd=ctag_fx_dir,
        env=env,
        capture_output=True,
        text=True
    )
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    _write_text(run_dir / "logs" / "console.log", stdout + "\n" + stderr)
    _write_text(run_dir / "logs" / "diag.log", stdout)
    diag_summary = _parse_diag_summary(stdout)
    _write_json(run_dir / "logs" / "diag_summary.json", diag_summary)

    out_wav = None
    m = _OUTPUT_WAV_RE.search(stdout)
    if m:
        out_wav = m.group("path").strip()

    return {
        "returncode": proc.returncode,
        "output_wav_path": out_wav,
        "console_log": "logs/console.log",
        "diag_log": "logs/diag.log",
        "diag_summary": "logs/diag_summary.json",
    }

# Reuse your existing A&R-CTAG orchestrator helpers
import AR_ctag  # must be in same folder

# ------------------------------------------------------------
# OpenAI client (same pattern as AR_ctag.py)
# ------------------------------------------------------------
from openai import OpenAI

def _client() -> OpenAI:
    # AR_ctag.py loads dotenv + OPENAI_API_KEY at import time; we follow that.
    # If you prefer: export OPENAI_API_KEY in shell.
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

PROMPT_CONSISTENT = "prompt_consistent"
CHARACTER_REINTERPRETATION = "character_reinterpretation"
TRANSITIONAL_CHARACTER = "transitional_character"
AR_CTAG_OUTPUT_ONLY = "ar_ctag_output_only"

Mode = Literal["prompt_consistent", "character_reinterpretation", "transitional_character", "auto"]

MODE_LABELS: Dict[str, str] = {
    PROMPT_CONSISTENT: "Prompt-Consistent FX Mode",
    CHARACTER_REINTERPRETATION: "Character-Reinterpretation FX Mode",
    TRANSITIONAL_CHARACTER: "Transitional-Character FX Mode",
    AR_CTAG_OUTPUT_ONLY: "A&R-CTAG Output Only",
    "auto": "Auto",
}

def mode_label(mode: str) -> str:
    return MODE_LABELS.get(mode, mode)

def _router_payload(mode: str, confidence: float, tags: list[str]) -> Dict[str, Any]:
    return {
        "mode": mode,
        "mode_name": mode_label(mode),
        "confidence": confidence,
        "tags": tags,
    }

# ------------------------------------------------------------
# 1) Intent Router (LLM, with heuristic fallback)
# ------------------------------------------------------------
ROUTER_SYS = """\
You are an intent router for a guitar/FX tone-capture YAML generator.

Classify the user request into one of:
- prompt_consistent: Prompt-Consistent FX Mode; wants accurate/fast, reproducible, direct match/emulation
- character_reinterpretation: Character-Reinterpretation FX Mode; poetic/abstract, wants novelty, wants exploration/surprise
- transitional_character: Transitional-Character FX Mode; explicitly wants both (accurate base + creative twist)

Return STRICT JSON:
{"mode":"prompt_consistent|character_reinterpretation|transitional_character","confidence":0.0-1.0,"tags":["..."]}

No prose.
"""

def route_intent(prompt: str, force: Mode = "auto") -> Dict[str, Any]:
    if force != "auto":
        return _router_payload(force, 1.0, ["forced"])

    # quick heuristic first (fast + offline-safe)
    p = prompt.lower()

    def has_any(terms: list[str]) -> bool:
        return any(
            re.search(r"(?<![a-z0-9])" + re.escape(w.lower()) + r"(?![a-z0-9])", p)
            for w in terms
        )

    # Prompt-consistent / accuracy-seeking intent (English/Korean heuristics)
    prompt_consistent_keywords = [
        "accurate", "accuracy", "exact", "precise", "reproducible", "consistent",
        "match", "tone match", "match this", "replicate", "emulate", "clone", "copy",
        "capture", "amp capture", "profiling", "profile", "profiler", "tone capture",
        # capture/profiling ecosystems
        "tonex", "tone x", "ik tonex",
        "quad cortex", "neural dsp", "neuraldsp", "qc",
        "kemper", "kemper profiler",
        # optional related terms (often used in the same context)
        "ir match", "impulse match",
    ]
    if has_any(prompt_consistent_keywords):
        return _router_payload(PROMPT_CONSISTENT, 0.70, ["heuristic_match"])

    # Direct audio-FX / effector descriptions should behave as prompt-consistent work.
    # These are common tone-design words, not necessarily requests for exploration.
    prompt_consistent_audio_fx_keywords = [
        "overdrive", "overdriven", "od", "drive", "distortion", "distorted",
        "fuzz", "fuzzy", "crunch", "crunchy", "boost", "clean boost",
        "compressor", "compression", "limiter", "noise gate", "gate",
        "eq", "equalizer", "filter", "low-pass", "high-pass", "band-pass",
        "lowpass", "highpass", "bandpass", "wah", "auto-wah",
        "chorus", "flanger", "phaser", "tremolo", "vibrato", "rotary", "leslie",
        "delay", "echo", "reverb", "spring reverb", "plate reverb", "shimmer",
        "octave", "octaver", "pitch shifter", "whammy", "ring mod", "ringmod",
        "bitcrusher", "bit crusher", "lo-fi", "saturation", "saturator",
        "amp", "amplifier", "preamp", "cab", "cabinet", "speaker",
        "pedal", "pedalboard", "stompbox", "effect", "effector", "fx",
        "clean tone", "lead tone", "rhythm tone", "high gain", "mid gain",
        "low gain", "breakup", "edge of breakup", "brown sound","fx",
    ]
    if has_any(prompt_consistent_audio_fx_keywords):
        return _router_payload(PROMPT_CONSISTENT, 0.78, ["heuristic_audio_fx"])

    # Character-reinterpretation / novelty-seeking intent (English-only heuristics)
    character_reinterpretation_keywords = [
        "abstract", "dreamy", "ethereal", "atmospheric", "surreal",
        "experimental", "explore", "exploration", "novel", "unexpected",
        "weird", "strange", "bizarre", "alien", "uncanny",
        "glitch", "chaotic", "psychedelic", "avant", "avant-garde", "leftfield",
        "surprise", "wild",
    ]
    if has_any(character_reinterpretation_keywords):
        return _router_payload(CHARACTER_REINTERPRETATION, 0.65, ["heuristic_reinterpretation"])

    prompt_consistent_tone_descriptors = [
        "creamy", "cream", "chewy", "warm", "bright", "dark", "smooth",
        "transparent", "gritty", "tight", "punchy", "glassy", "chime", "chimey",
        "jangly", "scooped", "mid-forward", "nasal", "fizzy", "thick", "fat",
        "round", "thin", "sharp", "mellow", "velvety", "aggressive", "vintage",
        "modern", "bluesy", "jazzy", "metal", "rock", "clean", "tube", "valve",
        "solid state",
    ]
    if has_any(prompt_consistent_tone_descriptors):
        return _router_payload(PROMPT_CONSISTENT, 0.72, ["heuristic_tone_descriptor"])

    # LLM route
    try:
        c = _client()
        resp = c.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role":"system","content":ROUTER_SYS},
                {"role":"user","content":prompt},
            ],
        )
        txt = resp.choices[0].message.content.strip()
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        if not m:
            raise ValueError("router_json_not_found")
        obj = json.loads(m.group(0))
        mode = obj.get("mode", TRANSITIONAL_CHARACTER)
        conf = float(obj.get("confidence", 0.5))
        tags = obj.get("tags", [])
        if mode not in (CHARACTER_REINTERPRETATION, PROMPT_CONSISTENT, TRANSITIONAL_CHARACTER):
            mode = TRANSITIONAL_CHARACTER
        conf = max(0.0, min(1.0, conf))
        if not isinstance(tags, list):
            tags = ["bad_tags"]
        tags = [str(t)[:32] for t in tags][:12]
        return _router_payload(mode, conf, tags)
    except Exception:
        return _router_payload(TRANSITIONAL_CHARACTER, 0.5, ["router_fallback"])


# ------------------------------------------------------------
# 2) YAML Contract for CTAG-FX capture_v0.2
#    ctag_fx.py reads only "params:" block and expects modules_* keys.
# ------------------------------------------------------------
def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))

def _scalar_list(x: float):
    return [clamp01(x)]

def _vec3_list(a: float, b: float, c: float):
    return [[clamp01(a), clamp01(b), clamp01(c)]]

def _mat5x4_list(fill: float = 0.5):
    row = [clamp01(fill)] * 4
    return [[row[:] for _ in range(5)]]

def default_params() -> Dict[str, Any]:
    """
    A neutral, safe baseline in [0,1] for all keys used by map_params_capture_v02().
    """
    return {
        "modules_keyboard": {"midi_f0": _scalar_list(0.5), "duration": _scalar_list(0.5)},
        "modules_vco_1": {"tuning": _scalar_list(0.35), "initial_phase": _scalar_list(0.5), "mod_depth": _scalar_list(0.35)},
        "modules_vco_2": {"tuning": _scalar_list(0.35), "initial_phase": _scalar_list(0.5), "mod_depth": _scalar_list(0.35), "shape": _scalar_list(0.0)},
        "modules_mixer": {"level": _vec3_list(0.85, 0.55, 0.0)},  # clean dominant, low noise
        "modules_adsr_1": {"attack": _scalar_list(0.35), "decay": _scalar_list(0.75), "sustain": _scalar_list(0.5), "release": _scalar_list(0.5), "alpha": _scalar_list(0.5)},
        "modules_adsr_2": {"attack": _scalar_list(0.5), "decay": _scalar_list(0.5), "sustain": _scalar_list(0.5), "release": _scalar_list(0.5), "alpha": _scalar_list(0.5)},
        "modules_lfo_1": {"frequency": _scalar_list(0.35), "initial_phase": _scalar_list(0.5), "mod_depth": _scalar_list(0.35),
                          "sin": _scalar_list(0.2), "tri": _scalar_list(0.2), "sqr": _scalar_list(0.2), "saw": _scalar_list(0.2), "rsaw": _scalar_list(0.2)},
        "modules_lfo_2": {"frequency": _scalar_list(0.35), "initial_phase": _scalar_list(0.5), "mod_depth": _scalar_list(0.35),
                          "sin": _scalar_list(0.2), "tri": _scalar_list(0.2), "sqr": _scalar_list(0.2), "saw": _scalar_list(0.2), "rsaw": _scalar_list(0.2)},
        "modules_lfo_1_amp_adsr": {"attack": _scalar_list(0.5), "decay": _scalar_list(0.0), "sustain": _scalar_list(0.5), "release": _scalar_list(0.2), "alpha": _scalar_list(0.7)},
        "modules_lfo_1_rate_adsr": {"attack": _scalar_list(0.5), "decay": _scalar_list(0.5), "sustain": _scalar_list(0.5), "release": _scalar_list(0.5), "alpha": _scalar_list(0.5)},
        "modules_lfo_2_amp_adsr": {"attack": _scalar_list(0.5), "decay": _scalar_list(0.2), "sustain": _scalar_list(0.5), "release": _scalar_list(0.2), "alpha": _scalar_list(0.7)},
        "modules_lfo_2_rate_adsr": {"attack": _scalar_list(0.5), "decay": _scalar_list(0.5), "sustain": _scalar_list(0.5), "release": _scalar_list(0.5), "alpha": _scalar_list(0.5)},
        "modules_mod_matrix": {"mod": _mat5x4_list(0.5)},
    }

def deep_update(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = deep_update(base[k], v)
        else:
            base[k] = v
    return base

def sanitize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Enforce:
    - Only expected modules_* keys (drop extras)
    - Scalars are stored as [value]
    - Mixer.level is [[a,b,c]]
    - Mod matrix is [[[...4]...5]]
    - Clamp all numeric to [0,1]
    """
    out = default_params()

    def _get_num(x) -> float:
        # unwrap lists/arrays-like
        while isinstance(x, (list, tuple)) and len(x) > 0:
            x = x[0]
        try:
            return clamp01(float(x))
        except Exception:
            return 0.5

    # per-module sanitization
    for mod in out.keys():
        if mod not in params or not isinstance(params[mod], dict):
            continue
        for key in out[mod].keys():
            if key not in params[mod]:
                continue

            if mod == "modules_mixer" and key == "level":
                v = params[mod][key]
                # accept [a,b,c] or [[a,b,c]] or [ [a,b,c], ...]
                if isinstance(v, (list, tuple)) and len(v) > 0 and isinstance(v[0], (list, tuple)):
                    v = v[0]
                if isinstance(v, (list, tuple)) and len(v) >= 3:
                    out[mod][key] = _vec3_list(_get_num(v[0]), _get_num(v[1]), _get_num(v[2]))
                continue

            if mod == "modules_mod_matrix" and key == "mod":
                v = params[mod][key]
                # accept [5][4], or [1][5][4]
                if isinstance(v, (list, tuple)) and len(v) == 1 and isinstance(v[0], (list, tuple)):
                    v = v[0]
                # best effort reshape
                try:
                    mat = []
                    for r in range(5):
                        row = []
                        for c in range(4):
                            row.append(_get_num(v[r][c]))
                        mat.append(row)
                    out[mod][key] = [mat]
                except Exception:
                    pass
                continue

            # default scalar keys
            out[mod][key] = _scalar_list(_get_num(params[mod][key]))

    return out

def write_yaml_params_only(params: Dict[str, Any], out_yaml_path: str) -> None:
    payload = {"params": params}
    with open(out_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


# ------------------------------------------------------------
# 3) Prompt-Consistent FX Mode: LLM -> JSON patch -> sanitized YAML -> CTAG-FX
# ------------------------------------------------------------
# ----------------------------
# Prompt-consistent mode system prompt
# (78-parameter 1:1 mapping injected)
# ----------------------------
def load_param_roles_text(path: Optional[str] = None) -> str:
    """
    Loads the 78-parameter 1:1 role mapping for CaptureMode v0.2 and injects it into the
    prompt-consistent LLM system prompt, so the model does NOT guess meanings.

    Put the file next to this script:
      CaptureMode_ParamRoles_v0.2_78params_UPDATED.txt
    """
    if path is None:
        local = os.path.join(os.path.dirname(__file__), "CaptureMode_ParamRoles_v0.2_78params_UPDATED.txt")
        if os.path.exists(local):
            path = local

    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()

    return ""


def build_prompt_consistent_system_prompt() -> str:
    mapping_text = load_param_roles_text()

    header = """\
You are generating a parameter PATCH (not a full file) for CTAG-FX CaptureMode v0.2.

CRITICAL: The YAML controls you will output are a 1:1 reinterpretation of the original
CaptureMode parameter roles. Treat each parameter as directly controlling the stated DSP role.
Do NOT invent new meanings.

You MUST output STRICT JSON only.

Output schema:
{
  "params": {
    "modules_keyboard": {...},
    "modules_vco_1": {...},
    "modules_vco_2": {...},
    "modules_mixer": {...},
    "modules_adsr_1": {...},
    "modules_adsr_2": {...},
    "modules_lfo_1": {...},
    "modules_lfo_2": {...},
    "modules_lfo_1_amp_adsr": {...},
    "modules_lfo_1_rate_adsr": {...},
    "modules_lfo_2_amp_adsr": {...},
    "modules_lfo_2_rate_adsr": {...},
    "modules_mod_matrix": {...}
  }
}

Rules:
- All numeric values must be in [0,1].
- Scalars should be raw numbers (the platform will wrap into [x]).
- modules_mixer.level must be [clean, drive, noise] (3 numbers).
- modules_mod_matrix.mod must be a 5x4 matrix (list of 5 rows, each 4 numbers).
- Do not output YAML. Do not output prose.

Interpretation rules (critical):
- mod_matrix entries are stored as 0..1 but represent bipolar routing weights after mapping:
  bipolar = (v - 0.5) * 2  -> [-1..+1]. v=0.5 is neutral (0).
- modules_lfo_{1,2}.sin/tri/sqr/saw/rsaw are static curve-basis weights for Post-EQ shapes,
  NOT time-domain LFO waveforms.

Goal:
Given the user tone request, set parameters to match it accurately and efficiently
(stable, reproducible).

Prompt-consistent patching playbook:

General strategy:
- Prefer minimal, targeted patches over rewriting every parameter.
- Change only the modules that materially support the requested tone.
- If a parameter is not clearly relevant, leave it near baseline/default.
- Favor stable, reproducible settings over extreme novelty unless the user explicitly asks for broken, bizarre, synth-like, highly experimental, or heavily degraded behavior.

Safety / stability heuristics:
- Do not maximize multiple aggressive dimensions at once unless explicitly requested.
- In Prompt-Consistent FX Mode, treat Drive1 as the primary character anchor and Drive2 as secondary texture/fuzz support unless the prompt explicitly asks for fuzz, gated, sputtery, broken, synth-like, or velcro behavior.
- Treat Post-EQ High/Low primarily as spectral shaping stages, not as the main source of distortion.
- Use noise only when the prompt clearly implies hiss, crackle, dust, air, texture, radio, cassette, broken-console, or lo-fi artifacts.
- Keep modules_mod_matrix.mod close to neutral (0.5) unless a specific macro interaction is clearly useful. Prefer small deviations from 0.5 over extreme values.
- For creamy / smooth / tube-like / warm-open requests, avoid solving the tone primarily with nasal fuzz cues. Prefer clean anchor, moderate Drive1, low Drive2 shape, near-neutral symmetry, low noise, restrained post saturation, and low-fizz high shaping.

Patch sparsity rules:
- It is acceptable to leave many parameters untouched.
- Do not force all 78 parameters to be meaningfully different.
- Avoid large simultaneous changes to Drive2 shape, Drive2 hardness, post saturation, and noise unless the prompt explicitly asks for extreme or synthetic behavior.

Soft tone heuristics (not strict rules):
- Clean / edge-of-breakup:
  Prefer higher clean mix, moderate Drive1, low Drive2, restrained noise, and restrained post saturation.
- Creamy / smooth / tube-like overdrive:
  Prefer higher clean mix, low-to-moderate Drive1, low Drive2, near-neutral symmetry, soft rather than hard clipping, low noise, mild mid push, restrained fizz, and open but not piercing highs.
- Mid-gain overdrive / amp-like crunch:
  Start with Drive1, tone-stack mids/presence, and clean/drive balance. Add only modest Drive2 if needed.
- Fuzz / gated / sputtery:
  Drive2 tuning, Drive2 hardness, and Drive2 shape are the main axes. Reduce clean anchor if stronger texture is desired.
- Octave-leaning fuzz:
  Favor stronger symmetric Drive1 behavior and moderate Drive2; avoid excessive gated-fuzz shape if octave clarity matters.
- Modern high-gain:
  Tighten PreEQ lows first, then Drive1/Drive2 balance, then presence/high shaping. Avoid excessive noise and post saturation.

Anchor patterns from successful example presets (soft guidance):
- Creamy warm / tube-like clean OD often works with: clean mix around 0.7-0.85, Drive1 around 0.4-0.6, Drive2 low (roughly 0.15-0.25), Drive2 shape near zero, symmetry near 0.5, low noise, mild mid push, and open but controlled highs.
- Chewy / elastic amp crunch often works with: clean mix around 0.6-0.75, Drive1 around 0.55-0.7, Drive2 low-to-moderate (roughly 0.25-0.4), only slight asymmetry, moderate mids/presence, and controlled rather than fizzy highs.
- Clean-but-weird / shimmer-bite often works with: clean mix around 0.75-0.9, Drive1 low-to-moderate, Drive2 low, low noise, slight asymmetry or edge, and more of the character coming from selective high shaping than from fuzz gain.
- RAT-like / whiteface-style distortion often works with: clean mix around 0.2-0.4, Drive1 around 0.6-0.8, Drive2 around 0.35-0.55, moderate hardness, forward mids, and a tight but aggressive upper-mid push rather than smooth hi-fi openness.
- Flanger-like / resonant-quack drive often works with: clean mix around 0.18-0.3, drive mix around 0.72-0.85, low noise (roughly 0.0-0.08), Drive1 around 0.7-0.78, Drive2 around 0.5-0.62, modest asymmetry (roughly 0.55-0.65), tight lows from higher PreEQ low-cut, strong mids/presence, and aggressive post-high shaping.
  Useful anchor values are: tone-stack mids/presence pushed high (for example decay around 0.88-0.96 and release around 0.76-0.88), scoop kept low, PostHi Q/out_weight pushed up, and PostHi basis leaning toward sqr/saw for a hollow, comb-like, quacking band that barks through the saturated body.
  Since CTAG-FX is mostly static-domain shaping, do not aim for polite modulation. Aim for an exaggerated resonant quack, cocked-wah-like upper-mid projection, or swept-filter impression rather than literal moving motion. It is acceptable for this family to sound more colored, gainy, hollow, and mid-forward than a polite low-gain overdrive.
- Octave-forward fuzz often works with: clean mix around 0.25-0.45, Drive1 around 0.75-0.9, Drive2 around 0.35-0.5, symmetry near 0.5, very low gated-fuzz shape (roughly 0.0-0.12), lower noise, focused mids/highs, and controlled low-end so octave-like harmonics stay readable.
- Broken-console / nasal-glass character often works with: clean mix around 0.45-0.65, Drive1 around 0.45-0.65, Drive2 around 0.35-0.5, moderate asymmetry, a little noise/grain (roughly 0.1-0.25), tighter lows, and stronger upper-mid bite.
  Favor honky/nasal projection and brittle presence, but avoid turning it into generic fuzz wash.

These anchor patterns are examples of useful starting regions, not mandatory recipes. Use them when they clearly support the requested tone, and deviate from them when the prompt explicitly calls for stronger character, more breakup, or stranger behavior.

Implementation note:
- Some gain-related mappings are intentionally non-linear and become more aggressive near the top end.
- Values near 0.8 to 1.0 should be used deliberately, not casually.
	"""

    if mapping_text:
        return header + "\n\nREFERENCE: 78-parameter role mapping (CaptureMode v0.2)\n" + mapping_text
    return header


PROMPT_CONSISTENT_SYS = build_prompt_consistent_system_prompt()

def generate_prompt_consistent_yaml(user_prompt: str, out_yaml_path: str) -> Dict[str, Any]:
    c = _client()
    resp = c.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role":"system","content":PROMPT_CONSISTENT_SYS},
            {"role":"user","content":user_prompt},
        ],
    )
    txt = resp.choices[0].message.content.strip()
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if not m:
        raise ValueError("prompt_consistent_json_not_found")
    patch = json.loads(m.group(0))
    patch_params = patch.get("params", {})
    base = default_params()
    merged = deep_update(base, patch_params if isinstance(patch_params, dict) else {})
    sanitized = sanitize_params(merged)
    write_yaml_params_only(sanitized, out_yaml_path)
    return sanitized


# ------------------------------------------------------------
# 4) Character-Reinterpretation FX Mode: A&R-CTAG -> latest YAML -> CTAG-FX
# ------------------------------------------------------------
@dataclass
class CharacterReinterpretationConfig:
    mix_count: int = 4           # how many genes (presets) to inject
    iter_count: int = 100        # A&R-CTAG optimization iterations
    popsize: int = 100
    device: str = "cuda"         # "cpu" or "cuda"
    use_ai_prompt: bool = True   # AI optimized engine prompt vs raw user text

TechnicalPrompts = tuple[list[str], str]


def run_character_reinterpretation(
    user_prompt: str,
    cfg: CharacterReinterpretationConfig,
    *,
    technical_prompts: Optional[TechnicalPrompts] = None,
) -> dict:
    """Run A&R-CTAG character-reinterpretation pipeline and return metadata."""
    if technical_prompts is None:
        technical_prompts = AR_ctag.get_technical_prompts(user_prompt)
    rag_prompts, ai_engine_prompt = technical_prompts
    final_prompt = ai_engine_prompt if cfg.use_ai_prompt else user_prompt

    if cfg.mix_count > 0:
        search_queries = [user_prompt] + rag_prompts
        best_paths = AR_ctag.find_top_k_presets(
            user_prompt,
            search_queries,
            k=cfg.mix_count,
            scoring_prompt=final_prompt,
        )
    else:
        best_paths = []

    cmd = [
        "python", AR_ctag.TEXT2SYNTH_SCRIPT,
        f"general.prompts={_hydra_string_arg(final_prompt)}",
        f"system.device={cfg.device}",
        f"general.popsize={cfg.popsize}",
        f"general.iter={cfg.iter_count}",
    ]
    if cfg.mix_count > 0 and best_paths:
        joined_paths = "|".join(best_paths)
        cmd.append(f'+init_presets="{joined_paths}"')

    subprocess.run(cmd, check=True)

    latest_yaml = AR_ctag.pick_latest_yaml(AR_ctag.EXPERIMENT_ROOT)
    preview_wav = _find_character_reinterpretation_preview_wav(latest_yaml)
    return {
        "latest_yaml": latest_yaml,
        "preview_wav": preview_wav,
        "rag_prompts": rag_prompts,
        "ai_engine_prompt": ai_engine_prompt,
        "final_prompt": final_prompt,
        "used_ai_prompt": cfg.use_ai_prompt,
        "best_paths": best_paths,
        "text2synth_cmd": _cmd_list_to_shell(cmd),
    }


# ------------------------------------------------------------
# 5) Handoff to CTAG-FX (copy YAML to ./ctag_fx/CURRENT.yaml and run)
# ------------------------------------------------------------
def run_ctag_fx_with_yaml(yaml_path: str, ctag_fx_dir: str = "./ctag_fx", ctag_fx_script: str = "ctag_fx.py",
                        run_dir: Optional[Path] = None) -> dict:
    os.makedirs(ctag_fx_dir, exist_ok=True)
    dst_yaml = os.path.join(ctag_fx_dir, "CURRENT.yaml")
    shutil.copy2(yaml_path, dst_yaml)

    if run_dir is not None:
        shutil.copy2(dst_yaml, run_dir / "yaml" / "final_injected.yaml")

    result = _run_ctag_fx_and_collect(run_dir or Path("."), ctag_fx_dir=ctag_fx_dir, ctag_fx_script=ctag_fx_script)

    if run_dir is not None and result.get("output_wav_path") and os.path.exists(result["output_wav_path"]):
        shutil.copy2(result["output_wav_path"], run_dir / "audio" / "output.wav")

    return result

def run_prompt_consistent(user_prompt: str, ctag_fx_dir: str = "./ctag_fx", run_dir: Optional[Path] = None) -> dict:
    os.makedirs(ctag_fx_dir, exist_ok=True)
    out_yaml = os.path.join(ctag_fx_dir, "CURRENT.yaml")
    generate_prompt_consistent_yaml(user_prompt, out_yaml)

    if run_dir is not None:
        shutil.copy2(out_yaml, run_dir / "yaml" / "final_injected.yaml")
        _write_text(run_dir / "prompts" / "prompt_consistent_prompt.txt", user_prompt)

    fx = _run_ctag_fx_and_collect(run_dir or Path("."), ctag_fx_dir=ctag_fx_dir, ctag_fx_script="ctag_fx.py")
    if run_dir is not None and fx.get("output_wav_path") and os.path.exists(fx["output_wav_path"]):
        shutil.copy2(fx["output_wav_path"], run_dir / "audio" / "output.wav")

    return {"yaml_path": out_yaml, "ctag_fx": fx}


# ------------------------------------------------------------
# 6) Transitional-Character FX Mode: prompt-consistent base + character reinterpretation blend
# ------------------------------------------------------------
def blend_params(a: Dict[str, Any], b: Dict[str, Any], alpha: float) -> Dict[str, Any]:
    alpha = max(0.0, min(1.0, float(alpha)))
    out = default_params()

    def _unwrap_scalar(v):
        if isinstance(v, (list, tuple)) and len(v) > 0:
            return float(v[0])
        return float(v)

    # scalar modules
    for mod in out.keys():
        if mod == "modules_mixer":
            continue
        if mod == "modules_mod_matrix":
            continue
        for k in out[mod].keys():
            va = _unwrap_scalar(a.get(mod, {}).get(k, out[mod][k]))
            vb = _unwrap_scalar(b.get(mod, {}).get(k, out[mod][k]))
            out[mod][k] = _scalar_list((1 - alpha) * clamp01(va) + alpha * clamp01(vb))

    # mixer.level
    def _unwrap_vec3(v):
        if isinstance(v, (list, tuple)) and len(v) > 0 and isinstance(v[0], (list, tuple)):
            v = v[0]
        return [clamp01(float(v[i])) for i in range(3)]

    la = _unwrap_vec3(a.get("modules_mixer", {}).get("level", out["modules_mixer"]["level"]))
    lb = _unwrap_vec3(b.get("modules_mixer", {}).get("level", out["modules_mixer"]["level"]))
    out["modules_mixer"]["level"] = _vec3_list(
        (1-alpha)*la[0] + alpha*lb[0],
        (1-alpha)*la[1] + alpha*lb[1],
        (1-alpha)*la[2] + alpha*lb[2],
    )

    # mod matrix
    def _unwrap_mat(v):
        if isinstance(v, (list, tuple)) and len(v) == 1 and isinstance(v[0], (list, tuple)):
            v = v[0]
        mat = []
        for r in range(5):
            row = []
            for c in range(4):
                row.append(clamp01(float(v[r][c])))
            mat.append(row)
        return mat

    ma = _unwrap_mat(a.get("modules_mod_matrix", {}).get("mod", out["modules_mod_matrix"]["mod"]))
    mb = _unwrap_mat(b.get("modules_mod_matrix", {}).get("mod", out["modules_mod_matrix"]["mod"]))
    mat = []
    for r in range(5):
        row = []
        for c in range(4):
            row.append((1-alpha)*ma[r][c] + alpha*mb[r][c])
        mat.append(row)
    out["modules_mod_matrix"]["mod"] = [mat]

    return sanitize_params(out)


def run_transitional_character(
    user_prompt: str,
    char_cfg: CharacterReinterpretationConfig,
    alpha: float = 0.35,
    ctag_fx_dir: str = "./ctag_fx",
    run_dir: Optional[Path] = None,
    *,
    technical_prompts: Optional[TechnicalPrompts] = None,
) -> dict:
    os.makedirs(ctag_fx_dir, exist_ok=True)
    out_yaml = os.path.join(ctag_fx_dir, "CURRENT.yaml")
    base = generate_prompt_consistent_yaml(user_prompt, out_yaml)

    # Save prompt-consistent anchor YAML separately for reproducibility / alpha sweeps.
    if run_dir is not None:
        try:
            shutil.copy2(out_yaml, run_dir / "yaml" / "prompt_consistent_source.yaml")
        except Exception:
            pass

    character_run = run_character_reinterpretation(user_prompt, char_cfg, technical_prompts=technical_prompts)
    latest_yaml = character_run["latest_yaml"]

    # load character-reinterpretation params
    with open(latest_yaml, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    idx = txt.find("params:")
    if idx == -1:
        idx = txt.find("params:")
    exp_data = yaml.safe_load(txt[idx:])
    exp_params = exp_data.get("params", {}) if isinstance(exp_data, dict) else {}

    blended = blend_params(base, exp_params, alpha=alpha)
    write_yaml_params_only(blended, out_yaml)

    if run_dir is not None:
        shutil.copy2(out_yaml, run_dir / "yaml" / "final_injected.yaml")
        try:
            shutil.copy2(latest_yaml, run_dir / "yaml" / "character_reinterpretation_source.yaml")
        except Exception:
            pass
        if character_run.get("used_ai_prompt"):
            _write_text(run_dir / "prompts" / "engine_prompt.txt", character_run.get("final_prompt",""))

    fx = _run_ctag_fx_and_collect(run_dir or Path("."), ctag_fx_dir=ctag_fx_dir, ctag_fx_script="ctag_fx.py")
    if run_dir is not None and fx.get("output_wav_path") and os.path.exists(fx["output_wav_path"]):
        shutil.copy2(fx["output_wav_path"], run_dir / "audio" / "output.wav")

    return {"yaml_path": out_yaml, "ctag_fx": fx, "character_reinterpretation": character_run, "alpha": alpha}


# ============================
# Interactive runner (AR_ctag style)
# Replace your parse_args()/main() with this section.
# ============================

def _prompt_character_reinterpretation_settings(
    user_prompt: str,
    current_mix: int = 4,
    current_use_raw: bool = False,
    current_iter: Optional[int] = None,
) -> tuple[int, bool, int, TechnicalPrompts]:
    try:
        default_mix = str(current_mix)
        k_str = input(f"\nUSER: Gene mix count? (Enter = {default_mix} / 0 = CTAG baseline): ").strip()
        mix_count = current_mix if k_str == "" else int(k_str)
    except ValueError:
        mix_count = current_mix

    print("\n[AI Prompt] Interpreting the sound description for CLAP...", flush=True)
    technical_prompts = AR_ctag.get_technical_prompts(user_prompt)
    _, ai_engine_prompt = technical_prompts
    print(f"   🔹 User Input: '{user_prompt}'")
    if ai_engine_prompt == user_prompt:
        print("   🔹 CLAP Prompt: using the original input.")
    else:
        print(f"   🔹 AI Optimized Prompt: '{ai_engine_prompt}'")

    print(f"\n[Select Prompt Mode for {mode_label(CHARACTER_REINTERPRETATION)}]")
    print("1. Raw Input")
    print("2. AI Optimized (recommended)")
    default_prompt_mode = "1" if current_use_raw else "2"
    pm = input(f"Select (Enter = {default_prompt_mode}): ").strip()
    use_raw_prompt = current_use_raw if pm == "" else (pm == "1")

    rec_iter = 300 if mix_count == 0 else 100
    default_iter = rec_iter if current_iter is None else current_iter
    try:
        iter_str = input(f"\nUSER: Iterations? (Enter = {default_iter}, recommended {rec_iter}): ").strip()
        target_iter = default_iter if iter_str == "" else int(iter_str)
    except ValueError:
        target_iter = default_iter

    return mix_count, use_raw_prompt, target_iter, technical_prompts

def interactive_main():
    print("🎛️  CTAG-FX Platform Orchestrator")
    print(f"   - {mode_label(PROMPT_CONSISTENT)}: LLM -> YAML patch -> CTAG-FX")
    print(f"   - {mode_label(CHARACTER_REINTERPRETATION)}: A&R-CTAG -> YAML -> CTAG-FX")
    print(f"   - {mode_label(TRANSITIONAL_CHARACTER)}: prompt-consistent base + character reinterpretation blend -> CTAG-FX")
    print()

    # 1) User tone description (same vibe as AR_ctag.py)
    user_input = input("USER: Please describe the sound you want: ").strip()
    if not user_input:
        print("⚠️ Empty input. Aborting.")
        return

    run_dir = _make_run_dir("runs", user_input)
    _write_text(run_dir / "prompts" / "user_prompt.txt", user_input)

    # 2) Select routing mode
    print("\n[Select FX Mode]")
    print("1. Auto (router decides)")
    print(f"2. {mode_label(PROMPT_CONSISTENT)} (direct LLM -> CTAG-FX)")
    print(f"3. {mode_label(CHARACTER_REINTERPRETATION)} (A&R-CTAG -> CTAG-FX)")
    print(f"4. {mode_label(TRANSITIONAL_CHARACTER)} (blend)")
    print(f"5. {mode_label(AR_CTAG_OUTPUT_ONLY)}")
    sel = input("Select (Enter = 1): ").strip()

    ar_ctag_output_only = False
    if sel == "2":
        mode = PROMPT_CONSISTENT
    elif sel == "3":
        mode = CHARACTER_REINTERPRETATION
    elif sel == "4":
        mode = TRANSITIONAL_CHARACTER
    elif sel == "5":
        mode = CHARACTER_REINTERPRETATION
        ar_ctag_output_only = True
    else:
        mode = "auto"

    # 3) Route FIRST
    print("\n[Router] analyzing intent...")
    routed = route_intent(user_input, force=mode)
    final_mode = routed["mode"]
    print(f"[Router] mode={mode_label(final_mode)} ({final_mode}) conf={routed.get('confidence')} tags={routed.get('tags')}")
    _write_json(run_dir / "prompts" / "router_result.json", routed)

    # 4) Ask character-reinterpretation knobs ONLY if needed
    mix_count = 4
    target_iter = 100
    use_raw_prompt = False
    technical_prompts = None

    if final_mode in (CHARACTER_REINTERPRETATION, TRANSITIONAL_CHARACTER):
        mix_count, use_raw_prompt, target_iter, technical_prompts = _prompt_character_reinterpretation_settings(
            user_input,
            current_mix=4,
            current_use_raw=False,
            current_iter=None,
        )

    # Transitional blend alpha prompt stays only for the transitional-character mode.
    alpha = 0.35
    if final_mode == TRANSITIONAL_CHARACTER:
        try:
            a_str = input("\nUSER: Transitional alpha (character-reinterpretation weight, 0..1). Enter=0.35: ").strip()
            alpha = 0.35 if a_str == "" else float(a_str)
        except ValueError:
            alpha = 0.35

    # 5) Route + run
    char_cfg = CharacterReinterpretationConfig(
        mix_count=mix_count,
        iter_count=target_iter,
        popsize=100,
        device="cuda",
        use_ai_prompt=(not use_raw_prompt),
    )

    # 6) Execute pipeline
    if final_mode == PROMPT_CONSISTENT:
        print(f"\n[Run] {mode_label(PROMPT_CONSISTENT)}: LLM -> YAML patch -> CTAG-FX")
        prompt_run = run_prompt_consistent(user_input, ctag_fx_dir="./ctag_fx", run_dir=run_dir)
        repro = _build_repro_cmds(run_dir.name, ctag_fx_dir="./ctag_fx", ctag_fx_script="ctag_fx.py")
        manifest = {
            "run_id": run_dir.name,
            "mode": PROMPT_CONSISTENT,
            "mode_name": mode_label(PROMPT_CONSISTENT),
            "router": routed,
            "user_prompt": user_input,
            "prompt_consistent": {"used_prompt_consistent": True},
            "ctag_fx": prompt_run["ctag_fx"],
            "repro_cmds": repro,
        }
        _write_json(run_dir / "manifest.json", manifest)
        print("[OK] prompt-consistent YAML:", prompt_run["yaml_path"])
        print("[RUN] saved to:", str(run_dir))
        return

    if ar_ctag_output_only:
        print(f"\n[Run] {mode_label(AR_CTAG_OUTPUT_ONLY)}")
        char_run = run_character_reinterpretation(user_input, char_cfg, technical_prompts=technical_prompts)
        preview_wav = char_run.get("preview_wav")

        if char_run.get("used_ai_prompt"):
            _write_text(run_dir / "prompts" / "engine_prompt.txt", char_run.get("final_prompt", ""))
        try:
            shutil.copy2(char_run["latest_yaml"], run_dir / "yaml" / "character_reinterpretation_source.yaml")
        except Exception:
            pass
        if preview_wav and os.path.exists(preview_wav):
            try:
                shutil.copy2(preview_wav, run_dir / "audio" / "character_reinterpretation_output.wav")
            except Exception:
                pass

        manifest = {
            "run_id": run_dir.name,
            "mode": AR_CTAG_OUTPUT_ONLY,
            "mode_name": mode_label(AR_CTAG_OUTPUT_ONLY),
            "router": routed,
            "user_prompt": user_input,
            "character_reinterpretation": {
                "mix_count": mix_count,
                "iter": target_iter,
                "use_ai_prompt": (not use_raw_prompt),
                "top_k_preset_paths": char_run.get("best_paths", []),
                "latest_yaml": char_run.get("latest_yaml"),
                "preview_wav": preview_wav,
                "text2synth_cmd": char_run.get("text2synth_cmd"),
            },
            "ctag_fx": {"skipped": True, "reason": AR_CTAG_OUTPUT_ONLY},
        }
        _write_json(run_dir / "manifest.json", manifest)
        print("[OK] A&R-CTAG YAML:", char_run["latest_yaml"])
        if preview_wav:
            print("[OK] A&R-CTAG audio:", preview_wav)
        print("[RUN] saved to:", str(run_dir))
        return

    if final_mode == CHARACTER_REINTERPRETATION:
        print(f"\n[Run] {mode_label(CHARACTER_REINTERPRETATION)}: A&R-CTAG -> YAML -> CTAG-FX")
        char_attempts = 0
        preview_play_cmd = None
        while True:
            char_attempts += 1
            print(f"[{mode_label(CHARACTER_REINTERPRETATION)}] attempt {char_attempts}: generating preview audio...")
            char_run = run_character_reinterpretation(user_input, char_cfg, technical_prompts=technical_prompts)
            preview_wav = char_run.get("preview_wav")
            if preview_wav and os.path.exists(preview_wav):
                preview_name = f"character_reinterpretation_preview_attempt_{char_attempts:02d}.wav"
                shutil.copy2(preview_wav, run_dir / "audio" / preview_name)
                print(f"[Preview] listen to: {preview_wav}")
                print(f"[Preview] copied to: {run_dir / 'audio' / preview_name}")
                preview_play_cmd = _play_audio_preview(preview_wav)
                if preview_play_cmd:
                    print(f"[Preview] played in terminal with: {preview_play_cmd}")
                else:
                    print("[Preview] no supported terminal audio player found; listen using the saved wav path above.")
            else:
                print("[Preview] character-reinterpretation audio path not found automatically; you can still inspect the latest experiment output.")
                preview_play_cmd = None
            rerun_requested = False
            abort_requested = False
            setup_requested = False
            while True:
                review = input("\nUSER: Preview okay? Enter=accept / p=play again / r=rerun A&R-CTAG / s=setup again / q=abort: ").strip().lower()
                if review in ("", "y", "yes", "ok", "accept"):
                    break
                if review in ("p", "play"):
                    if preview_wav and os.path.exists(preview_wav):
                        preview_play_cmd = _play_audio_preview(preview_wav)
                        if preview_play_cmd:
                            print(f"[Preview] replayed in terminal with: {preview_play_cmd}")
                        else:
                            print("[Preview] replay requested, but no supported terminal audio player was found.")
                    else:
                        print("[Preview] replay requested, but preview wav was not found.")
                    continue
                if review in ("r", "retry", "n", "no"):
                    rerun_requested = True
                    break
                if review in ("s", "setup", "settings"):
                    setup_requested = True
                    break
                if review in ("q", "quit", "abort", "exit"):
                    abort_requested = True
                    break
                print("[Preview] please press Enter to accept, p to replay, r to rerun, s to change settings, or q to abort.")
            if setup_requested:
                mix_count, use_raw_prompt, target_iter, technical_prompts = _prompt_character_reinterpretation_settings(
                    user_input,
                    current_mix=mix_count,
                    current_use_raw=use_raw_prompt,
                    current_iter=target_iter,
                )
                char_cfg = CharacterReinterpretationConfig(
                    mix_count=mix_count,
                    iter_count=target_iter,
                    popsize=100,
                    device="cuda",
                    use_ai_prompt=(not use_raw_prompt),
                )
                print(f"[{mode_label(CHARACTER_REINTERPRETATION)}] settings updated. Rerunning with the new setup...")
                continue
            if rerun_requested:
                print(f"[{mode_label(CHARACTER_REINTERPRETATION)}] rerunning from the same prompt and settings...")
                technical_prompts = None
                continue
            if abort_requested:
                print("[Stop] A&R-CTAG run aborted before CTAG-FX handoff.")
                return
            if review in ("", "y", "yes", "ok", "accept"):
                break
        if char_run.get("used_ai_prompt"):
            _write_text(run_dir / "prompts" / "engine_prompt.txt", char_run.get("final_prompt", ""))
        try:
            shutil.copy2(char_run["latest_yaml"], run_dir / "yaml" / "character_reinterpretation_source.yaml")
        except Exception:
            pass
        if char_run.get("preview_wav") and os.path.exists(char_run["preview_wav"]):
            try:
                shutil.copy2(char_run["preview_wav"], run_dir / "audio" / "character_reinterpretation_preview_accepted.wav")
            except Exception:
                pass
        fx = run_ctag_fx_with_yaml(char_run["latest_yaml"], ctag_fx_dir="./ctag_fx", run_dir=run_dir)
        repro = _build_repro_cmds(run_dir.name, ctag_fx_dir="./ctag_fx", ctag_fx_script="ctag_fx.py")
        repro["character_reinterpretation_deterministic"] = char_run.get("text2synth_cmd")
        manifest = {
            "run_id": run_dir.name,
            "mode": CHARACTER_REINTERPRETATION,
            "mode_name": mode_label(CHARACTER_REINTERPRETATION),
            "router": routed,
            "user_prompt": user_input,
            "character_reinterpretation": {
                "attempts": char_attempts,
                "mix_count": mix_count,
                "iter": target_iter,
                "use_ai_prompt": (not use_raw_prompt),
                "top_k_preset_paths": char_run.get("best_paths", []),
                "preview_wav": char_run.get("preview_wav"),
                "preview_player_cmd": preview_play_cmd,
                "text2synth_cmd": char_run.get("text2synth_cmd"),
            },
            "ctag_fx": fx,
            "repro_cmds": repro,
        }
        _write_json(run_dir / "manifest.json", manifest)
        print("[OK] character-reinterpretation YAML:", char_run["latest_yaml"])
        print("[RUN] saved to:", str(run_dir))
        return

    # Transitional-character mode
    print(f"\n[Run] {mode_label(TRANSITIONAL_CHARACTER)}: prompt-consistent base + character reinterpretation blend -> CTAG-FX")
    transition_run = run_transitional_character(
        user_input,
        char_cfg,
        alpha=alpha,
        ctag_fx_dir="./ctag_fx",
        run_dir=run_dir,
        technical_prompts=technical_prompts,
    )
    repro = _build_repro_cmds(run_dir.name, ctag_fx_dir="./ctag_fx", ctag_fx_script="ctag_fx.py")
    if transition_run.get("character_reinterpretation"):
        repro["character_reinterpretation_deterministic"] = transition_run["character_reinterpretation"].get("text2synth_cmd")
    manifest = {
        "run_id": run_dir.name,
        "mode": TRANSITIONAL_CHARACTER,
        "mode_name": mode_label(TRANSITIONAL_CHARACTER),
        "router": routed,
        "user_prompt": user_input,
        "transitional_character": {"alpha": alpha, "mode_name": mode_label(TRANSITIONAL_CHARACTER)},
        "character_reinterpretation": {
            "mix_count": mix_count,
            "iter": target_iter,
            "use_ai_prompt": (not use_raw_prompt),
            "top_k_preset_paths": transition_run.get("character_reinterpretation", {}).get("best_paths", []),
            "text2synth_cmd": transition_run.get("character_reinterpretation", {}).get("text2synth_cmd"),
        },
        "ctag_fx": transition_run.get("ctag_fx"),
        "repro_cmds": repro,
    }
    _write_json(run_dir / "manifest.json", manifest)
    print("[OK] transitional-character YAML:", transition_run["yaml_path"])
    print("[RUN] saved to:", str(run_dir))


if __name__ == "__main__":
    interactive_main()
