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

import os
import glob
import yaml
import math
import argparse
import numpy as np
import soundfile as sf
from scipy import signal

CTAG_DIAG = os.getenv("CTAG_DIAG", "0") == "1"

def _rms(x):
    x = np.asarray(x, dtype=np.float32)
    return float(np.sqrt(np.mean(x * x) + 1e-12))

def _peak(x):
    x = np.asarray(x, dtype=np.float32)
    return float(np.max(np.abs(x)) + 1e-12)

def _clip_rate(x, thr=0.999):
    x = np.asarray(x, dtype=np.float32)
    return float(np.mean(np.abs(x) >= thr))

def _dbfs(amp):
    return 20.0 * float(np.log10(max(float(amp), 1e-12)))

def diag_stats(label, x):
    if not CTAG_DIAG:
        return
    x = np.asarray(x, dtype=np.float32)
    dc = float(np.mean(x))
    rms = _rms(x)
    pk = _peak(x)
    crest = pk / max(rms, 1e-12)
    print(f"[DIAG] {label:>10} | DC={dc:+.5f} | RMS={_dbfs(rms):+6.2f} dBFS | Peak={_dbfs(pk):+6.2f} dBFS | Crest={crest:5.2f} | Clip%={100*_clip_rate(x):5.2f}")

def rms_dbfs(x: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, np.float32)
    r = float(np.sqrt(np.mean(x*x) + eps))
    return 20.0 * float(np.log10(max(r, eps)))

def apply_output_volume_db(x: np.ndarray, volume_db: float = 0.0) -> np.ndarray:

    x = np.asarray(x, dtype=np.float32)
    gain = 10.0 ** (volume_db / 20.0)
    return (x * gain).astype(np.float32)

def normalize_to_target_rms(
    x: np.ndarray,
    target_dbfs: float,
    ceiling_dbfs: float,
    label: str,
) -> tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=np.float32)
    current_dbfs = rms_dbfs(x)
    gain_db = float(target_dbfs) - current_dbfs

    peak_dbfs = _dbfs(_peak(x))
    safe_gain_db = float(ceiling_dbfs) - peak_dbfs
    gain_db = min(gain_db, safe_gain_db)

    y = apply_output_volume_db(x, volume_db=gain_db)
    if CTAG_DIAG:
        print(
            f"[DIAG] {label:>10} | target={target_dbfs:+6.2f} dBFS | "
            f"in={current_dbfs:+6.2f} dBFS | gain={gain_db:+6.2f} dB | "
            f"out={rms_dbfs(y):+6.2f} dBFS | peak={_dbfs(_peak(y)):+6.2f} dBFS"
        )
    return y.astype(np.float32), gain_db

# =========================================================
# Gain-range scaling knobs (capture-friendly headroom)
# - These scale the *mapping ranges* (in dB) without changing the 0..1 parameter meanings.
# - Recommended starting points:
#     MAIN_GAIN_SCALE = 0.70   # trims / drives / pre-EQ shelves / tone stack
#     POST_GAIN_SCALE = 0.85   # post-EQ gains / drive-into / high/low trims
# You can override via env vars:
#   CTAG_MAIN_GAIN_SCALE=0.65 CTAG_POST_GAIN_SCALE=0.85 python ctag_fx.py
# =========================================================
MAIN_GAIN_SCALE = float(os.getenv("CTAG_MAIN_GAIN_SCALE", "0.50"))
POST_TONE_SCALE = float(os.getenv("CTAG_POST_TONE_SCALE", "0.60"))      # post-EQ gains / tone shaping trims
POST_DRIVE_SCALE = float(os.getenv("CTAG_POST_DRIVE_SCALE", "0.35"))    # post 'drive-into' / saturation drive
EXPLORE_BOOST = max(0.0, min(1.0, float(os.getenv("CTAG_EXPLORE_BOOST", "0.5"))))

# Output-only RMS loudness normalization. Input level is intentionally untouched
# because it changes nonlinear drive/fuzz response and therefore the preset tone.
LOUDNORM_OUTPUT = os.getenv("CTAG_LOUDNORM_OUTPUT", "1") != "0"
OUTPUT_TARGET_RMS_DBFS = float(os.getenv("CTAG_OUTPUT_TARGET_RMS_DBFS", "-14.5"))
LOUDNORM_CEILING_DBFS = float(os.getenv("CTAG_LOUDNORM_CEILING_DBFS", "-1.0"))


# ============================================================
# Config
# ============================================================
INPUT_WAV =  "input.wav" #Insert your Audio Input file
OUTPUT_DIR = "outputs"
TARGET_SR = 48000
OVERSAMPLE = 4  # 1, 2, or 4 recommended
# Capture-friendly: deterministic noise
RNG_SEED = 0
_rng = np.random.default_rng(RNG_SEED)


# ============================================================
# Helpers: YAML parsing (robust for CTAG-style yaml with extra headers)
# ============================================================
def _safe_yaml_load_params(yaml_path: str) -> dict:
    """
    Many CTAG yaml files contain non-plain YAML objects before 'params:'.
    We parse only the 'params:' block.
    """
    with open(yaml_path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()

    idx = txt.find("\nparams:")
    if idx == -1:
        # sometimes it starts at beginning
        idx = txt.find("params:")
        if idx == -1:
            raise ValueError(f"Cannot find 'params:' block in {yaml_path}")

    params_txt = txt[idx:]  # from params: to end

    data = yaml.safe_load(params_txt)

    if not isinstance(data, dict) or "params" not in data:
        raise ValueError(f"Parsed YAML does not contain 'params' dict: {yaml_path}")

    return data["params"]


def _to_scalar(x):
    """Unwrap nested [0] batch dims, arrays/lists, etc. Return float."""
    while isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return 0.0
        x = x[0]
    try:
        return float(x)
    except Exception:
        return 0.0


def _get(params: dict, path: str, default=0.0):
    """
    path example: 'modules_adsr_1.attack'
    """
    keys = path.split(".")
    cur = params
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return _to_scalar(cur)


def _get_vec3(params: dict, path: str):
    """
    path example: 'modules_mixer.level'
    expected shape: [B][3] or [3]
    """
    cur = params
    for k in path.split("."):
        cur = cur[k]
    # unwrap batch if present
    if isinstance(cur, (list, tuple)) and len(cur) > 0 and isinstance(cur[0], (list, tuple, np.ndarray)):
        cur = cur[0]
    return [float(cur[i]) for i in range(3)]


def _get_mat5x4(params: dict, path: str):
    """
    path example: 'modules_mod_matrix.mod'
    expected: [B][5][4] or [5][4]
    """
    cur = params
    for k in path.split("."):
        cur = cur[k]
    if isinstance(cur, (list, tuple)) and len(cur) > 0 and isinstance(cur[0], (list, tuple, np.ndarray)):
        # could be [B][5][4] or [5][4]
        if len(cur) == 1 and isinstance(cur[0], (list, tuple, np.ndarray)):
            cur = cur[0]
        elif len(cur) >= 5 and isinstance(cur[0], (list, tuple, np.ndarray)) and len(cur[0]) == 4:
            pass
        else:
            cur = cur[0]
    mat = np.array(cur, dtype=np.float32)
    mat = mat.reshape(5, 4)
    return mat


# ============================================================
# Helpers: mapping functions
# ============================================================
def lerp(a, b, x):  # x in [0,1]
    return a + (b - a) * float(x)

def clamp01(x):
    return float(np.clip(float(x), 0.0, 1.0))

def curve01(x, gamma=1.8):
    return clamp01(x) ** float(gamma)

def edge_open(x, start=0.82):
    x = clamp01(x)
    start = clamp01(start)
    return float(np.clip((x - start) / max(1.0 - start, 1e-6), 0.0, 1.0))

def explore_curve(x, base_gamma=1.8, boost=0.0, edge_start=0.82):
    boost = clamp01(boost)
    y = curve01(x, gamma=lerp(base_gamma, 1.15, boost))
    e = edge_open(x, start=lerp(edge_start, 0.72, boost))
    return float(np.clip(y + lerp(0.0, 0.35, boost) * (e ** 2) * (1.0 - y), 0.0, 1.0))


def dc_block(x: np.ndarray, r: float = 0.9995) -> np.ndarray:
    """Causal-ish DC blocker (1-pole high-pass).
    y[n] = x[n] - x[n-1] + r*y[n-1]
    Implemented via IIR filter for speed and determinism.
    """
    return signal.lfilter([1.0, -1.0], [1.0, -float(r)], x).astype(np.float32)

def dc_servo(x: np.ndarray, pole: float = 0.9995) -> np.ndarray:
    """
    DC servo (leaky integrator). Unlike dc_block (differentiator HPF),
    it won't create edge spikes when removing DC after tanh.
    """
    x = np.asarray(x, dtype=np.float32)
    z = 0.0
    y = np.empty_like(x, dtype=np.float32)
    a = float(pole)
    b = 1.0 - a
    for i in range(len(x)):
        z = a * z + b * float(x[i])
        y[i] = float(x[i]) - z
    return y

def limiter_causal_sidechain(x: np.ndarray, sr: int, ceiling_db: float = -0.2,
                             attack_ms: float = 1.0, release_ms: float = 80.0,
                             sc_hpf_hz: float = 90.0) -> np.ndarray:
    # detector only
    b, a = butter_hpf(sr, sc_hpf_hz, order=1)
    det = apply_iir(np.asarray(x, np.float32), b, a)
    det = np.abs(det)

    ceiling = db_to_gain(ceiling_db)
    eps = 1e-12
    a_a = math.exp(-1.0 / (max(attack_ms, 0.01) * 1e-3 * sr))
    a_r = math.exp(-1.0 / (max(release_ms, 0.01) * 1e-3 * sr))

    env = 0.0
    y = np.empty_like(x, dtype=np.float32)
    for i in range(len(x)):
        v = max(float(det[i]), abs(float(x[i])))
        if v > env:
            env = a_a * env + (1.0 - a_a) * v
        else:
            env = a_r * env + (1.0 - a_r) * v

        xabs = abs(float(x[i]))
        g_inst = 1.0 if xabs <= ceiling else (ceiling / (xabs + eps))      # 즉시 피크 잡기
        g_env  = 1.0 if env  <= ceiling else (ceiling / (env  + eps))      # 엔벌로프 잡기
        g = min(g_inst, g_env)
        y[i] = float(x[i]) * g
    return y

def bipolar(x):  # x in [0,1] -> [-1,1]
    return -1.0 + 2.0 * float(x)

def hz_log(fmin, fmax, x):
    x = float(x)
    return float(np.exp(np.log(fmin) + x * (np.log(fmax) - np.log(fmin))))

def db_to_gain(db):
    return 10.0 ** (db / 20.0)

def rms(x):
    return float(np.sqrt(np.mean(x * x) + 1e-12))


# ============================================================
# Audio I/O + resampling
# ============================================================
def load_wav_mono(path, target_sr=48000):
    audio, sr = sf.read(path, always_2d=True)
    audio = audio.mean(axis=1).astype(np.float32)  # mono
    if sr != target_sr:
        # high-quality polyphase resample
        g = math.gcd(sr, target_sr)
        up = target_sr // g
        down = sr // g
        audio = signal.resample_poly(audio, up, down).astype(np.float32)
        sr = target_sr
    return audio, sr

def write_wav(path, audio, sr):
    audio = np.asarray(audio, dtype=np.float32)
    sf.write(path, audio, sr, subtype="PCM_24")


# ============================================================
# Simple biquad filters (RBJ cookbook)
# ============================================================
def biquad_peaking(sr, f0, Q, gain_db):
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * (f0 / sr)
    alpha = np.sin(w0) / (2 * Q)
    cosw0 = np.cos(w0)

    b0 = 1 + alpha * A
    b1 = -2 * cosw0
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * cosw0
    a2 = 1 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return b, a

def biquad_lowshelf(sr, f0, Q, gain_db):
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * (f0 / sr)
    alpha = np.sin(w0) / (2 * Q)
    cosw0 = np.cos(w0)
    sqrtA = np.sqrt(A)

    b0 = A * ((A + 1) - (A - 1) * cosw0 + 2 * sqrtA * alpha)
    b1 = 2 * A * ((A - 1) - (A + 1) * cosw0)
    b2 = A * ((A + 1) - (A - 1) * cosw0 - 2 * sqrtA * alpha)
    a0 = (A + 1) + (A - 1) * cosw0 + 2 * sqrtA * alpha
    a1 = -2 * ((A - 1) + (A + 1) * cosw0)
    a2 = (A + 1) + (A - 1) * cosw0 - 2 * sqrtA * alpha
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return b, a

def biquad_highshelf(sr, f0, Q, gain_db):
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * (f0 / sr)
    alpha = np.sin(w0) / (2 * Q)
    cosw0 = np.cos(w0)
    sqrtA = np.sqrt(A)

    b0 = A * ((A + 1) + (A - 1) * cosw0 + 2 * sqrtA * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * cosw0)
    b2 = A * ((A + 1) + (A - 1) * cosw0 - 2 * sqrtA * alpha)
    a0 = (A + 1) - (A - 1) * cosw0 + 2 * sqrtA * alpha
    a1 = 2 * ((A - 1) - (A + 1) * cosw0)
    a2 = (A + 1) - (A - 1) * cosw0 - 2 * sqrtA * alpha
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return b, a

def apply_iir(x, b, a):
    return signal.lfilter(b, a, x).astype(np.float32)

def butter_hpf(sr, cutoff_hz, order=2):
    cutoff_hz = max(5.0, min(cutoff_hz, sr * 0.45))
    b, a = signal.butter(order, cutoff_hz / (sr * 0.5), btype="highpass")
    return b.astype(np.float32), a.astype(np.float32)

def butter_lpf(sr, cutoff_hz, order=2):
    cutoff_hz = max(20.0, min(cutoff_hz, sr * 0.45))
    b, a = signal.butter(order, cutoff_hz / (sr * 0.5), btype="lowpass")
    return b.astype(np.float32), a.astype(np.float32)


# ============================================================
# Nonlinear stages (oversampled)
# ============================================================
def oversample(x, factor):
    if factor == 1:
        return x
    return signal.resample_poly(x, factor, 1).astype(np.float32)

def downsample(x, factor):
    if factor == 1:
        return x
    return signal.resample_poly(x, 1, factor).astype(np.float32)

def waveshaper_asym_tanh(x, drive_db, symmetry, hardness):
    """
    - drive_db: pre-gain into shaper
    - symmetry: -1..+1, introduces DC bias before shaping -> even harmonics
    - hardness: 0..1, controls tanh slope (soft->hard)
    """
    g = db_to_gain(drive_db)
    bias = lerp(0.05, 0.10, EXPLORE_BOOST) * symmetry
    k = lerp(1.0, lerp(4.5, 7.0, EXPLORE_BOOST), hardness)
    y = np.tanh(k * (g * x + bias))
    return y.astype(np.float32)

def fuzz_gated(x, drive_db, symmetry, hardness, morph):
    """
    morph 0..1 : smooth tanh -> gated fuzz
    """
    smooth = waveshaper_asym_tanh(x, drive_db, symmetry, hardness)
    # gated component: hard clip + gate-like transfer (STATIC, not input-level gate)
    g = db_to_gain(drive_db)
    k = lerp(2.0, lerp(7.0, 10.0, EXPLORE_BOOST), hardness)
    y = g * x
    y = np.clip(y, -1.0, 1.0)
    y = np.sign(y) * (np.abs(y) ** lerp(0.8, 0.25, morph))  # “velcro-ish”
    y = np.tanh(k * (y + lerp(0.04, 0.08, EXPLORE_BOOST) * symmetry))
    gated = y.astype(np.float32)
    return ((1 - morph) * smooth + morph * gated).astype(np.float32)


# ============================================================
# Post-EQ “curve basis” application (simple, stable approximation)
# ============================================================
def apply_post_eq_high(sr, x, center_hz, Q, gain_db, basis_weights, mag_ctrl, shape_ctrl):
    """
    basis_weights: dict with A..E weights (0..1)
    mag_ctrl: dict for magnitude (trim_db, drive_into_db, parallel, sat_mix, out_w)
    shape_ctrl: dict for shape (shelf_corner_hz, notch_hz, notch_Q, tilt_db_per_oct, morph)
    """
    y = x.copy()

    # drive into the band EQ (static gain)
    y = y * db_to_gain(mag_ctrl["drive_into_db"])
    y = y.astype(np.float32)

    # base peaking
    b, a = biquad_peaking(sr, center_hz, Q, gain_db)
    band = apply_iir(y, b, a)

    # basis curves (A..E)
    A = basis_weights["A"]
    B = basis_weights["B"]
    C = basis_weights["C"]
    D = basis_weights["D"]
    E = basis_weights["E"]

    # A: Air shelf
    b, a = biquad_highshelf(sr, shape_ctrl["shelf_corner_hz"], 0.707, lerp(0.0, +8.0, A))
    band = apply_iir(band, b, a)

    # B: Bright shelf (stronger)
    b, a = biquad_highshelf(sr, lerp(shape_ctrl["shelf_corner_hz"], min(sr*0.45, shape_ctrl["shelf_corner_hz"]*1.5), shape_ctrl["morph"]),
                            0.707, lerp(0.0, +10.0, B))
    band = apply_iir(band, b, a)

    # C: Bite peak
    bite_f = hz_log(2500.0, 7000.0, shape_ctrl["morph"])
    b, a = biquad_peaking(sr, bite_f, 1.2, lerp(0.0, +8.0, C))
    band = apply_iir(band, b, a)

    # D: Fizz cut via LPF
    if D > 1e-6:
        lpf_cut = hz_log(6000.0, 14000.0, 1.0 - D)
        b, a = butter_lpf(sr, lpf_cut, order=2)
        band = apply_iir(band, b, a)

    # E: Dark tilt (approx: mild low shelf up + high shelf down)
    tilt = shape_ctrl["tilt_db_per_oct"] * E
    if abs(tilt) > 1e-6:
        b, a = biquad_lowshelf(sr, 200.0, 0.707, +0.6 * tilt)
        band = apply_iir(band, b, a)
        b, a = biquad_highshelf(sr, 6000.0, 0.707, -0.6 * tilt)
        band = apply_iir(band, b, a)

    # notch
    if shape_ctrl["notch_Q"] > 0.6:
        b, a = biquad_peaking(sr, shape_ctrl["notch_hz"], shape_ctrl["notch_Q"], -lerp(0.0, 10.0, shape_ctrl["morph"]))
        band = apply_iir(band, b, a)

    # saturation mix (on band)
    if mag_ctrl["sat_mix"] > 1e-6:
        sat = np.tanh(2.5 * band).astype(np.float32)
        band = (1 - mag_ctrl["sat_mix"]) * band + mag_ctrl["sat_mix"] * sat

    # trim
    band = band * db_to_gain(mag_ctrl["trim_db"])

    # parallel mix + output weight
    out = (1 - mag_ctrl["parallel"]) * x + mag_ctrl["parallel"] * band
    out = (1 - mag_ctrl["out_w"]) * x + mag_ctrl["out_w"] * out
    return out.astype(np.float32)


def apply_post_eq_low(sr, x, center_hz, Q, gain_db, basis_weights, mag_ctrl, shape_ctrl):
    y = x.copy()
    y = y * db_to_gain(mag_ctrl["drive_into_db"])
    y = y.astype(np.float32)

    # base peaking
    b, a = biquad_peaking(sr, center_hz, Q, gain_db)
    band = apply_iir(y, b, a)

    A = basis_weights["A"]
    B = basis_weights["B"]
    C = basis_weights["C"]
    D = basis_weights["D"]
    E = basis_weights["E"]

    # A: Tight lowcut via HPF
    if A > 1e-6:
        hpf_cut = hz_log(40.0, 180.0, A)
        b, a = butter_hpf(sr, hpf_cut, order=2)
        band = apply_iir(band, b, a)

    # B: Warm body peak
    warm_f = hz_log(120.0, 350.0, shape_ctrl["morph"])
    b, a = biquad_peaking(sr, warm_f, 0.9, lerp(0.0, +8.0, B))
    band = apply_iir(band, b, a)

    # C: Thump low shelf
    b, a = biquad_lowshelf(sr, shape_ctrl["shelf_corner_hz"], 0.707, lerp(0.0, +10.0, C))
    band = apply_iir(band, b, a)

    # D: Boxy cut notch-ish
    box_f = hz_log(250.0, 550.0, shape_ctrl["morph"])
    b, a = biquad_peaking(sr, box_f, 1.8, -lerp(0.0, 10.0, D))
    band = apply_iir(band, b, a)

    # E: Loose low (wider low shelf)
    b, a = biquad_lowshelf(sr, 120.0, 0.5, lerp(0.0, +8.0, E))
    band = apply_iir(band, b, a)

    # notch
    if shape_ctrl["notch_Q"] > 0.6:
        b, a = biquad_peaking(sr, shape_ctrl["notch_hz"], shape_ctrl["notch_Q"], -lerp(0.0, 10.0, shape_ctrl["morph"]))
        band = apply_iir(band, b, a)

    # tilt (approx: low shelf vs high shelf)
    tilt = shape_ctrl["tilt_db_per_oct"]
    if abs(tilt) > 1e-6:
        b, a = biquad_lowshelf(sr, 180.0, 0.707, +0.6 * tilt)
        band = apply_iir(band, b, a)
        b, a = biquad_highshelf(sr, 3500.0, 0.707, -0.6 * tilt)
        band = apply_iir(band, b, a)

    # saturation mix
    if mag_ctrl["sat_mix"] > 1e-6:
        sat = np.tanh(2.2 * band).astype(np.float32)
        band = (1 - mag_ctrl["sat_mix"]) * band + mag_ctrl["sat_mix"] * sat

    # trim
    band = band * db_to_gain(mag_ctrl["trim_db"])

    # parallel mix + output weight
    out = (1 - mag_ctrl["parallel"]) * x + mag_ctrl["parallel"] * band
    out = (1 - mag_ctrl["out_w"]) * x + mag_ctrl["out_w"] * out
    return out.astype(np.float32)


# ============================================================
# CaptureMode mapping (v0.2) from YAML -> FX params
# ============================================================
def map_params_capture_v02(params: dict):
    drive1_amt = explore_curve(_get(params, "modules_vco_1.tuning"), base_gamma=1.9, boost=EXPLORE_BOOST)
    drive2_amt = explore_curve(_get(params, "modules_vco_2.tuning"), base_gamma=2.1, boost=EXPLORE_BOOST)
    post_hi_drive_amt = explore_curve(_get(params, "modules_lfo_1_amp_adsr.decay"), base_gamma=2.2, boost=EXPLORE_BOOST)
    post_lo_drive_amt = explore_curve(_get(params, "modules_lfo_2_amp_adsr.decay"), base_gamma=2.2, boost=EXPLORE_BOOST)
    post_hi_sat_amt = explore_curve(_get(params, "modules_lfo_1_amp_adsr.release"), base_gamma=2.4, boost=EXPLORE_BOOST)
    post_lo_sat_amt = explore_curve(_get(params, "modules_lfo_2_amp_adsr.release"), base_gamma=2.4, boost=EXPLORE_BOOST)

    # Keyboard
    in_trim_db = lerp(-18.0 * MAIN_GAIN_SCALE, +24.0 * MAIN_GAIN_SCALE, _get(params, "modules_keyboard.midi_f0"))
    out_trim_db = lerp(-24.0 * MAIN_GAIN_SCALE, +12.0 * MAIN_GAIN_SCALE, _get(params, "modules_keyboard.duration"))

    # Drives
    d1_db = lerp(0.0, lerp(48.0, 72.0, EXPLORE_BOOST) * MAIN_GAIN_SCALE, drive1_amt)
    d1_sym = bipolar(_get(params, "modules_vco_1.initial_phase"))
    d1_hard = _get(params, "modules_vco_1.mod_depth")

    d2_db = lerp(0.0, lerp(60.0, 96.0, EXPLORE_BOOST) * MAIN_GAIN_SCALE, drive2_amt)
    d2_sym = bipolar(_get(params, "modules_vco_2.initial_phase"))
    d2_hard = _get(params, "modules_vco_2.mod_depth")
    fuzz_morph = _get(params, "modules_vco_2.shape")

    # Mixer paths
    mix3 = _get_vec3(params, "modules_mixer.level")
    clean_db = lerp(-60.0, 0.0, mix3[0])
    drive_db = lerp(-60.0, 0.0, mix3[1])
    noise_db = lerp(-80.0, -20.0, mix3[2])  # noise path fixed

    # Pre-EQ (ADSR1)
    pre_hpf = hz_log(20.0, 350.0, _get(params, "modules_adsr_1.attack"))
    pre_lpf = hz_log(500.0, 20000.0, _get(params, "modules_adsr_1.decay"))
    pre_low_shelf_db = lerp(-24.0 * MAIN_GAIN_SCALE, +24.0 * MAIN_GAIN_SCALE, _get(params, "modules_adsr_1.sustain"))
    pre_high_shelf_db = lerp(-24.0 * MAIN_GAIN_SCALE, +24.0 * MAIN_GAIN_SCALE, _get(params, "modules_adsr_1.release"))
    pre_tilt = lerp(-12.0 * MAIN_GAIN_SCALE, +12.0 * MAIN_GAIN_SCALE, _get(params, "modules_adsr_1.alpha"))  # dB/oct proxy

    # Tone stack (ADSR2)
    bass_db = lerp(-24.0 * MAIN_GAIN_SCALE, +24.0 * MAIN_GAIN_SCALE, _get(params, "modules_adsr_2.attack"))
    mid_db = lerp(-24.0 * MAIN_GAIN_SCALE, +24.0 * MAIN_GAIN_SCALE, _get(params, "modules_adsr_2.decay"))
    treb_db = lerp(-24.0 * MAIN_GAIN_SCALE, +24.0 * MAIN_GAIN_SCALE, _get(params, "modules_adsr_2.sustain"))
    pres_db = lerp(-24.0 * MAIN_GAIN_SCALE, +24.0 * MAIN_GAIN_SCALE, _get(params, "modules_adsr_2.release"))
    scoop = _get(params, "modules_adsr_2.alpha")  # 0..1

    # Post EQ High base (LFO1)
    hi_center = hz_log(1200.0, 8000.0, _get(params, "modules_lfo_1.frequency"))
    hi_Q = lerp(0.3, 3.0, _get(params, "modules_lfo_1.initial_phase"))
    hi_gain = lerp(-12.0 * POST_TONE_SCALE, +12.0 * POST_TONE_SCALE, _get(params, "modules_lfo_1.mod_depth"))
    hi_basis = {
        "A": _get(params, "modules_lfo_1.sin"),
        "B": _get(params, "modules_lfo_1.tri"),
        "C": _get(params, "modules_lfo_1.sqr"),
        "D": _get(params, "modules_lfo_1.saw"),
        "E": _get(params, "modules_lfo_1.rsaw"),
    }

    # Post EQ Low base (LFO2)
    lo_center = hz_log(80.0, 900.0, _get(params, "modules_lfo_2.frequency"))
    lo_Q = lerp(0.3, 3.0, _get(params, "modules_lfo_2.initial_phase"))
    lo_gain = lerp(-12.0 * POST_TONE_SCALE, +12.0 * POST_TONE_SCALE, _get(params, "modules_lfo_2.mod_depth"))
    lo_basis = {
        "A": _get(params, "modules_lfo_2.sin"),
        "B": _get(params, "modules_lfo_2.tri"),
        "C": _get(params, "modules_lfo_2.sqr"),
        "D": _get(params, "modules_lfo_2.saw"),
        "E": _get(params, "modules_lfo_2.rsaw"),
    }

    # High magnitude (LFO1_amp_adsr)
    hi_mag = {
        "trim_db": lerp(-12.0 * POST_TONE_SCALE, +12.0 * POST_TONE_SCALE, _get(params, "modules_lfo_1_amp_adsr.attack")),
        "drive_into_db": lerp(0.0, lerp(18.0, 30.0, EXPLORE_BOOST) * POST_DRIVE_SCALE, post_hi_drive_amt),
        "parallel": _get(params, "modules_lfo_1_amp_adsr.sustain"),
        "sat_mix": lerp(0.0, lerp(0.15, 0.35, EXPLORE_BOOST), post_hi_sat_amt),
        "out_w": _get(params, "modules_lfo_1_amp_adsr.alpha"),
    }

    # High shape (LFO1_rate_adsr)
    hi_shape = {
        "shelf_corner_hz": hz_log(2000.0, 12000.0, _get(params, "modules_lfo_1_rate_adsr.attack")),
        "notch_hz": hz_log(4000.0, 10000.0, _get(params, "modules_lfo_1_rate_adsr.decay")),
        "notch_Q": lerp(0.5, 10.0, _get(params, "modules_lfo_1_rate_adsr.sustain")),
        "tilt_db_per_oct": lerp(-6.0, +6.0, _get(params, "modules_lfo_1_rate_adsr.release")),
        "morph": _get(params, "modules_lfo_1_rate_adsr.alpha"),
    }

    # Low magnitude (LFO2_amp_adsr)
    lo_mag = {
        "trim_db": lerp(-12.0 * POST_TONE_SCALE, +12.0 * POST_TONE_SCALE, _get(params, "modules_lfo_2_amp_adsr.attack")),
        "drive_into_db": lerp(0.0, lerp(18.0, 30.0, EXPLORE_BOOST) * POST_DRIVE_SCALE, post_lo_drive_amt),
        "parallel": _get(params, "modules_lfo_2_amp_adsr.sustain"),
        "sat_mix": lerp(0.0, lerp(0.15, 0.35, EXPLORE_BOOST), post_lo_sat_amt),
        "out_w": _get(params, "modules_lfo_2_amp_adsr.alpha"),
    }

    # Low shape (LFO2_rate_adsr)
    lo_shape = {
        "shelf_corner_hz": hz_log(80.0, 300.0, _get(params, "modules_lfo_2_rate_adsr.attack")),
        "notch_hz": hz_log(150.0, 600.0, _get(params, "modules_lfo_2_rate_adsr.decay")),
        "notch_Q": lerp(0.5, 10.0, _get(params, "modules_lfo_2_rate_adsr.sustain")),
        "tilt_db_per_oct": lerp(-6.0, +6.0, _get(params, "modules_lfo_2_rate_adsr.release")),
        "morph": _get(params, "modules_lfo_2_rate_adsr.alpha"),
    }

    # Mod matrix (kept; used as light offsets)
    W = _get_mat5x4(params, "modules_mod_matrix.mod")
    W = -1.0 + 2.0 * np.clip(W, 0.0, 1.0)  # bipolar

    # Define 4 input values m in [-1,1] using our re-interpreted roles:
    #   m0: ADSR1 -> PreEQ axis (tight/bright pre-shape)
    #   m1: ADSR2 -> ToneStack axis (mid-forward / presence)
    #   m2: LFO1  -> PostEQ High axis (bite/edge in highs)
    #   m3: LFO2  -> PostEQ Low axis (bloom/roundness in lows)
    #
    # Note: these are STATIC summaries (0..1 -> [-1,1]) to stay capture-friendly.
    a1_attack = np.clip(_get(params, "modules_adsr_1.attack"), 0.0, 1.0)
    a1_decay  = np.clip(_get(params, "modules_adsr_1.decay"), 0.0, 1.0)
    a1_sus    = np.clip(_get(params, "modules_adsr_1.sustain"), 0.0, 1.0)
    a1_rel    = np.clip(_get(params, "modules_adsr_1.release"), 0.0, 1.0)
    a1_alpha  = np.clip(_get(params, "modules_adsr_1.alpha"), 0.0, 1.0)

    a2_attack = np.clip(_get(params, "modules_adsr_2.attack"), 0.0, 1.0)
    a2_decay  = np.clip(_get(params, "modules_adsr_2.decay"), 0.0, 1.0)
    a2_sus    = np.clip(_get(params, "modules_adsr_2.sustain"), 0.0, 1.0)
    a2_rel    = np.clip(_get(params, "modules_adsr_2.release"), 0.0, 1.0)
    a2_alpha  = np.clip(_get(params, "modules_adsr_2.alpha"), 0.0, 1.0)

    l1_depth  = np.clip(_get(params, "modules_lfo_1.mod_depth"), 0.0, 1.0)
    l2_depth  = np.clip(_get(params, "modules_lfo_2.mod_depth"), 0.0, 1.0)

    # ADSR1 -> PreEQ axis (tight/bright pre-shape)
    #  - attack ~= HPF axis (tight)
    #  - sustain ~= low-shelf (warm/loose)  => invert for tightness
    #  - alpha ~= tilt/curve (bright/dark)
    pre_axis01 = np.clip(
        0.40 * a1_attack +
        0.15 * a1_decay  +
        0.10 * a1_rel    +
        0.20 * a1_alpha  +
        0.15 * (1.0 - a1_sus),
        0.0, 1.0
    )

    # ADSR2 -> ToneStack axis (mid-forward / presence)
    #  - decay ~= mids, release ~= presence (forward)
    #  - alpha ~= mid-scoop depth => invert for forwardness
    #  - attack ~= bass => invert a bit to avoid flub dominance
    tone_axis01 = np.clip(
        0.40 * a2_decay +
        0.25 * a2_rel   +
        0.15 * a2_sus   +
        0.10 * (1.0 - a2_alpha) +
        0.10 * (1.0 - a2_attack),
        0.0, 1.0
    )

    # LFO1 -> PostEQ High axis (bite/edge)
    #  - mod_depth controls hi gain directly
    #  - basis weights: C/D are "edgy", A/B are "smooth"
    hi_edge01 = np.clip(
        0.5 + 0.5 * (((hi_basis["C"] + hi_basis["D"]) * 0.5) - ((hi_basis["A"] + hi_basis["B"]) * 0.5)),
        0.0, 1.0
    )
    post_hi_axis01 = np.clip(0.60 * l1_depth + 0.40 * hi_edge01, 0.0, 1.0)

    # LFO2 -> PostEQ Low axis (bloom/roundness)
    lo_round01 = np.clip(
        0.5 + 0.5 * (((lo_basis["A"] + lo_basis["B"]) * 0.5) - ((lo_basis["C"] + lo_basis["D"]) * 0.5)),
        0.0, 1.0
    )
    post_lo_axis01 = np.clip(0.60 * l2_depth + 0.40 * lo_round01, 0.0, 1.0)

    m = np.array([
        bipolar(pre_axis01),
        bipolar(tone_axis01),
        bipolar(post_hi_axis01),
        bipolar(post_lo_axis01),
    ], dtype=np.float32)

    t = (W @ m).astype(np.float32)  # 5 targets offsets (raw can be ~[-4,+4])
    # Capture-friendly safety: limit modulation offsets
    t = np.clip(t, -1.0, 1.0)
    # Apply gentle offsets (small so it doesn't explode)
    d1_db += lerp(4.0, 8.0, EXPLORE_BOOST) * float(t[0])
    d2_db += lerp(4.0, 8.0, EXPLORE_BOOST) * float(t[1])
    d1_db = float(np.clip(d1_db, 0.0, lerp(28.0, 42.0, EXPLORE_BOOST)))
    d2_db = float(np.clip(d2_db, 0.0, lerp(34.0, 54.0, EXPLORE_BOOST)))
    pre_hpf *= float(np.clip(1.0 + 0.50 * t[2], 0.5, 2.0))
    hi_gain += 6.0 * float(t[3])
    noise_db += 12.0 * float(t[4])

    print("[DBG] m =", m)
    print("[DBG] t =", t)

    return {
        "in_trim_db": in_trim_db,
        "out_trim_db": out_trim_db,

        "drive1": {"db": d1_db, "sym": d1_sym, "hard": d1_hard},
        "drive2": {"db": d2_db, "sym": d2_sym, "hard": d2_hard, "morph": fuzz_morph},

        "mix": {"clean_db": clean_db, "drive_db": drive_db, "noise_db": noise_db},

        "pre_eq": {"hpf": pre_hpf, "lpf": pre_lpf, "low_shelf_db": pre_low_shelf_db, "high_shelf_db": pre_high_shelf_db, "tilt": pre_tilt},

        "tone_stack": {"bass_db": bass_db, "mid_db": mid_db, "treb_db": treb_db, "pres_db": pres_db, "scoop": scoop},

        "post_hi": {"center": hi_center, "Q": hi_Q, "gain_db": hi_gain, "basis": hi_basis, "mag": hi_mag, "shape": hi_shape},
        "post_lo": {"center": lo_center, "Q": lo_Q, "gain_db": lo_gain, "basis": lo_basis, "mag": lo_mag, "shape": lo_shape},
    }


# ============================================================
# FX chain (static; ToneX-friendly)
# ============================================================
def process_audio_capture_v02(x, sr, fx):
    # Input trim
    x = x.astype(np.float32)
    x = x * db_to_gain(fx["in_trim_db"])
    x = x.astype(np.float32)

    # --------------------------------------------------------
    # Pre-EQ (HPF/LPF + shelves + tilt approximation)
    # --------------------------------------------------------
    b, a = butter_hpf(sr, fx["pre_eq"]["hpf"], order=3)
    x_pre = apply_iir(x, b, a)

    b, a = butter_lpf(sr, fx["pre_eq"]["lpf"], order=3)
    x_pre = apply_iir(x_pre, b, a)

    b, a = biquad_lowshelf(sr, 120.0, 0.707, fx["pre_eq"]["low_shelf_db"])
    x_pre = apply_iir(x_pre, b, a)

    b, a = biquad_highshelf(sr, 4000.0, 0.707, fx["pre_eq"]["high_shelf_db"])
    x_pre = apply_iir(x_pre, b, a)

    # tilt (approx: low shelf vs high shelf)
    tilt = fx["pre_eq"]["tilt"]
    if abs(tilt) > 1e-6:
        b, a = biquad_lowshelf(sr, 180.0, 0.707, +0.6 * tilt)
        x_pre = apply_iir(x_pre, b, a)
        b, a = biquad_highshelf(sr, 4500.0, 0.707, -0.6 * tilt)
        x_pre = apply_iir(x_pre, b, a)

    # --------------------------------------------------------
    # Tone stack (simple 3-band + presence + mid scoop)
    # --------------------------------------------------------
    x_tone = x_pre.copy()
    # bass shelf
    b, a = biquad_lowshelf(sr, 120.0, 0.707, fx["tone_stack"]["bass_db"])
    x_tone = apply_iir(x_tone, b, a)
    # mid peak
    b, a = biquad_peaking(sr, 750.0, 2.2, fx["tone_stack"]["mid_db"])
    x_tone = apply_iir(x_tone, b, a)
    # treble shelf
    b, a = biquad_highshelf(sr, 2500.0, 0.707, fx["tone_stack"]["treb_db"])
    x_tone = apply_iir(x_tone, b, a)
    # presence shelf
    b, a = biquad_highshelf(sr, 4500.0, 0.707, fx["tone_stack"]["pres_db"])
    x_tone = apply_iir(x_tone, b, a)
    # mid scoop (negative peaking)
    scoop_db = -lerp(0.0, 24.0, fx["tone_stack"]["scoop"])
    b, a = biquad_peaking(sr, 650.0, 0.9, scoop_db)
    x_tone = apply_iir(x_tone, b, a)

    # --------------------------------------------------------
    # Drive stage 1 (oversampled)
    # --------------------------------------------------------
    x_os = oversample(x_tone, OVERSAMPLE)
    sr_os = sr * OVERSAMPLE
    d1 = fx["drive1"]
    y1 = waveshaper_asym_tanh(x_os, d1["db"], d1["sym"], d1["hard"])
    y1 = downsample(y1, OVERSAMPLE)
    y1 = dc_block(y1, r=0.9995)

    # --------------------------------------------------------
    # Drive stage 2 / fuzz (oversampled)
    # --------------------------------------------------------
    x2_os = oversample(y1, OVERSAMPLE)
    d2 = fx["drive2"]
    y2 = fuzz_gated(x2_os, d2["db"], d2["sym"], d2["hard"], d2["morph"])
    y2 = downsample(y2, OVERSAMPLE)
    y2 = dc_block(y2, r=0.9995)

    # --------------------------------------------------------
    # Post EQ: High band + Low band (static)
    # --------------------------------------------------------
    post_hi = fx["post_hi"]
    out_hi = apply_post_eq_high(
        sr, y2,
        post_hi["center"], post_hi["Q"], post_hi["gain_db"],
        basis_weights={
            "A": post_hi["basis"]["A"],
            "B": post_hi["basis"]["B"],
            "C": post_hi["basis"]["C"],
            "D": post_hi["basis"]["D"],
            "E": post_hi["basis"]["E"],
        },
        mag_ctrl=post_hi["mag"],
        shape_ctrl=post_hi["shape"],
    )

    post_lo = fx["post_lo"]
    out_lo = apply_post_eq_low(
        sr, out_hi,
        post_lo["center"], post_lo["Q"], post_lo["gain_db"],
        basis_weights={
            "A": post_lo["basis"]["A"],
            "B": post_lo["basis"]["B"],
            "C": post_lo["basis"]["C"],
            "D": post_lo["basis"]["D"],
            "E": post_lo["basis"]["E"],
        },
        mag_ctrl=post_lo["mag"],
        shape_ctrl=post_lo["shape"],
    )

    # --------------------------------------------------------
    # Noise path (static colored noise) + mix
    # --------------------------------------------------------
    noise_db = fx["mix"]["noise_db"]
    if noise_db <= -79.5:
      n = np.zeros_like(out_lo)
    else:
      n = _rng.standard_normal(len(out_lo)).astype(np.float32)
      b, a = butter_lpf(sr, 12000.0, order=1)
      n = apply_iir(n, b, a)
      n = n * db_to_gain(noise_db)

    clean_gain = db_to_gain(fx["mix"]["clean_db"])
    drive_gain = db_to_gain(fx["mix"]["drive_db"])

    # Clean path uses pre-tone signal (more “DI intact”)
    y_mix = (clean_gain * x_pre) + (drive_gain * out_lo) + n
    y_mix = y_mix.astype(np.float32)

    # Output trim
    y_mix = y_mix * db_to_gain(fx["out_trim_db"])

    # Soft clip
    y_mix = np.tanh(lerp(0.75, 1.0, EXPLORE_BOOST) * y_mix).astype(np.float32)
    diag_stats("post_tanh", y_mix)

    # >>> IMPORTANT: remove DC CREATED by tanh (this is the one your logs proved)
    y_mix = dc_servo(y_mix, pole=0.9995)
    diag_stats("post_dc1", y_mix)

    # Limiter (sidechain)
    y_before = y_mix
    print("[DBG] limiter in peak=", np.max(np.abs(y_mix)))
    y_mix = limiter_causal_sidechain(y_mix, sr, ceiling_db=-0.2, attack_ms=1.0, release_ms=80.0, sc_hpf_hz=90.0)
    diag_stats("post_lim", y_mix)
    print("[DBG] limiter out peak=", np.max(np.abs(y_mix)))

    if CTAG_DIAG:
        pre = _peak(y_before); post = _peak(y_mix)
        gr_db = _dbfs(post/max(pre,1e-12))
        print(f"[DIAG] limiterGR  | peak ratio={post/max(pre,1e-12):.3f} ({gr_db:+.2f} dB)")

    # Final output-only loudness normalization.
    if LOUDNORM_OUTPUT:
        y_mix, _ = normalize_to_target_rms(
            y_mix,
            target_dbfs=OUTPUT_TARGET_RMS_DBFS,
            ceiling_dbfs=LOUDNORM_CEILING_DBFS,
            label="out_norm",
        )

    return y_mix.astype(np.float32)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml", type=str, default=None, help="Path to YAML to render")
    parser.add_argument("--wav", type=str, default=None, help="Path to input WAV (optional)")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))

    # WAV
    wav_path = args.wav if args.wav is not None else os.path.join(here, INPUT_WAV)
    if not os.path.isabs(wav_path):
        wav_path = os.path.join(here, wav_path)
    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"Input wav not found: {wav_path}")

    # YAML (priority: --yaml > CURRENT.yaml if exists > newest *.yaml)
    if args.yaml is not None:
        yaml_path = args.yaml
        if not os.path.isabs(yaml_path):
            yaml_path = os.path.join(os.getcwd(), yaml_path)
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"YAML not found: {yaml_path}")
    else:
        current = os.path.join(here, "CURRENT.yaml")
        if os.path.exists(current):
            yaml_path = current
        else:
            yaml_candidates = sorted(
                glob.glob(os.path.join(here, "*.yaml")),
                key=lambda p: os.path.getmtime(p),
                reverse=True
            )
            if len(yaml_candidates) == 0:
                raise FileNotFoundError("No .yaml found in the script folder.")
            yaml_path = yaml_candidates[0]

    print(f"[INFO] Using WAV : {os.path.basename(wav_path)}")
    print(f"[INFO] Using YAML: {os.path.basename(yaml_path)}")

    params = _safe_yaml_load_params(yaml_path)
    fx = map_params_capture_v02(params)

    x, sr = load_wav_mono(wav_path, TARGET_SR)
    y = process_audio_capture_v02(x, sr, fx)

    out_dir = os.path.join(here, OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, f"output.wav")
    write_wav(out_path, y, sr)

    print(f"[OK] Wrote: {out_path}")
    print(f"[INFO] Input RMS: {rms(x):.6f} | Output RMS: {rms(y):.6f}")
    print(f"[INFO] Input RMS dBFS: {rms_dbfs(x):+.2f} | Output RMS dBFS: {rms_dbfs(y):+.2f}")


if __name__ == "__main__":
    main()
