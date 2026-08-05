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

import copy
import math
from pathlib import Path

import yaml


# =========================
# Fixed filenames (same folder)
# =========================
PROMPT_CONSISTENT_FILE = Path("prompt_consistent_source.yaml")
CHARACTER_REINTERPRETATION_FILE = Path("character_reinterpretation_source.yaml")
OUT_DIR = Path("alpha_sweep_yaml")
TRANSITIONAL_CHARACTER_MODE = "Transitional-Character FX Mode"

# 3 transitional-character variations (you can tweak later)
ALPHAS = [0.25, 0.50, 0.75]


# =========================
# Utilities
# =========================
def safe_float(x):
    try:
        # jax/numpy scalar 대응
        if hasattr(x, "item"):
            x = x.item()
        return float(x)
    except Exception:
        return None


def clamp01(x):
    return max(0.0, min(1.0, float(x)))


def blend_scalar(a, b, alpha):
    """Blend numbers if possible, else choose by alpha."""
    fa = safe_float(a)
    fb = safe_float(b)

    # numeric blend
    if fa is not None and fb is not None:
        return (1.0 - alpha) * fa + alpha * fb

    # non-numeric fallback (categorical/string/bool/etc.)
    # keep prompt-consistent values for lower alpha, character-reinterpretation values for higher alpha
    return b if alpha >= 0.5 else a


def blend_any(a, b, alpha):
    """Recursively blend dict/list/scalar."""
    # dict-dict: union keys and blend common keys
    if isinstance(a, dict) and isinstance(b, dict):
        out = {}
        keys = set(a.keys()) | set(b.keys())
        for k in keys:
            if k in a and k in b:
                out[k] = blend_any(a[k], b[k], alpha)
            elif k in a:
                out[k] = copy.deepcopy(a[k])
            else:
                out[k] = copy.deepcopy(b[k])
        return out

    # list-list: blend elementwise up to min length, then append remainder
    if isinstance(a, list) and isinstance(b, list):
        n = min(len(a), len(b))
        out = [blend_any(a[i], b[i], alpha) for i in range(n)]
        if len(a) > n:
            out.extend(copy.deepcopy(a[n:]))
        elif len(b) > n:
            out.extend(copy.deepcopy(b[n:]))
        return out

    # everything else -> scalar/categorical blend
    return blend_scalar(a, b, alpha)


def round_floats(obj, ndigits=6):
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, ndigits) for v in obj]
    if hasattr(obj, "item"):  # jax/numpy scalar -> python scalar
        try:
            obj = obj.item()
        except Exception:
            pass
    if isinstance(obj, float):
        if math.isfinite(obj):
            return round(obj, ndigits)
    return obj


def load_params_block(path: Path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    idx = text.find("\nparams:")
    if idx == -1:
        idx = text.find("params:")
    if idx == -1:
        raise ValueError(f"Cannot find 'params:' block in {path}")

    data = yaml.safe_load(text[idx:])
    if not isinstance(data, dict) or "params" not in data:
        raise ValueError(f"Parsed YAML does not contain a valid 'params' mapping: {path}")

    return {"params": data["params"]}


def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        # Some character-reinterpretation YAMLs include Python/JAX tags outside `params:`.
        # For alpha blending we only need the parameter tree.
        return load_params_block(path)


def save_yaml(path: Path, data):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def get_params(root):
    """
    Support both:
      - {"params": {...}}
      - {...}  (params at top level)
    """
    if isinstance(root, dict) and "params" in root and isinstance(root["params"], dict):
        return root["params"], True
    if isinstance(root, dict):
        return root, False
    raise ValueError("YAML root must be a dict or contain a dict under 'params'.")


# =========================
# Main
# =========================
def main():
    if not PROMPT_CONSISTENT_FILE.exists():
        raise FileNotFoundError(f"Missing {PROMPT_CONSISTENT_FILE}")
    if not CHARACTER_REINTERPRETATION_FILE.exists():
        raise FileNotFoundError(f"Missing {CHARACTER_REINTERPRETATION_FILE}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    prompt_root = load_yaml(PROMPT_CONSISTENT_FILE)
    character_root = load_yaml(CHARACTER_REINTERPRETATION_FILE)

    prompt_params, prompt_has_params_key = get_params(prompt_root)
    character_params, character_has_params_key = get_params(character_root)

    # Use prompt-consistent file as the output template/base (keeps metadata structure stable)
    for alpha in ALPHAS:
        alpha = clamp01(alpha)

        blended_params = blend_any(prompt_params, character_params, alpha)
        blended_params = round_floats(blended_params, ndigits=6)

        out_root = copy.deepcopy(prompt_root)

        if prompt_has_params_key:
            out_root["params"] = blended_params
        else:
            out_root = blended_params

        # Optional metadata for traceability
        if isinstance(out_root, dict):
            out_root.setdefault("_alpha_sweep_info", {})
            out_root["_alpha_sweep_info"] = {
                "mode": "transitional_character_replay",
                "mode_name": TRANSITIONAL_CHARACTER_MODE,
                "alpha": round(alpha, 4),
                "prompt_consistent_source": str(PROMPT_CONSISTENT_FILE.name),
                "character_reinterpretation_source": str(CHARACTER_REINTERPRETATION_FILE.name),
            }

        tag = f"{alpha:.2f}".replace(".", "p")
        out_path = OUT_DIR / f"transitional_alpha_{tag}.yaml"
        save_yaml(out_path, out_root)
        print(f"[OK] Wrote {out_path}")

    # Manifest for presentation / reproducibility
        outputs = []
        for a in ALPHAS:
            tag = f"{a:.2f}".replace(".", "p")
            outputs.append(str(OUT_DIR / f"transitional_alpha_{tag}.yaml"))

        manifest = {
            "mode_name": TRANSITIONAL_CHARACTER_MODE,
            "prompt_consistent_source": str(PROMPT_CONSISTENT_FILE.name),
            "character_reinterpretation_source": str(CHARACTER_REINTERPRETATION_FILE.name),
            "outdir": str(OUT_DIR),
            "alphas": [round(a, 4) for a in ALPHAS],
            "outputs": outputs,
        }
    save_yaml(OUT_DIR / "alpha_sweep_manifest.yaml", manifest)
    print(f"[OK] Wrote {OUT_DIR / 'alpha_sweep_manifest.yaml'}")


if __name__ == "__main__":
    main()
