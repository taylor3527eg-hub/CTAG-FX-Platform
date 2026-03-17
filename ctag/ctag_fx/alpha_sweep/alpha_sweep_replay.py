import copy
import math
from pathlib import Path

import yaml


# =========================
# Fixed filenames (same folder)
# =========================
OBJ_FILE = Path("objective_source.yaml")
EXP_FILE = Path("exploratory_source.yaml")
OUT_DIR = Path("alpha_sweep_yaml")

# 3 hybrid variations (you can tweak later)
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
    # keep objective for lower alpha, exploratory for higher alpha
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
        # Some exploratory YAMLs include Python/JAX tags outside `params:`.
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
    if not OBJ_FILE.exists():
        raise FileNotFoundError(f"Missing {OBJ_FILE}")
    if not EXP_FILE.exists():
        raise FileNotFoundError(f"Missing {EXP_FILE}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    obj_root = load_yaml(OBJ_FILE)
    exp_root = load_yaml(EXP_FILE)

    obj_params, obj_has_params_key = get_params(obj_root)
    exp_params, exp_has_params_key = get_params(exp_root)

    # Use objective file as the output template/base (keeps metadata structure stable)
    for alpha in ALPHAS:
        alpha = clamp01(alpha)

        blended_params = blend_any(obj_params, exp_params, alpha)
        blended_params = round_floats(blended_params, ndigits=6)

        out_root = copy.deepcopy(obj_root)

        if obj_has_params_key:
            out_root["params"] = blended_params
        else:
            out_root = blended_params

        # Optional metadata for traceability
        if isinstance(out_root, dict):
            out_root.setdefault("_alpha_sweep_info", {})
            out_root["_alpha_sweep_info"] = {
                "mode": "hybrid_replay",
                "alpha": round(alpha, 4),
                "objective_source": str(OBJ_FILE.name),
                "exploratory_source": str(EXP_FILE.name),
            }

        tag = f"{alpha:.2f}".replace(".", "p")
        out_path = OUT_DIR / f"hybrid_alpha_{tag}.yaml"
        save_yaml(out_path, out_root)
        print(f"[OK] Wrote {out_path}")

    # Manifest for presentation / reproducibility
        outputs = []
        for a in ALPHAS:
            tag = f"{a:.2f}".replace(".", "p")
            outputs.append(str(OUT_DIR / f"hybrid_alpha_{tag}.yaml"))

        manifest = {
            "objective_source": str(OBJ_FILE.name),
            "exploratory_source": str(EXP_FILE.name),
            "outdir": str(OUT_DIR),
            "alphas": [round(a, 4) for a in ALPHAS],
            "outputs": outputs,
        }
    save_yaml(OUT_DIR / "alpha_sweep_manifest.yaml", manifest)
    print(f"[OK] Wrote {OUT_DIR / 'alpha_sweep_manifest.yaml'}")


if __name__ == "__main__":
    main()
