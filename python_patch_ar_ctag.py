"""Apply the Python 3.11 fixes required by the pinned A&R-CTAG packages."""

import sysconfig
from pathlib import Path


PATCHES = {
    "synthax/modules/lfos.py": (
        ("exponent: chex.Array = jnp.exp(1)", "exponent: float = 2.718281828459"),
    ),
    "hydra_plugins/hydra_ax_sweeper/config.py": (
        ("from dataclasses import dataclass", "from dataclasses import dataclass, field"),
        (
            "early_stop: EarlyStopConfig = EarlyStopConfig()",
            "early_stop: EarlyStopConfig = field(default_factory=EarlyStopConfig)",
        ),
        (
            "experiment: ExperimentConfig = ExperimentConfig()",
            "experiment: ExperimentConfig = field(default_factory=ExperimentConfig)",
        ),
        (
            "client: ClientConfig = ClientConfig()",
            "client: ClientConfig = field(default_factory=ClientConfig)",
        ),
        (
            "ax_config: AxConfig = AxConfig()",
            "ax_config: AxConfig = field(default_factory=AxConfig)",
        ),
    ),
}


def main():
    site_packages = Path(sysconfig.get_path("purelib"))
    updates = []
    # Check both packages before writing either file.
    for relative_path, replacements in PATCHES.items():
        path = site_packages / relative_path
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Install requirements.txt in this environment first.")

        original = path.read_text(encoding="utf-8")
        updated = original
        for old, new in replacements:
            if new in updated:
                continue
            if old not in updated:
                raise SystemExit(f"Unexpected content in {path}. Check the pinned package version.")
            updated = updated.replace(old, new)
        updates.append((path, original, updated))

    for path, original, updated in updates:
        if updated == original:
            print(f"Already patched: {path}")
            continue
        path.write_text(updated, encoding="utf-8")
        print(f"Patched: {path}")


if __name__ == "__main__":
    main()
