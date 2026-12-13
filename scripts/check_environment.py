"""Verify the recorded runtime versions, including deliberate donor overrides."""
from __future__ import annotations

from importlib import metadata
import json
from pathlib import Path
import platform
import sys


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    if sys.version_info[:2] != (3, 11) or platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Recorded evaluation environment requires Linux x86_64 / Python 3.11")
    requirements = root / "environment/requirements-bbob.txt"
    checked = {}
    for line in requirements.read_text().splitlines():
        if not line or line.startswith(("#", "--")):
            continue
        name, version = line.split("==", 1)
        actual = metadata.version(name)
        if actual != version:
            raise RuntimeError(f"{name}: expected {version}, found {actual}")
        checked[name] = actual
    import torch
    print(json.dumps({"versions_match": True, "packages": len(checked), "torch": torch.__version__,
                      "cuda_available": torch.cuda.is_available(),
                      "recorded_dependency_deviations": json.loads(
                          (root / "environment/dependency_deviations.json").read_text())}, indent=2))


if __name__ == "__main__":
    main()
