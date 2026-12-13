"""Record the actual runtime and pin the dependency closure needed for BBOB."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import torch


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def command_output(command: list[str]) -> dict:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        return {"command": command, "exit_code": result.returncode,
                "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except FileNotFoundError:
        return {"command": command, "available": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    root = args.repo.resolve()
    installed = {canonicalize_name(d.metadata["Name"]): d.version for d in metadata.distributions()}
    write_json(root / "environment/installed_packages.json", dict(sorted(installed.items())))
    pending = ["torch", "numpy", "triton", "scipy", "ioh", "tqdm", "setuptools", "packaging"]
    required: dict[str, str] = {}
    dependency_deviations: list[dict[str, str]] = []
    while pending:
        name = canonicalize_name(pending.pop())
        if name in required:
            continue
        distribution = metadata.distribution(name)
        required[name] = distribution.version
        for raw in distribution.requires or []:
            req = Requirement(raw)
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                installed_version = metadata.version(req.name)
                if req.specifier and not req.specifier.contains(installed_version, prereleases=True):
                    dependency_deviations.append({"package": name, "declared_requirement": raw,
                                                  "actual_version": installed_version})
                pending.append(req.name)
    lines = ["# Exact installed closure for BBOB evaluation; Linux x86_64, Python 3.11.",
             "# Install via bootstrap.sh (--no-deps); declared dependency deviations are recorded separately.",
             "--extra-index-url https://download.pytorch.org/whl/cu124"]
    lines += [f"{name}=={version}" for name, version in sorted(required.items())]
    (root / "environment/requirements-bbob.txt").write_text("\n".join(lines) + "\n")
    write_json(root / "environment/dependency_deviations.json", dependency_deviations)
    write_json(root / "environment/runtime.json", {
        "captured_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "python_implementation": platform.python_implementation(), "platform": platform.platform(),
        "machine": platform.machine(), "glibc": platform.libc_ver(), "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "gpu": command_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"]),
        "compiler": command_output(["g++", "--version"]), "nvcc": command_output(["nvcc", "--version"]),
        "git_lfs": command_output(["git", "lfs", "version"]),
        "scope": "Package inventory plus exact BBOB dependency closure; not a copied full virtual environment.",
        "declared_dependency_deviations": dependency_deviations,
    })
    checkpoint = root / "models/checkpoint_epoch_001.pt"
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    expected = "4040cad30cf3e645d17a1aa3ecd0c2757d453fb8f21677aefe833d0d0582e057"
    if digest.hexdigest() != expected:
        raise ValueError("Checkpoint SHA256 differs from the verified experiment checkpoint")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    tensors = saved["model"]
    dtype_counts = Counter()
    for tensor in tensors.values():
        dtype_counts[str(tensor.dtype)] += tensor.numel()
    write_json(root / "models/config.json", saved["config"])
    write_json(root / "models/manifest.json", {
        "file": checkpoint.name, "bytes": checkpoint.stat().st_size, "sha256": digest.hexdigest(),
        "format": saved.get("format"), "model_state_elements_by_dtype": dict(dtype_counts),
        "inference_amp_dtype": saved["config"]["train"]["amp_dtype"],
        "checkpoint_name": "OFM 512M E1", "original_file_preserved": True,
    })
    print(json.dumps({"required_packages": len(required), "checkpoint_sha256": digest.hexdigest(),
                      "state_elements_by_dtype": dict(dtype_counts)}))


if __name__ == "__main__":
    main()
