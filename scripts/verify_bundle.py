"""Check model identity, source preservation, LFS materialization, and results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from summarize_release import build_comparison, build_d10000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    root = args.repo.resolve()
    checks: dict[str, object] = {}
    backup = root / "results/raw/original_backup"
    original = json.loads((backup / "manifest.json").read_text())
    archives = list(backup.glob("*.tar.gz"))
    if len(archives) != 1 or sha256(archives[0]) != original["archive_sha256"]:
        raise ValueError("Original source archive hash mismatch")
    with tarfile.open(archives[0]) as archive:
        candidates = [m for m in archive.getmembers() if m.name.endswith("ofm_benchmark/highdim.py")]
        if len(candidates) != 1:
            raise ValueError("Expected exactly one original highdim.py")
        content = archive.extractfile(candidates[0]).read()
        if hashlib.sha256(content).hexdigest() != original["highdim_sha256"]:
            raise ValueError("Original highdim.py has changed")
    for path, expected in ((root / "code/ofm_benchmark/highdim_reference.py", original["highdim_sha256"]),
                           (backup / "original_fp32_run.py", original["fp32_run_sha256"])):
        if sha256(path) != expected:
            raise ValueError(f"Preserved source differs: {path}")
    checks["original_sources_preserved"] = True
    for path in root.rglob("*"):
        if (not path.is_file() or any(part in {".git", ".venv", ".cache", "scratch_tmp", "runs"}
                                      for part in path.relative_to(root).parts)):
            continue
        if path.suffix in {".pt", ".npy", ".so"} or path.name.endswith(".tar.gz"):
            with path.open("rb") as stream:
                if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise ValueError(f"LFS object not downloaded: {path.relative_to(root)}; run git lfs pull")
    if args.model:
        manifest = json.loads((root / "models/manifest.json").read_text())
        checkpoint = root / "models" / manifest["file"]
        if checkpoint.stat().st_size != manifest["bytes"] or sha256(checkpoint) != manifest["sha256"]:
            raise ValueError("Model identity check failed")
        checks["model_sha256"] = manifest["sha256"]
    build_comparison(root)
    build_d10000(root)
    summary = json.loads((root / "results/d10000/summary.json").read_text())
    checks["d10000"] = summary
    if args.require_complete and not summary["complete"]:
        raise ValueError(f"10000D remains incomplete: {summary['missing_functions']}")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
