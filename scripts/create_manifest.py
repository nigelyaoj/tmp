"""Hash the publication files and reject credential material before upload."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile


EXCLUDED = {".git", ".venv", ".cache", "scratch_tmp", "runs", "__pycache__"}
TOKEN_PATTERNS = (
    rb"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----",
    rb"gh[pousr]_[A-Za-z0-9]{30,}",
    rb"github_pat_[A-Za-z0-9_]{30,}",
    rb"hf_[A-Za-z0-9]{25,}",
    rb"AKIA[A-Z0-9]{16}",
)


def scan_text(data: bytes, label: str) -> None:
    if any(re.search(pattern, data) for pattern in TOKEN_PATTERNS):
        raise ValueError(f"Potential credential material in {label}; contents withheld")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.repo.resolve()
    inventory = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in EXCLUDED or part.startswith("._") for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {relative}")
        if not path.is_file() or path.name == "release_manifest.json":
            continue
        if path.suffix in {".pyc", ".lock", ".tmp"}:
            continue
        if path.name in {".env", "id_rsa", "id_ed25519", "credentials"}:
            raise ValueError(f"Credential-like filename: {relative}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(16 << 20), b""):
                digest.update(block)
        if path.stat().st_size < 8 << 20 and path.suffix not in {".so", ".npy", ".gz", ".pt"}:
            scan_text(path.read_bytes(), relative.as_posix())
        if path.name.endswith(".tar.gz"):
            with tarfile.open(path) as archive:
                for member in archive.getmembers():
                    if member.isfile() and member.size < 8 << 20 and not member.name.endswith((".pyc", ".so")):
                        scan_text(archive.extractfile(member).read(), f"{relative}:{member.name}")
        inventory.append({"file": relative.as_posix(), "bytes": path.stat().st_size,
                          "sha256": digest.hexdigest()})
    result = {"files": inventory, "file_count": len(inventory), "bytes": sum(r["bytes"] for r in inventory)}
    (root / "release_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"files": result["file_count"], "bytes": result["bytes"], "credential_pattern_scan": "passed"}))


if __name__ == "__main__":
    main()
