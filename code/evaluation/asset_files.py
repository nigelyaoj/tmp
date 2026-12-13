"""File-level identity shared by the packager and the checkpoint sweep."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

FORMAT = "am-scaling-evaluation-assets-v1"
# Digest of the canonical manifest built from 233 and OOD300_V7_A/B/C.
MANIFEST_SHA256 = "2ccfee9a8bab367e9c02c27e2569dddd379ec7cecd153ca6bc6431b2ea7e97fa"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_bytes(files: dict[str, str]) -> bytes:
    manifest = {"format": FORMAT, "files": files}
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()


def assets_identity(assets: str | Path, verify: bool = True) -> str:
    root = Path(assets)
    raw = (root / "manifest.json").read_bytes()
    digest = sha256(raw)
    if digest != MANIFEST_SHA256:
        raise ValueError(f"Incorrect benchmark assets at {root}: manifest SHA-256 {digest}, expected {MANIFEST_SHA256}")
    if verify:
        for name, expected in json.loads(raw)["files"].items():
            if sha256((root / name).read_bytes()) != expected:
                raise ValueError(f"Benchmark asset hash mismatch: {name}")
    return digest
