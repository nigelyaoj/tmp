"""Build the local BBOB numerical sources. No pip package or network is needed."""
from pathlib import Path
import hashlib
import json
import os
import platform
import shlex
import subprocess
import tempfile
import fcntl

ROOT = Path(__file__).resolve().parent


def source_digest():
    digest = hashlib.sha256()
    files = [ROOT / "bbob.py", ROOT / "build.py", *sorted((ROOT / "native").rglob("*.hpp")), *sorted((ROOT / "native").rglob("*.cpp"))]
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def main():
    output = ROOT / "build"
    output.mkdir(exist_ok=True)
    with (output / ".compile.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        compiler = shlex.split(os.environ.get("CXX", "g++"))
        flags = ["-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared", "-ffp-contract=off", "-Wall", "-Wextra"]
        before = source_digest()
        with tempfile.TemporaryDirectory(dir=output) as directory:
            binary = Path(directory) / "libbbob_local.so"
            command = compiler + flags + [str(ROOT / "native/api.cpp"), "-o", str(binary)]
            subprocess.run(command, check=True)
            if source_digest() != before:
                raise RuntimeError("BBOB source changed during compilation; rebuild")
            metadata = {
                "implementation": "local-bbob-0.3.22-v1",
                "reference_version": "ioh 0.3.22",
                "source_sha256": before,
                "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "compiler": subprocess.check_output(compiler + ["--version"], text=True).splitlines()[0],
                "flags": flags,
                "platform": platform.platform(),
            }
            manifest = Path(directory) / "build.json"
            manifest.write_text(json.dumps(metadata, indent=2) + "\n")
            os.replace(binary, output / binary.name)
            os.replace(manifest, output / manifest.name)
        print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
