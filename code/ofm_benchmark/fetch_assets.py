"""Install the frozen benchmark data from the project's private GitHub Release."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .assets import MARKER, digest, unpack

REPOSITORY = "LiYichen99/scaling_law_AM"
RELEASE = "ofm-benchmark-assets-v1"
NAME = "benchmark-assets.tar.gz"
ARCHIVE_SHA = "cfb6a247b1add59ad005b7a97b66071cee4b16e378d2af68b5a01e211c9857cc"
MANIFEST_SHA = "56a0e0f09f63e9d9d3e58e5c8e20865dcb9f35726bdf1c2ad559e9133144c64f"
NATIVE_LIBRARY = "experiments/highdim_gpu/vendor/random_am_portable/benchmark/build/libbbob_local.so"


def credential():
    for name in ("GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(name):
            return os.environ[name]

    if shutil.which("gh"):
        result = subprocess.run(
            ["gh", "auth", "token", "--hostname", "github.com"], capture_output=True, text=True,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()

    if shutil.which("git"):
        result = subprocess.run(
            ["git", "-c", "credential.interactive=false", "credential", "fill"],
            input=f"protocol=https\nhost=github.com\npath={REPOSITORY}.git\n\n",
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "false"},
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                key, _, value = line.partition("=")
                if key == "password" and value:
                    return value
    raise RuntimeError(
        f"Use an authenticated gh CLI, HTTPS Git credential helper or GH_TOKEN "
        f"with read access to the private repository {REPOSITORY}."
    )


def api(endpoint, token, accept):
    request = Request(
        "https://api.github.com" + endpoint,
        headers={"Accept": accept, "User-Agent": "scaling-law-AM-eval"},
    )
    # Only the API host receives the token. The asset host uses a signed redirect.
    request.add_unredirected_header("Authorization", "Bearer " + token)
    return urlopen(request, timeout=120)


def fetch(directory):
    directory = directory.resolve()
    marker = directory / MARKER
    if directory.exists():
        if marker.is_file() and digest(marker) == MANIFEST_SHA and (directory / NATIVE_LIBRARY).is_file():
            print(f"[OFM] benchmark assets ready: {directory}", flush=True)
            return
        raise ValueError(f"Unexpected or incomplete assets directory: {directory}")

    token = credential()
    directory.parent.mkdir(parents=True, exist_ok=True)
    release_api = f"/repos/{REPOSITORY}/releases"
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".ofm-release-") as temp:
        archive = Path(temp) / NAME
        try:
            with api(f"{release_api}/tags/{RELEASE}", token, "application/vnd.github+json") as response:
                release = json.load(response)
            asset = next((item for item in release["assets"] if item["name"] == NAME), None)
            if asset is None:
                raise RuntimeError(f"{RELEASE} has no {NAME} asset")
            print(f"[OFM] downloading {NAME} ({asset['size']:,} bytes) from {REPOSITORY}", flush=True)
            sha = hashlib.sha256()
            endpoint = f"{release_api}/assets/{int(asset['id'])}"
            with api(endpoint, token, "application/octet-stream") as source, archive.open("xb") as dest:
                progress = 64 * 1024**2
                for block in iter(lambda: source.read(1024**2), b""):
                    sha.update(block)
                    dest.write(block)
                    if dest.tell() >= progress:
                        print(f"[OFM] downloaded {dest.tell() // 1024**2} MiB", flush=True)
                        progress += 64 * 1024**2
        except HTTPError as error:
            raise RuntimeError(
                f"GitHub Release download returned HTTP {error.code}. Check read access to {REPOSITORY}."
            ) from None
        if sha.hexdigest() != ARCHIVE_SHA or archive.stat().st_size != asset["size"]:
            raise ValueError("Incomplete or changed benchmark Release asset")
        unpack(archive, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    fetch(parser.parse_args().assets)
