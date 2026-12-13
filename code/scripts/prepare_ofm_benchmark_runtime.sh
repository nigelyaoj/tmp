#!/usr/bin/env bash
# Install the original Linux x86_64 runtime into a new directory on shared storage.
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 /shared/incoming/metabbo-runtime-20261128-py11.tar.zst /shared/envs/ofm-eval" >&2
  exit 2
fi
archive=$(realpath -- "$1")
dest=$(realpath -m -- "$2")
sha=fb697d23e8ed6d4f443f8b3b90b2762095200efe6b015aeb1825217653a37b7a
mkdir -p -- "$(dirname -- "$dest")"
exec 9>"$dest.ofm-install.lock"
flock -x 9
if [[ -f "$dest/.ofm-runtime-complete" && -x "$dest/venv/bin/python" ]] &&
   [[ $(cat "$dest/.ofm-runtime-complete") == "$sha" ]]; then
  printf 'Evaluation Python: %s/venv/bin/python\n' "$dest"
  exit 0
fi
if [[ -e "$dest" ]]; then
  if [[ -f "$dest/.ofm-runtime-installing" ]] && [[ $(cat "$dest/.ofm-runtime-installing") == "$sha" ]]; then
    # A previous process was interrupted. Keep all its files for diagnosis.
    mv -T -- "$dest" "$dest.interrupted.$(date +%s).$$"
  else
    echo "Destination exists and is not an OFM runtime this installer created: $dest" >&2
    exit 1
  fi
fi
[[ $(uname -sm) == "Linux x86_64" ]] || { echo "Archive requires x86_64 Linux" >&2; exit 1; }
# This archive contains executable code, native DSOs and symlinks. Trust only the pinned file.
actual=$(sha256sum "$archive" | cut -d' ' -f1)
[[ "$actual" == "$sha" ]] || {
  echo "Runtime does not match the archived release" >&2
  exit 1
}
mkdir -- "$dest"
printf '%s\n' "$sha" > "$dest/.ofm-runtime-installing"
# venv embeds its final absolute path. Preserve failed installs separately so
# the same command may be retried at the original destination.
trap 'rc=$?; if (( rc != 0 )); then failed="$dest.failed.$$"; mv -T -- "$dest" "$failed"; echo "Partial runtime saved at $failed" >&2; fi' EXIT
mkdir -- "$dest/tmp"
export TMPDIR="$dest/tmp"
tar --use-compress-program=zstd --no-same-owner -xf "$archive" -C "$dest"
# Use native/python for Torch/numpy/references, with the source control overlay on top.
"$dest/native/bin/python3.11" -m venv --without-pip --system-site-packages "$dest/venv"
py="$dest/venv/bin/python"
"$py" - "$dest" <<'PY'
import pathlib, site, sys
root = pathlib.Path(sys.argv[1])
site_dir = pathlib.Path(site.getsitepackages()[0])
(site_dir / "00-ofm-control-site.pth").write_text(
    "import sys; sys.path.insert(0," + repr(str(root / "control-site")) + ")\n")
PY
MUJOCO_GL=disable "$py" - <<'PY'
import json, sys
from importlib import metadata
from pathlib import Path
native = Path(sys.base_prefix)
assert sys.version_info[:3] == (3, 11, 5)
for name, size, want in json.loads((native.parent / "donor-files.json").read_text()):
    path = native / "lib/python3.11/site-packages" / name
    if path.stat().st_size != size:
        raise RuntimeError(f"Missing or incomplete runtime library: {name}")
import torch, ioh, xgboost, brax, jax, mujoco, dm_control
for name in ("torch", "ioh", "xgboost", "brax", "jax", "mujoco", "dm-control"):
    print(name, metadata.version(name))
PY
mv -- "$dest/.ofm-runtime-installing" "$dest/.ofm-runtime-complete"
printf 'Evaluation Python: %s\n' "$py"
