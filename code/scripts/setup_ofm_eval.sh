#!/usr/bin/env bash
# Online setup for a shared Linux A800 cluster; no prebuilt environment archive.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd -P)
if [[ "${1:-}" == "--help" ]]; then
  echo 'Usage: bash scripts/setup_ofm_eval.sh [shared install directory, default .ofm-eval in the checkout]'
  exit 0
fi
[[ $# -le 1 && $(uname -sm) == 'Linux x86_64' ]] || { echo 'Expected a Linux x86_64 cluster and at most one directory.' >&2; exit 2; }
root=$(realpath -m -- "${1:-$repo/.ofm-eval}")
mkdir -p -- "$root"
exec 9>"$root/.ofm-setup.lock"
flock -x 9
if [[ ! -f "$root/.ofm-online-setup" ]]; then
  for part in venv control; do
    [[ ! -e "$root/$part" ]] || { echo "Existing unmanaged $root/$part. Choose a fresh setup directory." >&2; exit 1; }
  done
  touch "$root/.ofm-online-setup"
fi
mkdir -p "$root/tmp" "$root/tools"
export TMPDIR="$root/tmp" UV_CACHE_DIR="${UV_CACHE_DIR:-$root/cache}" UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$root/python}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
bootstrap=${BOOTSTRAP_PYTHON:-python3}
if command -v uv >/dev/null 2>&1; then
  uv=$(command -v uv)
else
  uv="$root/tools/uv"
  if [[ ! -x "$uv" ]]; then
    echo '[OFM] installing uv from PyPI'
    wheel="$root/tmp/uv-0.9.11.whl"
    curl --fail --location --retry 3 --output "$wheel" \
      https://files.pythonhosted.org/packages/73/da/2597becbc0fcbb59608d38fda5db79969e76dedf5b072f0e8564c8f0628b/uv-0.9.11-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
    printf '%s  %s\n' e97906ca1b90dac91c23af20e282e2e37c8eb80c3721898733928a295f2defda "$wheel" | sha256sum -c -
    "$bootstrap" - "$wheel" "$uv" <<'PY'
import os, shutil, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    member, = [n for n in z.namelist() if n.endswith(".data/scripts/uv")]
    tmp=sys.argv[2]+".tmp"
    with z.open(member) as src, open(tmp,"wb") as dst:
        shutil.copyfileobj(src,dst)
    os.chmod(tmp,0o755)
    os.replace(tmp,sys.argv[2])
PY
  fi
fi
deps="$repo/ofm_benchmark/dependencies"
for pair in venv:policy control:control; do
  name=${pair%:*}
  req="$deps/${pair#*:}.txt"
  if [[ ! -x "$root/$name/bin/python" ]]; then
    "$uv" venv --python 3.11 "$root/$name"
  fi
  echo "[OFM] installing $name dependencies"
  "$uv" pip install --python "$root/$name/bin/python" --index-url "${OFM_PYPI_URL:-https://pypi.org/simple}" -r "$req"
  "$uv" pip check --python "$root/$name/bin/python"
done
cd "$repo"
"$root/venv/bin/python" - <<'PY'
import torch, ioh, numpy, scipy, xgboost
assert torch.__version__ == "2.6.0+cu124",torch.__version__
print(f"[OFM] torch={torch.__version__} CUDA={torch.version.cuda} IOH and XGBoost ready")
PY
MUJOCO_GL=disable JAX_PLATFORMS=cpu "$root/control/bin/python" - <<'PY'
import brax, jax, mujoco
from dm_control import suite
e=suite.load("cartpole","balance",task_kwargs={"random":0})
e.reset()
e.step([0.0])
print(f"[OFM] JAX={jax.__version__} MuJoCo={mujoco.__version__} cartpole ready")
PY
"$root/venv/bin/python" -m ofm_benchmark.fetch_assets "$root/assets"
printf '[OFM] ready\n  --python %s/venv/bin/python\n  --assets-root %s/assets\n' "$root" "$root"
