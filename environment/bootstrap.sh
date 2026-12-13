#!/usr/bin/env bash
set -euo pipefail
ofm_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ofm_python="${OFM_PYTHON:-python3.11}"
ofm_venv="${OFM_VENV:-$ofm_root/.venv}"
"$ofm_python" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Python 3.11 required"'
"$ofm_python" -m venv "$ofm_venv"
"$ofm_venv/bin/python" -m pip install --no-deps -r "$ofm_root/environment/requirements-bbob.txt"
"$ofm_venv/bin/python" "$ofm_root/scripts/check_environment.py"
printf 'Activate with: source %q/bin/activate\n' "$ofm_venv"
printf 'Then: source %q/environment/activate.sh\n' "$ofm_root"
