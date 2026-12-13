#!/usr/bin/env bash
set -euo pipefail
usage() {
  cat <<'EOF'
Submit the paired OFM evaluation to Slurm (default 8 allocated GPUs, 12 CPUs/GPU).
  scripts/eval_ofm_pretrain_vs_rl.sh --pretrain-ckpt FILE --rl-ckpt FILE --out DIR [--assets-root DIR]
    [--gpus N] [--cpus-per-gpu N] [--python PATH] [--partition NAME] [--gpu-type a800]
    [--lanes N] [--control-lanes N] [--highdim-lanes N] [--synthetic-backend cuda|cpu] [--allocated]
Use --allocated inside an existing Slurm allocation. All paths must be shared by the nodes.
Re-submit with the same parameters and --out to resume completed batches.
EOF
}
original=("$@")
gpus=8 cpus=12 lanes=4 control_lanes=2 highdim_lanes=2 allocated=0
synthetic_backend=cuda
repo=${OFM_REPO:-$(cd "$(dirname "$0")/.." && pwd -P)}
managed="$repo/.ofm-eval"
python=${OFM_PYTHON:-python3}
if [[ -z "${OFM_PYTHON:-}" && -x "$managed/venv/bin/python" ]]; then python="$managed/venv/bin/python"; fi
assets="$managed/assets"
partition= gpu_type= pretrain= rl= out=
while (($#)); do
  case "$1" in
    --pretrain-ckpt) pretrain=$2; shift 2;;
    --rl-ckpt) rl=$2; shift 2;;
    --assets-root) assets=$2; shift 2;;
    --out) out=$2; shift 2;;
    --python) python=$2; shift 2;;
    --gpus) gpus=$2; shift 2;;
    --cpus-per-gpu) cpus=$2; shift 2;;
    --lanes) lanes=$2; shift 2;;
    --control-lanes) control_lanes=$2; shift 2;;
    --highdim-lanes) highdim_lanes=$2; shift 2;;
    --synthetic-backend) synthetic_backend=$2; shift 2;;
    --partition) partition=$2; shift 2;;
    --gpu-type) gpu_type=$2; shift 2;;
    --allocated) allocated=1; shift;;
    --help|-h) usage; exit;;
    *) usage >&2; exit 2;;
  esac
done
[[ -f "$pretrain" && -f "$rl" && -d "$assets" && -n "$out" ]] || { usage >&2; exit 2; }
[[ "$synthetic_backend" == cuda || "$synthetic_backend" == cpu ]] || { usage >&2; exit 2; }
for count in "$gpus" "$cpus" "$lanes" "$control_lanes" "$highdim_lanes"; do
  [[ "$count" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid resource count: $count" >&2; exit 2; }
done
gpu_spec=1
if [[ -n "$gpu_type" ]]; then gpu_spec="$gpu_type:1"; fi
if (( ! allocated )); then
  mkdir -p "$out/logs"
  opts=(--job-name=ofm-paired --ntasks="$gpus" --gpus-per-task="$gpu_spec" --cpus-per-task="$cpus"
        --output="$out/logs/%x-%j.log" --export="ALL,OFM_REPO=$repo")
  if [[ -n "$partition" ]]; then opts+=(--partition="$partition"); fi
  exec sbatch "${opts[@]}" "$repo/scripts/eval_ofm_pretrain_vs_rl.sh" "${original[@]}" --allocated
fi
: "${SLURM_JOB_ID:?--allocated requires an existing Slurm allocation}"
mkdir -p "$out"
exec 9>"$out/.coordinator.lock"
flock -n 9 || { echo "Another coordinator is active for $out" >&2; exit 1; }
export PYTHONPATH="$repo:$repo/pretrain/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=disable
"$python" -m ofm_benchmark.runner prepare --out "$out" --assets "$assets" --pretrain-ckpt "$pretrain" \
  --rl-ckpt "$rl" --lanes "$lanes" --control-lanes "$control_lanes" --highdim-lanes "$highdim_lanes" \
  --synthetic-backend "$synthetic_backend"
for stage in synthetic realworld control14 highdim control4; do
  waves=(all)
  if [[ "$stage" == control* ]]; then waves=(first remaining); fi
  for wave in "${waves[@]}"; do
    echo "[OFM] stage=$stage wave=$wave start=$(date -u +%FT%TZ) gpus=$gpus cpus_per_gpu=$cpus"
    srun --kill-on-bad-exit=1 --ntasks="$gpus" --cpus-per-task="$cpus" --cpu-bind=cores \
      --gpus-per-task="$gpu_spec" "$python" -m ofm_benchmark.runner worker --out "$out" \
      --stage "$stage" --wave "$wave" --cpus "$cpus"
  done
  "$python" -m ofm_benchmark.runner export --out "$out" --stage "$stage"
done
echo "[OFM] return directory: $out/all_summaries"
