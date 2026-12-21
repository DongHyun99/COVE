#!/usr/bin/env bash
# Train COVE with the paper recipe (8 GPUs x batch 4 = global batch 32).
#   bash scripts/train.sh NYUD   [extra cove.train args]   # 5,000 steps
#   bash scripts/train.sh PASCAL [extra cove.train args]   # 31,200 steps
# Environment: DATA_ROOT (default /data1/MTL, containing NYUDv2/ and PASCALContext/), GPUS (default 8).
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET=${1:?usage: scripts/train.sh NYUD|PASCAL [args...]}
shift
DATA_ROOT=${DATA_ROOT:-/data1/MTL}
GPUS=${GPUS:-8}

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
uv run torchrun --standalone --nproc_per_node="$GPUS" -m cove.train \
  --dataset "$DATASET" \
  --data-root "$DATA_ROOT" \
  --batch-size 4 \
  --run-name "cove-${DATASET,,}" \
  "$@"
