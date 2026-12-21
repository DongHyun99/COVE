#!/usr/bin/env bash
# Evaluate a checkpoint on the validation split (single GPU).
#   bash scripts/evaluate.sh runs/cove-nyud_<stamp>/best_semantic_segmentation.pt [--save-dir preds/]
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT=${1:?usage: scripts/evaluate.sh <checkpoint> [args...]}
shift
uv run python -m cove.evaluate --checkpoint "$CKPT" --data-root "${DATA_ROOT:-/data1/MTL}" "$@"
