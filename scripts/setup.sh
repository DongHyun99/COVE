#!/usr/bin/env bash
# One-time setup: Python environment, V-JEPA 2.1 expert weights, cached task-instruction embeddings.
#   bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync

VJEPA=pretrained/vjepa2_1_vitb_dist_vitG_384.pt
if [[ ! -f "$VJEPA" ]]; then
  mkdir -p pretrained
  curl -L --fail -o "$VJEPA" https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt
fi

# Downloads sentence-transformers/all-mpnet-base-v2 once and caches the (T, 768) embeddings.
uv run python -m cove.instructions
