#!/usr/bin/env bash
# NYUD-v2 ablations (paper Tables 3 and 5). Runs sequentially on 8 GPUs.
#   bash scripts/ablations.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# Table 3: Router / Synergy Composer / L_cf / Noise
bash scripts/train.sh NYUD --run-name abl-router            --no-composer --cf-weight 0 --noise-sigma0 0
bash scripts/train.sh NYUD --run-name abl-router-cf         --no-composer --noise-sigma0 0
bash scripts/train.sh NYUD --run-name abl-router-composer   --cf-weight 0 --noise-sigma0 0
bash scripts/train.sh NYUD --run-name abl-router-composer-cf    --noise-sigma0 0
bash scripts/train.sh NYUD --run-name abl-router-composer-noise --cf-weight 0

# Table 5: expert pools (S/D/V/A = SAM / DINOv2 / V-JEPA 2.1 / Depth Anything v2)
bash scripts/train.sh NYUD --run-name pool-sda  --experts sam,dinov2,depth_anything
bash scripts/train.sh NYUD --run-name pool-sdva --experts sam,dinov2,vjepa2_1,depth_anything
