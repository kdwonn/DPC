#!/usr/bin/env bash
# Fine-tune the 660K DPC-WAM on DROID, for RoboLab.
#
#   bash scripts/launch/wam_robolab.sh [hydra overrides]
#
# 200,000 steps, 8 GPUs, batch 16 per GPU (128 global).
# Success rate: Total 24.7, Easy 22.8, Moderate 29.7, Complex 20.0 (eval_robolab.sh).
# Environment: CKPT_DIR (holds wam_660k/), DINOV3_DIR, OXE_ROOT, OXE_STATS, LANG_CACHE_DIR, OUTPUT_DIR.
set -euo pipefail
source "$(dirname "$0")/common.sh"
source scripts/launch/wam_common.sh
wam_finetune_args

NUM_GPUS=${NUM_GPUS:-8} bash scripts/train.sh "${WAM_ARGS[@]}" \
  "data.datasets=[droid]" data.weights=windows \
  data.epoch_size=3333248 scheduler.warmup_steps=5000 \
  trainer.max_steps=200000 trainer.eval_every=10000 trainer.save_every=10000 \
  trainer.run_name=wam_robolab trainer.notes=wam_robolab "$@"
