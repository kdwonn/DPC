#!/usr/bin/env bash
# Fine-tune the 660K DPC-WAM on RoboCasa-365 (composite 80 %, atomic 20 % of the samples).
#
#   bash scripts/launch/wam_robocasa.sh [hydra overrides]
#
# 200,000 steps, 8 GPUs, batch 16 per GPU (128 global).
# Success rate: Total 47.6, Atomic 82.8, Comp.-S 45.4, Comp.-U 10.4 (eval_robocasa.sh).
# Environment: CKPT_DIR (holds wam_660k/), DINOV3_DIR, OXE_ROOT, OXE_STATS, LANG_CACHE_DIR, OPENWAM_CKPT, OUTPUT_DIR.
set -euo pipefail
source "$(dirname "$0")/common.sh"
source scripts/launch/wam_common.sh
need OPENWAM_CKPT
wam_finetune_args

NUM_GPUS=${NUM_GPUS:-8} bash scripts/train.sh "${WAM_ARGS[@]}" \
  "data.datasets=[robocasa365_composite,robocasa365_atomic]" \
  "data.weights={robocasa365_composite:0.8,robocasa365_atomic:0.2}" \
  data.epoch_size=3333248 scheduler.warmup_steps=5000 \
  trainer.max_steps=200000 trainer.eval_every=10000 trainer.save_every=10000 \
  trainer.run_name=wam_robocasa trainer.notes=wam_robocasa "$@"
