#!/usr/bin/env bash
# Fine-tune the 660K DPC-WAM on RoboTwin 2.0.
#
#   bash scripts/launch/wam_robotwin.sh <clean|full> [hydra overrides]
#
#   set     data                                     steps     success rate (eval_robotwin.sh)
#   clean   50 clean demos per task                  10,000    C->C 88.3, C->R 46.3
#   full    clean and 500 randomized demos per task  125,000   Full-C 92.9, Full-R 92.0
# 2 nodes x 8 GPUs, batch 16 per GPU (256 global). On every node set NUM_MACHINES=2, MACHINE_RANK, MAIN_PROCESS_IP, PORT.
# Whole frames are resized to 192x256, and the RoPE rows of each camera start where pretraining had them.
# Environment: CKPT_DIR (holds wam_660k/), ROBOTWIN_ROOT, DINOV3_DIR, OXE_ROOT, OUTPUT_DIR, and
#   OXE_STATS       holds robotwin_clean50/ or robotwin_full/: the two sets have different action statistics
#   LANG_CACHE_DIR  holds robotwin_clean50/ or robotwin_full/: the pools of instruction embeddings
set -euo pipefail
source "$(dirname "$0")/common.sh"
source scripts/launch/wam_common.sh
wam_finetune_args
need ROBOTWIN_ROOT
SET=${1:-}; shift $(($# < 1 ? $# : 1))
case $SET in
  clean) GROUP=robotwin_clean50 STEPS=10000  WARMUP=1000 EVERY=2000 ;;
  full)  GROUP=robotwin_full    STEPS=125000 WARMUP=5000 EVERY=12500 ;;
  *) echo "usage: wam_robotwin.sh <clean|full> [hydra overrides]" >&2; exit 2 ;;
esac

NUM_GPUS=${NUM_GPUS:-16} bash scripts/train.sh "${WAM_ARGS[@]}" \
  data.datasets=$GROUP data.weights=windows ++data.robotwin_root="$ROBOTWIN_ROOT" \
  data.stats_dir="$OXE_STATS/$GROUP" data.lang_cache_dir="$LANG_CACHE_DIR/$GROUP" data.language_rows=pool \
  "data.image_size=[192,256]" "model.encoder.image_size=[192,256]" ++model.rope_cam_row_stride=14 \
  data.val_samples_per_source=1024 data.epoch_size=6666496 scheduler.warmup_steps=$WARMUP \
  trainer.max_steps=$STEPS trainer.eval_every=$EVERY trainer.save_every=$EVERY \
  trainer.run_name="wam_robotwin_$SET" trainer.notes="wam_robotwin_$SET" "$@"
