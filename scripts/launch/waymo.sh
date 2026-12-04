#!/usr/bin/env bash
# Train the Waymo forecasting models (paper table "Forecasting on Waymo").
#
#   bash scripts/launch/waymo.sh [e2e|frozen] [sto|det] [hydra overrides]      default: e2e sto = DPC
#
# 36,000 steps, global batch 32: 4 GPUs x 8 (sto) or 2 GPUs x 16 (det).
#   cell          AP_L(16)   AP_L(Oracle)
#   frozen det    15.48      56.91
#   e2e    det    17.17      57.02
#   frozen sto    18.15      56.91
#   e2e    sto    19.87      57.98      (DPC)
# The detection head and the numbers come from eval_waymo.sh.
# Environment: WAYMO_ROOT, DINOV3_DIR, OUTPUT_DIR (default outputs).
set -euo pipefail
source "$(dirname "$0")/common.sh"
ENC=${1:-e2e} OBJ=${2:-sto}; shift $(($# < 2 ? $# : 2))
need WAYMO_ROOT DINOV3_DIR

case $ENC in
  e2e)    CELL=(model.encoder.trainable_backbone=true optimizer.backbone_lr_scale=0.1 trainer.cka_monitor=true
                model.encoder.backbone_grad_checkpointing=true) ;;
  frozen) CELL=(model.encoder.trainable_backbone=false optimizer.backbone_lr_scale=null trainer.cka_monitor=false
                model.encoder.backbone_grad_checkpointing=false) ;;
  *) echo "encoder must be e2e or frozen, got '$ENC'" >&2; exit 2 ;;
esac
case $OBJ in
  sto) GPUS=4; CELL+=(trainer.batch_size=8 model.z_objective=flow model.tau_weighting=flow model.tau_shift_alpha=13.0) ;;
  det) GPUS=2; CELL+=(trainer.batch_size=16 model.z_objective=regression model.tau_weighting=uniform_x
             model.tau_shift_alpha=8.0) ;;
  *) echo "objective must be sto or det, got '$OBJ'" >&2; exit 2 ;;
esac

NUM_GPUS=${NUM_GPUS:-$GPUS} bash scripts/train.sh \
  data=waymo_x5 model=dpc_waymo \
  data.num_workers=8 data.random_start=true data.frame_stride=1 data.hflip_prob=0.5 \
  data.emit_boxes=true data.emit_depth=true data.det_targets_grid=64 \
  model.encoder.identity_downsample=2 "model.encoder.feature_layers=[3,6,9,12]" \
  model.encoder.reinit_backbone_norm_affine=false model.encoder.resampler_grad_checkpointing=false \
  model.grad_checkpointing=true ++model.z_head_grad_checkpointing=null \
  model.use_fa4=true model.qk_norm=true model.qk_norm_cast_back=true \
  model.z_head_type=xattn model.z_head_width=1536 \
  model.task_hook=waymo model.task_hook_gamma=0 \
  model.skip_head=separate model.skip_cond_type=k_only model.skip_k_max=12 model.skip_k_norm=12 \
  model.lambda_skip=1.0 model.skip_head_depth=1 \
  optimizer.lr=2.0e-4 \
  trainer.max_steps=36000 trainer.save_every=6000 trainer.compile=true trainer.grad_assertions=true \
  trainer.eval_every=1500 "trainer.eval_modes=[world_model]" trainer.eval_modes_stride=1 \
  trainer.eval_loss_num_batches=32 trainer.eval_num_batches=4 \
  trainer.output_dir="$OUT_ROOT" trainer.run_name="waymo_${ENC}_$OBJ" trainer.notes="waymo_${ENC}_$OBJ" \
  "${CELL[@]}" "$@"
