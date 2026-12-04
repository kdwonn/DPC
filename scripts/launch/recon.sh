#!/usr/bin/env bash
# Train the RECON planning models (paper table "Planning on RECON").
#
#   bash scripts/launch/recon.sh [e2e|frozen] [sto|det] [hydra overrides]      default: e2e sto = DPC
#
# 72,000 steps, 1 GPU, batch 64.
#   cell          ATE      RPE
#   frozen det    1.255    0.352
#   e2e    det    1.211    0.347
#   frozen sto    1.257    0.351
#   e2e    sto    1.164    0.340      (DPC)
# The numbers come from eval_recon.sh.
# Environment: NAV_ROOT (holds recon/), DINOV3_DIR, OUTPUT_DIR (default outputs).
set -euo pipefail
source "$(dirname "$0")/common.sh"
ENC=${1:-e2e} OBJ=${2:-sto}; shift $(($# < 2 ? $# : 2))
need NAV_ROOT DINOV3_DIR

case $ENC in
  e2e)    CELL=(model.encoder.trainable_backbone=true optimizer.backbone_lr_scale=0.1) ;;
  frozen) CELL=(model.encoder.trainable_backbone=false optimizer.backbone_lr_scale=null) ;;
  *) echo "encoder must be e2e or frozen, got '$ENC'" >&2; exit 2 ;;
esac
case $OBJ in
  sto) CELL+=(model.z_objective=flow model.tau_weighting=flow) ;;
  det) CELL+=(model.z_objective=regression model.tau_weighting=uniform_x) ;;
  *) echo "objective must be sto or det, got '$OBJ'" >&2; exit 2 ;;
esac

NUM_GPUS=${NUM_GPUS:-1} bash scripts/train.sh \
  data=nav model=dpc_nav \
  data.datasets.0.data_folder="$NAV_ROOT/recon" data.num_workers=8 data.hflip_prob=0.5 \
  model.grad_checkpointing=true model.z_head_grad_checkpointing=false \
  model.encoder.backbone_grad_checkpointing=false model.encoder.resampler_grad_checkpointing=false \
  model.action_expert=separate model.tau_a_sampler=clean \
  model.skip_head=separate model.skip_k_max=8 model.skip_k_norm=32 model.lambda_skip=1.0 model.skip_head_depth=1 \
  optimizer.lr=2e-4 \
  trainer.batch_size=64 trainer.max_steps=72000 trainer.save_every=6000 trainer.compile=true \
  trainer.grad_assertions=true trainer.cka_monitor=true \
  trainer.eval_every=1500 "trainer.eval_modes=[world_model,jump]" trainer.eval_modes_stride=1 \
  trainer.eval_n_context_blocks=4 trainer.eval_loss_num_batches=32 trainer.eval_num_batches=4 \
  trainer.output_dir="$OUT_ROOT" trainer.run_name="recon_${ENC}_$OBJ" trainer.notes="recon_${ENC}_$OBJ" \
  "${CELL[@]}" "$@"
