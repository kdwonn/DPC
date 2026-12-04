#!/usr/bin/env bash
# Plan on RECON with the CEM protocol of NWM (paper table "Planning on RECON"), 100 planning tuples, 1 GPU.
#
#   bash scripts/launch/eval_recon.sh [run_dir] [plan_nav.py options]          default: $CKPT_DIR/recon
#
# The skip head predicts the last planned frame in one jump. All four cells of recon.sh use this command.
#   cell          ATE      RPE
#   frozen det    1.255    0.352
#   e2e    det    1.211    0.347
#   frozen sto    1.257    0.351
#   e2e    sto    1.164    0.340      (DPC)
# Environment: NAV_ROOT (holds recon/), DINOV3_DIR, CKPT_DIR (for the default run), OUTPUT_DIR (default outputs).
set -euo pipefail
source "$(dirname "$0")/common.sh"
need NAV_ROOT DINOV3_DIR
[ $# -gt 0 ] || need CKPT_DIR
RUN=$(realpath "${1:-$CKPT_DIR/recon}"); shift $(($# < 1 ? $# : 1))

"${PY[@]}" scripts/plan_nav.py --backend dpc --run-dir "$RUN" --rollout jump --datasets recon \
  --data-root "$NAV_ROOT" --split-root data/nav_splits --num-samples 80 --topk 5 --repeats 3 --opt-steps 1 \
  --num-steps 16 --seed 42 --bf16 --out "$OUT_ROOT/eval_recon/$(basename "$RUN")" "$@"
