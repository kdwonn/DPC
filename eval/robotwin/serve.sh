#!/usr/bin/env bash
# One DPC plan server for the RoboTwin client (run_robotwin.py): serve.sh <gpu> <port>
#
# The client names robotwin.<task> in every request, so one server serves all tasks; --source only picks the start-up
# spec. The evaluation uses unseen instructions, which no cache holds: the server encodes them live with google/umt5-xxl
# (from the Hugging Face cache, about 23 GB in fp32).
#
# Required: RUN_DIR (fine-tune run directory), CKPT (its checkpoint-<step>), LANG_CACHE_DIR, DINOV3_DIR.
# Optional: STATS_DIR (the statistics the run was trained with; default $RUN_DIR/stats), PY (python).
set -euo pipefail
GPU=${1:?usage: serve.sh <gpu> <port>}
PORT=${2:?usage: serve.sh <gpu> <port>}
: "${RUN_DIR:?set RUN_DIR}" "${CKPT:?set CKPT}" "${LANG_CACHE_DIR:?set LANG_CACHE_DIR}" "${DINOV3_DIR:?set DINOV3_DIR}"
STATS_DIR=${STATS_DIR:-$RUN_DIR/stats}
[ -d "$STATS_DIR/u80/chunk" ] || { echo "no action statistics in STATS_DIR=$STATS_DIR (want u80/chunk/)"; exit 2; }
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
CUDA_VISIBLE_DEVICES=$GPU exec "${PY:-python}" scripts/serve_u80_goals.py --run-dir "$RUN_DIR" --checkpoint "$CKPT" \
  --source robotwin.adjust_bottle --stats-dir "$STATS_DIR" --planner model --rh 2 --num-steps 10 --bf16 \
  --codec lerobot:30 --lang-cache-dir "$LANG_CACHE_DIR" --wire-hw 240,320 --port "$PORT" \
  --model-override use_fa4=false \
  --model-override "encoder.backbone_weights=$DINOV3_DIR/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
