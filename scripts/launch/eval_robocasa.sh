#!/usr/bin/env bash
# Evaluate DPC-WAM on the 50 RoboCasa-365 target tasks, 50 episodes per task.
#
#   bash scripts/launch/eval_robocasa.sh [run_dir]                              default: $CKPT_DIR/wam_robocasa
#
# Success rate: Total 47.6, Atomic 82.8, Comp.-S 45.4, Comp.-U 10.4.
# 32 actions per plan, 10 Euler steps, raw weights (no EMA), checkpoint of step STEP. eval/robocasa/run_suite.sh holds
# the protocol and its other options. Run the command again to continue an interrupted evaluation.
# Environment: CKPT_DIR (for the default run), DINOV3_DIR, OPENWAM_CKPT, LANG_CACHE_DIR, GPUS (default "0"), STEP (default
# 200000), OUTPUT_DIR, and OXE_STATS if the run directory has no stats/ folder. The Python environment needs robocasa.
set -euo pipefail
source "$(dirname "$0")/common.sh"
need DINOV3_DIR OPENWAM_CKPT LANG_CACHE_DIR
[ $# -gt 0 ] || need CKPT_DIR
RUN=$(realpath "${1:-$CKPT_DIR/wam_robocasa}")
OUT=$OUT_ROOT/eval_robocasa/$(basename "$RUN")
STATS=$(stats_of "$RUN")

env RUN_DIR="$RUN" CKPT="$RUN/checkpoint-${STEP:-200000}" STATS_DIR="$STATS" OUT="$OUT" \
  PY="$("${PY[@]}" -c 'import sys; print(sys.executable)')" bash eval/robocasa/run_suite.sh
"${PY[@]}" eval/robocasa/pool.py "$OUT"
