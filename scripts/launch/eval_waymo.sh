#!/usr/bin/env bash
# Evaluate a Waymo forecasting model (paper table "Forecasting on Waymo") on the full validation split.
#
#   bash scripts/launch/eval_waymo.sh [run_dir] [e2e|frozen] [sto|det] [waymo_benchmark.py options]
#                                                                             default: $CKPT_DIR/waymo e2e sto
#
# 4 context frames, 12 forecast frames, 10 Euler steps, 4 GPUs.
#   cell          AP_L(16)   AP_L(Oracle)     result key
#   frozen det    15.48      56.91            coco.Det_AP_large
#   e2e    det    17.17      57.02            coco.Det_AP_large
#   frozen sto    18.15      56.91            coco.Best_AP_large
#   e2e    sto    19.87      57.98            coco.Best_AP_large
# The oracle is coco.Oracle_AP_large. A det model commits to one future, a sto model is scored on the best of 16.
#
# The Plain-DETR head is trained first (10 epochs) unless HEAD names a head file. An e2e model needs a head of its own
# encoder. The frozen models share one head. A head records the run directory it belongs to, so a head of a run that
# was moved needs the option --allow-head-mismatch.
# Environment: WAYMO_ROOT, DINOV3_DIR, CKPT_DIR (for the default run), GPUS (default 0,1,2,3), HEAD, OUTPUT_DIR.
set -euo pipefail
source "$(dirname "$0")/common.sh"
need WAYMO_ROOT DINOV3_DIR
[ $# -gt 0 ] || need CKPT_DIR
RUN=$(realpath "${1:-$CKPT_DIR/waymo}") ENC=${2:-e2e} OBJ=${3:-sto}; shift $(($# < 3 ? $# : 3))
GPUS=${GPUS:-0,1,2,3}
OUT=$OUT_ROOT/eval_waymo/$(basename "$RUN")

case $ENC in
  e2e)    HEAD=${HEAD:-$OUT/head/head_epoch10.pt}
          HEAD_ARGS=(--run-dir "$RUN") ;;
  frozen) HEAD=${HEAD:-$OUT_ROOT/eval_waymo/frozen_head/head_epoch10.pt}
          HEAD_ARGS=(--feature-layers 3,6,9,12 --skip-oracle-eval --skip-final-fullval) ;;
  *) echo "encoder must be e2e or frozen, got '$ENC'" >&2; exit 2 ;;
esac
case $OBJ in
  sto) BENCH_ARGS=(--n-futures 16 --clip-batch 16) ;;
  det) BENCH_ARGS=(--clip-batch 64 --per-camera) ;;
  *) echo "objective must be sto or det, got '$OBJ'" >&2; exit 2 ;;
esac

if [ ! -f "$HEAD" ]; then
  mkdir -p "$(dirname "$HEAD")"
  IFS=, read -ra G <<< "$GPUS"
  CUDA_VISIBLE_DEVICES=$GPUS "${PY[@]}" -m torch.distributed.run --standalone --nproc_per_node=${#G[@]} \
    scripts/train_waymo_heads.py --data-roots "$(printf "$WAYMO_ROOT/shard%02d," {0..14})$WAYMO_ROOT/shard15" \
    --det-arch plaindetr --decoder-checkpoint --noise-std 0.0 --heads det --epochs 10 --hflip \
    --batch-clips 8 --detr-lr 2e-4 --eval-epochs 2,5,8 --eval-data-root "$WAYMO_ROOT/val" --eval-batch 24 \
    --save-every-steps 500 --resume --out "$HEAD" "${HEAD_ARGS[@]}"
fi

"${PY[@]}" scripts/waymo_benchmark.py --run-dir "$RUN" --head "$HEAD" --data-root "$WAYMO_ROOT/val" --split val \
  --heads det --future-batch 64 --num-steps 10 --seed 0 --gpus "$GPUS" --out "$OUT/benchmark" "${BENCH_ARGS[@]}" "$@"
