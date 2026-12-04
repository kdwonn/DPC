#!/usr/bin/env bash
# Closed-loop RoboCasa-365 evaluation of a DPC-WAM fine-tune: 50 episodes per task (scene seeds 0-49), split pretrain,
# the task's official horizon. Suites: atomic (18 tasks), composite_seen (16), composite_unseen (16); the task lists are
# the tasks_<suite>.tsv files beside this script, longest horizon first.
#
# Each task runs in two passes, seeds 0-29 and seeds 30-49, because the released numbers were measured that way. Pool
# them with:  python eval/robocasa/pool.py <OUT>
#
#   RUN_DIR=$CKPT_DIR/wam_robocasa CKPT=$CKPT_DIR/wam_robocasa/checkpoint-200000 OUT=outputs/robocasa_eval \
#     GPUS="0 1 2 3" bash eval/robocasa/run_suite.sh
#
# Run it from the environment that has robocasa installed (see the header of eval/robocasa/robocasa_benchmark.py).
# Re-run safe: a task with a complete results.json is skipped. A task that fails is logged and not retried.
#
# Required: RUN_DIR (with .hydra/config.yaml), CKPT, OUT, LANG_CACHE_DIR, OPENWAM_CKPT (normalization statistics of
#   OpenWAM-Alpha-Sim-RoboCasa365), DINOV3_DIR.
# Optional: STATS_DIR (u80/ and keep/ statistics; default $RUN_DIR/stats), GPUS ("0"), SUITES (all three), PASSES
#   ("0:30 30:20" = <first seed>:<episodes>), N_ENVS (8), PY (python), EXTRA_ARGS, DRY=1 (print the commands only).
#
# --lang auto encodes an instruction that is not in the language cache with umT5-XXL (google/umt5-xxl from the Hugging
# Face cache, about 23 GB in fp32). The released atomic numbers used --lang cache (no live encoder) for seeds 0-29, with
# a cache that held every instruction of these episodes; set LANG_MODE=cache if yours does.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

: "${RUN_DIR:?set RUN_DIR to the fine-tune run directory}" "${CKPT:?set CKPT to its checkpoint-<step> directory}"
: "${OUT:?set OUT to the output directory}" "${LANG_CACHE_DIR:?set LANG_CACHE_DIR to the language cache root}"
: "${DINOV3_DIR:?set DINOV3_DIR to the directory of the DINOv3 .pth files}"
: "${OPENWAM_CKPT:?set OPENWAM_CKPT to the OpenWAM-Alpha-Sim-RoboCasa365 directory}"
STATS_DIR=${STATS_DIR:-$RUN_DIR/stats}
[ -d "$STATS_DIR/u80/chunk" ] || { echo "no action statistics in STATS_DIR=$STATS_DIR (want u80/chunk/)"; exit 2; }
export LANG_CACHE_DIR OPENWAM_CKPT DINOV3_DIR
read -r -a gpus <<< "${GPUS:-0}"
SUITES=${SUITES:-"atomic composite_seen composite_unseen"}
PASSES=${PASSES:-"0:30 30:20"}
PY=${PY:-python}

complete() {   # <results.json>
  "$PY" -c "import json, sys; r = json.load(open(sys.argv[1])); sys.exit(r['n_episodes_done'] < r['n_episodes_target'])" \
    "$1" 2>/dev/null
}

run_task() {   # <gpu> <suite> <task> <first seed> <episodes>
  local gpu=$1 suite=$2 task=$3 seed=$4 n=$5
  local out="$OUT/seed$seed/$suite/$task" chunk=robocasa365_composite rc=0
  if [ "$suite" = atomic ]; then chunk=robocasa365_atomic; fi
  if complete "$out/results.json"; then echo "skip seed$seed/$suite/$task (complete)"; return 0; fi
  # shellcheck disable=SC2206
  local cmd=("$PY" eval/robocasa/robocasa_benchmark.py --run-dir "$RUN_DIR" --checkpoint "$CKPT" --task "$task"
    --rh 2 --context-blocks 1 --n-episodes "$n" --n-envs "${N_ENVS:-8}" --num-steps 10 --obs-codec lerobot:30
    --seed "$seed" --split pretrain --lang "${LANG_MODE:-auto}" --lang-cache-dir "$LANG_CACHE_DIR"
    --model-override "encoder.backbone_weights=$DINOV3_DIR/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
    --bf16 --model-override use_fa4=false --chunk-source "$chunk" --chunk-stats-dir "$STATS_DIR" --chunk-decode live
    --video-every 10 --out "$out" --gpu 0 ${EXTRA_ARGS:-})
  if [ "${DRY:-0}" = 1 ]; then echo "CUDA_VISIBLE_DEVICES=$gpu ${cmd[*]}"; return 0; fi
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=$gpu "${cmd[@]}" > "$out/run.log" 2>&1 || rc=$?
  echo "[$(date +%T)] gpu $gpu seed$seed/$suite/$task exit $rc"
}

worker() {   # <index into gpus>: every ng-th cell, dealt in snake order so that long tasks spread over the GPUs
  local w=$1 ng=${#gpus[@]} i=0 p suite pass task horizon
  for suite in $SUITES; do
    for pass in $PASSES; do
      while IFS=$'\t' read -r task horizon <&3; do
        [ "$task" = task ] && continue
        p=$((i % (2 * ng))); i=$((i + 1))
        if [ "$p" -ge "$ng" ]; then p=$((2 * ng - 1 - p)); fi
        if [ "$p" = "$w" ]; then run_task "${gpus[$w]}" "$suite" "$task" "${pass%%:*}" "${pass##*:}" < /dev/null; fi
      done 3< "eval/robocasa/tasks_$suite.tsv"
    done
  done
}

for s in $SUITES; do [ -f "eval/robocasa/tasks_$s.tsv" ] || { echo "unknown suite $s"; exit 2; }; done
pids=()
for w in "${!gpus[@]}"; do worker "$w" & pids+=($!); done
wait "${pids[@]}"
echo "done; pool the episodes with: $PY eval/robocasa/pool.py $OUT"
