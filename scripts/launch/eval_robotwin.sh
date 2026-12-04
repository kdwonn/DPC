#!/usr/bin/env bash
# Evaluate DPC-WAM on RoboTwin 2.0: 50 tasks, clean and randomized scenes, 100 episodes each, unseen instructions.
#
#   bash scripts/launch/eval_robotwin.sh <clean|full> [run_dir]                 default: $CKPT_DIR/wam_robotwin_<set>
#
#   set     clean scenes   randomized scenes
#   clean   88.3           46.3               (C->C, C->R)
#   full    92.9           92.0               (Full-C, Full-R)
# 32 actions per plan, 10 Euler steps, raw weights (no EMA). Each GPU runs one plan server and CLIENTS simulators.
# Finished tasks are skipped when the command is run again.
# Environment: ROBOTWIN_DIR (the RoboTwin checkout), ROBOTWIN_PYTHON (its python), CKPT_DIR (for the default run),
# DINOV3_DIR, LANG_CACHE_DIR, GPUS (default "0"), CLIENTS (per GPU, default 2), PORT (default 5570), OUTPUT_DIR, and
# OXE_STATS (holds robotwin_clean50/ or robotwin_full/) if the run directory has no stats/ folder. Instructions missing
# in the cache are encoded with umT5-XXL inside the server.
set -euo pipefail
source "$(dirname "$0")/common.sh"
SET=${1:-}
case $SET in
  clean) GROUP=robotwin_clean50 ;;
  full)  GROUP=robotwin_full ;;
  *) echo "usage: eval_robotwin.sh <clean|full> [run_dir]" >&2; exit 2 ;;
esac
need ROBOTWIN_DIR ROBOTWIN_PYTHON DINOV3_DIR LANG_CACHE_DIR
[ $# -gt 1 ] || need CKPT_DIR
RUN=$(realpath "${2:-$CKPT_DIR/wam_robotwin_$SET}")
if [ -d "$RUN/stats" ]; then STATS=$RUN/stats; else need OXE_STATS; STATS=$OXE_STATS/$GROUP; fi
LANG_DIR=$LANG_CACHE_DIR; [ -d "$LANG_CACHE_DIR/$GROUP" ] && LANG_DIR=$LANG_CACHE_DIR/$GROUP   # the folder that training used
OUT=$OUT_ROOT/eval_robotwin/$(basename "$RUN")
REPO=$PWD
PORT=${PORT:-5570}
read -ra G <<< "${GPUS:-0}"

TASKS="adjust_bottle beat_block_hammer blocks_ranking_rgb blocks_ranking_size click_alarmclock click_bell
  dump_bin_bigbin grab_roller handover_block handover_mic hanging_mug lift_pot move_can_pot move_pillbottle_pad
  move_playingcard_away move_stapler_pad open_laptop open_microwave pick_diverse_bottles pick_dual_bottles
  place_a2b_left place_a2b_right place_bread_basket place_bread_skillet place_burger_fries place_can_basket
  place_cans_plasticbox place_container_plate place_dual_shoes place_empty_cup place_fan place_mouse_pad
  place_object_basket place_object_scale place_object_stand place_phone_stand place_shoe press_stapler
  put_bottles_dustbin put_object_cabinet rotate_qrcode scan_object shake_bottle shake_bottle_horizontally
  stack_blocks_three stack_blocks_two stack_bowls_three stack_bowls_two stamp_seal turn_switch"
JOBS=(); for t in $TASKS; do JOBS+=("$t:demo_clean" "$t:demo_randomized"); done
mkdir -p "$OUT"

for i in "${!G[@]}"; do   # one server decodes every task: all RoboTwin tasks share one group of statistics
  serve_goals "${G[i]}" $((PORT + i)) "$OUT/server$i.log" --run-dir "$RUN" --source robotwin.adjust_bottle \
    --stats-dir "$STATS" --rh 2 --num-steps 10 --bf16 --codec lerobot:30 --lang-cache-dir "$LANG_DIR" \
    --wire-hw 240,320 --model-override use_fa4=false
done

N=$((${#G[@]} * ${CLIENTS:-2}))
PIDS=()
for ((w = 0; w < N; w++)); do
  (for ((j = w; j < ${#JOBS[@]}; j += N)); do
     IFS=: read -r task cfg <<< "${JOBS[j]}"; out=$OUT/$cfg/$task
     [ -f "$out/results.json" ] && [ "$("${PY[@]}" -c "import json, sys; print(json.load(open(sys.argv[1]))['episodes'])" "$out/results.json")" -ge 100 ] && continue
     mkdir -p "$out"
     (cd "$ROBOTWIN_DIR" && CUDA_VISIBLE_DEVICES=${G[w % ${#G[@]}]} "$ROBOTWIN_PYTHON" \
        "$REPO/eval/robotwin/run_robotwin.py" --task "$task" --task-config "$cfg" --episodes 100 \
        --port $((PORT + w % ${#G[@]})) --out "$out" > "$out/client.log" 2>&1) \
       || echo "FAILED $task $cfg, see $out/client.log" >&2
   done) &
  PIDS+=($!)
done
wait "${PIDS[@]}" || true

"${PY[@]}" - "$OUT" <<'PY'
import json, sys
from pathlib import Path

for cfg in ("demo_clean", "demo_randomized"):
    r = [json.loads(f.read_text()) for f in Path(sys.argv[1]).glob(f"{cfg}/*/results.json")]
    n = sum(x["episodes"] for x in r)
    print(f"{cfg:16s} {100 * sum(x['successes'] for x in r) / max(n, 1):5.1f} % of {n} episodes (complete: 5000)")
PY
