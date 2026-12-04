#!/usr/bin/env bash
# Closed-loop RoboTwin 2.0 evaluation: 50 tasks x demo_clean (Easy) and demo_randomized (Hard) x 100 episodes.
# Starts one plan server (serve.sh) and CLIENTS clients (run_robotwin.py) per GPU, and stops the servers at the end.
#
#   RUN_DIR=... CKPT=... LANG_CACHE_DIR=... DINOV3_DIR=... ROBOTWIN_DIR=<RoboTwin checkout> \
#     ROBOTWIN_PYTHON=<python of the RoboTwin environment> OUT=outputs/robotwin_eval GPUS="0 1 2 3" \
#     bash eval/robotwin/eval.sh
#   python eval/robotwin/summarize.py outputs/robotwin_eval
#
# The RoboTwin environment needs msgpack and pyzmq besides RoboTwin's own requirements (SAPIEN, cuRobo, ffmpeg).
# The released numbers used RoboTwin commit 0aeea2d669c0f8516f4d5785f0aa33ba812c14b4 without changes.
# Re-run safe: a job with a complete results.json is skipped and an unfinished one continues after its last episode.
# Job timeout = 900 s (first plan: the umT5 load) + episodes x step limit x STEP_S; a timeout is logged, not retried.
#
# Optional: EPISODES (100), TASKS (space-separated; default every task of _eval_step_limit.yml), CONFIGS
# ("demo_clean demo_randomized"), CLIENTS (per GPU, 2), PORT_BASE (5570), STEP_S (seconds per step, 1.2),
# STATS_DIR and PY (serve.sh).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${OUT:?set OUT to the output directory}" "${ROBOTWIN_PYTHON:?set ROBOTWIN_PYTHON to the python of the RoboTwin environment}"
: "${ROBOTWIN_DIR:?set ROBOTWIN_DIR to the RoboTwin checkout}"
export ROBOTWIN_DIR
LIMITS=$ROBOTWIN_DIR/task_config/_eval_step_limit.yml
[ -f "$LIMITS" ] || { echo "no $LIMITS: ROBOTWIN_DIR is not a RoboTwin checkout"; exit 2; }
read -r -a gpus <<< "${GPUS:-0}"
EPISODES=${EPISODES:-100}
CLIENTS=${CLIENTS:-2}
PORT_BASE=${PORT_BASE:-5570}
STEP_S=${STEP_S:-1.2}
# jobs "<step limit> <task> <config>", longest first
mapfile -t jobs < <(awk -F': *' -v only=" ${TASKS:-} " -v cfgs="${CONFIGS:-demo_clean demo_randomized}" '
  /^[a-z0-9_]+: *[0-9]+/ { if (only ~ /^ *$/ || index(only, " " $1 " ")) { n = split(cfgs, c, " ")
    for (i = 1; i <= n; i++) print $2 + 0, $1, c[i] } }' "$LIMITS" | sort -k1,1nr -s)
[ "${#jobs[@]}" -gt 0 ] || { echo "no task selected"; exit 2; }
mkdir -p "$OUT/logs"
OUT=$(cd "$OUT" && pwd)

servers=()
trap 'kill "${servers[@]}" 2>/dev/null' EXIT
for k in "${!gpus[@]}"; do
  : > "$OUT/logs/server_$k.log"       # an old log must not look like a ready server
  bash "$HERE/serve.sh" "${gpus[$k]}" $((PORT_BASE + k)) > "$OUT/logs/server_$k.log" 2>&1 & servers+=($!)
done
for k in "${!gpus[@]}"; do
  log=$OUT/logs/server_$k.log
  until grep -q "listening on" "$log"; do
    kill -0 "${servers[$k]}" 2>/dev/null || { echo "server $k did not start:"; tail -5 "$log"; exit 2; }
    sleep 5
  done
  # No tensor in the checkpoint carries the image grid or the cross-attention stride, so check what the server built.
  # The released RoboTwin models see 192 x 256 images (the trailing space ends the size).
  if ! grep -q "serve resize: loader: data.lerobot_mixture.resize_exact to 192x256 " "$log" \
      || ! grep -qF "[lattice] grid (12,16) x3, z lattice (18,8), N=144, S=784, row stride 7 / head 14" "$log"; then
    echo "server $k does not build the released RoboTwin image geometry:"
    grep -E "serve resize|\[lattice\]" "$log"
    exit 2
  fi
done
echo "[$(date +%T)] ${#gpus[@]} server(s) ready, ${#jobs[@]} jobs x $EPISODES episodes"

lane() {   # <lane index>: every n-th job
  local n=$(( ${#gpus[@]} * CLIENTS )) k=$(( $1 % ${#gpus[@]} )) j lim task cfg d t rc
  for ((j = $1; j < ${#jobs[@]}; j += n)); do
    read -r lim task cfg <<< "${jobs[$j]}"
    d=$OUT/${task}_$cfg
    if [ -f "$d/results.json" ] && python3 -c "import json, sys
sys.exit(json.load(open(sys.argv[1]))['episodes'] < int(sys.argv[2]))" "$d/results.json" "$EPISODES"; then continue; fi
    mkdir -p "$d"
    t=$(awk -v n="$EPISODES" -v l="$lim" -v s="$STEP_S" 'BEGIN { printf "%d", 900 + n * l * s }')
    CUDA_VISIBLE_DEVICES=${gpus[$k]} timeout -k 120 "$t" "$ROBOTWIN_PYTHON" "$HERE/run_robotwin.py" --task "$task" \
      --task-config "$cfg" --episodes "$EPISODES" --port $((PORT_BASE + k)) --out "$d" >> "$d/client.log" 2>&1
    rc=$?
    echo "[$(date +%T)] $task $cfg rc=$rc $(grep SUMMARY "$d/client.log" | tail -1)"
  done
}
lanes=()
for ((i = 0; i < ${#gpus[@]} * CLIENTS; i++)); do lane "$i" & lanes+=($!); done
wait "${lanes[@]}"
