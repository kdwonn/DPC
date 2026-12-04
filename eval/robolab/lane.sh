#!/usr/bin/env bash
# lane.sh <gpu> <port> <name> <task> ...: one RoboLab client process (eval/robolab/run_u80.py, RoboLab's environment)
# for the given tasks against the plan server on <port>. Results in $OUT/results/<name>/.
#
# RoboLab exits 0 even after a crash, so completion = rows in episode_results.jsonl (tasks x NENV). A short lane resumes
# once from the same folder (RoboLab skips finished episodes). results/<name>/robolab_build.txt pins the RoboLab build:
# a folder of another or an unknown build is refused. Stall guard: no log output for STALL_S (900) seconds = a hang, so
# the client is killed and the lane stops. Extra run_u80.py arguments via LANE_ARGS.
set -u
GPU=$1; PORT=$2; NAME=$3; shift 3
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
DIR=$OUT/results/$NAME
[ -n "${OMNI_KIT_ACCEPT_EULA:-}" ] || { echo "STOP: set OMNI_KIT_ACCEPT_EULA=YES to accept the Isaac Sim licence"; exit 2; }
cd "$ROBOLAB_DIR" || exit 2
{ [ -x .venv/bin/python ] && [ -d robolab ]; } || { echo "STOP: $ROBOLAB_DIR is not a RoboLab checkout with a .venv"; exit 2; }
BUILD=$(git describe --tags --always --dirty 2>/dev/null)
[ -n "$BUILD" ] || { echo "STOP: git describe failed in $ROBOLAB_DIR"; exit 2; }
if [ -f "$DIR/robolab_build.txt" ]; then
  [ "$(cat "$DIR/robolab_build.txt")" = "$BUILD" ] || { echo "STOP: $DIR was run on $(cat "$DIR/robolab_build.txt"), not $BUILD"; exit 2; }
elif [ -n "$(ls -A "$DIR" 2>/dev/null)" ]; then
  echo "STOP: $DIR has results but no robolab_build.txt (unknown build); use a fresh OUT"; exit 2
else
  mkdir -p "$DIR" && echo "$BUILD" > "$DIR/robolab_build.txt"
fi
export CUDA_VISIBLE_DEVICES=$GPU
want=$(( $# * NENV ))
done_eps() { if [ -f "$DIR/episode_results.jsonl" ]; then grep -c . "$DIR/episode_results.jsonl"; else echo 0; fi; }
n_log=$(ls "$OUT/logs/lane_${NAME}"_*.log 2>/dev/null | wc -l)      # a relaunched lane keeps its older logs
for attempt in 1 2; do
  if [ "$(done_eps)" -ge "$want" ]; then break; fi
  LOG=$OUT/logs/lane_${NAME}_$((n_log + attempt)).log
  echo "[$(date +%T)] lane $NAME gpu=$GPU port=$PORT attempt=$attempt tasks=$# episodes=$(done_eps)/$want"
  # shellcheck disable=SC2086
  .venv/bin/python "$DPC_REPO/eval/robolab/run_u80.py" --headless --remote-port "$PORT" --num-envs "$NENV" \
    --enable-subtask --output-folder-name "$DIR" ${LANE_ARGS:-} --task "$@" > "$LOG" 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    idle=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if [ $idle -gt "${STALL_S:-900}" ] && kill -0 $pid 2>/dev/null; then
      echo "[$(date +%T)] STOP: no output for ${idle}s (hang), killing $pid, not retrying"
      kill $pid; sleep 20; kill -0 $pid 2>/dev/null && kill -9 $pid
      exit 125
    fi
  done
  wait $pid; rc=$?
  echo "[$(date +%T)] lane $NAME attempt=$attempt rc=$rc episodes=$(done_eps)/$want"
done
echo "LANE DONE $NAME episodes=$(done_eps)/$want"
