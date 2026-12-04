#!/usr/bin/env bash
# run_round.sh [gpus]: the RoboLab-120 round. Per GPU one plan server (serve.sh, port PORT_BASE + lane) and one client
# lane (lane.sh). Blocks until every lane ends, then stops the servers. Environment: env.sh.
#
#   python eval/robolab/partition.py --robolab $ROBOLAB_DIR --lanes 8 --out $OUT/lanes.json     # one lane per GPU
#   CUDA_VISIBLE_DEVICES=0 python eval/robolab/build_lang_cache.py --robolab $ROBOLAB_DIR --out $LANG_CACHE_DIR
#   bash eval/robolab/run_round.sh "0 1 2 3 4 5 6 7"
#   python eval/robolab/summarize.py --results $OUT/results --robolab $ROBOLAB_DIR
#
# Run the same command again after a stopped round: finished tasks are skipped.
set -u
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$D/env.sh"
[ -n "${OMNI_KIT_ACCEPT_EULA:-}" ] || { echo "STOP: set OMNI_KIT_ACCEPT_EULA=YES to accept the Isaac Sim licence"; exit 2; }
read -r -a gpus <<< "${1:-0 1 2 3 4 5 6 7}"
[ -f "$LANES" ] || { echo "STOP: no $LANES (write it with eval/robolab/partition.py)"; exit 2; }
n=$(python3 -c "import json, sys; print(len(json.load(open(sys.argv[1]))))" "$LANES")
[ "$n" = "${#gpus[@]}" ] || { echo "STOP: $LANES has $n lanes, but ${#gpus[@]} GPUs are given"; exit 2; }
[ -d "$LANG_CACHE_DIR/google--umt5-xxl/robolab120_default" ] \
  || { echo "STOP: no RoboLab language cache in $LANG_CACHE_DIR (eval/robolab/build_lang_cache.py)"; exit 2; }
echo "RoboLab $(git -C "$ROBOLAB_DIR" describe --tags --always --dirty 2>/dev/null); checkpoint $CKPT;" \
  "rh $RH, $NUM_STEPS Euler steps, codec '${CODEC}', $NENV envs, seed $SEED"
started=()
stop_servers() { if [ "${#started[@]}" -gt 0 ]; then kill "${started[@]}" 2>/dev/null; fi; }
trap stop_servers EXIT
for i in "${!gpus[@]}"; do
  bash "$D/serve.sh" "${gpus[$i]}" $((PORT_BASE + i)) || exit 2
  started+=("$(cat "$OUT/pids/server_p$((PORT_BASE + i)).pid")")
done
lanes=()
for i in "${!gpus[@]}"; do
  port=$((PORT_BASE + i)); log=$OUT/logs/server_p$port.log
  until grep -q "listening on" "$log" 2>/dev/null; do
    kill -0 "$(cat "$OUT/pids/server_p$port.pid")" 2>/dev/null || { echo "STOP: server $i did not start; see $log"; tail -5 "$log"; exit 1; }
    sleep 5
  done
  mapfile -t tasks < <(python3 -c "import json, sys; print('\n'.join(json.load(open(sys.argv[1]))[int(sys.argv[2])]['tasks']))" "$LANES" "$i")
  bash "$D/lane.sh" "${gpus[$i]}" "$port" "lane$i" "${tasks[@]}" > "$OUT/logs/round_lane$i.out" 2>&1 < /dev/null & lanes+=($!)
  echo "lane $i: gpu ${gpus[$i]}, ${#tasks[@]} tasks, pid $!"
done
wait "${lanes[@]}"
tail -qn 1 "$OUT"/logs/round_lane*.out
