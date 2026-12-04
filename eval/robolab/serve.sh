#!/usr/bin/env bash
# serve.sh <gpu> <port> [extra serve_u80_goals.py args]: one DPC plan server (env.sh SERVER_ARGS), detached.
# pid in $OUT/pids/server_p<port>.pid, log in $OUT/logs/server_p<port>.log. Ready when the log shows "listening on".
set -u
GPU=$1; PORT=$2; shift 2
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PIDF=$OUT/pids/server_p$PORT.pid
LOG=$OUT/logs/server_p$PORT.log
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "STOP: a server already runs on port $PORT (pid $(cat "$PIDF"))"; exit 2
fi
cd "$DPC_REPO" || exit 2
: > "$LOG"       # an old log must not look like a ready server
CUDA_VISIBLE_DEVICES=$GPU setsid nohup "$DPC_PY" scripts/serve_u80_goals.py "${SERVER_ARGS[@]}" --port "$PORT" "$@" \
  > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"
echo "server gpu=$GPU port=$PORT pid=$! log=$LOG"
