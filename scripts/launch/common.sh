# shellcheck shell=bash
# Helpers of the launchers in this folder. Sourced, not run. Leaves the shell in the repository root.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

OUT_ROOT=$(realpath -m "${OUTPUT_DIR:-outputs}")
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# need NAME...: stop unless every variable is set to an absolute path (Hydra changes the working directory).
need() {
  local v
  for v in "$@"; do
    [[ "${!v:-}" == /* ]] || { echo "$(basename "$0"): set $v to an absolute path" >&2; exit 2; }
  done
}

# Python of this repository. PYTHON=/path/to/python replaces `uv run python`.
read -ra PY <<< "${PYTHON:-uv run ${UV_RUN_ARGS:-} python}"

# stats_of RUN: the action statistics that ship with a released checkpoint, else $OXE_STATS.
stats_of() {
  if [ -d "$1/stats" ]; then echo "$1/stats"; else need OXE_STATS; echo "$OXE_STATS"; fi
}

# serve_goals GPU PORT LOG ARGS...: start a plan server in the background and wait until it listens.
# The servers stop when the launcher exits.
SERVERS=()
trap '[ ${#SERVERS[@]} = 0 ] || kill "${SERVERS[@]}" 2>/dev/null || true' EXIT
serve_goals() {
  local gpu=$1 port=$2 log=$3; shift 3
  : > "$log"
  CUDA_VISIBLE_DEVICES=$gpu "${PY[@]}" scripts/serve_u80_goals.py --planner model --port "$port" "$@" >> "$log" 2>&1 &
  SERVERS+=($!)
  until grep -q "listening on" "$log"; do
    kill -0 "${SERVERS[-1]}" 2>/dev/null || { echo "the plan server on GPU $gpu failed, see $log" >&2; exit 1; }
    sleep 5
  done
}
