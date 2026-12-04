#!/usr/bin/env bash
# Evaluate DPC-WAM on RoboLab-120 (v0.3.2), default instructions, 10 episodes per task.
#
#   bash scripts/launch/eval_robolab.sh [run_dir]                               default: $CKPT_DIR/wam_robolab
#
# Success rate: Total 24.7, Easy 22.8, Moderate 29.7, Complex 20.0.
# 32 actions per plan, 5 Euler steps, no video codec, raw weights (no EMA). Each GPU runs one plan server and one
# simulator, and the 120 tasks are spread over GPUS. Run the same command with the same GPUS again to continue an
# interrupted evaluation.
# eval/robolab/setup_robolab.sh installs RoboLab. Isaac Sim asks you to accept its licence: set OMNI_KIT_ACCEPT_EULA=YES.
# Environment: ROBOLAB_DIR (the RoboLab checkout with its .venv), CKPT_DIR (for the default run), DINOV3_DIR,
# LANG_CACHE_DIR, GPUS (default "0"), PORT (default 5560), OUTPUT_DIR, and OXE_STATS if the run directory has no stats/
# folder. An instruction missing in the cache is encoded with umT5-XXL inside the server; LANG_LIVE=never forbids it.
set -euo pipefail
source "$(dirname "$0")/common.sh"
need ROBOLAB_DIR DINOV3_DIR LANG_CACHE_DIR
[ -n "${OMNI_KIT_ACCEPT_EULA:-}" ] || { echo "set OMNI_KIT_ACCEPT_EULA=YES to accept the Isaac Sim licence" >&2; exit 2; }
[ $# -gt 0 ] || need CKPT_DIR
RUN=$(realpath "${1:-$CKPT_DIR/wam_robolab}")
STATS=$(stats_of "$RUN")
OUT=$OUT_ROOT/eval_robolab/$(basename "$RUN")
REPO=$PWD
PORT=${PORT:-5560}
read -ra G <<< "${GPUS:-0}"
META=$ROBOLAB_DIR/robolab/tasks/_metadata/task_metadata.json
mapfile -t TASKS < <("${PY[@]}" -c "import json, sys; print(*sorted(t['task_name'] for t in json.load(open(sys.argv[1]))), sep='\n')" "$META")
[ ${#TASKS[@]} = 120 ] || { echo "expected 120 tasks in $META, found ${#TASKS[@]}" >&2; exit 1; }
mkdir -p "$OUT"

for i in "${!G[@]}"; do
  serve_goals "${G[i]}" $((PORT + i)) "$OUT/server$i.log" --run-dir "$RUN" --source droid --stats-dir "$STATS" \
    --rh 2 --num-steps 5 --bf16 --codec "" --seed 0 --lang-cache-dir "$LANG_CACHE_DIR" --lang-live "${LANG_LIVE:-auto}" \
    --model-override use_fa4=false
done

CLIENTS=()
for i in "${!G[@]}"; do
  lane=(); for ((t = i; t < ${#TASKS[@]}; t += ${#G[@]})); do lane+=("${TASKS[t]}"); done
  (cd "$ROBOLAB_DIR" && CUDA_VISIBLE_DEVICES=${G[i]} DPC_REPO=$REPO .venv/bin/python "$REPO/eval/robolab/run_u80.py" \
     --headless --remote-port $((PORT + i)) --num-envs 10 --enable-subtask \
     --output-folder-name "$OUT/lane$i" --task "${lane[@]}" > "$OUT/client$i.log" 2>&1) &
  CLIENTS+=($!)
done
wait "${CLIENTS[@]}" || true

"${PY[@]}" - "$OUT" "$META" <<'PY'
import json, sys
from pathlib import Path

label = {t["task_name"]: t["difficulty_label"] for t in json.load(open(sys.argv[2]))}
rows = [json.loads(x) for f in Path(sys.argv[1]).glob("lane*/episode_results.jsonl") for x in f.read_text().splitlines() if x]
for name, key in (("Total", None), ("Easy", "simple"), ("Moderate", "moderate"), ("Complex", "complex")):
    s = [bool(r["success"]) for r in rows if key in (None, label[r["env_name"]])]
    print(f"{name:9s} {100 * sum(s) / max(len(s), 1):5.1f} % of {len(s)} episodes")
print(f"{len(rows)} of 1200 episodes recorded")
PY
