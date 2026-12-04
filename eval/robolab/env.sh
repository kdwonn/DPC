# Settings of the RoboLab-120 evaluation (RoboLab v0.3.2, 120 tasks x 10 episodes, default instructions). Sourced by
# serve.sh, lane.sh and run_round.sh; exports only.
#
# Required: ROBOLAB_DIR (the RoboLab checkout with its .venv, eval/robolab/setup_robolab.sh), RUN_DIR and CKPT (the DROID
#   fine-tune and its checkpoint-<step>), LANG_CACHE_DIR (holds the cache that build_lang_cache.py writes), DINOV3_DIR,
#   OUT (everything the round writes), OMNI_KIT_ACCEPT_EULA=YES (your acceptance of the Isaac Sim licence).
# Optional: STATS_DIR (the statistics the run was trained with; default $RUN_DIR/stats), DPC_PY (python of this repo's
#   environment), LANES (lanes.json of partition.py; default $OUT/lanes.json), SERVER_EXTRA (more serve_u80_goals.py
#   arguments), and the protocol values below.
DPC_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export DPC_REPO
: "${ROBOLAB_DIR:?set ROBOLAB_DIR to the RoboLab checkout}" "${OUT:?set OUT to the output directory}"
: "${RUN_DIR:?set RUN_DIR to the DROID fine-tune}" "${CKPT:?set CKPT to its checkpoint-<step> directory}"
: "${LANG_CACHE_DIR:?set LANG_CACHE_DIR}" "${DINOV3_DIR:?set DINOV3_DIR to the directory of the DINOv3 .pth files}"
mkdir -p "$OUT/logs" "$OUT/pids" "$OUT/results"
# the scripts change directory, so every path becomes absolute here
ROBOLAB_DIR=$(realpath "$ROBOLAB_DIR"); OUT=$(realpath "$OUT"); RUN_DIR=$(realpath "$RUN_DIR"); CKPT=$(realpath "$CKPT")
LANG_CACHE_DIR=$(realpath "$LANG_CACHE_DIR"); DINOV3_DIR=$(realpath "$DINOV3_DIR")
STATS_DIR=$(realpath "${STATS_DIR:-$RUN_DIR/stats}"); LANES=$(realpath "${LANES:-$OUT/lanes.json}")
[ -d "$STATS_DIR/u80/chunk" ] || { echo "no action statistics in STATS_DIR=$STATS_DIR (want u80/chunk/)"; exit 2; }
export ROBOLAB_DIR OUT RUN_DIR CKPT LANG_CACHE_DIR DINOV3_DIR STATS_DIR LANES
export DPC_PY=${DPC_PY:-python} PORT_BASE=${PORT_BASE:-5560} PYTHONDONTWRITEBYTECODE=1
# Protocol of the released number: a new plan every 2 blocks, 5 Euler steps, no codec emulation, raw (not EMA) weights.
# ${CODEC-} and not ${CODEC:-...}: an empty CODEC means "off" and must stay empty.
export RH=${RH:-2} NUM_STEPS=${NUM_STEPS:-5} CODEC=${CODEC-} NENV=${NENV:-10} SEED=${SEED:-0}
SERVER_ARGS=(--run-dir "$RUN_DIR" --checkpoint "$CKPT" --source droid --stats-dir "$STATS_DIR" --planner model
  --rh "$RH" --num-steps "$NUM_STEPS" --bf16 --codec "$CODEC" --seed "$SEED" --lang-cache-dir "$LANG_CACHE_DIR"
  --lang-live never --model-override use_fa4=false
  --model-override "encoder.backbone_weights=$DINOV3_DIR/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
# split into words on purpose
# shellcheck disable=SC2206
SERVER_ARGS+=(${SERVER_EXTRA:-})
