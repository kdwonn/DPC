#!/usr/bin/env bash
# Build everything a DPC-WAM RoboTwin fine-tune reads, from the repos that fetch_convert.sh wrote.
#
#   DATA=<dir> UMT5_DIR=<umT5-XXL dir> bash scripts/data_prep/robotwin/prepare_data.sh <clean|full> <step> [GPUS]
#
#   set    clean = the 50 clean_50 tasks (group robotwin_clean50); full = clean + randomized_500 (group robotwin_full)
#   step   pass1   canonical cache + per-spec / group statistics of all rows        -> $DATA/stats_all/<group>
#          keep    keep ranges without an idle cut (whole episodes)                 -> $DATA/stats/<group>/keep
#          u80     per-spec, group and chunk statistics over the keep ranges        -> $DATA/stats/<group>/u80
#          instr   the randomized_500 instruction files (full only)                 -> $DATA/instructions_r500
#          pool    instruction pools of data.language_rows=pool                     -> $DATA/lang/<group>
#          lang    umT5-XXL states of every text (GPU, fp32, about 30 GB on disk)   -> $DATA/lang/<group>
#          all     every step in this order
#   GPUS   for `lang`, default 0
#
# Training (scripts/launch/wam_robotwin.sh) then uses ROBOTWIN_ROOT=$DATA/lerobot_u80, OXE_STATS=$DATA/stats and
# LANG_CACHE_DIR=$DATA/lang.
# The specs (data/specs/robotwin_1020.json, robotwin_r500_1024.json) ship with the repo.
#
# The released runs also checked the built data against private reference files (an offline gate, a data manifest and the
# parity with older language caches). Those checks are not part of this script.
set -euo pipefail
SET=${1:?usage: prepare_data.sh <clean|full> <step> [GPUS]}
STEP=${2:?usage: prepare_data.sh <clean|full> <step> [GPUS]}
GPUS=${3:-0}
DATA=$(cd "${DATA:?set DATA to the directory that fetch_convert.sh filled}" && pwd)
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
PY=${PY:-python}
WORKERS=${WORKERS:-16}
ROOT=$DATA/lerobot_u80
case $SET in
  clean) GROUP=robotwin_clean50; CAP=0; EPISODES=2500; R500=() ;;
  full)  GROUP=robotwin_full; CAP=8; EPISODES=27500; R500=(--r500 "$DATA/instructions_r500") ;;
  *) echo "unknown set '$SET' (clean | full)"; exit 2 ;;
esac
ALL=$DATA/stats_all/$GROUP
KEPT=$DATA/stats/$GROUP
LANG_OUT=$DATA/lang/$GROUP
# the window rule of the u80 loader (configs/data/oxe_u80.yaml): 65 video rows at stride 4, 64 action rows, tail padding
WINDOW=(--tail-pad --tail-pad-min-rows 17)

pass1() {
  "$PY" scripts/compute_oxe_action_stats.py --action-space u80 --robotwin-root "$ROOT" --out-dir "$ALL" \
    --datasets "$GROUP" --workers "$WORKERS" --group-stats
}
keep() {
  "$PY" scripts/data_prep/keep_ranges.py --stats-dir "$ALL" --datasets "$GROUP" --keep-dir "$KEPT/keep" \
    --out "$KEPT/keep_report" --workers "$WORKERS" --video-deltas 0:65:4 --action-deltas 0:64 "${WINDOW[@]}" \
    --idle-cut-seconds inf
}
u80() {
  ln -sfn "../../stats_all/$GROUP/canonical" "$KEPT/canonical"
  "$PY" scripts/compute_oxe_action_stats.py --action-space u80 --from-cache --out-dir "$KEPT" --keep-dir "$KEPT/keep" \
    --source-stats-dir "$ALL" --robotwin-root "$ROOT" --datasets "$GROUP" --workers "$WORKERS" \
    --chunk-window 64 --chunk-reach 64 "${WINDOW[@]}" --chunk-max-windows 200000 --group-max-rows 10000000
}
instr() {
  if [ "$SET" = clean ]; then echo "clean needs no randomized_500 instructions"; return 0; fi
  "$PY" scripts/data_prep/robotwin/fetch_r500_instructions.py "$DATA/instructions_r500"
}
pool() {
  "$PY" scripts/build_lang_pool.py robotwin --group "$GROUP" --cap "$CAP" --out "$LANG_OUT" --robotwin-root "$ROOT" \
    --hdf5 "$DATA/hdf5" ${R500[@]+"${R500[@]}"} --expect-episodes "$EPISODES"
}
lang() {
  "$PY" scripts/precompute_lang_embeddings.py --action-space u80 --model google/umt5-xxl \
    --model-path "${UMT5_DIR:?set UMT5_DIR to a google/umt5-xxl encoder directory}" --robotwin-root "$ROOT" \
    --stats-dir "$KEPT" --datasets "$GROUP" --out-dir "$LANG_OUT" --gpus "$GPUS" --skip-existing
}

case $STEP in
  pass1|keep|u80|instr|pool|lang) "$STEP" ;;
  all) for s in pass1 keep u80 instr pool lang; do echo "=== $s"; "$s"; done ;;
  *) echo "unknown step '$STEP'"; exit 2 ;;
esac
