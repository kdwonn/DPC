#!/usr/bin/env bash
# Action statistics and language caches of the DPC-WAM pretraining mixture (group pretrain_1011) and of its RoboCasa and
# DROID fine-tunes. Only needed to train; the released checkpoints bring their own statistics.
#
#   OXE_ROOT=<LeRobot datasets> OXE_STATS=<new dir> LANG_CACHE_DIR=<dir> UMT5_DIR=<umT5-XXL dir> \
#     OPENWAM_CKPT=<OpenWAM-Alpha-Sim-RoboCasa365 dir> bash scripts/data_prep/build_pretrain_stats.sh <step> [GPUS]
#
#   droid_idle  DROID non-idle frame ranges                                                  -> $ALL_STATS
#   pass1       canonical caches + per-spec / group statistics of all rows                   -> $ALL_STATS
#   keep        keep ranges (idle cut 1 s; scripts/data_prep/keep_ranges.py)                  -> $OXE_STATS/keep
#   u80         per-spec, group and chunk statistics over the keep ranges                    -> $OXE_STATS/u80
#   lang        umT5-XXL states of every text of the mixture (GPU, fp32)                     -> $LANG_CACHE_DIR
#   check       build the loader of configs/data/mixture_u80.yaml and verify real samples
#   all         droid_idle pass1 keep u80 lang check
#
# ALL_STATS (default $OXE_ROOT/_stats) must not be OXE_STATS. DATASETS (default "gam_all robocoin_all agibot_all
# agibot_dex_all", a superset of pretrain_1011) restricts pass1, keep, u80 and lang: DATASETS=droid is enough for the
# DROID fine-tune, DATASETS="robocasa365_atomic robocasa365_composite" for the RoboCasa one.
#
# STATUS: the released statistics came from these programs with these flags, but in several separate runs. This one
# script has not been run on the whole mixture.
#
# Data that this script expects (data/README.md, steps 1 and 2, has the download and conversion commands):
#   * OXE, DROID, MimicGen and RoboCasa365 in the layout of data/oxe_specs.py (LeRobot v3.0 repos; RoboCasa365 re-encoded
#     with scripts/reencode_lerobot_videos.py);
#   * AgiBot gripper tasks: Hugging Face griffinlabs/AgiBot-World-Beta-no-torso-movement, revision
#     84a1334cbf81d28a025453f38350d2388f4571b5, under $OXE_ROOT/griffinlabs/, with the episode blacklists of
#     scripts/data_prep/agibot/griffin_check.py in $OXE_ROOT/agibot_meta/griffin/blacklist/ (beside the statistics
#     directory). `keep` stops when a blacklist file is missing;
#   * AgiBot dexterous-hand tasks ($OXE_ROOT/agibot_dex_lerobot/tasks, scripts/data_prep/agibot/convert_dex.py) and the
#     RoboCOIN repos in LeRobot v3.0 ($ROBOCOIN_ROOT, default $OXE_ROOT/robocoin/v3, scripts/data_prep/robocoin/).
set -euo pipefail
STEP=${1:?usage: build_pretrain_stats.sh <droid_idle|pass1|keep|u80|lang|check|all> [GPUS]}
GPUS=${2:-0}
: "${OXE_ROOT:?set OXE_ROOT to the LeRobot dataset root}" "${OXE_STATS:?set OXE_STATS to the output statistics directory}"
export OXE_ROOT OXE_STATS
export ROBOCOIN_ROOT=${ROBOCOIN_ROOT:-$OXE_ROOT/robocoin/v3}
ALL_STATS=${ALL_STATS:-$OXE_ROOT/_stats}
WORKERS=${WORKERS:-16}
PY=${PY:-python}
read -r -a DATASETS <<< "${DATASETS:-gam_all robocoin_all agibot_all agibot_dex_all}"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [ "$(realpath -m "$ALL_STATS")" = "$(realpath -m "$OXE_STATS")" ]; then
  echo "ALL_STATS and OXE_STATS must be different directories"; exit 2
fi
WINDOW=(--tail-pad --tail-pad-min-rows 17)      # configs/data/oxe_u80.yaml

droid_idle() {
  "$PY" scripts/compute_droid_nonidle_ranges.py --oxe-root "$OXE_ROOT" --out-dir "$ALL_STATS" --workers "$WORKERS"
}
pass1() {
  "$PY" scripts/compute_oxe_action_stats.py --action-space u80 --oxe-root "$OXE_ROOT" --out-dir "$ALL_STATS" \
    --datasets "${DATASETS[@]}" --workers "$WORKERS" --group-stats
}
keep() {
  "$PY" scripts/data_prep/keep_ranges.py --stats-dir "$ALL_STATS" --keep-dir "$OXE_STATS/keep" \
    --out "$OXE_STATS/keep_report" --datasets "${DATASETS[@]}" --workers "$WORKERS" \
    --video-deltas 0:65:4 --action-deltas 0:64 "${WINDOW[@]}"
}
u80() {
  local f
  ln -sfn "$(realpath "$ALL_STATS")/canonical" "$OXE_STATS/canonical"
  for f in droid_nonidle_ranges.json droid_blacklist_eps.json; do      # the loader reads them beside the statistics
    if [ -f "$ALL_STATS/$f" ]; then cp "$ALL_STATS/$f" "$OXE_STATS/$f"; fi
  done
  "$PY" scripts/compute_oxe_action_stats.py --action-space u80 --from-cache --out-dir "$OXE_STATS" \
    --keep-dir "$OXE_STATS/keep" --source-stats-dir "$ALL_STATS" --datasets "${DATASETS[@]}" --workers "$WORKERS" \
    --chunk-window 64 --chunk-reach 64 "${WINDOW[@]}" --chunk-max-windows 200000 --group-max-rows 10000000
}
encode() {   # <datasets ...>
  "$PY" scripts/precompute_lang_embeddings.py --action-space u80 --model google/umt5-xxl \
    --model-path "${UMT5_DIR:?set UMT5_DIR to a google/umt5-xxl encoder directory}" --oxe-root "$OXE_ROOT" \
    --robocasa-root "${ROBOCASA_ROOT:-$OXE_ROOT/robocasa_lerobot_av1}" --robocoin-root "$ROBOCOIN_ROOT" \
    --stats-dir "$OXE_STATS" --out-dir "${LANG_CACHE_DIR:?set LANG_CACHE_DIR}" --datasets "$@" --gpus "$GPUS" \
    --skip-existing
}
lang() { encode "${DATASETS[@]}"; }
check() {
  "$PY" scripts/verify_oxe_dataloader.py --data-config mixture_u80 --out-dir "${OUTPUT_DIR:-outputs}/oxe_verify"
}

case $STEP in
  droid_idle|pass1|keep|u80|lang|check) "$STEP" ;;
  all) for s in droid_idle pass1 keep u80 lang check; do echo "=== $s"; "$s"; done ;;
  *) echo "unknown step '$STEP'"; exit 2 ;;
esac
