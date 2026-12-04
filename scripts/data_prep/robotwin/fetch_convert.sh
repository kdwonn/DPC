#!/usr/bin/env bash
# RoboTwin 2.0 demonstrations (Hugging Face TianxingChen/RoboTwin2.0) -> LeRobot v3.0 repos for the u80 loader:
# download -> unzip -> convert -> delete, one task per job, largest zip first, JOBS jobs in parallel.
#
# The released fine-tunes need these sets (run the script once per VARIANT):
#   clean  VARIANT=aloha-agilex_clean_50 bash scripts/data_prep/robotwin/fetch_convert.sh
#   full   the clean set and VARIANT=aloha-agilex_randomized_500
# The HDF5 of the clean set is kept: prepare_data.sh reads its instructions/ folders.
#
# The 50 randomized zips are 391 GB and unzip to ~1.1x, so the set is streamed: each job deletes its zip right after the
# unzip and its HDF5 after a verified conversion. Peak footprint ~ JOBS x (zip + HDF5) of the tasks in flight.
#
# Resume-safe: a task whose repo has robotwin_episodes.json is skipped (the converter skips it too); a partial repo
# is rebuilt. Only the data/, instructions/, seed.txt and scene_info.json members are extracted (no video/, _traj_data/).
#
#   DATA=<dir> [VARIANT=...] bash scripts/data_prep/robotwin/fetch_convert.sh [JOBS]          # default 10 jobs
# Env: DATA (required; holds dataset/ zips, hdf5/ and lerobot_u80/ = ROBOTWIN_ROOT of the configs), VARIANT
# (aloha-agilex_randomized_500 | aloha-agilex_clean_50), KEEP_HDF5 (space-separated tasks, or "all"; default all for the clean set, none else), LOG_DIR (default
# $DATA/logs/$VARIANT), MIN_FREE_GB (a download waits while the disk has less), RT_PY (python with huggingface_hub),
# CONV_PY (python with lerobot 0.5.1, h5py, opencv: the LeRobot v3.0 writer; default RT_PY), TASKS (optional
# space-separated subset; default every task of VARIANT), REVISION (the dataset commit; default the one the released
# models were trained on). Without the unzip CLI, the same members are extracted with Python's zipfile.
set -euo pipefail

JOBS=${1:-10}
DATA=${DATA:?set DATA to the RoboTwin data directory}
VARIANT=${VARIANT:-aloha-agilex_randomized_500}
LOG_DIR=${LOG_DIR:-$DATA/logs/$VARIANT}
if [[ -z "${KEEP_HDF5:-}" && $VARIANT == aloha-agilex_clean_50 ]]; then KEEP_HDF5=all; fi   # prepare_data.sh reads it
KEEP_HDF5=${KEEP_HDF5:-}
MIN_FREE_GB=${MIN_FREE_GB:-150}
RT_PY=${RT_PY:-python}
CONV_PY=${CONV_PY:-$RT_PY}
TASKS=${TASKS:-}
SHARD=${SHARD:-0}; NSHARD=${NSHARD:-1}   # this call converts every NSHARD-th task of the size-sorted list from SHARD
CONV_ARGS=${CONV_ARGS:-}                 # extra converter flags (--parallel-encoding --image-threads N)
STAGE_OUT=${STAGE_OUT:-}                 # optional local root (tmpfs) to write each repo in, then copied to $DATA
REVISION=${REVISION:-3dc3b798668feb99ac61cc9086d84cbcc3d79186}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$LOG_DIR"

_body() {   # runs in a subshell under set -euo pipefail; exits non-zero on any failure
  set -euo pipefail
  local task=$1
  local zip="$DATA/dataset/$task/$VARIANT.zip" h5="$DATA/hdf5/$task/$VARIANT" repo="$DATA/lerobot_u80/$VARIANT/$task"
  local final=$repo out_root=$DATA/lerobot_u80
  # STAGE_OUT: the repo (and lerobot's per-frame PNGs, ~150 files/s per task) is written on another disk
  [[ -n "$STAGE_OUT" ]] && { out_root=$STAGE_OUT; repo=$STAGE_OUT/$VARIANT/$task; }
  echo "$(date +%T) start $task"
  if [[ ! -f "$h5/seed.txt" ]]; then
    local try
    # hold the download while the disk has less than MIN_FREE_GB free
    while (( $(df --output=avail -BG "$DATA" | tail -1 | tr -dc 0-9) < MIN_FREE_GB )); do
      echo "$(date +%T) waiting: less than ${MIN_FREE_GB} GB free"; sleep 120
    done
    for try in 1 2 3 4 5; do
      "$RT_PY" -I -c "
from huggingface_hub import hf_hub_download
hf_hub_download('TianxingChen/RoboTwin2.0', 'dataset/$task/$VARIANT.zip', repo_type='dataset', local_dir='$DATA',
                revision='$REVISION')" && break
      echo "download try $try failed"
      [[ $try == 5 ]] && exit 1
      sleep $((60 * try))
    done
    echo "$(date +%T) downloaded $(du -h --apparent-size "$zip" | cut -f1)"
    rm -rf "$h5"; mkdir -p "$DATA/hdf5/$task"
    if command -v unzip > /dev/null; then
      unzip -q -o "$zip" "$VARIANT/data/*" "$VARIANT/instructions/*" "$VARIANT/seed.txt" "$VARIANT/scene_info.json" \
        -d "$DATA/hdf5/$task"
    else
      "$RT_PY" -I -c "
import sys, zipfile
v = sys.argv[3]
keep = lambda n: n.startswith((v + '/data/', v + '/instructions/')) or n in (v + '/seed.txt', v + '/scene_info.json')
with zipfile.ZipFile(sys.argv[1]) as z:
    z.extractall(sys.argv[2], [m for m in z.namelist() if keep(m)])" "$zip" "$DATA/hdf5/$task" "$VARIANT"
    fi
    rm -f "$zip"
    echo "$(date +%T) unzipped $(du -sh --apparent-size "$h5" | cut -f1); zip deleted"
  fi
  # shellcheck disable=SC2086
  nice -n 10 "$CONV_PY" "$HERE/convert_hdf5_to_lerobot.py" --src "$DATA/hdf5" --out "$out_root" \
    --variant "$VARIANT" --tasks "$task" --workers 1 --summary "$LOG_DIR/$task.summary.json" $CONV_ARGS 2>&1 \
    | { grep -vE '^Svt\[|^\[mp4 @|Map: ' || true; }
  local n_h5 n_rep
  n_h5=$(find "$h5/data" -maxdepth 1 -name 'episode*.hdf5' | wc -l)
  n_rep=$("$RT_PY" -I -c "import json; print(len(json.load(open('$repo/robotwin_episodes.json'))['episodes']))")
  if [[ "$n_h5" != "$n_rep" ]]; then echo "VERIFY FAIL: $n_h5 hdf5 vs $n_rep in the repo"; exit 1; fi
  if [[ "$repo" != "$final" ]]; then   # copy beside the final name, then rename: the final dir appears complete
    mkdir -p "$(dirname "$final")"
    rm -rf "$final.partial"
    cp -r "$repo" "$final.partial"
    rm -rf "$final"
    mv "$final.partial" "$final"
    rm -rf "$repo"
    echo "$(date +%T) copied to $final ($(du -sh --apparent-size "$final" | cut -f1))"
  fi
  if [[ "$KEEP_HDF5" == all || " $KEEP_HDF5 " == *" $task "* ]]; then echo "HDF5 kept"; else rm -rf "$h5"; echo "HDF5 deleted"; fi
  echo "$(date +%T) DONE $task ($n_rep episodes)"
}

one() {   # one task: download, unzip, convert, verify, delete; one log per task
  local task=$1 rc=0
  if [[ -f "$DATA/lerobot_u80/$VARIANT/$task/robotwin_episodes.json" ]]; then echo "$(date +%T) $task SKIP (converted)"; return 0; fi
  # a fresh bash: under "|| rc=$?" the caller's shell would ignore errexit inside a ( ) subshell
  bash -c '_body "$1"' _ "$task" > "$LOG_DIR/$task.log" 2>&1 || rc=$?
  echo "$(date +%T) $task rc=$rc | $(tail -1 "$LOG_DIR/$task.log")"
  return $rc
}
export -f _body one
export DATA VARIANT LOG_DIR KEEP_HDF5 MIN_FREE_GB RT_PY CONV_PY HERE REVISION CONV_ARGS STAGE_OUT

# largest zip first (put_bottles_dustbin 21.3 GB ... click_bell 2.85 GB), from the HF listing
"$RT_PY" -I -c "
from huggingface_hub import HfApi
fs = [f for f in HfApi().list_repo_tree('TianxingChen/RoboTwin2.0', repo_type='dataset', path_in_repo='dataset',
                                        recursive=True, revision='$REVISION') if f.path.endswith('/$VARIANT.zip')]
only = set('$TASKS'.split())
fs = [f for f in fs if not only or f.path.split('/')[1] in only]
found = {f.path.split('/')[1] for f in fs}
assert not only or found == only, ('TASKS not on HF', sorted(only - found))
for f in sorted(fs, key=lambda f: -f.size)[$SHARD::$NSHARD]: print(f.path.split('/')[1])" > "$LOG_DIR/tasks.txt"
echo "$(date +%T) $(wc -l < "$LOG_DIR/tasks.txt") tasks (shard $SHARD / $NSHARD), $JOBS jobs, keep HDF5: $KEEP_HDF5, converter args: ${CONV_ARGS:-none}, stage: ${STAGE_OUT:-none}"
set +e
xargs -P "$JOBS" -I{} bash -c 'one "$@"' _ {} < "$LOG_DIR/tasks.txt"
rc=$?
echo "$(date +%T) all done rc=$rc; converted: $(ls "$DATA/lerobot_u80/$VARIANT"/*/robotwin_episodes.json 2>/dev/null | wc -l)"
exit $rc
