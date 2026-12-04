#!/usr/bin/env bash
# Waymo Open Dataset -> five-camera DPC training data.
#
# Makes 16 self-contained training trees (shard00..15) and one val tree from
# the ORIGINAL tfrecords. Every tree holds all 5 cameras at 512x512, the .pt
# boxes and the Depth-Anything-V2 depth that configs/data/waymo_x5.yaml reads.
#
# PREREQUISITES
#   1. The raw Waymo Open Dataset v1.x perception tfrecords:
#        $WAYMO_RAW/training/segment-*.tfrecord    (798 segments)
#        $WAYMO_RAW/validation/segment-*.tfrecord  (202 segments)
#   2. A checkout of FlowWM, for its converter in datasets/waymo (its own uv
#      project; this script runs `uv sync` there on first use):
#        git clone https://github.com/facebookresearch/Flow-World-Models
#      The public converter writes the clip tensors only together with the
#      full-size JPEG frames, so its export needs more disk. The released data
#      came from a copy with two extra options, --write_video (clips without
#      JPEGs) and --cameras; they are used when the converter has them. The
#      clips and labels do not depend on them.
#   3. For the `depth` stage: access to the Hugging Face hub (or a warm cache)
#      for depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf.
#
# USAGE
#   WAYMO_RAW=<tfrecords> FLOWWM=<FlowWM checkout> WAYMO_ROOT=<export root> \
#     STAGES=all bash scripts/export_waymo_x5.sh
#
# KNOBS (env vars)
#   WAYMO_RAW  raw tfrecord root              (required for `convert`)
#   FLOWWM     FlowWM checkout                (required for `convert`)
#   WAYMO_ROOT export root, also read by configs/data/waymo_x5.yaml (required)
#              Give all three as absolute paths.
#   NSHARDS    training shard count           (default 16, the number the config
#              reads; one converter process per shard runs CONCURRENTLY, about
#              2.4 cores and 4.3 GB of RAM each)
#   GPUS       GPUs for `depth`               (default "0 1 2 3 4 5 6 7")
#   SPLITS     "training validation" or one   (default both)
#   STAGES     any of: convert package verify depth   (default
#              "convert package verify", which needs no GPU; "all" = everything)
#   EXPECT_SEGMENTS  training segment count that `verify` checks (default 798)
#
# SAFETY: the converter DELETES the image/video dirs of an existing --work_dir
# before writing. This script therefore skips any tree whose
# {split}_video_tensors/df_metadata.csv already exists. The converter writes
# that file LAST, so its presence proves the tree is complete. A partial tree
# (crashed run) has no df_metadata.csv and is redone.
set -euo pipefail

OUT=${WAYMO_ROOT:?set WAYMO_ROOT to the export root}
NSHARDS=${NSHARDS:-16}
GPUS=(${GPUS:-0 1 2 3 4 5 6 7})
SPLITS=${SPLITS:-"training validation"}
STAGES=${STAGES:-"convert package verify"}
EXPECT_SEGMENTS=${EXPECT_SEGMENTS:-798}
MAX_BOXES=128   # no camera frame has more than 114 boxes

if [ "$STAGES" = all ]; then STAGES="convert package verify depth"; fi
DPC=$(cd "$(dirname "$0")"/.. && pwd)
LOGS=$OUT/logs
mkdir -p "$OUT" "$LOGS"

has_stage () { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
want_split () { case " $SPLITS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

# shard_ids -> zero-padded 00..NSHARDS-1 (seq -w pads to the WIDEST value,
# so it degrades to single digits when NSHARDS <= 10; pad explicitly)
shard_ids () { for n in $(seq 0 $((NSHARDS - 1))); do printf '%02d\n' "$n"; done; }
# tree_dirs <split> -> the export tree(s) of that split, in order
tree_dirs () {
  if [ "$1" = training ]; then
    for i in $(shard_ids); do echo "$OUT/shard$i"; done
  else
    echo "$OUT/val"
  fi
}
complete () { [ -f "$1/${2}_video_tensors/df_metadata.csv" ]; }

# ---------------------------------------------------------------- convert --
if has_stage convert; then
  : "${WAYMO_RAW:?set WAYMO_RAW to the raw tfrecord root}"
  CONVERTER=${FLOWWM:?set FLOWWM to a FlowWM checkout}/datasets/waymo
  [ -d "$CONVERTER" ] || { echo "FLOWWM converter not found: $CONVERTER"; exit 1; }
  echo "[convert] syncing the converter venv (first run only)"
  (cd "$CONVERTER" && uv sync)
  PY=$CONVERTER/.venv/bin/python
  # The public converter saves the clip tensors only under --write_image.
  if grep -q -- --write_video "$CONVERTER/convert_waymo_to_coco.py"; then
    WRITE="--cameras all --write_video"
  else
    WRITE="--write_image"
  fi

  # Round-robin split of the sorted training segment list, as symlink
  # dirs. Deterministic: same raw dir -> same shards.
  if want_split training; then
    SHARD_LINKS=$OUT/.tfrecord_shards
    if [ ! -d "$SHARD_LINKS" ]; then
      mapfile -t SEGS < <(ls "$WAYMO_RAW/training/"*.tfrecord | sort)
      echo "[convert] ${#SEGS[@]} training segments -> $NSHARDS shards"
      for n in "${!SEGS[@]}"; do
        i=$(printf '%02d' $((n % NSHARDS)))
        mkdir -p "$SHARD_LINKS/chunk$i"
        ln -sf "${SEGS[$n]}" "$SHARD_LINKS/chunk$i/"
      done
    fi
  fi

  # A GPU build of TensorFlow claims every GPU on import.
  export CUDA_VISIBLE_DEVICES=
  export TF_CPP_MIN_LOG_LEVEL=3
  export OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1

  cd "$CONVERTER"
  pids=()
  if want_split training; then
    for i in $(shard_ids); do
      wd=$OUT/shard$i
      if complete "$wd" training; then echo "[convert] shard$i complete — skip"; continue; fi
      mkdir -p "$wd"
      "$PY" convert_waymo_to_coco.py \
        --tfrecord_dir "$OUT/.tfrecord_shards/chunk$i" \
        --work_dir "$wd" \
        --image_dirname train2020 \
        --video_dirname training_video_tensors \
        --label_filename instances_train2020.json \
        --add_waymo_info $WRITE \
        > "$LOGS/convert_shard$i.log" 2>&1 &
      pids+=($!)
    done
  fi
  if want_split validation && ! complete "$OUT/val" validation; then
    # Validation is ONE process on purpose: one COCO json, one image_id
    # space. The pooled 5-camera AP needs that.
    mkdir -p "$OUT/val"
    "$PY" convert_waymo_to_coco.py \
      --tfrecord_dir "$WAYMO_RAW/validation" \
      --work_dir "$OUT/val" \
      --image_dirname val2020 \
      --video_dirname validation_video_tensors \
      --label_filename instances_val2020.json \
      --add_waymo_info $WRITE \
      > "$LOGS/convert_val.log" 2>&1 &
    pids+=($!)
  fi
  echo "[convert] ${#pids[@]} converter process(es) running; logs in $LOGS"
  fail=0
  for p in "${pids[@]:-}"; do [ -n "$p" ] && { wait "$p" || fail=1; }; done
  [ "$fail" = 0 ] || { echo "[convert] a converter FAILED — see $LOGS"; exit 1; }
  cd "$DPC"
  echo "[convert] done"
fi

# ---------------------------------------------------------------- package --
if has_stage package; then
  cd "$DPC"
  pids=()
  for split in $SPLITS; do
    for wd in $(tree_dirs "$split"); do
      complete "$wd" "$split" || { echo "[package] $wd not converted"; exit 1; }
      n_clips=$(ls "$wd/${split}_video_tensors" | grep -c '\.pt$' || true)
      n_boxes=$(ls "$wd/${split}_boxes" 2>/dev/null | grep -c '\.pt$' || true)
      if [ "$n_boxes" = "$n_clips" ] && [ "$n_clips" != 0 ]; then
        echo "[package] $(basename "$wd") complete — skip"; continue
      fi
      uv run python scripts/package_waymo_labels.py \
        --data-root "$wd" --split "$split" --max-boxes $MAX_BOXES \
        > "$LOGS/package_$(basename "$wd").log" 2>&1 &
      pids+=($!)
    done
  done
  for p in "${pids[@]:-}"; do [ -n "$p" ] && wait "$p"; done
  grep -h -m1 '\[package\]' "$LOGS"/package_*.log || true
  echo "[package] done"
fi

# ----------------------------------------------------------------- verify --
if has_stage verify; then
  cd "$DPC"
  roots=""
  for split in $SPLITS; do
    for wd in $(tree_dirs "$split"); do roots="$roots,$wd"; done
  done
  uv run python scripts/verify_waymo_export.py \
    --roots "${roots#,}" --cameras 1,2,3,4,5 \
    --expect-segments "$EXPECT_SEGMENTS"
fi

# ------------------------------------------------------------------ depth --
# One tree at a time, split over the GPUs. The validation tree needs depth too:
# the training config reads it for the validation loss.
if has_stage depth; then
  cd "$DPC"
  for split in $SPLITS; do
    for wd in $(tree_dirs "$split"); do
      pids=()
      for k in "${!GPUS[@]}"; do
        uv run python scripts/generate_waymo_depth.py \
          --data-root "$wd" --split "$split" --gpu "${GPUS[$k]}" \
          --shard "$k" --num-shards "${#GPUS[@]}" \
          > "$LOGS/depth_$(basename "$wd")_$k.log" 2>&1 &
        pids+=($!)
      done
      for p in "${pids[@]}"; do
        wait "$p" || { echo "[depth] a process FAILED on $wd: see $LOGS/depth_*.log"; exit 1; }
      done
      n=$(ls "$wd/${split}_depth" 2>/dev/null | grep -c '\.pt$' || true)
      c=$(ls "$wd/${split}_video_tensors" | grep -c '\.pt$' || true)
      echo "$(basename "$wd"): $n/$c depth files"
      [ "$n" = "$c" ] || { echo "[depth] $wd is incomplete"; exit 1; }
    done
  done
  echo "[depth] done"
fi

echo "EXPORT PIPELINE DONE (stages: $STAGES)"
