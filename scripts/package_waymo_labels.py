"""Package the WaymoCOCO JSON into per-clip padded box tensors.

The reader must not parse COCO JSON in every worker; this runs once per
split after conversion and writes, per clip::

    {split}_boxes/{clip_id}.pt = {
      boxes_512:   float32 [16, MAX_BOXES, 5]  # (x1, y1, w, h, category_id)
      boxes_count: int64   [16]
      image_ids:   int64   [16]
      orig_hw:     int64   [16, 2]
    }

Boxes are rescaled from ORIGINAL camera coordinates (the JSON space; front
camera 1920×1280) into the 512×512 space of the converted clips — per-axis
factors, because the converter's resize is a non-aspect-preserving squash.
This is one of exactly two places that cross the coordinate boundary (the
other is the benchmark's COCO emit, 512→original).

Dense CenterNet targets are NOT stored — models/waymo_heads.py builds them
on the GPU from these rows (single-builder rule).

``--max-boxes`` sets the pad width (default MAX_BOXES=96). The five-camera
export is packaged at 128: no camera frame has more than 114 boxes, so nothing
is truncated. Truncation is counted and reported per camera.

Trees packaged at different ``--max-boxes`` mix in one training run only
because WaymoDataset zero-pads ``boxes_512`` up to its own ``max_boxes``
knob at read time. That knob pads and never narrows: set it to the WIDEST
tree in the mix, or the loader raises rather than drop real rows. Nothing
downstream may assume the on-disk pad width is the same in every root;
read it from ``boxes_512.shape[1]``, never from the MAX_BOXES constant.
``boxes_count`` is pad-width independent, so it stays comparable across
trees.

Run once per tree (scripts/export_waymo_x5.sh does this for all of them):

    uv run python scripts/package_waymo_labels.py \
        --data-root $WAYMO_ROOT/shard00 --split training --max-boxes 128
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.waymo import _parse_int_list  # noqa: E402

MAX_BOXES = 96
IMAGE_SIZE = 512
_LABEL_FILE = {"training": "instances_train2020.json",
               "validation": "instances_val2020.json"}
# Waymo camera ids, as the converter writes them into df_metadata's
# `camera_name` column and the COCO image record's `camera_id`.
_CAMERA_NAMES = {0: "UNKNOWN", 1: "FRONT", 2: "FRONT_LEFT", 3: "FRONT_RIGHT",
                 4: "SIDE_LEFT", 5: "SIDE_RIGHT"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", choices=tuple(_LABEL_FILE), required=True)
    ap.add_argument("--max-boxes", type=int, default=MAX_BOXES)
    args = ap.parse_args()

    from pycocotools.coco import COCO

    root = Path(args.data_root)
    ann_path = root / "annotations" / _LABEL_FILE[args.split]
    df = pd.read_csv(root / f"{args.split}_video_tensors" / "df_metadata.csv")
    out_dir = root / f"{args.split}_boxes"
    out_dir.mkdir(exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ann_path))

    n_boxes = n_trunc = 0
    max_seen = 0
    has_cam_col = "camera_name" in df.columns
    # Per-camera density, so each camera's own tail is an observed fact
    # rather than an inherited front-camera assumption.
    per_cam: dict[int, dict[str, int]] = defaultdict(
        lambda: {"clips": 0, "frames": 0, "boxes": 0, "max": 0,
                 "trunc": 0, "trunc_frames": 0}
    )
    for _, row in df.iterrows():
        clip_id = int(row["clip_id"])
        image_ids = _parse_int_list(row["image_ids"])
        T = len(image_ids)
        boxes = torch.zeros(T, args.max_boxes, 5, dtype=torch.float32)
        counts = torch.zeros(T, dtype=torch.int64)
        orig_hw = torch.zeros(T, 2, dtype=torch.int64)
        # One clip is one camera; fall back to the COCO record when an old
        # export lacks the column.
        cam = (int(row["camera_name"]) if has_cam_col
               else int(coco.imgs[image_ids[0]].get("camera_id", -1)))
        stat = per_cam[cam]
        stat["clips"] += 1
        stat["frames"] += T
        for t, img_id in enumerate(image_ids):
            info = coco.imgs[img_id]
            oh, ow = int(info["height"]), int(info["width"])
            orig_hw[t] = torch.tensor([oh, ow])
            sx, sy = IMAGE_SIZE / ow, IMAGE_SIZE / oh
            anns = coco.imgToAnns.get(img_id, [])
            max_seen = max(max_seen, len(anns))
            n_boxes += len(anns)
            stat["boxes"] += len(anns)
            stat["max"] = max(stat["max"], len(anns))
            if len(anns) > args.max_boxes:
                n_trunc += len(anns) - args.max_boxes
                stat["trunc"] += len(anns) - args.max_boxes
                stat["trunc_frames"] += 1
                anns = anns[: args.max_boxes]
            for i, a in enumerate(anns):
                x1, y1, w, h = a["bbox"]
                boxes[t, i] = torch.tensor(
                    [x1 * sx, y1 * sy, w * sx, h * sy, float(a["category_id"])]
                )
            counts[t] = len(anns)
        torch.save(
            {
                "boxes_512": boxes,
                "boxes_count": counts,
                "image_ids": torch.tensor(image_ids, dtype=torch.int64),
                "orig_hw": orig_hw,
            },
            out_dir / f"{clip_id}.pt",
        )

    print(
        f"[package] {root.name} {args.split}: {len(df)} clips, {n_boxes} "
        f"boxes, max/frame {max_seen}, truncated {n_trunc} "
        f"({100 * n_trunc / max(1, n_boxes):.4f}%) at max_boxes="
        f"{args.max_boxes}"
    )
    print(f"[package] pad width written to {out_dir.name}/*.pt: "
          f"max_boxes={args.max_boxes} (default {MAX_BOXES}); tensors are "
          f"[T, {args.max_boxes}, 5]")
    hdr = (f"{'cam':>3} {'name':<12} {'clips':>7} {'frames':>8} {'boxes':>10} "
           f"{'max/frame':>10} {'trunc_box':>10} {'trunc_frm':>10}")
    print("[package] per-camera density:")
    print("  " + hdr)
    for cam in sorted(per_cam):
        s = per_cam[cam]
        print(f"  {cam:>3} {_CAMERA_NAMES.get(cam, '?'):<12} {s['clips']:>7} "
              f"{s['frames']:>8} {s['boxes']:>10} {s['max']:>10} "
              f"{s['trunc']:>10} {s['trunc_frames']:>10}")
    if n_trunc:
        print("[package] WARNING: truncation occurred — consider a higher "
              "--max-boxes and re-run (plan §3.4). The per-camera table "
              "above names the dense camera(s).")


if __name__ == "__main__":
    main()
