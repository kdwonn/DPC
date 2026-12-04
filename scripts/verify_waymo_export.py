"""Gate a sharded Waymo export before any GPU time is spent on it.

The conversion writes ONE self-contained tree per converter process
(``clip_id`` / ``image_id`` are per-run counters, so the trees cannot share
them): 16 training shards ``shard00..15`` plus a single ``val`` tree, all
under ``$WAYMO_ROOT`` (all 5 cameras in every tree). This script checks that
the sharding lost nothing and counted nothing twice, before any training
reads the result.

Per root (R-checks; a root is one converter output tree)::

  R-1  df_metadata.csv exists; clip_id is unique inside the root; the
       clip_id set is a bijection with the .pt file stems in
       {split}_video_tensors
  R-2  each (parent_video_id, camera_name) group has contiguous
       subvideo_idx 0..k-1, and num_frames == 16 on every row
  R-3  camera_name values are exactly --cameras; every parent_video_id
       holds the same clip count for every camera
  R-4  original_height / original_width are constant inside each
       (parent_video_id, camera_name) group and match the per-camera
       resolution map (FRONT/FRONT_LEFT/FRONT_RIGHT 1920x1280,
       SIDE_LEFT/SIDE_RIGHT 1920x886)
  R-5  COCO json: image count == 16 * n_clips; image_id unique; every
       df_metadata image_id resolves; categories are the 3 expected;
       COCO camera_id agrees with df camera_name; parent_video_id and
       context_name are 1:1
  R-6  spot-check K random clips: the .pt is uint8 [16, 3, 512, 512] with
       a sane value range, and — when {split}_boxes exists — boxes_count
       matches the COCO annotation count and box coordinates stay in
       [0, 512]

Across roots (U-checks), one group per split::

  U-1  totals: clips, frames, per-camera clips
  U-2  segment coverage: every context_name appears exactly once in the
       whole group. For the --coverage-split group the distinct count must
       equal --expect-segments (798 training segments).

context_name is the union key on purpose. parent_video_id is a per-run
``enumerate()`` over the shard's tfrecord dir, so it restarts at 0 in every
chunk and would show 16 copies of 0..49. context_name is the Waymo segment
name and is globally unique. A root whose split differs from
--coverage-split still gets every R-check and its own U-1/U-2 totals; only
the --expect-segments assertion is scoped to the coverage split.

Do NOT run this while a conversion is still writing — a partial tree fails
R-1 and R-5 by design.

Run after the conversion finishes::

    uv run python scripts/verify_waymo_export.py \
        --roots "$WAYMO_ROOT/*" \
        --cameras 1,2,3,4,5 --expect-segments 798

Exit code is 0 only when every check passes.
"""
from __future__ import annotations

import argparse
import gc
import glob as globlib
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.waymo import _parse_int_list  # noqa: E402

T_FRAMES = 16
IMAGE_SIZE = 512
COORD_EPS = 1e-2
_LABEL_FILE = {"training": "instances_train2020.json",
               "validation": "instances_val2020.json"}
_CAMERA_NAMES = {0: "UNKNOWN", 1: "FRONT", 2: "FRONT_LEFT", 3: "FRONT_RIGHT",
                 4: "SIDE_LEFT", 5: "SIDE_RIGHT"}
# (width, height) per camera id.
_RESOLUTION = {1: (1920, 1280), 2: (1920, 1280), 3: (1920, 1280),
               4: (1920, 886), 5: (1920, 886)}
_CATEGORIES = {1: "TYPE_VEHICLE", 2: "TYPE_PEDESTRIAN", 3: "TYPE_CYCLIST"}


@dataclass
class RootReport:
    """One converter output tree: what it holds and what failed."""

    root: Path
    split: str | None = None
    n_clips: int = 0
    n_frames: int = 0
    n_segments: int = 0
    per_cam: dict[int, int] = field(default_factory=dict)
    contexts: dict[str, int] = field(default_factory=dict)  # name -> pvid
    boxes_state: str = "-"
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def fail(self, check: str, msg: str) -> None:
        self.failures.append(f"{check}: {msg}")

    @property
    def ok(self) -> bool:
        return not self.failures


def detect_split(root: Path) -> tuple[str | None, str | None]:
    """Return (split, error). A root holds exactly one split's tensors."""
    found = [s for s in _LABEL_FILE if (root / f"{s}_video_tensors").is_dir()]
    if len(found) == 1:
        return found[0], None
    if not found:
        return None, "no {training,validation}_video_tensors directory"
    return None, f"ambiguous root: both splits present ({found})"


def check_dataframe(rep: RootReport, df: pd.DataFrame, tensor_dir: Path,
                    expected_cams: set[int]) -> bool:
    """R-1 .. R-4 — everything that reads only df_metadata + the file list.

    Returns False when the schema itself is wrong, so the caller can stop
    before the COCO and spot checks read columns that are not there.
    """
    required = {"parent_video_id", "clip_id", "subvideo_idx", "camera_name",
                "num_frames", "image_ids", "original_height", "original_width"}
    missing = required - set(df.columns)
    if missing:
        rep.fail("R-1", f"df_metadata missing columns {sorted(missing)}")
        return False

    # R-1 clip_id unique, and a bijection with the .pt files on disk.
    clip_ids = df["clip_id"].astype(int)
    dupes = clip_ids[clip_ids.duplicated()].unique().tolist()
    if dupes:
        rep.fail("R-1", f"{len(dupes)} duplicate clip_id(s), e.g. {dupes[:5]}")
    stems = {int(p.stem) for p in tensor_dir.glob("*.pt") if p.stem.isdigit()}
    on_disk = len(list(tensor_dir.glob("*.pt")))
    if on_disk != len(stems):
        rep.fail("R-1", f"{on_disk - len(stems)} .pt file(s) with a "
                        "non-integer name")
    only_csv = sorted(set(clip_ids) - stems)[:5]
    only_disk = sorted(stems - set(clip_ids))[:5]
    if only_csv or only_disk:
        rep.fail("R-1", f"clip_id/file mismatch: {len(df)} rows vs {on_disk} "
                        f".pt; missing files e.g. {only_csv}; orphan files "
                        f"e.g. {only_disk}")

    # R-2 num_frames and the image_ids list agree on 16 everywhere.
    bad_nf = df.loc[df["num_frames"].astype(int) != T_FRAMES, "clip_id"]
    if len(bad_nf):
        rep.fail("R-2", f"{len(bad_nf)} clip(s) with num_frames != "
                        f"{T_FRAMES}, e.g. {bad_nf.head(5).tolist()}")
    bad_len = [int(r["clip_id"]) for _, r in df.iterrows()
               if len(_parse_int_list(r["image_ids"])) != T_FRAMES]
    if bad_len:
        rep.fail("R-2", f"{len(bad_len)} clip(s) whose image_ids list is not "
                        f"{T_FRAMES} long, e.g. {bad_len[:5]}")

    # R-3 camera set.
    cams = {int(c) for c in df["camera_name"].unique()}
    if cams != expected_cams:
        rep.fail("R-3", f"camera_name set {sorted(cams)} != expected "
                        f"{sorted(expected_cams)}")
    rep.per_cam = {c: int((df["camera_name"].astype(int) == c).sum())
                   for c in sorted(cams)}

    n_bad_sub, n_bad_res, n_bad_bal = 0, 0, 0
    ex_sub: list[str] = []
    ex_res: list[str] = []
    ex_bal: list[str] = []
    for pvid, g_pv in df.groupby("parent_video_id"):
        counts = {int(c): len(g) for c, g in g_pv.groupby("camera_name")}
        # R-3 every camera of a segment must hold the same clip count.
        if cams and set(counts) != cams:
            n_bad_bal += 1
            if len(ex_bal) < 3:
                ex_bal.append(f"pvid {pvid}: cameras {sorted(counts)}")
        elif len(set(counts.values())) > 1:
            n_bad_bal += 1
            if len(ex_bal) < 3:
                ex_bal.append(f"pvid {pvid}: per-camera clips {counts}")
        for cam, g in g_pv.groupby("camera_name"):
            # R-2 contiguous subvideo_idx 0..k-1.
            sub = sorted(int(v) for v in g["subvideo_idx"])
            if sub != list(range(len(sub))):
                n_bad_sub += 1
                if len(ex_sub) < 3:
                    ex_sub.append(f"pvid {pvid} cam {cam}: {sub[:6]}...")
            # R-4 resolution constant inside the group and per the map.
            exp = _RESOLUTION.get(int(cam))
            hs = {h for s in g["original_height"] for h in _parse_int_list(s)}
            ws = {w for s in g["original_width"] for w in _parse_int_list(s)}
            if len(hs) != 1 or len(ws) != 1:
                n_bad_res += 1
                if len(ex_res) < 3:
                    ex_res.append(f"pvid {pvid} cam {cam}: non-constant "
                                  f"h={sorted(hs)} w={sorted(ws)}")
            elif exp is not None and (next(iter(ws)), next(iter(hs))) != exp:
                n_bad_res += 1
                if len(ex_res) < 3:
                    ex_res.append(f"pvid {pvid} cam {cam}: "
                                  f"{next(iter(ws))}x{next(iter(hs))} != "
                                  f"{exp[0]}x{exp[1]}")
    if n_bad_sub:
        rep.fail("R-2", f"{n_bad_sub} group(s) with non-contiguous "
                        f"subvideo_idx: {ex_sub}")
    if n_bad_bal:
        rep.fail("R-3", f"{n_bad_bal} segment(s) with unequal per-camera clip "
                        f"counts: {ex_bal}")
    if n_bad_res:
        rep.fail("R-4", f"{n_bad_res} group(s) with a bad resolution: "
                        f"{ex_res}")

    rep.n_clips = len(df)
    rep.n_frames = int(df["num_frames"].astype(int).sum())
    rep.n_segments = int(df["parent_video_id"].nunique())
    return True


def check_coco(rep: RootReport, df: pd.DataFrame, ann_path: Path
               ) -> tuple[dict[int, tuple[int, int]], Counter]:
    """R-5 — returns (image_id -> (camera_id, pvid), ann count per image)."""
    if not ann_path.exists():
        rep.fail("R-5", f"missing {ann_path.name}")
        return {}, Counter()
    with ann_path.open() as fh:
        data = json.load(fh)

    cats = {int(c["id"]): c["name"] for c in data.get("categories", [])}
    if cats != _CATEGORIES:
        rep.fail("R-5", f"categories {cats} != expected {_CATEGORIES}")

    images = data.get("images", [])
    img_meta: dict[int, tuple[int, int]] = {}
    ctx_of_pvid: dict[int, set[str]] = defaultdict(set)
    pvid_of_ctx: dict[str, set[int]] = defaultdict(set)
    n_dup = 0
    for im in images:
        iid = int(im["id"])
        if iid in img_meta:
            n_dup += 1
        img_meta[iid] = (int(im.get("camera_id", -1)),
                         int(im.get("parent_video_id", -1)))
        ctx = im.get("context_name")
        if ctx is not None:
            ctx_of_pvid[int(im.get("parent_video_id", -1))].add(str(ctx))
            pvid_of_ctx[str(ctx)].add(int(im.get("parent_video_id", -1)))
    if n_dup:
        rep.fail("R-5", f"{n_dup} duplicate image_id(s) in the COCO json")
    expect_imgs = T_FRAMES * rep.n_clips
    if len(images) != expect_imgs:
        rep.fail("R-5", f"{len(images)} image records != {T_FRAMES} * "
                        f"{rep.n_clips} clips = {expect_imgs}")

    # parent_video_id <-> context_name must be 1:1, or the union key breaks.
    bad_fwd = {p: sorted(c) for p, c in ctx_of_pvid.items() if len(c) != 1}
    bad_rev = {c: sorted(p) for c, p in pvid_of_ctx.items() if len(p) != 1}
    if bad_fwd or bad_rev:
        rep.fail("R-5", "parent_video_id <-> context_name is not 1:1: "
                        f"{list(bad_fwd.items())[:3]} "
                        f"{list(bad_rev.items())[:3]}")
    rep.contexts = {next(iter(c)): p for p, c in ctx_of_pvid.items()
                    if len(c) == 1}
    if not rep.contexts:
        rep.notes.append("no context_name in the COCO images "
                         "(--add_waymo_info off?) — union coverage skipped")

    # Every df image_id resolves, and its camera matches the clip's.
    n_unresolved, n_cam_mismatch, n_pv_mismatch = 0, 0, 0
    ex_unres: list[int] = []
    for _, row in df.iterrows():
        cam = int(row["camera_name"])
        pvid = int(row["parent_video_id"])
        for iid in _parse_int_list(row["image_ids"]):
            meta = img_meta.get(iid)
            if meta is None:
                n_unresolved += 1
                if len(ex_unres) < 5:
                    ex_unres.append(iid)
                continue
            if meta[0] not in (-1, cam):
                n_cam_mismatch += 1
            if meta[1] not in (-1, pvid):
                n_pv_mismatch += 1
    if n_unresolved:
        rep.fail("R-5", f"{n_unresolved} df image_id(s) have no image record, "
                        f"e.g. {ex_unres}")
    if n_cam_mismatch:
        rep.fail("R-5", f"{n_cam_mismatch} image(s) whose COCO camera_id "
                        "disagrees with df camera_name")
    if n_pv_mismatch:
        rep.fail("R-5", f"{n_pv_mismatch} image(s) whose COCO "
                        "parent_video_id disagrees with df")

    ann_count = Counter(int(a["image_id"]) for a in data.get("annotations", []))
    del data, images
    gc.collect()
    return img_meta, ann_count


def check_spot(rep: RootReport, df: pd.DataFrame, root: Path, split: str,
               ann_count: Counter, n_spot: int, rng: random.Random) -> None:
    """R-6 — load K random clips and read the pixels and the boxes."""
    if n_spot <= 0:
        rep.boxes_state = "skipped"
        return
    boxes_dir = root / f"{split}_boxes"
    have_boxes = boxes_dir.is_dir()
    rep.boxes_state = "checked" if have_boxes else "absent"
    rows = df.sample(n=min(n_spot, len(df)), random_state=rng.randrange(2**31))
    pad_widths: set[int] = set()
    for _, row in rows.iterrows():
        clip_id = int(row["clip_id"])
        vid_path = root / f"{split}_video_tensors" / f"{clip_id}.pt"
        try:
            vid = torch.load(vid_path, map_location="cpu", weights_only=True)
        except Exception as exc:  # unreadable / truncated file
            rep.fail("R-6", f"clip {clip_id}: cannot load .pt ({exc})")
            continue
        if not torch.is_tensor(vid):
            rep.fail("R-6", f"clip {clip_id}: .pt is {type(vid)}, not a tensor")
            continue
        if vid.dtype != torch.uint8:
            rep.fail("R-6", f"clip {clip_id}: dtype {vid.dtype} != uint8")
        if tuple(vid.shape) != (T_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE):
            rep.fail("R-6", f"clip {clip_id}: shape {tuple(vid.shape)} != "
                            f"({T_FRAMES}, 3, {IMAGE_SIZE}, {IMAGE_SIZE})")
            continue
        # uint8 bounds are vacuous; a black or constant clip is the real risk.
        fv = vid.float()
        mean, std = float(fv.mean()), float(fv.std())
        if not (2.0 < mean < 253.0) or std < 1.0:
            rep.fail("R-6", f"clip {clip_id}: degenerate pixels "
                            f"(mean {mean:.1f}, std {std:.2f})")

        if not have_boxes:
            continue
        bpath = boxes_dir / f"{clip_id}.pt"
        if not bpath.exists():
            rep.fail("R-6", f"clip {clip_id}: {split}_boxes/{clip_id}.pt "
                            "missing")
            continue
        b = torch.load(bpath, map_location="cpu", weights_only=True)
        boxes, counts = b["boxes_512"], b["boxes_count"]
        pad = int(boxes.shape[1])
        pad_widths.add(pad)
        image_ids = _parse_int_list(row["image_ids"])
        if b["image_ids"].tolist() != image_ids:
            rep.fail("R-6", f"clip {clip_id}: boxes image_ids disagree with "
                            "df_metadata")
            continue
        for t, iid in enumerate(image_ids):
            # min(): a tree packaged below its density truncates on purpose.
            expect = min(ann_count.get(iid, 0), pad) if ann_count else None
            if expect is not None and int(counts[t]) != expect:
                rep.fail("R-6", f"clip {clip_id} frame {t}: boxes_count "
                                f"{int(counts[t])} != COCO {expect}")
                break
            v = boxes[t, : int(counts[t])]
            if v.numel() == 0:
                continue
            x2 = v[:, 0] + v[:, 2]
            y2 = v[:, 1] + v[:, 3]
            lo = float(v[:, :2].min())
            hi = float(max(x2.max(), y2.max()))
            if lo < -COORD_EPS or hi > IMAGE_SIZE + COORD_EPS:
                rep.fail("R-6", f"clip {clip_id} frame {t}: box coords out of "
                                f"[0, {IMAGE_SIZE}] (min {lo:.2f}, max "
                                f"{hi:.2f})")
                break
            bad_cls = sorted(set(v[:, 4].tolist()) - set(map(float,
                                                            _CATEGORIES)))
            if bad_cls:
                rep.fail("R-6", f"clip {clip_id} frame {t}: category "
                                f"{bad_cls} not in {sorted(_CATEGORIES)}")
                break
        if int(counts.max()) > pad:
            rep.fail("R-6", f"clip {clip_id}: boxes_count {int(counts.max())} "
                            f"exceeds the on-disk pad width {pad}")
    if len(pad_widths) > 1:
        rep.fail("R-6", f"mixed on-disk pad widths inside one root: "
                        f"{sorted(pad_widths)}")
    if pad_widths:
        rep.notes.append(f"boxes pad width {sorted(pad_widths)[0]}")


def check_root(root: Path, expected_cams: set[int], n_spot: int,
               rng: random.Random) -> RootReport:
    rep = RootReport(root=root)
    split, err = detect_split(root)
    if err:
        rep.fail("R-1", err)
        return rep
    rep.split = split
    tensor_dir = root / f"{split}_video_tensors"
    meta_path = tensor_dir / "df_metadata.csv"
    if not meta_path.exists():
        rep.fail("R-1", "df_metadata.csv missing")
        return rep
    df = pd.read_csv(meta_path)
    if df.empty:
        rep.fail("R-1", "df_metadata.csv has no rows")
        return rep

    if check_dataframe(rep, df, tensor_dir, expected_cams):
        _, ann_count = check_coco(rep, df, root / "annotations" /
                                  _LABEL_FILE[split])
        check_spot(rep, df, root, split, ann_count, n_spot, rng)
    del df
    gc.collect()
    return rep


def report_union(reports: list[RootReport], coverage_split: str,
                 expect_segments: int) -> list[str]:
    """U-1 / U-2, one group per split. Returns the failure list."""
    failures: list[str] = []
    by_split: dict[str, list[RootReport]] = defaultdict(list)
    for r in reports:
        if r.split:
            by_split[r.split].append(r)

    for split in sorted(by_split):
        group = by_split[split]
        clips = sum(r.n_clips for r in group)
        frames = sum(r.n_frames for r in group)
        per_cam: Counter = Counter()
        for r in group:
            per_cam.update(r.per_cam)
        print(f"\n[union] split={split}  roots={len(group)}  clips={clips}  "
              f"frames={frames}")
        for cam in sorted(per_cam):
            print(f"  cam {cam} {_CAMERA_NAMES.get(cam, '?'):<12} "
                  f"{per_cam[cam]:>7} clips  "
                  f"{per_cam[cam] * T_FRAMES:>9} frames")
        if len(set(per_cam.values())) > 1:
            failures.append(f"U-1 [{split}]: per-camera clip totals differ "
                            f"{dict(per_cam)}")

        # U-2 segment coverage, keyed on the globally unique context_name.
        owners: dict[str, list[str]] = defaultdict(list)
        for r in group:
            for ctx in r.contexts:
                owners[ctx].append(r.root.name)
        dupes = {c: o for c, o in owners.items() if len(o) > 1}
        if not owners:
            print("  segments: no context_name available — coverage skipped")
            continue
        print(f"  segments: {len(owners)} distinct context_name, "
              f"{len(dupes)} duplicated across roots")
        if dupes:
            failures.append(f"U-2 [{split}]: {len(dupes)} segment(s) appear in "
                            f"more than one root, e.g. "
                            f"{list(dupes.items())[:3]}")
        if split == coverage_split and len(owners) != expect_segments:
            failures.append(f"U-2 [{split}]: {len(owners)} distinct segments "
                            f"!= --expect-segments {expect_segments}")
    return failures


def resolve_roots(spec: str) -> list[Path]:
    out: list[Path] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        hits = sorted(globlib.glob(part))
        if not hits:
            raise SystemExit(f"[verify] no path matches {part!r}")
        out.extend(Path(h) for h in hits if Path(h).is_dir())
    if not out:
        raise SystemExit("[verify] --roots resolved to no directory")
    return sorted(set(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--roots", required=True,
                    help="comma-separated tree paths, globs allowed")
    ap.add_argument("--cameras", default="1,2,3,4,5",
                    help="expected camera_name set (default all 5 cameras)")
    ap.add_argument("--expect-segments", type=int, default=798,
                    help="distinct segments in the --coverage-split group")
    ap.add_argument("--coverage-split", default="training",
                    choices=tuple(_LABEL_FILE))
    ap.add_argument("--spot", type=int, default=8,
                    help="clips per root to load and inspect (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    roots = resolve_roots(args.roots)
    expected_cams = {int(c) for c in args.cameras.split(",") if c.strip()}
    rng = random.Random(args.seed)

    print(f"[verify] {len(roots)} root(s); expected cameras "
          f"{sorted(expected_cams)}; spot {args.spot} clip(s) per root")
    reports = [check_root(r, expected_cams, args.spot, rng) for r in roots]

    name_w = max(len(r.root.name) for r in reports)
    hdr = (f"{'root':<{name_w}} {'split':<10} {'clips':>7} {'frames':>8} "
           f"{'segs':>5} {'cams':<14} {'boxes':<8} {'status'}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in reports:
        cams = ",".join(str(c) for c in sorted(r.per_cam)) or "-"
        print(f"{r.root.name:<{name_w}} {str(r.split or '?'):<10} "
              f"{r.n_clips:>7} {r.n_frames:>8} {r.n_segments:>5} "
              f"{cams:<14} {r.boxes_state:<8} "
              f"{'PASS' if r.ok else f'FAIL ({len(r.failures)})'}")

    union_failures = report_union(reports, args.coverage_split,
                                  args.expect_segments)

    n_fail = sum(len(r.failures) for r in reports) + len(union_failures)
    notes = [(r.root.name, n) for r in reports for n in r.notes]
    if notes:
        print("\n[verify] notes:")
        for name, note in notes:
            print(f"  {name}: {note}")
    if n_fail:
        print(f"\n[verify] {n_fail} FAILURE(S):")
        for r in reports:
            for f in r.failures:
                print(f"  {r.root.name} {f}")
        for f in union_failures:
            print(f"  <union> {f}")
        raise SystemExit(1)
    print("\n[verify] ALL CHECKS PASS")


if __name__ == "__main__":
    main()
