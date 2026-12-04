"""Waymo camera frames reader.

Serves the WaymoCOCO-style export produced by the Flow-World-Models converter
(``scripts/export_waymo_x5.sh`` runs it). Layout under one ``dataset_path`` work dir::

    {training,validation}_video_tensors/{clip_id}.pt   uint8 [16, 3, 512, 512]
    {training,validation}_video_tensors/df_metadata.csv
    annotations/instances_{train,val}2020.json          COCO 2D boxes (3 classes)
    {training,validation}_boxes/{clip_id}.pt            scripts/package_waymo_labels.py
    {training,validation}_depth/{clip_id}.pt            scripts/generate_waymo_depth.py

The plain WM train loader emits frames only. ``emit_boxes`` adds the padded
per-clip box tensors (512-pixel space) for the co-trained hook, the
head training and the benchmark GT path; ``emit_depth`` adds the DAv2 pseudo-depth maps. Dense
CenterNet targets exist nowhere on disk — one GPU-side builder in
``models/waymo_heads.py`` serves every consumer.

Box tensors are ``float32 [16, MAX_BOXES, 5]`` rows ``(x1, y1, w, h, cls)``
already scaled into 512×512 space, zero-padded, with ``boxes_count`` int64
[16]. The COCO JSON itself stays in ORIGINAL camera coordinates — only the
benchmark's mAP path reads it, via pycocotools. ``MAX_BOXES`` is a
per-export packaging choice (128 for every ``waymo_x5`` tree), so ``max_boxes``
zero-pads every tree to one common width if roots packaged at different widths
are concatenated; the x5 corpus needs no padding.

Cameras: one export tree may hold several
of the 5 WOD cameras. ``camera_name`` is 1 FRONT, 2 FRONT_LEFT, 3
FRONT_RIGHT, 4 SIDE_LEFT, 5 SIDE_RIGHT; front-family frames are 1920×1280
and the two side frames are 1920×886, both squashed anisotropically to
512×512, so the original→512 factors differ PER CAMERA and every
coordinate crossing must read the per-row ``orig_hw``. ``cameras`` keeps
only the listed views. ``build_multi_root_dataset`` concatenates
several export trees: ``clip_id`` is a per-RUN counter in the converter, so
each converter run owns its own tree and ids are only unique WITHIN a root.

Segment mode: the export's clips are contiguous and non-overlapping within
each ``(parent_video_id, camera_name)``, so a segment's 10–12 clip
files concatenate back into the original ≤192-frame strip. Grouping by
``parent_video_id`` ALONE is a bug once a tree is multi-camera: it would
interleave views into one pseudo-strip and cut windows that jump camera
mid-clip. ``frame_stride=s`` slices
``[start : start + 16*s : s]`` windows out of that strip (10/s Hz);
``random_start=true`` draws ``start ~ U[0, L-(15s+1)]`` per sample (random
temporal crop — train loader only, validation keeps fixed windows). Windows
are stitched from the EXISTING per-clip files (no repack on disk) by
full-file loads + strided-slice copies; see ``_get_window``. The default
``frame_stride=1, random_start=false`` takes the per-clip path. In segment mode ``emit_metadata`` emits ``parent_video_id`` /
``camera_name`` / ``start`` / ``frame_stride`` instead of ``clip_id`` (a
window may span several clips); ``image_ids`` / ``orig_hw`` stay correct via
a per-segment join built at init.

``emit_actions`` joins an ego-motion sidecar
(``{dataset_path}/ego/by_image_id_{split}.parquet`` with columns ``image_id, x,
y, yaw``; the released models are action-free and no script here writes it) via ``image_ids`` at init and emits ``action`` float32 [15, 3]: per-step SE(2) relative pose between
consecutive SAMPLED frames, ``(dforward, dlateral_left, dyaw) /
action_scales`` — exact at any stride. Both loaders emit it (``sample()``
and the benchmark require actions once ``model.action_dim > 0``).

``hflip_prob`` draws one Bernoulli per item and, if it
fires, mirrors every spatial field left-right together (video, boxes,
depth, ego actions — see ``_hflip_item``), AFTER the item/window is fully
assembled and BEFORE dense CenterNet targets are built from the boxes.
Refused with ``latents_dir`` set (cached tokens can't be flipped);
``build_loaders`` applies it to the TRAIN loader only.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

_SPLITS = ("training", "validation")


def _parse_int_list(s: str) -> list[int]:
    # df_metadata stores python-list reprs.
    return list(map(int, s.strip("[]").split(",")))


def _pad_boxes(boxes: torch.Tensor, max_boxes: int | None) -> torch.Tensor:
    """Zero-pad the padded-box axis to a common width across export trees.

    Rows past ``boxes_count`` are padding by construction, so widening is
    value-preserving; narrowing would DROP real rows and raises instead.
    """
    if max_boxes is None or boxes.shape[1] == max_boxes:
        return boxes
    if boxes.shape[1] > max_boxes:
        raise ValueError(
            f"boxes are packed at {boxes.shape[1]} > max_boxes={max_boxes} — "
            f"narrowing would drop real rows; raise max_boxes instead"
        )
    pad = boxes.new_zeros(
        (boxes.shape[0], max_boxes - boxes.shape[1], boxes.shape[2])
    )
    return torch.cat([boxes, pad], dim=1)


def _hflip_item(item: dict, image_size: int) -> dict:
    """Mirror one dataset item across the width axis.

    Pure (input not mutated) and algebraically involutive: video/depth/action/
    metadata round-trip bit-exact; ``boxes`` round-trip to ~3e-5 px
    (``image_size - x1 - w`` applied twice in fp32 is not bitwise). Transforms
    every spatial field present in ``item``:

    - ``video``: ``{"main": [T,3,H,W], ...}`` -> flipped along W (``dim=-1``).
    - ``boxes``: ``[T, MAX_BOXES, 5]`` rows ``(x1, y1, w, h, cls)`` in
      ``image_size``-px space -> ``x1' = image_size - x1 - w`` for rows
      ``< boxes_count[t]`` only (``y1``/``w``/``h``/``cls`` unchanged);
      padding rows keep their on-disk zeros, masked by ``boxes_count``,
      which itself passes through unchanged.
    - ``depth``: ``[T, H, W]`` -> flipped along W.
    - ``action``: ``[T-1, 3]`` rows ``(dforward, dlateral_left, dyaw)`` ->
      the last two columns negate (ego frame: a left-right mirror flips
      lateral offset and yaw sign; forward is unchanged).

    Metadata (``clip_id``, ``image_ids``, ``orig_hw``,
    ``parent_video_id``/``camera_name``/``start``/``frame_stride``) passes
    through unchanged — none of it is spatial. ``det_targets`` must not be
    built yet (dense grids are never flipped — call this before building
    them) and ``latents`` must not be present (cached encoder tokens can't
    be flipped; ``WaymoDataset`` refuses ``hflip_prob>0`` with
    ``latents_dir``) — both raise.
    """
    if "latents" in item:
        raise ValueError(
            "cannot hflip a 'latents' item — cached encoder tokens can't be "
            "flipped (WaymoDataset refuses hflip_prob>0 with latents_dir)"
        )
    if "det_targets" in item:
        raise ValueError(
            "cannot hflip an item with 'det_targets' already built — flip "
            "boxes first, then build targets from the flipped boxes"
        )
    out = dict(item)
    if "video" in item:
        out["video"] = {k: v.flip(dims=[-1]) for k, v in item["video"].items()}
    if "boxes" in item:
        boxes = item["boxes"]
        count = item["boxes_count"]
        idx = torch.arange(boxes.shape[1], device=boxes.device).unsqueeze(0)
        mask = idx < count.unsqueeze(1)  # [T, MAX_BOXES]
        x1, w = boxes[..., 0], boxes[..., 2]
        flipped = boxes.clone()
        flipped[..., 0] = torch.where(mask, image_size - x1 - w, x1)
        out["boxes"] = flipped
    if "depth" in item:
        out["depth"] = item["depth"].flip(dims=[-1])
    if "action" in item:
        action = item["action"].clone()
        action[:, 1:] = -action[:, 1:]
        out["action"] = action
    return out


def _relative_actions(pose: torch.Tensor,
                      scales: tuple[float, ...]) -> torch.Tensor:
    """SE(2) relative pose between consecutive rows of ``pose``.

    ``pose`` float64 [T, 3] rows (x, y, yaw), global frame -> float32
    [T-1, 3] rows (dforward, dlateral_left, dyaw) / ``scales``. Row t is
    the ego motion from frame t to frame t+1, expressed in frame t's body
    frame. Float64 in, on purpose: global coordinates sit
    at ~1e4 m while dlateral is mm-scale — float32 differencing would
    cancel it into noise.
    """
    if pose.dtype != torch.float64:
        raise TypeError(f"pose must be float64, got {pose.dtype}")
    d = pose[1:, :2] - pose[:-1, :2]
    yaw = pose[:-1, 2]
    c, s = yaw.cos(), yaw.sin()
    fwd = c * d[:, 0] + s * d[:, 1]
    lat = -s * d[:, 0] + c * d[:, 1]
    dyaw = (pose[1:, 2] - pose[:-1, 2] + math.pi) % (2 * math.pi) - math.pi
    out = torch.stack([fwd, lat, dyaw], dim=-1)
    return (out / torch.tensor(scales, dtype=torch.float64)).float()


class WaymoDataset(Dataset):
    """One item per converted clip; deterministic clip_id order."""

    def __init__(
        self,
        dataset_path: str,
        split: str = "training",
        emit_boxes: bool = False,
        emit_depth: bool = False,
        emit_metadata: bool = False,
        val_mini: bool = False,
        latents_dir: str | None = None,
        det_targets_grid: int | None = None,
        frame_stride: int = 1,
        random_start: bool = False,
        samples_per_segment: int | None = None,
        emit_actions: bool = False,
        action_scales: tuple[float, float, float] = (3.0, 0.01, 0.05),
        cameras: tuple[int, ...] | None = None,
        max_boxes: int | None = None,
        expect_latent_tokens: int | None = None,
        hflip_prob: float = 0.0,
    ):
        if not os.path.isabs(str(dataset_path)):
            raise ValueError(
                f"dataset_path must be absolute (hydra.job.chdir=true breaks "
                f"relative paths), got {dataset_path!r}"
            )
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")
        root = Path(dataset_path)
        self.video_dir = root / f"{split}_video_tensors"
        self.boxes_dir = root / f"{split}_boxes"
        self.depth_dir = root / f"{split}_depth"
        meta_path = self.video_dir / "df_metadata.csv"
        if not meta_path.is_file():
            raise FileNotFoundError(f"df_metadata.csv not found: {meta_path}")

        df = pd.read_csv(meta_path)
        # clip_id is the ONLY file key (video/latents/boxes/depth all read
        # {clip_id}.pt). The converter assigns it as a per-run counter, so a
        # tree assembled from two converter runs would silently alias files —
        # and the resume logic of the depth pass would call the
        # collision "already cached". Fail here instead.
        if not df["clip_id"].is_unique:
            dupes = df["clip_id"][df["clip_id"].duplicated()].unique()[:5]
            raise ValueError(
                f"clip_id is not unique in {meta_path} (e.g. {list(dupes)}) — "
                f"one export tree per converter run; concatenate trees with "
                f"build_multi_root_dataset instead of merging them"
            )
        self.cameras = tuple(int(c) for c in cameras) if cameras else None
        if self.cameras is not None:
            df = df[df["camera_name"].isin(self.cameras)].reset_index(drop=True)
            if df.empty:
                raise ValueError(
                    f"cameras={self.cameras} selected 0 clips in {meta_path} "
                    f"(available: {sorted(pd.read_csv(meta_path)['camera_name'].unique())})"
                )
        if val_mini:
            # First subclip per (parent_video, camera), FlowWM's val_mini
            # semantics. `.min()` not `.first()`: the answer must not depend on
            # the CSV row order.
            keep = (
                df.groupby(["parent_video_id", "camera_name"])["clip_id"]
                .min()
                .tolist()
            )
            df = df[df["clip_id"].isin(set(keep))].reset_index(drop=True)
        self.df = df.sort_values("clip_id").reset_index(drop=True)
        # Common padded width when trees packaged at different MAX_BOXES are
        # concatenated.
        self.max_boxes = int(max_boxes) if max_boxes else None

        self.emit_boxes = bool(emit_boxes)
        self.emit_depth = bool(emit_depth)
        self.emit_metadata = bool(emit_metadata)
        # Dense CenterNet targets built per clip INSIDE the DataLoader
        # workers: the splat loop is row-independent, so per-clip building is
        # value-identical to the in-forward per-batch call, but off the main
        # process. The value is the co-train
        # head's OUTPUT grid (64 = stride-8 at 512 px); the model asserts
        # the match at consume time.
        self.det_targets_grid = int(det_targets_grid) if det_targets_grid else None
        if self.det_targets_grid and not emit_boxes:
            raise ValueError("det_targets_grid requires emit_boxes=true")
        # Pre-extracted encoder latents: items emit "latents" (bf16 [16, N, D]
        # tokens) INSTEAD of "video".
        self.latents_dir = Path(latents_dir) if latents_dir else None
        if self.latents_dir is not None:
            if not self.latents_dir.is_dir():
                raise FileNotFoundError(
                    f"latents_dir does not exist: {self.latents_dir}"
                )
            # Fail at init, not at a random step hours in: every clip of
            # THIS split view must be cached.
            missing = [
                int(cid) for cid in self.df["clip_id"]
                if not (self.latents_dir / f"{int(cid)}.pt").is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"latents_dir is missing {len(missing)}/{len(self.df)} "
                    f"clips (first: {missing[:5]}) — extraction incomplete?"
                )
            # Resolution guard: a cache holds ONE encoder input size (tokens/frame
            # = (image_size/16)²). Refuse a mismatch at init — the manifest if
            # it has the field, else the first clip's actual shape — instead of
            # a reshape failure inside a worker.
            if expect_latent_tokens is not None:
                expect = int(expect_latent_tokens)
                meta_f = self.latents_dir / "meta.json"
                got = None
                if meta_f.is_file():
                    try:
                        meta = json.loads(meta_f.read_text())
                    except ValueError as e:
                        raise ValueError(
                            f"corrupt latent-cache manifest {meta_f}: {e}"
                        ) from e
                    got = meta.get("tokens_per_frame")
                    if got is not None and int(got) != expect:
                        raise ValueError(
                            f"latents_dir {self.latents_dir} was extracted at "
                            f"image_size {meta.get('image_size')} "
                            f"({got} tokens/frame) but this run needs "
                            f"{expect} tokens/frame — use a cache of the "
                            f"matching size"
                        )
                # No tokens_per_frame in the manifest: check the first clip's
                # actual shape instead.
                probe_id = int(self.df["clip_id"].iloc[0])
                z0 = (torch.load(self.latents_dir / f"{probe_id}.pt",
                                 map_location="cpu", weights_only=True)
                      if got is None else None)
                if z0 is not None and (z0.ndim != 3 or int(z0.shape[1]) != expect):
                    raise ValueError(
                        f"latents_dir {self.latents_dir} holds "
                        f"{tuple(z0.shape)} per clip (N={z0.shape[1] if z0.ndim == 3 else '?'} "
                        f"tokens/frame) but this run needs N={expect} — a "
                        f"cache from a different encoder input size"
                    )
        # Per-clip random hflip. Cached latent tokens
        # were extracted from the un-flipped video, so a flip drawn here
        # would silently desync "latents" from "video" — refuse instead.
        self.hflip_prob = float(hflip_prob)
        if not 0.0 <= self.hflip_prob <= 1.0:
            raise ValueError(f"hflip_prob must be in [0, 1], got {hflip_prob!r}")
        if self.hflip_prob > 0.0 and self.latents_dir is not None:
            raise ValueError(
                "hflip_prob>0 with latents_dir — cached encoder tokens "
                "can't be flipped; extract a fresh cache or set "
                "hflip_prob=0"
            )

        if self.emit_boxes and not self.boxes_dir.is_dir():
            raise FileNotFoundError(
                f"emit_boxes=true but {self.boxes_dir} does not exist — run "
                f"scripts/package_waymo_labels.py first"
            )
        if self.emit_depth and not self.depth_dir.is_dir():
            raise FileNotFoundError(
                f"emit_depth=true but {self.depth_dir} does not exist — run "
                f"scripts/generate_waymo_depth.py first"
            )

        # ---- segment mode (temporal windows; module docstring) ---------- #
        self.frame_stride = int(frame_stride)
        self.random_start = bool(random_start)
        if self.frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")
        if samples_per_segment is not None and not self.random_start:
            raise ValueError("samples_per_segment requires random_start=true")
        self.samples_per_segment = (
            int(samples_per_segment) if samples_per_segment else 12
        )
        self._segment_mode = self.frame_stride != 1 or self.random_start
        if self._segment_mode:
            span = 15 * self.frame_stride + 1  # frames a window touches
            segments = []
            # Group by (segment, CAMERA): one strip per view. Grouping by
            # parent_video_id alone would concatenate 5 views into one fake
            # 960-frame strip and cut windows that teleport between cameras.
            # mergesort = stable, so the order is reproducible run to run.
            for (pid, cam), g in self.df.groupby(
                ["parent_video_id", "camera_name"], sort=False
            ):
                g = g.sort_values("subvideo_idx", kind="mergesort")
                if not (g["num_frames"] == 16).all():
                    raise ValueError(
                        f"segment {pid} camera {cam} has clips with "
                        f"num_frames != 16 — the stitch math assumes 16 "
                        f"frames per clip file"
                    )
                if list(g["subvideo_idx"]) != list(range(len(g))):
                    raise ValueError(
                        f"segment {pid} camera {cam} has non-contiguous "
                        f"subvideo_idx {list(g['subvideo_idx'])} — the strip "
                        f"would not be a contiguous frame sequence"
                    )
                if g["original_height"].nunique() > 1 or g["original_width"].nunique() > 1:
                    raise ValueError(
                        f"segment {pid} camera {cam} mixes frame resolutions "
                        f"— the 512→original rescale is per-strip"
                    )
                segments.append(
                    {
                        "pid": int(pid),
                        "cam": int(cam),
                        "clip_ids": [int(c) for c in g["clip_id"]],
                        "L": 16 * len(g),
                        "image_ids": [
                            i
                            for s in g["image_ids"]
                            for i in _parse_int_list(s)
                        ],
                        "orig_hw": (
                            _parse_int_list(g.iloc[0]["original_height"])[0],
                            _parse_int_list(g.iloc[0]["original_width"])[0],
                        ),
                    }
                )
            # Deterministic global order regardless of groupby order.
            segments.sort(key=lambda s: s["clip_ids"][0])
            kept = [s for s in segments if s["L"] >= span]
            if not kept:
                longest = max(s["L"] for s in segments)
                raise ValueError(
                    f"no segment fits a 16-frame window at frame_stride="
                    f"{self.frame_stride} (needs {span} frames; longest "
                    f"segment has {longest})"
                )
            self._segments = kept
            self.n_dropped_segments = len(segments) - len(kept)
            if not self.random_start:
                # Fixed non-overlapping windows tiled at 16*stride; a
                # segment with span <= L < 16*stride still yields one
                # window at start 0. (Stride 1 without random_start takes the
                # per-clip path and never builds this.)
                step = 16 * self.frame_stride
                self._windows = [
                    (si, w * step)
                    for si, s in enumerate(self._segments)
                    for w in range(max(s["L"] // step, 1))
                ]

        # ---- ego-motion actions ------------------------------------------ #
        # Per-frame (x, y, yaw) from the ego-motion sidecar, joined once via
        # image_ids; __getitem__ derives the per-step SE(2) relative pose
        # between the frames it actually sampled — exact at any stride.
        self.emit_actions = bool(emit_actions)
        self.action_scales = tuple(float(v) for v in action_scales)
        if self.emit_actions:
            if len(self.action_scales) != 3 or min(self.action_scales) <= 0:
                raise ValueError(
                    f"action_scales must be 3 positive floats (fwd m, lat m, "
                    f"yaw rad), got {action_scales!r}"
                )
            ego_path = root / "ego" / f"by_image_id_{split}.parquet"
            if not ego_path.is_file():
                raise FileNotFoundError(
                    f"emit_actions=true but {ego_path} does not exist (no "
                    f"script of this repository writes the ego-motion sidecar)"
                )
            ego = pd.read_parquet(
                ego_path, columns=["image_id", "x", "y", "yaw"]
            ).set_index("image_id")

            def gather(ids: list[int]) -> torch.Tensor:
                sub = ego.reindex(ids)  # keeps `ids` order
                if sub["x"].isna().any():
                    missing = [i for i, v in zip(ids, sub["x"]) if pd.isna(v)]
                    raise KeyError(
                        f"{len(missing)} image_ids missing from {ego_path} "
                        f"(first: {missing[:5]}) — sidecar stale?"
                    )
                return torch.tensor(sub.to_numpy(), dtype=torch.float64)

            if self._segment_mode:
                for seg in self._segments:
                    seg["pose"] = gather(seg["image_ids"])  # f64 [L, 3]
            else:
                self._clip_pose = {
                    int(row["clip_id"]): gather(_parse_int_list(row["image_ids"]))
                    for _, row in self.df.iterrows()
                }  # f64 [16, 3] each

    def __len__(self) -> int:
        if self._segment_mode:
            if self.random_start:
                return len(self._segments) * self.samples_per_segment
            return len(self._windows)
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        if self._segment_mode:
            if self.random_start:
                seg = self._segments[idx // self.samples_per_segment]
                max_start = seg["L"] - (15 * self.frame_stride + 1)
                # torch RNG: per-worker seeded by the DataLoader.
                start = int(torch.randint(0, max_start + 1, ()).item())
            else:
                si, start = self._windows[idx]
                seg = self._segments[si]
            return self._get_window(seg, start)
        row = self.df.iloc[idx]
        clip_id = int(row["clip_id"])
        if self.latents_dir is not None:
            z = torch.load(
                self.latents_dir / f"{clip_id}.pt", map_location="cpu",
                weights_only=True,
            )
            out: dict = {"latents": z}  # bf16 [16, N, D] encoder tokens
        else:
            video = torch.load(
                self.video_dir / f"{clip_id}.pt", map_location="cpu",
                weights_only=True,
            )
            out = {"video": {"main": video}}  # uint8 [16, 3, 512, 512]
        if self.emit_boxes:
            labels = torch.load(
                self.boxes_dir / f"{clip_id}.pt", map_location="cpu",
                weights_only=True,
            )
            out["boxes"] = _pad_boxes(labels["boxes_512"], self.max_boxes)
            out["boxes_count"] = labels["boxes_count"]  # int64 [16]
        if self.emit_depth:
            depth = torch.load(
                self.depth_dir / f"{clip_id}.pt", map_location="cpu",
                weights_only=True,
            )
            out["depth"] = depth.float()  # fp16 [16, 256, 256] -> fp32, meters
        if self.emit_actions:
            out["action"] = _relative_actions(
                self._clip_pose[clip_id], self.action_scales
            )  # float32 [15, 3]
        if self.emit_metadata:
            out["clip_id"] = clip_id
            out["image_ids"] = torch.tensor(
                _parse_int_list(row["image_ids"]), dtype=torch.int64
            )
            out["orig_hw"] = torch.tensor(
                [
                    _parse_int_list(row["original_height"])[0],
                    _parse_int_list(row["original_width"])[0],
                ],
                dtype=torch.int64,
            )
        # Per-clip Bernoulli hflip: one draw covers the
        # whole item so every field mirrors together. Global torch RNG, same
        # per-worker source `random_start` draws from above, so data order
        # stays a function of (seed, epoch). Only drawn when active, so
        # hflip_prob=0.0 (every eval/benchmark dataset) never perturbs the
        # RNG stream. Must run BEFORE det_targets are built below — a
        # splatted grid is never flipped.
        if self.hflip_prob > 0.0 and torch.rand(()).item() < self.hflip_prob:
            from models.waymo_heads import LABEL_IMAGE_SIZE

            out = _hflip_item(out, LABEL_IMAGE_SIZE)
        if self.emit_boxes and self.det_targets_grid:
            # Lazy import: keep the plain-WM loader free of the models
            # package (flat-layout convention: data/ -> models/ only on
            # the labeled paths that need the single-builder rule).
            from models.waymo_heads import build_centernet_targets

            out["det_targets"] = build_centernet_targets(
                out["boxes"], out["boxes_count"],
                grid=self.det_targets_grid, image_size=512,
            )  # dict of [16, ...] dense targets, fp32
        return out

    def _get_window(self, seg: dict, start: int) -> dict:
        """One 16-frame window ``[start : start + 16*stride : stride]``.

        Stitched from the per-clip files: positions map to (file, row) via
        ``divmod(pos, 16)``. Selected rows inside one file form an
        arithmetic range, so each part is a strided SLICE copied straight
        into a preallocated output. Full-file ``torch.load`` beats mmap on a
        network file system, and slice+``copy_`` beats fancy indexing and
        ``torch.cat``, which make an extra full-size copy.
        """
        stride = self.frame_stride
        pos = range(start, start + 16 * stride, stride)
        parts: list[list[int]] = []  # [clip_id, first_row, last_row]
        for p in pos:
            f, r = divmod(p, 16)
            cid = seg["clip_ids"][f]
            if parts and parts[-1][0] == cid:
                parts[-1][2] = r
            else:
                parts.append([cid, r, r])

        def stitch(dir_: Path) -> torch.Tensor:
            out, o = None, 0
            for cid, r0, r1 in parts:
                t = torch.load(
                    dir_ / f"{cid}.pt", map_location="cpu", weights_only=True
                )
                if out is None:
                    out = torch.empty((16, *t.shape[1:]), dtype=t.dtype)
                k = (r1 - r0) // stride + 1
                out[o : o + k].copy_(t[r0 : r1 + 1 : stride])
                o += k
            return out

        if self.latents_dir is not None:
            out: dict = {"latents": stitch(self.latents_dir)}
        else:
            out = {"video": {"main": stitch(self.video_dir)}}
        if self.emit_boxes:
            objs = [
                torch.load(
                    self.boxes_dir / f"{cid}.pt", map_location="cpu",
                    weights_only=True,
                )
                for cid, _, _ in parts
            ]
            sls = [slice(r0, r1 + 1, stride) for _, r0, r1 in parts]
            out["boxes"] = _pad_boxes(
                torch.cat([o["boxes_512"][s] for o, s in zip(objs, sls)]),
                self.max_boxes,
            )
            out["boxes_count"] = torch.cat(
                [o["boxes_count"][s] for o, s in zip(objs, sls)]
            )
        if self.emit_depth:
            out["depth"] = stitch(self.depth_dir).float()
        if self.emit_actions:
            # Relative pose between consecutive SAMPLED frames: at stride s
            # each row integrates the motion over the s-frame gap.
            out["action"] = _relative_actions(
                seg["pose"][start : start + 16 * stride : stride],
                self.action_scales,
            )  # float32 [15, 3]
        if self.emit_metadata:
            # No clip_id — a window may span several clips. Consumers key
            # on (parent_video_id, camera_name, start, frame_stride): the
            # segment id alone no longer identifies a strip.
            out["parent_video_id"] = seg["pid"]
            out["camera_name"] = seg["cam"]
            out["start"] = start
            out["frame_stride"] = stride
            out["image_ids"] = torch.tensor(
                [seg["image_ids"][p] for p in pos], dtype=torch.int64
            )
            out["orig_hw"] = torch.tensor(seg["orig_hw"], dtype=torch.int64)
        # Per-clip Bernoulli hflip, same source/timing as __getitem__'s
        # per-clip path: global torch RNG, drawn only when
        # active, applied AFTER the window is fully assembled and BEFORE
        # det_targets are built.
        if self.hflip_prob > 0.0 and torch.rand(()).item() < self.hflip_prob:
            from models.waymo_heads import LABEL_IMAGE_SIZE

            out = _hflip_item(out, LABEL_IMAGE_SIZE)
        if self.emit_boxes and self.det_targets_grid:
            from models.waymo_heads import build_centernet_targets

            out["det_targets"] = build_centernet_targets(
                out["boxes"], out["boxes_count"],
                grid=self.det_targets_grid, image_size=512,
            )
        return out


def latents_dir_name(split: str, image_size: int = 512,
                     backbone: str = "dino_vits16") -> str:
    """Name of a root's pre-extracted latent cache dir.

    The 512² cache has an untagged name; every other encoder input size gets an
    ``_r{N}`` tag, e.g. ``training_dino_vits16_latents_bf16_r256``.
    """
    base = f"{split}_{backbone}_latents_bf16"
    return base if int(image_size) == 512 else f"{base}_r{int(image_size)}"


def build_multi_root_dataset(
    dataset_paths,
    split: str = "training",
    latents: bool = False,
    latents_image_size: int = 512,
    **kwargs,
):
    """ConcatDataset over one :class:`WaymoDataset` per export tree.

    The converter numbers ``clip_id`` / ``image_id`` with per-RUN counters,
    so every converter run owns its own tree and the trees can only be
    combined, never merged. That is what this does: the five-camera
    corpus is the 16 shard trees of ``waymo_x5`` (each holds all 5
    cameras; conversion is sharded only for speed).

    ``latents=True`` resolves each root's OWN
    ``{root}/{latents_dir_name(split, latents_image_size)}`` cache (one
    ``latents_dir`` cannot serve several roots — their clip ids overlap);
    ``latents_image_size`` is the ENCODER input size the cache was extracted
    at (512 = the untagged dir, 256 = ``..._r256``). Every other
    kwarg forwards verbatim to every dataset — including ``hflip_prob``;
    :func:`build_loaders` is what pins it to the train side only.
    """
    roots = (
        [dataset_paths]
        if isinstance(dataset_paths, (str, Path))
        else [str(r) for r in dataset_paths]
    )
    if not roots:
        raise ValueError("dataset_paths is empty")
    if latents and "latents_dir" in kwargs:
        raise ValueError("pass latents=True or latents_dir=..., not both")
    parts = []
    for r in roots:
        kw = dict(kwargs)
        if latents:
            kw["latents_dir"] = str(
                Path(r) / latents_dir_name(split, latents_image_size)
            )
        parts.append(WaymoDataset(r, split, **kw))
    if len(parts) == 1:
        return parts[0]
    return ConcatDataset(parts)


def build_loaders(
    dataset_path,
    batch_size: int,
    num_workers: int = 4,
    persistent_workers: bool = True,
    pin_memory: bool = True,
    emit_boxes: bool = False,
    emit_depth: bool = False,
    det_targets_grid: int | None = None,
    frame_stride: int = 1,
    random_start: bool = False,
    samples_per_segment: int | None = None,
    emit_actions: bool = False,
    action_scales: tuple[float, float, float] = (3.0, 0.01, 0.05),
    cameras: tuple[int, ...] | None = None,
    max_boxes: int | None = None,
    val_dataset_path: str | None = None,
    hflip_prob: float = 0.0,
) -> tuple[DataLoader, DataLoader]:
    """(train_loader, val_loader) for train.py's ``hydra.utils.instantiate``.

    training: shuffled, drop_last=True. validation: full split, fixed sorted
    order, drop_last=False — the Trainer consumes the first
    ``eval_loss_num_batches`` batches every pass, so a stable order keeps the
    val curves comparable across steps. ``random_start`` therefore applies to
    the TRAIN dataset only; validation follows ``frame_stride`` (matched
    train/val distribution) through fixed deterministic windows. The
    benchmark script builds its own ``val_mini`` dataset directly.
    ``hflip_prob`` also reaches the TRAIN dataset only: validation always
    sees ``hflip_prob=0`` (the ``WaymoDataset`` default).

    ``dataset_path`` may be a LIST of export trees (the five-camera
    corpus is the 16 ``waymo_x5/shard*`` roots): the train dataset is
    then their concatenation via :func:`build_multi_root_dataset`. A
    multi-root training corpus must name its validation tree explicitly
    through ``val_dataset_path``; with a single-root ``dataset_path`` the val
    split defaults to the same tree.
    """
    multi_root = not isinstance(dataset_path, (str, Path))
    if multi_root and val_dataset_path is None:
        raise ValueError(
            "dataset_path is a list of roots but val_dataset_path is unset — "
            "name the validation tree explicitly"
        )
    train_ds = build_multi_root_dataset(
        dataset_path, "training", emit_boxes=emit_boxes, emit_depth=emit_depth,
        det_targets_grid=det_targets_grid, frame_stride=frame_stride,
        random_start=random_start, samples_per_segment=samples_per_segment,
        emit_actions=emit_actions, action_scales=action_scales,
        cameras=cameras, max_boxes=max_boxes, hflip_prob=hflip_prob,
    )
    val_ds = WaymoDataset(
        str(val_dataset_path or dataset_path), "validation",
        emit_boxes=emit_boxes, emit_depth=emit_depth,
        det_targets_grid=det_targets_grid, frame_stride=frame_stride,
        emit_actions=emit_actions, action_scales=action_scales,
        cameras=cameras, max_boxes=max_boxes,
    )
    common = dict(
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        persistent_workers=bool(persistent_workers) and int(num_workers) > 0,
        pin_memory=bool(pin_memory),
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader
