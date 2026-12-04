"""LeRobot v3.0 dataset reader for RoboCasa365 (and any other v3.0 dataset).

v3.0 differs structurally from the v2.0 DROID layout that ``data.lerobot_droid``
serves:

* **File-based, not episode-based.** Many episodes are concatenated into a
  single tabular shard ``data/chunk-XXX/file-YYY.parquet`` and a single
  per-camera video shard ``videos/<key>/chunk-XXX/file-YYY.mp4``. Episode
  boundaries are resolved through ``meta/episodes/chunk-XXX/file-YYY.parquet``
  (per-episode ``data/{chunk,file}_index``, ``dataset_from/to_index``,
  ``length``, ``tasks``, and per-video ``videos/<key>/{chunk_index,file_index,
  from_timestamp,to_timestamp}``), **not** by filename.
* **No GR00T ``meta/modality.json``.** Features come straight from
  ``meta/info.json``; ``observation.state`` / ``action`` are single
  whole-vector columns; language is the standard per-frame ``task_index`` →
  ``meta/tasks.parquet`` mapping (no ``annotation.language.*`` variants).

An episode's frames in the aggregated mp4 occupy the contiguous window
``[from_timestamp, to_timestamp)``; the per-frame absolute timestamp is
``from_timestamp + parquet["timestamp"][frame]``. We reuse the DROID reader's
PyAV timestamp decoder verbatim (it already matches frames by nearest pts), so
slicing one episode out of a many-episode mp4 is just a different set of
absolute timestamps.

Public surface mirrors ``data.lerobot_droid``:

    LeRobotRoboCasaDataset         — map-style (debug / parity reference).
    ShardedLeRobotRoboCasaDataset  — IterableDataset, sharded bulk load + prefetch.
    build_loaders(...)             — Hydra ``_target_``; returns (train, val) loaders.
                                     ``mode: "naive" | "shard"`` picks the path.

Batch format (matches ``models.dpc.DPCModel.forward``):

    {
      "video":   {cam_short: uint8 [T, 3, H, W], ...},   # cam_short e.g. "robot0_agentview_left"
      "action":  float32 [L_action, action_dim],
      "state":   float32 [L_state, state_dim],            # accepted but unused by the model
      "language": list[str] of length L_lang,
      # with lang_encoder set (precomputed frozen-T5 cache, data/lang_cache.py):
      "lang_pooled": float16 [D],      # masked-mean encoder state (zeros if invalid)
      "lang_valid":  bool,             # False for empty instructions
      # and with lang_tokens = L > 0 (model.lang_cond=incontext):
      "lang_tokens": float16 [L, D],   # per-token states, zero-padded / truncated to L
      "lang_mask":   bool [L],
      "episode_index": int64, "base_index": int64,
    }
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Sequence, Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

# Reuse the proven PyAV timestamp decoder + normalization primitive from the
# DROID reader — both are format-agnostic (they operate on absolute video
# timestamps and pre-sliced numpy columns).
from data.lang_cache import LangCache, lang_key, model_tag
from data.lerobot_droid import _apply_norm, _decode_frames_at_timestamps, _open_decoder

logger = logging.getLogger("dpc.data.robocasa")

# DPC_LOADER_TIMING=1: per-shard decode seconds + per-shard sample-build
# seconds on every worker. Off by default — the gate is read once at import, so an unset env costs nothing per shard.
_TIMING = os.environ.get("DPC_LOADER_TIMING", "") not in ("", "0", "false")


def _who(training: bool) -> str:
    """``[train|val r<rank>w<worker>]`` suffix for the timing lines."""
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    wi = get_worker_info()
    return f"[{'train' if training else 'val'} r{rank}w{wi.id if wi is not None else 0}]"


# --------------------------------------------------------------------------- #
# Video decoding                                                              #
# --------------------------------------------------------------------------- #


def _decode_v3(video_file: Path, timestamps: np.ndarray) -> np.ndarray:
    """Open one aggregated mp4, decode frames at absolute ``timestamps`` (s), close.

    Returns ``[L, H, W, 3]`` uint8.
    """
    container, stream = _open_decoder(str(video_file))
    try:
        return _decode_frames_at_timestamps(container, stream, timestamps)
    finally:
        container.close()


# --------------------------------------------------------------------------- #
# Language embeddings                                                         #
# --------------------------------------------------------------------------- #


class RoboCasaLang:
    """Per-root frozen-T5 caches (``data/lang_cache.py``) for a RoboCasa union.

    One cache per root at ``<lang_cache_dir>/<model_tag>/robocasa365_<split>``
    (split = the root basename minus ``pretrain-``; the OXE-mixture cache
    names). ``embed(text)`` returns the pooled fp16 vector +
    validity flag exactly as ``data.lerobot_mixture`` emits them, so
    ``model.lang_cond=adaln`` sees the same batch keys; with ``lang_tokens``
    = L > 0 it also emits the per-token states ``lang_tokens`` fp16 [L, D]
    (zero-padded / truncated to L) + ``lang_mask`` bool [L] — the input of
    ``model.lang_cond=incontext`` (L == model.lang_max_tokens). Picklable for
    workers (LangCache re-opens its memmaps lazily).
    """

    def __init__(self, roots: list[Path], lang_encoder: str, lang_cache_dir: str | Path,
                 tasks: dict[int, str], lang_tokens: int = 0):
        tag = model_tag(lang_encoder)
        self.lang_tokens = int(lang_tokens)
        self.caches: list[LangCache] = []
        for root in roots:
            split = root.name
            split = split[len("pretrain-"):] if split.startswith("pretrain-") else split
            self.caches.append(LangCache(Path(lang_cache_dir) / tag / f"robocasa365_{split}"))
        dims = {c.dim for c in self.caches}
        if len(dims) != 1:
            raise ValueError(f"language caches disagree on d_model: {dims}")
        self.dim = dims.pop()
        self.model = lang_encoder
        if self.lang_tokens > 0:
            pooled_only = [str(c.dir) for c in self.caches if not c.has_tokens]
            if pooled_only:
                raise ValueError(f"lang_tokens={self.lang_tokens} but these language caches are "
                                 f"pooled-only (no tokens.npy): {pooled_only}; recompute without "
                                 f"--pooled-only")
        # Coverage: every non-empty task string of the union must resolve.
        missing = sorted({t for t in set(tasks.values()) if lang_key(t) and not self._row(lang_key(t))})
        if missing:
            raise KeyError(
                f"{len(missing)} RoboCasa instructions missing from the language caches "
                f"{[str(c.dir) for c in self.caches]}; first: {missing[:3]!r}. Run "
                f"scripts/precompute_lang_embeddings.py --datasets robocasa365_atomic robocasa365_composite"
            )

    def _row(self, key: str) -> tuple[LangCache, int] | None:
        for c in self.caches:
            r = c.row(key)
            if r is not None:
                return c, r
        return None

    def embed(self, text: str) -> dict[str, torch.Tensor]:
        key = lang_key(text)
        hit = self._row(key) if key else None
        if hit is None and key:
            raise KeyError(f"instruction not in the language caches: {key[:80]!r}")
        out: dict[str, torch.Tensor]
        if hit is None:
            out = {"lang_pooled": torch.zeros(self.dim, dtype=torch.float16),
                   "lang_valid": torch.tensor(False)}
        else:
            c, row = hit
            # copy: the memmap slice is read-only (torch warns on non-writable arrays)
            out = {"lang_pooled": torch.from_numpy(np.array(c.pooled_row(row), dtype=np.float16)),
                   "lang_valid": torch.tensor(True)}
        if self.lang_tokens > 0:
            # Same layout as data.lerobot_mixture: [L, D] fp16 zero-padded /
            # truncated to L, bool mask of the true length (all False if invalid).
            L = self.lang_tokens
            tok = torch.zeros(L, self.dim, dtype=torch.float16)
            mask = torch.zeros(L, dtype=torch.bool)
            if hit is not None:
                t = c.token_rows(row)[:L]
                tok[: t.shape[0]] = torch.from_numpy(np.array(t, dtype=np.float16))
                mask[: t.shape[0]] = True
            out["lang_tokens"] = tok
            out["lang_mask"] = mask
        return out


# --------------------------------------------------------------------------- #
# Metadata (v3.0)                                                             #
# --------------------------------------------------------------------------- #


# Multi-root unions (e.g. mg + human-collected mirrors of the same tasks):
# remapped episode/task ids are ``root_idx * STRIDE + src_id`` so keys never
# collide across mirrors. Strides must exceed any real id in a single mirror
# (mg is the largest at ~536k episodes / ~1.1k tasks).
_EP_STRIDE = 1 << 30
_TASK_STRIDE = 1 << 20


def _load_v3_meta(root: Path) -> tuple[dict, pd.DataFrame, dict[int, str], dict]:
    """Load ``info.json``, the concatenated episodes table, tasks, and stats."""
    info = json.loads((root / "meta/info.json").read_text())

    ep_files = sorted((root / "meta/episodes").rglob("file-*.parquet"))
    if not ep_files:
        raise FileNotFoundError(
            f"No meta/episodes/**/file-*.parquet under {root}; is this a v3.0 dataset?"
        )
    episodes_df = pd.concat([pd.read_parquet(f) for f in ep_files], ignore_index=True)

    # tasks.parquet: index is the task string, single column ``task_index``.
    tasks_df = pd.read_parquet(root / "meta/tasks.parquet").reset_index()
    task_col = "task" if "task" in tasks_df.columns else tasks_df.columns[0]
    tasks: dict[int, str] = {
        int(ti): str(t)
        for t, ti in zip(tasks_df[task_col], tasks_df["task_index"], strict=True)
    }

    stats_path = root / "meta/stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    return info, episodes_df, tasks, stats


def _build_episode_records(
    episodes_df: pd.DataFrame, video_original_keys: list[str]
) -> dict[int, dict[str, Any]]:
    """Per-episode lookup: length, data shard (chunk,file), and per-camera video
    shard (chunk,file,from_ts).

    Uses vectorized column access (not ``itertuples``) because v3.0 column names
    contain ``/`` and are not valid Python identifiers — ``itertuples`` would
    silently rename them to positional ``_N`` fields.
    """
    eps = episodes_df["episode_index"].to_numpy()
    length = episodes_df["length"].to_numpy()
    dchunk = episodes_df["data/chunk_index"].to_numpy()
    dfile = episodes_df["data/file_index"].to_numpy()
    vid = {
        ok: (
            episodes_df[f"videos/{ok}/chunk_index"].to_numpy(),
            episodes_df[f"videos/{ok}/file_index"].to_numpy(),
            episodes_df[f"videos/{ok}/from_timestamp"].to_numpy(),
        )
        for ok in video_original_keys
    }
    records: dict[int, dict[str, Any]] = {}
    for i in range(len(eps)):
        ep = int(eps[i])
        rec: dict[str, Any] = {
            "length": int(length[i]),
            "data_chunk": int(dchunk[i]),
            "data_file": int(dfile[i]),
            "videos": {},
        }
        for ok in video_original_keys:
            c, f, ft = vid[ok]
            rec["videos"][ok] = {"chunk": int(c[i]), "file": int(f[i]), "from_ts": float(ft[i])}
        records[ep] = rec
    return records


def _drop_episodes_missing_shards(
    root: Path, info: dict, records: dict[int, dict[str, Any]]
) -> dict[int, dict[str, Any]]:
    """Drop episodes whose data or video shard files are absent on disk.

    Mirrors ``data.lerobot_droid._drop_episodes_missing_videos``: a partial
    download or a meta/data mismatch (common when assembling multi-task pulls)
    would otherwise crash a shard load the moment the episode is sampled. Shard
    files are shared across many episodes, so existence is cached per unique path.
    """
    data_pat = info["data_path"]
    video_pat = info["video_path"]
    seen: dict[Path, bool] = {}

    def _exists(p: Path) -> bool:
        if p not in seen:
            seen[p] = p.exists()
        return seen[p]

    keep: dict[int, dict[str, Any]] = {}
    dropped: list[int] = []
    for ep, rec in records.items():
        dpath = root / data_pat.format(chunk_index=rec["data_chunk"], file_index=rec["data_file"])
        ok = _exists(dpath)
        if ok:
            for orig_key, v in rec["videos"].items():
                vpath = root / video_pat.format(
                    video_key=orig_key, chunk_index=v["chunk"], file_index=v["file"]
                )
                if not _exists(vpath):
                    ok = False
                    break
        if ok:
            keep[ep] = rec
        else:
            dropped.append(ep)
    if dropped:
        preview = dropped[:5] + (["..."] if len(dropped) > 5 else [])
        logger.warning(
            "[robocasa] dropped %d episode(s) referencing missing data/video shard "
            "files: %s", len(dropped), preview
        )
    return keep


def _load_merged_meta(
    roots: list[Path],
    modality_configs: dict[str, dict[str, Any]],
    normalization: str,
    skip_normalize_substrings: tuple[str, ...],
    task_filter: str | list[str] | None,
) -> tuple[dict, dict[int, dict[str, Any]], dict[int, str], dict]:
    """Load v3.0 metadata for one or more mirror roots and merge them.

    Returns ``(info, records, tasks, stats)`` shaped exactly like the
    single-root path, except that with >1 root every record carries
    ``root`` / ``src_ep`` / ``task_offset`` and its key is the remapped
    ``root_idx * _EP_STRIDE + src_ep`` (tasks likewise via ``_TASK_STRIDE``).
    The dataset classes use those fields to read each episode's shards from
    the mirror it came from; ``src_ep`` is what the parquet rows are filtered
    by, since the shard files keep their original episode indices.

    All roots must agree on fps and the data/video path patterns. Per-root
    stats merging is not implemented, so >1 root requires
    ``normalization: "none"`` (the robocasa365 mirrors ship empty stats
    anyway).
    """
    if len(roots) > 1 and normalization != "none":
        raise ValueError(
            "multi-root dataset_path requires normalization='none' — "
            "per-root stats merging is not implemented"
        )
    merged_records: dict[int, dict[str, Any]] = {}
    merged_tasks: dict[int, str] = {}
    info0: dict = {}
    stats0: dict = {}
    for ri, root in enumerate(roots):
        info, episodes_df, tasks, stats = _load_v3_meta(root)
        if ri == 0:
            info0, stats0 = info, stats
        else:
            for key in ("fps", "data_path", "video_path"):
                if info.get(key) != info0.get(key):
                    raise ValueError(
                        f"dataset_path roots disagree on info[{key!r}]: "
                        f"{info0.get(key)!r} ({roots[0]}) vs {info.get(key)!r} ({root})"
                    )
        _, _, video_orig = _resolve_modality_configs(
            modality_configs, stats, normalization, skip_normalize_substrings
        )
        records = _build_episode_records(episodes_df, video_orig)
        records = _drop_episodes_missing_shards(root, info, records)
        if task_filter is not None:
            records = _filter_records_by_task(records, episodes_df, task_filter)
        if len(roots) > 1:
            if records and max(records) >= _EP_STRIDE:
                raise ValueError(
                    f"episode_index {max(records)} in {root} exceeds _EP_STRIDE"
                )
            if tasks and max(tasks) >= _TASK_STRIDE:
                raise ValueError(
                    f"task_index {max(tasks)} in {root} exceeds _TASK_STRIDE"
                )
        ep_off, task_off = ri * _EP_STRIDE, ri * _TASK_STRIDE
        for ep, rec in records.items():
            rec["root"] = root
            rec["src_ep"] = int(ep)
            rec["task_offset"] = task_off
            merged_records[ep + ep_off] = rec
        for ti, t in tasks.items():
            merged_tasks[ti + task_off] = t
        if len(roots) > 1:
            logger.info(
                "[robocasa] union root %d: %s -> %d episode(s) after filters",
                ri, root, len(records),
            )
    return info0, merged_records, merged_tasks, (stats0 if len(roots) == 1 else {})


def _task_name_from_source_prefix(sp: str) -> str | None:
    """Extract the canonical task name from a v3.0 ``source_prefix``.

    RoboCasa365 ``source_prefix`` looks like
    ``pretrain/atomic/OpenFridge/20250819/mg/demo/2025-08-20-21-55-16`` — the task
    name is the path segment **after** the ``atomic`` / ``composite`` split anchor.
    Returns ``None`` if neither anchor is present (caller decides how to handle).
    """
    parts = str(sp).split("/")
    for anchor in ("atomic", "composite"):
        if anchor in parts:
            i = parts.index(anchor)
            if i + 1 < len(parts):
                return parts[i + 1]
    return None


def _filter_records_by_task(
    records: dict[int, dict[str, Any]],
    episodes_df: pd.DataFrame,
    task_filter: str | list[str],
) -> dict[int, dict[str, Any]]:
    """Keep only episodes whose ``source_prefix`` task name is in ``task_filter``.

    Matching is **exact on the task-name path segment** (not a substring) so that
    e.g. ``OpenFridge`` does not also pull in ``OpenFridgeDrawer``. ``task_filter``
    is a single name or a list of names (e.g. ``["OpenFridge"]``). Raises if the
    metadata lacks ``source_prefix`` or if the filter matches zero episodes (a
    typo'd task name should fail loudly, not silently train on nothing).
    """
    wanted = {task_filter} if isinstance(task_filter, str) else set(task_filter)
    if "source_prefix" not in episodes_df.columns:
        raise KeyError(
            "task_filter requested but episodes metadata has no 'source_prefix' "
            "column; cannot resolve per-episode task names."
        )
    eps = episodes_df["episode_index"].to_numpy()
    names = episodes_df["source_prefix"].map(_task_name_from_source_prefix).to_numpy()
    ep_to_task: dict[int, str | None] = {
        int(e): n for e, n in zip(eps, names, strict=True)
    }

    available = sorted({n for n in ep_to_task.values() if n is not None})
    kept = {ep: rec for ep, rec in records.items() if ep_to_task.get(ep) in wanted}
    if not kept:
        raise ValueError(
            f"task_filter={sorted(wanted)} matched 0 episodes. Available task "
            f"names (first 40): {available[:40]}"
        )
    logger.info(
        "[robocasa] task_filter=%s kept %d / %d episodes (%d task name(s))",
        sorted(wanted), len(kept), len(records), len(wanted),
    )
    return kept


def _crop_hw(
    frames: np.ndarray, scale: float, rng: np.random.Generator | None
) -> np.ndarray:
    """Crop ``[L, H, W, 3]`` frames to ``(round(H*scale), round(W*scale))``.

    One offset per call — callers apply it per (sample, camera), so all L
    frames of a clip share the crop; per-frame offsets would inject fake
    camera motion into the frame-to-frame dynamics the WM loss trains on.
    ``rng=None`` → deterministic center crop (val/eval); else a uniform random
    corner (train augmentation; GR00T uses scale 0.95 with center crop at eval).
    """
    H, W = frames.shape[1:3]
    ch, cw = max(1, round(H * scale)), max(1, round(W * scale))
    if ch >= H and cw >= W:
        return frames
    if rng is None:
        top, left = (H - ch) // 2, (W - cw) // 2
    else:
        top = int(rng.integers(0, H - ch + 1))
        left = int(rng.integers(0, W - cw + 1))
    return frames[:, top : top + ch, left : left + cw]


def _norm_for_column(
    stats: dict,
    normalization: str,
    skip_normalize_substrings: tuple[str, ...],
    column: str,
) -> dict[str, np.ndarray] | None:
    """Build the per-column normalization arrays consumed by ``_apply_norm``.

    ``min_max`` maps onto the lo/hi (q01/q99-style) branch; ``mean_std`` onto
    the mean/std branch. ``none`` (or a missing/`skip` column) → no-op.
    """
    if normalization == "none":
        return None
    if any(s in column for s in skip_normalize_substrings):
        return None
    col = stats.get(column)
    if col is None:
        return None
    a = lambda k: np.asarray(col[k], dtype=np.float32)  # noqa: E731
    if normalization == "min_max":
        return {"lo": a("min"), "hi": a("max")}
    if normalization == "mean_std":
        return {"mean": a("mean"), "std": a("std")}
    raise ValueError(
        f"Unknown normalization {normalization!r} (expected none|min_max|mean_std)"
    )


# --------------------------------------------------------------------------- #
# Config resolution (shared by both dataset classes)                          #
# --------------------------------------------------------------------------- #


def _resolve_modality_configs(
    modality_configs: dict[str, dict[str, Any]],
    stats: dict,
    normalization: str,
    skip_normalize_substrings: tuple[str, ...],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    """Normalize the (robocasa-flavored) modality config into:

    * ``cfgs``       — {modality: {"delta_indices": [...], ...spec...}}.
    * ``video_specs``— {cam_short: {"orig_key": "observation.images.<short>"}}.
    * ``video_orig`` — list of original video keys (for record building).

    Per-modality spec contents:
      video:    cameras  -> list[str] of camera shorts.
      action:   columns  -> list[str], norms -> list[dict|None] (aligned).
      state:    columns  -> list[str], norms -> list[dict|None] (aligned).
      language: task_column -> str (default "task_index").
    """
    cfgs: dict[str, dict[str, Any]] = {}
    video_specs: dict[str, dict[str, Any]] = {}
    video_orig: list[str] = []

    for modality, cfg in modality_configs.items():
        spec: dict[str, Any] = {"delta_indices": list(cfg["delta_indices"])}
        if modality == "video":
            cams = list(cfg.get("cameras") or cfg.get("modality_keys") or [])
            cams = [c.removeprefix("video.") for c in cams]
            spec["cameras"] = cams
            # Optional slot map {short: original_key}: lets a config name a
            # camera slot (e.g. "primary") that resolves to an arbitrary
            # feature key. Absent → the RoboCasa default
            # ``observation.images.<short>`` (unchanged behavior).
            cam_keys = dict(cfg.get("camera_keys") or {})
            for short in cams:
                ok = cam_keys.get(short) or f"observation.images.{short}"
                video_specs[short] = {"orig_key": ok}
                video_orig.append(ok)
        elif modality in ("state", "action"):
            cols = list(cfg.get("columns") or ([
                "observation.state"] if modality == "state" else ["action"]))
            spec["columns"] = cols
            spec["norms"] = [
                _norm_for_column(stats, normalization, skip_normalize_substrings, c)
                for c in cols
            ]
        elif modality == "language":
            spec["task_column"] = cfg.get("task_column", "task_index")
        else:
            raise ValueError(f"Unknown modality {modality!r}")
        cfgs[modality] = spec

    return cfgs, video_specs, video_orig


def _needed_columns(cfgs: dict[str, dict[str, Any]]) -> list[str]:
    """Tabular columns to read from each data shard."""
    cols = {"episode_index", "frame_index", "timestamp"}
    for modality, spec in cfgs.items():
        if modality in ("state", "action"):
            cols.update(spec["columns"])
        elif modality == "language":
            cols.add(spec["task_column"])
    return sorted(cols)


# --------------------------------------------------------------------------- #
# Map-style Dataset (debug / parity reference)                                #
# --------------------------------------------------------------------------- #


class LeRobotRoboCasaDataset(Dataset):
    """LeRobot v3.0 dataset — map-style, on-demand reads. Debug / parity ref.

    Production training should use ``ShardedLeRobotRoboCasaDataset``.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        modality_configs: dict[str, dict[str, Any]],
        episode_indices: np.ndarray,
        info: dict,
        records: dict[int, dict[str, Any]],
        tasks: dict[int, str],
        stats: dict,
        normalization: str = "none",
        skip_normalize_substrings: tuple[str, ...] = (),
        crop_scale: float | None = None,
        crop_random: bool = False,
        log_metadata: bool = False,
        split_name: str = "train",
        lang: RoboCasaLang | None = None,
        action_space: str = "raw",
        proprio_token: str = "none",
        openwam_stats: str | Path | None = None,
    ):
        self.dataset_path = Path(dataset_path)
        self.info = info
        self.records = records
        self.tasks = tasks
        self.lang = lang
        self.normalization = normalization
        self.crop_scale = float(crop_scale) if crop_scale else None
        self.crop_random = bool(crop_random)
        self._crop_rng: np.random.Generator | None = None
        self.action_space, self.proprio_token = str(action_space), str(proprio_token)
        self.openwam_space = _build_openwam_space(self.action_space, self.proprio_token, openwam_stats)

        self.fps = float(info["fps"])
        self.data_path_pattern = info["data_path"]
        self.video_path_pattern = info["video_path"]

        self.cfgs, self._video_specs, _ = _resolve_modality_configs(
            modality_configs, stats, normalization, tuple(skip_normalize_substrings)
        )
        self._needed_cols = _needed_columns(self.cfgs)

        deltas = [d for c in self.cfgs.values() for d in c["delta_indices"]]
        self.min_delta = min(deltas) if deltas else 0
        self.max_delta = max(deltas) if deltas else 0
        self.episode_indices = np.asarray(sorted(int(i) for i in episode_indices), dtype=np.int64)

        self.all_steps: list[tuple[int, int]] = []
        for ep in self.episode_indices:
            length = self.records[int(ep)]["length"]
            lo = max(0, -self.min_delta)
            hi = length - max(0, self.max_delta)
            if hi > lo:
                self.all_steps.extend((int(ep), int(b)) for b in range(lo, hi))

        self._curr_ep: int | None = None
        self._curr_df: pd.DataFrame | None = None

        if log_metadata:
            _log_metadata(self, split_name, mode="naive")

    def __len__(self) -> int:
        return len(self.all_steps)

    def _get_ep_df(self, ep: int) -> pd.DataFrame:
        if self._curr_ep == ep and self._curr_df is not None:
            return self._curr_df
        rec = self.records[ep]
        root = Path(rec.get("root", self.dataset_path))
        src = int(rec.get("src_ep", ep))
        path = root / self.data_path_pattern.format(
            chunk_index=rec["data_chunk"], file_index=rec["data_file"]
        )
        df = pd.read_parquet(path, columns=self._needed_cols)
        df = df[df["episode_index"] == src].sort_values("frame_index").reset_index(drop=True)
        self._curr_ep, self._curr_df = ep, df
        return df

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep, base = self.all_steps[idx]
        df = self._get_ep_df(ep)
        length = self.records[ep]["length"]
        out: dict[str, Any] = {
            "episode_index": torch.tensor(ep, dtype=torch.int64),
            "base_index": torch.tensor(base, dtype=torch.int64),
        }
        ts_full = df["timestamp"].to_numpy()
        for modality, spec in self.cfgs.items():
            steps = base + np.asarray(spec["delta_indices"], dtype=np.int64)
            clipped = np.clip(steps, 0, length - 1)
            if modality == "video":
                video_out: dict[str, torch.Tensor] = {}
                for short in spec["cameras"]:
                    ok = self._video_specs[short]["orig_key"]
                    v = self.records[ep]["videos"][ok]
                    vroot = Path(self.records[ep].get("root", self.dataset_path))
                    vfile = vroot / self.video_path_pattern.format(
                        video_key=ok, chunk_index=v["chunk"], file_index=v["file"]
                    )
                    abs_ts = v["from_ts"] + ts_full[clipped]
                    frames = _decode_v3(vfile, abs_ts)  # [L,H,W,3]
                    if self.crop_scale:
                        rng = None
                        if self.crop_random:
                            if self._crop_rng is None:
                                wi = get_worker_info()
                                self._crop_rng = np.random.default_rng(
                                    None if wi is None else int(wi.seed) & 0xFFFFFFFF
                                )
                            rng = self._crop_rng
                        frames = _crop_hw(frames, self.crop_scale, rng)
                    video_out[short] = torch.from_numpy(
                        np.ascontiguousarray(frames.transpose(0, 3, 1, 2))
                    )
                out["video"] = video_out
            elif modality in ("state", "action"):
                cols = _openwam_transform_cols(
                    self.openwam_space, self.action_space, {modality: _gather_columns_full(df, spec)}
                )
                out[modality] = torch.from_numpy(cols[modality][clipped])
            elif modality == "language":
                tcol = df[spec["task_column"]].to_numpy()[clipped]
                toff = int(self.records[ep].get("task_offset", 0))
                out["language"] = [self.tasks.get(int(t) + toff, "") for t in tcol]
                if self.lang is not None:
                    out.update(self.lang.embed(out["language"][0]))
        _openwam_sample_keys(self.openwam_space, self.action_space, self.proprio_token, out)
        return out


# --------------------------------------------------------------------------- #
# Sharded IterableDataset (production)                                        #
# --------------------------------------------------------------------------- #


class ShardedLeRobotRoboCasaDataset(IterableDataset):
    """Sharded LeRobot v3.0 dataset, mirroring ``ShardedLeRobotDroidDataset``.

    Episodes are greedy-grouped into shards (~``num_steps_per_shard`` steps).
    For every shard, all needed tabular rows + every needed video frame are
    bulk-loaded into RAM in a background thread; iteration is then pure
    dict + numpy lookup. A 1-thread prefetch pool overlaps the next shard's
    I/O with the current shard's training. See the DROID class docstring for
    the per-(rank, worker) striping + sub-sampling scheme — it is identical.

    ``decoder`` / ``decode_threads`` pick the shard video backend;
    ``"pyav"`` + 0 (FFmpeg AUTO) is the default. See
    ``_load_shard``. The map-style ``LeRobotRoboCasaDataset`` is PyAV-only —
    it is the debug / parity reference and never runs a training job.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        modality_configs: dict[str, dict[str, Any]],
        episode_indices: np.ndarray,
        info: dict,
        records: dict[int, dict[str, Any]],
        tasks: dict[int, str],
        stats: dict,
        normalization: str = "none",
        skip_normalize_substrings: tuple[str, ...] = (),
        crop_scale: float | None = None,
        crop_random: bool = False,
        num_steps_per_shard: int = 10_000,
        num_shards_to_sample: int = 1 << 20,
        shard_sampling_rate: float = 0.5,
        seed: int = 0,
        training: bool = True,
        log_metadata: bool = False,
        split_name: str = "train",
        lang: RoboCasaLang | None = None,
        roots: Sequence[Path] | None = None,
        root_sample_weights: Sequence[float] | None = None,
        replicate_ranks: bool = False,
        action_space: str = "raw",
        proprio_token: str = "none",
        openwam_stats: str | Path | None = None,
        decoder: Literal["pyav", "torchcodec"] = "pyav",
        decode_threads: int = 0,
        # OpenWAM's tail repeat padding (their robocasa365.py): train windows may start at ANY base with one
        # real action step left (max_start = length − 2) instead of only
        # where the full delta window fits. The per-modality gather already
        # clips every step to the episode's last row, so frames past the end
        # repeat the last frame and actions past the end repeat the last
        # action; the repeated ACTION rows are dropped from the loss through
        # ``action_mask`` (rows whose step is ≥ length are False), the z loss
        # on the repeated frames stays (OpenWAM's trainer reads action_mask
        # only). Train split only — the val schedule is untouched. False =
        # full windows only.
        tail_pad: bool = False,
        # Skip-head far targets (model.skip_cond_type=action_seq). E =
        # ``skip_far_frames`` far latents per sample, each the ``skip_group``
        # (= encoder.temporal_group, g) raw frames of a latent up to
        # ``skip_far_max`` (J) latent steps past the window's last latent
        # (one latent step Δ = stride·g env steps), plus the Δ·J action rows
        # after the window. Draw rule "A" (real frames only): a far latent j
        # is drawn iff its LAST raw frame base + W + Δ·j <= length − 1, i.e.
        # j <= j_avail = (length − 1 − base − W) // Δ; the E entries are
        # distinct js from 1..min(J, j_avail) (fewer / none near the episode
        # end: ``skip_valid`` False, frames = the clipped j=1 formula). Both
        # splits emit the keys; 0 = no new keys, no draws.
        skip_far_frames: int = 0,
        skip_far_max: int = 8,
        skip_group: int = 4,
    ):
        super().__init__()
        self.dataset_path = Path(dataset_path)
        if decoder not in ("pyav", "torchcodec"):
            raise ValueError(f"data.decoder must be 'pyav' or 'torchcodec', got {decoder!r}")
        self.decoder = str(decoder)
        self.decode_threads = int(decode_threads)
        self.action_space, self.proprio_token = str(action_space), str(proprio_token)
        self.openwam_space = _build_openwam_space(self.action_space, self.proprio_token, openwam_stats)
        self.info = info
        self.records = records
        self.tasks = tasks
        self.lang = lang
        # Root-balanced shard sampling: with ``root_sample_weights`` = [w_0, w_1, ...] (one per
        # ``dataset_path`` root, any positive scale) a shard's sampling weight
        # becomes Σ_ep steps(ep) · w_root(ep) / steps_root, where steps_root is
        # the root's total base-step count in THIS split, so the expected share
        # of training samples drawn from root r is w_r / Σw. None keeps the
        # frame-proportional weighting (a shard's raw step count).
        self.roots = [Path(r) for r in roots] if roots else [self.dataset_path]
        self.root_sample_weights = (
            [float(w) for w in root_sample_weights] if root_sample_weights is not None else None
        )
        if self.root_sample_weights is not None:
            if len(self.root_sample_weights) != len(self.roots):
                raise ValueError(
                    f"root_sample_weights has {len(self.root_sample_weights)} entries for "
                    f"{len(self.roots)} dataset_path root(s)"
                )
            if min(self.root_sample_weights) < 0 or sum(self.root_sample_weights) <= 0:
                raise ValueError(f"root_sample_weights must be non-negative with a positive sum: "
                                 f"{self.root_sample_weights}")
        # Rank-replicated schedule (val only): every rank walks the same shard
        # list (workers still split it), so a small val set gives every DDP
        # rank batches and the gathered val mean equals the single-rank read.
        self.replicate_ranks = bool(replicate_ranks)
        self.normalization = normalization
        self.crop_scale = float(crop_scale) if crop_scale else None
        self.crop_random = bool(crop_random)

        self.num_steps_per_shard = int(num_steps_per_shard)
        self.num_shards_to_sample = int(num_shards_to_sample)
        self.shard_sampling_rate = float(shard_sampling_rate)
        self.seed = int(seed)
        self.training = bool(training)
        # Read by _episode_base_steps below: tail windows on the train split only.
        self.tail_pad = bool(tail_pad) and self.training

        self.fps = float(info["fps"])
        self.data_path_pattern = info["data_path"]
        self.video_path_pattern = info["video_path"]

        self.cfgs, self._video_specs, _ = _resolve_modality_configs(
            modality_configs, stats, normalization, tuple(skip_normalize_substrings)
        )
        self._needed_cols = _needed_columns(self.cfgs)

        deltas = [d for c in self.cfgs.values() for d in c["delta_indices"]]
        self.min_delta = min(deltas) if deltas else 0
        self.max_delta = max(deltas) if deltas else 0
        self.episode_indices = np.asarray(sorted(int(i) for i in episode_indices), dtype=np.int64)

        # Skip-head far targets: geometry + validation (see the arg note).
        self.skip_far_frames = int(skip_far_frames)
        self.skip_far_max = int(skip_far_max)
        self.skip_group = int(skip_group)
        self._skip_rng: np.random.Generator | None = None
        if self.skip_far_frames > 0:
            self._init_skip_geometry()
            # A seeded default so a direct ``_build_sample`` / ``_iter_shard``
            # call (tests, probes) draws deterministically; ``__iter__``
            # replaces it with the per-worker generator.
            self._skip_rng = np.random.default_rng([self.seed, 0x5C1F])

        # Per-episode valid base steps + per-camera unique frames to decode.
        self.step_filter: dict[int, np.ndarray] = {}
        for ep in self.episode_indices:
            ep = int(ep)
            self.step_filter[ep] = self._episode_base_steps(ep, self.records[ep]["length"])

        video_deltas = self.cfgs.get("video", {}).get("delta_indices", [])
        cam_shorts = self.cfgs.get("video", {}).get("cameras", [])
        self.frames_to_load: dict[int, dict[str, np.ndarray]] = {}
        for ep in self.episode_indices:
            ep = int(ep)
            length = self.records[ep]["length"]
            bases = self.step_filter[ep]
            if bases.size == 0 or not video_deltas:
                self.frames_to_load[ep] = {s: np.empty(0, dtype=np.int64) for s in cam_shorts}
                continue
            # The union of the CLIPPED steps — exactly the rows _build_sample
            # gathers (np.clip there); with tail_pad the clip is what makes a
            # tail window's last frame repeat, and it must be in the cache.
            uniq = np.unique(
                np.clip(
                    (bases[:, None] + np.asarray(video_deltas, dtype=np.int64)[None, :]).reshape(-1),
                    0, length - 1,
                )
            )
            if self.skip_far_frames > 0:
                # A SUPERSET of every far step of this episode's (contiguous)
                # bases: [lo + W + s, hi + W + Δ·J] ∩ [0, length − 1]. A no-op
                # when the window union already covers every frame — kept
                # so a far frame can never be a cache miss.
                lo = int(bases[0]) + self.skip_W + self.skip_stride
                hi = int(bases[-1]) + self.skip_W + self.skip_delta * self.skip_far_max
                far = np.arange(min(max(lo, 0), length - 1), min(max(hi, 0), length - 1) + 1,
                                dtype=np.int64)
                uniq = np.union1d(uniq, far)
            self.frames_to_load[ep] = {s: uniq for s in cam_shorts}

        self.sharded_episodes, self.shard_step_counts = self._generate_shards()
        self.shards_sample_schedule = self._generate_schedule()

        self._executor: ThreadPoolExecutor | None = None
        self._cache_job: Future | None = None

        if log_metadata:
            _log_metadata(self, split_name, mode="shard")

    # ----- skip-head far targets --------------------------------------------- #

    def _init_skip_geometry(self) -> None:
        """Validate the window against the far-target geometry and store it:
        stride ``s`` (video deltas ``[s·i]`` for ``i < 1 + g·(T_lat − 1)``,
        arithmetic from 0), ``g = skip_group``, ``Δ = s·g`` (one latent step
        in env steps), ``W`` = the last video delta, ``W_a`` = the number of
        window action rows (unit-stride ``0..(T_lat − 1)·Δ − 1``), ``T_lat``,
        ``E`` and ``J``. The far frames reuse the window's crop / resize path
        per camera, so a random crop (``crop_scale``) is refused: the far
        frames would need the window's crop offsets."""
        E, J, g = self.skip_far_frames, self.skip_far_max, self.skip_group
        if E < 1 or J < 1 or g < 1:
            raise ValueError(
                f"skip_far_frames / skip_far_max / skip_group must be >= 1 when the "
                f"far targets are on, got {E} / {J} / {g}"
            )
        if "video" not in self.cfgs or "action" not in self.cfgs:
            raise ValueError("data.skip_far_frames > 0 needs the video AND action modalities")
        vd = [int(d) for d in self.cfgs["video"]["delta_indices"]]
        ad = [int(d) for d in self.cfgs["action"]["delta_indices"]]
        n_raw = len(vd)
        if n_raw < 2 or vd[0] != 0 or (n_raw - 1) % g != 0:
            raise ValueError(
                f"data.skip_far_frames > 0 needs video delta_indices = [s·i for i in "
                f"range(1 + skip_group·(T_lat − 1))] (arithmetic from 0), got {vd} with "
                f"skip_group={g}"
            )
        s = vd[1]
        if s < 1 or vd != [s * i for i in range(n_raw)]:
            raise ValueError(
                f"data.skip_far_frames > 0 needs an arithmetic video window from 0 with a "
                f"stride >= 1, got delta_indices={vd}"
            )
        T_lat = 1 + (n_raw - 1) // g
        delta = s * g
        if ad != list(range((T_lat - 1) * delta)):
            raise ValueError(
                f"data.skip_far_frames > 0 needs action delta_indices = range((T_lat − 1)·Δ) "
                f"= range({(T_lat - 1) * delta}) (T_lat={T_lat}, Δ=stride·skip_group="
                f"{s}·{g}), got {len(ad)} deltas {ad[:4]}..{ad[-2:]}"
            )
        if self.crop_scale:
            raise ValueError(
                "data.skip_far_frames > 0 is incompatible with data.crop_scale (the far "
                "frames would need the window's crop parameters)"
            )
        self.skip_stride = s
        self.skip_delta = delta
        self.skip_W = vd[-1]
        self.skip_W_a = len(ad)
        self.skip_T_lat = T_lat

    def _skip_sample_keys(self, ep: int, base: int, cache: dict[str, Any], out: dict[str, Any]) -> None:
        """Append the far-target keys (interface contract, model forward
        ``skip_*`` / ``frame_valid``) for one window; ``self._skip_rng`` is the
        only generator advanced (the shuffle ``sample_rng`` is untouched)."""
        E, J, g = self.skip_far_frames, self.skip_far_max, self.skip_group
        s, delta, W, W_a = self.skip_stride, self.skip_delta, self.skip_W, self.skip_W_a
        length = int(self.records[ep]["length"])
        last = length - 1
        j_avail = (last - base - W) // delta          # python floor: negative near the end
        n_av = min(J, j_avail)
        js = np.zeros(E, dtype=np.int64)
        valid = np.zeros(E, dtype=bool)
        if n_av >= 1:
            m = min(E, n_av)
            js[:m] = self._skip_rng.choice(n_av, size=m, replace=False) + 1
            valid[:m] = True
        # Raw frames of far latent e: steps base + W + Δ·(j − 1) + s·i, i = 1..g
        # (an invalid entry uses j = 1; the clip lands on real cached frames,
        # masked downstream). All E·g rows are gathered at once per camera.
        j_eff = np.where(valid, js, 1)
        steps = (base + W + delta * (j_eff[:, None] - 1) + s * np.arange(1, g + 1)[None, :]).reshape(-1)
        clipped = np.clip(steps, 0, last)
        frames_idx = self.frames_to_load[ep]
        frames_for_ep = cache["frames"][ep]
        skip_video: dict[str, torch.Tensor] = {}
        for short in self.cfgs["video"]["cameras"]:
            idx = frames_idx[short]
            rows = np.searchsorted(idx, clipped)
            if rows.max() >= idx.size or not np.array_equal(idx[rows], clipped):
                raise RuntimeError(
                    f"[robocasa] far frame cache miss: episode {ep} base {base} camera {short} "
                    f"needs steps {clipped.tolist()} but frames_to_load lacks some of them"
                )
            frames = frames_for_ep[short][rows]                       # [E·g, H, W, 3] uint8
            frames = np.ascontiguousarray(frames.transpose(0, 3, 1, 2))  # [E·g, 3, H, W]
            skip_video[short] = torch.from_numpy(frames).reshape(E, g, *frames.shape[1:])
        out["skip_video"] = skip_video
        a_steps = base + W_a + np.arange(delta * J, dtype=np.int64)
        a_clipped = np.minimum(a_steps, last)
        out["skip_action"] = torch.from_numpy(
            np.ascontiguousarray(cache["cols"][ep]["action"][a_clipped], dtype=np.float32)
        )
        out["skip_action_valid"] = torch.from_numpy(a_steps < length)
        out["skip_j"] = torch.from_numpy(js)
        out["skip_valid"] = torch.from_numpy(valid)
        vd = np.asarray(self.cfgs["video"]["delta_indices"], dtype=np.int64)
        out["frame_valid"] = torch.from_numpy(
            base + vd[np.arange(self.skip_T_lat) * g] <= last
        )

    def _skip_coverage(self) -> list[str]:
        """Analytic skip-target coverage of this split, per root (numpy over
        episode lengths only): with the episode's n contiguous bases from
        ``lo`` and ``j_avail(b) = (L − 1 − b − W) // Δ``, the bases with
        ``j_avail >= j`` are ``b <= L − 1 − W − Δ·j``, i.e.
        ``clip(L − W − Δ·j − lo, 0, n)`` of them; likewise window latent t
        is real (``frame_valid[t]``) on ``clip(L − vd[t·g] − lo, 0, n)``
        bases.

        Both are printed because BOTH empty an anchor's target set: an
        anchor in chunk c needs a real latent of a LATER chunk or a far
        latent (``models.dpc_aux_losses.skip_action_seq_slots``), and under
        ``tail_pad`` the window's own later latents fall past the episode end
        before the far ones do. ``frame_valid`` is monotone in t, so under
        ``model.skip_anchors=block_last`` (every anchor the last frame of its
        chunk, the next chunk starting at t + 1) anchor t < T_lat − 1 is valid
        on exactly the ``real(t + 1)`` share, the last anchor on the ``far
        >= 1`` share, and the mean over the anchors is the expected
        ``train/skip_valid_frac``; ``1 − skip_valid_frac`` is that mean dead
        share, NOT the last anchor's."""
        E, J, W, delta = self.skip_far_frames, self.skip_far_max, self.skip_W, self.skip_delta
        g, T_lat = self.skip_group, self.skip_T_lat
        lo = max(0, -self.min_delta)
        eps = [int(e) for e in self.episode_indices]
        L = np.array([int(self.records[e]["length"]) for e in eps], dtype=np.int64)
        n = np.array([int(self.step_filter[e].size) for e in eps], dtype=np.int64)
        root = np.array([self._root_index(e) for e in eps], dtype=np.int64)
        n_ge1 = np.clip(L - W - delta * 1 - lo, 0, n)
        n_geE = np.clip(L - W - delta * E - lo, 0, n)
        n_all = np.clip(L - W - delta * J - lo, 0, n)
        vd = np.asarray(self.cfgs["video"]["delta_indices"], dtype=np.int64)
        # [T_lat − 1, n_eps]: bases whose window latent t (t >= 1) is real.
        n_real = np.clip(L[None, :] - vd[np.arange(1, T_lat) * g][:, None] - lo, 0, n[None, :])
        lines = []
        for r, path in enumerate(self.roots):
            sel = root == r
            if not sel.any():
                continue
            tot = int(n[sel].sum())
            if tot == 0:
                continue
            real = " ".join(
                f"t{t}={n_real[t - 1, sel].sum() / tot:.3f}" for t in range(1, T_lat)
            )
            lines.append(
                f"[robocasa]   far coverage {path.name}: windows with >=1 far latent "
                f"{n_ge1[sel].sum() / tot:.3f} | >={E} (all E slots) {n_geE[sel].sum() / tot:.3f} "
                f"| all J={J} reachable {n_all[sel].sum() / tot:.3f} | window latent real "
                f"{real} (block_last anchor t valid on real(t+1), last anchor on far>=1; "
                f"mean = expected skip_valid_frac) | episodes with windows but never a far "
                f"latent {int(((n_ge1[sel] == 0) & (n[sel] > 0)).sum())}/{int((n[sel] > 0).sum())} "
                f"(median length {int(np.median(L[sel]))}, bases {tot:,})"
            )
        return lines

    # ----- subclass hooks (identity here) ----------------------------------- #

    def _episode_base_steps(self, ep: int, length: int) -> np.ndarray:
        """Valid base steps of one episode: every base whose full
        ``delta_indices`` window lies inside the episode — or, under
        ``tail_pad`` (train split), every base with at least one real action
        step left (OpenWAM's ``max_start = length − 2``); the gather clips
        the rest of the window to the last row."""
        lo = max(0, -self.min_delta)
        hi = length - 1 if self.tail_pad else length - max(0, self.max_delta)
        return np.arange(lo, hi, dtype=np.int64) if hi > lo else np.empty(0, dtype=np.int64)

    def _transform_episode_columns(
        self, ep: int, df: pd.DataFrame, cols: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Per-episode hook over the pre-stacked state/action arrays
        (``{modality: float32 [length, D]}``); ``df`` is the episode's raw
        parquet rows (frame-sorted) for subclasses that need other columns."""
        return cols

    def _postprocess_frames(self, frames: np.ndarray, short: str) -> np.ndarray:
        """Per-(episode, camera) hook on decoded ``[L, H, W, 3]`` uint8 frames,
        applied BEFORE the shard cache (resize here, not per sample)."""
        return frames

    # ----- shard generation (generic; identical to DROID) ------------------ #

    def _generate_shards(self) -> tuple[list[list[int]], np.ndarray]:
        total_steps = sum(int(self.step_filter[int(ep)].size) for ep in self.episode_indices)
        if total_steps == 0:
            return [], np.array([], dtype=np.int64)
        num_shards = max(1, int(math.ceil(total_steps / max(1, self.num_steps_per_shard))))
        cutoffs = np.linspace(0, total_steps, num_shards + 1)[1:]
        shards: list[list[int]] = [[]]
        shard_lengths: list[int] = []
        curr = last = idx = 0
        for ep in self.episode_indices:
            ep = int(ep)
            shards[-1].append(ep)
            curr += int(self.step_filter[ep].size)
            if idx < len(cutoffs) - 1 and curr > cutoffs[idx]:
                shards.append([])
                shard_lengths.append(curr - last)
                last = curr
                idx += 1
        shard_lengths.append(curr - last)
        return shards, np.array(shard_lengths, dtype=np.int64)

    def _generate_schedule(self) -> np.ndarray:
        n = len(self.sharded_episodes)
        if n == 0:
            return np.array([], dtype=np.int64)
        if self.training:
            rng = np.random.default_rng(self.seed)
            weights = self._shard_weights()
            weights = weights / weights.sum()
            sampled = rng.choice(n, size=self.num_shards_to_sample, p=weights)
            rng.shuffle(sampled)
            return sampled.astype(np.int64)
        return np.arange(n, dtype=np.int64)

    def _root_index(self, ep: int) -> int:
        root = Path(self.records[int(ep)].get("root", self.dataset_path))
        try:
            return self.roots.index(root)
        except ValueError:
            # Fall back to matching by resolved path (symlinked mirrors).
            resolved = [r.resolve() for r in self.roots]
            return resolved.index(root.resolve())

    def _shard_weights(self) -> np.ndarray:
        """Per-shard sampling weight: the raw step count, or the
        root-balanced mass under ``root_sample_weights`` (see ``__init__``)."""
        if self.root_sample_weights is None:
            return self.shard_step_counts.astype(np.float64)
        w = np.asarray(self.root_sample_weights, dtype=np.float64)
        w = w / w.sum()
        root_of = {int(ep): self._root_index(ep) for ep in self.episode_indices}
        steps_root = np.zeros(len(self.roots), dtype=np.float64)
        for ep in self.episode_indices:
            steps_root[root_of[int(ep)]] += float(self.step_filter[int(ep)].size)
        per_step = np.where(steps_root > 0, w / np.maximum(steps_root, 1.0), 0.0)
        weights = np.zeros(len(self.sharded_episodes), dtype=np.float64)
        for si, eps in enumerate(self.sharded_episodes):
            weights[si] = sum(
                float(self.step_filter[int(ep)].size) * per_step[root_of[int(ep)]] for ep in eps
            )
        if weights.sum() <= 0:
            raise ValueError("root_sample_weights left every shard with zero weight")
        return weights

    def root_share(self, n_schedule: int | None = None) -> np.ndarray:
        """Expected share of drawn samples per root over the (first ``n_schedule``
        entries of the) shard schedule: each visited shard contributes its
        per-root step mass × shard_sampling_rate. Diagnostic for
        ``root_sample_weights``."""
        root_of = {int(ep): self._root_index(ep) for ep in self.episode_indices}
        mass = np.zeros((len(self.sharded_episodes), len(self.roots)), dtype=np.float64)
        for si, eps in enumerate(self.sharded_episodes):
            for ep in eps:
                mass[si, root_of[int(ep)]] += float(self.step_filter[int(ep)].size)
        sched = self.shards_sample_schedule
        if n_schedule is not None:
            sched = sched[: int(n_schedule)]
        tot = mass[sched].sum(0)
        return tot / max(tot.sum(), 1.0)

    # ----- iteration ------------------------------------------------------- #

    def _filtered_schedule(self) -> np.ndarray:
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        wi = get_worker_info()
        worker_id = wi.id if wi is not None else 0
        num_workers = wi.num_workers if wi is not None else 1
        if self.replicate_ranks:
            world, rank = 1, 0
        stride = world * num_workers
        offset = rank * num_workers + worker_id
        return self.shards_sample_schedule[offset::stride]

    def __iter__(self):
        if self.shards_sample_schedule.size == 0:
            return
        my_schedule = self._filtered_schedule()
        if my_schedule.size == 0:
            return
        # Optional start offset into this worker's schedule (a caller
        # may advance it per visit so a re-opened dataset sees new shards
        # instead of replaying shard 0). Default 0 = start at the first shard.
        cursor = int(getattr(self, "schedule_cursor", 0)) % len(my_schedule)
        if cursor:
            my_schedule = np.roll(my_schedule, -cursor)

        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1)

        wi = get_worker_info()
        worker_seed = self.seed ^ (int(wi.seed) & 0xFFFFFFFF) if wi is not None else self.seed
        sample_rng = np.random.default_rng(worker_seed + cursor)
        if self.skip_far_frames > 0:
            # Independent generator for the far-target draws: ``sample_rng``
            # drives the per-shard shuffle and must not be advanced by them
            # (the sample order stays identical to skip-off).
            self._skip_rng = np.random.default_rng([worker_seed + cursor, 0x5C1F])

        self._kickoff_load(int(my_schedule[0]))
        try:
            for i, shard_idx in enumerate(my_schedule):
                cache = self._await_load()
                if i + 1 < len(my_schedule):
                    self._kickoff_load(int(my_schedule[i + 1]))
                try:
                    yield from self._iter_shard(int(shard_idx), cache, sample_rng)
                finally:
                    cache.clear()
        finally:
            # On close (mixture eviction) drop the reference to any prefetched
            # shard so its memory is released once the load thread finishes.
            self._cache_job = None

    def _kickoff_load(self, shard_idx: int) -> None:
        episodes = list(self.sharded_episodes[shard_idx])
        self._cache_job = self._executor.submit(self._load_shard, episodes)

    def _await_load(self) -> dict[str, Any]:
        assert self._cache_job is not None
        cache = self._cache_job.result()
        self._cache_job = None
        return cache

    def _load_shard(self, episodes: list[int]) -> dict[str, Any]:
        """Bulk-load one shard into RAM.

        Per data shard: read ONLY this shard's episode rows (predicate-pushdown
        on ``episode_index``), not the whole many-episode file. Per episode:
        pre-stack + pre-normalize the state/action columns once (so per-sample
        access is a plain slice). Per video shard: open the aggregated mp4 ONCE
        and decode every episode's window against the shared decoder (the file
        holds many episodes, so a per-episode open would re-parse the moov atom
        O(episodes) times). Episodes whose rows are absent from the parquet are
        skipped with a warning rather than crashing the shard.

        Video backend (``self.decoder``):

        * ``"pyav"`` (default) — one ``av`` container per video shard file,
          ``_decode_frames_at_timestamps`` (seek + sequential decode +
          nearest-pts match) on the absolute timestamps
          ``from_ts + timestamp[frame]``. ``decode_threads > 0`` caps the
          codec's thread pool (``thread_type="AUTO"`` otherwise lets FFmpeg
          size it from ``nproc``, which oversubscribes a CPU-capped box once
          ranks × workers decoders run at once); 0 = FFmpeg AUTO.
        * ``"torchcodec"`` — one ``VideoDecoder`` per video shard file (the
          mixture loader's strategy, ``data/lerobot_mixture.py``
          ``_frames_torchcodec``), frames addressed by INDEX
          ``round(from_ts * fps) + frame`` instead of by timestamp, and
          ``dimension_order="NHWC"`` so the decoder's own rgb24 buffer is
          returned with no permute/copy. ``decode_threads`` maps to
          ``num_ffmpeg_threads`` (0 → 1, torchcodec's own default).

        Both paths return the same ``[L, H, W, 3]`` uint8 arrays.
        """
        t_load0 = time.perf_counter()
        want_lang = "language" in self.cfgs
        lang_col = self.cfgs.get("language", {}).get("task_column")
        sa_modalities = [m for m in self.cfgs if m in ("state", "action")]

        # Group episodes by (root, data shard) so each parquet is touched once.
        # Multi-root records carry root/src_ep/task_offset; the shard files keep
        # their original episode indices, so parquet filtering uses src_ep and
        # the task offset is baked into the cached task columns here.
        by_file: dict[tuple[str, int, int], list[int]] = defaultdict(list)
        for ep in episodes:
            rec = self.records[ep]
            root = str(rec.get("root", self.dataset_path))
            by_file[(root, rec["data_chunk"], rec["data_file"])].append(ep)

        present: list[int] = []
        ts_by_ep: dict[int, np.ndarray] = {}
        cols_by_ep: dict[int, dict[str, np.ndarray]] = {}
        task_by_ep: dict[int, np.ndarray] = {}
        for (root, dchunk, dfile), eps in by_file.items():
            path = Path(root) / self.data_path_pattern.format(
                chunk_index=dchunk, file_index=dfile
            )
            src_of = {ep: int(self.records[ep].get("src_ep", ep)) for ep in eps}
            # Predicate-pushdown read: deserialize only the rows for these eps.
            df = pq.read_table(
                str(path), columns=self._needed_cols,
                filters=[("episode_index", "in", sorted(set(src_of.values())))],
            ).to_pandas()
            grouped = {int(k): g for k, g in df.groupby("episode_index")}
            for ep in eps:
                g = grouped.get(src_of[ep])
                if g is None or len(g) == 0:
                    logger.warning(
                        "[robocasa] episode %d has no rows in %s; skipping.", ep, path.name
                    )
                    continue
                g = g.sort_values("frame_index")
                ts_by_ep[ep] = g["timestamp"].to_numpy()
                cols_by_ep[ep] = _openwam_transform_cols(
                    self.openwam_space, self.action_space,
                    self._transform_episode_columns(
                        ep, g, {m: _gather_columns_full(g, self.cfgs[m]) for m in sa_modalities}
                    ),
                )
                if want_lang:
                    task_by_ep[ep] = (
                        g[lang_col].to_numpy()
                        + int(self.records[ep].get("task_offset", 0))
                    )
                present.append(ep)

        # Decode video: one open per (video shard file), shared across episodes.
        # ``locator`` is absolute timestamps (pyav) or absolute frame indices
        # (torchcodec) — the only per-backend difference in the job list.
        use_tc = self.decoder == "torchcodec"
        frames_by_ep: dict[int, dict[str, np.ndarray]] = {ep: {} for ep in present}
        video_jobs: dict[Path, list[tuple[int, str, np.ndarray]]] = defaultdict(list)
        n_frames = 0
        for ep in present:
            ts_full = ts_by_ep[ep]
            for short, vspec in self._video_specs.items():
                wanted = self.frames_to_load[ep][short]
                if wanted.size == 0:
                    frames_by_ep[ep][short] = np.zeros((0, 0, 0, 3), dtype=np.uint8)
                    continue
                v = self.records[ep]["videos"][vspec["orig_key"]]
                vroot = Path(self.records[ep].get("root", self.dataset_path))
                vfile = vroot / self.video_path_pattern.format(
                    video_key=vspec["orig_key"], chunk_index=v["chunk"], file_index=v["file"]
                )
                if use_tc:
                    # The episode's first frame in the aggregated file. from_ts
                    # is an exact multiple of 1/fps on every v3.0 mirror (the
                    # shard is a concatenation of whole episodes).
                    first = int(round(float(v["from_ts"]) * self.fps))
                    locator = (first + wanted).astype(np.int64)
                else:
                    locator = v["from_ts"] + ts_full[wanted]
                n_frames += int(wanted.size)
                video_jobs[vfile].append((ep, short, locator))
        t_vid0 = time.perf_counter()
        for vfile, items in video_jobs.items():
            if use_tc:
                from torchcodec.decoders import VideoDecoder  # lazy: pyav path never imports it

                dec = VideoDecoder(
                    str(vfile),
                    num_ffmpeg_threads=max(1, self.decode_threads),
                    seek_mode="approximate",
                    dimension_order="NHWC",
                )
                try:
                    for ep, short, idx in items:
                        frames_by_ep[ep][short] = self._postprocess_frames(
                            dec.get_frames_at(indices=idx.tolist()).data.numpy(), short
                        )
                finally:
                    del dec
                continue
            container, stream = _open_decoder(str(vfile))
            if self.decode_threads > 0:
                # Must be set before the first decode() opens the codec.
                stream.codec_context.thread_count = self.decode_threads
            try:
                for ep, short, abs_ts in items:
                    frames_by_ep[ep][short] = self._postprocess_frames(
                        _decode_frames_at_timestamps(container, stream, abs_ts), short
                    )
            finally:
                container.close()
        if _TIMING:
            now = time.perf_counter()
            n_bytes = sum(a.nbytes for fr in frames_by_ep.values() for a in fr.values())
            logger.info(
                "[robocasa-timing] shard load %.1fs (meta %.1fs, video %.1fs, %d frames, "
                "%.1f GB, %d file(s), %d ep(s), %s/threads=%d) = %.2f ms/frame %s",
                now - t_load0, t_vid0 - t_load0, now - t_vid0, n_frames, n_bytes / 1e9,
                len(video_jobs), len(present), self.decoder, self.decode_threads,
                1e3 * (now - t_vid0) / max(1, n_frames), _who(self.training),
            )

        return {
            "present": set(present),
            "frames": frames_by_ep,
            "cols": cols_by_ep,
            "task": task_by_ep,
        }

    def _iter_shard(self, shard_idx: int, cache: dict[str, Any], rng: np.random.Generator):
        episodes = self.sharded_episodes[shard_idx]
        present = cache["present"]
        all_steps: list[tuple[int, int]] = []
        for ep in episodes:
            if ep not in present:  # skipped during load (missing rows)
                continue
            for base in self.step_filter[ep]:
                all_steps.append((ep, int(base)))
        if self.training:
            rng.shuffle(all_steps)
            keep = max(1, int(len(all_steps) * self.shard_sampling_rate))
            all_steps = all_steps[:keep]
        if not _TIMING:
            for ep, base in all_steps:
                yield self._build_sample(ep, base, cache, rng)
            return
        build_s, t_shard0, c_shard0 = 0.0, time.perf_counter(), time.thread_time()
        # Periodic per-worker throughput (every 640 samples = 20 batches of 32): the
        # DataLoader hands batches out round-robin over workers, so ONE slow worker caps
        # its rank at num_workers x its rate.
        t_win, b_win, n = t_shard0, 0.0, 0
        for ep, base in all_steps:
            t = time.perf_counter()
            sample = self._build_sample(ep, base, cache, rng)
            dt = time.perf_counter() - t
            build_s += dt
            b_win += dt
            n += 1
            if n % 640 == 0:
                now = time.perf_counter()
                job = self._cache_job
                logger.info(
                    "[robocasa-timing] shard %d progress %d/%d: last 640 in %.1fs (%.1f samples/s, "
                    "build %.0f%%), next shard %s %s",
                    shard_idx, n, len(all_steps), now - t_win, 640 / max(now - t_win, 1e-9),
                    100.0 * b_win / max(now - t_win, 1e-9),
                    "none" if job is None else ("ready" if job.done() else "loading"), _who(self.training),
                )
                t_win, b_win = now, 0.0
            yield sample
        wall = time.perf_counter() - t_shard0
        oncpu = time.thread_time() - c_shard0
        logger.info(
            "[robocasa-timing] shard yield %d samples in %.1fs wall (build %.1fs = %.2f ms/sample, "
            "%.0f%% of wall; %.1f samples/s; thread on-cpu %.0f%% of wall)",
            len(all_steps), wall, build_s, 1e3 * build_s / max(1, len(all_steps)),
            100.0 * build_s / max(wall, 1e-9), len(all_steps) / max(wall, 1e-9),
            100.0 * oncpu / max(wall, 1e-9),
        )

    def _build_sample(
        self, ep: int, base: int, cache: dict[str, Any], rng: np.random.Generator
    ) -> dict[str, Any]:
        frames_for_ep = cache["frames"][ep]
        frames_idx = self.frames_to_load[ep]
        length = self.records[ep]["length"]
        out: dict[str, Any] = {
            "episode_index": torch.tensor(ep, dtype=torch.int64),
            "base_index": torch.tensor(base, dtype=torch.int64),
        }
        action_valid: np.ndarray | None = None
        for modality, spec in self.cfgs.items():
            steps = base + np.asarray(spec["delta_indices"], dtype=np.int64)
            clipped = np.clip(steps, 0, length - 1)
            if modality == "video":
                video_out: dict[str, torch.Tensor] = {}
                for short in spec["cameras"]:
                    rows = np.searchsorted(frames_idx[short], clipped)
                    frames = frames_for_ep[short][rows]  # [L,H,W,3] uint8
                    if self.crop_scale:
                        frames = _crop_hw(
                            frames, self.crop_scale,
                            rng if self.crop_random else None,
                        )
                    video_out[short] = torch.from_numpy(
                        np.ascontiguousarray(frames.transpose(0, 3, 1, 2))
                    )
                out["video"] = video_out
            elif modality in ("state", "action"):
                out[modality] = torch.from_numpy(cache["cols"][ep][modality][clipped])
                if modality == "action":
                    action_valid = steps < length
            elif modality == "language":
                tcol = cache["task"][ep][clipped]
                out["language"] = [self.tasks.get(int(t), "") for t in tcol]
                if self.lang is not None:
                    out.update(self.lang.embed(out["language"][0]))
        _openwam_sample_keys(self.openwam_space, self.action_space, self.proprio_token, out)
        if self.tail_pad and action_valid is not None:
            # Repeated (past-the-end) action rows carry no target: False rows
            # of ``action_mask`` (emitted on every sample so batches collate;
            # all-True rows leave the masked MSE equal to the plain one).
            mask = out.get("action_mask")
            if mask is None:
                mask = torch.ones(out["action"].shape, dtype=torch.bool)
            out["action_mask"] = mask & torch.from_numpy(action_valid)[:, None]
        if self.skip_far_frames > 0:
            self._skip_sample_keys(ep, base, cache, out)
        return out


# --------------------------------------------------------------------------- #
# Shared helpers                                                              #
# --------------------------------------------------------------------------- #


def _build_openwam_space(action_space: str, proprio_token: str, openwam_stats: str | Path | None):
    """``data.action_space`` / ``data.proprio_token`` -> the shared
    ``OpenWAMSpace`` (None when both are the raw defaults)."""
    if action_space not in ("raw", "openwam80"):
        raise ValueError(f"data.action_space must be 'raw' or 'openwam80', got {action_space!r}")
    if proprio_token not in ("none", "openwam80"):
        raise ValueError(f"data.proprio_token must be 'none' or 'openwam80', got {proprio_token!r}")
    if action_space == "raw" and proprio_token == "none":
        return None
    if not openwam_stats:
        raise ValueError("data.action_space=openwam80 / data.proprio_token=openwam80 need data.openwam_stats "
                         "(the OpenWAM checkpoint dir with normalization_stats.npy + config.yaml)")
    from data.openwam_space import OpenWAMSpace

    return OpenWAMSpace(openwam_stats)


def _openwam_transform_cols(space, action_space: str, cols: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-episode: the 12-D LeRobot action column -> the 80-D unified action
    (min-max + scatter); the state column stays raw (the proprio token is
    built per sample from the window's first state)."""
    if space is None or action_space != "openwam80" or "action" not in cols:
        return cols
    a = cols["action"]
    if a.shape[-1] != 12:
        raise ValueError(f"data.action_space=openwam80 expects the 12-D LeRobot action column, got {a.shape[-1]}-D")
    out = dict(cols)
    out["action"] = space.action_lerobot12_to_unified80(a)
    return out


def _openwam_sample_keys(space, action_space: str, proprio_token: str, out: dict[str, Any]) -> None:
    """Per-sample: ``action_mask`` [L, 80] (the 15 live dims) and
    ``lang_proprio`` [80] from the window's FIRST state row (OpenWAM's
    ``proprio_raw = state_rows[0:1]``)."""
    if space is None:
        return
    if action_space == "openwam80" and "action" in out:
        L = out["action"].shape[0]
        out["action_mask"] = torch.from_numpy(np.broadcast_to(space.action_mask80, (L, space.action_mask80.shape[0])).copy())
    if proprio_token == "openwam80":
        if "state" not in out:
            raise ValueError("data.proprio_token=openwam80 needs the 'state' modality (observation.state, 16-D)")
        s0 = out["state"][0].numpy() if isinstance(out["state"], torch.Tensor) else np.asarray(out["state"])[0]
        out["lang_proprio"] = torch.from_numpy(space.state16_to_unified80(s0))


def _gather_columns_full(df: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    """Stack + normalize + concat the state/action columns over ALL rows of an
    episode. Returns float32 ``[length, sum(dim_i)]``.

    Normalization is elementwise per column, so normalizing the whole episode
    once and slicing later is identical to slicing then normalizing — this lets
    the sharded path pre-compute it once per episode instead of per sample.
    """
    arrs: list[np.ndarray] = []
    for col, norm in zip(spec["columns"], spec["norms"], strict=True):
        v = np.stack(df[col].to_numpy())
        if v.ndim == 1:
            v = v.reshape(-1, 1)
        arrs.append(_apply_norm(v, norm))
    return np.concatenate(arrs, axis=-1).astype(np.float32, copy=False)


def _gather_columns(df: pd.DataFrame, spec: dict[str, Any], clipped: np.ndarray) -> np.ndarray:
    """Map-style helper: ``_gather_columns_full`` then index the requested rows."""
    return _gather_columns_full(df, spec)[clipped]


def _log_metadata(ds, split_name: str, mode: str) -> None:
    if mode == "shard":
        total = int(sum(ds.shard_step_counts)) if ds.shard_step_counts.size else 0
        head = (
            f"[robocasa] split = {split_name} | episodes = {len(ds.episode_indices):,}"
            f" | total base_steps = {total:,} | shards = {len(ds.sharded_episodes)}"
            f" (target {ds.num_steps_per_shard:,}/shard)"
            f" | schedule len = {len(ds.shards_sample_schedule):,}"
            f" | shard_sampling_rate = {ds.shard_sampling_rate}"
            f" | tail_pad = {ds.tail_pad}"
        )
    else:
        head = (
            f"[robocasa] split = {split_name} | episodes = {len(ds.episode_indices):,}"
            f" | base_steps after trim = {len(ds.all_steps):,}"
        )
    lines = [
        f"[robocasa] dataset_path = {ds.dataset_path}",
        head,
        f"[robocasa] fps = {ds.fps:g} | normalization = {ds.normalization}"
        + (
            f" | crop_scale = {ds.crop_scale:g} "
            f"({'random' if ds.crop_random else 'center'})"
            if ds.crop_scale else " | crop = none"
        ),
        "[robocasa] modality_configs (delta_indices in base-frame steps):",
    ]
    for modality, spec in ds.cfgs.items():
        d = spec["delta_indices"]
        lines.append(f"  {modality:<8} L={len(d):<3d} delta={d}")
        if modality == "video":
            for short in spec["cameras"]:
                feat = ds.info["features"].get(f"observation.images.{short}", {})
                lines.append(f"    - {short} -> observation.images.{short}  shape={feat.get('shape','?')}")
        elif modality in ("state", "action"):
            for col, norm in zip(spec["columns"], spec["norms"], strict=True):
                feat = ds.info["features"].get(col, {})
                tag = "skip/none" if norm is None else ds.normalization
                lines.append(f"    - {col}  shape={feat.get('shape','?')}  norm={tag}")
        else:
            lines.append(f"    - task_column = {spec['task_column']}")
    lines.append(f"[robocasa] mode = {mode}")
    if mode == "shard" and int(getattr(ds, "skip_far_frames", 0)) > 0:
        lines.append(
            f"[robocasa] skip far targets: E = {ds.skip_far_frames} per sample | J = {ds.skip_far_max} "
            f"latent steps | Δ = {ds.skip_delta} env steps (stride {ds.skip_stride} × group "
            f"{ds.skip_group}) | W = {ds.skip_W} | far action rows = {ds.skip_delta * ds.skip_far_max}"
        )
        lines.extend(ds._skip_coverage())
    logger.info("\n" + "\n".join(lines))


# --------------------------------------------------------------------------- #
# Builder                                                                     #
# --------------------------------------------------------------------------- #


def build_loaders(
    dataset_path: str | Path | list[str | Path],
    modality_configs: dict[str, dict[str, Any]],
    batch_size: int,
    num_workers: int = 8,
    persistent_workers: bool = True,
    pin_memory: bool = True,
    drop_last: bool = True,
    val_episode_fraction: float = 0.02,
    val_split_seed: int = 0,
    normalization: str = "none",
    skip_normalize_substrings: tuple[str, ...] = (),
    crop_scale: float | None = None,
    mode: Literal["naive", "shard"] = "shard",
    num_steps_per_shard: int = 10_000,
    num_shards_to_sample: int = 1 << 20,
    shard_sampling_rate: float = 0.5,
    seed: int = 0,
    task_filter: str | list[str] | None = None,
    lang_encoder: str | None = None,
    lang_cache_dir: str | Path | None = None,
    lang_tokens: int = 0,
    root_sample_weights: Sequence[float] | None = None,
    val_roots: Sequence[int] | None = None,
    # OpenWAM-α conventions:
    # action_space=openwam80 -> the 12-D LeRobot action becomes OpenWAM's 80-D
    # unified vector (compact 15-D, min-max, scatter) + ``action_mask`` on the
    # 15 live dims; proprio_token=openwam80 -> ``lang_proprio`` [80] from the
    # window's first 16-D state. Both read stats / maps from ``openwam_stats``
    # (the OpenWAM checkpoint dir).
    action_space: str = "raw",
    proprio_token: str = "none",
    openwam_stats: str | Path | None = None,
    # Shard video backend (mode="shard" only — see
    # ``ShardedLeRobotRoboCasaDataset._load_shard``).
    decoder: Literal["pyav", "torchcodec"] = "pyav",
    decode_threads: int = 0,
    # OpenWAM's tail repeat padding on the TRAIN split (mode="shard" only;
    # see ``ShardedLeRobotRoboCasaDataset``). False = full windows only.
    tail_pad: bool = False,
    # Skip-head far targets (mode="shard" only, both splits; see
    # ``ShardedLeRobotRoboCasaDataset``): E far latents per sample up to J
    # latent steps past the window, g raw frames each. 0 = no new keys.
    skip_far_frames: int = 0,
    skip_far_max: int = 8,
    skip_group: int = 4,
) -> tuple[DataLoader, DataLoader]:
    """Hydra ``_target_`` for the RoboCasa (LeRobot v3.0) data config.

    ``root_sample_weights``: per-``dataset_path``-root training sample
    shares (see ``ShardedLeRobotRoboCasaDataset``); None = frame-proportional.
    ``val_roots``: keep only the val episodes of these root indices
    (e.g. ``[0]`` = an atomic-only val read); the train/val permutation is
    unchanged, so the train split is identical with or without the filter. A
    filtered val set is walked rank-replicated so every DDP rank has batches.

    ``decoder`` / ``decode_threads``: the shard video backend, "pyav" or "torchcodec", and its per-worker FFmpeg thread cap (0 =
    AUTO under pyav, 1 under torchcodec). ``mode: naive`` is PyAV-only.
    ``tail_pad``: OpenWAM's tail repeat padding on the train split
    (windows up to base = length − 2, repeats clipped to the last row, the
    repeated action rows masked out of the loss); shard mode only.

    Returns (train_loader, val_loader). ``mode`` selects the map-style debug
    class or the sharded IterableDataset (see the module docstring).
    ``dataset_path`` may be a list of mirror roots (e.g. mg + atomic for an
    "mg + human" union) — episodes are pooled before the train/val split, with
    per-root remapping handled by ``_load_merged_meta``.
    """
    roots = (
        [Path(dataset_path)]
        if isinstance(dataset_path, (str, Path))
        else [Path(p) for p in dataset_path]
    )
    # Per-root: load meta, build records, drop missing shards, apply the M1
    # task_filter — all BEFORE the train/val split, so both splits pool the
    # same task across every root.
    info, records, tasks, stats = _load_merged_meta(
        roots, modality_configs, normalization,
        tuple(skip_normalize_substrings), task_filter,
    )

    all_eps = np.array(sorted(records.keys()), dtype=np.int64)
    rng = np.random.default_rng(val_split_seed)
    perm = rng.permutation(len(all_eps))
    n_val = max(1, math.ceil(len(all_eps) * float(val_episode_fraction)))
    val_eps = all_eps[perm[:n_val]]
    train_eps = all_eps[perm[n_val:]]
    if val_roots is not None:
        keep = {int(i) for i in val_roots}
        if not keep or max(keep) >= len(roots) or min(keep) < 0:
            raise ValueError(f"val_roots {list(val_roots)} out of range for {len(roots)} root(s)")
        before = len(val_eps)
        val_eps = np.array(
            [ep for ep in val_eps if roots.index(Path(records[int(ep)]["root"])) in keep],
            dtype=np.int64,
        )
        if val_eps.size == 0:
            raise ValueError(f"val_roots {list(val_roots)} left no val episodes")
        logger.info(f"[robocasa] val_roots={sorted(keep)}: {val_eps.size} of {before} val episodes kept")

    lang: RoboCasaLang | None = None
    if lang_encoder:
        if not lang_cache_dir:
            raise ValueError("data.lang_encoder is set but data.lang_cache_dir is null "
                             "(export LANG_CACHE_DIR or set the key)")
        if "language" not in modality_configs:
            raise ValueError("data.lang_encoder needs the 'language' modality in modality_configs")
        lang = RoboCasaLang(roots, str(lang_encoder), lang_cache_dir, tasks,
                            lang_tokens=int(lang_tokens))
        logger.info(
            f"[robocasa] language cache {lang_encoder} (d_model {lang.dim}"
            + (f", + {int(lang_tokens)} tokens" if int(lang_tokens) > 0 else "") + "): "
            + ", ".join(f"{c.dir.name}={len(c)}" for c in lang.caches)
            + f"; {len(set(tasks.values()))} task strings covered"
        )
    elif int(lang_tokens) > 0:
        raise ValueError("data.lang_tokens > 0 requires data.lang_encoder")

    common: dict[str, Any] = dict(
        dataset_path=roots[0],
        modality_configs=modality_configs,
        info=info,
        records=records,
        tasks=tasks,
        stats=stats,
        normalization=normalization,
        skip_normalize_substrings=tuple(skip_normalize_substrings),
        crop_scale=crop_scale,
        lang=lang,
        action_space=action_space,
        proprio_token=proprio_token,
        openwam_stats=openwam_stats,
    )
    loader_kwargs = dict(
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        persistent_workers=bool(persistent_workers) and int(num_workers) > 0,
    )

    if mode == "naive":
        if str(decoder) != "pyav":
            raise ValueError("data.mode=naive is PyAV-only; data.decoder=torchcodec needs mode=shard")
        if tail_pad:
            raise ValueError("data.tail_pad is implemented for mode=shard only")
        if int(skip_far_frames) > 0:
            raise ValueError("data.skip_far_frames > 0 is implemented for mode=shard only")
        train_ds = LeRobotRoboCasaDataset(
            episode_indices=train_eps, crop_random=True,
            log_metadata=True, split_name="train", **common,
        )
        val_ds = LeRobotRoboCasaDataset(
            episode_indices=val_eps, crop_random=False,
            log_metadata=False, split_name="val", **common,
        )
        train_loader = DataLoader(train_ds, shuffle=True, drop_last=bool(drop_last), **loader_kwargs)
        val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_kwargs)
        return train_loader, val_loader

    if mode == "shard":
        shard_kwargs: dict[str, Any] = dict(
            num_steps_per_shard=int(num_steps_per_shard),
            num_shards_to_sample=int(num_shards_to_sample),
            shard_sampling_rate=float(shard_sampling_rate),
            seed=int(seed),
            decoder=str(decoder),
            decode_threads=int(decode_threads),
            skip_far_frames=int(skip_far_frames),
            skip_far_max=int(skip_far_max),
            skip_group=int(skip_group),
        )
        train_ds = ShardedLeRobotRoboCasaDataset(
            episode_indices=train_eps, training=True, crop_random=True,
            log_metadata=True, split_name="train", roots=roots,
            root_sample_weights=root_sample_weights, tail_pad=bool(tail_pad),
            **shard_kwargs, **common,
        )
        if root_sample_weights is not None:
            share = train_ds.root_share(n_schedule=8192)
            logger.info(
                "[robocasa] root_sample_weights=%s -> expected train sample share per root "
                "over the first 8192 scheduled shards: %s",
                [float(w) for w in root_sample_weights],
                ", ".join(f"{r.name}={s:.3f}" for r, s in zip(roots, share)),
            )
        val_ds = ShardedLeRobotRoboCasaDataset(
            episode_indices=val_eps, training=False, crop_random=False,
            log_metadata=False, split_name="val", roots=roots,
            replicate_ranks=val_roots is not None, **shard_kwargs, **common,
        )
        train_loader = DataLoader(train_ds, drop_last=bool(drop_last), **loader_kwargs)
        val_loader = DataLoader(val_ds, drop_last=False, **loader_kwargs)
        return train_loader, val_loader

    raise ValueError(f"Unknown data mode {mode!r} (expected 'naive' or 'shard')")


def compute_state_stats(
    dataset_path: str | Path | list[str | Path],
    columns: tuple[str, ...] = ("observation.state",),
    task_filter: str | list[str] | None = None,
    cache: bool = True,
) -> dict[str, np.ndarray]:
    """Per-dim min/max of the concatenated ``columns`` over the (task-filtered)
    episodes of a v3.0 mirror.

    The robocasa365 mirrors ship an EMPTY ``meta/stats.json``, so state
    normalization (``model.state_dim > 0``) computes its own stats: one
    predicate-pushdown pass over the filtered episodes' data shards, cached as
    a sidecar JSON under ``meta/`` keyed by the task filter (recomputed
    in-memory if the mirror is not writable). Called by ``train.py`` to fill
    the model's ``state_lo``/``state_hi`` buffers — the buffers then travel
    with the checkpoint, so serving needs neither this function nor the mirror.

    Returns ``{"min": float32 [D], "max": float32 [D]}``.
    """
    if not isinstance(dataset_path, (str, Path)):  # multi-root union
        parts = [
            compute_state_stats(p, columns=columns, task_filter=task_filter, cache=cache)
            for p in dataset_path
        ]
        return {
            "min": np.min([p["min"] for p in parts], axis=0).astype(np.float32),
            "max": np.max([p["max"] for p in parts], axis=0).astype(np.float32),
        }
    root = Path(dataset_path)
    # Coerce OmegaConf ListConfig / tuple to plain python (json-serializable).
    if task_filter is not None and not isinstance(task_filter, str):
        task_filter = [str(t) for t in task_filter]
    tasks_key = (
        "all" if task_filter is None
        else "-".join(sorted([task_filter] if isinstance(task_filter, str) else task_filter))
    )
    if len(tasks_key) > 100:  # many-task filters: keep the filename bounded
        import hashlib

        tasks_key = hashlib.sha1(tasks_key.encode()).hexdigest()[:16]
    cache_path = root / "meta" / f"state_stats_{tasks_key}.json"
    if cache and cache_path.is_file():
        d = json.loads(cache_path.read_text())
        if d.get("columns") == list(columns):
            return {
                "min": np.asarray(d["min"], dtype=np.float32),
                "max": np.asarray(d["max"], dtype=np.float32),
            }

    info, episodes_df, _tasks, _stats = _load_v3_meta(root)
    records = _build_episode_records(episodes_df, [])
    records = _drop_episodes_missing_shards(root, info, records)
    if task_filter is not None:
        records = _filter_records_by_task(records, episodes_df, task_filter)

    by_file: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ep, rec in records.items():
        by_file[(rec["data_chunk"], rec["data_file"])].append(ep)

    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    for (dchunk, dfile), eps in sorted(by_file.items()):
        path = root / info["data_path"].format(chunk_index=dchunk, file_index=dfile)
        df = pq.read_table(
            str(path), columns=["episode_index", *columns],
            filters=[("episode_index", "in", list(eps))],
        ).to_pandas()
        if len(df) == 0:
            continue
        v = np.concatenate(
            [np.stack(df[c].to_numpy()).reshape(len(df), -1) for c in columns], axis=1
        )
        flo, fhi = v.min(axis=0), v.max(axis=0)
        lo = flo if lo is None else np.minimum(lo, flo)
        hi = fhi if hi is None else np.maximum(hi, fhi)
    if lo is None:
        raise ValueError(
            f"compute_state_stats: no rows found under {root} "
            f"(task_filter={task_filter!r})"
        )
    out = {"min": lo.astype(np.float32), "max": hi.astype(np.float32)}
    logger.info(
        "[robocasa] state stats over %d episode(s), %d dim(s): min=%s max=%s",
        len(records), out["min"].size,
        np.round(out["min"], 3).tolist(), np.round(out["max"], 3).tolist(),
    )
    if cache:
        try:
            cache_path.write_text(json.dumps({
                "columns": list(columns),
                "task_filter": task_filter,
                "n_episodes": len(records),
                "min": out["min"].tolist(),
                "max": out["max"].tolist(),
            }, indent=2))
        except OSError as e:  # read-only mirror: stats stay in-memory
            logger.warning("[robocasa] could not cache state stats: %s", e)
    return out
