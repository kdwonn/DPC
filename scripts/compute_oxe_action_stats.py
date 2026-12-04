#!/usr/bin/env python3
"""Offline per-dataset statistics of the CANONICAL action / proprio (GAM protocol,
or the unified ``u80`` space of ``data/u80_space.py``) + the canonical row cache
the map-style loader reads.

Reads only the tabular columns (parquet for LeRobot v3.0, HDF5 non-image keys
for MimicGen) — no video decode — canonicalizes every row with
``data.action_space`` and writes

    <out-dir>/<action_space>/<dataset>.json               exact per-dim q01/q99/mean/std/min/max
    <out-dir>/canonical/<action_space>/<dataset>/         unnormalized canonical rows (memmap)
        action.npy  float32 [N, A]     state.npy float32 [N, 7]
        episodes.npy  (episode_index, start, length, task, file)  sorted by episode_index
        meta.json   transform_version, row counts, hdf5 file list
    u80 (``--action-space u80``) writes the same layout with COMPACT rows (arm
    sources: action [N, 7] / state [N, 10] → slots 0-9; RoboCasa: the raw 12-D
    action / 16-D state for OpenWAMSpace), a per-row ``task.npy`` [N] int32, and
    the adapter layout + spec fingerprint in meta.json and the stats JSON.

Two-arm sources (u80 adapter ``bimanual``: RoboCOIN repos, AgiBot griffin / dex
tasks):

    cache   action [N, 14+2h+2b] / state [N, 20+2h+2b] (``data.u80_space.layout``), task.npy,
            step.npy int32 [N] = index into steps.json (a JSON list of texts), -1 = no step
            label; meta.json + the layout (``action_tail_invalid`` = 1: an episode's last
            action row has no next pose and is never a target), ``stats_group``,
            ``has_step_rows`` (true), ``steps_source`` (subtask | action_config | null),
            ``excluded_episodes`` = {"duplicate": [...], "invalid_pose": [...]}: episodes left
            out of the cache AND the stats — every copy of an episode_index listed more than once in
            meta/episodes, present twice in one data file (a repeated frame_index) or in two data
            files; and episodes whose ARM pose the adapter rejects (``InvalidPoseEpisode``: a
            non-finite pose value or a quaternion norm outside [0.5, 1.5]). The loader drops them
            before its cache-consistency check (not counted against ``strict_sources``). Every cache
            refuses a repeated episode index (``_write_cache``).
            ``odometry_still_episodes`` (sorted, none of them excluded): KEPT episodes whose odometry
            pose fails the same rule: state 77 / 79 = 0 like a dead-odometry episode, and
            pass 2 leaves their rows out of the odometry quantiles as it does the dead ones'.
    stats   pass 1, per dataset (diagnostics + the encoder's per-spec liveness): action rows
            without each episode's last row, both without blacklisted episodes
    groups  pass 2, ``--group-stats``: ``<out-dir>/u80/groups/<group>.json`` pooled over every
            registry member of the group whose cache is current, at most ``--group-max-rows``
            rows sampled ∝ member rows (seed 0), ``members`` = {name: fingerprint}

Raw columns are read with pyarrow and flattened at the Arrow level (AgiBot's
[2, 3] / [2, 4] pose columns are lists of lists); the meta/info.json feature
names reach the adapter as ``ctx``: RoboCOIN's hand joints, arm pose (``eef_sim_pose_state``) and
gripper columns are found by name, checked once per dataset before any data file is read (a missing
or ambiguous name fails that dataset; a column without names is read by position at its exact width).
Step texts: RoboCOIN = the first real label among the ``subtask_annotation``
slots (vocabulary ``annotations/subtask_annotations.jsonl``); AgiBot = the
meta/episodes ``action_config`` slice whose [start_frame, end_frame) holds the
row's frame_index. End / null / static / abnormal / none / "" are no label.
Each dataset's texts are deduplicated and sorted into its steps.json.

Chunk-relative action stats (every u80 source): pass 3,
``--chunk-stats``, writes ``<out-dir>/u80/chunk/<group>.json`` for every stats group of the selected
datasets (singletons and legacy u80 specs too) from the EXISTING caches: it never runs pass 1 and
only reads the caches and the per-spec / group JSONs (``--group-stats-only --chunk-stats`` refreshes
pass 2 first). Per group it samples at most ``--chunk-max-windows`` windows of ``--chunk-window`` W
rows (the loader's max action delta + 1) ∝ each member's valid starts (seed 0; a start t is valid
iff the loader can draw it as a base: t + ``--chunk-reach`` ≤ length − 1, reach = the loader's max
delta over video / state / action, default W = the oxe_u80 video reach 32, and t + W − 1 ≤
length − 1 − ``action_tail_invalid``; blacklisted episodes out; with non-idle ranges, as for DROID,
the reach lies inside one run), builds ``data.u80_space.chunk_actions`` at every
window position with the member's ``chunk_rule`` from the cached action AND state rows of the
window (``chain`` / ``chain_xyz`` read the action rows only; ``offset`` also the state pose;
``robocasa_goal`` the state eef pose and the control-mode column of RoboCasa's raw 12-D action,
which the cache keeps verbatim), drops non-finite rows and records
``data.u80_space.derive_chunk_stats`` (``action``: q01 / q99 over the members where a dim is live,
as pass 2; ``rot6d_varies`` of rot6d(R_j): [6] for one arm, [2][6] bimanual; all False for a
``chain_xyz`` group, whose chunk rows carry no rotation), ``window``, ``rules`` (each member's
rule: ``load_u80_chunk_stats`` refuses a source whose rule changed since) and ``members`` =
{name: fingerprint}. ``load_u80_chunk_stats`` checks them and the encoder (``action_frame: chunk``)
normalizes with it. ``chunk_rule`` is not in the fingerprint: changing a rule needs this pass
only, never a cache rebuild. ``--tail-pad --tail-pad-min-rows m`` (the loader's ``data.tail_pad``):
window starts follow the padded rule (``data.lerobot_mixture.window_bases``: s ≤ t ≤ min(e − m,
length − action_tail_invalid − m + 1) per run [s, e)) and ONLY the real action rows of a window (t + j <
min(e, length − action_tail_invalid)) enter the statistics; the JSON records ``tail_pad`` /
``tail_pad_min_rows`` and the loader refuses chunk stats built with other tail padding.

Stats over the keep ranges (``data.keep_ranges: true``): ``--from-cache
--keep-dir <dir>`` re-derives every u80 stats file of the selected datasets from the EXISTING caches
(``<out-dir>/canonical``, typically a symlink to the build's canonical dir: no raw parquet is read and
no cache written), counting only the cache rows inside each spec's keep ranges (``<keep-dir>/<spec>.json``,
the loader's non-idle-range format; ``<keep-dir>/_header.json`` records the cache each was computed on,
and a mismatch fails that spec), in three passes into ``--out-dir``:

    1  ``u80/<spec>.json``: the source build's per-spec JSON (``--source-stats-dir``, default the keep
       header's ``stats_dir``; fps, robot_type, cams, cache descriptors come from it) with ``action`` /
       ``state`` / ``rot_norm_q99`` / ``rot6d_varies`` / row and episode counts / aperture fractions
       recomputed over the kept rows: blacklisted episodes out for EVERY adapter kind (what the loader
       samples; raw pass 1 drops them from the stats rows on the bimanual path only, which changes no output,
       because no arm spec carries a non-empty blacklist), action rows also without each
       episode's last ``action_tail_invalid`` rows, bimanual non-finite rows out (as pass 1); with a keep file
       of [[0, length]] per episode it equals pass 1 on the raw data (bimanual specs; arm specs without a
       blacklist).
    2  ``u80/groups/<group>.json``: ``--group-stats`` semantics over the kept rows of every member.
    3  ``u80/chunk/<group>.json``: ``--chunk-stats`` semantics with window starts inside ONE keep run
       (the loader's base rule under ``keep_ranges``; with ``--tail-pad``, the padded rule per keep run).

Every file records ``keep_digest`` (per spec) or ``keep_digests`` ({member: digest}; groups, chunk), the
sha256 of ``_header.json`` + NUL + the spec's keep file (``data.u80_space.keep_digest``); with
``keep_ranges`` on, ``load_u80_stats`` / ``load_u80_chunk_stats`` refuse a missing or different digest.
Passes 2 / 3 pool only members whose per-spec JSON in ``--out-dir`` carries their current digest; a member
left out that way (``members_no_keep``) fails the run (exit 1) and the loader refuses that group / chunk JSON
under ``keep_ranges``, so rebuild a whole stats group at once (``--datasets <group id>``).
``--out-dir`` must not be the source stats dir: the stats of the unfiltered build stay as they are. The legacy
passes (no ``--from-cache``) refuse an ``--out-dir`` holding ``keep/_header.json`` or a ``canonical`` symlink:
they would replace its kept JSONs and write the caches through the link into the build dir.

``data.lerobot_mixture`` loads both at construction (``normalization: q01_q99``).
The cache exists because a LeRobot v3.0 data file is ONE parquet row group:
reading a single episode with a predicate decodes the whole file, which costs
more than the video seek, so per-index column access goes through this memmap
instead (page cache shared across workers and ranks).

Memory: a dataset is written as soon as its last data file is in, and its rows
are freed (only the datasets in flight are held; the full pretraining mixture
is ~60 GB of rows). A dataset whose root, meta or data fails is reported as ``[ERROR]``
and skipped; the others still build and the exit code is 1.

The JSON also records the loss mask, episode-length statistics, the gripper
close-fraction and the per-dim tail mass outside [-1, 1] after normalization
(unclamped by protocol).

    uv run python scripts/compute_oxe_action_stats.py \\
        --oxe-root $OXE_ROOT --out-dir $OXE_ROOT/_stats --action-space eef_delta7 --datasets gam_all --workers 16

    uv run python scripts/compute_oxe_action_stats.py --action-space u80 --out-dir $OXE_ROOT/_stats \\
        --datasets robocoin_all --workers 16 --group-stats          # pass 1 + pass 2
    uv run python scripts/compute_oxe_action_stats.py --action-space u80 --out-dir $OXE_ROOT/_stats \\
        --datasets agibot_all --group-stats-only                   # pass 2 on the existing caches
    uv run python scripts/compute_oxe_action_stats.py --action-space u80 --out-dir $OXE_ROOT/_stats \\
        --datasets gam_all robocoin_all agibot_all agibot_dex_all --chunk-stats   # pass 3 only
    uv run python scripts/compute_oxe_action_stats.py --action-space u80 --from-cache \\
        --out-dir $OXE_STATS --keep-dir $OXE_STATS/keep --source-stats-dir $OXE_ROOT/_stats \\
        --datasets gam_all robocoin_all agibot_all agibot_dex_all \\
        --chunk-window 64 --chunk-reach 64 --tail-pad --tail-pad-min-rows 17
        # passes 1-3 over the keep ranges of scripts/data_prep/keep_ranges.py, from the caches; the window flags
        # are those of the released DPC-WAM runs (65-row window, data.tail_pad_min_rows: 17)

DROID: if ``<out-dir>/droid_nonidle_ranges.json`` exists (see
``scripts/compute_droid_nonidle_ranges.py``) only frames inside the non-idle
ranges count toward the statistics (matching what the loader samples); the
cache still holds every row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.action_space import (  # noqa: E402
    TRANSFORM_VERSION,
    action_mask,
    canonicalize,
    summarize,
)
from data.oxe_specs import (  # noqa: E402
    ACTION_DIM,
    ALL_SPECS,
    CANONICAL_ACTION_NAMES,
    CANONICAL_STATE_NAMES,
    GRIPPER_DIM,
    OxeSpec,
    resolve_root,
    select_specs,
    stats_group_of,
)
from data.u80_space import (  # noqa: E402
    ACTION_COMPACT_NAMES,
    BASE_STATE_NAMES,
    CHUNK_STATS_SCHEMA_VERSION,
    CONSTANT_DIM_THRESHOLD,
    ODOM_K,
    STATE_ARM_NAMES,
    U80_TRANSFORM_VERSION,
    InvalidPoseEpisode,
    KeepRanges,
    cache_build_dir,
    canonicalize_u80,
    chunk_actions,
    chunk_stats_path,
    derive_chunk_stats,
    derive_stats,
    feature_names,
    group_stats_path,
    is_keep_stats_dir,
    layout,
    robocoin_column_index,
    robocoin_named_columns,
    stats_path,
    u80_source,
)

EPISODE_DTYPE = np.dtype([
    ("episode_index", np.int64), ("start", np.int64), ("length", np.int32),
    ("task", np.int64), ("file", np.int32),
])

# Step rows.
SUBTASK_COL = "subtask_annotation"                    # RoboCOIN: [5] subtask ids per row
SUBTASK_VOCAB = Path("annotations") / "subtask_annotations.jsonl"   # {"subtask_index", "subtask"} per line
ACTION_CONFIG_COL = "action_config"                   # AgiBot meta/episodes: [{start_frame, end_frame, action_text, skill}]
# Labels that are no step (compared lower-case, whitespace and dots stripped).
NO_STEP_LABELS = frozenset({"end", "null", "static", "abnormal", "none", ""})
GROUP_SEED = 0                                        # pass-2 row sampling
CHUNK_SEED = 0                                        # pass-3 window sampling
CHUNK_BATCH = 4096                                    # pass-3 windows per chunk_actions call
_WORKER_FAILED = "__worker_failed__"                  # first element of a worker's error result


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parent.parent).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# ----------------------------------------------------------------------------- #
# Step rows (bimanual) + Arrow column reads                                      #
# ----------------------------------------------------------------------------- #


def clean_step_text(text: Any) -> str | None:
    """A step label → its text (surrounding whitespace stripped), or None when it is no label
    (``End``, ``null``, ``static.``, ``abnormal``, ``none``, empty; any case)."""
    if text is None:
        return None
    s = str(text).strip()
    return None if s.strip(".").strip().lower() in NO_STEP_LABELS else s


def load_subtask_vocab(root: Path) -> dict[int, str]:
    """RoboCOIN ``<root>/annotations/subtask_annotations.jsonl`` → {subtask_index: text}."""
    p = Path(root) / SUBTASK_VOCAB
    if not p.is_file():
        raise FileNotFoundError(f"no subtask vocabulary at {p} (the u80 entry has steps='subtask')")
    vocab: dict[int, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            vocab[int(r["subtask_index"])] = str(r["subtask"])
    return vocab


def subtask_table(vocab: Mapping[int, str]) -> tuple[list[str], np.ndarray]:
    """``(steps, lut)`` of a RoboCOIN subtask vocabulary: the real texts, deduplicated and sorted,
    and ``lut[subtask_index]`` = the index into ``steps`` (-1: no label, or an unused id)."""
    real = {int(i): t for i, t in ((int(i), clean_step_text(x)) for i, x in vocab.items())
            if t is not None and int(i) >= 0}
    steps = sorted(set(real.values()))
    pos = {t: k for k, t in enumerate(steps)}
    # One entry per vocabulary id (no-label ids included), so lut[id] is defined for every id the
    # vocabulary knows; ids beyond it are no label in subtask_rows.
    lut = np.full(max((int(i) for i in vocab if int(i) >= 0), default=-1) + 1, -1, np.int32)
    for i, t in real.items():
        lut[i] = pos[t]
    return steps, lut


def subtask_rows(slots: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Per-row step index [T] int32 from the ``subtask_annotation`` slots [T, S]: the first slot
    holding a real label (``lut`` ≥ 0); -1 where none does (ids outside ``lut`` are no label)."""
    m = np.asarray(slots, np.int64)
    m = m.reshape(m.shape[0], -1)
    lut = np.asarray(lut, np.int32)
    if m.shape[1] == 0 or lut.size == 0:
        return np.full(m.shape[0], -1, np.int32)
    inside = (m >= 0) & (m < lut.size)
    lab = np.where(inside, lut[np.clip(m, 0, lut.size - 1)], -1)
    has = lab >= 0
    first = has.argmax(1)
    return np.where(has.any(1), lab[np.arange(m.shape[0]), first], -1).astype(np.int32)


def read_action_config(root: Path) -> list[dict[str, Any]]:
    """AgiBot ``meta/episodes/**/file-*.parquet`` → ``[{"episode_index", "action_config"}]``
    (``load_v3_meta_narrow`` projects that column away)."""
    import pyarrow.parquet as pq

    files = sorted((Path(root) / "meta/episodes").rglob("file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No meta/episodes/**/file-*.parquet under {root}")
    recs: list[dict[str, Any]] = []
    for f in files:
        if ACTION_CONFIG_COL not in pq.read_schema(str(f)).names:
            raise ValueError(f"{f} has no {ACTION_CONFIG_COL!r} column (the u80 entry has steps='action_config')")
        recs += pq.read_table(str(f), columns=["episode_index", ACTION_CONFIG_COL]).to_pylist()
    return recs


def action_config_table(records: Iterable[Mapping[str, Any]],
                        ) -> tuple[list[str], dict[int, list[tuple[int, int, int]]]]:
    """``(steps, slices)`` from AgiBot meta/episodes rows: the real slice texts, deduplicated and
    sorted, and per episode its slices ``(start_frame, end_frame, step index)`` in recorded order
    (slices whose text is no label are dropped)."""
    records = list(records)
    texts = {t for r in records for a in (r.get(ACTION_CONFIG_COL) or ())
             if (t := clean_step_text(a.get("action_text"))) is not None}
    steps = sorted(texts)
    pos = {t: k for k, t in enumerate(steps)}
    slices: dict[int, list[tuple[int, int, int]]] = {}
    for r in records:
        out = [(int(a["start_frame"]), int(a["end_frame"]), pos[t]) for a in (r.get(ACTION_CONFIG_COL) or ())
               if (t := clean_step_text(a.get("action_text"))) is not None]
        if out:
            slices[int(r["episode_index"])] = out
    return steps, slices


def action_config_rows(frames: np.ndarray, slices: Iterable[tuple[int, int, int]]) -> np.ndarray:
    """Per-row step index [T] int32 of one episode: the first slice (recorded order) whose
    [start_frame, end_frame) holds the row's frame_index; -1 where no slice does."""
    fr = np.asarray(frames, np.int64).reshape(-1)
    out = np.full(fr.shape[0], -1, np.int32)
    for s, e, k in reversed(list(slices)):              # reversed: the first slice wins an overlap
        out[(fr >= s) & (fr < e)] = k
    return out


def arrow_matrix(table: Any, col: str, dtype: Any = np.float64) -> np.ndarray:
    """One column of a pyarrow Table → ``[N, D]`` numpy.

    List / fixed-size-list columns, nested too (AgiBot's [2, 3] / [2, 4] poses), are flattened
    row-major at the Arrow level, no per-row Python: ``[N, 2, 3]`` → ``[N, 6]``, arm 0 first.
    Raises on null list rows and on ragged lists — a silent reshape of either would misalign
    every row after it. Null leaf values become NaN (counted as non-finite rows downstream).
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    arr = table.column(col)
    arr = arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr
    n = len(arr)
    while pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type) or pa.types.is_fixed_size_list(arr.type):
        if arr.null_count:
            raise ValueError(f"{col}: {arr.null_count} null list entries")
        if not pa.types.is_fixed_size_list(arr.type):
            lens = pc.list_value_length(arr).to_numpy(zero_copy_only=False)
            if len(lens) and (lens != lens[0]).any():
                raise ValueError(f"{col}: ragged list rows (lengths {np.unique(lens)[:8].tolist()})")
        arr = arr.flatten()
    vals = np.asarray(arr.to_numpy(zero_copy_only=False), dtype=dtype)
    if n == 0:
        return np.zeros((0, 0), dtype)
    if vals.size % n:
        raise ValueError(f"{col}: {vals.size} values for {n} rows")
    return vals.reshape(n, -1)


# ----------------------------------------------------------------------------- #
# Per-file workers: (name, action [n, A], state [n, 7], keep [n] bool, episodes,  #
#                    task rows | None, step rows | None[, excluded (bimanual)])   #
# Task tuple: (name, path, spec dict, action_space, fps, ranges, file_idx, extra) #
# ``extra``: None, or the bimanual plan of that file (ctx names + step rows).     #
# ----------------------------------------------------------------------------- #


def _work_parquet(args: tuple) -> tuple:
    import pyarrow.parquet as pq

    from data.lerobot_mixture import _stack_col

    name, path, spec_d, action_space, fps, ranges, _file_idx, extra = args
    spec = OxeSpec(**spec_d)
    if extra is not None:
        return _work_bimanual(name, path, spec, fps, ranges, extra)
    cols = ["episode_index", "frame_index", "task_index", *spec.raw_columns]
    df = pq.read_table(path, columns=cols).to_pandas()
    acts, sts, keeps, eps, trows = [], [], [], [], []
    for ep, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index")
        rep = g["frame_index"].duplicated()
        if rep.any():
            # Two copies of the episode in this file: sorting would interleave them into one block of
            # twice the length (a corrupt cache + stats). The dataset fails here (the bimanual path
            # leaves every copy out instead, _work_bimanual).
            raise ValueError(f"{name}: {path}: episode {int(ep)} repeats {int(rep.sum())} frame_index value(s) "
                             "in this data file (two copies of the episode?); refusing to merge them")
        raw = {c: _stack_col(g, c) for c in spec.raw_columns}
        if action_space == "u80":
            act, st = canonicalize_u80(raw, spec, fps)
        else:
            act, st, _ = canonicalize(raw, spec, action_space, fps)
        n = act.shape[0]
        trows.append(g["task_index"].to_numpy()[:n].astype(np.int32))
        keep = np.ones(n, dtype=bool)
        if ranges is not None:
            keep[:] = False
            for s, e in ranges.get(int(ep), ()):
                keep[max(0, s):min(n, e)] = True
        acts.append(act)
        sts.append(st)
        keeps.append(keep)
        eps.append((int(ep), n, int(g["task_index"].iloc[0]), -1))
    if not acts:
        aw, sw = ((layout(spec)["action_width"], layout(spec)["state_width"]) if action_space == "u80"
                  else (ACTION_DIM[action_space], 7))
        return name, np.zeros((0, aw), np.float32), np.zeros((0, sw), np.float32), np.zeros(0, bool), [], None, None
    return name, np.concatenate(acts), np.concatenate(sts), np.concatenate(keeps), eps, np.concatenate(trows), None


def _work_bimanual(name: str, path: str, spec: OxeSpec, fps: float, ranges: dict | None,
                   extra: Mapping[str, Any]) -> tuple:
    """One data file of a ``bimanual`` spec: Arrow-level column reads, episodes by
    (episode_index, frame_index), ``canonicalize_u80`` with ``ctx`` and the per-row step index.

    Left out (8th element, ``{"duplicate": [...], "invalid_pose": [...], "odometry_still": [...],
    "notes": [...]}``): the episodes of ``extra["exclude"]`` (listed more than once in
    meta/episodes), an episode whose rows repeat a frame_index in this file (two copies: sorting
    would interleave them), and an episode the adapter rejects (``InvalidPoseEpisode``: an arm
    pose). ``odometry_still`` lists KEPT episodes whose odometry pose was unusable (the adapter
    set ``ctx["odometry_still"]``; state 77 / 79 = 0); the driver drops any later excluded."""
    import pyarrow.parquet as pq

    mode = extra.get("step_mode")
    cols = ["episode_index", "frame_index", "task_index", *spec.raw_columns]
    if mode == "subtask":
        cols.append(SUBTASK_COL)
    # One thread per worker: the pool already runs --workers files at once (Arrow's own pool
    # would size itself to the host's cores).
    table = pq.read_table(path, columns=cols, use_threads=False)
    lay = layout(spec)
    excluded: dict[str, list] = {"duplicate": [], "invalid_pose": [], "odometry_still": [], "notes": []}
    empty = (name, np.zeros((0, lay["action_width"]), np.float32), np.zeros((0, lay["state_width"]), np.float32),
             np.zeros(0, bool), [], np.zeros(0, np.int32), np.zeros(0, np.int32), excluded)
    if table.num_rows == 0:
        return empty
    ep_all = arrow_matrix(table, "episode_index", np.int64)[:, 0]
    fr_all = arrow_matrix(table, "frame_index", np.int64)[:, 0]
    task_all = arrow_matrix(table, "task_index", np.int64)[:, 0]
    raw_all = {c: arrow_matrix(table, c) for c in spec.raw_columns}
    sub_all = arrow_matrix(table, SUBTASK_COL, np.int64) if mode == "subtask" else None
    del table
    names = extra.get("names") or {}
    lut = extra.get("lut")
    slices = extra.get("slices") or {}
    exclude = {int(e) for e in extra.get("exclude") or ()}
    order = np.lexsort((fr_all, ep_all))               # by episode, then frame (as groupby + sort)
    ep_sorted = ep_all[order]
    cuts = np.flatnonzero(np.diff(ep_sorted)) + 1
    acts, sts, keeps, eps, trows, srows = [], [], [], [], [], []
    for lo, hi in zip(np.r_[0, cuts].tolist(), np.r_[cuts, len(order)].tolist(), strict=True):
        idx = order[lo:hi]
        ep = int(ep_sorted[lo])
        if ep in exclude:                                 # listed more than once in meta/episodes
            excluded["duplicate"].append(ep)
            continue
        if (np.diff(fr_all[idx]) == 0).any():             # two copies in this file (frames sorted)
            excluded["duplicate"].append(ep)
            continue
        ctx = {"names": names, "episode_index": ep}
        try:
            act, st = canonicalize_u80({c: v[idx] for c, v in raw_all.items()}, spec, fps, ctx=ctx)
        except InvalidPoseEpisode as e:
            excluded["invalid_pose"].append(ep)
            excluded["notes"].append(str(e))
            continue
        if ctx.get("odometry_still"):                     # kept; state 77 / 79 = still value
            excluded["odometry_still"].append(ep)
        n = act.shape[0]
        keep = np.ones(n, dtype=bool)
        if ranges is not None:
            keep[:] = False
            for s, e in ranges.get(ep, ()):
                keep[max(0, s):min(n, e)] = True
        if mode == "subtask":
            srow = subtask_rows(sub_all[idx], lut)
        elif mode == "action_config":
            srow = action_config_rows(fr_all[idx], slices.get(ep, ()))
        else:                                             # no step source: every row falls back
            srow = np.full(n, -1, np.int32)
        acts.append(act)
        sts.append(st)
        keeps.append(keep)
        trows.append(task_all[idx].astype(np.int32))
        srows.append(srow[:n])
        eps.append((ep, n, int(task_all[idx[0]]), -1))
    if not acts:
        return empty
    return (name, np.concatenate(acts), np.concatenate(sts), np.concatenate(keeps), eps,
            np.concatenate(trows), np.concatenate(srows), excluded)


def _work_hdf5(args: tuple) -> tuple:
    import h5py

    name, path, spec_d, action_space, fps, _ranges, file_idx, _extra = args
    spec = OxeSpec(**spec_d)
    acts, sts, eps = [], [], []
    with h5py.File(path, "r") as f:
        data = f["data"]
        robot = None
        if action_space == "u80":   # robosuite robot of this file (MimicGen core: Panda or Sawyer)
            env = json.loads(data.attrs["env_args"])
            robot = (env.get("env_kwargs", {}).get("robots") or [None])[0]
        # Same order as data.lerobot_mixture.list_mimicgen_demos: demo number.
        for demo in sorted(data.keys(), key=lambda k: int(k.split("_")[-1])):
            g = data[demo]
            raw = {spec.action_key: np.asarray(g["actions"][()], np.float32)}
            for k in spec.raw_columns:
                if k != spec.action_key:
                    raw[k] = np.asarray(g["obs"][k][()], np.float32)
            if action_space == "u80":
                act, st = canonicalize_u80(raw, spec, fps, robot=robot)
            else:
                act, st, _ = canonicalize(raw, spec, action_space, fps)
            acts.append(act)
            sts.append(st)
            eps.append((-1, act.shape[0], -1, file_idx))   # episode_index assigned by the driver
    a, s = np.concatenate(acts), np.concatenate(sts)
    return name, a, s, np.ones(a.shape[0], bool), eps, None, None


# ----------------------------------------------------------------------------- #
# Driver                                                                        #
# ----------------------------------------------------------------------------- #


def _is_bimanual(spec: OxeSpec, action_space: str) -> bool:
    return action_space == "u80" and u80_source(spec.name).kind == "bimanual"


def _bimanual_plan(spec: OxeSpec, root: Path, info: dict[str, Any]) -> dict[str, Any]:
    """What every worker of a ``bimanual`` spec needs, built once from the root's meta: the
    info.json feature names of the raw columns (``ctx``) and the step table (texts + lookup)."""
    src = u80_source(spec.name)
    feats = info.get("features") or {}
    missing = [c for c in spec.raw_columns if c not in feats]
    if missing:
        raise ValueError(f"raw columns {missing} are not features of {root}/meta/info.json")
    plan: dict[str, Any] = {
        "names": {c: feature_names((feats[c] or {}).get("names")) for c in spec.raw_columns},
        "step_mode": src.steps, "steps": [], "lut": None, "slices": {},
    }
    if src.reader == "robocoin":
        # Pose / gripper columns by name: a missing or ambiguous name fails this dataset here, once.
        for c in robocoin_named_columns(src):
            if robocoin_column_index(spec, c, plan["names"].get(c)) is None:
                print(f"  [note] {spec.name}: {c} has no info.json feature names; read by position", flush=True)
    if src.steps == "subtask":
        if SUBTASK_COL not in feats:
            raise ValueError(f"steps='subtask' but {root}/meta/info.json has no {SUBTASK_COL!r} feature")
        plan["steps"], plan["lut"] = subtask_table(load_subtask_vocab(root))
    elif src.steps == "action_config":
        plan["steps"], plan["slices"] = action_config_table(read_action_config(root))
    elif src.steps is not None:
        raise ValueError(f"unknown u80 steps source {src.steps!r}")
    return plan


def _tasks_for(spec: OxeSpec, roots: dict[str, str], stats_dir: Path, action_space: str,
               max_files: int | None) -> tuple[list[tuple], dict[str, Any]]:
    from dataclasses import asdict

    from data.lerobot_mixture import (
        MIMICGEN_FPS,
        list_mimicgen_demos,
        load_filters,
        load_v3_meta_narrow,
    )

    root = Path(resolve_root(spec, roots))
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root {root} does not exist")
    spec_d = asdict(spec)
    if spec.kind == "mimicgen_hdf5":
        demos = list_mimicgen_demos(root)
        files = sorted({d[0] for d in demos})[:max_files]
        lengths = np.asarray([d[2] for d in demos], np.int64)
        meta = {"fps": MIMICGEN_FPS, "n_episodes_total": len(demos), "lengths": lengths,
                "n_files": len(files), "files": [str(Path(f).relative_to(root)) for f in files]}
        return [(spec.name, f, spec_d, action_space, MIMICGEN_FPS, None, i, None)
                for i, f in enumerate(files)], meta
    info, eps_df, _tasks = load_v3_meta_narrow(root, [])
    ranges, blacklist = load_filters(spec, stats_dir, require=False)
    if spec.require_nonidle and ranges is None:
        print(f"  [warn] {spec.name}: non-idle ranges not found under {stats_dir}; stats use ALL frames")
    # Files referenced by meta/episodes ONLY (droid_1.0.1 carries 70 stale parquets).
    ep_files = [root / info["data_path"].format(chunk_index=int(c), file_index=int(f))
                for c, f in zip(eps_df["data/chunk_index"], eps_df["data/file_index"], strict=True)]
    files = sorted(set(ep_files))[:max_files]
    keep = ~eps_df["episode_index"].isin(list(blacklist)) if blacklist else np.ones(len(eps_df), bool)
    # An episode_index listed more than once in meta/episodes (griffin task_392: ep 59 three times,
    # two copies in one data file): every copy is left out of a bimanual cache and its stats.
    dup_mask = eps_df["episode_index"].duplicated(keep=False).to_numpy()
    dup_meta = sorted({int(e) for e in eps_df["episode_index"].to_numpy()[dup_mask]})
    bim = _is_bimanual(spec, action_space)
    if bim:
        keep = np.asarray(keep) & ~dup_mask
    lengths = eps_df["length"].to_numpy()[np.asarray(keep)]
    meta = {"fps": float(info["fps"]), "n_episodes_total": int(len(eps_df)), "lengths": lengths,
            "n_files": len(files), "robot_type": info.get("robot_type"),
            "codebase_version": info.get("codebase_version"),
            "blacklist": sorted(int(e) for e in blacklist)}
    extras: list[dict[str, Any] | None] = [None] * len(files)
    if dup_meta and not bim:
        print(f"  [warn] {spec.name}: meta/episodes lists {len(dup_meta)} episode index(es) more than once "
              f"{dup_meta[:10]} (not excluded on this path: copies in one data file fail that file, copies in "
              "two data files fail the dataset before its stats and cache are written)", flush=True)
    if bim:
        plan = _bimanual_plan(spec, root, info)
        meta.update({"steps": plan["steps"], "steps_source": plan["step_mode"], "dup_meta": dup_meta,
                     "length_eps": eps_df["episode_index"].to_numpy()[np.asarray(keep)]})
        eps_of: dict[Path, list[int]] = {}
        for e, f in zip(eps_df["episode_index"].tolist(), ep_files, strict=True):
            eps_of.setdefault(f, []).append(int(e))
        extras = [{"names": plan["names"], "step_mode": plan["step_mode"], "lut": plan["lut"],
                   "slices": {e: plan["slices"][e] for e in eps_of.get(f, ()) if e in plan["slices"]},
                   "exclude": dup_meta}
                  for f in files]
    return [(spec.name, str(f), spec_d, action_space, float(info["fps"]), ranges, i, x)
            for i, (f, x) in enumerate(zip(files, extras, strict=True))], meta


def _dispatch_global(kt: tuple[str, tuple]):
    """Run one file's worker; an exception comes back as ``(_WORKER_FAILED, name, path, traceback)``
    so one bad file fails its own dataset, not the whole run."""
    kind, task = kt
    try:
        return _work_hdf5(task) if kind == "mimicgen_hdf5" else _work_parquet(task)
    except Exception:  # noqa: BLE001 — reported per dataset by the driver
        return (_WORKER_FAILED, task[0], str(task[1]), traceback.format_exc())


def _repeated_episodes(blocks: list[tuple]) -> list[int]:
    """Episode indices carried by more than one cache block (``blocks[i][0]``), sorted."""
    return sorted(e for e, c in Counter(int(b[0]) for b in blocks).items() if c > 1)


def _write_cache(cache_dir: Path, name: str, action_space: str, blocks: list[tuple],
                 hdf5_files: list[str] | None, sha: str, now: str,
                 extra_meta: dict[str, Any] | None = None, steps: list[str] | None = None) -> tuple[int, int]:
    """``blocks`` = [(episode_index, file_idx, a, s, task[, task_rows[, step_rows]])] → memmap-able cache dir.

    A 6th block element (per-row task index array, u80) is written to ``task.npy``; a 7th
    (per-row step index, bimanual; -1 = no step label) to ``step.npy``, with ``steps`` (the
    texts it indexes) in ``steps.json`` and ``has_step_rows`` in meta.json. meta.json is
    removed first and written last, so an interrupted write never leaves a meta.json that
    describes other arrays (the loader then finds no cache instead of a mismatched one).

    Every block must carry its own episode index: a repeated one (two copies of an episode)
    raises before anything is written, so an existing cache is left as it was."""
    reps = _repeated_episodes(blocks)
    if reps:
        raise ValueError(f"{name}: episode index(es) {reps[:10]} ({len(reps)} in all) in more than one cache "
                         "block; refusing to write the cache")
    d = cache_dir / action_space / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").unlink(missing_ok=True)
    blocks.sort(key=lambda b: b[0])
    n = int(sum(b[2].shape[0] for b in blocks))
    A = blocks[0][2].shape[1]
    S = blocks[0][3].shape[1]
    act = np.lib.format.open_memmap(d / "action.npy", mode="w+", dtype=np.float32, shape=(n, A))
    st = np.lib.format.open_memmap(d / "state.npy", mode="w+", dtype=np.float32, shape=(n, S))
    has_rows = len(blocks[0]) > 5 and blocks[0][5] is not None
    trow = np.empty(n, dtype=np.int32) if has_rows else None
    has_steps = len(blocks[0]) > 6 and blocks[0][6] is not None
    srow = np.empty(n, dtype=np.int32) if has_steps else None
    eps = np.empty(len(blocks), dtype=EPISODE_DTYPE)
    pos = 0
    for i, (ep, fi, a, s, task, *rest) in enumerate(blocks):
        m = a.shape[0]
        act[pos:pos + m] = a
        st[pos:pos + m] = s
        if trow is not None:
            trow[pos:pos + m] = rest[0]
        if srow is not None:
            srow[pos:pos + m] = rest[1]
        eps[i] = (ep, pos, m, task, fi)
        pos += m
    act.flush()
    st.flush()
    del act, st
    np.save(d / "episodes.npy", eps)
    if trow is not None:
        np.save(d / "task.npy", trow)
    if srow is not None:
        np.save(d / "step.npy", srow)
        (d / "steps.json").write_text(json.dumps(list(steps or [])))
    else:                                                 # never leave step rows of an older build
        for stale in ("step.npy", "steps.json"):
            (d / stale).unlink(missing_ok=True)
    meta = {
        "schema_version": 1, "dataset": name, "action_space": action_space,
        "transform_version": U80_TRANSFORM_VERSION if action_space == "u80" else TRANSFORM_VERSION,
        "n_rows": n, "n_episodes": len(blocks),
        "action_dim": A, "files": hdf5_files, "created": now, "git_sha": sha,
    }
    if action_space == "u80":
        meta.update({"state_dim": S, "has_task_rows": trow is not None, **(extra_meta or {})})
        if srow is not None:
            meta["has_step_rows"] = True
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    return n, len(blocks)


def _check_finite_rot(stats: Mapping[str, Any], what: str) -> None:
    """Raise when a rotation stat is not finite: the encoder reads a NaN q99 as "this arm never
    rotates" and would mask the rotation of every member without a word."""
    q = np.asarray(stats.get("rot_norm_q99", []), np.float64)
    if not np.isfinite(q).all():
        raise ValueError(f"{what}: rot_norm_q99 {stats.get('rot_norm_q99')} is not finite")


def _write_u80(spec: OxeSpec, a: np.ndarray, s: np.ndarray, d: dict[str, Any], meta: dict[str, Any],
               out_dir: Path, cache_dir: Path, args: argparse.Namespace, sha: str, now: str) -> dict[str, int] | None:
    """Stats JSON + cache of one dataset in the u80 space (compact rows, see data/u80_space.py).

    ``a`` / ``s`` are the STATS rows (bimanual: ``a`` without each episode's last row). Returns
    the non-finite row counts of a bimanual cache ({"action", "state"}), else None."""
    src = u80_source(spec.name)
    lay = layout(spec)
    derived = derive_stats(spec, a, s)
    lengths = np.asarray(meta["lengths"], np.int64)
    arm = src.kind == "arm"
    bim = src.kind == "bimanual"
    payload = {
        "schema_version": 1, "dataset": spec.name, "action_space": "u80",
        "transform_version": U80_TRANSFORM_VERSION, **lay,
        "action_names": (list(lay["action_names"]) if bim else list(ACTION_COMPACT_NAMES) if arm
                         else [f"lerobot12_{i}" for i in range(a.shape[1])]),
        "state_names": (list(lay["state_names"]) if bim else list(STATE_ARM_NAMES) if arm
                        else [f"state16_{i}" for i in range(s.shape[1])]),
        "cams": src.cams, "notes": src.notes,
        "fps": meta["fps"], "robot_type": meta.get("robot_type"),
        "n_rows": int(s.shape[0] if bim else a.shape[0]), "n_episodes": int(d["eps"]),
        "n_episodes_total": int(meta["n_episodes_total"]), "n_files": int(d["files"]),
        **derived,
        "aperture_open_fraction": float((a[:, 6] > 0.5).mean()) if arm and lay["action_live"][6] else None,
        "episode_length": {
            "min": int(lengths.min()), "p50": float(np.median(lengths)), "mean": float(lengths.mean()),
            "max": int(lengths.max()), "window": int(args.window),
            "frac_ge_window": float((lengths >= args.window).mean()),
            "seconds_per_window": float(args.window / meta["fps"]),
        },
        "created": now, "git_sha": sha,
    }
    nonfinite = None
    steps = list(meta.get("steps") or [])
    if bim:
        _check_finite_rot(derived, spec.name)
        blocks = d["blocks"]
        n_cache = int(sum(b[2].shape[0] for b in blocks))
        nonfinite = {"action": int(sum(int((~np.isfinite(b[2]).all(1)).sum()) for b in blocks)),
                     "state": int(sum(int((~np.isfinite(b[3]).all(1)).sum()) for b in blocks))}
        labeled = int(sum(int((b[6] >= 0).sum()) for b in blocks if b[6] is not None))
        names = list(lay["action_names"])
        ap = [names.index(f"{t}_aperture") for t in ("armA", "armB")]
        payload.update({
            "stats_group": stats_group_of(spec),
            "n_action_rows": int(a.shape[0]),
            "n_cache_rows": n_cache,
            "aperture_open_fraction": ([float((a[:, j] > 0.5).mean()) for j in ap]
                                       if src.hand_dof == 0 and a.shape[0] else None),
            "blacklisted_episodes": len(meta.get("blacklist") or ()),
            "excluded_episodes": meta.get("excluded_episodes"),
            "odometry_still_episodes": meta.get("odometry_still_episodes"),
            "non_finite_rows": nonfinite,
            "step_rows": {"source": src.steps, "n_texts": len(steps),
                          "labeled_fraction": labeled / max(n_cache, 1)},
        })
    out = out_dir / "u80" / f"{spec.name}.json"
    out.write_text(json.dumps(payload, indent=1))
    line = f"  wrote u80/{out.name:<44s} rows={payload['n_rows']:>10,d} eps={d['eps']:>7d} adapter={src.kind}"
    if bim:
        line += f" steps={len(steps)} labeled={payload['step_rows']['labeled_fraction']:.0%}"
        ex = meta.get("excluded_episodes") or {}
        line += (f" excluded=dup:{len(ex.get('duplicate') or ())} invalid_pose:{len(ex.get('invalid_pose') or ())}"
                 f" odom_still:{len(meta.get('odometry_still_episodes') or ())}")
    if not args.no_cache:
        extra = {k: v for k, v in lay.items()}
        extra["cams"] = src.cams
        if bim:
            extra.update({"stats_group": stats_group_of(spec), "steps_source": src.steps, "n_steps": len(steps),
                          "non_finite_rows": nonfinite, "excluded_episodes": meta.get("excluded_episodes"),
                          "odometry_still_episodes": meta.get("odometry_still_episodes")})
        n_rows, n_eps = _write_cache(cache_dir, spec.name, "u80", d["blocks"], meta.get("files"), sha, now,
                                     extra_meta=extra, steps=steps if bim else None)
        line += f" | cache rows={n_rows:,d} eps={n_eps:,d}"
    print(line, flush=True)
    if nonfinite and (nonfinite["action"] or nonfinite["state"]):
        print(f"  [warn] {spec.name}: non-finite cache rows action={nonfinite['action']:,d} "
              f"state={nonfinite['state']:,d} (left in the cache; excluded from the stats)", flush=True)
    return nonfinite


def _write_legacy(spec: OxeSpec, a: np.ndarray, s: np.ndarray, d: dict[str, Any], meta: dict[str, Any],
                  out_dir: Path, cache_dir: Path, args: argparse.Namespace, sha: str, now: str) -> None:
    """Stats JSON + cache of one dataset in a GAM space (eef_delta7 / joint_pos)."""
    mask = action_mask(spec, args.action_space)
    a_stats, s_stats = summarize(a), summarize(s)
    a_stats["mask"] = mask.tolist()
    g = GRIPPER_DIM[args.action_space]
    q01, q99 = np.asarray(a_stats["q01"]), np.asarray(a_stats["q99"])
    scale = np.where(np.abs(q99 - q01) < 1e-6, np.inf, q99 - q01 + 1e-8)
    norm = 2.0 * (a - q01) / scale - 1.0
    tail = (np.abs(norm) > 1.0).mean(0)
    tail[g] = 0.0
    lengths = np.asarray(meta["lengths"], np.int64)
    payload = {
        "schema_version": 1, "dataset": spec.name, "action_space": args.action_space,
        "transform_version": TRANSFORM_VERSION, "normalization": "q01_q99",
        "action_names": list(CANONICAL_ACTION_NAMES[args.action_space]),
        "state_names": list(CANONICAL_STATE_NAMES),
        "action_transform": spec.action_transform, "state_transform": spec.state_transform,
        "fps": meta["fps"], "robot_type": meta.get("robot_type"),
        "n_rows": int(a.shape[0]), "n_episodes": int(d["eps"]),
        "n_episodes_total": int(meta["n_episodes_total"]), "n_files": int(d["files"]),
        "action": a_stats, "state": s_stats,
        "tail_fraction_outside_unit": tail.tolist(),
        "gripper_close_fraction": float((a[:, g] > 0.5).mean()) if mask[g] else None,
        "episode_length": {
            "min": int(lengths.min()), "p50": float(np.median(lengths)), "mean": float(lengths.mean()),
            "max": int(lengths.max()), "window": int(args.window),
            "frac_ge_window": float((lengths >= args.window).mean()),
            "seconds_per_window": float(args.window / meta["fps"]),
        },
        "created": now, "git_sha": sha,
    }
    out = out_dir / args.action_space / f"{spec.name}.json"
    out.write_text(json.dumps(payload, indent=1))
    line = (f"  wrote {out.name:<48s} rows={a.shape[0]:>10,d} eps={d['eps']:>7d} "
            f"q01={np.round(q01, 3).tolist()} q99={np.round(q99, 3).tolist()}")
    if not args.no_cache:
        n_rows, n_eps = _write_cache(cache_dir, spec.name, args.action_space, d["blocks"],
                                     meta.get("files"), sha, now)
        line += f" | cache rows={n_rows:,d} eps={n_eps:,d}"
    print(line, flush=True)


def _bimanual_finalize(name: str, spec: OxeSpec, d: dict[str, Any],
                       meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """A bimanual dataset once every file is in: leave out every copy of a duplicated episode
    (meta/episodes ``dup_meta``, a repeated frame_index in one file, or blocks from two data files)
    and every invalid-pose episode, from ``d["blocks"]`` (the cache) AND the stats rows; record them
    as ``meta["excluded_episodes"]`` and the kept odometry-still episodes (none of the excluded) as
    ``meta["odometry_still_episodes"]``; returns the stats rows (action, state) of the kept blocks."""
    copies = Counter(int(b[0]) for b in d["blocks"])
    across = {e for e, c in copies.items() if c > 1}
    dup_meta = {int(e) for e in meta.get("dup_meta") or ()}
    dup = dup_meta | d["excluded"]["duplicate"] | across
    inv = d["excluded"]["invalid_pose"] - dup
    drop = dup | inv
    kept = [(b, k) for b, k in zip(d["blocks"], d["keeps"], strict=True) if int(b[0]) not in drop]
    d["blocks"], d["keeps"] = [b for b, _ in kept], None
    lay = layout(spec)
    a = (np.concatenate([b[2][ka] for b, (_ks, ka) in kept]) if kept
         else np.zeros((0, int(lay["action_width"])), np.float32))
    s = (np.concatenate([b[3][ks] for b, (ks, _ka) in kept]) if kept
         else np.zeros((0, int(lay["state_width"])), np.float32))
    d["eps"] = sum(1 for _b, (ks, _ka) in kept if ks.any())
    meta["excluded_episodes"] = {"duplicate": sorted(dup), "invalid_pose": sorted(inv)}
    # kept episodes whose odometry pose was unusable (state 77 / 79 = still value), for the record
    meta["odometry_still_episodes"] = sorted(set(d["excluded"].get("odometry_still") or ()) - drop)
    if drop and meta.get("length_eps") is not None:
        m = ~np.isin(np.asarray(meta["length_eps"], np.int64), np.asarray(sorted(drop), np.int64))
        meta["lengths"] = np.asarray(meta["lengths"])[m]
    if drop:
        in_file = d["excluded"]["duplicate"] - dup_meta
        print(f"  [warn] {name}: left out of the cache and the stats: {len(dup)} duplicated episode(s) "
              f"{sorted(dup)[:10]} (listed twice in meta/episodes {len(dup_meta)}, twice in one data file "
              f"{len(in_file)}, in two data files {len(across - dup_meta)}), {len(inv)} invalid-pose episode(s) "
              f"{sorted(inv)[:10]}", flush=True)
        for note in d["notes"][:5]:
            print(f"    {note}", flush=True)
    return a, s


def _pass1(specs: list[OxeSpec], roots: dict[str, str], out_dir: Path, cache_dir: Path,
           args: argparse.Namespace, sha: str, now: str) -> tuple[list[str], list[str], dict[str, dict[str, int]]]:
    """Per-dataset stats + caches, each written as soon as its last file is in.

    Returns ``(errors, no_rows, nonfinite)``: datasets that failed (root / meta / a data file /
    the write), datasets with no stats rows, and the non-zero non-finite row counts (bimanual)."""
    errors: list[str] = []
    no_rows: list[str] = []
    nonfinite: dict[str, dict[str, int]] = {}
    all_tasks: list[tuple] = []
    metas: dict[str, dict[str, Any]] = {}
    ok: list[OxeSpec] = []
    for spec in specs:
        t0 = time.time()
        try:
            tasks, meta = _tasks_for(spec, roots, out_dir, args.action_space, args.max_files)
        except Exception as e:  # noqa: BLE001 — one missing / broken root never stops the others
            print(f"  [ERROR] {spec.name}: {type(e).__name__}: {e}", flush=True)
            errors.append(spec.name)
            continue
        metas[spec.name] = meta
        all_tasks.extend(tasks)
        ok.append(spec)
        steps = f" steps={len(meta['steps'])}" if meta.get("steps_source") else ""
        print(f"  {spec.name:<44s} files={meta['n_files']:>4d} episodes={meta['n_episodes_total']:>7d} "
              f"fps={meta['fps']:g}{steps}  (meta {time.time() - t0:.1f}s)")

    by_name = {s.name: s for s in ok}
    # Per dataset: stats rows (keep-masked) + cache blocks per episode. Bimanual: the per-block keep
    # masks instead of the stats rows (taken at _finalize, once every file is in and the excluded
    # episodes are known: duplicates across data files show only then) + the workers' exclusions.
    acc: dict[str, dict[str, Any]] = {
        s.name: {"a": [], "s": [], "blocks": [], "keeps": [], "eps": 0, "files": 0, "errors": [],
                 "excluded": {"duplicate": set(), "invalid_pose": set(), "odometry_still": set()}, "notes": []} for s in ok
    }
    remaining = {s.name: 0 for s in ok}
    for t in all_tasks:
        remaining[t[0]] += 1
    kinds = {s.name: s.kind for s in ok}
    # bimanual: the action-stats rows drop the last ``action_tail_invalid`` rows of every
    # episode (no next pose); both stats drop blacklisted episodes (the loader never samples them).
    bim_info = {s.name: {"tail": int(layout(s).get("action_tail_invalid", 0) or 0),
                         "blacklist": set(metas[s.name].get("blacklist") or ())}
                for s in ok if _is_bimanual(s, args.action_space)}
    hdf5_offsets: dict[str, dict[int, int]] = {}   # mimicgen: file_idx -> first episode ordinal
    for spec in ok:
        if spec.kind == "mimicgen_hdf5":
            # demos are enumerated per sorted file, demo-number order; the
            # episode ordinal is the position in that global order.
            from data.lerobot_mixture import list_mimicgen_demos

            demos = list_mimicgen_demos(Path(resolve_root(spec, roots)))
            files = sorted({d[0] for d in demos})
            off, offs = 0, {}
            for i, f in enumerate(files):
                offs[i] = off
                off += sum(1 for d in demos if d[0] == f)
            hdf5_offsets[spec.name] = offs

    def _finalize(name: str) -> None:
        d = acc.pop(name)
        meta = metas.pop(name)
        spec = by_name[name]
        if d["errors"]:
            print(f"  [ERROR] {name}: {len(d['errors'])} of {meta['n_files']} data file(s) failed (above); "
                  "not written", flush=True)
            errors.append(name)
            return
        if name in bim_info:
            a, s = _bimanual_finalize(name, spec, d, meta)
        else:
            a = np.concatenate(d["a"]) if d["a"] else np.zeros((0, ACTION_DIM[args.action_space]), np.float32)
            s = np.concatenate(d["s"]) if d["s"] else np.zeros((0, 7), np.float32)
        d["a"] = d["s"] = None                          # the per-file copies
        if a.shape[0] == 0 or s.shape[0] == 0:
            print(f"  [ERROR] {name}: no rows")
            no_rows.append(name)
            return
        # An episode in two data files (bimanual: already left out above). Checked before ANY write, so
        # the stats JSON and the cache of the last good build stay a matching pair (_write_cache refuses
        # the same blocks, but only after _write_u80 / _write_legacy wrote the stats).
        reps = [] if args.no_cache else _repeated_episodes(d["blocks"])
        if reps:
            print(f"  [ERROR] {name}: episode index(es) {reps[:10]} ({len(reps)} in all) in more than one data "
                  "file; neither the stats nor the cache written", flush=True)
            errors.append(name)
            return
        try:
            if args.action_space == "u80":
                nf = _write_u80(spec, a, s, d, meta, out_dir, cache_dir, args, sha, now)
                if nf and (nf["action"] or nf["state"]):
                    nonfinite[name] = nf
            else:
                _write_legacy(spec, a, s, d, meta, out_dir, cache_dir, args, sha, now)
        except Exception:  # noqa: BLE001
            print(f"  [ERROR] {name}: writing failed:\n{traceback.format_exc()}", flush=True)
            errors.append(name)

    def _consume(res: tuple) -> None:
        if res[0] == _WORKER_FAILED:
            _, name, path, tb = res
            print(f"  [ERROR] {name}: {path}:\n{tb}", flush=True)
            acc[name]["errors"].append(path)
            acc[name]["a"], acc[name]["s"], acc[name]["blocks"] = [], [], []   # never written: free now
            acc[name]["keeps"] = []
        elif not acc[res[0]]["errors"]:
            name, a, s, keep, eps, trows, srows, *more = res
            d = acc[name]
            keep_a = keep
            bi = bim_info.get(name)
            if bi is not None:
                # Non-finite rows stay in the cache (counted in _write_u80) but out of EVERY stats
                # block, so summarize, rot_norm_q99 and rot6d_varies all see the same rows.
                keep, keep_a = keep & np.isfinite(s).all(1), keep & np.isfinite(a).all(1)
                pos = 0
                for ep, n, _task, _fi in eps:
                    if ep in bi["blacklist"]:
                        keep[pos:pos + n] = False
                        keep_a[pos:pos + n] = False
                    elif bi["tail"]:
                        keep_a[pos + max(n - bi["tail"], 0):pos + n] = False
                    pos += n
                wx = more[0] if more else None
                if wx:
                    for k in ("duplicate", "invalid_pose", "odometry_still"):
                        d["excluded"][k].update(int(e) for e in wx.get(k) or ())
                    d["notes"].extend(wx.get("notes") or ())
            else:
                d["a"].append(a[keep_a])
                d["s"].append(s[keep])
            d["files"] += 1
            pos = 0
            n_stat_eps = 0
            for j, (ep, n, task, fi) in enumerate(eps):
                if ep < 0:  # hdf5: assign the global ordinal
                    ep = hdf5_offsets[name][fi] + j
                blk_keep = keep[pos:pos + n]
                if blk_keep.any():
                    n_stat_eps += 1
                blk = (ep, fi, a[pos:pos + n], s[pos:pos + n], task)
                if args.action_space == "u80":
                    blk = (*blk, None if trows is None else trows[pos:pos + n])
                    if srows is not None:
                        blk = (*blk, srows[pos:pos + n])
                d["blocks"].append(blk)
                if bi is not None:
                    d["keeps"].append((keep[pos:pos + n], keep_a[pos:pos + n]))
                pos += n
            d["eps"] += n_stat_eps
        name = res[1] if res[0] == _WORKER_FAILED else res[0]
        remaining[name] -= 1
        if remaining[name] == 0:
            _finalize(name)

    t0 = time.time()
    for name in [n for n, k in remaining.items() if k == 0]:   # meta lists no data file
        _finalize(name)
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers) as pool:
            it = pool.imap_unordered(_dispatch_global, [(kinds[t[0]], t) for t in all_tasks])
            for i, res in enumerate(it, 1):
                _consume(res)
                if i % 20 == 0 or i == len(all_tasks):
                    print(f"  [{i}/{len(all_tasks)}] {time.time() - t0:.0f}s", flush=True)
    else:
        for task in all_tasks:
            _consume(_dispatch_global((kinds[task[0]], task)))
    return errors, no_rows, nonfinite


# ----------------------------------------------------------------------------- #
# Pass 2: pooled stats per stats group                                           #
# ----------------------------------------------------------------------------- #


def _eligible_rows(cdir: Path, meta: Mapping[str, Any], blacklist: set[int]) -> tuple[np.ndarray, np.ndarray]:
    """(state-row mask, action-row mask) [N] of one cache: blacklisted episodes out of both, the
    last ``action_tail_invalid`` rows of every episode out of the action mask."""
    eps = np.load(cdir / "episodes.npy")
    n = int(meta["n_rows"])
    start = eps["start"].astype(np.int64)
    length = eps["length"].astype(np.int64)
    ok_s = np.ones(n, dtype=bool)
    if blacklist:
        for i in np.flatnonzero(np.isin(eps["episode_index"], np.asarray(sorted(blacklist), np.int64))):
            ok_s[start[i]:start[i] + length[i]] = False
    ok_a = ok_s.copy()
    for k in range(1, int(meta.get("action_tail_invalid") or 0) + 1):
        row = start + length - k
        ok_a[row[row >= start]] = False
    return ok_s, ok_a


def _odometry_rows(cdir: Path, n_rows: int, dead: Iterable[int], k: int = ODOM_K) -> np.ndarray:
    """[N] bool of one cache: False on the odometry rows that are 0 by construction (each
    episode's first ``k`` rows, every row of an episode in ``dead``: the registry's dead-odometry
    episodes and the cache meta's ``odometry_still_episodes``), True elsewhere."""
    eps = np.load(cdir / "episodes.npy")
    dead = {int(e) for e in dead}
    ok = np.ones(n_rows, dtype=bool)
    for e, st, ln in zip(eps["episode_index"].tolist(), eps["start"].tolist(), eps["length"].tolist(), strict=True):
        ok[st:st + (ln if e in dead else min(k, ln))] = False
    return ok


def _member_live(m: OxeSpec, lay: Mapping[str, Any], out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """(action, state) compact dims that can carry signal for member ``m``: the layout's static
    liveness (apertures without hands, ``base_live`` / ``base_state_live``) AND a non-constant
    range in the member's own pass-1 stats JSON (a parked gripper, an all-zero hand column)."""
    la = np.asarray(lay["action_live"], bool).copy()
    ls = np.asarray(lay["state_live"], bool).copy()
    p = stats_path(out_dir, m.name)
    if p.is_file():
        d = json.loads(p.read_text())
        if d.get("fingerprint") == lay["fingerprint"]:
            for live, block in ((la, d["action"]), (ls, d["state"])):
                rng = np.asarray(block["max"], np.float64) - np.asarray(block["min"], np.float64)
                if rng.shape == live.shape:
                    live &= rng >= CONSTANT_DIM_THRESHOLD
    return la, ls


def keep_rows(eps: np.ndarray, n_rows: int, ranges: Mapping[int, Iterable[tuple[int, int]]]) -> np.ndarray:
    """[N] bool of one cache (``episodes.npy`` rows): True on the rows inside the keep ranges (rows of the
    episode, end exclusive, clipped to it); every row of an episode absent from ``ranges`` is False."""
    ok = np.zeros(int(n_rows), dtype=bool)
    for e, st, ln in zip(eps["episode_index"].tolist(), eps["start"].tolist(), eps["length"].tolist(), strict=True):
        for s, en in ranges.get(e, ()):
            a, b = st + max(int(s), 0), st + min(int(en), ln)
            if b > a:
                ok[a:b] = True
    return ok


def _keep_member(m: OxeSpec, cdir: Path, meta: Mapping[str, Any], out_dir: Path,
                 keep: KeepRanges) -> tuple[dict[int, list[tuple[int, int]]], str]:
    """(keep ranges, keep digest) of a member pooled by pass 2 / 3 under ``--from-cache``. Raises (the member
    is then left out like a stale cache) when its keep file is missing or was computed on another cache, or
    when its per-spec JSON in ``out_dir`` (whose ranges set the member's liveness) is not the one pass 1
    wrote over these ranges (``keep_digest``)."""
    ranges, digest = keep.read(m.name)
    eps = np.load(cdir / "episodes.npy")
    keep.check(m.name, meta, ranges, eps["episode_index"], eps["length"])
    p = stats_path(out_dir, m.name)
    got = json.loads(p.read_text()).get("keep_digest") if p.is_file() else None
    if got != digest:
        raise ValueError(f"{p} was not built over the current keep ranges (keep_digest {got!r}); run --from-cache "
                         "for it first")
    return ranges, digest


def _one_group(group: str, members: list[OxeSpec], selected: set[str], skip: set[str], out_dir: Path,
               cache_dir: Path, args: argparse.Namespace, sha: str, now: str,
               keep: KeepRanges | None = None) -> list[str]:
    """Pool the current caches of ``members`` into ``u80/groups/<group>.json``; returns the errors.

    A selected member that cannot be used (failed in pass 1, no cache, stale fingerprint) is an
    error; any other member without a current cache is left out with a warning (a pilot build),
    and listed under ``members_missing`` / ``members_stale``.

    Quantiles per dim use only the rows of members where that dim is live (``_member_live``) and,
    for the odometry speed / turn rate, not the rows that are 0 by construction
    (``_odometry_rows``: rows t < ODOM_K, dead-odometry and odometry-still episodes); min / max
    (the liveness range) still use every sampled row (``data.u80_space.summarize_live``). A base
    command or odometry dim is live in ~1/4 of the griffin tasks, so pooling the structural zeros
    would put q01 / q99 at or near 0.

    ``keep`` (``--from-cache``): only the rows inside each member's keep ranges are eligible (``keep_rows``),
    a member without usable keep ranges is left out as a stale cache would be (``_keep_member``) and fails the
    run even when not selected (``_no_keep_errors``), and the JSON records ``keep_digests`` = {member: digest}."""
    from data.lerobot_mixture import load_filters

    errors: list[str] = []
    lays = {m.name: layout(m) for m in members}
    shape = {m.name: (lays[m.name]["adapter"], lays[m.name]["action_width"], lays[m.name]["state_width"],
                      lays[m.name].get("hand_dof"), lays[m.name].get("has_base")) for m in members}
    if len(set(shape.values())) > 1:
        raise ValueError(f"members disagree on (adapter, widths, hand_dof, has_base): {sorted(set(shape.values()))}")
    usable: list[tuple[OxeSpec, Path, int, np.ndarray, np.ndarray]] = []
    still: dict[str, set[int]] = {}                   # cache meta odometry_still_episodes (state 77 / 79 = 0)
    missing, stale, no_keep = [], [], []
    digests: dict[str, str] = {}
    for m in members:
        cdir = cache_dir / "u80" / m.name
        why = None
        kr = None
        if m.name in skip:
            why = "failed in this run's pass 1"
        elif not (cdir / "meta.json").is_file():
            why = "no cache"
            missing.append(m.name)
        else:
            meta = json.loads((cdir / "meta.json").read_text())
            if (meta.get("transform_version") != U80_TRANSFORM_VERSION
                    or meta.get("fingerprint") != lays[m.name]["fingerprint"]):
                why = (f"stale cache (fingerprint {meta.get('fingerprint')!r} != {lays[m.name]['fingerprint']!r}, "
                       f"transform {meta.get('transform_version')!r}): rebuild it")
                stale.append(m.name)
            elif keep is not None:
                try:
                    kr, digests[m.name] = _keep_member(m, cdir, meta, out_dir, keep)
                except (FileNotFoundError, ValueError) as e:
                    why = f"keep ranges: {e}"
                    no_keep.append(m.name)
        if why is not None:
            if m.name in selected:
                print(f"  [ERROR] group {group}: member {m.name}: {why}; left out", flush=True)
                if m.name not in skip:                    # a pass-1 failure is reported once
                    errors.append(m.name)
            continue
        _, blacklist = load_filters(m, out_dir, require=False, keep=kr)
        ok_s, ok_a = _eligible_rows(cdir, meta, blacklist)
        if kr is not None:                                # --from-cache: the kept rows only
            inside = keep_rows(np.load(cdir / "episodes.npy"), int(meta["n_rows"]), kr)
            ok_s &= inside
            ok_a &= inside
        usable.append((m, cdir, int(meta["n_rows"]), ok_s, ok_a))
        still[m.name] = {int(e) for e in meta.get("odometry_still_episodes") or ()}
    if missing or stale or no_keep:
        print(f"  [warn] group {group}: {len(missing)} member(s) without a cache, {len(stale)} stale, "
              f"{len(no_keep)} without usable keep ranges, left out (first: {(missing + stale + no_keep)[:5]})",
              flush=True)
    errors += _no_keep_errors(f"group:{group}", group, no_keep, selected)
    if not usable:
        raise ValueError(f"no member of group {group!r} has a current cache")
    n_elig = [int(u[3].sum()) for u in usable]
    total = int(sum(n_elig))
    cap = int(args.group_max_rows)
    rng = np.random.default_rng(GROUP_SEED)
    A, S, member_rows = [], [], {}
    seg_a, seg_s, odom_s, live_a, live_s = [], [], [], [], []
    for j, ((m, cdir, n_rows, ok_s, ok_a), ne) in enumerate(zip(usable, n_elig, strict=True)):
        q = ne if total <= cap else (cap * ne) // total
        elig = np.flatnonzero(ok_s)
        idx_s = elig if q >= ne else np.sort(rng.choice(elig, size=q, replace=False))
        idx_a = idx_s[ok_a[idx_s]]
        act = np.load(cdir / "action.npy", mmap_mode="r")
        st = np.load(cdir / "state.npy", mmap_mode="r")
        if act.shape[0] != n_rows or st.shape[0] != n_rows:
            raise ValueError(f"{cdir}: arrays have {act.shape[0]} / {st.shape[0]} rows, meta says {n_rows}")
        A.append(np.asarray(act[idx_a], np.float32))
        S.append(np.asarray(st[idx_s], np.float32))
        seg_a.append(np.full(len(idx_a), j, np.int32))
        seg_s.append(np.full(len(idx_s), j, np.int32))
        src_m = u80_source(m.name)
        if src_m.kind == "bimanual" and src_m.has_base and src_m.base_state_live:
            odom_s.append(_odometry_rows(cdir, n_rows, set(src_m.base_dead_episodes) | still[m.name])[idx_s])
        else:
            odom_s.append(np.ones(len(idx_s), dtype=bool))
        la, ls = _member_live(m, lays[m.name], out_dir)
        live_a.append(la)
        live_s.append(ls)
        member_rows[m.name] = {"rows": n_rows, "eligible": ne, "sampled": int(len(idx_s)),
                               "sampled_action": int(len(idx_a))}
        del act, st
    a, s = np.concatenate(A), np.concatenate(S)
    sa, ss, od = np.concatenate(seg_a), np.concatenate(seg_s), np.concatenate(odom_s)
    del A, S, seg_a, seg_s, odom_s
    # Non-finite rows (left in the caches) are out of every stats block, as in pass 1.
    fin_a, fin_s = np.isfinite(a).all(1), np.isfinite(s).all(1)
    non_finite = {"action": int((~fin_a).sum()), "state": int((~fin_s).sum())}
    if non_finite["action"] or non_finite["state"]:
        a, s, sa, ss, od = a[fin_a], s[fin_s], sa[fin_a], ss[fin_s], od[fin_s]
        print(f"  [warn] group {group}: {non_finite} non-finite sampled rows excluded from the stats", flush=True)
    if not len(a) or not len(s):
        raise ValueError(f"group {group!r}: no finite sampled rows")
    first = usable[0][0]
    # Per-dim quantile rows: members where the dim is live; odometry dims without their structural 0 rows.
    LA, LS = np.stack(live_a), np.stack(live_s)
    odom_dims = {i for i, n in enumerate(lays[first.name].get("state_names") or []) if n in BASE_STATE_NAMES.values()}

    def a_rows(d: int) -> np.ndarray | None:
        return None if LA[:, d].all() else LA[sa, d]

    def s_rows(d: int) -> np.ndarray | None:
        r = None if LS[:, d].all() else LS[ss, d]
        if d in odom_dims and not od.all():
            r = od if r is None else r & od
        return r

    def counts(rows_of, n: int, width: int) -> list[int]:
        return [n if (r := rows_of(d)) is None else int(np.count_nonzero(r)) for d in range(width)]
    lay = lays[first.name]
    payload = {
        "schema_version": 1, "group": group, "action_space": "u80", "transform_version": U80_TRANSFORM_VERSION,
        "adapter": lay["adapter"], "action_width": lay["action_width"], "state_width": lay["state_width"],
        "action_names": lay.get("action_names"), "state_names": lay.get("state_names"),
        "members": {m.name: lays[m.name]["fingerprint"] for m, *_ in usable},
        "members_missing": missing, "members_stale": stale,
        "member_rows": member_rows,
        "rows_eligible": total, "rows_sampled": int(s.shape[0]), "action_rows_sampled": int(a.shape[0]),
        "non_finite_rows_sampled": non_finite, "max_rows": cap, "seed": GROUP_SEED,
        "quantile_rows": {"action": counts(a_rows, len(a), a.shape[1]), "state": counts(s_rows, len(s), s.shape[1])},
        "quantile_rows_rule": "q01 / q99 / mean / std of a dim over the rows of members where it is live "
                              "(layout action_live / state_live AND the member's own pass-1 range); odometry "
                              "dims also without rows t < ODOM_K, dead-odometry and odometry_still episodes; "
                              "min / max over every sampled row; a dim with no live row uses every row",
        **derive_stats(first, a, s, a_rows=a_rows, s_rows=s_rows),
        "created": now, "git_sha": sha,
    }
    if keep is not None:
        payload.update(_keep_fields(keep, digests, no_keep, "rows: only those inside each member's keep ranges "
                                    "(rows_eligible / member_rows count them)"))
    _check_finite_rot(payload, f"group {group}")
    out = group_stats_path(out_dir, group)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(f"  wrote u80/groups/{out.name:<44s} members={len(usable):>4d} rows={s.shape[0]:>10,d} "
          f"(of {total:,d} eligible) action rows={a.shape[0]:,d}", flush=True)
    return errors


def _no_keep_errors(tag: str, group: str, no_keep: list[str], selected: set[str]) -> list[str]:
    """``--from-cache`` passes 2 / 3: members with a current cache left out of the pool because their keep ranges
    or kept per-spec JSON are not current. A selected one is already an error of its own; unselected ones (e.g.
    one member rebuilt alone after a rerun of the keep pass) make the pool partial, which the loader refuses
    under keep_ranges (``members_no_keep``): ``[tag]`` with an [ERROR] line naming the fix, else []."""
    left = [n for n in no_keep if n not in selected]
    if not left:
        return []
    print(f"  [ERROR] {tag}: pooled without {len(left)} unselected member(s) whose kept stats are not current "
          f"({left[:5]}{' ...' if len(left) > 5 else ''}); the loader refuses this JSON under keep_ranges; rerun "
          f"--from-cache over the whole stats group (--datasets {group})", flush=True)
    return [tag]


def _keep_fields(keep: KeepRanges, digests: Mapping[str, str], no_keep: list[str], rule: str) -> dict[str, Any]:
    """The keep-range record of a group / chunk JSON written under ``--from-cache``."""
    return {"keep_ranges": True, "keep_dir": str(keep.dir), "keep_header_sha256": keep.header_sha256,
            "keep_digests": dict(sorted(digests.items())), "members_no_keep": list(no_keep), "keep_rule": rule}


def _group_stats(selected: list[OxeSpec], out_dir: Path, cache_dir: Path, args: argparse.Namespace,
                 sha: str, now: str, skip: set[str], keep: KeepRanges | None = None) -> list[str]:
    """Pass 2: every stats group of the selected specs that has more than one registry member or
    a bimanual member → ``u80/groups/<group>.json`` over all of its registry members' current caches
    (``keep``: their kept rows, ``--from-cache``)."""
    by_group: dict[str, list[OxeSpec]] = {}
    for s in ALL_SPECS.values():
        by_group.setdefault(stats_group_of(s), []).append(s)
    for s in selected:                                    # a selected spec missing from ALL_SPECS (tests)
        if s not in by_group.setdefault(stats_group_of(s), []):
            by_group[stats_group_of(s)].append(s)
    groups = list(dict.fromkeys(stats_group_of(s) for s in selected))
    todo = [g for g in groups
            if len(by_group[g]) > 1 or any(u80_source(m.name).kind == "bimanual" for m in by_group[g])]
    print(f"group stats for {len(todo)} group(s) → {out_dir / 'u80' / 'groups'} "
          f"(≤ {args.group_max_rows:,d} rows each, seed {GROUP_SEED})", flush=True)
    names = {s.name for s in selected}
    errors: list[str] = []
    for g in todo:
        try:
            errors += _one_group(g, sorted(by_group[g], key=lambda m: m.name), names, skip, out_dir, cache_dir,
                                 args, sha, now, keep=keep)
        except Exception:  # noqa: BLE001
            print(f"  [ERROR] group {g}:\n{traceback.format_exc()}", flush=True)
            errors.append(f"group:{g}")
    return errors



# ----------------------------------------------------------------------------- #
# Pass 3: chunk-relative action stats per stats group                            #
# ----------------------------------------------------------------------------- #


def chunk_runs(eps: np.ndarray, window: int, tail: int, blacklist: Iterable[int] = (),
               ranges: Mapping[int, Iterable[tuple[int, int]]] | None = None,
               reach: int | None = None, *, tail_pad_min_rows: int | None = None,
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Valid window starts of one cache (``episodes.npy`` rows) as segments: (first start row [M],
    number of starts [M], real action end row [M]), int64, in cache rows. The end row is exclusive:
    a window at start t has real action rows t … min(t + window, end) − 1 (= its whole window unless
    tail-padded).

    The loader's base rule, ``data.lerobot_mixture.window_bases`` (``Source._build_valid``; all deltas
    ≥ 0), with min delta 0, max delta ``span`` = max(reach, window − 1) (``reach`` = the loader's max delta
    over video / state / action; None = ``window − 1``: the action rows only) and max action delta
    ``window − 1``: every modality's last row stays in the episode, ``t + reach ≤ length − 1``, and the
    window's last action row is a target, ``t + window − 1 ≤ length − 1 − tail`` (``tail`` = the cache's
    ``action_tail_invalid``). So t ≤ length − 1 − max(reach, window − 1 + tail). Blacklisted episodes have
    none. With non-idle ``ranges`` (DROID; the loader's ``filters``; keep ranges under ``--from-cache``)
    the loader's reach also lies inside ONE run [s, e): ``s ≤ t`` and ``t + max(reach, window − 1) < e``;
    an episode without a run has none. ``tail_pad_min_rows`` m (the loader's ``data.tail_pad``): t is
    valid iff s ≤ t ≤ min(e − m, length − tail − m + 1) per run (the whole episode without ranges) and the
    real action rows end at min(e, length − tail)."""
    from data.lerobot_mixture import window_bases

    bl = {int(e) for e in blacklist}
    span = int(window) - 1 if reach is None else max(int(reach), int(window) - 1)
    rule = dict(min_delta=0, max_delta=span, max_action_delta=int(window) - 1, tail_invalid=int(tail),
                tail_pad_min_rows=tail_pad_min_rows)
    lo: list[int] = []
    nv: list[int] = []
    a_end: list[int] = []
    for ep, start, length in zip(eps["episode_index"].tolist(), eps["start"].tolist(), eps["length"].tolist(),
                                 strict=True):
        if ep in bl:
            continue
        for run in ([None] if ranges is None else ranges.get(ep, ())):
            a, b, e = window_bases(length, run, **rule)          # starts a … b − 1, run end e
            if b > a:
                lo.append(start + a)
                nv.append(b - a)
                a_end.append(start + min(e, length - int(tail)))
    return np.asarray(lo, np.int64), np.asarray(nv, np.int64), np.asarray(a_end, np.int64)


def chunk_segments(eps: np.ndarray, window: int, tail: int, blacklist: Iterable[int] = (),
                   ranges: Mapping[int, Iterable[tuple[int, int]]] | None = None,
                   reach: int | None = None, *, tail_pad_min_rows: int | None = None,
                   ) -> tuple[np.ndarray, np.ndarray]:
    """``chunk_runs`` without the real action end rows: (first start row [M], number of starts [M])."""
    lo, nv, _end = chunk_runs(eps, window, tail, blacklist, ranges, reach, tail_pad_min_rows=tail_pad_min_rows)
    return lo, nv


def sample_starts(lo: np.ndarray, nv: np.ndarray, q: int, rng: np.random.Generator) -> np.ndarray:
    """``q`` distinct window starts (cache rows, sorted), uniform over every start of the segments
    ``(lo, nv)``; all of them, and no draw from ``rng``, when ``q`` reaches their count."""
    return sample_segment_starts(lo, nv, q, rng)[0]


def sample_segment_starts(lo: np.ndarray, nv: np.ndarray, q: int,
                          rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``sample_starts`` + the segment of each start: (starts [q], segment index [q]), sorted by start."""
    total = int(nv.sum())
    o = np.arange(total, dtype=np.int64) if q >= total else np.sort(rng.choice(total, size=q, replace=False))
    cum = np.cumsum(nv)
    i = np.searchsorted(cum, o, side="right")
    starts = lo[i] + o - (cum[i] - nv[i])
    order = np.argsort(starts, kind="stable")
    return starts[order], i[order]


def _one_chunk_group(group: str, members: list[OxeSpec], selected: set[str], out_dir: Path, cache_dir: Path,
                     args: argparse.Namespace, sha: str, now: str, keep: KeepRanges | None = None) -> list[str]:
    """Chunk-relative action stats of ``group`` from its members' current caches →
    ``u80/chunk/<group>.json``; returns the errors (selected members without a current cache).

    Members as in pass 2 (``_one_group``: a selected member without a current cache is an error,
    any other one is left out with a warning). Windows: ``chunk_runs`` per member (the loader's
    valid bases for a max delta of ``--chunk-reach``, default W), at most
    ``--chunk-max-windows`` per group split ∝ each member's valid starts, one
    ``default_rng(CHUNK_SEED)`` over the members in name order. Rows: ``chunk_actions`` with the
    member's ``chunk_rule`` at every window position 0 … W − 1 (``CHUNK_BATCH`` windows per call),
    non-finite rows dropped. ``action`` / ``rot6d_varies``: ``derive_chunk_stats`` — q01 / q99 /
    mean / std of a dim over the rows of members where it is live (``_member_live``, as pass 2;
    RoboCasa has no static liveness: every row), min / max over every row; rot6d(R_j) per arm.

    ``--tail-pad`` (``chunk_tail_pad``: the loader's ``data.tail_pad`` m): the starts follow the padded
    rule and only a window's real action rows (position j < the run's real action end − t) enter the
    stats. The span rows past that end are read clipped to the last real action row (never another
    episode's rows) and dropped: every chunk rule is causal in the position (row j reads span rows 0 … j
    only), so the clipped rows never reach a real one. Without it every position of every window is real.

    ``keep`` (``--from-cache``): each member's keep ranges replace its non-idle ranges, so a window start
    lies inside ONE keep run (the loader's base rule under ``keep_ranges``); members without usable keep
    ranges are left out (``_keep_member``) and fail the run even when not selected (``_no_keep_errors``); the
    JSON records ``keep_digests``."""
    from data.lerobot_mixture import load_filters

    W, reach, pad = int(args.chunk_window), chunk_reach(args), chunk_tail_pad(args)
    errors: list[str] = []
    lays = {m.name: layout(m) for m in members}
    shape = {m.name: (lays[m.name]["adapter"], lays[m.name]["action_width"], lays[m.name]["state_width"],
                      lays[m.name].get("hand_dof"), lays[m.name].get("has_base")) for m in members}
    if len(set(shape.values())) > 1:
        raise ValueError(f"members disagree on (adapter, widths, hand_dof, has_base): {sorted(set(shape.values()))}")
    usable: list[tuple[OxeSpec, Path, int, np.ndarray, np.ndarray, np.ndarray]] = []
    missing, stale, nonidle, no_keep = [], [], [], []
    digests: dict[str, str] = {}
    for m in members:
        cdir = cache_dir / "u80" / m.name
        why = None
        kr = None
        if not (cdir / "meta.json").is_file():
            why = "no cache"
            missing.append(m.name)
        else:
            meta = json.loads((cdir / "meta.json").read_text())
            if (meta.get("transform_version") != U80_TRANSFORM_VERSION
                    or meta.get("fingerprint") != lays[m.name]["fingerprint"]):
                why = (f"stale cache (fingerprint {meta.get('fingerprint')!r} != {lays[m.name]['fingerprint']!r}, "
                       f"transform {meta.get('transform_version')!r}): rebuild it")
                stale.append(m.name)
            elif keep is not None:
                try:
                    kr, digests[m.name] = _keep_member(m, cdir, meta, out_dir, keep)
                except (FileNotFoundError, ValueError) as e:
                    why = f"keep ranges: {e}"
                    no_keep.append(m.name)
        if why is not None:
            if m.name in selected:
                print(f"  [ERROR] chunk group {group}: member {m.name}: {why}; left out", flush=True)
                errors.append(m.name)
            continue
        ranges, blacklist = load_filters(m, out_dir, require=False, keep=kr)
        if ranges is not None:
            nonidle.append(m.name)
        elif m.require_nonidle:
            print(f"  [warn] {m.name}: non-idle ranges not found under {out_dir}; chunk windows use ALL frames",
                  flush=True)
        lo, nv, a_end = chunk_runs(np.load(cdir / "episodes.npy"), W, int(meta.get("action_tail_invalid") or 0),
                                   blacklist, ranges, reach=reach, tail_pad_min_rows=pad)
        usable.append((m, cdir, int(meta["n_rows"]), lo, nv, a_end))
    if missing or stale or no_keep:
        print(f"  [warn] chunk group {group}: {len(missing)} member(s) without a cache, {len(stale)} stale, "
              f"{len(no_keep)} without usable keep ranges, left out (first: {(missing + stale + no_keep)[:5]})",
              flush=True)
    errors += _no_keep_errors(f"chunk:{group}", group, no_keep, selected)
    if not usable:
        raise ValueError(f"no member of group {group!r} has a current cache")
    n_elig = [int(u[4].sum()) for u in usable]
    total = int(sum(n_elig))
    if total == 0:
        raise ValueError(f"group {group!r}: no valid window of {W} rows in any member cache")
    cap = int(args.chunk_max_windows)
    rng = np.random.default_rng(CHUNK_SEED)
    pos = np.arange(W, dtype=np.int64)
    X, seg, member_windows = [], [], {}
    for j, ((m, cdir, n_rows, lo, nv, a_end), ne) in enumerate(zip(usable, n_elig, strict=True)):
        q = ne if total <= cap else (cap * ne) // total
        starts, s_seg = sample_segment_starts(lo, nv, q, rng)
        end = a_end[s_seg]                                        # [n] real action rows of start t: t … end − 1
        act = np.load(cdir / "action.npy", mmap_mode="r")
        st = np.load(cdir / "state.npy", mmap_mode="r")
        if act.shape[0] != n_rows or st.shape[0] != n_rows:
            raise ValueError(f"{cdir}: arrays have {act.shape[0]} / {st.shape[0]} rows, meta says {n_rows}")
        x = np.empty((len(starts), W, int(lays[m.name]["action_width"])), np.float32)
        for b in range(0, len(starts), CHUNK_BATCH):
            # [B, W] contiguous span rows t … t + W − 1; tail-padded rows past the real ones re-read the last
            # real row (dropped below; without --tail-pad every row is real and nothing is clipped)
            idx = np.minimum(starts[b:b + CHUNK_BATCH, None] + pos, end[b:b + CHUNK_BATCH, None] - 1)
            x[b:b + CHUNK_BATCH] = chunk_actions(m, act[idx], st[idx], pos)
        real = starts[:, None] + pos < end[:, None]               # [n, W]; all True without --tail-pad
        x = x[real]
        X.append(x)
        seg.append(np.full(len(x), j, np.int32))
        member_windows[m.name] = {"rows": n_rows, "eligible": ne, "sampled": int(len(starts)),
                                  "action_rows": int(len(x))}
        del act, st
    x, sg = np.concatenate(X), np.concatenate(seg)
    del X, seg
    fin = np.isfinite(x).all(1)
    non_finite = int((~fin).sum())
    if non_finite:
        x, sg = x[fin], sg[fin]
        print(f"  [warn] chunk group {group}: {non_finite:,d} non-finite chunk rows excluded from the stats",
              flush=True)
    if not len(x):
        raise ValueError(f"group {group!r}: no finite chunk rows")
    first = usable[0][0]
    lay = lays[first.name]
    kind = lay["adapter"]
    # Per-dim quantile rows: members where the dim is live (the per-step liveness: a chunk row keeps the
    # per-step column order, and a dead per-step dim is dead in every chunk row).
    LA = np.stack([_member_live(m, lays[m.name], out_dir)[0] if "action_live" in lays[m.name]
                   else np.ones(int(lays[m.name]["action_width"]), bool) for m, *_ in usable])

    def a_rows(d: int) -> np.ndarray | None:
        return None if LA[:, d].all() else LA[sg, d]

    names = (list(lay["action_names"]) if kind == "bimanual" else list(ACTION_COMPACT_NAMES) if kind == "arm"
             else [f"lerobot12_{i}" for i in range(x.shape[1])])
    payload = {
        "schema_version": CHUNK_STATS_SCHEMA_VERSION, "group": group, "action_space": "u80",
        "transform_version": U80_TRANSFORM_VERSION, "window": W, "reach": reach,
        "adapter": lay["adapter"], "action_width": int(lay["action_width"]), "action_names": names,
        "rules": {m.name: u80_source(m.name).chunk_rule for m, *_ in usable},
        "members": {m.name: lays[m.name]["fingerprint"] for m, *_ in usable},
        "members_missing": missing, "members_stale": stale, "nonidle_ranges": nonidle,
        "member_windows": member_windows,
        "windows_eligible": total, "windows_sampled": int(sum(w["sampled"] for w in member_windows.values())),
        "max_windows": cap, "seed": CHUNK_SEED,
        "rows": int(x.shape[0]), "non_finite_rows": non_finite,
        "quantile_rows": {"action": [len(x) if (r := a_rows(d)) is None else int(np.count_nonzero(r))
                                     for d in range(x.shape[1])]},
        "tail_pad": pad is not None, "tail_pad_min_rows": pad,
        "valid_start_rule": ("t + reach <= length - 1 and t + W - 1 <= length - 1 - action_tail_invalid (the "
                             "loader's valid bases for a max delta of reach); non-idle runs [s, e): s <= t and "
                             "t + max(reach, W - 1) < e; blacklisted episodes out" if pad is None else
                             "tail_pad (data.lerobot_mixture.window_bases): per run [s, e) (the episode without "
                             "runs) s <= t <= min(e - m, length - action_tail_invalid - m + 1), m = "
                             "tail_pad_min_rows; blacklisted episodes out"),
        "quantile_rows_rule": ("chunk rows of every sampled window at every position 0 ... W - 1" if pad is None
                               else "chunk rows of every sampled window at its REAL positions j < min(e, length - "
                                    "action_tail_invalid) - t (the loader's unmasked action rows; padded rows "
                                    "never enter)")
                              + "; q01 / q99 / mean / std of a dim over the rows of members where it is live "
                                "(layout action_live AND the member's own pass-1 range); min / max over every "
                                "row; a dim with no live row uses every row",
        **derive_chunk_stats(first, x, a_rows=a_rows),        # action, rot6d_varies
        "created": now, "git_sha": sha,
    }
    if keep is not None:
        payload.update(_keep_fields(keep, digests, no_keep, "window starts: the reach inside ONE keep run of the "
                                    "member (its keep ranges replace any non-idle ranges: nonidle_ranges lists "
                                    "every member)"))
    out = chunk_stats_path(out_dir, group)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(f"  wrote u80/chunk/{out.name:<45s} members={len(usable):>4d} windows={payload['windows_sampled']:>8,d} "
          f"(of {total:,d} valid) rows={x.shape[0]:,d} rules={sorted(set(payload['rules'].values()))}", flush=True)
    return errors


def chunk_reach(args: argparse.Namespace) -> int:
    """The loader's max delta over video / state / action that bounds a window start (``--chunk-reach``;
    default W: the oxe_u80 video deltas 0 … 32 reach one row past the last action delta W − 1 = 31)."""
    r = getattr(args, "chunk_reach", None)
    return int(args.chunk_window) if r is None else int(r)


def chunk_tail_pad(args: argparse.Namespace) -> int | None:
    """The loader's ``data.tail_pad_min_rows`` under ``--tail-pad`` (``--tail-pad-min-rows``), else None."""
    return int(args.tail_pad_min_rows) if getattr(args, "tail_pad", False) else None


def _chunk_job(job: tuple) -> list[str]:
    """One group of pass 3 (a pool task): its errors, or ``chunk:<group>`` when it fails."""
    group, members, selected, out_dir, cache_dir, args, sha, now, keep = job
    try:
        return _one_chunk_group(group, members, selected, out_dir, cache_dir, args, sha, now, keep=keep)
    except Exception:  # noqa: BLE001 — one group never stops the others
        print(f"  [ERROR] chunk group {group}:\n{traceback.format_exc()}", flush=True)
        return [f"chunk:{group}"]


def _chunk_stats(selected: list[OxeSpec], out_dir: Path, cache_dir: Path, args: argparse.Namespace,
                 sha: str, now: str, keep: KeepRanges | None = None) -> list[str]:
    """Pass 3: every stats group of the selected specs (singletons and legacy specs included) →
    ``u80/chunk/<group>.json`` over all of its registry members' current caches; groups run in
    parallel over ``--workers`` processes (each group's draw is seeded on its own)."""
    by_group: dict[str, list[OxeSpec]] = {}
    for s in ALL_SPECS.values():
        by_group.setdefault(stats_group_of(s), []).append(s)
    for s in selected:                                    # a selected spec missing from ALL_SPECS (tests)
        if s not in by_group.setdefault(stats_group_of(s), []):
            by_group[stats_group_of(s)].append(s)
    groups = list(dict.fromkeys(stats_group_of(s) for s in selected))
    pad = chunk_tail_pad(args)
    print(f"chunk stats for {len(groups)} group(s) → {out_dir / 'u80' / 'chunk'} (window {args.chunk_window}, "
          f"reach {chunk_reach(args)}, ≤ {args.chunk_max_windows:,d} windows each, seed {CHUNK_SEED}"
          + ("" if pad is None else f", tail_pad min rows {pad}: real action rows only") + ")", flush=True)
    names = {s.name for s in selected}
    jobs = [(g, sorted(by_group[g], key=lambda m: m.name), names, out_dir, cache_dir, args, sha, now, keep)
            for g in groups]
    nw = min(int(args.workers), len(jobs))
    if nw > 1:
        with mp.get_context("fork").Pool(nw) as pool:
            return [e for errs in pool.imap_unordered(_chunk_job, jobs) for e in errs]
    return [e for job in jobs for e in _chunk_job(job)]


# ----------------------------------------------------------------------------- #
# --from-cache: per-spec stats over the keep ranges, from the existing caches     #
# ----------------------------------------------------------------------------- #

FROM_CACHE_RULE = ("cache rows inside the spec's keep ranges (<keep-dir>/<spec>.json; an episode absent from it "
                   "has none), blacklisted episodes out for every adapter kind (what the loader samples; raw pass 1 "
                   "drops them on the bimanual path only); action rows also without each episode's last "
                   "action_tail_invalid rows; bimanual: non-finite rows out (as pass 1); the descriptive fields "
                   "(fps, robot_type, cams, n_episodes_total, episode_length, cache descriptors) are the source "
                   "build's")
_FROM_CACHE: dict[str, Any] = {}                      # the pass-1 context, inherited by the fork workers


def _one_spec_from_cache(spec: OxeSpec, out_dir: Path, cache_dir: Path, src_dir: Path, keep: KeepRanges,
                         sha: str, now: str) -> str:
    """``u80/<spec>.json`` over the kept cache rows of ``spec`` (``FROM_CACHE_RULE``); returns the log line.

    The payload is the source build's per-spec JSON (``src_dir``) with the derived blocks (``derive_stats``:
    action / state / rot_norm_q99 / rot6d_varies), ``n_rows`` / ``n_episodes`` (episodes with a kept state
    row) / ``n_action_rows`` / ``aperture_open_fraction`` recomputed as pass 1 computes them, plus
    ``keep_digest`` and a ``keep`` record. Raises on a missing / stale cache, source JSON or keep file."""
    from data.lerobot_mixture import load_filters

    src = u80_source(spec.name)
    lay = layout(spec)
    cdir = cache_dir / "u80" / spec.name
    if not (cdir / "meta.json").is_file():
        raise FileNotFoundError(f"no u80 cache at {cdir}")
    meta = json.loads((cdir / "meta.json").read_text())
    if meta.get("transform_version") != U80_TRANSFORM_VERSION or meta.get("fingerprint") != lay["fingerprint"]:
        raise ValueError(f"stale cache {cdir} (fingerprint {meta.get('fingerprint')!r} != {lay['fingerprint']!r}, "
                         f"transform {meta.get('transform_version')!r}): rebuild it (pass 1)")
    base_p = stats_path(src_dir, spec.name)
    if not base_p.is_file():
        raise FileNotFoundError(f"no pass-1 stats JSON at {base_p} (--source-stats-dir): the descriptive fields "
                                "come from it")
    base = json.loads(base_p.read_text())
    if base.get("fingerprint") != lay["fingerprint"] or base.get("transform_version") != U80_TRANSFORM_VERSION:
        raise ValueError(f"{base_p}: fingerprint {base.get('fingerprint')!r} / transform "
                         f"{base.get('transform_version')!r} != the spec's {lay['fingerprint']!r} / "
                         f"{U80_TRANSFORM_VERSION!r}")
    ranges, digest = keep.read(spec.name)
    eps = np.load(cdir / "episodes.npy")
    keep.check(spec.name, meta, ranges, eps["episode_index"], eps["length"])
    # load_filters reads a missing blacklist file as "no blacklist": every one the spec names must exist here.
    if spec.blacklist and not (out_dir / spec.blacklist).is_file():
        raise FileNotFoundError(f"blacklist file {out_dir / spec.blacklist} missing")
    _, blacklist = load_filters(spec, out_dir, require=False, keep=ranges)
    n = int(meta["n_rows"])
    ok_s, ok_a = _eligible_rows(cdir, meta, blacklist)
    inside = keep_rows(eps, n, ranges)
    ok_s &= inside
    ok_a &= inside
    act = np.load(cdir / "action.npy", mmap_mode="r")
    st = np.load(cdir / "state.npy", mmap_mode="r")
    if act.shape[0] != n or st.shape[0] != n:
        raise ValueError(f"{cdir}: arrays have {act.shape[0]} / {st.shape[0]} rows, meta says {n}")
    bim, arm = src.kind == "bimanual", src.kind == "arm"
    rows_s, rows_a = np.flatnonzero(ok_s), np.flatnonzero(ok_a)
    s = np.asarray(st[rows_s], np.float32)
    a = np.asarray(act[rows_a], np.float32)
    del act, st
    if bim:                                   # pass 1: non-finite rows stay in the cache, out of every stats block
        fs, fa = np.isfinite(s).all(1), np.isfinite(a).all(1)
        rows_s, s, rows_a, a = rows_s[fs], s[fs], rows_a[fa], a[fa]
    if not len(a) or not len(s):
        raise ValueError(f"no kept rows (state {len(s)}, action {len(a)}) inside {keep.path(spec.name)}")
    # episode of each kept state row: blocks are contiguous with rising starts (a 0-length block shares the
    # next one's start; side="right" lands on the non-empty one)
    n_eps = int(np.unique(np.searchsorted(eps["start"].astype(np.int64), rows_s, side="right") - 1).size)
    derived = derive_stats(spec, a, s)
    if bim:
        _check_finite_rot(derived, spec.name)
    payload = dict(base)
    payload.update({**lay, **derived, "n_rows": int(s.shape[0] if bim else a.shape[0]), "n_episodes": n_eps})
    if arm:
        payload["aperture_open_fraction"] = float((a[:, 6] > 0.5).mean()) if lay["action_live"][6] else None
    if bim:
        names = list(lay["action_names"])
        ap = [names.index(f"{t}_aperture") for t in ("armA", "armB")]
        payload["n_action_rows"] = int(a.shape[0])
        payload["aperture_open_fraction"] = ([float((a[:, j] > 0.5).mean()) for j in ap]
                                             if src.hand_dof == 0 and a.shape[0] else None)
    payload["keep_digest"] = digest
    payload["keep"] = {
        "dir": str(keep.dir), "header_sha256": keep.header_sha256,
        "file_sha256": hashlib.sha256(keep.path(spec.name).read_bytes()).hexdigest(),
        "episodes": len(ranges), "runs": int(sum(len(r) for r in ranges.values())),
        "cache_rows": n, "rows_in_ranges": int(inside.sum()),
        "state_rows": int(s.shape[0]), "action_rows": int(a.shape[0]),
        "rule": FROM_CACHE_RULE, "source_stats": str(base_p), "source_created": base.get("created"),
        "source_git_sha": base.get("git_sha"), "source_n_rows": base.get("n_rows"),
        "source_n_episodes": base.get("n_episodes"),
    }
    payload["created"], payload["git_sha"] = now, sha
    out = stats_path(out_dir, spec.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(out)
    return (f"  wrote u80/{out.name:<44s} kept rows={payload['n_rows']:>10,d} of {n:,d} "
            f"({100.0 * payload['n_rows'] / max(n, 1):5.1f} %) eps={n_eps:>7d} of {int(base.get('n_episodes') or 0):,d} "
            f"adapter={src.kind}")


def _from_cache_job(name: str) -> tuple[str, str | None]:
    """One spec of the ``--from-cache`` pass 1 (a pool task): (name, None) or (name, error)."""
    c = _FROM_CACHE
    try:
        print(_one_spec_from_cache(c["specs"][name], c["out_dir"], c["cache_dir"], c["src_dir"], c["keep"],
                                   c["sha"], c["now"]), flush=True)
        return name, None
    except Exception as e:  # noqa: BLE001 — one spec's failure is reported, the others still run
        print(f"  [ERROR] {name}: --from-cache: {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)
        return name, f"{type(e).__name__}: {e}"


def _from_cache(selected: list[OxeSpec], out_dir: Path, cache_dir: Path, src_dir: Path, keep: KeepRanges,
                args: argparse.Namespace, sha: str, now: str) -> list[str]:
    """``--from-cache`` pass 1: ``u80/<spec>.json`` over the kept rows of every selected spec, largest cache
    first, over ``--workers`` fork processes; returns the failed spec names."""
    def rows(s: OxeSpec) -> int:
        p = cache_dir / "u80" / s.name / "meta.json"
        try:
            return int(json.loads(p.read_text()).get("n_rows") or 0)
        except (OSError, ValueError):
            return 0

    order = sorted(selected, key=lambda s: (-rows(s), s.name))
    print(f"from-cache stats for {len(order)} spec(s) → {out_dir / 'u80'} (caches {cache_dir / 'u80'}, keep ranges "
          f"{keep.dir}, header sha256 {keep.header_sha256[:12]}, source stats {src_dir})", flush=True)
    _FROM_CACHE.clear()
    _FROM_CACHE.update(out_dir=out_dir, cache_dir=cache_dir, src_dir=src_dir, keep=keep, sha=sha, now=now,
                       specs={s.name: s for s in selected})
    t0 = time.time()
    names = [s.name for s in order]
    nw = min(int(args.workers), len(names))
    if nw > 1:
        with mp.get_context("fork").Pool(nw) as pool:
            res = []
            for i, r in enumerate(pool.imap_unordered(_from_cache_job, names), 1):
                res.append(r)
                if i % 50 == 0 or i == len(names):
                    print(f"  [{i}/{len(names)}] {time.time() - t0:.0f}s", flush=True)
    else:
        res = [_from_cache_job(n) for n in names]
    return sorted(n for n, err in res if err is not None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oxe-root", type=Path, default=os.environ.get("OXE_ROOT") or None, help="default $OXE_ROOT")
    ap.add_argument("--robocasa-root", type=Path, default=None,
                    help="root holding robocasa365/<split> (default $ROBOCASA_ROOT, else "
                         "<oxe-root>/robocasa_lerobot_av1, as configs/data/oxe_gam.yaml)")
    ap.add_argument("--robocoin-root", type=Path, default=os.environ.get("ROBOCOIN_ROOT") or None,
                    help="RoboCOIN v3 repos (source robocoin; default $ROBOCOIN_ROOT, else <oxe-root>/robocoin/v3)")
    ap.add_argument("--agibot-root", type=Path, default=None,
                    help="AgiBot griffin tasks (source agibot; default "
                         "<oxe-root>/griffinlabs/AgiBot-World-Beta-no-torso-movement/tasks)")
    ap.add_argument("--agibot-dex-root", type=Path, default=None,
                    help="AgiBot dex tasks (source agibot_dex; default <oxe-root>/agibot_dex_lerobot/tasks)")
    ap.add_argument("--robotwin-root", type=Path, default=None,
                    help="RoboTwin 2.0 LeRobot v3 conversions (source robotwin; no default)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default <oxe-root>/_stats")
    ap.add_argument("--action-space", default="eef_delta7", choices=list(ACTION_DIM))
    ap.add_argument("--datasets", nargs="+", default=["gam_all"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-files", type=int, default=None, help="debug: cap data files per dataset")
    ap.add_argument("--window", type=int, default=30, help="loader window (steps) for the usable-episode count")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-cache", action="store_true", help="statistics JSON only, no canonical cache")
    ap.add_argument("--group-stats", action="store_true",
                    help="u80: after pass 1, pooled stats per stats group of the selected datasets "
                         "(more than one member, or bimanual) → <out-dir>/u80/groups/<group>.json")
    ap.add_argument("--group-stats-only", action="store_true",
                    help="u80: skip pass 1 and pool the existing caches (implies --group-stats)")
    ap.add_argument("--group-max-rows", type=int, default=10_000_000,
                    help="rows sampled per group, split across members in proportion to their rows")
    ap.add_argument("--chunk-stats", action="store_true",
                    help="u80: chunk-relative action stats per stats group of the selected datasets from "
                         "the EXISTING caches → <out-dir>/u80/chunk/<group>.json, each member under its own "
                         "chunk_rule (chain | offset | chain_xyz | robocasa_goal, data/u80_space.py); never runs "
                         "pass 1 (with --group-stats-only, pass 2 runs first)")
    ap.add_argument("--chunk-window", type=int, default=32,
                    help="window W = the loader's max action delta + 1 (rows per sampled window)")
    ap.add_argument("--chunk-reach", type=int, default=None,
                    help="the loader's max delta over video / state / action (Source.max_delta): a window start t "
                         "needs t + reach <= length - 1, as the loader's valid bases (default: --chunk-window, "
                         "the oxe_u80 video reach 32 = max action delta + 1)")
    ap.add_argument("--chunk-max-windows", type=int, default=200_000,
                    help="windows sampled per group, split across members in proportion to their valid starts")
    ap.add_argument("--tail-pad", action="store_true",
                    help="chunk pass (--chunk-stats / --from-cache): the loader's data.tail_pad: window starts "
                         "follow the padded rule (data.lerobot_mixture.window_bases) and only the real action rows "
                         "of each window enter the stats; needs --tail-pad-min-rows")
    ap.add_argument("--tail-pad-min-rows", type=int, default=None,
                    help="--tail-pad: the loader's data.tail_pad_min_rows m (a start needs its first m rows inside "
                         "its run and m - 1 real action rows; 2 <= m <= max(reach, W - 1) + 1)")
    ap.add_argument("--from-cache", action="store_true",
                    help="u80: per-spec, group and chunk stats over the cache rows inside each spec's keep "
                         "ranges, from the EXISTING caches under <out-dir>/canonical (no raw read, no cache "
                         "written) → <out-dir>/u80/{<spec>,groups/<group>,chunk/<group>}.json with keep digests")
    ap.add_argument("--keep-dir", type=Path, default=None,
                    help="--from-cache: the keep files (<spec>.json + _header.json; default <out-dir>/keep)")
    ap.add_argument("--source-stats-dir", type=Path, default=None,
                    help="--from-cache: the build whose per-spec JSONs give the descriptive fields (fps, robot_type, "
                         "cams, ...; default: the keep header's stats_dir); never written, must not be --out-dir")
    args = ap.parse_args(argv)
    group_pass = args.group_stats or args.group_stats_only
    if group_pass and args.action_space != "u80":
        ap.error("--group-stats / --group-stats-only need --action-space u80")
    if args.group_max_rows < 1:
        ap.error("--group-max-rows must be >= 1")
    if args.chunk_stats:
        if args.action_space != "u80":
            ap.error("--chunk-stats needs --action-space u80")
        if args.group_stats and not args.group_stats_only:
            ap.error("--chunk-stats reads the existing caches and never runs pass 1: build them first "
                     "(pass 1 + --group-stats), then run --chunk-stats (or --group-stats-only --chunk-stats)")
    if args.chunk_stats or args.from_cache:
        if args.chunk_reach is not None and args.chunk_reach < args.chunk_window - 1:
            ap.error("--chunk-reach (the loader's max delta) must be >= --chunk-window - 1 (the max action delta)")
        if args.chunk_window < 1 or args.chunk_max_windows < 1:
            ap.error("--chunk-window and --chunk-max-windows must be >= 1")
    if args.tail_pad or args.tail_pad_min_rows is not None:
        if not (args.chunk_stats or args.from_cache):
            ap.error("--tail-pad applies to the chunk pass: --chunk-stats or --from-cache")
        if not args.tail_pad or args.tail_pad_min_rows is None:
            ap.error("--tail-pad and --tail-pad-min-rows go together (the loader's data.tail_pad / tail_pad_min_rows)")
        span = max(chunk_reach(args), args.chunk_window - 1)
        if not 2 <= args.tail_pad_min_rows <= span + 1:
            ap.error(f"--tail-pad-min-rows must be in [2, max(reach, W - 1) + 1 = {span + 1}] (the loader's "
                     f"check_tail_pad), got {args.tail_pad_min_rows}")
    if args.from_cache:
        if args.action_space != "u80":
            ap.error("--from-cache needs --action-space u80")
        if group_pass or args.chunk_stats:
            ap.error("--from-cache runs the per-spec, group and chunk passes itself: drop --group-stats / "
                     "--group-stats-only / --chunk-stats")
        if args.no_cache or args.skip_existing or args.max_files is not None:
            ap.error("--from-cache reads the existing caches: --no-cache / --skip-existing / --max-files do not apply")
    elif args.keep_dir is not None or args.source_stats_dir is not None:
        ap.error("--keep-dir / --source-stats-dir need --from-cache")

    if args.oxe_root is None and args.out_dir is None:
        ap.error("set --out-dir, or --oxe-root / $OXE_ROOT (default --out-dir: <oxe-root>/_stats)")
    out_dir = args.out_dir or (args.oxe_root / "_stats")
    if not args.from_cache and (is_keep_stats_dir(out_dir) or (out_dir / "canonical").is_symlink()):
        build = cache_build_dir(out_dir)
        ap.error(f"{out_dir} is a versioned stats dir over keep ranges (keep/_header.json or a canonical symlink): its "
                 "stats come from --from-cache only; the legacy passes would replace its kept JSONs and write the "
                 f"caches through canonical into {build}. Rebuild the kept stats with --from-cache --out-dir "
                 f"{out_dir}; build caches / all-row stats with --out-dir {build} (then rerun the keep pass and "
                 "--from-cache)")
    (out_dir / args.action_space).mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "canonical"

    def root(given: Any, sub: str) -> str | None:   # the given root, else <oxe-root>/<sub>; None fails in resolve_root
        return str(given or args.oxe_root / sub) if given or args.oxe_root else None

    roots = {"oxe_root": root(args.oxe_root, "."),
             "robocasa_root": root(args.robocasa_root or os.environ.get("ROBOCASA_ROOT"), "robocasa_lerobot_av1"),
             "robocoin_root": root(args.robocoin_root, "robocoin/v3"),
             "agibot_root": root(args.agibot_root, "griffinlabs/AgiBot-World-Beta-no-torso-movement/tasks"),
             "agibot_dex_root": root(args.agibot_dex_root, "agibot_dex_lerobot/tasks"),
             "robotwin_root": None if args.robotwin_root is None else str(args.robotwin_root)}
    names = args.datasets[0] if len(args.datasets) == 1 else args.datasets
    selected = select_specs(names, args.action_space)
    if args.from_cache:
        keep = KeepRanges(args.keep_dir or (out_dir / "keep"))
        src_raw = args.source_stats_dir or keep.header.get("stats_dir")
        src_dir = Path(src_raw) if src_raw else None
        if src_dir is None or not (src_dir / "u80").is_dir():
            ap.error(f"--from-cache: no source stats dir with u80/ ({src_raw!r}); pass --source-stats-dir")
        if src_dir.resolve() == out_dir.resolve():
            ap.error(f"--from-cache writes {out_dir}: it must not be the source stats dir (its stats stay as built)")
        sha, now = _git_sha(), datetime.now(UTC).isoformat(timespec="seconds")
        t0 = time.time()
        failed_fc = _from_cache(selected, out_dir, cache_dir, src_dir, keep, args, sha, now)
        errors = list(failed_fc)
        errors += _group_stats(selected, out_dir, cache_dir, args, sha, now, skip=set(failed_fc), keep=keep)
        errors += _chunk_stats(selected, out_dir, cache_dir, args, sha, now, keep=keep)
        print(f"done in {time.time() - t0:.0f}s")
        if errors:
            print(f"[ERROR] failed: {errors}")
            return 1
        return 0
    caches_only = args.group_stats_only or args.chunk_stats   # passes 2 / 3 read the existing caches only
    specs = [] if caches_only else list(selected)
    if args.skip_existing:
        specs = [s for s in specs if not (out_dir / args.action_space / f"{s.name}.json").is_file()
                 or not (args.no_cache or (cache_dir / args.action_space / s.name / "meta.json").is_file())]
    if not caches_only:
        print(f"stats for {len(specs)} dataset(s) → {out_dir / args.action_space}"
              + ("" if args.no_cache else f"; cache → {cache_dir / args.action_space}"))

    sha, now = _git_sha(), datetime.now(UTC).isoformat(timespec="seconds")
    t0 = time.time()
    errors, failed, nonfinite = _pass1(specs, roots, out_dir, cache_dir, args, sha, now) if specs else ([], [], {})
    if group_pass:
        errors += _group_stats(selected, out_dir, cache_dir, args, sha, now, skip=set(errors) | set(failed))
    if args.chunk_stats:
        errors += _chunk_stats(selected, out_dir, cache_dir, args, sha, now)
    print(f"done in {time.time() - t0:.0f}s")
    rc = 0
    if nonfinite:
        print(f"[warn] non-finite cache rows in {len(nonfinite)} dataset(s): "
              + ", ".join(f"{k} (action {v['action']:,d}, state {v['state']:,d})" for k, v in nonfinite.items()))
    if failed and args.action_space == "u80":   # legacy spaces keep the historical exit 0
        print(f"[ERROR] no rows for: {failed}")
        rc = 1
    if errors:
        print(f"[ERROR] failed: {errors}")
        rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
