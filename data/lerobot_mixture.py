"""Open X-Embodiment + MimicGen + RoboCasa365 pretraining mixture — map-style.

GAM pretraining protocol (``data/oxe_specs.py`` registry, ``data/action_space.py``
canonical spaces + normalization), served the way every VLA loader checked
serves it (GAM, GR00T, openpi, lerobot): one random-access sample per index.

    MixtureDataset.__getitem__(i)
        src      = schedule[i]                    # GAM: rint(w * epoch_size) slots, shuffled
        ep, base = src.pick(rng)                  # uniform over the source's valid base steps
        columns  = canonical memmap[ep, base + delta]   (see scripts/compute_oxe_action_stats.py)
        frames   = seek + decode one clip per camera (PyAV) | HDF5 slab (MimicGen)

Why map-style: every batch mixes sources and every decoded frame is used, and
random access to a short video window is affordable. The one thing that is NOT affordable per index is a per-episode parquet read
(a v3.0 data file is one row group), hence the canonical row cache.

Sampling: the index fixes the SOURCE (exact shares per epoch); the (episode,
base) pair is drawn from a per-worker RNG stream salted per run (train) so
neither epochs nor resumes replay, or from a per-index RNG (val) so every val
pass sees the same batches.
Val batches are grouped by source (one val source per batch) so the Trainer can
log ``val_src/<name>`` from the batch loss alone.

Stats groups (``OxeSpec.stats_group``): under u80 a spec belongs to ``data.oxe_specs.stats_group_of(spec)``.
Train sources stay one per spec; validation is one source per GROUP. A
singleton group (every legacy spec) has a per-spec split and a plain
``Source``; a multi-spec group pools its members' episodes, draws
``val_episode_fraction`` of them (seeded by the group id) and samples through a
``GroupSource`` (member ∝ its valid steps), so the val loader's ``names`` are
group ids.

Batch contract:

    {
      "video":        {"primary": uint8 [B, T, 3, S, S], "wrist": ...},
      "state":        float32 [B, T, 7]          canonical proprio (normalized)
      "action":       float32 [B, L, A]          A = 7 (eef_delta7) | 8 (joint_pos)
      "action_mask":  bool    [B, L, A]          per-dim loss mask (GAM)
      "view_valid":   bool    [B, n_views]
      "dataset_index": int64  [B]                index into the loader's ``names``
      "group_index":  int64  [B]                index into the ordered stats-group list
                                                 (``MixtureDataset.groups``; = dataset_index
                                                 when every group is a singleton)
      "language":     list of length L_lang of B-tuples of str,
      "episode_index" / "base_index": int64 [B],
      # with lang_encoder set (precomputed frozen-T5 cache, data/lang_cache.py):
      "lang_pooled":  float16 [B, D]             masked-mean encoder state (zeros if invalid)
      "lang_valid":   bool    [B]                False for empty instructions
      # and with lang_tokens = L > 0:
      "lang_tokens":  float16 [B, L, D]          per-token states, zero-padded / truncated to L
      "lang_mask":    bool    [B, L]
      # and with skip_far_frames = E > 0 (the action_seq skip head; build_sources):
      "skip_video":   {view: uint8 [B, E, g, 3, S, S]}, "skip_action": float32 [B, Δ·J, A],
      "skip_action_valid": bool [B, Δ·J], "skip_j": int64 [B, E], "skip_valid": bool [B, E],
      "frame_valid":  bool    [B, T_lat]            # also with tail_pad: latent t inside the run
    }

``action_space: u80`` (``data/u80_space.py``, ``configs/data/oxe_u80.yaml``):
``action`` / ``action_mask`` are ``[B, L, 80]`` (per-source adapters, masked slots
exactly 0), ``state`` is ``[B, T_s, 80]`` + ``state_mask`` ``[B, 80]``, the video
slots are ``{primary, wrist, aux}`` from the u80 camera table, ``language`` is the
per-row task at each language delta, and ``proprio_token: u80`` adds
``lang_proprio`` ``[B, 80]`` (the window's first state row) + ``lang_proprio_mask``.
``language_rows: step`` (u80) swaps in the per-row step text (``step.npy`` →
``steps.json``) where the cache has one, else the episode / task text.
``language_rows: pool`` (``data.lang_cache.LangPool``) draws one text per train sample from the
episode's list, last in ``Source.sample``, and embeds that text; val sources keep the episode text.
``action_frame: chunk`` (u80) reads
the per-step span ``base … base + max(action delta)`` of the action and state caches
and lets ``U80Encoder.action_window`` turn it into chunk-relative arm actions anchored
at the base row, normalized with the chunk stats (``load_u80_chunk_stats``); ``step``
(the function default) is the per-row path.

``video_check``: ``open`` (the function default) stats every episode's files and opens
every mp4 at build time (slow on thousands of files);
``off`` (``configs/data/oxe_u80.yaml``) drops the checked-in known-bad list
(``data/specs/video_audit_1010.json``), stats a few files per source and leaves any other bad clip
to the sample-time retry.

``keep_ranges`` (u80): every spec's windows come from
``<stats_dir>/keep/<spec>.json`` (scripts/data_prep/keep_ranges.py) in place
of its ``nonidle_ranges`` — an episode absent from the file is never sampled, nor split into
val — and its stats must carry the matching keep digest (``--from-cache`` stats over the kept
rows). False (the function default): no keep filter.

``tail_pad`` (OpenWAM's tail padding; ``window_bases``): TRAIN windows may run past the end of their
run and of the episode; padded action rows leave ``action_mask``, ``frame_valid`` [T_lat] marks the real
latents, padded inputs repeat real rows (``Source.sample``). Val windows are fully real (as in
``data.lerobot_robocasa``) and still carry ``frame_valid``, all True. False (the
function default): full windows only.

``grade_past_end`` (no YAML key: ``+data.grade_past_end=64``): on a
tail-padded keep-range build the kept run picks the window's start only; the graded rows go on past its end to
``min(e + n, L)``. Train sources only, never the split or the stats. None (the default): nothing changes.

``weights: windows`` (``configs/data/mixture_u80.yaml``): each train source's weight ∝ its valid
base steps as built (``build_sources``), so every train window start of the mixture is equally likely; the
build log carries the weight and window shares per family and pooled stats group (``weight_summary``).

``drop_evicted_video_cache``: when a worker's CPU decoder
pool (``_DecoderPool``) evicts or clears a decoder, it also closes the decoder's file mapping and drops the
file's page cache (``posix_fadvise(DONTNEED)``); pages a live decoder still maps are never dropped. Samples
are unchanged. False (the function default): the page cache is left alone.

``build_loaders`` is the Hydra ``_target_`` (``configs/data/oxe_gam.yaml``).
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
import zlib
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, get_worker_info

from data.action_space import (
    ACTION_DIM,
    TRANSFORM_VERSION,
    Normalizer,
    action_mask,
    load_stats,
)
from data.lang_cache import LangCache, LangPool, lang_key, model_tag
from data.lerobot_robocasa import _build_episode_records, _crop_hw, _drop_episodes_missing_shards
from data.oxe_specs import (
    ALL_SPECS,
    WINDOW_WEIGHTS,
    OxeSpec,
    family_of,
    mixture_weights,
    resolve_root,
    select_specs,
    stats_group_of,
)
from data.u80_space import (
    JOINT_SOURCES,
    U80_TRANSFORM_VERSION,
    JointSlots,
    KeepRanges,
    KeepRangesMissing,
    U80Encoder,
    cache_rebuild_hint,
    joint_sidecar_dir,
    keep_dir_of,
    layout,
    load_u80_chunk_stats,
    load_u80_joint_stats,
    load_u80_stats,
    u80_source,
)
from utils.image_fit import exact_hw

logger = logging.getLogger("dpc.data.mixture")

DEFAULT_OXE_ROOT = os.environ.get("OXE_ROOT", "")      # "" = unset: build_sources asks for it
# AgiBot roots under oxe_root when not given; RoboCOIN has no default (data.robocoin_root).
DEFAULT_AGIBOT_SUBDIR = "griffinlabs/AgiBot-World-Beta-no-torso-movement/tasks"
DEFAULT_AGIBOT_DEX_SUBDIR = "agibot_dex_lerobot/tasks"
# data.language_rows: the episode / task text, the per-row step text, or one text drawn per
# train sample from the episode's list in <lang cache>/_pool/<spec>.json (val keeps the episode text).
LANGUAGE_ROWS = ("episode", "step", "pool")
# data.action_frame: per-step u80 actions or
# chunk-relative arm actions anchored at the window's base row.
ACTION_FRAMES = ("step", "chunk")
# data.video_check: the build-time media checks. open = stat every episode's data / video
# files (_drop_episodes_missing_shards) and av.open every unique mp4 (drop_episodes_past_video_end);
# off = drop the known-bad list instead and stat a few files per source (probe_media_files).
VIDEO_CHECKS = ("open", "off")
# video_check=off's known-bad list: the 12 episodes a full open pass over the mixture dropped.
# Resolved from this module, never from the cwd (Hydra runs in the run dir).
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO_AUDIT = Path(__file__).resolve().parent / "specs" / "video_audit_1010.json"
MIMICGEN_FPS = 20.0
# Human-readable task text for the MimicGen core tasks (GAM ships a
# task_descriptions.json we do not have; these follow the MimicGen paper).
MIMICGEN_TASKS = {
    "coffee": "pick up the coffee pod, insert it into the coffee machine and close the lid",
    "coffee_preparation": "prepare coffee: place the mug, open the machine, insert the pod and close the lid",
    "hammer_cleanup": "open the drawer, put the hammer inside and close the drawer",
    "kitchen": "turn on the stove, put the pot on the stove, place the bread in the pot, then serve",
    "mug_cleanup": "open the drawer, put the mug inside and close the drawer",
    "nut_assembly": "fit the square nut and the round nut onto their pegs",
    "pick_place": "pick each object and place it into its matching bin",
    "square": "pick up the square nut and fit it onto the peg",
    "stack": "stack the red block on top of the green block",
    "stack_three": "stack the red block on the green block, then the blue block on top",
    "threading": "pick up the needle and thread it through the hole",
    "three_piece_assembly": "assemble the three pieces by stacking them in order",
}
DEFAULT_DELTAS = {
    "video": list(range(0, 30, 3)), "state": list(range(0, 30, 3)),
    "action": list(range(30)), "language": [0],
}


# --------------------------------------------------------------------------- #
# Metadata                                                                    #
# --------------------------------------------------------------------------- #

_EP_COLS = ("episode_index", "length", "data/chunk_index", "data/file_index")


def load_v3_meta_narrow(root: Path, video_keys: list[str]) -> tuple[dict, pd.DataFrame, dict[int, str]]:
    """``info.json`` + the episodes table (ONLY the columns the reader needs) + tasks.

    DROID's per-episode ``meta/episodes`` parquet carries ~300 stats columns
    (3.4 GB / 23 s to read whole); projecting to the 4 + 3·n_cams columns we
    use takes 0.3 s.
    """
    info = json.loads((root / "meta/info.json").read_text())
    files = sorted((root / "meta/episodes").rglob("file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No meta/episodes/**/file-*.parquet under {root}")
    cols = list(_EP_COLS) + [
        f"videos/{k}/{f}" for k in video_keys for f in ("chunk_index", "file_index", "from_timestamp")
    ]
    episodes_df = pd.concat(
        [pq.read_table(str(f), columns=cols).to_pandas() for f in files], ignore_index=True
    )
    return info, episodes_df, load_tasks(root)


def load_tasks(root: Path) -> dict[int, str]:
    """``meta/tasks.parquet`` → {task_index: text}. Handles both the ``task``
    column layout and the pandas string-index layout (``__index_level_0__``)."""
    df = pd.read_parquet(root / "meta/tasks.parquet")
    if "task" not in df.columns:
        df = df.reset_index()
    text_col = "task" if "task" in df.columns else [c for c in df.columns if c != "task_index"][0]
    return {int(ti): str(t) for t, ti in zip(df[text_col], df["task_index"], strict=True)}


def load_filters(spec: OxeSpec, stats_dir: Path, require: bool,
                 keep: dict[int, list[tuple[int, int]]] | None = None,
                 ) -> tuple[dict[int, list[tuple[int, int]]] | None, set[int]]:
    """DROID-style episode filters (GAM): non-idle frame ranges + blacklist.

    ``keep`` (the spec's keep ranges, ``data.u80_space.KeepRanges.read``): returned as the ranges in
    place of ``spec.nonidle_ranges`` (whose file is then not read, nor required); the blacklist is read
    as always. None (default): unchanged."""
    ranges = None
    blacklist: set[int] = set()
    if keep is not None:
        ranges = keep
    elif spec.nonidle_ranges:
        p = stats_dir / spec.nonidle_ranges
        if p.is_file():
            raw = json.loads(p.read_text())
            ranges = {}
            for ep, rr in raw.items():
                parsed = [(int(s), int(e)) for s, e in rr if int(e) > int(s)]
                if parsed:
                    ranges[int(ep)] = parsed
        elif spec.require_nonidle and require:
            raise FileNotFoundError(
                f"{spec.name} requires non-idle ranges at {p}. Run "
                "scripts/compute_droid_nonidle_ranges.py first (or set data.filters=false)."
            )
    if spec.blacklist:
        p = stats_dir / spec.blacklist
        if p.is_file():
            raw = json.loads(p.read_text())
            blacklist = {int(e) for e in (raw.get("episodes", raw) if isinstance(raw, dict) else raw)}
        else:
            logger.warning("%s: episode blacklist %s is missing, no episode is excluded by it", spec.name, p)
    return ranges, blacklist


def _stack_col(df: pd.DataFrame, col: str) -> np.ndarray:
    v = df[col].to_numpy()
    v = np.stack(v) if v.dtype == object else v.reshape(len(v), -1)
    if v.dtype == object:
        # A list-of-list parquet column (AgiBot end.position [2, 3] / orientation
        # [2, 4]): np.stack leaves per-arm arrays inside an object array, which no
        # legacy column ever produced (they raised here) → flatten row-major.
        from data.u80_space import flatten_column

        return np.asarray(flatten_column(df[col].to_numpy(), what=col), dtype=np.float32)
    return np.asarray(v, dtype=np.float32)


def _mimicgen_task(stem: str) -> str:
    name = re.sub(r"_(iiwa|panda|sawyer|ur5e)$", "", stem)
    name = re.sub(r"_[do]\d+$", "", name)
    return MIMICGEN_TASKS.get(name, name.replace("_", " "))


def list_mimicgen_demos(root: Path, split: str = "core") -> list[tuple[str, str, int]]:
    """[(hdf5 path, demo name, n_steps)] over ``<root>/<split>/*.hdf5`` (sorted)."""
    import h5py

    demos: list[tuple[str, str, int]] = []
    for path in sorted((root / split).glob("*.hdf5")):
        with h5py.File(path, "r") as f:
            data = f["data"]
            for name in sorted(data.keys(), key=lambda k: int(k.split("_")[-1])):
                demos.append((str(path), name, int(data[name]["actions"].shape[0])))
    if not demos:
        raise FileNotFoundError(f"No MimicGen demos under {root / split}")
    return demos


# --------------------------------------------------------------------------- #
# Canonical row cache (scripts/compute_oxe_action_stats.py)                   #
# --------------------------------------------------------------------------- #


class CanonicalCache:
    """Memory-mapped unnormalized canonical action/state rows of one dataset
    plus the per-episode (start, length, task) table. Reopened lazily after
    pickling (spawned workers); under fork the maps are inherited.

    u80 two-arm caches add, read from ``meta.json``:
    ``action_tail_invalid`` k (default 0: the last k rows of every episode carry
    no action target, e.g. the realized next-pose arm action of the last row) and
    ``has_step_rows`` (``step.npy`` [N] int32 into ``steps.json``, −1 = no step
    label; loaded lazily, only by ``language_rows: step``) and ``excluded_episodes``
    ({reason: [episode_index, ...]}, default {}: episodes the cache build left out on
    purpose — every copy of a duplicated episode_index, invalid poses — which
    ``build_sources`` drops before its media and cache-consistency checks).
    ``repeated_episodes``: episode indices in more than one block (an older build; only the last
    block is read) — ``build_sources`` refuses a bimanual cache with any, warns for the others."""

    def __init__(self, stats_dir: str | Path, action_space: str, name: str, fingerprint: str | None = None):
        self.dir = Path(stats_dir) / "canonical" / action_space / name
        meta_p = self.dir / "meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(
                f"No canonical cache for {name!r}/{action_space} at {self.dir}. Run:\n"
                f"  {cache_rebuild_hint(stats_dir, action_space, name)}"
            )
        meta = json.loads(meta_p.read_text())
        expected = U80_TRANSFORM_VERSION if action_space == "u80" else TRANSFORM_VERSION
        if meta.get("transform_version") != expected:
            raise ValueError(f"{meta_p}: transform_version {meta.get('transform_version')!r} != "
                             f"{expected!r}; recompute the stats")
        if meta.get("action_space") != action_space:
            raise ValueError(f"{meta_p}: action_space {meta.get('action_space')!r} != {action_space!r}")
        if fingerprint is not None and meta.get("fingerprint") != fingerprint:
            raise ValueError(f"{meta_p}: fingerprint {meta.get('fingerprint')!r} != {fingerprint!r} "
                             "(the u80 adapter changed since the cache was built); recompute the u80 cache")
        self.meta = meta
        self.files: list[str] | None = meta.get("files")
        eps = np.load(self.dir / "episodes.npy")
        self.episode_index = eps["episode_index"].astype(np.int64)
        self._pos = {int(e): i for i, e in enumerate(self.episode_index)}
        # An episode index in more than one block (a cache written before the build refused one):
        # ``_pos`` keeps the last block only. Recorded here; build_sources decides (bimanual: raise).
        self.repeated_episodes: list[int] = []
        if len(self._pos) != len(self.episode_index):
            u, c = np.unique(self.episode_index, return_counts=True)
            self.repeated_episodes = [int(e) for e in u[c > 1]]
        self.start = eps["start"].astype(np.int64)
        self.length = eps["length"].astype(np.int64)
        self.task = eps["task"].astype(np.int64)
        self._action: np.ndarray | None = None
        self._state: np.ndarray | None = None
        # u80 caches carry the per-row task index (task.npy); legacy caches do not.
        self.has_task_rows = bool(meta.get("has_task_rows", False))
        self._task_rows: np.ndarray | None = None
        self.action_tail_invalid = int(meta.get("action_tail_invalid", 0))
        if self.action_tail_invalid < 0:
            raise ValueError(f"{meta_p}: action_tail_invalid {self.action_tail_invalid} < 0")
        self.has_step_rows = bool(meta.get("has_step_rows", False))
        self._step_rows: np.ndarray | None = None
        self._steps: list[str] | None = None
        ex = meta.get("excluded_episodes") or {}
        if not hasattr(ex, "items"):
            raise ValueError(f"{meta_p}: excluded_episodes must map a reason to episode indices, got {ex!r}")
        self.excluded_episodes: dict[str, list[int]] = {str(k): sorted(int(e) for e in (v or ()))
                                                        for k, v in ex.items()}

    # -- lazy maps ---------------------------------------------------------- #
    @property
    def action(self) -> np.ndarray:
        if self._action is None:
            self._action = np.load(self.dir / "action.npy", mmap_mode="r")
        return self._action

    @property
    def state(self) -> np.ndarray:
        if self._state is None:
            self._state = np.load(self.dir / "state.npy", mmap_mode="r")
        return self._state

    @property
    def task_rows(self) -> np.ndarray:
        if self._task_rows is None:
            self._task_rows = np.load(self.dir / "task.npy", mmap_mode="r")
        return self._task_rows

    @property
    def step_rows(self) -> np.ndarray:
        """Per-row index into ``steps`` (int32, −1 = no step label)."""
        if not self.has_step_rows:
            raise ValueError(f"{self.dir}: this cache has no step rows (meta has_step_rows is false)")
        if self._step_rows is None:
            self._step_rows = np.load(self.dir / "step.npy", mmap_mode="r")
        return self._step_rows

    @property
    def steps(self) -> list[str]:
        """The step-text vocabulary (``steps.json``) that ``step_rows`` indexes."""
        if not self.has_step_rows:
            raise ValueError(f"{self.dir}: this cache has no step rows (meta has_step_rows is false)")
        if self._steps is None:
            self._steps = [str(t) for t in json.loads((self.dir / "steps.json").read_text())]
        return self._steps

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_action"] = None
        d["_state"] = None
        d["_task_rows"] = None
        d["_step_rows"] = None
        return d

    def has(self, ep: int) -> bool:
        return int(ep) in self._pos

    def pos(self, ep: int) -> int:
        return self._pos[int(ep)]

    def rows(self, ep: int, idx: np.ndarray) -> np.ndarray:
        return self.start[self.pos(ep)] + idx


class _ConcatRows:
    """``view[idx]`` = the rows ``idx`` of ``base`` with the same rows of ``side`` appended (last axis). Row
    indexing only (an int array, an int or a slice), as the loader indexes ``cache.action`` / ``cache.state``."""

    def __init__(self, base: np.ndarray, side: np.ndarray):
        self.base, self.side = base, side

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.base.shape[0]), int(self.base.shape[1]) + int(self.side.shape[1]))

    def __len__(self) -> int:
        return int(self.base.shape[0])

    def __getitem__(self, idx: Any) -> np.ndarray:
        if isinstance(idx, tuple):
            raise TypeError("_ConcatRows takes a row index only")
        return np.concatenate([np.asarray(self.base[idx]), np.asarray(self.side[idx])], axis=-1)


class JointCanonicalCache(CanonicalCache):
    """A u80 arm cache + its joint side-car (``data.u80_joints``; ``data.u80_space.JointSlots``):
    ``action`` / ``state`` rows carry the commanded / measured joints after the arm columns ([N, 7 + dof] /
    [N, 10 + dof]); every other field is the cache's, which is opened and checked exactly as ``CanonicalCache``
    does. The side-car (``joint_sidecar_dir``: ``q_cmd.npy`` / ``q_meas.npy`` [N, dof] float32, row r = cache row
    r) must have been cut from THIS cache: its meta.json names the cache's fingerprint, created time, row count
    and episodes.npy md5. Its maps are lazy and dropped on pickling, as the cache's are."""

    def __init__(self, stats_dir: str | Path, name: str, joints: JointSlots, fingerprint: str | None = None):
        super().__init__(stats_dir, "u80", name, fingerprint=fingerprint)
        self.joints = joints
        self.joint_dir = joint_sidecar_dir(stats_dir, name)
        meta_p = self.joint_dir / "meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"{name}: no joint side-car at {self.joint_dir} (data.u80_joints); its "
                                    "layout is in the docstring of JointCanonicalCache")
        jm = json.loads(meta_p.read_text())
        par = jm.get("parent") or {}
        md5 = hashlib.md5((self.dir / "episodes.npy").read_bytes()).hexdigest()
        got = (par.get("fingerprint"), par.get("created"), par.get("n_rows"), par.get("episodes_md5"))
        want = (self.meta.get("fingerprint"), self.meta.get("created"), self.meta.get("n_rows"), md5)
        if got != want:
            raise ValueError(f"{meta_p}: the side-car was cut from another {name} cache (fingerprint, created, n_rows, "
                             f"episodes md5 {got} != {want}); rebuild it")
        if int(jm.get("dof", -1)) != joints.dof or jm.get("columns") != {"q_cmd": joints.cmd, "q_meas": joints.meas}:
            raise ValueError(f"{meta_p}: dof {jm.get('dof')!r} / columns {jm.get('columns')!r} != {joints}")
        self._q_cmd: np.ndarray | None = None
        self._q_meas: np.ndarray | None = None

    def _side(self, nm: str) -> np.ndarray:
        x = np.load(self.joint_dir / f"{nm}.npy", mmap_mode="r")
        if x.shape != (int(self.meta["n_rows"]), self.joints.dof):
            raise ValueError(f"{self.joint_dir / nm}.npy: shape {x.shape} != ({self.meta['n_rows']}, {self.joints.dof})")
        return x

    @property
    def q_cmd(self) -> np.ndarray:
        if self._q_cmd is None:
            self._q_cmd = self._side("q_cmd")
        return self._q_cmd

    @property
    def q_meas(self) -> np.ndarray:
        if self._q_meas is None:
            self._q_meas = self._side("q_meas")
        return self._q_meas

    @property
    def action(self) -> _ConcatRows:  # type: ignore[override]
        return _ConcatRows(super().action, self.q_cmd)

    @property
    def state(self) -> _ConcatRows:  # type: ignore[override]
        return _ConcatRows(super().state, self.q_meas)

    def __getstate__(self):
        d = super().__getstate__()
        d["_q_cmd"] = None
        d["_q_meas"] = None
        return d


def _video_duration_s(path: str) -> float | None:
    try:
        with av.open(path) as c:
            s = c.streams.video[0]
            if s.duration is not None and s.time_base is not None:
                return float(s.duration * s.time_base)
            if c.duration is not None:
                return float(c.duration) / 1e6
    except Exception as e:  # noqa: BLE001
        logger.warning("[mixture] could not read duration of %s: %s", path, e)
    return None


def load_video_audit(path: str | Path | None = None) -> tuple[Path, dict[str, set[int]]]:
    """The known-bad list of ``video_check=off``: ``(resolved path, {spec name: {episode_index}})``.

    ``None`` = ``DEFAULT_VIDEO_AUDIT`` (``data/specs/video_audit_1010.json``); a relative path is
    the repo's (``REPO_ROOT``), never the cwd's. Format ``{"header": {...}, "episodes": {spec name:
    [episode_index, ...]}}`` (the meta/episodes index, the build's record key); anything else raises.
    """
    p = DEFAULT_VIDEO_AUDIT if path is None else Path(str(path)).expanduser()
    if not p.is_absolute():
        p = REPO_ROOT / p
    doc = json.loads(p.read_text())
    eps = doc.get("episodes") if isinstance(doc, dict) else None
    if not isinstance(doc, dict) or not isinstance(doc.get("header"), dict) or not isinstance(eps, dict):
        raise ValueError(f"{p}: a video audit is {{\"header\": {{...}}, \"episodes\": {{spec name: "
                         "[episode_index, ...]}}")
    out: dict[str, set[int]] = {}
    for name, ids in eps.items():
        if not isinstance(ids, list) or not all(isinstance(e, int) and not isinstance(e, bool) for e in ids):
            raise ValueError(f"{p}: episodes[{name!r}] must be a list of episode indices, got {ids!r}")
        out[str(name)] = {int(e) for e in ids}
    return p, out


def probe_media_files(root: Path, info: dict, records: dict[int, dict[str, Any]]) -> tuple[list[str], int]:
    """``video_check=off``'s per-source sanity: the data file and every camera's video file of the
    first and the last episode — at most 2 x (1 + cameras) stats per source instead of one per episode
    file, so a source whose files are absent (or a download cut at its tail) still shows at build.
    Returns ``(missing paths, number of paths probed)``."""
    if not records:
        return [], 0
    paths: dict[str, None] = {}
    for ep in dict.fromkeys((min(records), max(records))):
        rec = records[ep]
        paths[str(root / info["data_path"].format(chunk_index=rec["data_chunk"], file_index=rec["data_file"]))] = None
        for key, v in rec["videos"].items():
            paths[str(root / info["video_path"].format(video_key=key, chunk_index=v["chunk"],
                                                       file_index=v["file"]))] = None
    return [q for q in paths if not Path(q).exists()], len(paths)


def drop_episodes_past_video_end(
    root: Path, info: dict, records: dict[int, dict[str, Any]], fps: float, name: str = "",
) -> dict[int, dict[str, Any]]:
    """Drop episodes whose meta window ``[from_ts, from_ts + length/fps)`` ends
    after their mp4 actually ends.

    lerobot/austin_sailor_dataset (v3.0 mirror): meta places episodes 144–145
    at the tail of ``file-000.mp4`` but that file is 1,936 frames shorter than
    the meta claims (they were written to the head of file-001). Sampling them
    raises "No frames decoded" from inside a worker and kills the run. One
    ``av.open`` per unique video file at build time (~4 ms each).
    """
    durations: dict[str, float | None] = {}
    keep: dict[int, dict[str, Any]] = {}
    dropped: list[int] = []
    tol = 1.5 / float(fps)
    for ep, rec in records.items():
        ok = True
        for key, v in rec["videos"].items():
            path = str(root / info["video_path"].format(video_key=key, chunk_index=v["chunk"], file_index=v["file"]))
            if path not in durations:
                durations[path] = _video_duration_s(path)
            dur = durations[path]
            if dur is not None and v["from_ts"] + rec["length"] / float(fps) > dur + tol:
                ok = False
                break
        if ok:
            keep[ep] = rec
        else:
            dropped.append(ep)
    if dropped:
        logger.warning("[mixture] %s: dropped %d episode(s) whose meta window runs past the mp4 end: %s",
                       name, len(dropped), dropped[:8] + (["..."] if len(dropped) > 8 else []))
    return keep


# --------------------------------------------------------------------------- #
# Frames                                                                      #
# --------------------------------------------------------------------------- #


def resize_frames(frames: np.ndarray, size: int, chunk: int = 64) -> np.ndarray:
    """``[L, H, W, 3]`` uint8 → ``[L, size, size, 3]``: antialiased bilinear
    shortest-side resize + center crop — the geometry ``models/encoder.py``'s
    ``_ResizeAndNormalize`` applies, so the in-model resize becomes identity."""
    L, H, W, _ = frames.shape
    if H == size and W == size:
        return frames
    scale = size / min(H, W)
    nh, nw = max(size, round(H * scale)), max(size, round(W * scale))
    top, left = (nh - size) // 2, (nw - size) // 2
    out = np.empty((L, size, size, 3), dtype=np.uint8)
    for i in range(0, L, chunk):
        # uint8 in → torch's vectorized uint8 AA kernel: 0.4 ms vs 6.9 ms per
        # 10 frames for the float path, ≤ 1 level apart after rounding.
        x = torch.from_numpy(np.ascontiguousarray(frames[i:i + chunk])).permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
        out[i:i + chunk] = x[:, :, top:top + size, left:left + size].permute(0, 2, 3, 1).numpy()
    return out


def resize_exact(frames: np.ndarray, hw: tuple[int, int], chunk: int = 64) -> np.ndarray:
    """``[L, H, W, 3]`` uint8 -> ``[L, *hw, 3]``: the whole frame to exactly ``hw``, no crop (``image_size`` as
    ``[H, W]``, utils/image_fit.py). The same uint8 antialiased bilinear kernel as ``resize_frames``, at the target."""
    L, H, W, _ = frames.shape
    if (H, W) == tuple(hw):
        return frames
    out = np.empty((L, *hw, 3), dtype=np.uint8)
    for i in range(0, L, chunk):
        x = torch.from_numpy(np.ascontiguousarray(frames[i:i + chunk])).permute(0, 3, 1, 2)
        x = F.interpolate(x, size=tuple(hw), mode="bilinear", antialias=True, align_corners=False)
        out[i:i + chunk] = x.permute(0, 2, 3, 1).numpy()
    return out


def _open_container(path: str, threads: str) -> tuple[Any, Any]:
    """``threads="none"``: one decoder thread. ``"auto"``: frame threads, capped
    at 4. The cap matters: with ``thread_count=0`` (ffmpeg's default "all
    cores") libdav1d spawns one thread PER CORE PER OPEN DECODER, so many
    workers × cached containers exhaust the pid limit
    (``avcodec_open2: Cannot allocate memory`` / EAGAIN)."""
    container = av.open(path)
    stream = container.streams.video[0]
    if threads == "auto":
        stream.thread_type = "AUTO"
        stream.thread_count = 4
    else:
        stream.thread_type = "NONE"
        stream.thread_count = 1
    return container, stream


def _target_hw(h: int, w: int, size: int | None) -> tuple[int, int]:
    """Shortest side → ``size`` (aspect preserved); (h, w) when size is None."""
    if size is None or (h == size and w == size):
        return h, w
    scale = size / min(h, w)
    return max(size, round(h * scale)), max(size, round(w * scale))


def decode_clip(
    container: Any, stream: Any, timestamps: np.ndarray, size: int | None = None,
) -> np.ndarray:
    """Frames nearest to ``timestamps`` (s) → ``[L, H', W', 3]`` uint8.

    Same seek/nearest-pts matching as ``data.lerobot_droid._decode_frames_at_timestamps``
    with two changes that matter per index: only the L matched frames are
    colour-converted (not every decoded frame in the window), and the
    shortest-side resize to ``size`` rides in that same swscale call
    (yuv420p → rgb24 + scale in one pass; AREA down / BILINEAR up) instead of a
    separate antialiased torch pass (17–30 ms per 2-camera sample). The caller
    center-crops to ``size × size``.
    """
    timestamps = np.asarray(timestamps, dtype=np.float64)
    tb = float(stream.time_base)
    fps = float(stream.average_rate)
    period = max(1, int(round(1.0 / (fps * tb))))
    targets = np.round(timestamps / tb).astype(np.int64)
    earliest, latest = int(targets.min()), int(targets.max())
    container.seek(max(0, earliest - 4 * period), stream=stream, backward=True, any_frame=False)
    tol = period
    frames: list[Any] = []
    pts: list[int] = []
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        if frame.pts > latest + tol:
            break
        if frame.pts >= earliest - tol:
            frames.append(frame)
            pts.append(int(frame.pts))
    if not frames:
        raise RuntimeError(f"No frames decoded in pts window [{earliest}, {latest}] for {container.name!r}")
    pts_arr = np.asarray(pts, dtype=np.int64)
    pos = np.searchsorted(pts_arr, targets)
    pos = np.clip(pos, 0, len(pts_arr) - 1)
    left = np.clip(pos - 1, 0, len(pts_arr) - 1)
    pick = np.where(np.abs(pts_arr[left] - targets) < np.abs(pts_arr[pos] - targets), left, pos)
    h, w = stream.height, stream.width
    nh, nw = _target_hw(h, w, size)
    interp = "AREA" if (nh < h or nw < w) else "BILINEAR"
    out = np.empty((len(targets), nh, nw, 3), dtype=np.uint8)
    cache: dict[int, np.ndarray] = {}
    for i, j in enumerate(pick):
        j = int(j)
        arr = cache.get(j)
        if arr is None:
            f = frames[j]
            if (nh, nw) != (h, w):
                arr = f.reformat(width=nw, height=nh, format="rgb24", interpolation=interp).to_ndarray()
            else:
                arr = f.to_ndarray(format="rgb24")
            cache[j] = arr
        out[i] = arr
    return out


def gpu_resize_crop(fb: torch.Tensor, size: int) -> np.ndarray:
    """``[L, 3, H, W]`` uint8 on the GPU → ``[L, size, size, 3]`` uint8 on the host,
    with the SAME antialiased bilinear shortest-side resize + center crop as
    ``resize_frames`` / the encoder's ``_ResizeAndNormalize`` (encoder parity)."""
    L, _, H, W = fb.shape
    nh, nw = _target_hw(H, W, size)
    x = fb.float()
    if (nh, nw) != (H, W):
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
    top, left = (nh - size) // 2, (nw - size) // 2
    x = x[:, :, top:top + size, left:left + size]
    return x.round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


class _MmapFile:
    """Read-only file-like over an ``mmap`` (``read``/``readinto``/``seek``/``tell``).

    FFmpeg and HDF5 read in small blocks; on a network file system even a
    page-cached ``read()`` costs noticeable kernel time, so decoders and
    MimicGen files are served from a mapping instead (page-cache pages shared
    by every worker, no read syscalls).

    No descriptor is held: CPython's ``mmap`` keeps its own duplicate (released
    with the mapping) and the mapping does not need the original, so the fd is
    closed right after mapping. ``_DecoderPool`` drops evicted decoders without
    calling ``close()`` (unless ``data.drop_evicted_video_cache``, which closes
    the mapping and drops its page cache: ``_DecoderPool._release_mapping``), so
    a held fd would leak one descriptor per eviction, i.e. one per sample-camera once a worker's pool is full on per-episode-mp4
    sources (RoboCOIN, dex)."""

    def __init__(self, path: str):
        import mmap

        self.path = path
        fd = os.open(path, os.O_RDONLY)
        try:
            self.mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
        finally:
            os.close(fd)
        self.size = len(self.mm)
        self.pos = 0

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.pos
        b = self.mm[self.pos:self.pos + size]
        self.pos += len(b)
        return b

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        buf[:n] = self.mm[self.pos:self.pos + n]
        self.pos += n
        return n

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = (off, self.pos + off, self.size + off)[whence]
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.mm.close()

    def tensor(self) -> torch.Tensor:
        """Zero-copy uint8 view of the whole file (torchcodec ``source``)."""
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # "buffer is not writable" — read-only by design
            return torch.frombuffer(self.mm, dtype=torch.uint8)


class _DecoderPool:
    """Per-process LRU of torchcodec decoders, shared by every source.

    One pool per device kind. CUDA: NVDEC allows ≈ 630 concurrent decoder
    sessions per GPU (measured),
    so the cap must be per WORKER, not per source (26 sources × 32 would be 832
    per worker); with 16 workers per rank a cap of 32 keeps a rank ≤ 512
    sessions. CPU (``gpu=None``): a live decoder is 3–7 MB and a warm reopen
    16–47 ms, so the cap is sized to hold a worker's whole file share
    (≈ 1,000 (file, cam) pairs / workers per rank).

    ``drop_cache`` (``data.drop_evicted_video_cache``, set by ``V3Source`` like
    ``capacity``; default False = off): every exit from the pool
    (``get``'s eviction, ``shrink``, ``drop``, ``clear``) goes through ``_evict``,
    which drops the decoder first and then closes its ``_MmapFile`` and
    ``posix_fadvise(DONTNEED)``s the file (``_release_mapping``). Without it an
    evicted decoder's mapping goes away with the decoder but its pages stay in
    the Linux page cache, which can fill the host memory over a long run.
    DONTNEED skips pages that are still mapped, so pages a live
    decoder (this worker's or another's) maps are never dropped; unmapped pages
    of the same file are, and are re-read on the next use. CUDA decoders carry
    no mapping, so the knob only acts on the CPU path. A mapping something still
    references (a live decoder, a kept tensor) is never closed. A refused or
    failed release never reaches the loader: it is logged once per worker process.
    Each worker process also logs its release count and wall time at its 1st,
    1000th, 10,000th, ... drop (``_report_drops``): the positive sign that the knob
    is live, and its cost (see ``_release_mapping``).
    """

    SLOW_RELEASE_US = 1000.0                 # a release over this is counted as slow (cache_drop_slow)

    def __init__(self, capacity: int = 32):
        self.items: OrderedDict[tuple[int | None, str, tuple[int, int] | None], Any] = OrderedDict()
        self.capacity = int(capacity)
        self.ready_gpu: int | None = None
        self.opens = 0
        self.drop_cache = False
        self.cache_drops = 0                 # mappings closed + fadvised (drop_cache only)
        self.cache_drop_failures = 0         # releases that raised (logged once per process)
        self.cache_drop_us_sum = 0.0         # wall time of the successful releases (close + open/fadvise/close), µs
        self.cache_drop_fadvise_us_sum = 0.0  # of which open + fadvise + close of the fresh fd, µs
        self.cache_drop_us_max = 0.0
        self.cache_drop_slow = 0             # releases over SLOW_RELEASE_US
        self._drop_warned_pid: int | None = None
        self._drop_report_pid: int | None = None
        self._drop_report_at = 1             # cache_drops count of this process's next report line

    def get(self, gpu: int | None, path: str, size: tuple[int, int] | None = None):
        """``gpu=None`` → CPU decoder; ``size=(h, w)`` adds torchcodec's in-decoder
        ``Resize`` (swscale bilinear, 0.01 levels from the encoder's antialiased
        torch resize but 3–4 ms per 10 frames; the loader resizes with torch's
        uint8 kernel instead and leaves this for callers that want it)."""
        key = (gpu, path, size)
        dec = self.items.get(key)
        if dec is not None:
            self.items.move_to_end(key)
            return dec
        from torchcodec.decoders import VideoDecoder

        if gpu is not None and self.ready_gpu != gpu:
            torch.cuda.set_device(gpu)
            self.ready_gpu = gpu
        while len(self.items) >= self.capacity:
            self._evict()
        # approximate = seek via the container index (3–53 ms cold open vs
        # 175–340 ms for the exact scan); identical frames on constant-fps files.
        if gpu is None:
            transforms = None
            if size is not None:
                from torchcodec.transforms import Resize

                transforms = [Resize(size)]
            # The file is handed over as a zero-copy tensor over an mmap (see
            # _MmapFile): +4 MB RSS for a 517 MB file, identical frames, no
            # read syscalls. The mapping lives as long as the decoder.
            mf = _MmapFile(path)
            dec = VideoDecoder(mf.tensor(), num_ffmpeg_threads=1, seek_mode="approximate", transforms=transforms)
            dec._dpc_mmap = mf
        else:
            dec = VideoDecoder(path, device=f"cuda:{gpu}", seek_mode="approximate")
        self.items[key] = dec
        self.opens += 1
        if _DEBUG_DECODERS and self.opens % 40 == 0:
            import gc

            alive = sum(1 for o in gc.get_objects() if isinstance(o, VideoDecoder))
            logger.warning("[mixture] pid %d decoder pool %d/%d opens=%d live VideoDecoder objects=%d",
                           os.getpid(), len(self.items), self.capacity, self.opens, alive)
        return dec

    def shrink(self) -> int:
        """Halve the pool after an NVDEC session-creation failure (the per-GPU
        budget depends on codec/resolution mix, not just a session count)."""
        self.capacity = max(2, self.capacity // 2)
        while len(self.items) > self.capacity:
            self._evict()
        return self.capacity

    def drop(self, gpu: int | None, path: str, size: tuple[int, int] | None = None) -> None:
        self._evict((gpu, path, size))

    def clear(self) -> None:
        if not self.drop_cache:
            self.items.clear()
            return
        while self.items:
            self._evict()

    def _evict(self, key: tuple[int | None, str, tuple[int, int] | None] | None = None) -> None:
        """Remove the LRU entry (or ``key``, if present). With ``drop_cache``: drop the
        decoder, then close its mapping and drop the file's page cache. The decoder goes
        first (its C++ side holds the zero-copy tensor that exports the mapping, so the
        mapping cannot close while it lives), and the helper gets only the ``_MmapFile``:
        whether an argument reference outlives the callee's ``del`` is a calling-convention
        detail. Without ``drop_cache`` this is a plain ``popitem`` / ``pop``."""
        if key is None:
            dec = self.items.popitem(last=False)[1]
        else:
            dec = self.items.pop(key, None)
        if not self.drop_cache:
            return
        mf = getattr(dec, "_dpc_mmap", None)
        del dec
        if mf is not None:
            self._release_mapping(mf)

    def _release_mapping(self, mf: _MmapFile) -> None:
        """Close an evicted decoder's mapping, then ``posix_fadvise(DONTNEED)`` the whole
        file through a fresh fd.

        Cost: small when no other process maps the file. In a run, sibling workers often map the same file (worker affinity ignores the
        rank, so worker k of every rank on a node owns the same files; draws outside the
        share and val workers have no affinity at all). On Linux 6.8 a page another
        process maps cannot be evicted, and any such failure sends ``generic_fadvise``
        to ``lru_add_drain_all()`` (a host-wide mutex plus drain work queued on every CPU
        with pending LRU batches) and a second walk of the file's cached pages, i.e. a
        cost per cached page of the whole file (aggregated mp4s run to ~500 MB), not of
        the evicted decoder's share. So each worker
        times its releases (``cache_drop_us_sum`` / ``_max`` / ``_slow``, the fadvise share
        apart: the munmap in ``close()`` is paid without the knob too, at the decoder's
        deletion) and reports them at its 1st, 1000th, 10,000th, ... drop
        (``_report_drops``).

        Only an unreferenced mapping is closed. ``torch.frombuffer`` (``_MmapFile.tensor``,
        the decoder's source) releases its buffer export at once and keeps just a
        reference to the ``mmap`` object, so ``mmap.close()`` never refuses (no
        BufferError) while such a tensor lives: it would unmap memory the tensor still
        points into, and the next read would crash the worker. Every live view therefore
        shows up as an extra reference to ``mf.mm``; with any (the decoder is still alive
        somewhere, or someone kept a tensor) the release is refused, the mapping goes with
        its last reference as without the knob, and that file's pages stay cached.
        Never raises: a refusal or an ``OSError`` (the file is gone, no fadvise) is
        counted and logged once per worker."""
        try:
            extra = sys.getrefcount(mf.mm) - 2           # mf.mm + getrefcount's argument
            if extra > 0:
                raise BufferError(f"{extra} live view(s) still reference the mapping: not closed")
            t0 = time.perf_counter()
            mf.close()
            t1 = time.perf_counter()
            fd = os.open(mf.path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            t2 = time.perf_counter()
            self.cache_drops += 1
        except Exception as e:  # noqa: BLE001 — a page-cache hint must never fail a sample
            self.cache_drop_failures += 1
            if self._drop_warned_pid != os.getpid():         # once per worker (forked children re-arm)
                self._drop_warned_pid = os.getpid()
                logger.warning("[mixture] pid %d: dropping an evicted decoder's page cache failed (%s: %s) for %s; "
                               "that file's pages stay cached (data.drop_evicted_video_cache; warned once per "
                               "worker)", os.getpid(), type(e).__name__, str(e)[:200], mf.path)
            return
        us = (t2 - t0) * 1e6
        self.cache_drop_us_sum += us
        self.cache_drop_fadvise_us_sum += (t2 - t1) * 1e6
        if us > self.cache_drop_us_max:
            self.cache_drop_us_max = us
        if us > self.SLOW_RELEASE_US:
            self.cache_drop_slow += 1
        self._report_drops()

    def _report_drops(self) -> None:
        """One INFO line per worker process at its 1st drop (the knob is live and releasing)
        and at the 1000th, 10,000th, 100,000th, ...: cumulative count, failures, mean
        release and fadvise time, max, and how many took over ``SLOW_RELEASE_US``. A forked
        child re-arms: its first drop reports. Counts inherited from the parent are
        included (normally none: with DataLoader workers the rank process decodes nothing)."""
        pid = os.getpid()
        if self._drop_report_pid != pid:
            self._drop_report_pid = pid
            self._drop_report_at = 1
        n = self.cache_drops
        if n < self._drop_report_at:
            return
        nxt = 1000
        while nxt <= n:
            nxt *= 10
        self._drop_report_at = nxt
        logger.info("[mixture] pid %d page-cache drops: %d (failures %d), release mean %.0f us (fadvise %.0f us), "
                    "max %.0f us, %d over %.0f us (data.drop_evicted_video_cache; next report at %d)",
                    pid, n, self.cache_drop_failures, self.cache_drop_us_sum / n,
                    self.cache_drop_fadvise_us_sum / n, self.cache_drop_us_max, self.cache_drop_slow,
                    self.SLOW_RELEASE_US, nxt)


_DECODERS = _DecoderPool(32)          # cuda (NVDEC sessions)
_CPU_DECODERS = _DecoderPool(512)     # cpu torchcodec
_DEBUG_DECODERS = os.environ.get("DPC_DECODER_DEBUG", "") == "1"


def _torchcodec_usable(path: str) -> bool:
    """Can this build decode ``path`` with torchcodec on the CPU? (the pip
    wheel needs a system FFmpeg 4–7)"""
    try:
        from torchcodec.decoders import VideoDecoder

        VideoDecoder(path, num_ffmpeg_threads=1, seek_mode="approximate").get_frame_at(0)
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("[mixture] torchcodec unusable here (probing %s: %s); cpu decode falls back to pyav",
                       path, str(e)[:200])
        return False


def center_crop(frames: np.ndarray, size: int) -> np.ndarray:
    L, H, W, _ = frames.shape
    if H == size and W == size:
        return frames
    top, left = (H - size) // 2, (W - size) // 2
    return frames[:, top:top + size, left:left + size]


# --------------------------------------------------------------------------- #
# Sources                                                                     #
# --------------------------------------------------------------------------- #


def chunk_window(action_deltas: Any) -> int:
    """W = max(action delta) + 1: the rows of the per-step span ``base … base + max(d)``
    that ``action_frame=chunk`` reads, and the ``window`` its
    chunk stats must be built for. The action deltas must be non-empty and sorted with
    d_0 ≥ 0, so the span holds every action row and the anchor (row 0 = the base)."""
    d = np.asarray(action_deltas, dtype=np.int64).reshape(-1)
    if d.size == 0:
        raise ValueError("action_frame=chunk needs action deltas (modality_configs.action)")
    if int(d[0]) < 0 or bool(np.any(np.diff(d) < 0)):
        raise ValueError(f"action_frame=chunk needs sorted action deltas with d_0 >= 0 (the chunk is "
                         f"anchored at the base row), got {d.tolist()}")
    return int(d[-1]) + 1


# data.tail_pad (OpenWAM's tail padding, as tail_pad of data.lerobot_robocasa): a
# window may run past the end of its run [s, e) (the kept run, or the whole episode [0, L)) and past the
# episode; a base needs only its first m = tail_pad_min_rows rows inside the run and its first m − 1 action
# rows real. m = 17 on the 65-row u80 window (17 frames at stride 4, encoder temporal_group 4 → 5 latents,
# K = 16 actions per latent step): rows b … b + 16 real = latent 1 real and its 16 actions real; frame 0 is
# pinned clean (pin_z0_clean) and carries no latent loss, so a window real only at frame 0 trains nothing.
# OpenWAM's own rule (one real action) is m = 2.
# data.grade_past_end (a DROID grading rule): the run only picks the start. Any b inside [s, e) starts a
# window (openpi's start filter: not in an idle row, not in the trim before an idle zone) and the graded rows go on
# past e to min(e + n, L); n = 64 on the 65-row window is no cap at all, only the episode end cuts a window.
def window_bases(length: int, run: tuple[int, int] | None, *, min_delta: int, max_delta: int,
                 max_action_delta: int, tail_invalid: int = 0,
                 tail_pad_min_rows: int | None = None,
                 grade_past_end: int | None = None) -> tuple[int, int, int]:
    """The window rule: ``(lo, hi, end)``, the valid bases ``lo ≤ b < hi`` of one run ``[s, e)`` of an
    episode of ``length`` rows (``run`` None = the whole episode ``[0, length)``) and the run end
    ``end = min(e, length)``. ``hi ≤ lo``: no base. The ONE copy of the rule: ``Source._build_valid``,
    ``_usable_episodes`` (the u80 val split) and the chunk stats pass (``scripts/compute_oxe_action_stats.py``
    ``chunk_runs``) all call it.

    ``tail_pad_min_rows`` None (full windows): every modality's rows ``b + min_delta … b +
    max_delta`` lie inside the run and the episode, and with ``tail_invalid`` k > 0 (the cache's
    ``action_tail_invalid``) the last action row ``b + max_action_delta ≤ length − 1 − k``.

    ``tail_pad_min_rows`` m (``data.tail_pad``; deltas ≥ 0 and 2 ≤ m ≤ max_delta + 1, ``check_tail_pad``):
    b is valid iff ``s ≤ b``, ``b + m ≤ e`` and ``b + m − 1 ≤ length − k``, i.e. bases s … min(e − m,
    length − k − m + 1). The rest of the window is padding, left out of the loss (``Source.sample``).

    ``grade_past_end`` n (``data.grade_past_end``, needs m and n ≥ m − 1, ``check_grade_past_end``): b is valid iff
    ``s ≤ b < e``, ``b + m ≤ length`` and ``b + m − 1 ≤ length − k``, i.e. bases s … min(e − 1, length − m, length −
    k − m + 1), and the third value is the GRADED end ``min(e + n, length)``: what ``Source.sample`` masks and marks
    ``frame_valid`` against. A run that reaches the episode end (run None included) gives exactly the rule without n.
    Train sources only: ``_usable_episodes`` and the chunk stats pass never pass it."""
    k = int(tail_invalid)
    s, e = (0, int(length)) if run is None else (int(run[0]), min(int(run[1]), int(length)))
    if grade_past_end is not None and tail_pad_min_rows is None:
        raise ValueError(f"grade_past_end={grade_past_end!r} needs tail_pad_min_rows (the padded rule)")
    if tail_pad_min_rows is not None:
        m = int(tail_pad_min_rows)
        if grade_past_end is not None:
            return max(s, 0), min(e - 1, int(length) - m, int(length) - k - m + 1) + 1, min(e + int(grade_past_end), int(length))
        return max(s, 0), min(e - m, int(length) - k - m + 1) + 1, e
    lo0 = max(0, -int(min_delta))
    hi0 = int(length) - int(max_delta)
    if k > 0:                                         # action rows stop at length − 1 − k
        hi0 = min(hi0, int(length) - (k + int(max_action_delta)))
    if run is None:
        return lo0, hi0, e
    return max(s - int(min_delta), lo0), min(e - int(max_delta), hi0), e


def check_tail_pad(deltas: dict[str, Any], tail_pad_min_rows: Any, what: str = "data") -> int:
    """``data.tail_pad``'s preconditions → m as an int: ``tail_pad_min_rows`` given, every delta ≥ 0 (the
    window starts at its base row, the first row a run must hold) and 2 ≤ m ≤ max delta + 1 over video /
    state / action (m − 1 ≥ 1 real action row; the m rows lie inside the window)."""
    if tail_pad_min_rows is None or isinstance(tail_pad_min_rows, bool):
        raise ValueError(f"{what}: tail_pad needs tail_pad_min_rows (an int: 17 on the 65-row u80 window, "
                         f"OpenWAM's own rule is 2), got {tail_pad_min_rows!r}")
    m = int(tail_pad_min_rows)
    neg = {mod: int(np.min(d)) for mod, d in deltas.items() if len(d) and int(np.min(d)) < 0}
    if neg:
        raise ValueError(f"{what}: tail_pad needs every delta >= 0 (the window starts at its base row), got "
                         f"negative deltas in {neg}")
    win = [int(np.max(deltas[mod])) for mod in ("video", "state", "action") if len(deltas.get(mod, ()))]
    if not win:
        raise ValueError(f"{what}: tail_pad needs video / state / action deltas")
    if not 2 <= m <= max(win) + 1:
        raise ValueError(f"{what}: tail_pad_min_rows must be in [2, max delta + 1 = {max(win) + 1}], got {m}")
    return m


def check_grade_past_end(grade_past_end: Any, tail_pad_min_rows: int, what: str = "data") -> int:
    """``data.grade_past_end``'s preconditions → n as an int: an int ≥ m − 1, so the last start b = e − 1 still has
    its first m rows graded (m = 17: latent 1 and its 16 actions). Never a bool or a string that would read as one."""
    if isinstance(grade_past_end, (bool, np.bool_)) or not isinstance(grade_past_end, (int, np.integer)):
        raise ValueError(f"{what}: grade_past_end must be an int, got {grade_past_end!r}")
    n = int(grade_past_end)
    if n < int(tail_pad_min_rows) - 1:
        raise ValueError(f"{what}: grade_past_end must be >= tail_pad_min_rows - 1 = {int(tail_pad_min_rows) - 1} (the "
                         f"last start b = e - 1 must keep its first {int(tail_pad_min_rows)} rows graded), got {n}")
    return n


class Source:
    """One dataset of the mixture: valid-base bookkeeping + per-sample assembly.

    Subclasses provide ``_frames(ep, idx, slot)`` → ``[L, H, W, 3]`` uint8 and
    ``_language(ep)`` → str. Everything else (canonical columns, mask, view
    slots, crop/resize) is shared.
    """

    kind = "abstract"
    # data.tail_pad (window_bases): class defaults, so stubs that call _build_valid without __init__ get
    # the full-window rule.
    tail_pad = False
    tail_pad_min_rows: int | None = None
    grade_past_end: int | None = None         # data.grade_past_end (window_bases): train sources only
    emit_frame_valid = False
    val_pad_rows: int | None = None
    image_hw: tuple[int, int] | None = None   # image_size as [H, W]: exact resize, image_size is then None

    def __init__(
        self,
        spec: OxeSpec,
        root: str | Path,
        *,
        dataset_index: int,
        action_space: str,
        normalizer: Normalizer,
        cache: CanonicalCache,
        episodes: np.ndarray,
        deltas: dict[str, list[int]],
        fps: float,
        image_size: int | tuple[int, int] = 224,
        views: tuple[str, ...] = ("primary", "wrist"),
        missing_view: str = "zeros",
        crop_scale: float | None = None,
        crop_random: bool = True,
        base_ranges: dict[int, list[tuple[int, int]]] | None = None,
        decode_threads: str = "none",
        decode_device: str = "cpu",
        lang_cache: LangCache | None = None,
        lang_tokens: int = 0,
        encoder: U80Encoder | None = None,
        camera_map: dict[str, str | None] | None = None,
        proprio_token: str = "none",
        group: str | None = None,
        group_index: int | None = None,
        language_rows: str = "episode",
        lang_pool: LangPool | None = None,
        action_frame: str = "step",
        skip_far_frames: int = 0,
        skip_far_max: int = 8,
        skip_group: int = 4,
        tail_pad: bool = False,
        tail_pad_min_rows: int | None = None,
        grade_past_end: int | None = None,
        training: bool = True,
    ):
        self.spec = spec
        self.name = spec.name
        # Stats group (data.oxe_specs.stats_group_of; the spec's own name for a
        # legacy spec) and its position in the mixture's ordered group list
        # (``group_index`` in every sample); build_sources reassigns both.
        self.group = str(group) if group else spec.name
        self.group_index = int(dataset_index) if group_index is None else int(group_index)
        if language_rows not in LANGUAGE_ROWS:
            raise ValueError(f"language_rows must be one of {LANGUAGE_ROWS}, got {language_rows!r}")
        self.language_rows = language_rows
        # u80 (data/u80_space.py): the encoder replaces ``normalizer`` and the
        # camera map replaces the spec's (primary, wrist) pair. None = legacy.
        self.encoder = encoder
        if proprio_token not in ("none", "u80"):
            raise ValueError(f"proprio_token must be none|u80, got {proprio_token!r}")
        if proprio_token == "u80" and encoder is None:
            raise ValueError("proprio_token=u80 requires action_space=u80")
        self.proprio_token = proprio_token
        self.root = Path(root)
        self.dataset_index = int(dataset_index)
        self.action_space = action_space
        self.normalizer = normalizer
        self.cache = cache
        # Precomputed instruction embeddings (data/lang_cache.py); None → the
        # sample carries the raw string only.
        self.lang_cache = lang_cache
        self.lang_tokens = int(lang_tokens)
        if self.lang_tokens > 0 and lang_cache is not None and not lang_cache.has_tokens:
            raise ValueError(f"{spec.name}: lang_tokens={lang_tokens} but the language cache "
                             f"{lang_cache.dir} is pooled-only; recompute without --pooled-only")
        # A slot past the cache's max_tokens can never hold a token (the cache truncated every text there):
        # it would ride along always False in lang_mask, so refuse it.
        if self.lang_tokens > 0 and lang_cache is not None and self.lang_tokens > lang_cache.max_tokens:
            raise ValueError(f"{spec.name}: lang_tokens={lang_tokens} > the language cache's max_tokens "
                             f"{lang_cache.max_tokens} ({lang_cache.dir}); lower data.lang_tokens or recompute "
                             f"the cache with --max-tokens >= {lang_tokens}")
        # language_rows=pool: a train source draws from the pool, a val source has none and keeps the episode text.
        if language_rows == "pool" and training and lang_pool is None:
            raise ValueError(f"{spec.name}: language_rows=pool on a train source needs a lang_pool")
        if lang_pool is not None and (language_rows != "pool" or not training or lang_pool.cache is not lang_cache):
            raise ValueError(f"{spec.name}: a lang_pool belongs on a train source under language_rows=pool, over this "
                             f"source's language cache (language_rows={language_rows!r}, training={training})")
        self.lang_pool = lang_pool
        self.fps = float(fps)
        # [H, W] = exact resize of the whole stored frame in sample(). image_size None sends every int reader native
        # (_frames_pyav decodes at the stored size) or to a loud failure, never to a decode-time crop.
        self.image_hw = exact_hw(image_size)
        self.image_size = None if self.image_hw else int(image_size)
        if self.image_hw and crop_scale:
            raise ValueError(f"{spec.name}: image_size {list(self.image_hw)} never crops, but data.crop_scale is "
                             f"{crop_scale} (a center crop at val and at serve)")
        if self.image_hw and decode_device != "cpu":
            raise ValueError(f"{spec.name}: image_size {list(self.image_hw)} needs decode_device cpu, got "
                             f"{decode_device!r} (gpu_resize_crop has no exact resize)")
        self.views = tuple(views)
        if missing_view not in ("zeros", "replicate_primary"):
            raise ValueError(f"missing_view must be zeros|replicate_primary, got {missing_view!r}")
        self.missing_view = missing_view
        self.crop_scale = None if crop_scale is None else float(crop_scale)
        self.crop_random = bool(crop_random)
        if decode_threads not in ("none", "auto"):
            raise ValueError(f"decode_threads must be none|auto, got {decode_threads!r}")
        self.decode_threads = decode_threads
        if decode_device not in ("cpu", "cuda"):
            raise ValueError(f"decode_device must be cpu|cuda, got {decode_device!r}")
        self.decode_device = decode_device
        # GPU for cuda decode = this rank's device (accelerate sets LOCAL_RANK in
        # the main process; spawned workers inherit the pickled value).
        self.decode_gpu = int(os.environ.get("LOCAL_RANK", 0))
        self._mask = None if encoder is not None else action_mask(spec, action_space)
        if camera_map is not None:
            self.cams = {slot: camera_map[slot] for slot in self.views if camera_map.get(slot)}
        else:
            self.cams = {slot: spec.cameras[slot] for slot in self.views if slot in spec.cameras}
        if not self.cams:
            raise ValueError(f"{spec.name}: none of views={views} available ({list(spec.cameras)})")
        self._bgr_slots = {slot for slot, key in self.cams.items() if key in spec.bgr_cams}
        self.deltas = {m: np.asarray(d, dtype=np.int64) for m, d in deltas.items()}
        all_d = np.concatenate([self.deltas[m] for m in ("video", "state", "action") if m in self.deltas])
        self.min_delta, self.max_delta = int(all_d.min()), int(all_d.max())
        # ``chunk`` reads the per-step span base … base + max(action
        # delta) (``span_rows`` = W rows) and hands it to ``encoder.action_window``; ``step``
        # keeps the per-row path. The encoder must have been built for the same frame.
        if action_frame not in ACTION_FRAMES:
            raise ValueError(f"action_frame must be one of {ACTION_FRAMES}, got {action_frame!r}")
        self.action_frame = action_frame
        self.span_rows: int | None = None
        if action_frame == "chunk":
            if encoder is None:
                raise ValueError(f"{spec.name}: action_frame=chunk requires action_space=u80 (a U80Encoder)")
            if "action" not in self.deltas:
                raise ValueError(f"{spec.name}: action_frame=chunk needs action deltas")
            self.span_rows = chunk_window(self.deltas["action"])
        enc_frame = getattr(encoder, "action_frame", None)
        if enc_frame is not None and enc_frame != action_frame:
            raise ValueError(f"{spec.name}: the encoder was built for action_frame={enc_frame!r}, "
                             f"the source for {action_frame!r}")
        # Skip-head far targets (model.skip_cond_type=action_seq;
        # as data.lerobot_robocasa's ``skip_far_frames``): 0 = off, no new keys, no draws.
        self.skip_far_frames = int(skip_far_frames)
        self.skip_far_max = int(skip_far_max)
        self.skip_group = int(skip_group)
        if self.skip_far_frames > 0:
            self._init_skip_geometry()
        # Tail padding (window_bases): off = full-window bases, no new keys. Train sources
        # only (``training``, as data.lerobot_robocasa's ``tail_pad``): a val source keeps the full-window
        # bases (every row real) and the padded batch contract, ``frame_valid`` [T_lat] (all True), and
        # counts the padded rule's bases over its episodes (``val_pad_rows`` m → ``total_valid_padded``).
        self.tail_pad = bool(tail_pad) and bool(training)
        self.tail_pad_min_rows = None
        self.emit_frame_valid = bool(tail_pad)
        self.val_pad_rows = None
        # grade_past_end: a train source's rule only. A val source takes the argument (build_sources hands both the
        # same kwargs), checks it and keeps None, so its bases, counts and samples are the ones without it.
        self.grade_past_end = None
        if grade_past_end is not None and not tail_pad:
            raise ValueError(f"{spec.name}: grade_past_end={grade_past_end!r} needs tail_pad")
        if tail_pad:
            m = check_tail_pad(self.deltas, tail_pad_min_rows, spec.name)
            self._init_latent_geometry("tail_pad")
            n = None if grade_past_end is None else check_grade_past_end(grade_past_end, m, spec.name)
            if self.tail_pad:
                self.tail_pad_min_rows = m
                self.grade_past_end = n
            else:
                self.val_pad_rows = m
        self._build_valid(np.asarray(episodes, dtype=np.int64), base_ranges)
        if lang_pool is not None:
            absent = [int(e) for e in self.episodes if not lang_pool.has(int(e))]
            if absent:
                raise ValueError(f"{spec.name}: {len(absent)} of {len(self.episodes)} train episode(s) have no pool "
                                 f"entry in {lang_pool.path} (e.g. {absent[:5]})")

    # -- valid base steps --------------------------------------------------- #

    def _build_valid(self, episodes: np.ndarray, base_ranges) -> None:
        """Valid bases per episode (``window_bases``): ``_ranges[i]`` = ``[M, 2]`` half-open base
        intervals, one per run that holds a base (no ``base_ranges``: the whole episode is the one run;
        GAM: a window must lie inside ONE non-idle / kept run, an episode without one is skipped), and
        ``_run_ends[i]`` = ``[M]`` the graded end of each of those runs, where ``data.tail_pad``'s padding starts: the
        end of the run, or ``min(e + n, L)`` under ``grade_past_end`` n.

        ``total_valid_padded``: the valid bases the TRAIN rule gives these episodes — ``total_valid``, except on
        a val source of a tail-padded build (``val_pad_rows`` m), where it counts the padded rule's bases, so
        ``build_sources`` tells a val split without a fully real window from one without any window. That count
        stays on the padded rule without ``grade_past_end`` on purpose (the split's rule, not the train sources')."""
        keep_eps, ranges, ends, nvalid = [], [], [], []
        k = int(getattr(self.cache, "action_tail_invalid", 0) or 0)
        d = self.deltas.get("action")
        rule = dict(min_delta=self.min_delta, max_delta=self.max_delta, tail_invalid=k,
                    max_action_delta=int(np.max(d)) if d is not None and len(d) else self.max_delta,
                    tail_pad_min_rows=self.tail_pad_min_rows if self.tail_pad else None,
                    grade_past_end=self.grade_past_end if self.tail_pad else None)
        pad_rule = dict(rule, tail_pad_min_rows=self.val_pad_rows) if self.val_pad_rows is not None else None
        n_padded = 0
        for ep in episodes:
            ep = int(ep)
            if not self.cache.has(ep):
                continue
            length = int(self.cache.length[self.cache.pos(ep)])
            runs = [None] if base_ranges is None else base_ranges.get(ep, ())
            if pad_rule is not None:
                n_padded += sum(max(0, hi - lo) for lo, hi, _e in (window_bases(length, run, **pad_rule)
                                                                    for run in runs))
            parts, pend = [], []
            for run in runs:
                lo, hi, end = window_bases(length, run, **rule)
                if hi > lo:
                    parts.append((lo, hi))
                    pend.append(end)
            if not parts:
                continue
            rr = np.asarray(parts, dtype=np.int64)
            n = int((rr[:, 1] - rr[:, 0]).sum())
            keep_eps.append(ep)
            ranges.append(rr)
            ends.append(np.asarray(pend, dtype=np.int64))
            nvalid.append(n)
        self.episodes = np.asarray(keep_eps, dtype=np.int64)
        self._ranges = ranges
        self._run_ends = ends
        self.n_valid = np.asarray(nvalid, dtype=np.int64)
        self._cum = np.cumsum(self.n_valid)
        self.total_valid = int(self._cum[-1]) if len(self._cum) else 0
        self.total_valid_padded = n_padded if pad_rule is not None else self.total_valid
        # Worker affinity (set_worker_partition): (episode positions of this worker's files, their cumulative
        # valid steps, probability that pick stays inside them); None = every draw over the whole source.
        self._share: tuple[np.ndarray, np.ndarray, float] | None = None
        self._partitioned: tuple[int, int] | None = None

    def run_end(self, ep_pos: int, base: int) -> int:
        """Graded end (exclusive episode row) of the run whose valid bases hold ``base``: the run's end, or ``min(e +
        n, L)`` under ``grade_past_end`` n. Runs are disjoint in every non-idle / keep file, so the run is unique; with
        overlapping runs, the first one listed."""
        for (lo, hi), end in zip(self._ranges[ep_pos], self._run_ends[ep_pos], strict=True):
            if int(lo) <= int(base) < int(hi):
                return int(end)
        raise ValueError(f"{self.name} ep={int(self.episodes[ep_pos])} base={base}: not a valid base of this "
                         "source (no run holds it)")

    def episode_file_key(self, ep: int) -> Any:
        """Identifier of the media file holding ``ep`` (None → no affinity)."""
        return None

    def file_partition(self, num_workers: int, min_files_per_worker: int = 1) -> tuple[np.ndarray, np.ndarray] | None:
        """Worker affinity's plan over this source's media files: (the worker owning each episode position,
        each worker's valid-step load). Files go greedily by valid-step mass, largest first, to the lightest
        worker, ties by key, so every worker (and ``affinity_summary`` in the main process) computes the same
        plan. None = the source stays shared: one worker, an episode without a file key, or fewer files than
        ``num_workers × min_files_per_worker``."""
        if num_workers <= 1:
            return None
        keys = [self.episode_file_key(int(ep)) for ep in self.episodes]
        if any(k is None for k in keys):
            return None
        files: dict[Any, list[int]] = {}
        for pos, k in enumerate(keys):
            files.setdefault(k, []).append(pos)
        if len(files) < num_workers * min_files_per_worker:
            return None
        mass = {k: int(self.n_valid[v].sum()) for k, v in files.items()}
        load = np.zeros(num_workers, dtype=np.int64)
        owner = np.empty(len(keys), dtype=np.int64)
        for k in sorted(files, key=lambda k: (-mass[k], str(k))):
            w = int(np.argmin(load))
            load[w] += mass[k]
            owner[files[k]] = w
        return owner, load

    def set_worker_partition(self, worker_id: int, num_workers: int, min_files_per_worker: int = 1) -> None:
        """Worker-to-file affinity: each worker draws from its share of this source's media files
        (``file_partition``), so its per-worker decoder / container LRU stays hot (random access over the
        ~600 (file, camera) pairs of DROID would otherwise reopen a decoder for nearly every sample: 3–53 ms
        each, 13 MB of CPU memory per open torchcodec decoder).

        The shares are balanced by valid-step mass only as far as the files allow (16 files on 16 workers:
        one file each, whatever its size), so ``pick`` stays inside the share with probability
        ``load[worker] / max(load)`` and draws over the whole source otherwise. Every worker serves
        1/num_workers of the source's schedule slots (the DataLoader hands its workers batches round-robin
        under ``in_order: true``; ``in_order: false`` lets a fast worker take more), so a window in worker
        v's files is drawn with probability (1/W)·(L_v/L_max)/L_v + Σ_w (1/W)·(1 − L_w/L_max)/T = 1/T:
        exactly uniform over the source's valid base steps for any imbalance (a worker
        that samples only its share would draw the windows of a small share too often). The heaviest worker never leaves its files; the draws over the whole source,
        1 − mean(load) / max(load) of the source's draws, are the locality cost (``affinity_summary``).
        ``total_valid`` stays the whole source's. Sources ``file_partition`` leaves shared are untouched."""
        if num_workers <= 1 or self._partitioned == (worker_id, num_workers):
            return
        plan = self.file_partition(num_workers, min_files_per_worker)
        if plan is None:
            return
        owner, load = plan
        mine = np.flatnonzero(owner == worker_id)
        if not len(mine):                 # cannot happen with len(files) >= num_workers, kept for safety
            return
        self._share = (mine, np.cumsum(self.n_valid[mine]), float(load[worker_id]) / float(load.max()))
        self._partitioned = (worker_id, num_workers)

    def pick(self, rng: np.random.Generator) -> tuple[int, int]:
        """(episode position, base) uniform over all valid base steps —
        i.e. episode ∝ #valid bases (GR00T ``balance_trajectory_weights``),
        base uniform within the episode. Under worker affinity the draw stays
        inside the worker's files with the probability ``set_worker_partition``
        sets: uniform over the source across the workers, not within one."""
        if self._share is not None:
            pos, cum, p_in = self._share
            if rng.random() < p_in:
                u = int(rng.integers(int(cum[-1])))
                j = int(np.searchsorted(cum, u, side="right"))
                return self._base_at(int(pos[j]), u - (int(cum[j - 1]) if j > 0 else 0))
        return self._pick_at(int(rng.integers(self.total_valid)))

    def _pick_at(self, u: int) -> tuple[int, int]:
        """(episode position, base) of the ``u``-th valid base step,
        ``0 ≤ u < total_valid`` (``pick`` with the draw already made)."""
        i = int(np.searchsorted(self._cum, u, side="right"))
        return self._base_at(i, u - (int(self._cum[i - 1]) if i > 0 else 0))

    def _base_at(self, i: int, off: int) -> tuple[int, int]:
        """(``i``, the ``off``-th valid base of episode position ``i``)."""
        for lo, hi in self._ranges[i]:
            n = int(hi - lo)
            if off < n:
                return i, int(lo) + off
            off -= n
        raise RuntimeError("pick: offset outside ranges (bug)")

    def valid_bases(self, ep_pos: int) -> np.ndarray:
        return np.concatenate([np.arange(lo, hi) for lo, hi in self._ranges[ep_pos]])

    # -- window latents (frame_valid) + skip-head far targets ----------------- #

    def _init_latent_geometry(self, what: str) -> None:
        """The window's latents, as ``frame_valid`` reads them: video deltas ``[s·i for i < 1 +
        g·(T_lat − 1)]`` (arithmetic from 0, stride s ≥ 1), ``g = skip_group`` (= the encoder's
        ``temporal_group``): frame 0 is latent 0 alone, latent t ≥ 1 covers video deltas
        ``g·(t − 1) + 1 … g·t``, so its LAST raw frame is ``vd[g·t]``. Stores ``latent_T`` (T_lat)
        and ``latent_last`` (``vd[g·t]`` per latent, [T_lat]); ``what`` names the feature that needs it."""
        g = self.skip_group
        if g < 1:
            raise ValueError(f"{self.name}: {what} needs skip_group >= 1, got {g}")
        if "video" not in self.deltas:
            raise ValueError(f"{self.name}: {what} needs the video deltas")
        vd = [int(d) for d in self.deltas["video"]]
        n_raw = len(vd)
        if n_raw < 1 or vd[0] != 0 or (n_raw - 1) % g != 0:
            raise ValueError(f"{self.name}: {what} needs video deltas [s·i for i in "
                             f"range(1 + skip_group·(T_lat − 1))] (arithmetic from 0), got {vd} with "
                             f"skip_group={g}")
        s = vd[1] if n_raw > 1 else 1
        if s < 1 or vd != [s * i for i in range(n_raw)]:
            raise ValueError(f"{self.name}: {what} needs an arithmetic video window from 0 "
                             f"with a stride >= 1, got video deltas {vd}")
        self.latent_T = 1 + (n_raw - 1) // g
        self.latent_last = np.asarray(vd, dtype=np.int64)[np.arange(self.latent_T) * g]

    def _init_skip_geometry(self) -> None:
        """Validate the window against the far-target geometry (as
        ``data.lerobot_robocasa``): video deltas ``[s·i for i < 1 + g·(T_lat − 1)]``
        (arithmetic from 0, ``_init_latent_geometry``), action deltas ``range((T_lat − 1)·Δ)``
        with ``Δ = s·g`` (one latent step in rows, = the model's ``action_chunk_size``),
        ``g = skip_group`` (= the encoder's ``temporal_group``). Stores ``skip_stride`` s,
        ``skip_delta`` Δ, ``skip_W`` (the last window video row), ``skip_W_a`` (window action
        rows), ``skip_T_lat``. Unlike RoboCasa a random crop is allowed: the far frames are
        decoded and cropped together with the window's (one crop per camera per sample)."""
        E, J, g = self.skip_far_frames, self.skip_far_max, self.skip_group
        if E < 1 or J < 1 or g < 1:
            raise ValueError(f"{self.name}: skip_far_frames / skip_far_max / skip_group must be >= 1 "
                             f"when the far targets are on, got {E} / {J} / {g}")
        if "video" not in self.deltas or "action" not in self.deltas:
            raise ValueError(f"{self.name}: skip_far_frames > 0 needs the video AND action deltas")
        vd = [int(d) for d in self.deltas["video"]]
        ad = [int(d) for d in self.deltas["action"]]
        if len(vd) < 2:
            raise ValueError(f"{self.name}: skip_far_frames > 0 needs a strided video window (>= 2 frames), "
                             f"got video deltas {vd}")
        self._init_latent_geometry("skip_far_frames > 0")
        s = vd[1]
        T_lat = self.latent_T
        delta = s * g
        if ad != list(range((T_lat - 1) * delta)):
            raise ValueError(f"{self.name}: skip_far_frames > 0 needs action deltas range((T_lat − 1)·Δ) = "
                             f"range({(T_lat - 1) * delta}) (T_lat={T_lat}, Δ=stride·skip_group={s}·{g}), got "
                             f"{len(ad)} deltas {ad[:4]}..{ad[-2:]}")
        k = int(getattr(self.cache, "action_tail_invalid", 0) or 0)
        if k > 1:   # rule A checks frames; with k ≤ 1 every action row a valid far latent needs is real
            raise ValueError(f"{self.name}: skip_far_frames > 0 assumes action_tail_invalid <= 1, the cache "
                             f"has {k}")
        self.skip_stride = s
        self.skip_delta = delta
        self.skip_W = vd[-1]
        self.skip_W_a = len(ad)
        self.skip_T_lat = T_lat

    def skip_far_coverage(self) -> float:
        """Share of this source's valid window starts with at least one far target (the
        draw rule's ``j_avail >= 1``: ``base <= length − 1 − W − Δ``); NaN when off."""
        if self.skip_far_frames <= 0:
            return float("nan")
        n = hit = 0
        for i, rr in enumerate(self._ranges):
            ep = int(self.episodes[i])
            cut = int(self.cache.length[self.cache.pos(ep)]) - 1 - self.skip_W - self.skip_delta
            for lo, hi in rr:
                n += int(hi - lo)
                hit += int(max(0, min(int(hi), cut + 1) - int(lo)))
        return hit / n if n else float("nan")

    def _skip_draw(self, ep: int, base: int, length: int,
                   rng: np.random.Generator | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(js [E], valid [E], far_steps [E·g])``. Draw rule "A" (real frames only): far
        latent j is drawn iff its LAST raw frame ``base + W + Δ·j ≤ length − 1``; the E
        entries are distinct js from 1..min(J, j_avail) (fewer / none near the episode end:
        ``valid`` False and the clipped j = 1 frames, masked downstream). Far frames may land
        past an idle cut or AgiBot's trimmed tail: the real future. ``rng``:
        the sample's stream generator (train), or None → a generator of (ep, base), so a val
        sample always draws the same far targets."""
        E, J, g = self.skip_far_frames, self.skip_far_max, self.skip_group
        s, delta, W = self.skip_stride, self.skip_delta, self.skip_W
        last = length - 1
        n_av = min(J, (last - base - W) // delta)        # python floor: negative near the end
        js = np.zeros(E, dtype=np.int64)
        valid = np.zeros(E, dtype=bool)
        if n_av >= 1:
            r = rng if rng is not None else np.random.default_rng([int(ep), int(base), 0x5C1F])
            m = min(E, n_av)
            js[:m] = r.choice(n_av, size=m, replace=False) + 1
            valid[:m] = True
        j_eff = np.where(valid, js, 1)
        steps = (base + W + delta * (j_eff[:, None] - 1) + s * np.arange(1, g + 1)[None, :]).reshape(-1)
        return js, valid, np.clip(steps, 0, last)

    def _skip_action_rows(self, ep: int, base: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        """The Δ·J action rows after the window, ``[Δ·J, A]`` + their validity ``[Δ·J]``.

        Rows ``base + W_a … base + W_a + Δ·J − 1``; a row past the episode's last action row
        (``length − 1 − action_tail_invalid``) is invalid and repeats the last real row's
        value. u80 ``chunk``: the window's row-0-anchored chunk-relative actions continued
        over the longer span (``encoder.action_window(..., extended=True)``: same chunk
        rule and stats, no ±clip — conditioning only); u80 ``step``: the per-row path;
        legacy spaces: the normalizer's."""
        W_a, n_far = self.skip_W_a, self.skip_delta * self.skip_far_max
        k = int(getattr(self.cache, "action_tail_invalid", 0) or 0)
        end = length - k                                  # action rows [0, end) are real
        a_steps = base + W_a + np.arange(n_far, dtype=np.int64)
        valid = a_steps < end
        n_real = int(valid.sum())
        if self.encoder is not None and self.action_frame == "chunk":
            if n_real:
                rows = self.cache.rows(ep, np.arange(int(base), int(base) + W_a + n_real))
                a_span = np.asarray(self.cache.action[rows])
                s_span = np.asarray(self.cache.state[rows])
                real = self.encoder.action_window(a_span, s_span, np.arange(W_a, W_a + n_real), extended=True)
            else:                                         # repeat the window's last action row
                real = self._chunk_action(ep, base)[-1:]
        else:
            idx = np.clip(a_steps, 0, end - 1)
            raw = np.asarray(self.cache.action[self.cache.rows(ep, idx)])
            real = self.encoder.action(raw) if self.encoder is not None else self.normalizer.action(raw)
            real = real[:max(n_real, 1)]
        out = np.empty((n_far, real.shape[1]), np.float32)
        out[:len(real)] = real[:n_far]
        out[len(real):] = real[-1]
        return out, valid

    # -- per-sample assembly ------------------------------------------------ #

    def _frames(self, ep: int, idx: np.ndarray, slot: str) -> np.ndarray:  # [L, H, W, 3] uint8
        raise NotImplementedError

    def _language(self, ep: int) -> str:
        raise NotImplementedError

    def sample(self, ep_pos: int, base: int, rng: np.random.Generator | None) -> dict[str, Any]:
        """One window at ``base`` of episode position ``ep_pos``.

        ``data.tail_pad``: the window may run past the end e of its run (``run_end``) and past the
        episode (L rows, k = ``action_tail_invalid``). Action row j (delta d_j) is real iff ``base + d_j <
        min(e, L − k)``; a padded row is all-False in ``action_mask``. ``frame_valid`` [T_lat]: latent t is
        real iff its last raw frame ``base + vd[g·t] ≤ e − 1``. Padded inputs: frames ``clip(base + vd, 0,
        L − 1)`` (the real frames past e, past an idle cut; the last frame past L), actions at rows clipped
        to ``L − k − 1`` (u80 ``step``, legacy spaces) or the chunk hold (``_chunk_action``); the state row
        ``base`` is always real. Later state rows (legacy spaces: frame-strided state deltas) are clipped to
        ``L − 1`` like the frames and carry no mask, as in RoboCasa's tail_pad: the model's
        ``mask_padded_latents`` takes the state cells of a padded action row out of the loss, which covers
        every padded state row as long as the state deltas are the action chunk starts (d_s[t] = d_a[t·K],
        ``_state_tokens``' frame alignment): a real chunk-start row ``base + d_s[t] < min(e, L − k)`` is a
        real state row. Off: every row is real.

        ``data.grade_past_end`` n: ``run_end`` is the graded end ``min(e + n, L)`` and every ``e`` above reads as that
        end, so the mask and ``frame_valid`` follow it with no change here; rows past the kept run's end are real."""
        ep = int(self.episodes[ep_pos])
        length = int(self.cache.length[self.cache.pos(ep)])
        out: dict[str, Any] = {
            "episode_index": torch.tensor(ep, dtype=torch.int64),
            "base_index": torch.tensor(int(base), dtype=torch.int64),
        }
        a_real: np.ndarray | None = None              # tail_pad: the real action rows [L_a]
        run_end = length
        if self.tail_pad:
            run_end = self.run_end(ep_pos, base)
            k = int(getattr(self.cache, "action_tail_invalid", 0) or 0)
            a_real = base + self.deltas["action"] < min(run_end, length - k)
            idx_a = np.clip(base + self.deltas["action"], 0, length - k - 1)
        else:
            idx_a = np.clip(base + self.deltas["action"], 0, length - 1)
        idx_s = np.clip(base + self.deltas["state"], 0, length - 1)
        if self.encoder is not None:
            out.update(self._u80_columns(ep, base, idx_a, idx_s))
        else:
            act = self.normalizer.action(np.asarray(self.cache.action[self.cache.rows(ep, idx_a)]))
            st = self.normalizer.state(np.asarray(self.cache.state[self.cache.rows(ep, idx_s)]))
            out["action"] = torch.from_numpy(np.ascontiguousarray(act))
            out["state"] = torch.from_numpy(np.ascontiguousarray(st))
            out["action_mask"] = torch.from_numpy(
                np.broadcast_to(self._mask, (act.shape[0], self._mask.size)).copy())
        if a_real is not None:                        # padded action rows: out of the loss
            out["action_mask"] &= torch.from_numpy(a_real)[:, None]

        idx_v = np.clip(base + self.deltas["video"], 0, length - 1)
        skip = self.skip_far_frames > 0
        if skip:
            # Far targets: drawn before any crop draw, decoded and cropped together with the
            # window's frames (one decode call and one crop per camera), then split off.
            js, far_valid, far_steps = self._skip_draw(ep, base, length, rng)
            dec_idx, dec_inv = np.unique(np.concatenate([idx_v, far_steps]), return_inverse=True)
        elif self.tail_pad:
            # Frames past the episode repeat its last row: decode each row once (sorted, unique).
            dec_idx, dec_inv = np.unique(idx_v, return_inverse=True)
        crop_rng = rng if (self.crop_random and rng is not None) else None
        vid: dict[str, torch.Tensor] = {}
        far: dict[str, torch.Tensor] = {}
        for slot in self.cams:
            if skip or self.tail_pad:
                frames = self._frames(ep, dec_idx, slot)[dec_inv]
            else:
                frames = self._frames(ep, idx_v, slot)
            if slot in self._bgr_slots:
                frames = frames[..., ::-1]
            if self.crop_scale:
                frames = _crop_hw(frames, self.crop_scale, crop_rng)
            if self.image_hw:                        # exact resize of the whole frame, no crop
                frames = resize_exact(np.ascontiguousarray(frames), self.image_hw)
            else:
                S = self.image_size
                if min(frames.shape[1:3]) == S:      # decoder already scaled the short side
                    frames = center_crop(frames, S)
                else:
                    frames = resize_frames(np.ascontiguousarray(frames), S)
            frames = np.ascontiguousarray(frames.transpose(0, 3, 1, 2))
            if skip:
                n_v = len(idx_v)
                far[slot] = torch.from_numpy(np.ascontiguousarray(frames[n_v:])).reshape(
                    self.skip_far_frames, self.skip_group, *frames.shape[1:])
                frames = frames[:n_v]
            vid[slot] = torch.from_numpy(np.ascontiguousarray(frames))
        ref = vid[next(v for v in self.views if v in vid)]
        valid = []
        for v in self.views:
            if v in vid:
                valid.append(True)
            else:
                vid[v] = torch.zeros_like(ref) if self.missing_view == "zeros" else ref.clone()
                valid.append(False)
        out["video"] = {v: vid[v] for v in self.views}
        out["view_valid"] = torch.tensor(valid, dtype=torch.bool)
        if skip:
            far_ref = far[next(v for v in self.views if v in far)]
            for v in self.views:                      # a missing camera is padded like the window's
                if v not in far:
                    far[v] = torch.zeros_like(far_ref) if self.missing_view == "zeros" else far_ref.clone()
            skip_action, a_valid = self._skip_action_rows(ep, base, length)
            out["skip_video"] = {v: far[v] for v in self.views}
            out["skip_action"] = torch.from_numpy(np.ascontiguousarray(skip_action, dtype=np.float32))
            out["skip_action_valid"] = torch.from_numpy(a_valid)
            out["skip_j"] = torch.from_numpy(js)
            out["skip_valid"] = torch.from_numpy(far_valid)
        if skip or self.emit_frame_valid:
            # Window latent t real iff its last raw frame is inside the run (tail_pad), else inside the
            # episode (the skip head alone, or a val source of a tail-padded build: every window lies
            # inside its run, so all True either way).
            out["frame_valid"] = torch.from_numpy(base + self.latent_last <= run_end - 1)
        out["dataset_index"] = torch.tensor(self.dataset_index, dtype=torch.int64)
        out["group_index"] = torch.tensor(self.group_index, dtype=torch.int64)
        n_lang = len(self.deltas.get("language", [0]))
        if self.encoder is not None:
            texts = self._language_rows(ep, base, length)
            text = texts[0]
            out["language"] = texts
        else:
            text = self._language(ep)
            out["language"] = [text] * n_lang
        # Last draw of the sample, so its far-frame and crop draws keep their order. Before the embedding: the drawn
        # text is the one embedded. Val: no pool and rng None. Off: no draw at all.
        if self.lang_pool is not None and rng is not None:
            text = self.lang_pool.draw(ep, rng)
            out["language"] = [text] * len(out["language"])
        if self.lang_cache is not None:
            out.update(self._lang_embedding(text))
        return out

    def _u80_columns(self, ep: int, base: int, idx_a: np.ndarray, idx_s: np.ndarray) -> dict[str, Any]:
        """u80: compact cache rows → normalized 80-D action / state + masks (data/u80_space.py).
        ``action_frame=chunk``: the action comes from the per-step span (``_chunk_action``)."""
        enc = self.encoder
        assert enc is not None
        if self.action_frame == "chunk":
            act = self._chunk_action(ep, base)
        else:
            act = enc.action(np.asarray(self.cache.action[self.cache.rows(ep, idx_a)]))
        st = enc.state(np.asarray(self.cache.state[self.cache.rows(ep, idx_s)]))
        out: dict[str, Any] = {
            "action": torch.from_numpy(np.ascontiguousarray(act)),
            "action_mask": torch.from_numpy(np.broadcast_to(enc.action_mask80, act.shape).copy()),
            "state": torch.from_numpy(np.ascontiguousarray(st)),
            "state_mask": torch.from_numpy(enc.state_mask80.copy()),
        }
        if self.proprio_token == "u80":
            # OpenWAM's proprio_raw = the window's first state row (data.lerobot_robocasa does the same)
            p0 = enc.state(np.asarray(self.cache.state[self.cache.rows(ep, np.array([base]))]))[0]
            out["lang_proprio"] = torch.from_numpy(np.ascontiguousarray(p0))
            out["lang_proprio_mask"] = torch.from_numpy(enc.state_mask80.copy())
        return out

    def _chunk_action(self, ep: int, base: int) -> np.ndarray:
        """``encoder.action_window`` over the per-step span rows
        base … base + max(action delta) of the action AND state caches (the anchor row 0 =
        the base; the offset and robocasa_goal rules read the state pose) → ``[L, 80]``.

        The span is never clipped: a valid base (``_build_valid``) ends where the last
        action row reaches T − 1 − ``action_tail_invalid``; any other base raises.

        ``data.tail_pad``: the span stops at the episode's last action row, n = min(W, T −
        ``action_tail_invalid`` − base) rows; the deltas < n are computed over those rows and the
        LAST computed row is held for the rest (the chain rule must not keep integrating a repeated
        per-step row; ``_skip_action_rows``' convention). Rows past the run end but inside the
        episode are computed from the real rows; ``sample`` masks them (past the graded end, under
        ``grade_past_end``)."""
        W = self.span_rows
        assert W is not None and self.encoder is not None
        length = int(self.cache.length[self.cache.pos(ep)])
        k = int(getattr(self.cache, "action_tail_invalid", 0) or 0)
        if self.tail_pad:
            d = self.deltas["action"]
            n = min(W, length - k - int(base))        # real span rows (≥ m − 1 ≥ 1 for a valid base)
            n_d = int(np.count_nonzero(d < n))        # sorted deltas: the first n_d rows are computed
            if int(base) < 0 or n_d < 1:
                raise ValueError(f"{self.name} ep={ep} base={base}: no action delta of the chunk span lies in "
                                 f"the episode's action rows [0, {length - k}) (length {length}, "
                                 f"action_tail_invalid {k})")
            rows = self.cache.rows(ep, np.arange(int(base), int(base) + n))
            real = self.encoder.action_window(np.asarray(self.cache.action[rows]),
                                              np.asarray(self.cache.state[rows]), d[:n_d])
            out = np.empty((len(d), real.shape[1]), np.float32)
            out[:n_d] = real
            out[n_d:] = real[-1]                      # hold
            return out
        if int(base) < 0 or int(base) + W > length - k:
            raise ValueError(f"{self.name} ep={ep} base={base}: the chunk span of {W} rows leaves the "
                             f"episode's action rows [0, {length - k}) (length {length}, action_tail_invalid "
                             f"{k}); the span is never clipped")
        rows = self.cache.rows(ep, np.arange(int(base), int(base) + W))
        a_span = np.asarray(self.cache.action[rows])
        s_span = np.asarray(self.cache.state[rows])
        return self.encoder.action_window(a_span, s_span, self.deltas["action"])

    def _language_rows(self, ep: int, base: int, length: int) -> list[str]:
        """Instruction at each language delta (u80; per-row task when the cache has it)."""
        return [self._language(ep)] * len(self.deltas.get("language", [0]))

    def _lang_embedding(self, text: str) -> dict[str, torch.Tensor]:
        """Cache rows for ``text``: pooled [D] (+ tokens [L, D] / mask [L])."""
        lc = self.lang_cache
        assert lc is not None
        key = lang_key(text)
        row = lc.row(key) if key else None
        if row is None and key:
            # build_sources verified coverage; a miss here is a stale cache.
            raise KeyError(f"{self.name}: instruction not in the language cache {lc.dir}: {key[:80]!r}")
        D = lc.dim
        out: dict[str, torch.Tensor] = {}
        if row is None:
            out["lang_pooled"] = torch.zeros(D, dtype=torch.float16)
            out["lang_valid"] = torch.tensor(False)
        else:
            # copy: the memmap slice is read-only (torch warns on non-writable arrays)
            out["lang_pooled"] = torch.from_numpy(np.array(lc.pooled_row(row), dtype=np.float16))
            out["lang_valid"] = torch.tensor(True)
        if self.lang_tokens > 0:
            L = self.lang_tokens
            tok = torch.zeros(L, D, dtype=torch.float16)
            mask = torch.zeros(L, dtype=torch.bool)
            if row is not None:
                t = lc.token_rows(row)[:L]
                tok[: t.shape[0]] = torch.from_numpy(np.array(t, dtype=np.float16))
                mask[: t.shape[0]] = True
            out["lang_tokens"] = tok
            out["lang_mask"] = mask
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name, "dataset_index": self.dataset_index, "kind": self.kind,
            "fps": self.fps, "episodes": int(len(self.episodes)), "valid_steps": self.total_valid,
            "cameras": dict(self.cams),
        }


class V3Source(Source):
    """LeRobot v3.0 repo (OXE mirrors, RoboCasa365): parquet meta + aggregated mp4s."""

    kind = "lerobot_v3"

    def __init__(self, spec, root, *, info: dict, records: dict[int, dict[str, Any]],
                 tasks: dict[int, str], container_cache: int = 8, decoder_cache: int = 32,
                 cpu_decoder_cache: int = 512, decode_backend: str = "torchcodec",
                 drop_evicted_video_cache: bool = False, **kw):
        self.info = info
        self.records = records
        self.tasks = tasks
        self.container_cache = max(1, int(container_cache))
        self.decoder_cache = max(1, int(decoder_cache))
        self.cpu_decoder_cache = max(1, int(cpu_decoder_cache))
        self.drop_evicted_video_cache = bool(drop_evicted_video_cache)   # _DecoderPool.drop_cache (cpu path)
        if decode_backend not in ("torchcodec", "pyav"):
            raise ValueError(f"decode_backend must be torchcodec|pyav, got {decode_backend!r}")
        self.decode_backend = decode_backend
        self._containers: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
        super().__init__(spec, root, fps=float(info["fps"]), **kw)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_containers"] = OrderedDict()
        return d

    def _video_path(self, ep: int, key: str) -> tuple[str, int]:
        """(mp4 path, index of the episode's first frame in that file)."""
        v = self.records[ep]["videos"][key]
        path = str(self.root / self.info["video_path"].format(
            video_key=key, chunk_index=v["chunk"], file_index=v["file"]))
        return path, int(round(v["from_ts"] * self.fps))

    # -- cpu path (torchcodec, frame-exact) --------------------------------- #

    def _frames_torchcodec(self, ep: int, idx: np.ndarray, slot: str) -> np.ndarray:
        """LeRobot's own decode strategy: a cached ``VideoDecoder`` per file and
        ``get_frames_at`` (decode from the nearest keyframe to each wanted frame
        only — 2.3–2.9× cheaper than decoding the whole 30-frame span on GOP-2
        AV1; same frames as the pyav path). Frames come
        back at native size; ``sample`` resizes them with the uint8 torch kernel
        (encoder parity; 25–35 % cheaper than torchcodec's swscale ``Resize``).

        A wedged decoder is dropped and reopened once, AFTER the ``except`` block: inside
        it the exception's traceback still holds the decoder (``self`` in torchcodec's
        frames), so under ``data.drop_evicted_video_cache`` the pool would refuse to close
        its still-referenced mapping (``_release_mapping``) and that file's pages would
        stay cached."""
        path, first = self._video_path(ep, self.cams[slot])
        _CPU_DECODERS.capacity = self.cpu_decoder_cache
        _CPU_DECODERS.drop_cache = self.drop_evicted_video_cache
        dec = _CPU_DECODERS.get(None, path)
        indices = (first + idx).tolist()
        try:
            fb = dec.get_frames_at(indices=indices).data          # [L, 3, H, W] uint8
        except RuntimeError:
            fb = None                                               # wedged decoder: reopen once (below)
        if fb is None:
            del dec                                                 # the last reference outside the pool
            _CPU_DECODERS.drop(None, path)
            dec = _CPU_DECODERS.get(None, path)
            fb = dec.get_frames_at(indices=indices).data
        return fb.permute(0, 2, 3, 1).numpy()

    # -- cuda path (torchcodec + NVDEC) ------------------------------------ #

    def _decoder(self, path: str):
        """torchcodec decoder from the per-worker pool (``_DecoderPool``) on this
        rank's GPU. Requires a torchcodec build that finds the system FFmpeg with
        NVDEC (``*_cuvid``); imported lazily so the cpu path never touches it."""
        _DECODERS.capacity = min(_DECODERS.capacity, max(1, int(self.decoder_cache))) if _DECODERS.items else max(1, int(self.decoder_cache))
        return _DECODERS.get(self.decode_gpu, path)

    def _frames_cuda(self, ep: int, idx: np.ndarray, slot: str) -> np.ndarray:
        path, first = self._video_path(ep, self.cams[slot])
        dec = self._decoder(path)
        try:
            fb = dec.get_frames_at(indices=(first + idx).tolist()).data   # [L, 3, H, W] uint8, cuda
        except RuntimeError as e:
            _DECODERS.drop(self.decode_gpu, path)
            if "NVDEC decoder" in str(e):
                # Session budget exhausted on this GPU: shrink this worker's
                # pool and retry (the budget is shared by all workers on the GPU).
                cap = _DECODERS.shrink()
                logger.warning("[mixture] NVDEC session creation failed; decoder pool → %d", cap)
            dec = self._decoder(path)                           # retry once
            fb = dec.get_frames_at(indices=(first + idx).tolist()).data
        if self.crop_scale:                                     # random crop happens on the CPU path
            return fb.permute(0, 2, 3, 1).cpu().numpy()
        return gpu_resize_crop(fb, self.image_size)

    def _container(self, path: str) -> tuple[Any, Any]:
        c = self._containers.get(path)
        if c is not None:
            self._containers.move_to_end(path)
            return c
        c = _open_container(path, self.decode_threads)
        self._containers[path] = c
        while len(self._containers) > self.container_cache:
            _p, (old, _s) = self._containers.popitem(last=False)
            old.close()
        return c

    def _frames(self, ep: int, idx: np.ndarray, slot: str) -> np.ndarray:
        if self.decode_device == "cuda":
            return self._frames_cuda(ep, idx, slot)
        if self.decode_backend == "torchcodec":
            return self._frames_torchcodec(ep, idx, slot)
        return self._frames_pyav(ep, idx, slot)

    def _frames_pyav(self, ep: int, idx: np.ndarray, slot: str) -> np.ndarray:
        v = self.records[ep]["videos"][self.cams[slot]]
        path, _first = self._video_path(ep, self.cams[slot])
        abs_ts = v["from_ts"] + idx.astype(np.float64) / self.fps
        # Decoder-side resize only when no random crop precedes it.
        size = None if self.crop_scale else self.image_size
        container, stream = self._container(path)
        try:
            return decode_clip(container, stream, abs_ts, size)
        except Exception:
            # A wedged decoder state poisons every later seek on this
            # container: drop it and retry once on a fresh open.
            self._containers.pop(path, None)
            container.close()
            container, stream = self._container(path)
            return decode_clip(container, stream, abs_ts, size)

    def _language(self, ep: int) -> str:
        return self.tasks.get(int(self.cache.task[self.cache.pos(ep)]), "")

    def _language_rows(self, ep: int, base: int, length: int) -> list[str]:
        """Episode / task text per language delta (``language_rows: episode``); ``step`` replaces it with the row's step text wherever
        the cache has one (index ≥ 0). A cache without step rows (every legacy
        source) gives the episode text in both modes."""
        if not self.cache.has_task_rows:
            texts = super()._language_rows(ep, base, length)
        else:
            idx = np.clip(base + np.asarray(self.deltas.get("language", [0]), np.int64), 0, length - 1)
            rows = self.cache.task_rows[self.cache.rows(ep, idx)]
            texts = [self.tasks.get(int(t), "") for t in rows]
        if self.language_rows != "step" or not self.cache.has_step_rows:
            return texts
        idx = np.clip(base + np.asarray(self.deltas.get("language", [0]), np.int64), 0, length - 1)
        steps = self.cache.step_rows[self.cache.rows(ep, idx)]
        vocab = self.cache.steps
        return [vocab[int(s)] if int(s) >= 0 else t for s, t in zip(steps, texts, strict=True)]

    def episode_file_key(self, ep: int) -> Any:
        v = self.records[ep]["videos"][self.cams[next(iter(self.cams))]]
        return (v["chunk"], v["file"])


class HDF5Source(Source):
    """MimicGen core demos straight from robomimic HDF5 (as GAM reads them)."""

    kind = "mimicgen_hdf5"

    def __init__(self, spec, root, *, demos: list[tuple[str, str, int]], **kw):
        self.demos = list(demos)
        self._h5: dict[str, Any] = {}
        super().__init__(spec, root, fps=MIMICGEN_FPS, **kw)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_h5"] = {}
        return d

    def _file(self, path: str):
        import h5py

        f = self._h5.get(path)
        if f is None:
            # gzip chunks of (43, 21, 21, 1): a 28-frame slab touches ~48 of
            # them, more than the 1 MB default chunk cache holds → 64 MB
            # (lower read times). The file is
            # read through an mmap-backed file object (_MmapFile): ~48 small
            # read syscalls per slab are slow on a network file system.
            f = self._h5[path] = h5py.File(_MmapFile(path), "r", rdcc_nbytes=64 << 20, rdcc_nslots=100_003)
        return f

    def _frames(self, ep: int, idx: np.ndarray, slot: str) -> np.ndarray:
        path, demo, _n = self.demos[ep]
        g = self._file(path)["data"][demo]["obs"][self.cams[slot]]
        lo, hi = int(idx.min()), int(idx.max()) + 1
        slab = np.asarray(g[lo:hi])
        return slab[idx - lo]

    def _language(self, ep: int) -> str:
        return _mimicgen_task(Path(self.demos[ep][0]).stem)

    def episode_file_key(self, ep: int) -> Any:
        return self.demos[ep][0]


class GroupSource:
    """Validation source of a multi-spec stats group.

    Wraps the members' val ``Source``s (each with ≥ 1 valid base step) behind
    the ``Source`` sampling interface, so ``MixtureDataset`` and the val
    schedule treat the group as ONE source (single-group val batches →
    ``val_src/<group>``). ``pick`` is uniform over the union of the members'
    valid base steps, i.e. a member ∝ its ``total_valid``, then uniform within
    it — one ``rng.integers`` draw, like ``Source.pick``.

    Episode positions are global: ``episodes`` is the concatenation of the
    members' ``episodes`` (ids may repeat across members; summaries / logs
    only), and an ``ep_pos`` returned by ``pick`` is ``offset(member) +
    member position``, which ``sample`` routes back to the member.
    ``dataset_index`` / ``group_index`` set on the group fan out to every
    member (the members' samples carry them).
    """

    kind = "group"

    def __init__(self, name: str, members: list[Source]):
        members = list(members)
        if not members:
            raise ValueError(f"GroupSource {name!r}: no members")
        empty = [m.name for m in members if m.total_valid == 0]
        if empty:
            raise ValueError(f"GroupSource {name!r}: members without valid steps {empty[:8]}")
        self.name = str(name)
        self.members = members
        self.episodes = np.concatenate([np.asarray(m.episodes, np.int64) for m in members])
        self._starts = np.cumsum([0] + [len(m.episodes) for m in members]).astype(np.int64)
        self._cum = np.cumsum([int(m.total_valid) for m in self.members]).astype(np.int64)
        self.total_valid = int(self._cum[-1])

    # -- indices fanned out to the members ---------------------------------- #
    @property
    def group(self) -> str:
        return self.name

    @property
    def dataset_index(self) -> int:
        return int(self.members[0].dataset_index)

    @dataset_index.setter
    def dataset_index(self, value: int) -> None:
        for m in self.members:
            m.dataset_index = int(value)

    @property
    def group_index(self) -> int:
        return int(self.members[0].group_index)

    @group_index.setter
    def group_index(self, value: int) -> None:
        for m in self.members:
            m.group_index = int(value)

    @property
    def decode_device(self) -> str:
        return "cuda" if any(getattr(m, "decode_device", "cpu") == "cuda" for m in self.members) else "cpu"

    # -- sampling ------------------------------------------------------------ #
    def locate(self, ep_pos: int) -> tuple[int, int]:
        """Global episode position → (member index, member episode position)."""
        ep_pos = int(ep_pos)
        if not 0 <= ep_pos < int(self._starts[-1]):
            raise IndexError(f"{self.name}: episode position {ep_pos} outside [0, {int(self._starts[-1])})")
        k = int(np.searchsorted(self._starts, ep_pos, side="right")) - 1
        return k, ep_pos - int(self._starts[k])

    def pick(self, rng: np.random.Generator) -> tuple[int, int]:
        u = int(rng.integers(self.total_valid))
        k = int(np.searchsorted(self._cum, u, side="right"))
        off = u - (int(self._cum[k - 1]) if k > 0 else 0)
        pos, base = self.members[k]._pick_at(off)
        return int(self._starts[k]) + int(pos), int(base)

    def sample(self, ep_pos: int, base: int, rng: np.random.Generator | None) -> dict[str, Any]:
        k, pos = self.locate(ep_pos)
        return self.members[k].sample(pos, base, rng)

    def valid_bases(self, ep_pos: int) -> np.ndarray:
        k, pos = self.locate(ep_pos)
        return self.members[k].valid_bases(pos)

    def run_end(self, ep_pos: int, base: int) -> int:
        k, pos = self.locate(ep_pos)
        return self.members[k].run_end(pos, base)

    def set_worker_partition(self, worker_id: int, num_workers: int, min_files_per_worker: int = 1) -> None:
        """No affinity: a group is a val source (a deterministic ``MixtureDataset`` never partitions), and
        ``pick`` stays one draw over the union of the members' valid base steps, so a val index keeps its
        (episode, base) across runs."""

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name, "dataset_index": self.dataset_index, "group_index": self.group_index,
            "kind": self.kind, "members": [m.name for m in self.members],
            "episodes": int(len(self.episodes)), "valid_steps": self.total_valid,
        }


# --------------------------------------------------------------------------- #
# Mixture                                                                     #
# --------------------------------------------------------------------------- #


REST_KEY = "_rest"


def fixed_shares(weights: Any) -> dict[str, float] | None:
    """``weights = {name: share, ..., "_rest": "windows"}`` → ``{name: share}``; anything else →
    None (a plain ``weights`` scheme). The named train sources get exactly these shares of the draws and every
    other train source a weight ∝ its window starts, scaled to the remaining 1 − Σ share (``apply_fixed_shares``, once
    the sources are built). Each share must lie in (0, 1) and their sum below 1."""
    if not (isinstance(weights, Mapping) or hasattr(weights, "keys")) or REST_KEY not in weights.keys():
        return None
    rest = weights[REST_KEY]
    if rest != WINDOW_WEIGHTS:
        raise ValueError(f"weights[{REST_KEY!r}] must be {WINDOW_WEIGHTS!r} (the other sources ∝ window starts), "
                         f"got {rest!r}")
    fixed = {str(k): float(weights[k]) for k in weights.keys() if k != REST_KEY}
    if not fixed:
        raise ValueError(f"weights with {REST_KEY!r} name no fixed share; use weights={WINDOW_WEIGHTS!r}")
    bad = sorted(k for k, v in fixed.items() if not 0.0 < v < 1.0)
    if bad or not sum(fixed.values()) < 1.0:
        raise ValueError(f"fixed shares must each lie in (0, 1) and sum below 1, got {fixed}")
    return fixed


def apply_fixed_shares(names: list[str], ws: list[float], fixed: dict[str, float]) -> list[float]:
    """The resolved train weights (``names`` / ``ws``, ∝ window starts) under ``fixed`` (``fixed_shares``): a named
    source's weight is its share, every other source keeps its proportion of the rest, scaled to 1 − Σ share."""
    missing = sorted(set(fixed) - set(names))
    if missing:
        raise ValueError(f"fixed-share source(s) {missing} have no train source (not selected, or dropped)")
    rest = sum(w for n, w in zip(names, ws, strict=True) if n not in fixed)
    if not rest > 0.0:
        raise ValueError(f"fixed shares {fixed} cover every train source: no other source takes the rest")
    left = 1.0 - sum(fixed.values())
    return [fixed[n] if n in fixed else left * w / rest for n, w in zip(names, ws, strict=True)]


def schedule_from_weights(weights: np.ndarray, epoch_size: int, seed: int) -> np.ndarray:
    """GAM ``DatasetMixture``: rint(w · epoch_size) slots per source, shuffled.
    Every source with w > 0 gets ≥ 1 slot; the largest source absorbs rounding.

    When the rounding surplus exceeds the largest source's own slots (many sources
    against a small epoch: 919 uniform sources in a 10,000-slot epoch round
    to 919 × 11 = 10,109), the slots are apportioned
    instead: one per source with w > 0, the rest by largest remainder over
    w · (epoch_size − n). Otherwise the rint rule stands."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    E = int(epoch_size)
    counts = np.rint(w * E).astype(np.int64)
    counts[(w > 0) & (counts == 0)] = 1
    counts[int(np.argmax(w))] += E - int(counts.sum())
    if counts[int(np.argmax(w))] < 1:
        n_pos = int((w > 0).sum())
        if E < n_pos:
            raise ValueError(f"epoch_size {E} is smaller than the {n_pos} sources with weight > 0 "
                             "(every source needs ≥ 1 slot)")
        q = w * (E - n_pos)
        base = np.floor(q).astype(np.int64)
        counts = (w > 0).astype(np.int64) + base
        left = E - int(counts.sum())                   # < number of sources with a fractional part
        counts[np.argsort(-(q - base), kind="stable")[:left]] += 1
    sched = np.repeat(np.arange(len(w), dtype=np.int64), counts)
    np.random.default_rng(seed).shuffle(sched)
    return sched


class MixtureDataset(Dataset):
    """``schedule[i]`` names the source; the sample is drawn from it.

    ``deterministic=False`` (train): one RNG stream per (seed, rank, worker,
    torch worker seed) — the sequence never repeats across epochs and differs
    per rank/worker. ``deterministic=True`` (val): RNG from (seed, i), so the
    same index always yields the same (episode, base) → comparable val loss.
    """

    def __init__(
        self,
        sources: list[Source],
        schedule: np.ndarray,
        names: list[str],
        weights: list[float],
        seed: int = 0,
        deterministic: bool = False,
        emit_timing: bool = False,
        stream_nonce: bool = True,
        worker_affinity: bool = True,
        groups: list[str] | None = None,
    ):
        if any(s.total_valid == 0 for s in sources):
            raise ValueError("every source must have ≥ 1 valid base step")
        self.sources = list(sources)
        self.schedule = np.asarray(schedule, dtype=np.int64)
        self.names = list(names)
        # The ordered stats-group list that every sample's ``group_index`` indexes
        # (build_loaders passes the mixture's; default: one group per name).
        self.groups = list(groups) if groups is not None else list(self.names)
        self.weights = [float(w) for w in weights]
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        self.emit_timing = bool(emit_timing)
        # Train-stream salt, drawn once at construction (before workers fork).
        # Without it the per-worker stream is a pure function of (seed, rank,
        # worker), so a run resumed at step N re-draws the same (episode, base)
        # sequence it already saw from step 0. stream_nonce=False restores the
        # exactly reproducible (replaying) stream.
        self.nonce = (int(time.time_ns()) & 0xFFFFFFFF) if (stream_nonce and not deterministic) else 0
        self.worker_affinity = bool(worker_affinity) and not deterministic
        self._rng: np.random.Generator | None = None
        self._affinity_done = False
        # (source index, episode position) pairs that failed to load in THIS worker (train only): never drawn again
        # by it, so a corrupt video in a worker's file share cannot exhaust the retries.
        self._bad: set[tuple[int, int]] = set()

    def __len__(self) -> int:
        return int(len(self.schedule))

    def _stream_rng(self) -> np.random.Generator:
        if self._rng is None:
            wi = get_worker_info()
            rank = 0
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
            else:
                rank = int(os.environ.get("RANK", 0))
            wid = wi.id if wi is not None else 0
            wseed = (int(wi.seed) if wi is not None else int(torch.initial_seed())) & 0xFFFFFFFF
            self._rng = np.random.default_rng([self.seed, rank, wid, wseed, self.nonce])
        return self._rng

    MAX_RETRIES = 3
    MAX_SKIP_DRAWS = 64       # train: redraws past episodes this worker already found undecodable
    FALLBACK_SOURCES = 8      # train: other schedule slots tried (once each) when a source exhausts its retries

    def _apply_affinity(self) -> None:
        if self._affinity_done:
            return
        self._affinity_done = True
        wi = get_worker_info()
        if wi is None or not self.worker_affinity:
            return
        for src in self.sources:
            src.set_worker_partition(int(wi.id), int(wi.num_workers))

    def _draw(self, si: int, rng: np.random.Generator) -> tuple[int, int]:
        src = self.sources[si]
        ep_pos, base = src.pick(rng)
        if not self.deterministic and self._bad:
            for _ in range(self.MAX_SKIP_DRAWS):
                if (si, ep_pos) not in self._bad:
                    break
                ep_pos, base = src.pick(rng)
        return ep_pos, base

    def _sample_source(self, si: int, rng: np.random.Generator, tries: int):
        """(sample, None), or (None, last exception) after ``tries`` failed draws from source ``si``."""
        src, err = self.sources[si], None
        for _ in range(tries):
            ep_pos, base = self._draw(si, rng)
            try:
                return src.sample(ep_pos, base, None if self.deterministic else rng), None
            except (MemoryError, BlockingIOError):
                raise                                   # systemic (threads / RAM), never a bad clip
            except Exception as e:  # noqa: BLE001 — one bad clip must not kill a 100k-step run
                err = e
                if not self.deterministic:
                    self._bad.add((si, int(ep_pos)))
                logger.warning("[mixture] %s ep=%d base=%d: %s: %s — resampling",
                               src.name, int(src.episodes[ep_pos]), int(base), type(e).__name__, e)
        return None, err

    def __getitem__(self, i: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        c0 = time.process_time()
        self._apply_affinity()
        si = int(self.schedule[i])
        rng = np.random.default_rng([self.seed, int(i)]) if self.deterministic else self._stream_rng()
        out, err = self._sample_source(si, rng, self.MAX_RETRIES + 1)
        if out is None and not self.deterministic:
            # the scheduled source failed MAX_RETRIES + 1 times in this worker: take this slot from the next sources
            # of the schedule (once each) rather than kill the run; val (deterministic) keeps raising
            for k in range(1, min(self.FALLBACK_SOURCES, len(self.schedule) - 1) + 1):
                sj = int(self.schedule[(i + k) % len(self.schedule)])
                if sj == si:
                    continue
                logger.warning("[mixture] %s: %d draws failed in this worker -> slot %d from %s",
                               self.sources[si].name, self.MAX_RETRIES + 1, int(i), self.sources[sj].name)
                out, _ = self._sample_source(sj, rng, 1)
                if out is not None:
                    break
        if out is None:
            raise err
        if self.emit_timing:
            out["load_ms"] = torch.tensor((time.perf_counter() - t0) * 1e3, dtype=torch.float32)
            out["cpu_ms"] = torch.tensor((time.process_time() - c0) * 1e3, dtype=torch.float32)
        return out

    def source_counts(self) -> np.ndarray:
        return np.bincount(self.schedule, minlength=len(self.sources))


# --------------------------------------------------------------------------- #
# Builder                                                                     #
# --------------------------------------------------------------------------- #


def _split_episodes(all_eps: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_eps))
    n_val = max(1, math.ceil(len(all_eps) * float(val_fraction))) if len(all_eps) > 1 else 0
    return np.sort(all_eps[perm[n_val:]]), np.sort(all_eps[perm[:n_val]])


def _subsample(eps: np.ndarray, k: int | None, seed: int) -> np.ndarray:
    if k is None or len(eps) <= int(k):
        return eps
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(eps, size=int(k), replace=False))


def group_split_seed(seed: int, group: str) -> list[int]:
    """Seed of a multi-spec group's val draw: (val_split_seed, crc32(group id)) —
    stable across processes and Python versions (no ``hash()``)."""
    return [int(seed), zlib.crc32(str(group).encode("utf-8"))]


def split_group(group: str, member_eps: dict[str, np.ndarray], val_fraction: float,
                seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Validation split of one stats group: ``{spec name: (train eps, val eps)}``.

    One member: ``_split_episodes(eps, val_fraction, seed)`` exactly — every
    legacy spec is this case. Several members: the
    (spec, episode) pairs are pooled in spec-name order (independent of the
    selection order), permuted by ``default_rng(group_split_seed(seed, group))``
    and the first ``max(1, ceil(n · val_fraction))`` pairs (none when n ≤ 1)
    are val. A member may end with no val episodes (or, for a tiny member, no
    train episodes; build_sources then drops it like any spec without train
    steps)."""
    if len(member_eps) == 1:
        ((name, eps),) = member_eps.items()
        return {name: _split_episodes(np.asarray(eps, np.int64), val_fraction, seed)}
    names = sorted(member_eps)
    parts = [np.asarray(member_eps[nm], np.int64) for nm in names]
    eps_cat = np.concatenate(parts) if parts else np.zeros(0, np.int64)
    owner = np.repeat(np.arange(len(names)), [len(p) for p in parts])
    n = len(eps_cat)
    perm = np.random.default_rng(group_split_seed(seed, group)).permutation(n)
    n_val = max(1, math.ceil(n * float(val_fraction))) if n > 1 else 0
    is_val = np.zeros(n, dtype=bool)
    is_val[perm[:n_val]] = True
    return {nm: (np.sort(eps_cat[(owner == k) & ~is_val]), np.sort(eps_cat[(owner == k) & is_val]))
            for k, nm in enumerate(names)}


def val_ids_crc32(pairs) -> int:
    """crc32 of a set of (spec name, episode id) val pairs, order-free: the build log and the
    summaries carry it, so a val set that moved (a pooled group's split depends on which members
    are selected — split_group) is visible between two runs."""
    keys = sorted(f"{name}/{int(ep)}" for name, ep in pairs)
    return zlib.crc32("\n".join(keys).encode("utf-8"))


def _deltas(modality_configs: dict[str, Any] | None) -> dict[str, list[int]]:
    """Accept the Hydra shape {modality: {"delta_indices": [...]}} and the bare
    {modality: [...]} shape; default = the RoboCasa window."""
    return {
        m: [int(x) for x in (cfg["delta_indices"] if hasattr(cfg, "keys") else cfg)]
        for m, cfg in (modality_configs or {}).items()
    } or dict(DEFAULT_DELTAS)


def build_sources(
    *,
    oxe_root: str | Path = DEFAULT_OXE_ROOT,
    robocasa_root: str | Path | None = None,
    robocoin_root: str | Path | None = None,
    agibot_root: str | Path | None = None,
    agibot_dex_root: str | Path | None = None,
    robotwin_root: str | Path | None = None,
    stats_dir: str | Path | None = None,
    action_space: str = "eef_delta7",
    datasets: str | list[str] = "gam_all",
    weights: str | dict[str, float] = "gam",
    normalization: str = "q01_q99",
    clip: float | None = None,
    image_size: int | list[int] = 224,
    views: tuple[str, ...] = ("primary", "wrist"),
    missing_view: str = "zeros",
    modality_configs: dict[str, dict[str, Any]] | None = None,
    val_episode_fraction: float = 0.02,
    val_split_seed: int = 0,
    max_episodes_per_dataset: int | None = None,
    filters: bool = True,
    crop_scale: float | None = None,
    decode_threads: str = "none",
    decode_device: str | dict[str, str] = "cpu",
    decode_backend: str = "auto",
    container_cache: int = 8,
    decoder_cache: int = 32,
    cpu_decoder_cache: int = 512,
    drop_evicted_video_cache: bool = False,
    lang_encoder: str | None = None,
    lang_cache_dir: str | Path | None = None,
    lang_tokens: int = 0,
    seed: int = 0,
    strict_sources: bool = False,
    openwam_stats: str | Path | None = None,
    rot_target: float = 0.5,
    rot_cap: float = 2.5,
    proprio_token: str = "none",
    language_rows: str = "episode",
    action_frame: str = "step",
    video_check: str = "open",
    video_known_bad: str | Path | None = None,
    keep_ranges: bool = False,
    skip_far_frames: int = 0,
    skip_far_max: int = 8,
    skip_group: int = 4,
    tail_pad: bool = False,
    tail_pad_min_rows: int | None = None,
    grade_past_end: int | None = None,
    u80_joints: Any = None,
) -> tuple[list[Source], list[Source | GroupSource], list[float], list[str], list[dict[str, Any]]]:
    """Per-dataset train sources, per-group val sources, normalized weights, names, summaries.

    ``lang_encoder`` (HF name, e.g. ``google/t5-v1_1-xxl``) attaches the
    precomputed instruction-embedding cache
    ``<lang_cache_dir | stats_dir/lang>/<model_tag>/<dataset>/`` written by
    ``scripts/precompute_lang_embeddings.py``; every instruction of every
    selected dataset must be in it (checked here, once). ``lang_tokens`` > 0
    additionally emits the per-token states padded/truncated to that length.

    ``action_space="u80"`` (data/u80_space.py): per-source adapters + the u80
    camera table; ``clip`` bounds the quantile-normalized dims, ``openwam_stats``
    is the OpenWAM checkpoint dir RoboCasa's adapter needs, ``rot_target`` /
    ``rot_cap`` set the per-dataset rotation gain (q99 |ω| → ``rot_target`` rad,
    capped at ``rot_cap``) and ``proprio_token=u80`` emits ``lang_proprio``. ``strict_sources`` raises (instead of warning) when a
    selected source ends with 0 usable train/val steps or loses > 1 % of its
    episodes to a stale cache — the default (False) drops them with a warning.

    Two-arm sources: ``robocoin_root`` /
    ``agibot_root`` / ``agibot_dex_root`` are the roots of the registry sources
    (the AgiBot ones default under ``oxe_root``). Under u80 every spec belongs
    to ``stats_group_of(spec)``: its encoder loads the group's pooled stats
    (``load_u80_stats``), and validation is per GROUP (``split_group``). The
    return stays a 5-tuple: ``train_src`` / weights / names one per spec (a
    spec without train steps is dropped, or raises under ``strict_sources``);
    ``val_src`` one per group in order of first appearance — a singleton group
    whose id is the spec name (every legacy spec) keeps its plain ``Source``; any other group gets a
    ``GroupSource`` named by the group id over its members' non-empty val
    sources (a group without val steps is dropped, or raises under
    ``strict_sources``). Train ``dataset_index`` = position in ``names``, val
    ``dataset_index`` = position in ``val_src``, and every sample's
    ``group_index`` = position in the ordered group list (``summaries[i]
    ["group_index"]``). ``action_tail_invalid`` in a cache's meta trims each
    window so its action rows never reach the episode's last k rows.
    ``language_rows`` (u80): ``episode`` (default) | ``step`` (the
    per-row step text where the cache has one) | ``pool`` (any action space, needs
    ``lang_encoder``: one text per train sample from ``<lang root>/_pool/<spec>.json``;
    a selected spec without that file, a pool text without a cache row and a train
    episode without a pool entry all refuse the build; val keeps the episode text).

    ``action_frame`` (u80): ``step`` (default) = the per-step
    rows; ``chunk`` = chunk-relative arm actions anchored at each window's
    base row. Chunk mode needs sorted action deltas with d_0 ≥ 0, loads every spec's
    chunk stats (``load_u80_chunk_stats`` with window W = max(action delta) + 1 and reach =
    max delta over video / state / action, both checked against the stats; built by
    ``scripts/compute_oxe_action_stats.py --chunk-stats``) into its encoder, and every
    source reads the per-step span base … base + max(action delta) into
    ``U80Encoder.action_window`` (never clipped).

    ``drop_evicted_video_cache``: every lerobot v3 source's CPU torchcodec path sets the worker's
    ``_CPU_DECODERS.drop_cache``, so a decoder leaving the pool (LRU eviction, a wedged decoder's drop,
    ``clear``) also closes its ``_MmapFile`` and ``posix_fadvise(DONTNEED)``s the file. An
    evicted decoder otherwise leaves every page it faulted in the Linux page cache. The decoded frames are identical; a
    failed release is logged once per worker and never raised. False (default) = off. CUDA
    decoders and pyav containers are untouched.

    ``video_check``: ``open`` (default) = per-file media checks of every
    lerobot v3 source — ``_drop_episodes_missing_shards`` stats every episode's data /
    video files and ``drop_episodes_past_video_end`` opens every unique mp4 (slow: RoboCOIN has
    one mp4 per episode and camera). ``off`` runs neither: it drops
    the known-bad episodes of ``video_known_bad`` (``None`` = ``DEFAULT_VIDEO_AUDIT``; a relative path is the repo's) at the same point, counted as media
    drops for ``strict_sources`` and ``episodes_total``, then stats the data file + one video per
    camera of the source's first and last episode (``probe_media_files``); a miss there runs the
    per-file existence check for that source alone (stats only), so a source with absent files
    still loses its episodes (and fails a strict build). Any other bad clip surfaces at sample time,
    where ``MixtureDataset.__getitem__`` warns and resamples (``MAX_RETRIES``). Listed ids a selected
    source's meta lacks and listed names the registry lacks are warned about (a stale list or a typo
    drops nothing). The decode-backend check opens the first-camera mp4 the probe found. The list is
    ignored under ``open``.

    ``keep_ranges`` (u80; needs ``filters``): ``<stats_dir>/keep/`` holds one
    file per spec in the non-idle-range format (``{"<episode_index>": [[start, end], ...]}``, every kept
    episode listed) plus ``_header.json`` (read once; its ``spec_caches`` record the cache each spec's
    ranges were computed on). Every selected spec — mimicgen's HDF5 source too — takes its base ranges
    from its own keep file in place of ``nonidle_ranges`` (DROID's keep file holds its GAM ranges): a
    window lies inside ONE kept run, an episode absent from the file is never sampled, and the u80
    train / val split (``_usable_episodes``) runs over the same ranges, so such an episode is not drawn
    into val either. Blacklists and the media / cache checks still apply. A keep file computed on
    another cache (header fingerprint, rows or created ≠ the cache meta's, or an episode / run the
    cache does not have) raises; a missing keep file raises under ``strict_sources``, else that spec
    loads without a keep filter (warning). The spec's keep digest goes to ``load_u80_stats`` /
    ``load_u80_chunk_stats``, which refuse stats not built over these ranges
    (``scripts/compute_oxe_action_stats.py --from-cache``). False (default): no keep filter.

    ``skip_far_frames`` E > 0 (``skip_far_max`` J, ``skip_group`` g; the ``action_seq`` skip head,
    the contract of ``data.lerobot_robocasa``): every sample also carries ``skip_video`` {view: uint8
    [E, g, 3, S, S]} (E far latents of g raw frames, up to J latent steps Δ = stride·g past the window,
    every camera, decoded and cropped together with the window), ``skip_action`` [Δ·J, A] (the action
    rows after the window: u80 ``chunk`` continues the window's row-0-anchored actions with the same
    rule and stats, unclipped), ``skip_action_valid`` [Δ·J], ``skip_j`` / ``skip_valid`` [E] and
    ``frame_valid`` [T_lat]. Draw rule "A": a far latent exists only if all its raw frames are inside
    the episode (it may land past an idle cut). The window must be ``[s·i]`` video / ``range((T_lat −
    1)·Δ)`` action deltas. 0 (default): no new keys, no draws.

    ``weights``: a ``mixture_weights`` scheme fixed before the build (``gam`` | ``uniform`` | ``proportional`` |
    {name: w}), or ``"windows"`` (∝ window starts, no per-source floor;
    ``{name: share, ..., "_rest": "windows"}`` (``fixed_shares``): the named sources take exactly
    those shares of the draws, the others ∝ window starts over the rest;
    ``configs/data/mixture_u80.yaml``): each train source's weight ∝ its ``total_valid`` as built — its valid
    base steps over its train episodes, so the weight follows the keep ranges, the tail padding rule, the
    cache's ``action_tail_invalid``, the blacklists and the val split, with no count kept anywhere else.
    ``Source.pick`` is uniform over a source's valid base steps, under worker affinity too (summed over the
    workers: ``Source.set_worker_partition``), so every train window start of the mixture is equally likely,
    up to the schedule's rounding (``schedule_from_weights``; ``build_loaders`` logs its total variation from
    the weights, and affinity's locality cost, ``affinity_summary``). Val keeps ``val_weights`` (a pooled
    group's train weight, ``val_group_weights``, is the sum over its members). Every scheme logs the weight
    and the share of train window starts per family (``family_of``) and per pooled stats group
    (``weight_summary``).

    ``tail_pad`` (OpenWAM's tail padding, ``window_bases``; needs ``tail_pad_min_rows`` m and every
    delta ≥ 0): on every source a window may run past the end of its run (the kept / non-idle run, else
    the episode) and past the episode; a base needs its first m rows inside the run and its first m − 1
    action rows real. Padded action rows are all-False in ``action_mask`` and every sample carries
    ``frame_valid`` [T_lat] (latent t real iff its last raw frame is inside the run; latents of
    ``skip_group`` raw frames, so the video deltas must be ``[s·i]`` with ``(len − 1) % skip_group == 0``);
    padded inputs repeat real rows (``Source.sample``). Chunk stats must have been built with the same m
    (``load_u80_chunk_stats``; ``scripts/compute_oxe_action_stats.py --tail-pad --tail-pad-min-rows``).
    TRAIN sources only (as ``data.lerobot_robocasa``'s tail_pad): val sources take the full-window
    bases, so every val window is fully real (``frame_valid`` still emitted, all True), and the skip head's
    val far draws stay deterministic per (episode, base). The u80 split keeps the padded (train) rule
    (``_usable_episodes``), so the train episodes, their window starts and weights and the val ids are the
    padded build's; val samples the full windows of the same val episodes (summaries: ``val_valid_steps``
    fully real, ``val_padded_steps`` under the padded rule). A val split with padded starts but no fully real
    window (a singleton spec, or every member of a pooled group) keeps its train sources and gets no val
    source: logged by name, never a ``strict_sources`` error; a val split without any window under the padded
    rule is dropped (or raises under ``strict_sources``). False (default): full-window bases.

    ``grade_past_end`` n (needs ``tail_pad``, ``keep_ranges`` and an int ≥ m − 1; no YAML key:
    ``+data.grade_past_end=64``): TRAIN sources' rule of ``window_bases``. The kept run picks the start only
    (s ≤ b < e, b + m ≤ L, b + m − 1 ≤ L − k) and rows grade up to min(e + n, L); on the 65-row window n = 64 is no cap.
    It never reaches ``tpad``, so ``_usable_episodes`` (the split: an episode that gains its first start stays out of
    train and val, and the val ids do not move) and the chunk stats keep the padded rule; a val source ignores it.

    ``u80_joints``: the selected ``JOINT_SOURCES`` sources whose joints join
    their arm slots (``data.u80_space.JointSlots``: action Δq = commanded − measured at row 0, state = measured),
    read from a joint side-car in ``stats_dir`` (``JointCanonicalCache``) and normalized with
    ``load_u80_joint_stats``; u80 with ``action_frame=chunk`` only. None / empty (default): no joint slots.
    """
    if not str(oxe_root):
        raise ValueError("data.oxe_root is not set: pass it, or set the environment variable OXE_ROOT")
    oxe_root = Path(oxe_root)
    stats_dir = Path(stats_dir) if stats_dir else oxe_root / "_stats"
    joint_names = tuple(str(n) for n in (u80_joints or ()))
    if joint_names:
        if action_space != "u80" or action_frame != "chunk":
            raise ValueError(f"u80_joints={list(joint_names)} needs action_space=u80 and action_frame=chunk")
        bad = [n for n in joint_names if n not in JOINT_SOURCES]
        if bad or len(set(joint_names)) != len(joint_names):
            raise ValueError(f"u80_joints={list(joint_names)}: unknown or repeated (JOINT_SOURCES: {sorted(JOINT_SOURCES)})")
    if language_rows not in LANGUAGE_ROWS:
        raise ValueError(f"language_rows must be one of {LANGUAGE_ROWS}, got {language_rows!r}")
    if language_rows == "step" and action_space != "u80":
        raise ValueError("language_rows=step needs action_space=u80 (only u80 caches carry step rows)")
    if language_rows == "pool" and not lang_encoder:
        raise ValueError("language_rows=pool requires lang_encoder (the pool's texts are rows of the language cache)")
    if action_frame not in ACTION_FRAMES:
        raise ValueError(f"action_frame must be one of {ACTION_FRAMES}, got {action_frame!r}")
    if action_frame == "chunk" and action_space != "u80":
        raise ValueError("action_frame=chunk needs action_space=u80 (chunk-relative actions are a u80 encoder mode)")
    if isinstance(video_check, bool) or video_check not in VIDEO_CHECKS:
        hint = (" (a bare YAML off / on parses as a bool: quote it, video_check: \"off\")"
                if isinstance(video_check, bool) else "")
        raise ValueError(f"video_check must be one of {VIDEO_CHECKS}, got {video_check!r}{hint}")
    keeps: KeepRanges | None = None
    n_keep_missing = n_kept_stats_unfiltered = 0
    if keep_ranges:
        if action_space != "u80":
            raise ValueError("keep_ranges needs action_space=u80 (the keep files index the u80 caches)")
        if not filters:
            raise ValueError("keep_ranges replaces the non-idle ranges but keeps the blacklists: it needs "
                             "filters=true")
        keeps = KeepRanges(keep_dir_of(stats_dir))           # the header, read once
    # video_check=off: the known-bad list, read once (never under open: that build stays as it was).
    audit_path, known_bad = load_video_audit(video_known_bad) if video_check == "off" else (None, {})
    unknown = sorted(set(known_bad) - set(ALL_SPECS))
    if unknown:
        logger.warning("[mixture] %s lists %d name(s) that are no spec of the registry (a typo?): %s; ignored",
                       audit_path, len(unknown), unknown)
    n_known_bad = n_probed = 0
    roots = {
        "oxe_root": str(oxe_root),
        "robocasa_root": None if robocasa_root is None else str(robocasa_root),
        "robocoin_root": None if robocoin_root is None else str(robocoin_root),
        "agibot_root": str(agibot_root) if agibot_root else str(oxe_root / DEFAULT_AGIBOT_SUBDIR),
        "agibot_dex_root": str(agibot_dex_root) if agibot_dex_root else str(oxe_root / DEFAULT_AGIBOT_DEX_SUBDIR),
        "robotwin_root": None if robotwin_root is None else str(robotwin_root),      # no default
    }
    specs = select_specs(datasets, action_space)
    absent = sorted(set(joint_names) - {s.name for s in specs})
    if absent:
        raise ValueError(f"u80_joints names {absent}, which data.datasets does not select")
    # weights="windows": ∝ each train source's valid base steps, read off the built sources in pass 3;
    # every other scheme is fixed before the build.
    # weights={name: share, ..., "_rest": "windows"}: resolved ∝ windows, then the named shares fixed
    # (apply_fixed_shares, after the build).
    fixed = fixed_shares(weights)
    if fixed is not None:
        absent = sorted(set(fixed) - {s.name for s in specs})
        if absent:
            raise ValueError(f"fixed-share names {absent}, which data.datasets does not select")
    by_windows = fixed is not None or (isinstance(weights, str) and weights == WINDOW_WEIGHTS)
    w_all = {} if by_windows else mixture_weights(specs, weights)
    deltas = _deltas(modality_configs)
    # The chunk stats are built for the loader's window, W = max(action delta) + 1, and for its
    # valid bases: reach = the max delta over video / state / action (Source.max_delta).
    window = chunk_window(deltas.get("action", [])) if action_frame == "chunk" else None
    reach = (max(int(np.max(deltas[m])) for m in ("video", "state", "action") if len(deltas.get(m) or ()))
             if window is not None else None)
    common = dict(
        action_space=action_space, image_size=exact_hw(image_size) or int(image_size), deltas=deltas,
        views=tuple(views), missing_view=missing_view, crop_scale=crop_scale,
        decode_threads=decode_threads, lang_tokens=int(lang_tokens), language_rows=language_rows,
        action_frame=action_frame,
    )
    if int(skip_far_frames) > 0:                      # off: the Source defaults, no new keys
        common.update(skip_far_frames=int(skip_far_frames), skip_far_max=int(skip_far_max),
                      skip_group=int(skip_group))
    # tail_pad: {"tail_pad_min_rows": m} for _usable_episodes / load_u80_chunk_stats, else empty (as kdig).
    tpad: dict[str, int] = {}
    if not isinstance(tail_pad, (bool, np.bool_)):
        raise ValueError(f"tail_pad must be a bool, got {tail_pad!r}")
    if tail_pad:
        m = check_tail_pad({k: np.asarray(v) for k, v in deltas.items()}, tail_pad_min_rows, "data")
        tpad = {"tail_pad_min_rows": m}
        common.update(tail_pad=True, tail_pad_min_rows=m, skip_group=int(skip_group))
    # grade_past_end: the sources' kwargs only, never tpad (the split and the stats keep the padded rule).
    if grade_past_end is not None:
        if not tail_pad or not keep_ranges:
            raise ValueError(f"grade_past_end={grade_past_end!r} needs tail_pad and keep_ranges (got tail_pad={tail_pad}, "
                             f"keep_ranges={keep_ranges}): the kept runs are what it lets a window start in")
        grade_past_end = check_grade_past_end(grade_past_end, m, "data")
        common.update(grade_past_end=grade_past_end)
    lang_root: Path | None = None
    if lang_encoder:
        lang_root = Path(lang_cache_dir) if lang_cache_dir else stats_dir / "lang"
        lang_root = lang_root / model_tag(lang_encoder)
    elif int(lang_tokens) > 0:
        raise ValueError("lang_tokens > 0 requires lang_encoder")
    # decode_device: "cpu" | "cuda" | {"default": ..., "<dataset>": ...} (per-source override,
    # e.g. keep a long-GOP h264 source on the CPU while AV1 sources use NVDEC).
    dev_map = dict(decode_device) if isinstance(decode_device, dict) or hasattr(decode_device, "keys") else {"default": str(decode_device)}
    dev_default = str(dev_map.get("default", "cpu"))
    if decode_backend not in ("auto", "torchcodec", "pyav"):
        raise ValueError(f"decode_backend must be auto|torchcodec|pyav, got {decode_backend!r}")
    backend = decode_backend                      # "auto" resolves on the first mp4 seen
    # Pass 1, per spec: metadata, cache checks and the usable (+ subsampled)
    # episodes; the split needs every member of a group, so sources come after.
    entries: list[dict[str, Any]] = []
    for di, spec in enumerate(specs):
        t0 = time.time()
        gid = stats_group_of(spec) if action_space == "u80" else spec.name
        keep: dict[int, list[tuple[int, int]]] | None = None
        kdig: dict[str, str] = {}                     # {"keep_digest": ...} for the stats loaders, else empty
        if keeps is not None:
            try:
                keep, digest = keeps.read(spec.name)
                kdig = {"keep_digest": digest}
            except KeepRangesMissing as exc:
                if strict_sources:
                    raise FileNotFoundError(f"[mixture] {exc} (keep_ranges, strict_sources)") from exc
                n_keep_missing += 1
                logger.warning("[mixture] %s; loaded WITHOUT a keep filter (keep_ranges, not strict)", exc)
        if action_space == "u80":
            if normalization != "q01_q99":
                raise ValueError("action_space=u80 normalizes with its own per-source scheme "
                                 "(data/u80_space.py); leave data.normalization at q01_q99")
            u_src = u80_source(spec.name)
            # arm: the per-spec stats; bimanual: the group's pooled stats + the
            # spec's own liveness (load_u80_stats); openwam_robocasa: OpenWAM's own.
            u_stats = load_u80_stats(stats_dir, spec, **kdig) if u_src.kind != "openwam_robocasa" else None
            # Chunk stats for every u80 kind (RoboCasa too: its chunk arm slots use them).
            chunk_stats = (load_u80_chunk_stats(stats_dir, spec, window, reach=reach, **kdig, **tpad)
                           if window is not None else None)
            if not keep_ranges and any(isinstance(x, dict) and (x.get("keep_digest") or x.get("keep_digests"))
                                       for x in (u_stats, chunk_stats)):
                n_kept_stats_unfiltered += 1                  # stats over kept rows, windows over every row
            joint_stats = (load_u80_joint_stats(stats_dir, spec, window, reach=reach, **kdig, **tpad)
                           if spec.name in joint_names else None)
            encoder: U80Encoder | None = U80Encoder(spec, u_stats, clip=clip, rot_target=rot_target,
                                                    rot_cap=rot_cap, openwam_stats=openwam_stats,
                                                    action_frame=action_frame, chunk_stats=chunk_stats,
                                                    joint_stats=joint_stats)
            normalizer = None
            camera_map: dict[str, str | None] | None = dict(u_src.cams)
            cam_keys = u_src.camera_keys
        else:
            stats = load_stats(stats_dir, action_space, spec.name) if normalization != "none" else None
            normalizer = Normalizer(stats, action_space, normalization, clip)
            encoder, camera_map = None, None
            cam_keys = list(spec.cameras.values())
        if spec.name in joint_names:
            cache = JointCanonicalCache(stats_dir, spec.name, JOINT_SOURCES[spec.name],
                                        fingerprint=layout(spec)["fingerprint"])
            logger.info("[mixture] %s: joint slots %d-%d from %s", spec.name, JOINT_SOURCES[spec.name].slots[0],
                        JOINT_SOURCES[spec.name].slots[-1], cache.joint_dir)
        else:
            cache = CanonicalCache(stats_dir, action_space, spec.name,
                                   fingerprint=layout(spec)["fingerprint"] if action_space == "u80" else None)
        if cache.repeated_episodes:
            reps = cache.repeated_episodes
            msg = (f"{spec.name}: canonical cache {cache.dir} holds episode index(es) {reps[:10]} ({len(reps)} "
                   "in all) in more than one block (only the last block is read); rebuild it: "
                   f"{cache_rebuild_hint(stats_dir, action_space, spec.name)}")
            # Bimanual caches: refused — the build leaves every copy out. Other caches
            # (legacy spaces, u80 arm / RoboCasa): a warning only.
            if action_space == "u80" and u_src.kind == "bimanual":
                raise ValueError(msg)
            logger.warning("[mixture] %s", msg)
        if keep is not None:
            # The ranges index this cache's rows: refuse ranges computed on another build of it.
            keeps.check(spec.name, cache.meta, keep, cache.episode_index, cache.length)
        root = Path(resolve_root(spec, roots))
        lang_cache = LangCache(lang_root / spec.name) if lang_root is not None else None
        lang_pool = (LangPool(lang_root / "_pool" / f"{spec.name}.json", lang_cache, spec.name)
                     if language_rows == "pool" else None)
        if language_rows == "step" and cache.has_step_rows and lang_cache is not None:
            _check_lang_coverage(spec.name, cache.steps, lang_cache, "step text")
        if spec.kind == "mimicgen_hdf5":
            demos = list_mimicgen_demos(root)
            rel = [str(Path(f).relative_to(root)) for f in sorted({d[0] for d in demos})]
            if cache.files != rel or len(cache.episode_index) != len(demos):
                raise ValueError(f"{spec.name}: canonical cache does not match the HDF5 files on disk; "
                                 "recompute the stats")
            all_eps = np.arange(len(demos), dtype=np.int64)
            n_total = len(demos)
            _check_lang_coverage(spec.name, (_mimicgen_task(Path(p).stem) for p, _d, _n in demos), lang_cache)
            def mk(eps, training, spec=spec, root=root, demos=demos, normalizer=normalizer, cache=cache, di=di,
                   lang_cache=lang_cache, lang_pool=lang_pool, encoder=encoder, camera_map=camera_map, gid=gid,
                   keep=keep):
                return HDF5Source(spec, root, demos=demos, normalizer=normalizer, cache=cache, dataset_index=di,
                                  episodes=eps, crop_random=training, lang_cache=lang_cache,
                                  lang_pool=lang_pool if training else None, encoder=encoder,
                                  camera_map=camera_map, proprio_token=proprio_token, group=gid,
                                  base_ranges=keep, training=training, **common)
        else:
            info, episodes_df, tasks = load_v3_meta_narrow(root, cam_keys)
            _check_lang_coverage(spec.name, tasks.values(), lang_cache)
            records = _build_episode_records(episodes_df, cam_keys)
            # Episodes the cache build left out on purpose (cache meta excluded_episodes: every copy
            # of a duplicated episode_index, invalid poses): dropped first, before the media checks
            # and the cache ↔ meta check, so they never count as media drops or as missing from the
            # cache (strict_sources), nor in n_meta / episodes_total.
            n_excl = {r: sum(records.pop(int(e), None) is not None for e in eps)
                      for r, eps in cache.excluded_episodes.items()}
            if any(n_excl.values()):
                logger.warning("[mixture] %s: %d episode(s) left out by the cache build (%s); dropped",
                               spec.name, sum(n_excl.values()),
                               ", ".join(f"{r} {n}" for r, n in n_excl.items() if n))
            n_meta = len(records)
            p_tc: str | None = None              # off: a probe-confirmed mp4 for the decode-backend check
            if video_check == "open":
                records = _drop_episodes_missing_shards(root, info, records)
                records = drop_episodes_past_video_end(root, info, records, float(info["fps"]), spec.name)
            else:
                # off: no per-episode stat, no mp4 open. The audited known-bad episodes go where the
                # media drops went (n_media_drop: strict_sources, episodes_total); a bad clip not on
                # the list is left to MixtureDataset.__getitem__'s retry (warn + resample).
                listed = sorted(known_bad.get(spec.name, ()))
                bad = [e for e in listed if records.pop(e, None) is not None]
                if bad:
                    logger.warning("[mixture] %s: dropped %d known-bad episode(s) listed in %s (video_check=off): %s",
                                   spec.name, len(bad), audit_path, bad[:8] + (["..."] if len(bad) > 8 else []))
                # Listed ids this source's meta does not have (the cache build's exclusions aside): a list
                # gone stale after a re-download / re-conversion, or written for another source.
                excl = {int(e) for eps in cache.excluded_episodes.values() for e in eps}
                stale = [e for e in listed if e not in bad and e not in excl]
                if stale:
                    logger.warning("[mixture] %s: %d episode(s) listed in %s are not in its meta/episodes (stale "
                                   "list?): %s", spec.name, len(stale), audit_path,
                                   stale[:8] + (["..."] if len(stale) > 8 else []))
                missing, n_p = probe_media_files(root, info, records)
                n_known_bad += len(bad)
                n_probed += n_p
                if missing:
                    logger.warning("[mixture] %s: video_check=off: %d of %d probed file(s) missing (%s); running "
                                   "the per-file existence check for this source", spec.name, len(missing), n_p,
                                   ", ".join(missing[:3]) + (", ..." if len(missing) > 3 else ""))
                    records = _drop_episodes_missing_shards(root, info, records)
                elif records:
                    # The decode-backend check below opens one mp4: the first episode's first camera, which
                    # the probe just found. The first record left after the filters' blacklist may be one
                    # the probe never saw, and a missing file there reads as "torchcodec unusable" and
                    # switches the whole build to pyav. (After a probe miss every file left was statted.)
                    v_tc = records[min(records)]["videos"][cam_keys[0]]
                    p_tc = str(root / info["video_path"].format(
                        video_key=cam_keys[0], chunk_index=v_tc["chunk"], file_index=v_tc["file"]))
            n_media_drop = n_meta - len(records)
            ranges, blacklist = (load_filters(spec, stats_dir, require=filters, keep=keep) if filters
                                 else (None, set()))
            n_total = len(records)
            for ep in blacklist:
                records.pop(ep, None)
            # Cache ↔ meta consistency: every episode we may sample must be in
            # the cache with the same length (a stale cache would silently
            # misalign actions and frames).
            eps_arr = np.array(sorted(records), dtype=np.int64)
            in_cache = np.array([cache.has(int(e)) for e in eps_arr], dtype=bool)
            n_miss = int((~in_cache).sum())
            if strict_sources and (n_miss + n_media_drop) > 0.01 * max(n_meta, 1):
                raise ValueError(f"[mixture] {spec.name}: {n_media_drop} episode(s) dropped for missing / short "
                                 f"video files and {n_miss} missing from the canonical cache, of {n_meta} "
                                 "(> 1 %, strict_sources)")
            if not in_cache.all():
                logger.warning("[mixture] %s: %d episode(s) missing from the canonical cache; dropped",
                               spec.name, n_miss)
            eps_arr = eps_arr[in_cache]
            cl = cache.length[[cache.pos(int(e)) for e in eps_arr]]
            ml = np.array([records[int(e)]["length"] for e in eps_arr], dtype=np.int64)
            if not np.array_equal(cl, ml):
                raise ValueError(f"{spec.name}: canonical cache episode lengths differ from meta/episodes "
                                 f"for {int((cl != ml).sum())} episode(s); recompute the stats")
            all_eps = eps_arr
            dev = str(dev_map.get(spec.name, dev_default))
            if backend == "auto" and records:
                p0 = p_tc
                if p0 is None:
                    ep0 = next(iter(records))
                    v0 = records[ep0]["videos"][cam_keys[0]]
                    p0 = str(root / info["video_path"].format(
                        video_key=cam_keys[0], chunk_index=v0["chunk"], file_index=v0["file"]))
                backend = "torchcodec" if _torchcodec_usable(p0) else "pyav"

            # The decode backend is read when the source is built (pass 3), not bound here: a source
            # ahead of the first one with records (all of its episodes dropped) would otherwise keep
            # "auto", which V3Source refuses, instead of the empty-source drop / strict error. Still
            # "auto" then = no v3 source has a record; such a source never decodes ("pyav").
            def mk(eps, training, spec=spec, root=root, info=info, records=records, tasks=tasks,
                   normalizer=normalizer, cache=cache, di=di, ranges=ranges, dev=dev,
                   lang_cache=lang_cache, lang_pool=lang_pool, encoder=encoder, camera_map=camera_map, gid=gid):
                be = "pyav" if backend == "auto" else backend  # noqa: B023 — late-bound on purpose (above)
                return V3Source(spec, root, info=info, records=records, tasks=tasks, normalizer=normalizer,
                                cache=cache, dataset_index=di, episodes=eps, base_ranges=ranges,
                                crop_random=training, container_cache=container_cache,
                                decoder_cache=decoder_cache, cpu_decoder_cache=cpu_decoder_cache,
                                drop_evicted_video_cache=drop_evicted_video_cache,
                                decode_device=dev, decode_backend=be, lang_cache=lang_cache,
                                lang_pool=lang_pool if training else None,
                                encoder=encoder, camera_map=camera_map, proprio_token=proprio_token,
                                group=gid, training=training, **common)
        if action_space == "u80":
            # u80 splits train/val over the episodes that fit the window (and,
            # for DROID, one non-idle run) so a strict build cannot fail on a
            # val split made of too-short episodes; the legacy split is unchanged.
            # Under tail_pad the split keeps the TRAIN (padded) rule although val
            # windows are full-window only: the train episodes, their window starts
            # (weights) and the val ids stay those of the padded build.
            ranges_u = keep if spec.kind == "mimicgen_hdf5" else ranges   # keep None: the plain split
            all_eps = _usable_episodes(all_eps, cache, deltas, ranges_u, **tpad)
        all_eps = _subsample(all_eps, max_episodes_per_dataset, seed + di)
        entries.append(dict(spec=spec, di=di, group=gid, mk=mk, all_eps=all_eps, n_total=n_total,
                            seconds=time.time() - t0, keep=keep))

    # Pass 2, per group: the validation split.
    members: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        members.setdefault(e["group"], []).append(e)
    for gid, mem in members.items():
        split = split_group(gid, {e["spec"].name: e["all_eps"] for e in mem}, val_episode_fraction, val_split_seed)
        for e in mem:
            e["tr"], e["va"] = split[e["spec"].name]

    # Pass 3, per spec: the sources; train emptiness per spec, val per group.
    e_val = {e["spec"].name: e["va"] for e in entries}
    train_src: list[Source] = []
    ws, names, summaries = [], [], []
    val_members: dict[str, list[Source]] = {}
    val_padded_groups: set[str] = set()               # groups whose kept specs have val starts under the train rule
    for e in entries:
        t1 = time.time()
        spec, di, gid = e["spec"], e["di"], e["group"]
        tr, va = e["tr"], e["va"]
        s_tr, s_va = e["mk"](tr, True), e["mk"](va, False)
        summary = dict(
            name=spec.name, dataset_index=di, fps=s_tr.fps, episodes_total=int(e["n_total"]),
            decode_device=getattr(s_tr, "decode_device", "cpu"),
            decode_backend=getattr(s_tr, "decode_backend", "-"),
            episodes_train=int(len(tr)), episodes_val=int(len(va)),
            usable_train_episodes=int(len(s_tr.episodes)), usable_val_episodes=int(len(s_va.episodes)),
            train_valid_steps=int(s_tr.total_valid), weight=None if by_windows else w_all[spec.name],
            val_valid_steps=int(s_va.total_valid), val_padded_steps=int(s_va.total_valid_padded),
            cameras=s_tr.cams,
            meta_seconds=round(e["seconds"] + time.time() - t1, 1),
            window_seconds=round(float(s_tr.max_delta) / float(s_tr.fps), 2),
            group=gid, group_index=None, group_members=len(members[gid]),
            val_crc32=val_ids_crc32((spec.name, ep) for ep in va),
        )
        if getattr(s_tr, "image_hw", None):           # an int run's summary stays as it was
            summary["fit"] = "squash {}x{}".format(*s_tr.image_hw)
        if keeps is not None:
            summary["keep_episodes"] = None if e["keep"] is None else len(e["keep"])
        if int(skip_far_frames) > 0:                  # share of train window starts with ≥ 1 far target
            summary["skip_far_coverage"] = round(s_tr.skip_far_coverage(), 4)
        summaries.append(summary)
        if len(members[gid]) == 1:
            # Singleton group (every legacy spec): dropped unless both splits sample under the
            # train rule (total_valid_padded = total_valid without tail_pad).
            if s_tr.total_valid == 0 or s_va.total_valid_padded == 0:
                if strict_sources:
                    raise ValueError(f"[mixture] {spec.name}: no usable train/val steps under this window "
                                     f"(train {s_tr.total_valid}, val {s_va.total_valid}; strict_sources)")
                logger.warning("[mixture] %s: no usable train/val steps under this window — dropped", spec.name)
                continue
        elif s_tr.total_valid == 0:
            # A member of a pooled group: dropped from both splits without train steps.
            if strict_sources:
                raise ValueError(f"[mixture] {spec.name} (group {gid}): no usable train steps under this "
                                 f"window ({len(tr)} train / {len(va)} val episodes; strict_sources)")
            logger.warning("[mixture] %s (group %s): no usable train steps under this window — dropped",
                           spec.name, gid)
            continue
        train_src.append(s_tr)
        ws.append(float(s_tr.total_valid) if by_windows else w_all[spec.name])
        names.append(spec.name)
        if s_va.total_valid > 0:
            val_members.setdefault(gid, []).append(s_va)
        if s_va.total_valid_padded > 0:
            val_padded_groups.add(gid)
    if not train_src:
        raise RuntimeError("mixture is empty")
    val_src: list[Source | GroupSource] = []
    no_full_val: list[str] = []
    for gid, mem in members.items():
        vm = val_members.get(gid, [])
        if not vm:
            if gid in val_padded_groups:
                # tail_pad, train sources only: the group's val episodes hold padded window starts but no
                # fully real one (every val episode / kept run shorter than the window). Its train sources
                # stay; it gets no val source (counted in the build log, never a strict_sources error).
                no_full_val.append(gid)
                continue
            if len(mem) > 1 and any(e["spec"].name in names for e in mem):
                if strict_sources:
                    raise ValueError(f"[mixture] group {gid}: no usable val steps under this window over its "
                                     f"{len(mem)} member(s) (strict_sources)")
                logger.warning("[mixture] group %s: no usable val steps under this window — no val source", gid)
            continue
        if len(mem) == 1 and vm[0].name == gid:
            val_src.append(vm[0])                          # legacy: the plain Source
        else:
            val_src.append(GroupSource(gid, vm))
    z = sum(ws)
    ws = [x / z for x in ws]
    if fixed is not None:
        ws = apply_fixed_shares(names, ws, fixed)
    if by_windows:                                    # the resolved weights (0: a dropped spec)
        w_of = dict(zip(names, ws, strict=True))
        for s in summaries:
            s["weight"] = w_of.get(s["name"], 0.0)
    group_order = assign_indices(train_src, val_src, list(members))
    gpos = {g: k for k, g in enumerate(group_order)}
    for s in summaries:
        s["group_index"] = gpos.get(s["group"])
    lang_note = ""
    if lang_root is not None:
        d = train_src[0].lang_cache.dim if train_src[0].lang_cache is not None else 0
        lang_note = f", language={lang_encoder} ({d}d pooled{f' + {int(lang_tokens)} tokens' if int(lang_tokens) > 0 else ''})"
    if language_rows != "episode":
        lang_note += f", language_rows={language_rows}"
    if action_frame != "step":
        lang_note += f", action_frame={action_frame} (W={window})"
    if tpad:
        lang_note += (f", tail_pad (min rows {tpad['tail_pad_min_rows']}, latent group {int(skip_group)}; train "
                      "sources only)")
    if grade_past_end is not None:
        lang_note += (f", grade_past_end={grade_past_end} (train starts anywhere inside a kept run, graded to "
                      f"min(e + {grade_past_end}, L); split and stats on the padded rule)")
    if video_check != "open":
        lang_note += (f", video_check={video_check} ({n_known_bad} known-bad episode(s) dropped per "
                      f"{audit_path.name}, {n_probed} files probed)")
    if keeps is not None:
        lang_note += (f", keep_ranges={keeps.dir} (header {keeps.header_sha256[:12]}"
                      + (f", {n_keep_missing} spec(s) WITHOUT a keep file" if n_keep_missing else "") + ")")
    if n_kept_stats_unfiltered:
        logger.warning("[mixture] %d spec(s) load stats built over keep ranges (a keep digest) while "
                       "keep_ranges is off: the windows span every row but the normalization saw the kept rows "
                       "only; set data.keep_ranges=true, or point stats_dir at stats over every row",
                       n_kept_stats_unfiltered)
    pooled = [s for s in val_src if isinstance(s, GroupSource)]
    group_note = f", {len(group_order)} groups / {len(val_src)} val sources" if pooled else ""
    lines = [f"[mixture] {action_space}, A={ACTION_DIM[action_space]}, {len(names)} sources{group_note}{lang_note}:"]
    for s in summaries:
        w = ws[names.index(s["name"])] if s["name"] in names else 0.0
        lines.append(
            f"  {s['name']:<32s} fps={s['fps']:>4g} eps={s['episodes_train']:>7d}/{s['episodes_val']:<5d}"
            f" usable={s['usable_train_episodes']:>7d} steps={s['train_valid_steps']:>10d}"
            f" w={w:.4f}" + (f" win={s['window_seconds']}s" if action_space == "u80" else "")
            + f" cams={list(s['cameras'])}" + (f" fit={s['fit']}" if "fit" in s else "")
            + f" dec={s['decode_device']}/{s['decode_backend']} ({s['meta_seconds']}s)"
        )
    scheme = (weights if isinstance(weights, str)
              else f"windows + fixed {', '.join(f'{k} {v:g}' for k, v in fixed.items())}" if fixed is not None
              else "mapping")
    lines += weight_summary(train_src, ws, scheme)
    for g in pooled:
        crc = val_ids_crc32((s["name"], ep) for s in summaries if s["group"] == g.name
                            for ep in e_val.get(s["name"], ()))
        lines.append(f"  val group {g.name:<38s} members={len(g.members)}/{len(members[g.name])}"
                     f" eps={len(g.episodes):>6d} steps={g.total_valid:>10d} val_crc32={crc:08x}"
                     " (the split pools the SELECTED members: another selection draws another val set)")
    if tpad:
        # Train-only tail padding: every val window is fully real; the split (and so the val ids) is the padded
        # build's, so val keeps the full windows of the same episodes.
        kept = [s for s in summaries if s["name"] in names]
        v_full, v_pad = sum(s["val_valid_steps"] for s in kept), sum(s["val_padded_steps"] for s in kept)
        lines.append(f"  val windows: fully real only (tail_pad pads train windows): {v_full:,d} of the "
                     f"{v_pad:,d} padded-rule starts of the val split ({100 * v_full / max(v_pad, 1):.2f} %), "
                     f"{len(val_src)} val sources")
        if no_full_val:
            lost = {g: sum(s["val_padded_steps"] for s in kept if s["group"] == g) for g in no_full_val}
            msg = (f"{len(no_full_val)} group(s) without a fully real val window, no val source (train kept): "
                   + ", ".join(f"{g} ({n:,d} padded-rule starts)" for g, n in lost.items()))
            lines.append(f"  val: {msg}")
            logger.warning("[mixture] %s", msg)
    if int(skip_far_frames) > 0:
        # Share of train window starts with >= 1 far target, per group (steps-weighted).
        by_g: dict[str, list[float]] = {}
        for s in summaries:
            cov = s.get("skip_far_coverage")
            if cov is not None and cov == cov and s["name"] in names:
                acc = by_g.setdefault(s["group"], [0.0, 0.0])
                acc[0] += cov * s["train_valid_steps"]
                acc[1] += s["train_valid_steps"]
        cov_g = {g: a[0] / a[1] for g, a in by_g.items() if a[1] > 0}
        tot = sum(a[1] for a in by_g.values())
        lines.append(f"  skip far targets (E={int(skip_far_frames)}, J={int(skip_far_max)}, g={int(skip_group)}): "
                     f"{sum(a[0] for a in by_g.values()) / max(tot, 1):.3f} of train window starts have >= 1; "
                     "lowest groups: " + ", ".join(f"{g}={c:.3f}" for g, c in sorted(cov_g.items(),
                                                                                    key=lambda x: x[1])[:5]))
    logger.info("\n".join(lines))
    return train_src, val_src, ws, names, summaries


def weight_summary(train_src: list[Any], ws: list[float], scheme: str) -> list[str]:
    """Build-log lines: per family (``family_of``) and, when a stats group pools several specs, per stats
    group, the summed mixture weight next to the share of the train window starts (valid base steps),
    largest weight first. Under ``weights="windows"`` the two shares agree by construction (the draws follow
    the weights: ``Source.pick`` is uniform within a source, worker affinity included)."""
    tot = sum(int(s.total_valid) for s in train_src)
    fam: dict[str, list[float]] = {}
    grp: dict[str, list[float]] = {}
    for s, w in zip(train_src, ws, strict=True):
        for acc, key in ((fam, family_of(s.spec)), (grp, s.group)):
            a = acc.setdefault(key, [0.0, 0, 0])
            a[0] += float(w)
            a[1] += int(s.total_valid)
            a[2] += 1

    def rows(acc: dict[str, list[float]], width: int) -> list[str]:
        return [f"    {k:<{width}s} w={100 * a[0]:6.2f} %  windows={100 * a[1] / max(tot, 1):6.2f} %"
                f"  ({int(a[1]):,d} starts, {int(a[2])} source(s))"
                for k, a in sorted(acc.items(), key=lambda kv: (-kv[1][0], kv[0]))]

    lines = [f"  weights={scheme}: {len(train_src)} train sources, {tot:,d} train window starts; per family:"]
    lines += rows(fam, 12)
    if any(a[2] > 1 for a in grp.values()):
        lines.append("  per stats group:")
        lines += rows(grp, 48)
    return lines


def affinity_summary(train_src: list[Any], ws: list[float], num_workers: int, top: int = 5) -> str:
    """Build-log line for worker-to-file affinity at ``num_workers`` loader workers per rank: how many train
    sources ``Source.file_partition`` splits by file (computed here as every worker will), and the share of
    draws made over the whole source instead of the drawing worker's files — per source 1 − mean(load) /
    max(load), what ``Source.set_worker_partition`` spends to keep the union uniform over its valid base steps —
    over the mixture (weighted by ``ws``) and for the ``top`` highest sources. A locality (decoder reuse)
    figure, not a sampling bias."""
    off: list[tuple[float, str]] = []
    mixture = 0.0
    for s, w in zip(train_src, ws, strict=True):
        plan = s.file_partition(int(num_workers)) if hasattr(s, "file_partition") else None
        if plan is None:
            continue
        load = plan[1]
        f = 1.0 - float(load.mean()) / float(load.max())
        off.append((f, s.name))
        mixture += float(w) * f
    worst = sorted(off, key=lambda x: (-x[0], x[1]))[:top]
    return (f"[mixture] worker affinity ({int(num_workers)} workers): {len(off)} of {len(train_src)} train sources "
            f"split by file (the rest shared by every worker); draws over the whole source instead of the worker's "
            f"own files (they keep each source uniform over its window starts): {100 * mixture:.2f} % of the "
            "mixture; highest: "
            + (", ".join(f"{n}={100 * f:.1f} %" for f, n in worst) or "none"))


def assign_indices(train_src: list[Any], val_src: list[Any], groups: list[str]) -> list[str]:
    """Contiguous indices after drops (replaces the old zip over train / val): train
    ``dataset_index`` = position in ``train_src`` (the train loader's ``names``), val
    ``dataset_index`` = position in ``val_src`` (the val loader's ``names``), and
    ``group_index`` = position of the source's group in the returned list, which is
    ``groups`` (first-appearance order) restricted to groups that kept a source.
    A ``GroupSource`` fans both indices out to its members. With every group a
    singleton that kept both splits, all three indices coincide (legacy)."""
    kept = {s.group for s in train_src} | {s.group for s in val_src}
    order = [g for g in dict.fromkeys(groups) if g in kept]
    missing = sorted(kept - set(order))
    if missing:
        raise ValueError(f"assign_indices: groups {missing[:8]} are not in the group list")
    gpos = {g: k for k, g in enumerate(order)}
    for i, s in enumerate(train_src):
        s.dataset_index = i
        s.group_index = gpos[s.group]
    for j, s in enumerate(val_src):
        s.dataset_index = j
        s.group_index = gpos[s.group]
    return order


def _release_decoders_at_exit() -> None:
    """Drop every cached decoder while the CUDA context is still alive.

    Spawned cuda workers can still crash at teardown with this hook (harmless
    for the samples, but a clean exit then ends in a DataLoader RuntimeError)."""
    _DECODERS.clear()
    _CPU_DECODERS.clear()
    if torch.cuda.is_initialized():
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass


def _check_lang_coverage(name: str, texts, lang_cache: LangCache | None, what: str = "instruction") -> None:
    """Every non-empty instruction of a source must have a cache row (once, at
    build time — a miss inside a worker would kill a run hours in). ``build_sources``
    passes every text the loader can emit: the episode / task texts (``language_rows:
    episode``, and step's fallback on rows without a step label) and, under
    ``language_rows: step``, the cache's whole ``steps.json`` vocabulary (``what`` =
    ``"step text"``)."""
    if lang_cache is None:
        return
    missing = lang_cache.missing(lang_key(t) for t in texts)
    if missing:
        raise ValueError(
            f"{name}: {len(missing)} {what}(s) missing from the language cache {lang_cache.dir} "
            f"(e.g. {missing[0][:80]!r}). Recompute it:\n"
            f"  uv run python scripts/precompute_lang_embeddings.py --datasets {name} "
            f"--model {lang_cache.model} --out-dir {lang_cache.dir.parent.parent}"
        )


def _worker_init(_: int) -> None:
    torch.set_num_threads(1)
    # Forked workers inherit the parent's decoder objects (the backend probe,
    # any main-process sample): never share an FFmpeg decoder across processes.
    _DECODERS.clear()
    _CPU_DECODERS.clear()
    atexit.register(_release_decoders_at_exit)


def build_loaders(
    batch_size: int,
    num_workers: int = 8,
    persistent_workers: bool = True,
    pin_memory: bool = True,
    drop_last: bool = True,
    prefetch_factor: int = 4,
    epoch_size: int = 1_000_000,
    val_samples_per_source: int = 64,
    val_weights: str = "uniform",
    seed: int = 0,
    emit_timing: bool = False,
    stream_nonce: bool = True,
    worker_affinity: bool = True,
    in_order: bool = True,
    val_order: str = "grouped",
    val_num_workers: int | None = None,
    val_persistent_workers: bool | None = None,
    **source_kwargs: Any,
) -> tuple[DataLoader, DataLoader]:
    """Hydra ``_target_`` for ``configs/data/oxe_gam.yaml``.

    Train: ``epoch_size`` indices, GAM schedule (exact shares), shuffled by the
    DataLoader each epoch; accelerate shards batches across ranks. Val: a fixed,
    source-grouped index list over the val sources (one per stats group; the val
    loader's ``names`` are the group ids, so the trainer logs ``val_src/<group>``)
    — ``val_samples_per_source`` (rounded up to a multiple of ``batch_size``) per
    val source under ``val_weights="uniform"``, or ∝ the summed train weights of
    the group's specs (≥ one batch each) under ``"train"``. With every group a
    singleton (all legacy mixtures) this is one val set per source.
    ``val_num_workers`` / ``val_persistent_workers`` give the val DataLoader its
    own worker count / persistence (None = ``num_workers`` / ``persistent_workers``); val samples are a pure function of their
    index, so neither changes the val batches.
    Every other keyword (``action_frame``, ``language_rows``, ``video_check`` /
    ``video_known_bad``, the roots, ...) goes to ``build_sources`` unchanged.
    """
    train_src, val_src, ws, names, summaries = build_sources(seed=seed, **source_kwargs)
    groups = ordered_groups(summaries)
    train = MixtureDataset(train_src, schedule_from_weights(np.asarray(ws), int(epoch_size), seed),
                           names, ws, seed=seed, deterministic=False, emit_timing=emit_timing,
                           stream_nonce=stream_nonce, worker_affinity=worker_affinity, groups=groups)
    bs = int(batch_size)
    val_names = [s.name for s in val_src]
    val_ws = val_group_weights(train_src, ws, val_src)
    counts = val_counts(val_ws, int(val_samples_per_source), bs, val_weights)
    val = MixtureDataset(val_src, val_schedule(counts, bs, val_order),
                         val_names, val_ws, seed=seed + 1, deterministic=True, emit_timing=emit_timing,
                         groups=groups)

    def loader_kw(workers: int, persistent: bool) -> dict[str, Any]:
        kw = dict(
            batch_size=bs, num_workers=workers, pin_memory=bool(pin_memory),
            persistent_workers=persistent and workers > 0,
            worker_init_fn=_worker_init,
        )
        if workers > 0:
            kw["prefetch_factor"] = int(prefetch_factor)
            # in_order=False lets a fast worker's batch overtake a slow one's (the
            # per-sample tail is long).
            kw["in_order"] = bool(in_order)
            # CUDA in a forked worker is unsafe: spawn when any source decodes on the GPU
            # (workers then re-import torch/torchcodec: ~5–10 s startup, once with
            # persistent_workers).
            if any(getattr(src, "decode_device", "cpu") == "cuda" for src in train_src):
                kw["multiprocessing_context"] = "spawn"
        return kw

    # None = the train loader's value; persistence is gated on the val count (0 workers cannot persist).
    # Non-persistent val workers fork at every iter() over the val loader (the Trainer's startup batch
    # visual and cka probe, each eval's loss and modes passes) and exit when that pass ends or is dropped.
    val_workers = int(num_workers if val_num_workers is None else val_num_workers)
    val_persistent = bool(persistent_workers if val_persistent_workers is None else val_persistent_workers)
    train_loader = DataLoader(train, shuffle=True, drop_last=bool(drop_last),
                              **loader_kw(int(num_workers), bool(persistent_workers)))
    val_loader = DataLoader(val, shuffle=False, drop_last=False, **loader_kw(val_workers, val_persistent))
    # The schedule's rounding (≥ 1 slot per source) against the weights: under weights="windows" the
    # departure from uniform over the train window starts (worker affinity adds none: affinity_summary).
    tv = 0.5 * float(np.abs(train.source_counts() / len(train) - np.asarray(ws)).sum())
    logger.info("[mixture] train epoch = %s samples (%s batches of %d; schedule vs weights: total variation "
                "%.2e); val = %s samples (%d sources x ≥%d, single-source batches)",
                f"{len(train):,}", f"{len(train) // bs:,}", bs, tv, f"{len(val):,}", len(val_src), int(counts.min()))
    train_w = (train_loader.num_workers, train_loader.persistent_workers)
    if (val_loader.num_workers, val_loader.persistent_workers) != train_w:
        logger.info("[mixture] val loader: %d workers, persistent_workers=%s (train loader: %d, %s)",
                    val_loader.num_workers, val_loader.persistent_workers, *train_w)
    if train.worker_affinity and int(num_workers) > 1:
        logger.info(affinity_summary(train_src, ws, int(num_workers)))
    return train_loader, val_loader


def ordered_groups(summaries: list[dict[str, Any]]) -> list[str]:
    """The ordered stats-group list behind every sample's ``group_index`` (from
    ``build_sources``' summaries; groups that kept no source are absent)."""
    by_index = {int(s["group_index"]): str(s.get("group", s["name"]))
                for s in summaries if s.get("group_index") is not None}
    return [by_index[k] for k in sorted(by_index)]


def val_group_weights(train_src: list[Any], ws: list[float], val_src: list[Any]) -> list[float]:
    """Per val source: the summed (normalized) train weight of its group's train specs
    (a singleton group: exactly its spec's weight; a group whose specs all lost
    their train steps: 0)."""
    by_group: dict[str, float] = {}
    for s, w in zip(train_src, ws, strict=True):
        g = getattr(s, "group", None) or s.name
        by_group[g] = by_group.get(g, 0.0) + float(w)
    return [by_group.get(getattr(v, "group", None) or v.name, 0.0) for v in val_src]


def val_counts(val_ws: list[float], per: int, batch_size: int, val_weights: str = "uniform") -> np.ndarray:
    """Val samples per val source, whole single-source batches (≥ one each):
    ``uniform`` = ``per`` each; ``train`` = ∝ ``val_ws`` with the same total."""
    n = len(val_ws)
    bs = int(batch_size)
    if val_weights == "uniform":
        counts = np.full(n, int(per), dtype=np.int64)
    elif val_weights == "train":
        counts = np.rint(np.asarray(val_ws) * int(per) * n).astype(np.int64)
    else:
        raise ValueError(f"val_weights must be uniform|train, got {val_weights!r}")
    return np.maximum(np.ceil(counts / bs) * bs, bs).astype(np.int64)


def _usable_episodes(eps: np.ndarray, cache: CanonicalCache, deltas: dict[str, list[int]],
                     ranges: dict[int, list[tuple[int, int]]] | None, *,
                     tail_pad_min_rows: int | None = None) -> np.ndarray:
    """Episodes with ≥ 1 valid base under the window (``window_bases``, the rule of
    ``Source._build_valid``, including the ``action_tail_invalid`` cap on the action rows;
    ``tail_pad_min_rows`` m: ``data.tail_pad``'s rule, None = off)."""
    all_d = np.concatenate([np.asarray(deltas[m]) for m in ("video", "state", "action") if m in deltas])
    lo_d, hi_d = int(all_d.min()), int(all_d.max())
    k = int(getattr(cache, "action_tail_invalid", 0) or 0)
    a_d = np.asarray(deltas.get("action", []))
    if tail_pad_min_rows is not None:
        tail_pad_min_rows = check_tail_pad({m: np.asarray(d) for m, d in deltas.items()}, tail_pad_min_rows)
    rule = dict(min_delta=lo_d, max_delta=hi_d, max_action_delta=int(a_d.max()) if len(a_d) else hi_d,
                tail_invalid=k, tail_pad_min_rows=tail_pad_min_rows)
    keep = []
    for ep in np.asarray(eps, np.int64):
        if not cache.has(int(ep)):
            keep.append(False)
            continue
        length = int(cache.length[cache.pos(int(ep))])
        runs = [None] if ranges is None else ranges.get(int(ep), ())
        keep.append(any(hi > lo for lo, hi, _e in (window_bases(length, run, **rule) for run in runs)))
    return np.asarray(eps, np.int64)[np.asarray(keep, bool)] if len(keep) else np.asarray(eps, np.int64)


def val_schedule(counts: np.ndarray, batch_size: int, order: str = "grouped") -> np.ndarray:
    """Val index → source. ``grouped``: every source's batches in turn.
    ``interleaved``: still one source per batch, but round-robin over sources, so a
    val pass cut short by the trainer's batch caps still covers every source."""
    counts = np.asarray(counts, np.int64)
    if order == "grouped":
        return np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    if order != "interleaved":
        raise ValueError(f"val_order must be grouped|interleaved, got {order!r}")
    bs = int(batch_size)
    queues = [[np.full(bs, i, np.int64)] * (int(c) // bs) for i, c in enumerate(counts)]
    out: list[np.ndarray] = []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop())
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def compute_state_stats_from_cfg(cfg_data: Any) -> dict[str, np.ndarray]:
    """``train.py`` hook: the loader already emits q01/q99-normalized proprio,
    so the model's min/max buffers are identity (−1, +1)."""
    if str(getattr(cfg_data, "action_space", "")) == "u80":
        # The state channels are always supervised (models/dpc.py), which
        # would train absent u80 proprio slots toward 0; u80 feeds proprio via
        # lang_proprio (proprio_token=u80) with model.state_dim=0.
        raise ValueError("action_space=u80 has no state path: set model.state_dim=0 "
                         "(proprio rides data.proprio_token=u80 / model.lang_proprio_dim=80)")
    return {"min": -np.ones(7, dtype=np.float32), "max": np.ones(7, dtype=np.float32)}


__all__ = [
    "ACTION_FRAMES", "ALL_SPECS", "CanonicalCache", "DEFAULT_DELTAS", "DEFAULT_VIDEO_AUDIT", "GroupSource",
    "HDF5Source", "VIDEO_CHECKS",
    "LANGUAGE_ROWS", "MIMICGEN_FPS", "MixtureDataset", "Source", "V3Source", "assign_indices", "build_loaders",
    "REST_KEY", "apply_fixed_shares", "build_sources", "check_grade_past_end", "check_tail_pad", "chunk_window",
    "compute_state_stats_from_cfg", "decode_clip", "fixed_shares",
    "group_split_seed",
    "list_mimicgen_demos", "load_filters", "load_tasks", "load_v3_meta_narrow", "load_video_audit",
    "ordered_groups", "probe_media_files",
    "resize_frames", "schedule_from_weights", "split_group", "val_counts", "val_group_weights",
    "val_schedule", "weight_summary", "window_bases",
]
