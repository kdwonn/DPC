"""LeRobot v2.0 / DROID dataset for dpc.

Layout served:
    dataset_path/
      meta/{info.json, modality.json, episodes.jsonl, tasks.jsonl, stats.json}
      data/chunk-XXX/episode_NNNNNN.parquet
      videos/chunk-XXX/<original_video_key>/episode_NNNNNN.mp4

Public surface:
    LeRobotDroidDataset           — map-style Dataset (debug / non-sharded reference).
    ShardedLeRobotDroidDataset    — IterableDataset with shard-based bulk load + prefetch.
    build_loaders(...)            — Hydra _target_, returns (train_loader, val_loader).
                                    Pick the path via `mode: "naive" | "shard"`.
"""

from __future__ import annotations

import json
import logging
import math
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import av
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

logger = logging.getLogger("dpc.data.droid")


# --------------------------------------------------------------------------- #
# Video decoding (PyAV)                                                       #
# --------------------------------------------------------------------------- #


def _open_decoder(path: str) -> tuple[av.container.InputContainer, av.video.stream.VideoStream]:
    container = av.open(path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    return container, stream


def _decode_frames_at_timestamps(
    container: av.container.InputContainer,
    stream: av.video.stream.VideoStream,
    timestamps: np.ndarray,
) -> np.ndarray:
    """Return frames at the requested timestamps (seconds), shape [L, H, W, 3] uint8.

    Strategy: convert each timestamp to a target pts, seek backward to a bit
    before the earliest target, decode forward collecting any frames within
    the requested pts window, then nearest-neighbor match each requested
    timestamp to a collected frame. Robust under matched-fps DROID and under
    variable-fps LeRobot variants.
    """
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if timestamps.size == 0:
        return np.zeros((0, stream.height, stream.width, 3), dtype=np.uint8)

    tb = float(stream.time_base)
    fps = float(stream.average_rate)
    frame_period_pts = max(1, int(round(1.0 / (fps * tb))))

    targets_pts = np.round(timestamps / tb).astype(np.int64)
    earliest_pts = int(targets_pts.min())
    latest_pts = int(targets_pts.max())

    seek_to = max(0, earliest_pts - 4 * frame_period_pts)
    container.seek(seek_to, stream=stream, backward=True, any_frame=False)

    tol = frame_period_pts  # one full frame of tolerance — generous, fine for matching
    collected: dict[int, np.ndarray] = {}
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        if frame.pts > latest_pts + tol:
            break
        if frame.pts >= earliest_pts - tol:
            collected[int(frame.pts)] = frame.to_ndarray(format="rgb24")

    if not collected:
        raise RuntimeError(
            f"No frames decoded in pts window [{earliest_pts}, {latest_pts}] "
            f"for {container.name!r}"
        )

    pts_array = np.fromiter(collected.keys(), dtype=np.int64)
    out = np.empty((len(targets_pts), stream.height, stream.width, 3), dtype=np.uint8)
    for i, tgt in enumerate(targets_pts):
        nearest_pts = int(pts_array[np.abs(pts_array - tgt).argmin()])
        out[i] = collected[nearest_pts]
    return out


def _decode_video_frames_by_step(
    dataset_path: Path,
    video_path_pattern: str,
    chunk_size: int,
    ep: int,
    original_video_key: str,
    timestamps: np.ndarray,
) -> np.ndarray:
    """Open + decode + close. Used by both the naive map-style class (per
    __getitem__) and the sharded class (per-shard bulk decode)."""
    chunk = ep // chunk_size
    path = dataset_path / video_path_pattern.format(
        episode_chunk=chunk, episode_index=ep, video_key=original_video_key
    )
    container, stream = _open_decoder(str(path))
    try:
        return _decode_frames_at_timestamps(container, stream, timestamps)
    finally:
        container.close()


# --------------------------------------------------------------------------- #
# Key resolution + normalization (shared by both classes)                     #
# --------------------------------------------------------------------------- #


def _normalization_arrays(
    stats: dict,
    normalization: str,
    skip_normalize_substrings: tuple[str, ...],
    original_key: str,
    start: int,
    end: int,
    short_name: str,
) -> dict[str, np.ndarray] | None:
    if normalization == "none":
        return None
    if any(s in short_name for s in skip_normalize_substrings):
        return None
    col = stats.get(original_key)
    if col is None:
        return None
    s = np.asarray
    if normalization == "q01_q99":
        return {"lo": s(col["q01"], dtype=np.float32)[start:end], "hi": s(col["q99"], dtype=np.float32)[start:end]}
    if normalization == "mean_std":
        return {"mean": s(col["mean"], dtype=np.float32)[start:end], "std": s(col["std"], dtype=np.float32)[start:end]}
    raise ValueError(f"Unknown normalization {normalization!r}")


def _resolve_key(
    modality: str,
    key: str,
    modality_meta: dict,
    stats: dict,
    normalization: str,
    skip_normalize_substrings: tuple[str, ...],
) -> dict[str, Any]:
    """Per-key bookkeeping: parquet column + slice + normalization stats."""
    spec: dict[str, Any] = {"modality": modality}
    if modality == "video":
        short = key.removeprefix("video.")
        original = modality_meta["video"][short].get("original_key") or f"observation.images.{short}"
        spec.update(short=short, original_key=original)
        return spec
    if modality in ("state", "action"):
        short = key.removeprefix(f"{modality}.")
        sub_meta = modality_meta[modality][short]
        original = sub_meta.get("original_key") or ("observation.state" if modality == "state" else "action")
        start, end = int(sub_meta["start"]), int(sub_meta["end"])
        spec.update(short=short, original_key=original, start=start, end=end)
        spec["normalize"] = _normalization_arrays(
            stats, normalization, skip_normalize_substrings, original, start, end, short
        )
        return spec
    if modality == "language":
        spec.update(original_key=key)
        return spec
    raise ValueError(f"Unknown modality {modality!r}")


def _apply_norm(x: np.ndarray, n: dict[str, np.ndarray] | None) -> np.ndarray:
    if n is None:
        return x.astype(np.float32, copy=False)
    if "lo" in n:
        denom = np.clip(n["hi"] - n["lo"], 1e-6, None)
        return np.clip(2.0 * (x.astype(np.float32) - n["lo"]) / denom - 1.0, -1.0, 1.0)
    return (x.astype(np.float32) - n["mean"]) / np.clip(n["std"], 1e-6, None)


LANGUAGE_VARIANTS = (
    "annotation.language.language_instruction",
    "annotation.language.language_instruction_2",
    "annotation.language.language_instruction_3",
)


def _pick_language_key(language_key: str, lang_rng: np.random.Generator) -> str:
    if language_key == "random":
        return LANGUAGE_VARIANTS[int(lang_rng.integers(0, 3))]
    return language_key


# --------------------------------------------------------------------------- #
# Map-style Dataset (debug / non-sharded reference)                           #
# --------------------------------------------------------------------------- #


class LeRobotDroidDataset(Dataset):
    """LeRobot v2.0 dataset for DROID — map-style, on-demand reads.

    Suited for tooling (the inspector script) and as a parity reference for the
    sharded variant. Production training should use ``ShardedLeRobotDroidDataset``.

    Args:
        dataset_path:      Root containing meta/, data/, videos/.
        modality_configs:  {modality: {"delta_indices": [...], "modality_keys": [...]}}.
                           modality is one of {video, state, action, language}; keys are
                           dotted ("state.joint_position", "video.exterior_image_1_left",
                           "annotation.language.language_instruction").
        episode_indices:   Explicit list of episode indices for this split.
        info, modality_meta, episodes_meta, tasks, stats:
                           Pre-loaded metadata (build_loaders shares these across splits).
        normalization:     "q01_q99" | "mean_std" | "none".
        skip_normalize_substrings:
                           Subkey-name substrings to skip during normalization (e.g. "gripper").
        language_key:      Single key (e.g. "annotation.language.language_instruction") or
                           the literal string "random" (uniform pick across _, _2, _3 per call).
        log_metadata:      Emit the multi-line dataset summary at __init__.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        modality_configs: dict[str, dict[str, Any]],
        episode_indices: np.ndarray,
        info: dict,
        modality_meta: dict,
        episodes_meta: dict[int, dict],
        tasks: dict[int, str],
        stats: dict,
        normalization: str = "q01_q99",
        skip_normalize_substrings: tuple[str, ...] = ("gripper",),
        language_key: str = "annotation.language.language_instruction",
        log_metadata: bool = False,
        split_name: str = "train",
    ):
        self.dataset_path = Path(dataset_path)
        self.modality_configs = {
            m: {"delta_indices": list(c["delta_indices"]), "modality_keys": list(c["modality_keys"])}
            for m, c in modality_configs.items()
        }
        self.info = info
        self.modality_meta = modality_meta
        self.episodes_meta = episodes_meta
        self.tasks = tasks
        self.stats = stats
        self.normalization = normalization
        self.skip_normalize_substrings = tuple(skip_normalize_substrings)
        self.language_key = language_key

        self.fps = float(info["fps"])
        self.chunk_size = int(info["chunks_size"])
        self.data_path_pattern = info["data_path"]
        self.video_path_pattern = info["video_path"]

        self._key_specs: dict[str, dict[str, Any]] = {}
        self._video_keys: list[str] = []
        for modality, cfg in self.modality_configs.items():
            for key in cfg["modality_keys"]:
                self._key_specs[key] = _resolve_key(
                    modality, key, self.modality_meta, self.stats,
                    self.normalization, self.skip_normalize_substrings,
                )
                if modality == "video":
                    self._video_keys.append(self._key_specs[key]["short"])

        # Trim all_steps so every (ep, base) yields a fully-aligned stack.
        deltas = [d for cfg in self.modality_configs.values() for d in cfg["delta_indices"]]
        self.min_delta = min(deltas) if deltas else 0
        self.max_delta = max(deltas) if deltas else 0
        self.episode_indices = np.asarray(sorted(int(i) for i in episode_indices), dtype=np.int64)
        self.all_steps: list[tuple[int, int]] = []
        for ep in self.episode_indices:
            length = self.episodes_meta[int(ep)]["length"]
            lo = max(0, -self.min_delta)
            hi = length - max(0, self.max_delta)
            if hi > lo:
                self.all_steps.extend((int(ep), int(b)) for b in range(lo, hi))

        # Per-worker last-touched parquet cache. Created lazily in __getitem__
        # so the dataset stays picklable across DataLoader workers.
        self._curr_traj_id: int | None = None
        self._curr_traj_data: pd.DataFrame | None = None
        self._lang_rng: np.random.Generator | None = None

        if log_metadata:
            self._log_metadata(split_name)

    def __len__(self) -> int:
        return len(self.all_steps)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep, base = self.all_steps[idx]
        df = self._get_traj_df(ep)
        out: dict[str, Any] = {
            "episode_index": torch.tensor(ep, dtype=torch.int64),
            "base_index": torch.tensor(base, dtype=torch.int64),
        }
        for modality, cfg in self.modality_configs.items():
            steps = base + np.asarray(cfg["delta_indices"], dtype=np.int64)
            if modality == "video":
                out["video"] = {
                    self._key_specs[k]["short"]: torch.from_numpy(
                        self._get_video(ep, df, self._key_specs[k], steps).transpose(0, 3, 1, 2)
                    )
                    for k in cfg["modality_keys"]
                }
            elif modality in ("state", "action"):
                arrs = [self._get_state_or_action(df, self._key_specs[k], steps) for k in cfg["modality_keys"]]
                out[modality] = torch.from_numpy(np.concatenate(arrs, axis=-1))
            elif modality == "language":
                out["language"] = self._get_language(df, ep, steps)
            else:
                raise ValueError(f"Unknown modality {modality!r}")
        return out

    def _get_traj_df(self, ep: int) -> pd.DataFrame:
        if self._curr_traj_id == ep and self._curr_traj_data is not None:
            return self._curr_traj_data
        chunk = ep // self.chunk_size
        path = self.dataset_path / self.data_path_pattern.format(episode_chunk=chunk, episode_index=ep)
        df = pd.read_parquet(path)
        self._curr_traj_id = ep
        self._curr_traj_data = df
        return df

    def _get_video(self, ep: int, df: pd.DataFrame, spec: dict, steps: np.ndarray) -> np.ndarray:
        length = self.episodes_meta[ep]["length"]
        steps = np.clip(steps, 0, length - 1)
        timestamps = df["timestamp"].to_numpy()[steps]
        return _decode_video_frames_by_step(
            self.dataset_path, self.video_path_pattern, self.chunk_size,
            ep, spec["original_key"], timestamps,
        )

    def _get_state_or_action(self, df: pd.DataFrame, spec: dict, steps: np.ndarray) -> np.ndarray:
        length = len(df)
        steps = np.clip(steps, 0, length - 1)
        col = np.stack(df[spec["original_key"]].to_numpy())
        if col.ndim == 1:
            col = col.reshape(-1, 1)
        sliced = col[steps, spec["start"]:spec["end"]]
        return _apply_norm(sliced, spec["normalize"])

    def _get_language(self, df: pd.DataFrame, ep: int, steps: np.ndarray) -> list[str]:
        length = self.episodes_meta[ep]["length"]
        steps = np.clip(steps, 0, length - 1)
        if self._lang_rng is None:
            wi = get_worker_info()
            seed = int(wi.seed % (2**32)) if wi is not None else 0
            self._lang_rng = np.random.default_rng(seed)
        chosen_key = _pick_language_key(self.language_key, self._lang_rng)
        task_indices = df[chosen_key].to_numpy()[steps]
        return [self.tasks.get(int(t), "") for t in task_indices]

    def _log_metadata(self, split_name: str) -> None:
        lines = [
            f"[droid] dataset_path = {self.dataset_path}",
            f"[droid] split = {split_name} | episodes = {len(self.episode_indices):,}"
            f" | base_steps after trim = {len(self.all_steps):,}",
            f"[droid] fps = {self.fps:g} | normalization = {self.normalization}"
            f" | skip_substrings = {self.skip_normalize_substrings}",
            "[droid] modality_configs (delta_indices in base-frame steps):",
        ]
        for modality, cfg in self.modality_configs.items():
            d = cfg["delta_indices"]
            lines.append(f"  {modality:<8} L={len(d):<3d} delta={d}")
            for key in cfg["modality_keys"]:
                spec = self._key_specs[key]
                if modality == "video":
                    feat = self.info["features"].get(spec["original_key"], {})
                    shape = feat.get("shape", "?")
                    lines.append(f"    - {key} -> {spec['original_key']}  shape={shape}")
                elif modality in ("state", "action"):
                    dim = spec["end"] - spec["start"]
                    norm = "skip" if spec["normalize"] is None else self.normalization
                    lines.append(f"    - {key} -> {spec['original_key']}[{spec['start']}:{spec['end']}]  dim={dim}  norm={norm}")
                else:
                    lines.append(f"    - {key} -> {spec['original_key']}")
        lines.append("[droid] mode = naive (map-style, on-demand reads)")
        logger.info("\n" + "\n".join(lines))


# --------------------------------------------------------------------------- #
# Sharded IterableDataset (production)                                        #
# --------------------------------------------------------------------------- #


class ShardedLeRobotDroidDataset(IterableDataset):
    """Sharded LeRobot/DROID dataset.

    Trajectories are greedy-grouped into shards (~``num_steps_per_shard`` steps
    each). For every shard, all needed parquet rows + every needed video frame
    are bulk-loaded into RAM in a background thread; iteration over the shard
    is then pure dict + numpy lookup. A 1-thread prefetch pool overlaps the
    next shard's I/O with the current shard's training.

    Iteration order (per-(rank, worker)):
        1. The global ``shards_sample_schedule`` of shard indices is sliced via
           ``i % (world * num_workers) == rank * num_workers + worker``.
        2. Each visited shard yields its ``(ep, base)`` pairs in random order
           (training) or natural order (validation).
        3. ``shard_sampling_rate`` < 1.0 sub-samples bases per visit so a
           re-visit of the same shard hits a different subset.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        modality_configs: dict[str, dict[str, Any]],
        episode_indices: np.ndarray,
        info: dict,
        modality_meta: dict,
        episodes_meta: dict[int, dict],
        tasks: dict[int, str],
        stats: dict,
        normalization: str = "q01_q99",
        skip_normalize_substrings: tuple[str, ...] = ("gripper",),
        language_key: str = "annotation.language.language_instruction",
        num_steps_per_shard: int = 10_000,
        num_shards_to_sample: int = 1 << 20,
        shard_sampling_rate: float = 0.5,
        seed: int = 0,
        training: bool = True,
        log_metadata: bool = False,
        split_name: str = "train",
    ):
        super().__init__()
        self.dataset_path = Path(dataset_path)
        self.modality_configs = {
            m: {"delta_indices": list(c["delta_indices"]), "modality_keys": list(c["modality_keys"])}
            for m, c in modality_configs.items()
        }
        self.info = info
        self.modality_meta = modality_meta
        self.episodes_meta = episodes_meta
        self.tasks = tasks
        self.stats = stats
        self.normalization = normalization
        self.skip_normalize_substrings = tuple(skip_normalize_substrings)
        self.language_key = language_key

        self.num_steps_per_shard = int(num_steps_per_shard)
        self.num_shards_to_sample = int(num_shards_to_sample)
        self.shard_sampling_rate = float(shard_sampling_rate)
        self.seed = int(seed)
        self.training = bool(training)

        self.fps = float(info["fps"])
        self.chunk_size = int(info["chunks_size"])
        self.data_path_pattern = info["data_path"]
        self.video_path_pattern = info["video_path"]

        # Resolve key specs (shared with the naive class).
        self._key_specs: dict[str, dict[str, Any]] = {}
        self._video_specs: dict[str, dict[str, Any]] = {}  # short -> spec, in config order
        for modality, cfg in self.modality_configs.items():
            for key in cfg["modality_keys"]:
                spec = _resolve_key(
                    modality, key, self.modality_meta, self.stats,
                    self.normalization, self.skip_normalize_substrings,
                )
                self._key_specs[key] = spec
                if modality == "video":
                    self._video_specs[spec["short"]] = spec

        # Per-episode step filter + per-camera frames-to-load (precomputed once).
        deltas = [d for cfg in self.modality_configs.values() for d in cfg["delta_indices"]]
        self.min_delta = min(deltas) if deltas else 0
        self.max_delta = max(deltas) if deltas else 0
        self.episode_indices = np.asarray(sorted(int(i) for i in episode_indices), dtype=np.int64)

        self.step_filter: dict[int, np.ndarray] = {}
        for ep in self.episode_indices:
            ep = int(ep)
            length = self.episodes_meta[ep]["length"]
            lo = max(0, -self.min_delta)
            hi = length - max(0, self.max_delta)
            self.step_filter[ep] = (
                np.arange(lo, hi, dtype=np.int64) if hi > lo else np.empty(0, dtype=np.int64)
            )

        self.frames_to_load: dict[int, dict[str, np.ndarray]] = {}
        video_deltas = self.modality_configs.get("video", {}).get("delta_indices", [])
        for ep in self.episode_indices:
            ep = int(ep)
            length = self.episodes_meta[ep]["length"]
            bases = self.step_filter[ep]
            if bases.size == 0 or not video_deltas:
                self.frames_to_load[ep] = {short: np.empty(0, dtype=np.int64) for short in self._video_specs}
                continue
            unique_frames = np.unique(
                (bases[:, None] + np.asarray(video_deltas, dtype=np.int64)[None, :]).reshape(-1)
            )
            unique_frames = unique_frames[(unique_frames >= 0) & (unique_frames < length)]
            self.frames_to_load[ep] = {short: unique_frames for short in self._video_specs}

        # Greedy shard generation.
        self.sharded_episodes, self.shard_step_counts = self._generate_shards()

        # Global shards_sample_schedule (same on every process; striping happens in __iter__).
        self.shards_sample_schedule = self._generate_schedule()

        # Per-worker state — lazy in __iter__ to keep this object picklable.
        self._executor: ThreadPoolExecutor | None = None
        self._cache_job: Future | None = None
        self._lang_rng: np.random.Generator | None = None

        if log_metadata:
            self._log_metadata(split_name)

    # ----- shard generation ------------------------------------------------ #

    def _generate_shards(self) -> tuple[list[list[int]], np.ndarray]:
        """Greedy episode-grouping until cumulative steps cross a per-shard cutoff."""
        total_steps = sum(int(self.step_filter[int(ep)].size) for ep in self.episode_indices)
        if total_steps == 0:
            return [], np.array([], dtype=np.int64)
        num_shards = max(1, int(math.ceil(total_steps / max(1, self.num_steps_per_shard))))
        cutoffs = np.linspace(0, total_steps, num_shards + 1)[1:]
        shards: list[list[int]] = [[]]
        shard_lengths: list[int] = []
        curr = 0
        last = 0
        idx = 0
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
            weights = self.shard_step_counts.astype(np.float64)
            weights = weights / weights.sum()
            sampled = rng.choice(n, size=self.num_shards_to_sample, p=weights)
            rng.shuffle(sampled)
            return sampled.astype(np.int64)
        # Validation: deterministic single-pass over all shards.
        return np.arange(n, dtype=np.int64)

    # ----- iteration ------------------------------------------------------- #

    def _filtered_schedule(self) -> np.ndarray:
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        wi = get_worker_info()
        worker_id = wi.id if wi is not None else 0
        num_workers = wi.num_workers if wi is not None else 1
        stride = world * num_workers
        offset = rank * num_workers + worker_id
        return self.shards_sample_schedule[offset::stride]

    def __iter__(self):
        if self.shards_sample_schedule.size == 0:
            return
        my_schedule = self._filtered_schedule()
        if my_schedule.size == 0:
            return

        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1)
        if self._lang_rng is None:
            wi = get_worker_info()
            base_seed = self.seed
            if wi is not None:
                base_seed = base_seed ^ (int(wi.seed) & 0xFFFFFFFF)
            self._lang_rng = np.random.default_rng(base_seed)

        # Worker-local RNG for shard sub-sampling.
        wi = get_worker_info()
        worker_seed = self.seed ^ (int(wi.seed) & 0xFFFFFFFF) if wi is not None else self.seed
        sample_rng = np.random.default_rng(worker_seed)

        self._kickoff_load(int(my_schedule[0]))
        for i, shard_idx in enumerate(my_schedule):
            cache = self._await_load()
            if i + 1 < len(my_schedule):
                self._kickoff_load(int(my_schedule[i + 1]))
            try:
                yield from self._iter_shard(int(shard_idx), cache, sample_rng)
            finally:
                # Release shard memory before the next one swaps in.
                cache.clear()

    def _kickoff_load(self, shard_idx: int) -> None:
        episodes = list(self.sharded_episodes[shard_idx])
        self._cache_job = self._executor.submit(self._load_shard, episodes)

    def _await_load(self) -> dict[str, Any]:
        assert self._cache_job is not None
        cache = self._cache_job.result()
        self._cache_job = None
        return cache

    def _load_shard(self, episodes: list[int]) -> dict[str, Any]:
        """Bulk-load one shard. Returns a dict with cached_dfs + cached_frames + frames_to_load."""
        cached_dfs: dict[int, pd.DataFrame] = {}
        cached_frames: dict[int, dict[str, np.ndarray]] = {}
        for ep in episodes:
            chunk = ep // self.chunk_size
            parquet_path = self.dataset_path / self.data_path_pattern.format(
                episode_chunk=chunk, episode_index=ep
            )
            df = pd.read_parquet(parquet_path)
            cached_dfs[ep] = df

            cached_frames[ep] = {}
            timestamps_full = df["timestamp"].to_numpy()
            for short, spec in self._video_specs.items():
                wanted = self.frames_to_load[ep][short]
                if wanted.size == 0:
                    cached_frames[ep][short] = np.zeros(
                        (0, 0, 0, 3), dtype=np.uint8
                    )
                    continue
                ts = timestamps_full[wanted]
                cached_frames[ep][short] = _decode_video_frames_by_step(
                    self.dataset_path, self.video_path_pattern, self.chunk_size,
                    ep, spec["original_key"], ts,
                )
        return {"dfs": cached_dfs, "frames": cached_frames}

    def _iter_shard(self, shard_idx: int, cache: dict[str, Any], rng: np.random.Generator):
        episodes = self.sharded_episodes[shard_idx]
        all_steps: list[tuple[int, int]] = []
        for ep in episodes:
            for base in self.step_filter[ep]:
                all_steps.append((ep, int(base)))
        if self.training:
            rng.shuffle(all_steps)
            keep = max(1, int(len(all_steps) * self.shard_sampling_rate))
            all_steps = all_steps[:keep]
        for ep, base in all_steps:
            yield self._build_sample(ep, base, cache)

    def _build_sample(self, ep: int, base: int, cache: dict[str, Any]) -> dict[str, Any]:
        df = cache["dfs"][ep]
        frames_for_ep = cache["frames"][ep]
        frames_loaded_idx = self.frames_to_load[ep]  # per-short_key sorted np.ndarray
        out: dict[str, Any] = {
            "episode_index": torch.tensor(ep, dtype=torch.int64),
            "base_index": torch.tensor(base, dtype=torch.int64),
        }
        length = self.episodes_meta[ep]["length"]
        for modality, cfg in self.modality_configs.items():
            steps = base + np.asarray(cfg["delta_indices"], dtype=np.int64)
            if modality == "video":
                video_out: dict[str, torch.Tensor] = {}
                clipped = np.clip(steps, 0, length - 1)
                for k in cfg["modality_keys"]:
                    spec = self._key_specs[k]
                    short = spec["short"]
                    rows = np.searchsorted(frames_loaded_idx[short], clipped)
                    frames = frames_for_ep[short][rows]  # [L, H, W, 3] uint8
                    video_out[short] = torch.from_numpy(np.ascontiguousarray(frames.transpose(0, 3, 1, 2)))
                out["video"] = video_out
            elif modality in ("state", "action"):
                clipped = np.clip(steps, 0, length - 1)
                arrs = []
                for k in cfg["modality_keys"]:
                    spec = self._key_specs[k]
                    col = np.stack(df[spec["original_key"]].to_numpy())
                    if col.ndim == 1:
                        col = col.reshape(-1, 1)
                    sliced = col[clipped, spec["start"]:spec["end"]]
                    arrs.append(_apply_norm(sliced, spec["normalize"]))
                out[modality] = torch.from_numpy(np.concatenate(arrs, axis=-1))
            elif modality == "language":
                clipped = np.clip(steps, 0, length - 1)
                chosen_key = _pick_language_key(self.language_key, self._lang_rng)
                task_indices = df[chosen_key].to_numpy()[clipped]
                out["language"] = [self.tasks.get(int(t), "") for t in task_indices]
            else:
                raise ValueError(f"Unknown modality {modality!r}")
        return out

    def _log_metadata(self, split_name: str) -> None:
        total_steps = int(sum(self.shard_step_counts)) if self.shard_step_counts.size else 0
        lines = [
            f"[droid] dataset_path = {self.dataset_path}",
            f"[droid] split = {split_name} | episodes = {len(self.episode_indices):,}"
            f" | total base_steps = {total_steps:,}",
            f"[droid] fps = {self.fps:g} | normalization = {self.normalization}"
            f" | skip_substrings = {self.skip_normalize_substrings}",
            f"[droid] shards = {len(self.sharded_episodes)} "
            f"(target {self.num_steps_per_shard:,} steps/shard)"
            f" | schedule len = {len(self.shards_sample_schedule):,}"
            f" | shard_sampling_rate = {self.shard_sampling_rate}",
            "[droid] modality_configs (delta_indices in base-frame steps):",
        ]
        for modality, cfg in self.modality_configs.items():
            d = cfg["delta_indices"]
            lines.append(f"  {modality:<8} L={len(d):<3d} delta={d}")
            for key in cfg["modality_keys"]:
                spec = self._key_specs[key]
                if modality == "video":
                    feat = self.info["features"].get(spec["original_key"], {})
                    shape = feat.get("shape", "?")
                    lines.append(f"    - {key} -> {spec['original_key']}  shape={shape}")
                elif modality in ("state", "action"):
                    dim = spec["end"] - spec["start"]
                    norm = "skip" if spec["normalize"] is None else self.normalization
                    lines.append(f"    - {key} -> {spec['original_key']}[{spec['start']}:{spec['end']}]  dim={dim}  norm={norm}")
                else:
                    lines.append(f"    - {key} -> {spec['original_key']}")
        lines.append("[droid] mode = shard (IterableDataset, prefetched bulk shard load)")
        logger.info("\n" + "\n".join(lines))


# --------------------------------------------------------------------------- #
# Builder                                                                     #
# --------------------------------------------------------------------------- #


def _load_meta(root: Path) -> tuple[dict, dict, dict[int, dict], dict[int, str], dict]:
    info = json.loads((root / "meta/info.json").read_text())
    modality_meta = json.loads((root / "meta/modality.json").read_text())
    episodes_meta: dict[int, dict] = {}
    with (root / "meta/episodes.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            episodes_meta[int(e["episode_index"])] = e
    tasks: dict[int, str] = {}
    with (root / "meta/tasks.jsonl").open() as f:
        for line in f:
            t = json.loads(line)
            tasks[int(t["task_index"])] = t["task"]
    stats = json.loads((root / "meta/stats.json").read_text())
    return info, modality_meta, episodes_meta, tasks, stats


def _drop_episodes_missing_videos(
    root: Path,
    info: dict,
    modality_configs: dict[str, dict[str, Any]],
    modality_meta: dict,
    episodes_meta: dict[int, dict],
) -> dict[int, dict]:
    # The DROID lerobot mirror has occasional one-off gaps where a single
    # camera's mp4 is missing for one episode. Without this prune, the shard
    # load crashes with FileNotFoundError once that episode is sampled.
    video_cfg = modality_configs.get("video")
    if not video_cfg:
        return episodes_meta
    chunks_size = int(info["chunks_size"])
    video_path_pattern = info["video_path"]
    original_keys: list[str] = []
    for k in video_cfg["modality_keys"]:
        short = k.removeprefix("video.")
        ok = modality_meta["video"][short].get("original_key") or f"observation.images.{short}"
        original_keys.append(ok)
    keep: dict[int, dict] = {}
    dropped: list[int] = []
    for ep, meta in episodes_meta.items():
        chunk = ep // chunks_size
        missing = False
        for vk in original_keys:
            p = root / video_path_pattern.format(
                episode_chunk=chunk, video_key=vk, episode_index=ep
            )
            if not p.exists():
                missing = True
                break
        if missing:
            dropped.append(ep)
        else:
            keep[ep] = meta
    if dropped:
        preview = dropped[:5] + (["..."] if len(dropped) > 5 else [])
        logger.warning(
            f"[droid] dropped {len(dropped)} episode(s) with missing video "
            f"files: {preview}"
        )
    return keep


def build_loaders(
    dataset_path: str,
    modality_configs: dict[str, dict[str, Any]],
    batch_size: int,
    num_workers: int = 8,
    persistent_workers: bool = True,
    pin_memory: bool = True,
    drop_last: bool = True,
    val_episode_fraction: float = 0.02,
    val_split_seed: int = 0,
    normalization: str = "q01_q99",
    skip_normalize_substrings: tuple[str, ...] = ("gripper",),
    language_key: str = "annotation.language.language_instruction",
    mode: Literal["naive", "shard"] = "shard",
    num_steps_per_shard: int = 10_000,
    num_shards_to_sample: int = 1 << 20,
    shard_sampling_rate: float = 0.5,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Hydra `_target_` for the data config. Returns (train_loader, val_loader).

    `mode` selects between the map-style debug class and the sharded
    IterableDataset; see the module docstring.
    """
    root = Path(dataset_path)
    info, modality_meta, episodes_meta, tasks, stats = _load_meta(root)
    episodes_meta = _drop_episodes_missing_videos(
        root, info, modality_configs, modality_meta, episodes_meta
    )

    all_eps = np.array(sorted(episodes_meta.keys()), dtype=np.int64)
    rng = np.random.default_rng(val_split_seed)
    perm = rng.permutation(len(all_eps))
    n_val = max(1, math.ceil(len(all_eps) * float(val_episode_fraction)))
    val_eps = all_eps[perm[:n_val]]
    train_eps = all_eps[perm[n_val:]]

    common: dict[str, Any] = dict(
        dataset_path=root,
        modality_configs=modality_configs,
        info=info,
        modality_meta=modality_meta,
        episodes_meta=episodes_meta,
        tasks=tasks,
        stats=stats,
        normalization=normalization,
        skip_normalize_substrings=tuple(skip_normalize_substrings),
        language_key=language_key,
    )

    loader_kwargs = dict(
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        persistent_workers=bool(persistent_workers) and int(num_workers) > 0,
    )

    if mode == "naive":
        train_ds = LeRobotDroidDataset(
            episode_indices=train_eps, log_metadata=True, split_name="train", **common
        )
        val_ds = LeRobotDroidDataset(
            episode_indices=val_eps, log_metadata=False, split_name="val", **common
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
        )
        train_ds = ShardedLeRobotDroidDataset(
            episode_indices=train_eps, training=True,
            log_metadata=True, split_name="train",
            **shard_kwargs, **common,
        )
        val_ds = ShardedLeRobotDroidDataset(
            episode_indices=val_eps, training=False,
            log_metadata=False, split_name="val",
            **shard_kwargs, **common,
        )
        train_loader = DataLoader(train_ds, drop_last=bool(drop_last), **loader_kwargs)
        val_loader = DataLoader(val_ds, drop_last=False, **loader_kwargs)
        return train_loader, val_loader

    raise ValueError(f"Unknown data mode {mode!r} (expected 'naive' or 'shard')")
