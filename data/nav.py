"""Navigation (NWM/RECON) dataset loader — geometry, preprocessing, datasets.

Ported from CompACT (``datasets.py``, ``misc.py``) for DPC goal-conditioned
navigation training + MPC planning. Two dataset families:

- :class:`NavWindowDataset` — fixed-length video+action windows for WM
  train/val.
- :class:`NavPlanningDataset` — ``(obs, goal, ctx_action, gt_actions)``
  tuples from a frozen evaluation index pickle (CompACT's
  ``navigation_eval.pkl`` shape: ``(traj, curr_time, min_dist, max_dist)``),
  consumed by the CEM planner (``planning/cem.py``).

Disk layout: ``{data_folder}/{traj}/{t}.jpg`` (640x480 RGB, 4 fps, frames
``0..N-1``) + ``{data_folder}/{traj}/traj_data.pkl`` = ``{"position":
float64 [N,2] m, "yaw": float64 [N] rad}``. Every scan below filters on pkl
presence and jpg-count == len(yaw) and never crashes on a missing/partial
trajectory.
"""
from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, RandomSampler, Subset
from torchvision import transforms

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# Geometry (pure numpy, no torch) — from CompACT misc.py.
# --------------------------------------------------------------------------


def _yaw_rotmat_2d(yaw: float) -> np.ndarray:
    """2x2 rotation matrix R(yaw); the [:2,:2] slice of misc.yaw_rotmat."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _angle_difference(theta1: np.ndarray, theta2: np.ndarray) -> np.ndarray:
    """wrap(theta2 - theta1) into [-pi, pi) (delta = pi maps to -pi); verbatim port of
    CompACT's ``misc.angle_difference``."""
    delta = theta2 - theta1
    return delta - 2 * np.pi * np.floor((delta + np.pi) / (2 * np.pi))


def body_frame_actions(position: np.ndarray, yaw: np.ndarray, spacing: float) -> np.ndarray:
    """Per-step SE(2) body-frame action (translation/rotation invariant).

    ``a_t = (R(-yaw_{t-1}) @ (p_t - p_{t-1}) / spacing, wrap(yaw_t -
    yaw_{t-1}))``, components ``(forward, left)``, ``R(th)=[[cos,-sin],
    [sin,cos]]``. ``position`` float [N,2] m, ``yaw`` float [N] rad ->
    float32 [N-1,3].
    """
    position = np.asarray(position, dtype=np.float64)
    yaw = np.asarray(yaw, dtype=np.float64).reshape(-1)
    if position.ndim != 2 or position.shape[1] != 2:
        raise ValueError(f"position must be [N,2], got {position.shape}")
    if yaw.shape[0] != position.shape[0]:
        raise ValueError(f"yaw {yaw.shape} must match position {position.shape} in N")
    if position.shape[0] < 2:
        raise ValueError(f"need at least 2 frames, got {position.shape[0]}")
    d = position[1:] - position[:-1]  # [N-1, 2]
    prev_yaw = yaw[:-1]
    c, s = np.cos(prev_yaw), np.sin(prev_yaw)
    fwd = (c * d[:, 0] + s * d[:, 1]) / spacing
    left = (-s * d[:, 0] + c * d[:, 1]) / spacing
    dyaw = _angle_difference(prev_yaw, yaw[1:])
    return np.stack([fwd, left, dyaw], axis=-1).astype(np.float32)


def nwm_fixed_frame_actions(
    position: np.ndarray,
    yaw: np.ndarray,
    curr_time: int,
    len_traj_pred: int,
    spacing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """NWM fixed-initial-frame actions, exact port of CompACT
    ``BaseDataset._compute_actions`` (``datasets.py``)
    for ``goal_time = curr_time + len_traj_pred``.

    Positions ``curr_time .. curr_time+len_traj_pred`` are rotated into the
    ``curr_time`` frame via ``to_local_coords``'s ``(p - curr_pos).dot(
    rotmat)`` convention, ``rotmat = yaw_rotmat(curr_yaw)[:2,:2]`` = R(
    curr_yaw) applied on the right — equivalent to R(-curr_yaw) applied on
    the left. ``position`` [N,2], ``yaw`` [N] -> ``(actions float32
    [len_traj_pred,3]`` = local xy / spacing + ``wrap(yaw_t - curr_yaw)``,
    i.e. column 2 is yaw RELATIVE TO THE ``curr_time`` FRAME (cumulative,
    ``datasets.py:355``), NOT a per-step increment; ``goal_pos float32 [3]``
    = local goal xy / spacing + the same relative yaw).
    """
    position = np.asarray(position, dtype=np.float64)
    yaw = np.asarray(yaw, dtype=np.float64).reshape(-1)
    start, end = curr_time, curr_time + len_traj_pred + 1
    if start < 0 or end > position.shape[0]:
        raise ValueError(
            f"trajectory too short: need frames [{start},{end}) for "
            f"curr_time={curr_time} len_traj_pred={len_traj_pred}, have "
            f"{position.shape[0]}"
        )
    yaw_window = yaw[start:end]
    pos_window = position[start:end]
    curr_pos, curr_yaw = pos_window[0], yaw_window[0]
    rotmat = _yaw_rotmat_2d(curr_yaw)  # R(curr_yaw), applied via .dot on the right
    local_pos = (pos_window - curr_pos) @ rotmat  # [len_traj_pred+1, 2]
    local_yaw = _angle_difference(curr_yaw, yaw_window)  # [len_traj_pred+1]

    actions = np.concatenate([local_pos, local_yaw[:, None]], axis=-1)[1:]
    actions[:, :2] /= spacing

    goal_pos = np.array(
        [local_pos[-1, 0] / spacing, local_pos[-1, 1] / spacing, local_yaw[-1]],
        dtype=np.float32,
    )
    return actions.astype(np.float32), goal_pos


def far_goal_displacement(
    from_pos: np.ndarray,
    from_yaw: np.ndarray,
    to_pos: np.ndarray,
    to_yaw: np.ndarray,
    spacing: float,
) -> np.ndarray:
    """Body-frame displacement of every ``to`` frame relative to every
    ``from`` frame's pose: ``(R(-yaw_from)(pos_to - pos_from) / spacing, wrap(yaw_to -
    yaw_from))``, UNSCALED (waypoint units, rad) — the same rotation
    convention as :func:`body_frame_actions` (``fwd = c·dx + s·dy, left =
    -s·dx + c·dy`` with ``c, s = cos/sin(yaw_from)``), generalized from
    adjacent frames to an arbitrary ``from``/``to`` pair.

    ``from_pos``/``from_yaw`` ``[T, 2]``/``[T]``, ``to_pos``/``to_yaw``
    ``[E, 2]``/``[E]`` -> float32 ``[T, E, 3]`` (outer product over the two
    frame sets).
    """
    from_pos = np.asarray(from_pos, dtype=np.float64)
    from_yaw = np.asarray(from_yaw, dtype=np.float64).reshape(-1)
    to_pos = np.asarray(to_pos, dtype=np.float64)
    to_yaw = np.asarray(to_yaw, dtype=np.float64).reshape(-1)
    d = to_pos[None, :, :] - from_pos[:, None, :]  # [T, E, 2]
    c = np.cos(from_yaw)[:, None]
    s = np.sin(from_yaw)[:, None]
    fwd = c * d[..., 0] + s * d[..., 1]
    left = -s * d[..., 0] + c * d[..., 1]
    dyaw = _angle_difference(from_yaw[:, None], to_yaw[None, :])  # [T, E]
    disp = np.stack([fwd / spacing, left / spacing, dyaw], axis=-1)
    return disp.astype(np.float32)


# --------------------------------------------------------------------------
# Frame preprocessing — CompACT misc.py (get_transform, CenterCropAR).
# --------------------------------------------------------------------------


class _CenterCropAR:
    """Center-crop to a fixed aspect ratio; verbatim port of
    ``misc.CenterCropAR`` (a no-op at RECON's native 640x480, already 4:3)."""

    def __init__(self, ar: float = 4 / 3):
        self.ar = ar

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w > h:
            img = TF.center_crop(img, (h, int(h * self.ar)))
        else:
            img = TF.center_crop(img, (int(w / self.ar), w))
        return img


_CENTER_CROP_AR = _CenterCropAR()


def load_frame(path: str | Path, image_size: int = 224) -> torch.Tensor:
    """Decode one frame -> uint8 [3, image_size, image_size].

    PIL load -> ``CenterCropAR(4/3)`` -> ``transforms.Resize((s, s))`` (the
    same call as CompACT's ``get_transform``: default bilinear + antialias)
    -> uint8. NO normalization — :func:`to_nwm_input` does that for the nwm
    backend; the DPC encoder normalizes internally.
    """
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = _CENTER_CROP_AR(img)
        img = transforms.Resize((image_size, image_size))(img)
        arr = np.array(img)  # [H, W, 3] uint8, copy (PIL buffer is read-only)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def to_nwm_input(frames: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 3, H, W] -> float32 [-1, 1]; matches ``get_transform``'s
    ``ToTensor()`` + ``Normalize(0.5, 0.5)`` (bit-exact, tested). Refuses
    non-uint8 input: an already-normalized float frame would silently map
    to near-black (the base.py contract is uint8 0..255)."""
    if frames.dtype != torch.uint8:
        raise TypeError(f"to_nwm_input expects uint8 0..255 frames, got {frames.dtype}")
    return (frames.float() / 255.0 - 0.5) / 0.5


# --------------------------------------------------------------------------
# Trajectory scanning shared by both dataset classes.
# --------------------------------------------------------------------------


def _jpg_count(traj_dir: Path) -> int:
    """Count files named ``<int>.jpg`` in ``traj_dir``; ignores dotfiles."""
    if not traj_dir.is_dir():
        return 0
    n = 0
    for f in traj_dir.iterdir():
        if f.name.startswith("."):
            continue
        if f.suffix == ".jpg" and f.stem.isdigit():
            n += 1
    return n


def _load_trajectory(
    traj_dir: Path,
) -> tuple[str, np.ndarray | None, np.ndarray | None]:
    """Load one trajectory's ``(position, yaw)`` with a status tag.

    ``("missing_pkl", None, None)`` if ``traj_data.pkl`` is absent,
    ``("mismatched", None, None)`` if jpg-count != len(yaw) (or the
    position/yaw shapes disagree), else ``("ok", position float64 [N,2],
    yaw float64 [N])``. Callers must never crash on a partial trajectory,
    only skip and count.
    """
    pkl_path = traj_dir / "traj_data.pkl"
    if not pkl_path.is_file():
        return "missing_pkl", None, None
    try:
        with open(pkl_path, "rb") as f:
            raw = pickle.load(f)
        yaw = np.asarray(raw["yaw"], dtype=np.float64).reshape(-1)
        position = np.asarray(raw["position"], dtype=np.float64)
    except Exception as e:  # noqa: BLE001 — every failure mode has the same handling
        # A truncated pickle raises MemoryError / UnpicklingError / EOFError
        # depending on where it was cut. Count it as unusable, do not crash.
        logger.warning(f"corrupt/partial {pkl_path} ({e!r}) — treating as mismatched")
        return "mismatched", None, None
    if position.ndim != 2 or position.shape[1] != 2 or position.shape[0] != yaw.shape[0]:
        return "mismatched", None, None
    if _jpg_count(traj_dir) != yaw.shape[0]:
        return "mismatched", None, None
    return "ok", position, yaw


# --------------------------------------------------------------------------
# Datasets.
# --------------------------------------------------------------------------


class NavWindowDataset(Dataset):
    """Fixed-length video+action windows for WM train/val.

    One item per ``(dataset_idx, traj, start)`` window over every
    trajectory listed in ``{entry['split_dir']}/{split}/traj_names.txt``
    (across all ``entries``) whose ``traj_data.pkl`` exists, whose jpg
    count matches ``len(yaw)``, and whose length is >= ``num_frames``.
    ``emit_meta`` adds ``traj`` (str), ``start`` (int64) and ``dataset``
    (str, the entry's ``name``) so a val window is attributable back to
    disk (``data/waymo.py``'s ``emit_metadata`` analog).

    ``extra_goal_frames`` (E, default 0 = off) adds far targets for the skip
    head beyond the ``num_frames`` window: with ``L = start +
    num_frames - 1`` the window's last frame and ``n`` the trajectory
    length, ``D = min(extra_goal_max, n - 1 - L)``; if ``D >= 1`` draw E
    offsets ``delta ~ U{1..D}`` with replacement, else the whole item is
    invalid. Every item (train and test split alike — this is not gated by
    ``hflip_prob``'s train-only rule) then also emits ``extra_video`` uint8
    ``[E, 3, S, S]`` (frames at ``g = L + delta``, or ``g = L`` when
    invalid), ``extra_disp`` float32 ``[T, E, 3]`` (waypoint units, rad,
    UNSCALED — displacement of each extra frame relative to every window
    frame's body frame: ``(R(-yaw_t)(pos_g - pos_t) / spacing, wrap(yaw_g -
    yaw_t))``, zeroed on invalid slots), ``extra_k`` int64 ``[E]`` (=
    ``delta``, 0 when invalid) and ``extra_valid`` bool ``[E]`` (all-False
    together, never partial — the draw is per-item, not per-offset). hflip
    (train only) applies the window's own coin to the extra frames too:
    mirrors ``extra_video`` and negates ``extra_disp[..., 1:]``.
    """

    def __init__(
        self,
        entries: list[dict],
        split: str,
        num_frames: int = 12,
        image_size: int = 224,
        action_scales: tuple[float, float, float] = (1.5, 0.3, 0.35),
        hflip_prob: float = 0.0,
        stride: int = 1,
        emit_meta: bool = False,
        extra_goal_frames: int = 0,
        extra_goal_max: int = 21,
    ):
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        if int(num_frames) < 2:
            raise ValueError(f"num_frames must be >= 2, got {num_frames}")
        if int(stride) < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if not 0.0 <= float(hflip_prob) <= 1.0:
            raise ValueError(f"hflip_prob must be in [0, 1], got {hflip_prob!r}")
        if int(extra_goal_frames) < 0:
            raise ValueError(f"extra_goal_frames must be >= 0, got {extra_goal_frames}")
        if int(extra_goal_max) < 1:
            raise ValueError(f"extra_goal_max must be >= 1, got {extra_goal_max}")

        self.entries = list(entries)
        self.split = split
        self.num_frames = int(num_frames)
        self.image_size = int(image_size)
        self.action_scales = np.asarray(action_scales, dtype=np.float32)
        self.hflip_prob = float(hflip_prob)
        self.stride = int(stride)
        self.emit_meta = bool(emit_meta)
        self.extra_goal_frames = int(extra_goal_frames)
        self.extra_goal_max = int(extra_goal_max)

        self._traj: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        self._index: list[tuple[int, str, int]] = []
        for dataset_idx, entry in enumerate(self.entries):
            data_folder = Path(entry["data_folder"])
            names_file = Path(entry["split_dir"]) / split / "traj_names.txt"
            traj_names = [ln for ln in names_file.read_text().splitlines() if ln]

            kept = missing_pkl = mismatched = too_short = 0
            for traj in traj_names:
                status, position, yaw = _load_trajectory(data_folder / traj)
                if status == "missing_pkl":
                    missing_pkl += 1
                    continue
                if status == "mismatched":
                    mismatched += 1
                    continue
                n = yaw.shape[0]
                if n < self.num_frames:
                    too_short += 1
                    continue
                self._traj[(dataset_idx, traj)] = (position, yaw)
                for start in range(0, n - self.num_frames + 1, self.stride):
                    self._index.append((dataset_idx, traj, start))
                kept += 1
            logger.info(
                f"NavWindowDataset[{entry.get('name', dataset_idx)}/{split}]: "
                f"{kept} kept, {missing_pkl} missing pkl, {mismatched} mismatched, "
                f"{too_short} too short (< {self.num_frames} frames), "
                f"{len(traj_names)} listed -> {len(self._index)} windows so far"
            )

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        dataset_idx, traj, start = self._index[idx]
        entry = self.entries[dataset_idx]
        data_folder = Path(entry["data_folder"])
        spacing = float(entry["metric_waypoint_spacing"])
        traj_dir = data_folder / traj

        frames = [
            load_frame(traj_dir / f"{t}.jpg", self.image_size)
            for t in range(start, start + self.num_frames)
        ]
        video = torch.stack(frames)  # uint8 [T, 3, S, S]

        position, yaw = self._traj[(dataset_idx, traj)]
        window_pos = position[start : start + self.num_frames]
        window_yaw = yaw[start : start + self.num_frames]
        action = body_frame_actions(window_pos, window_yaw, spacing) / self.action_scales
        action = torch.from_numpy(action.astype(np.float32))  # float32 [T-1, 3]

        do_flip = self.hflip_prob > 0.0 and torch.rand(()).item() < self.hflip_prob
        if do_flip:
            video = torch.flip(video, dims=[-1])
            action = action.clone()
            action[:, 1] *= -1
            action[:, 2] *= -1

        out = {"video": {"main": video}, "action": action}

        if self.extra_goal_frames > 0:
            E = self.extra_goal_frames
            n = yaw.shape[0]
            last = start + self.num_frames - 1  # L: last window frame
            max_offset = min(self.extra_goal_max, n - 1 - last)  # D
            if max_offset >= 1:
                delta = torch.randint(1, max_offset + 1, (E,))  # U{1..D} w/ replacement
                extra_valid = torch.ones(E, dtype=torch.bool)
            else:
                delta = torch.zeros(E, dtype=torch.int64)
                extra_valid = torch.zeros(E, dtype=torch.bool)
            g = (last + delta).numpy()  # [E] frame indices (== last where invalid)

            extra_frames = [load_frame(traj_dir / f"{int(gi)}.jpg", self.image_size) for gi in g]
            extra_video = torch.stack(extra_frames)  # uint8 [E, 3, S, S]

            extra_disp = far_goal_displacement(window_pos, window_yaw, position[g], yaw[g], spacing)
            extra_disp = torch.from_numpy(extra_disp)  # float32 [T, E, 3]
            if not bool(extra_valid.any()):
                extra_disp = torch.zeros_like(extra_disp)
            if do_flip:
                extra_video = torch.flip(extra_video, dims=[-1])
                extra_disp = extra_disp.clone()
                extra_disp[..., 1] *= -1
                extra_disp[..., 2] *= -1

            out["extra_video"] = extra_video
            out["extra_disp"] = extra_disp
            out["extra_k"] = delta.to(torch.int64)
            out["extra_valid"] = extra_valid

        if self.emit_meta:
            out["traj"] = traj
            out["start"] = torch.tensor(start, dtype=torch.int64)
            out["dataset"] = str(entry.get("name", dataset_idx))
        return out


class NavPlanningDataset(Dataset):
    """One item per ``(traj, curr_time)`` in a frozen planning-eval index
    pickle (CompACT's ``navigation_eval.pkl`` shape: a list of ``(traj,
    curr_time, min_dist, max_dist)`` with ``min_dist == max_dist ==
    len_traj_pred`` — a fixed-horizon goal, matched by construction).

    ``idx`` indexes the ORIGINAL pickle list (stable under filtering, which
    is what ``scripts/plan_nav.py``'s gather/dedup needs), unlike CompACT's
    ``TrajectoryEvalDataset`` whose ``i`` is the position in the POST-filter
    index. The two are identical on a complete copy of the data (0 dropped),
    not 1:1 on a partial one.

    ``strict=True`` (default) raises when any index entry is dropped for an
    incomplete trajectory on disk: the published ATE/RPE numbers are means
    over 100 samples, and a mean over a silent subset is not comparable. ``strict=False`` keeps the survivors and exposes
    ``n_index_total`` / ``n_dropped`` for the caller to stamp into its
    results.
    """

    def __init__(
        self,
        entry: dict,
        index_pkl: str,
        context_size: int = 4,
        len_traj_pred: int = 8,
        image_size: int = 224,
        action_scales: tuple[float, float, float] = (1.5, 0.3, 0.35),
        strict: bool = True,
    ):
        self.data_folder = Path(entry["data_folder"])
        self.spacing = float(entry["metric_waypoint_spacing"])
        self.context_size = int(context_size)
        self.len_traj_pred = int(len_traj_pred)
        self.image_size = int(image_size)
        self.action_scales = np.asarray(action_scales, dtype=np.float32)

        with open(index_pkl, "rb") as f:
            raw_index = pickle.load(f)

        traj_cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._items: list[tuple[int, str, int]] = []  # (orig_idx, traj, curr_time)
        dropped = 0
        for orig_idx, (traj, curr_time, min_d, max_d) in enumerate(raw_index):
            if int(min_d) != self.len_traj_pred or int(max_d) != self.len_traj_pred:
                raise ValueError(
                    f"index entry {orig_idx} has min_dist={min_d} max_dist={max_d} "
                    f"!= len_traj_pred={self.len_traj_pred} — not a fixed-horizon goal"
                )
            curr_time = int(curr_time)
            if traj not in traj_cache:
                status, position, yaw = _load_trajectory(self.data_folder / traj)
                traj_cache[traj] = (position, yaw) if status == "ok" else None
            cached = traj_cache[traj]
            if cached is None:
                dropped += 1
                continue
            _, yaw = cached
            lo = curr_time - self.context_size + 1
            hi = curr_time + self.len_traj_pred
            if lo < 0 or hi >= yaw.shape[0]:
                dropped += 1
                continue
            self._items.append((orig_idx, traj, curr_time))
        self._traj_cache = {k: v for k, v in traj_cache.items() if v is not None}
        self.n_index_total = len(raw_index)
        self.n_dropped = dropped
        logger.info(
            f"NavPlanningDataset[{index_pkl}]: {len(self._items)} / {len(raw_index)} "
            f"items kept ({dropped} dropped: incomplete trajectory on disk)"
        )
        if dropped and strict:
            raise RuntimeError(
                f"{dropped}/{len(raw_index)} planning-index entries dropped (incomplete "
                f"trajectories under {self.data_folder}) — refusing to report a subset "
                "mean against the 100-sample anchors; pass strict=False to override"
            )

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int) -> dict:
        orig_idx, traj, curr_time = self._items[i]
        position, yaw = self._traj_cache[traj]
        traj_dir = self.data_folder / traj

        ctx_times = list(range(curr_time - self.context_size + 1, curr_time + 1))
        obs = torch.stack(
            [load_frame(traj_dir / f"{t}.jpg", self.image_size) for t in ctx_times]
        )  # uint8 [context_size, 3, S, S]
        goal_time = curr_time + self.len_traj_pred
        goal = load_frame(traj_dir / f"{goal_time}.jpg", self.image_size).unsqueeze(0)

        ctx_pos = position[ctx_times[0] : ctx_times[-1] + 1]
        ctx_yaw = yaw[ctx_times[0] : ctx_times[-1] + 1]
        ctx_action = body_frame_actions(ctx_pos, ctx_yaw, self.spacing) / self.action_scales

        gt_actions, goal_pos = nwm_fixed_frame_actions(
            position, yaw, curr_time, self.len_traj_pred, self.spacing
        )

        return {
            "idx": torch.tensor(orig_idx, dtype=torch.int64),
            "obs": obs,
            "goal": goal,
            "ctx_action": torch.from_numpy(ctx_action.astype(np.float32)),
            "gt_actions": torch.from_numpy(gt_actions),  # unscaled waypoint units
            "goal_pos": torch.from_numpy(goal_pos),
            "traj": traj,
            "curr_time": torch.tensor(curr_time, dtype=torch.int64),
        }


# --------------------------------------------------------------------------
# build_loaders.
# --------------------------------------------------------------------------


def _normalize_entries(datasets) -> list[dict]:
    """Convert Hydra's DictConfig/ListConfig ``datasets`` to plain dicts and
    resolve each entry's ``split_dir`` to an absolute path.

    ``hydra.job.chdir=true`` makes ``os.getcwd()`` the run dir, not the
    repo root, so a relative ``split_dir`` is resolved against
    ``hydra.utils.get_original_cwd()``; outside a Hydra run (e.g. tests or
    this module's own scripts) it falls back to ``os.getcwd()``.
    """
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(datasets):
            datasets = OmegaConf.to_container(datasets, resolve=True)
    except ImportError:
        pass

    try:
        from hydra.utils import get_original_cwd

        base = Path(get_original_cwd())
    except Exception:
        base = Path(os.getcwd())

    entries = []
    for d in datasets:
        d = dict(d)
        split_dir = Path(d["split_dir"])
        d["split_dir"] = str(split_dir if split_dir.is_absolute() else base / split_dir)
        entries.append(d)
    return entries


def build_loaders(
    datasets: list[dict],
    batch_size: int,
    num_frames: int = 12,
    image_size: int = 224,
    num_workers: int = 8,
    persistent_workers: bool = True,
    pin_memory: bool = True,
    action_scales: tuple[float, float, float] = (1.5, 0.3, 0.35),
    hflip_prob: float = 0.0,
    train_stride: int = 1,
    val_stride: int = 8,
    samples_per_epoch: int | None = None,
    val_max_windows: int | None = None,
    emit_meta: bool = False,
    extra_goal_frames: int = 0,
    extra_goal_max: int = 21,
) -> tuple[DataLoader, DataLoader]:
    """``(train_loader, val_loader)`` for ``train.py``'s
    ``hydra.utils.instantiate``.

    training: shuffled, ``drop_last=True`` (``RandomSampler`` with
    ``num_samples=samples_per_epoch`` when set, without replacement).
    validation: the test split's fixed windows at ``val_stride``, sorted
    deterministic order, ``drop_last=False``; ``val_max_windows`` truncates
    it to a fixed prefix when set. ``hflip_prob`` reaches the TRAIN
    dataset only — validation is always ``hflip_prob=0``. ``emit_meta``
    (both splits) adds ``traj``/``start``/``dataset`` to every sample.
    ``extra_goal_frames``/``extra_goal_max`` (both splits alike — unlike
    ``hflip_prob`` this is not train-only) add the far skip-head
    targets (:class:`NavWindowDataset` docstring); E is
    fixed by config so the default collate stacks it like any other field.

    ``datasets`` is a list of ``{name, data_folder, split_dir,
    metric_waypoint_spacing}`` — one :class:`NavWindowDataset` is built per
    entry and, when there is more than one, concatenated
    (``ConcatDataset``), matching ``data/waymo.py``'s multi-root pattern.
    """
    entries = _normalize_entries(datasets)

    def _build(split: str, stride: int, p_hflip: float) -> Dataset:
        parts = [
            NavWindowDataset(
                [e],
                split,
                num_frames=num_frames,
                image_size=image_size,
                action_scales=action_scales,
                hflip_prob=p_hflip,
                stride=stride,
                emit_meta=emit_meta,
                extra_goal_frames=extra_goal_frames,
                extra_goal_max=extra_goal_max,
            )
            for e in entries
        ]
        return parts[0] if len(parts) == 1 else ConcatDataset(parts)

    train_ds = _build("train", train_stride, hflip_prob)
    val_ds = _build("test", val_stride, 0.0)
    if val_max_windows is not None and len(val_ds) > int(val_max_windows):
        val_ds = Subset(val_ds, list(range(int(val_max_windows))))

    common = dict(
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        persistent_workers=bool(persistent_workers) and int(num_workers) > 0,
        pin_memory=bool(pin_memory),
    )
    if samples_per_epoch is not None:
        sampler = RandomSampler(
            train_ds, replacement=False, num_samples=int(samples_per_epoch)
        )
        train_loader = DataLoader(train_ds, sampler=sampler, drop_last=True, **common)
    else:
        train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader
