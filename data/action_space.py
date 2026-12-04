"""Canonical action / proprio spaces for the OXE + MimicGen mixture (numpy).

Implements the GAM pretraining protocol (Geometric-Action-Model,
``src/robot/data/pretraining.py`` + rotation helpers in ``dataset.py``, MIT),
ported to numpy so it runs inside DataLoader workers with no torch/scipy:

    eef_delta7 : [dx, dy, dz, drot_x, drot_y, drot_z, gripper_close]
                 base-frame EEF translation delta, SO(3) rotation VECTOR of the
                 relative rotation, gripper close-probability in [0, 1].
    joint_pos  : [q0..q6, gripper_close]  (dpc's DROID convention, 8-D) —
                 only for datasets whose data carries joint positions.
    proprio    : [x, y, z, roll, pitch, yaw, grip]  (extrinsic XYZ Euler; quats xyzw)

Every dataset also carries a per-dim ``action_mask``: masked dims are zeroed
here AND excluded from the action loss (``models.dpc`` ``action_mask``).

Normalization (per dataset, applied by ``Normalizer``):
    a_norm = 2 * (a - q01) / (q99 - q01 + eps) - 1        (unclamped, GAM)
Dims with q99 - q01 < 1e-6 pass through raw; the gripper dim is mapped
deterministically ``2 g - 1`` (identical to the quantile map when q01=0 and
q99=1, and well-defined for constant-gripper sets). Stats come from
``scripts/compute_oxe_action_stats.py`` → ``<OXE_ROOT>/_stats/<space>/<name>.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from data.oxe_specs import ACTION_DIM, GRIPPER_DIM, OxeSpec

# Bump when any transform below changes semantics; stats files record it and
# the loader refuses stale files.
TRANSFORM_VERSION = "gam-v1"
MIMICGEN_ACTION_SCALE = np.asarray([0.05, 0.05, 0.05, 0.5, 0.5, 0.5], dtype=np.float32)
CONSTANT_DIM_THRESHOLD = 1e-6


# --------------------------------------------------------------------------- #
# Rotation helpers (match GAM / scipy conventions)                            #
# --------------------------------------------------------------------------- #


def quat_xyzw_to_rpy(q: np.ndarray) -> np.ndarray:
    """(..., 4) quaternion (qx, qy, qz, qw) → (..., 3) extrinsic XYZ Euler (roll, pitch, yaw).

    Matches ``scipy.spatial.transform.Rotation.from_quat(q).as_euler("xyz")``;
    the asin argument is clamped for gimbal lock.
    """
    q = np.asarray(q, dtype=np.float64)
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return np.stack([roll, pitch, yaw], axis=-1).astype(np.float32)


def rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """Extrinsic XYZ Euler (roll, pitch, yaw) → active rotation matrix R = Rz Ry Rx."""
    rpy = np.asarray(rpy, dtype=np.float64)
    r, p, y = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    row0 = np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1)
    row1 = np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1)
    row2 = np.stack([-sp, cp * sr, cp * cr], -1)
    return np.stack([row0, row1, row2], -2)


def euler_zxy_to_matrix(e: np.ndarray) -> np.ndarray:
    """GAM's ZXY Euler (z, x, y) → matrix ``Ry @ Rx @ Rz`` (dlr_edan)."""
    e = np.asarray(e, dtype=np.float64)
    z, x, y = e[..., 0], e[..., 1], e[..., 2]
    cz, sz, cx, sx, cy, sy = np.cos(z), np.sin(z), np.cos(x), np.sin(x), np.cos(y), np.sin(y)
    o, i = np.zeros_like(z), np.ones_like(z)
    rz = np.stack([cz, -sz, o, sz, cz, o, o, o, i], -1).reshape(*z.shape, 3, 3)
    rx = np.stack([i, o, o, o, cx, -sx, o, sx, cx], -1).reshape(*z.shape, 3, 3)
    ry = np.stack([cy, o, sy, o, i, o, -sy, o, cy], -1).reshape(*z.shape, 3, 3)
    return ry @ rx @ rz


def rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    """SO(3) exp map via the unit quaternion (as GAM)."""
    rv = np.asarray(rv, dtype=np.float64)
    angle = np.clip(np.linalg.norm(rv, axis=-1, keepdims=True), 1e-12, None)
    axis = rv / angle
    half = angle * 0.5
    w = np.cos(half)[..., 0]
    x, y, z = (axis * np.sin(half))[..., 0], (axis * np.sin(half))[..., 1], (axis * np.sin(half))[..., 2]
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    xy, xz, yz, wx, wy, wz = x * y, x * z, y * z, w * x, w * y, w * z
    row0 = np.stack([ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy)], -1)
    row1 = np.stack([2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx)], -1)
    row2 = np.stack([2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz], -1)
    return np.stack([row0, row1, row2], -2)


def matrix_to_rotvec(m: np.ndarray) -> np.ndarray:
    """SO(3) log map with a quaternion branch for near-π stability (as GAM)."""
    m = np.asarray(m, dtype=np.float64)
    shp = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    q_abs = np.sqrt(np.clip(np.stack([
        1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22,
        1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22,
    ], -1), 0.0, None))
    cands = np.stack([
        np.stack([q_abs[:, 0] ** 2, m21 - m12, m02 - m20, m10 - m01], -1),
        np.stack([m21 - m12, q_abs[:, 1] ** 2, m10 + m01, m02 + m20], -1),
        np.stack([m02 - m20, m10 + m01, q_abs[:, 2] ** 2, m21 + m12], -1),
        np.stack([m10 - m01, m02 + m20, m21 + m12, q_abs[:, 3] ** 2], -1),
    ], 1) / (2.0 * np.clip(q_abs, 1e-6, None)[..., None])
    best = q_abs.argmax(-1)
    q = cands[np.arange(m.shape[0]), best]                     # [w, x, y, z]
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    q = np.where(q[:, :1] < 0, -q, q)
    xyz = q[:, 1:]
    sin_half = np.clip(np.linalg.norm(xyz, axis=-1, keepdims=True), 1e-12, None)
    angle = 2.0 * np.arctan2(sin_half, q[:, :1])
    return (xyz / sin_half * angle).reshape(*shp, 3).astype(np.float32)


# --------------------------------------------------------------------------- #
# Canonicalization                                                            #
# --------------------------------------------------------------------------- #


def _f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x.reshape(1, -1) if x.ndim == 1 else x


def _pad7(a: np.ndarray) -> np.ndarray:
    if a.shape[-1] >= 7:
        return a[..., :7]
    return np.concatenate([a, np.zeros((*a.shape[:-1], 7 - a.shape[-1]), a.dtype)], -1)


def _cat(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(p, dtype=np.float32) for p in parts], -1)


def _rel_rotvec(r_target: np.ndarray, r_current: np.ndarray) -> np.ndarray:
    return matrix_to_rotvec(r_target @ np.swapaxes(r_current, -1, -2))


def raw_state(cols: dict[str, np.ndarray], spec: OxeSpec) -> np.ndarray:
    """Concatenate the spec's raw state columns → float32 [T, S]."""
    parts = [_f32(cols[k]) for k in spec.state_keys]
    return np.concatenate(parts, -1)


def canonicalize_state(cols: dict[str, np.ndarray], spec: OxeSpec) -> np.ndarray:
    """Raw state columns → canonical proprio [T, 7] = [x, y, z, roll, pitch, yaw, grip]."""
    t = spec.state_transform
    if t == "mimicgen":
        pos = _f32(cols["robot0_eef_pos"])
        rpy = quat_xyzw_to_rpy(_f32(cols["robot0_eef_quat"]))
        qpos = _f32(cols["robot0_gripper_qpos"])
        if qpos.shape[-1] == 1:
            grip = qpos
        elif qpos.shape[-1] == 2:
            grip = qpos[:, :1] - qpos[:, 1:2]
        else:
            grip = np.abs(qpos).mean(-1, keepdims=True)
        return _cat(pos, rpy, grip)
    s = raw_state(cols, spec)
    n = s.shape[0]
    z = np.zeros((n, 1), np.float32)
    if t == "pos_euler_8d":
        return _cat(s[:, :6], s[:, 7:8])
    if t == "pos_euler_7d":
        return _pad7(s)
    if t == "pos_quat":
        return _cat(s[:, :3], quat_xyzw_to_rpy(s[:, 3:7]), s[:, 7:8])
    if t == "pos_quat_no_grip":
        return _cat(s[:, :3], quat_xyzw_to_rpy(s[:, 3:7]), z)
    if t == "droid_state":
        return _cat(s[:, :6], s[:, 6:7])
    if t == "zero":
        return np.zeros((n, 7), np.float32)
    if t == "austin_buds":
        return _cat(s[:, :6], s[:, 7:8])
    if t == "nyu_franka":
        return _cat(s[:, -6:], z)
    if t == "cmu_stretch":
        return _cat(s[:, :3], np.zeros((n, 2), np.float32), s[:, 3:4], z)
    if t == "language_table":
        return _cat(s[:, :2], np.zeros((n, 5), np.float32))
    if t == "robocasa":
        return _cat(s[:, 7:10], quat_xyzw_to_rpy(s[:, 10:14]), s[:, 14:15] - s[:, 15:16])
    raise ValueError(f"Unknown state transform {t!r}")


def canonicalize_eef_action(
    cols: dict[str, np.ndarray], spec: OxeSpec, state7: np.ndarray, fps: float
) -> np.ndarray:
    """Raw action (+ state/extra columns) → GAM canonical eef_delta7 [T, 7], mask applied."""
    a = _f32(cols[spec.action_key])
    st = np.asarray(state7, dtype=np.float32)[: a.shape[0]]
    t = spec.action_transform
    n = a.shape[0]
    zero = np.zeros((n, 1), np.float32)

    if t == "droid_target":
        cur = _f32(cols["observation.state.cartesian_position"])[:n]
        grip = _f32(cols["action.gripper_position"])[:n, :1]
        out = _cat(a[:, :3] - cur[:, :3], _rel_rotvec(rpy_to_matrix(a[:, 3:6]), rpy_to_matrix(cur[:, 3:6])), grip)
    elif t == "state_euler_residual":                       # bridge
        target = st[:, 3:6] + a[:, 3:6]
        out = _cat(a[:, :3], _rel_rotvec(rpy_to_matrix(target), rpy_to_matrix(st[:, 3:6])), 1.0 - a[:, 6:7])
    elif t == "axis_angle_residual":                        # bc_z (state rot is a rotvec)
        cur = rotvec_to_matrix(st[:, 3:6])
        tgt = rotvec_to_matrix(st[:, 3:6] + a[:, 3:6])
        out = _cat(a[:, :3], _rel_rotvec(tgt, cur), 1.0 - a[:, 6:7])
    elif t == "furniture_bench":
        cur = rpy_to_matrix(st[:, 3:6])
        local = rpy_to_matrix(a[:, 3:6])
        out = _cat(a[:, :3], matrix_to_rotvec(cur @ local @ np.swapaxes(cur, -1, -2)), 1.0 - a[:, 6:7])
    elif t in ("base_rpy_open", "base_rpy_close"):
        grip = a[:, 6:7] if t.endswith("close") else 1.0 - a[:, 6:7]
        out = _cat(a[:, :3], matrix_to_rotvec(rpy_to_matrix(a[:, 3:6])), grip)
    elif t == "taco_world":
        out = _cat(a[:, :3] / 50.0, matrix_to_rotvec(rpy_to_matrix(a[:, 3:6] / 20.0)), 1.0 - a[:, 6:7])
    elif t in ("velocity_open", "velocity_no_grip"):
        grip = (1.0 - a[:, 6:7]) if t.endswith("open") else zero
        out = _cat(a[:, :6] / float(fps), grip)
    elif t in ("euler_xyz_open", "euler_xyz_no_grip", "euler_zxy_open"):
        m = euler_zxy_to_matrix(a[:, 3:6]) if "zxy" in t else rpy_to_matrix(a[:, 3:6])
        grip = (1.0 - a[:, 6:7]) if t.endswith("open") else zero
        out = _cat(a[:, :3], matrix_to_rotvec(m), grip)
    elif t == "open_to_close":
        out = _pad7(a).copy()
        out[:, 6] = 1.0 - out[:, 6]
    elif t == "signed_to_close":
        out = _pad7(a).copy()
        out[:, 6] = (out[:, 6] + 1.0) * 0.5
    elif t == "xyz_only":
        out = _cat(a[:, :3], np.zeros((n, 4), np.float32))
    elif t == "nyu_franka":
        eef = a[:, -8:-2]
        out = _cat(eef[:, :3], matrix_to_rotvec(rpy_to_matrix(eef[:, 3:6])), 1.0 - a[:, -2:-1])
    elif t == "drop_last":
        out = _pad7(a[:, :-1])
    elif t == "xy_only":
        out = _cat(a[:, :2], np.zeros((n, 5), np.float32))
    elif t == "mimicgen_osc":
        out = _cat(a[:, :6] * MIMICGEN_ACTION_SCALE, (a[:, 6:7] + 1.0) * 0.5)
    elif t == "robocasa":
        out = _cat(a[:, 5:11], a[:, 11:12]) if a.shape[-1] >= 12 else _pad7(a).copy()
        out[:, 6] = np.clip((out[:, 6] + 1.0) * 0.5, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown action transform {t!r}")

    out = _pad7(out).astype(np.float32, copy=False)
    mask = np.asarray(spec.action_mask, dtype=np.float32)
    return out * mask


def canonicalize_joint_action(cols: dict[str, np.ndarray], spec: OxeSpec, eef7: np.ndarray) -> np.ndarray:
    """Joint-position action [T, 8] = [q0..q6 (target), gripper_close].

    ``column``: the dataset stores a joint-position target per step (DROID).
    ``next_state``: q_{t+1} from the state (last row repeats). The gripper dim
    is the canonical eef action's gripper (already close ∈ [0, 1]).
    """
    js = spec.joint_source
    if js is None:
        raise ValueError(f"{spec.name}: no joint_source; joint_pos action space unavailable")
    q = _f32(cols[js["key"]])
    if js.get("slice"):
        a, b = js["slice"]
        q = q[:, a:b]
    if q.shape[-1] != 7:
        raise ValueError(f"{spec.name}: expected 7 joints, got {q.shape[-1]} from {js}")
    if js["type"] == "next_state":
        q = np.concatenate([q[1:], q[-1:]], 0)
    elif js["type"] != "column":
        raise ValueError(f"unknown joint_source type {js['type']!r}")
    n = min(q.shape[0], eef7.shape[0])
    return _cat(q[:n], eef7[:n, 6:7])


def action_mask(spec: OxeSpec, action_space: str) -> np.ndarray:
    if action_space == "eef_delta7":
        return np.asarray(spec.action_mask, dtype=bool)
    if action_space == "joint_pos":
        return np.ones(ACTION_DIM[action_space], dtype=bool)
    raise ValueError(f"action_mask: no GAM mask for action_space {action_space!r} "
                     "(u80 masks come from data/u80_space.py)")


def canonicalize(
    cols: dict[str, np.ndarray], spec: OxeSpec, action_space: str, fps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ (action [T, A], state7 [T, 7], mask [A] bool) in the requested space."""
    state7 = canonicalize_state(cols, spec)
    eef7 = canonicalize_eef_action(cols, spec, state7, fps)
    if action_space == "eef_delta7":
        act = eef7
    elif action_space == "joint_pos":
        act = canonicalize_joint_action(cols, spec, eef7)
    else:
        raise ValueError(f"unknown action_space {action_space!r}")
    n = min(act.shape[0], state7.shape[0])
    return act[:n], state7[:n], action_mask(spec, action_space)


# --------------------------------------------------------------------------- #
# Statistics + normalization                                                  #
# --------------------------------------------------------------------------- #


def stats_path(stats_dir: str | Path, action_space: str, name: str) -> Path:
    return Path(stats_dir) / action_space / f"{name}.json"


def load_stats(stats_dir: str | Path, action_space: str, name: str) -> dict[str, Any]:
    p = stats_path(stats_dir, action_space, name)
    if not p.is_file():
        raise FileNotFoundError(
            f"No action stats for {name!r}/{action_space} at {p}. Run:\n"
            f"  uv run python scripts/compute_oxe_action_stats.py --action-space {action_space} "
            f"--datasets {name} --out-dir {Path(stats_dir)}"
        )
    d = json.loads(p.read_text())
    if d.get("transform_version") != TRANSFORM_VERSION:
        raise ValueError(
            f"{p}: transform_version {d.get('transform_version')!r} != {TRANSFORM_VERSION!r}; "
            "recompute the stats"
        )
    if d.get("action_space") != action_space:
        raise ValueError(f"{p}: action_space {d.get('action_space')!r} != {action_space!r}")
    return d


class Normalizer:
    """Per-dataset canonical-action / proprio normalizer (GAM q01/q99 by default)."""

    def __init__(
        self,
        stats: dict[str, Any] | None,
        action_space: str,
        mode: str = "q01_q99",
        clip: float | None = None,
        eps: float = 1e-8,
    ):
        if mode not in ("q01_q99", "mean_std", "none"):
            raise ValueError(f"normalization must be q01_q99|mean_std|none, got {mode!r}")
        if mode != "none" and stats is None:
            raise ValueError("normalization != none requires stats")
        self.mode = mode
        self.clip = None if clip is None else float(clip)
        self.eps = float(eps)
        self.action_space = action_space
        self.gripper_dim = GRIPPER_DIM[action_space]
        self.a = self._prep(stats["action"]) if stats else None
        self.s = self._prep(stats["state"]) if stats else None

    def _prep(self, d: dict[str, Any]) -> dict[str, np.ndarray]:
        q01 = np.asarray(d["q01"], np.float32)
        q99 = np.asarray(d["q99"], np.float32)
        mean = np.asarray(d["mean"], np.float32)
        std = np.asarray(d["std"], np.float32)
        if self.mode == "mean_std":
            const = np.abs(std) < CONSTANT_DIM_THRESHOLD
        else:
            const = np.abs(q99 - q01) < CONSTANT_DIM_THRESHOLD
        return {"q01": q01, "q99": q99, "mean": mean, "std": std,
                "scale": q99 - q01 + self.eps, "active": ~const}

    def _apply(self, x: np.ndarray, p: dict[str, np.ndarray], active: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if self.mode == "mean_std":
            y = (x - p["mean"]) / (p["std"] + self.eps)
        else:
            y = 2.0 * (x - p["q01"]) / p["scale"] - 1.0
        if self.clip is not None:
            y = np.clip(y, -self.clip, self.clip)
        return np.where(active, y, x).astype(np.float32)

    def action(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, np.float32)
        if self.mode == "none":
            return a
        out = self._apply(a, self.a, self.a["active"])
        g = self.gripper_dim
        # close ∈ [0,1] → [-1, 1]. The clip matters for nyu_franka_play, whose
        # raw gripper is signed {-1, 1}: GAM's literal ``1 - g`` yields {0, 2}
        # and GAM's q01/q99 normalization then maps it to {-1, 1} — clipping
        # first reproduces exactly that normalized value here.
        out[:, g] = 2.0 * np.clip(a[:, g], 0.0, 1.0) - 1.0
        return out

    def action_inverse(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, np.float32)
        if self.mode == "none":
            return y
        p = self.a
        if self.mode == "mean_std":
            x = y * (p["std"] + self.eps) + p["mean"]
        else:
            x = (y + 1.0) / 2.0 * p["scale"] + p["q01"]
        x = np.where(p["active"], x, y).astype(np.float32)
        g = self.gripper_dim
        x[:, g] = (y[:, g] + 1.0) / 2.0
        return x

    def state(self, s: np.ndarray) -> np.ndarray:
        if self.mode == "none":
            return np.asarray(s, np.float32)
        return self._apply(s, self.s, self.s["active"])


def summarize(arr: np.ndarray) -> dict[str, list[float]]:
    """q01/q99/mean/std/min/max per dim of a [N, D] array (finite rows only)."""
    arr = np.asarray(arr, np.float32)
    arr = arr[np.isfinite(arr).all(-1)]
    if arr.shape[0] == 0:
        raise ValueError("no finite rows")
    q01, q99 = np.percentile(arr, [1, 99], axis=0)
    return {
        "q01": q01.astype(np.float32).tolist(), "q99": q99.astype(np.float32).tolist(),
        "mean": arr.mean(0).tolist(), "std": arr.std(0).tolist(),
        "min": arr.min(0).tolist(), "max": arr.max(0).tolist(),
    }


__all__ = [
    "MIMICGEN_ACTION_SCALE", "Normalizer", "TRANSFORM_VERSION", "action_mask",
    "canonicalize", "canonicalize_eef_action", "canonicalize_joint_action",
    "canonicalize_state", "euler_zxy_to_matrix", "load_stats", "matrix_to_rotvec",
    "quat_xyzw_to_rpy", "raw_state", "rotvec_to_matrix", "rpy_to_matrix", "stats_path",
    "summarize",
]
