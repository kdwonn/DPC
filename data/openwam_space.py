"""OpenWAM-α RoboCasa365 action / proprio space, in numpy (loader + serving).

OpenWAM trains on a CONVERTED RoboCasa365 (``robocasa365_compact_native_delta_eef_v1``):

* action15 = ``[delta_xyz3, rot6d(Exp(delta_rotvec3)), gripper1, base4, control_mode1]``
  built from the env / HDF5 12-D action ``[delta_xyz3, delta_rotvec3,
  gripper_close1, base4, control_mode1]``; the gripper flips sign (env +1 =
  close → compact −1 closed / +1 open, ``minus1_closed_plus1_open``); the
  delta rotvec is used as is (``native_delta_rotation_scale_applied False``).
* state19 = ``[eef_pos_rel3, rot6d(eef_quat_rel), gripper_cmd1, base_pos3, rot6d(base_quat)]``
  from the LeRobot 16-D ``observation.state`` ``[base_pos3, base_quat4,
  eef_pos_rel3, eef_quat_rel4, gripper_qpos2]`` (their client's
  ``assemble_state19_proprio``: ``robocasa_state_to_eef10`` + base).
* min-max with the pooled stats (``normalization_stats.npy``: ``eef`` for
  actions, ``eef_state`` for the proprio): ``clip((x - min) / (max - min) * 2 - 1, -1, 1)``;
  the rot6d dims are identity by their stats.
* scattered into the 80-D unified vector: actions on ``unify_action_map``
  (dims 0-9, 68-72), proprio on ``unify_state_map`` (dims 0-9, 68-76). The
  inactive action dims are zero and EXCLUDED from their loss (``action_mask``).

Deploy inverse (their client): gather → min-max inverse (``x / scale +
offset``) → ``rot6d_to_axis_angle`` (clip ±1) → gripper sign back → env
order → ``binarize`` (gripper / control_mode at >= 0.5) → LeRobot order for
the dpc harness. The conversion functions are vendored VERBATIM from
the OpenWAM repository, ``benchmarks/utils/action_conversion.py`` (Apache-2.0,
commit a8992b6) so nothing here imports the clone.

Data-side use: ``OpenWAMSpace`` (stats + maps from the checkpoint dir) is
built once per dataset and is numpy-only, so DataLoader workers pickle it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from data.robocasa_action_layout import (
    HDF5_ACTION_LAYOUT, LEROBOT_ACTION_LAYOUT, env_to_lerobot_action, lerobot_to_env_action,
)

UNIFY_DIM = 80
ACTION15_DIM = 15
STATE19_DIM = 19
_NORM_EPS = 1e-6                     # openwam.dataloader.utils.normalization.NORM_EPS
_RC365_GRIPPER_WIDTH_OPEN = 0.1      # benchmarks/utils/action_conversion.py

# dpc LeRobot on-disk 12-D layout and the env / HDF5 layout: the one table in
# data/robocasa_action_layout.py (shared with the sim scripts / the bench)
LEROBOT_SLICES = LEROBOT_ACTION_LAYOUT
HDF5_SLICES = HDF5_ACTION_LAYOUT
# the harness / LeRobot 16-D state
STATE16_SLICES = {"base_pos": (0, 3), "base_quat": (3, 7), "eef_pos": (7, 10), "eef_quat": (10, 14),
                  "gripper": (14, 16)}


# ----- vendored conversions (OpenWAM benchmarks/utils/action_conversion.py) ----- #
def quat_xyzw_to_rot6d(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"quat must end with dimension 4, got shape {q.shape}")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, 1e-8)
    x, y, z, w = np.moveaxis(q, -1, 0)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    col1 = np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)], axis=-1)
    col2 = np.stack([2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)], axis=-1)
    return np.concatenate([col1, col2], axis=-1).astype(np.float32)


def rot6d_to_quat_xyzw(r6d: np.ndarray) -> np.ndarray:
    a1, a2 = r6d[:3], r6d[3:6]
    b1 = a1 / max(float(np.linalg.norm(a1)), 1e-8)
    b2 = a2 - float(np.dot(b1, a2)) * b1
    b2 = b2 / max(float(np.linalg.norm(b2)), 1e-8)
    b3 = np.cross(b1, b2)
    R = np.stack([b1, b2, b3], axis=1)
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([x, y, z, w], dtype=np.float32)


def quat_xyzw_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(-1)
    if q.shape[0] != 4:
        raise ValueError(f"quat must be 4-D xyzw, got shape {q.shape}")
    n = np.linalg.norm(q)
    if n < 1e-8:
        return np.zeros(3, dtype=np.float32)
    q = q / n
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    vn = np.linalg.norm(v)
    if vn < 1e-8:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * np.arctan2(vn, q[3])
    return ((v / vn) * angle).astype(np.float32)


def rot6d_to_axis_angle(r6d: np.ndarray) -> np.ndarray:
    return quat_xyzw_to_axis_angle(rot6d_to_quat_xyzw(np.asarray(r6d, dtype=np.float64).reshape(-1)))


def rc365_gripper_width_to_cmd(width) -> float:
    return float(np.clip(2.0 * float(width) / _RC365_GRIPPER_WIDTH_OPEN - 1.0, -1.0, 1.0))


def robocasa_state_to_eef10(eef_pos_rel, eef_rot_rel_quat_xyzw, gripper_qpos) -> np.ndarray:
    pos = np.asarray(eef_pos_rel, np.float32).reshape(-1)
    quat = np.asarray(eef_rot_rel_quat_xyzw, np.float32).reshape(-1)
    qpos = np.asarray(gripper_qpos, np.float32).reshape(-1)
    if pos.shape[0] != 3 or quat.shape[0] != 4 or qpos.shape[0] != 2:
        raise ValueError("robocasa proprio dims: eef_pos_rel 3, eef_rot_rel quat 4, gripper_qpos 2")
    grip = np.array([rc365_gripper_width_to_cmd(qpos[0] - qpos[1])], np.float32)
    return np.concatenate([pos, quat_xyzw_to_rot6d(quat), grip], axis=-1).astype(np.float32)


def binarize_robocasa_action12(action: np.ndarray) -> np.ndarray:
    out = np.asarray(action, dtype=np.float32).reshape(-1).copy()
    if out.shape != (12,):
        raise ValueError(f"expected a 12-D RoboCasa action, got {out.shape}")
    out[6] = 1.0 if float(out[6]) >= 0.5 else -1.0
    out[11] = 1.0 if float(out[11]) >= 0.5 else -1.0
    return out


# ----- the forward (training-side) rotation map ------------------------------- #
def axis_angle_to_rot6d(rotvec: np.ndarray) -> np.ndarray:
    """``rot6d(Exp(rotvec))``: Rodrigues, then the first two columns of R —
    the same column convention as ``quat_xyzw_to_rot6d`` (``R[:, 0], R[:, 1]``).
    Batched over leading dims."""
    v = np.asarray(rotvec, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    small = theta < 1e-12
    k = np.where(small, 0.0, v / np.where(small, 1.0, theta))
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zero = np.zeros_like(kx)
    K = np.stack([np.stack([zero, -kz, ky], -1), np.stack([kz, zero, -kx], -1), np.stack([-ky, kx, zero], -1)], -2)
    th = theta[..., None]
    R = np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1).astype(np.float32)


# ----- layouts ----------------------------------------------------------------- #
lerobot_to_env = lerobot_to_env_action
env_to_lerobot = env_to_lerobot_action


def env12_to_action15(a_env: np.ndarray) -> np.ndarray:
    """``[..., 12]`` env order -> ``[..., 15]`` compact (their converted dataset)."""
    a = np.asarray(a_env, np.float32)
    rot6d = axis_angle_to_rot6d(a[..., 3:6])
    return np.concatenate([a[..., 0:3], rot6d, -a[..., 6:7], a[..., 7:11], a[..., 11:12]], axis=-1).astype(np.float32)


def action15_to_env12(a15: np.ndarray) -> np.ndarray:
    """Their client's ``_bridge_action15`` (one row) + ``binarize_robocasa_action12``."""
    a15 = np.asarray(a15, np.float32).reshape(-1)
    if a15.shape != (ACTION15_DIM,):
        raise ValueError(f"expected compact action15, got {a15.shape}")
    delta_xyz = np.clip(a15[0:3], -1.0, 1.0)
    delta_rotvec = np.clip(rot6d_to_axis_angle(a15[3:9]), -1.0, 1.0)
    native_gripper = -a15[9:10]
    base5 = a15[10:15]
    a12 = np.concatenate([delta_xyz, delta_rotvec, native_gripper, base5[:4], base5[4:5]]).astype(np.float32)
    return binarize_robocasa_action12(a12)


def state16_to_state19(s16: np.ndarray) -> np.ndarray:
    s16 = np.asarray(s16, np.float32).reshape(-1)
    if s16.shape != (16,):
        raise ValueError(f"expected the 16-D LeRobot / harness state, got {s16.shape}")
    sl = {k: s16[a:b] for k, (a, b) in STATE16_SLICES.items()}
    eef10 = robocasa_state_to_eef10(sl["eef_pos"], sl["eef_quat"], sl["gripper"])
    return np.concatenate([eef10, sl["base_pos"], quat_xyzw_to_rot6d(sl["base_quat"])]).astype(np.float32)


# ----- normalization + unify ----------------------------------------------------- #
def minmax_normalize(x: np.ndarray, stats: dict) -> np.ndarray:
    lo, hi = stats["min"], stats["max"]
    rng = np.maximum(hi - lo, _NORM_EPS)
    return np.clip((np.asarray(x, np.float32) - lo) / rng * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)


def minmax_unnormalize(x: np.ndarray, stats: dict) -> np.ndarray:
    lo, hi = stats["min"], stats["max"]
    rng = np.maximum(hi - lo, _NORM_EPS)
    scale = 2.0 / rng
    offset = lo + rng / 2.0
    return (np.asarray(x, np.float32) / scale + offset).astype(np.float32)


def _expand_ranges(items) -> list[int]:
    out: list[int] = []
    for it in items:
        if isinstance(it, str) and "-" in it:
            a, b = it.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(it))
    return out


def load_openwam_maps(ckpt_dir: str | Path) -> dict:
    """``normalization_stats.npy`` + ``config.yaml`` of an OpenWAM checkpoint dir."""
    import yaml

    ckpt_dir = Path(ckpt_dir)
    raw = np.load(ckpt_dir / "normalization_stats.npy", allow_pickle=True).item()
    cfg = yaml.safe_load((ckpt_dir / "config.yaml").read_text())
    dl = cfg["dataloader"]
    if str(dl.get("normalize_mode")) != "min-max" or str(dl.get("action_mode")) != "eef" or not dl.get("unify_action"):
        raise ValueError(f"unsupported OpenWAM dataloader recipe: {dl.get('normalize_mode')}/"
                         f"{dl.get('action_mode')}/unify={dl.get('unify_action')}")
    if dl.get("binary_action_dims"):
        raise ValueError("binary_action_dims set: the deploy snap is not ported")
    a_idx = np.asarray(_expand_ranges(dl["unify_action_map"]), dtype=np.int64)
    s_idx = np.asarray(_expand_ranges(dl.get("unify_state_map") or dl["unify_action_map"]), dtype=np.int64)
    if a_idx.shape != (ACTION15_DIM,) or s_idx.shape != (STATE19_DIM,):
        raise ValueError(f"unify maps must cover 15 action / 19 state dims, got {a_idx.shape} / {s_idx.shape}")
    return {
        "action_stats": {k: np.asarray(raw["eef"][k], np.float32) for k in ("min", "max")},
        "state_stats": {k: np.asarray(raw["eef_state"][k], np.float32) for k in ("min", "max")},
        "action_dst_index": a_idx, "state_dst_index": s_idx, "unify_dim": UNIFY_DIM,
        "camera_layout": list(dl.get("camera_layout") or []),
    }


class OpenWAMSpace:
    """Both directions between the dpc RoboCasa conventions and OpenWAM's
    80-D unified spaces, from one checkpoint dir."""

    def __init__(self, ckpt_dir: str | Path):
        self.ckpt_dir = str(ckpt_dir)
        self.maps = load_openwam_maps(ckpt_dir)
        self.action_dst_index = self.maps["action_dst_index"]
        self.state_dst_index = self.maps["state_dst_index"]
        self.action_mask80 = np.zeros(UNIFY_DIM, dtype=bool)
        self.action_mask80[self.action_dst_index] = True

    # --- actions IN (loader) ---
    def action_lerobot12_to_unified80(self, a12: np.ndarray) -> np.ndarray:
        """``[..., 12]`` LeRobot order (the mirror's ``action`` column) -> ``[..., 80]``."""
        a12 = np.asarray(a12, np.float32)
        a15 = env12_to_action15(lerobot_to_env(a12))
        n15 = minmax_normalize(a15, self.maps["action_stats"])
        out = np.zeros(a12.shape[:-1] + (UNIFY_DIM,), np.float32)
        out[..., self.action_dst_index] = n15
        return out

    # --- actions OUT (serving) ---
    def unified80_to_action15(self, a80: np.ndarray) -> np.ndarray:
        raw = np.asarray(a80, np.float32)[..., self.action_dst_index]
        return minmax_unnormalize(raw, self.maps["action_stats"])

    def unified80_to_lerobot12(self, a80: np.ndarray) -> np.ndarray:
        """``[..., 80]`` -> ``[..., 12]`` LeRobot order, binarized (their client's decode)."""
        a80 = np.asarray(a80, np.float32)
        lead = a80.shape[:-1]
        a15 = self.unified80_to_action15(a80.reshape(-1, UNIFY_DIM))
        a12 = np.stack([action15_to_env12(r) for r in a15])
        return env_to_lerobot(a12).reshape(*lead, 12)

    # --- proprio IN (loader + serving) ---
    def state16_to_unified80(self, s16: np.ndarray) -> np.ndarray:
        s19 = state16_to_state19(s16)
        n19 = minmax_normalize(s19, self.maps["state_stats"])
        out = np.zeros(UNIFY_DIM, np.float32)
        out[self.state_dst_index] = n19
        return out

    def state16_batch_to_unified80(self, s16: np.ndarray) -> np.ndarray:
        return np.stack([self.state16_to_unified80(r) for r in np.asarray(s16, np.float32).reshape(-1, 16)])
