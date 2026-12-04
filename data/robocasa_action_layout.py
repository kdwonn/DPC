"""RoboCasa365 12-D action layouts (numpy only, importable from the loader,
the serving path and the sim scripts alike).

LeRobot on-disk order (``robocasa.utils.lerobot_utils.ACTION_KEY_ORDERING``):
``[base_motion(4), control_mode(1), eef_pos(3), eef_rot(3), gripper_close(1)]``.
``env.step()`` / the HDF5 demos use
``[eef_pos(3), eef_rot(3), gripper_close(1), base_motion(4), control_mode(1)]``.
"""
from __future__ import annotations

import numpy as np

LEROBOT_ACTION_LAYOUT = {       # name: (start, end) in the 12-d on-disk vector
    "base_motion": (0, 4),
    "control_mode": (4, 5),
    "end_effector_position": (5, 8),
    "end_effector_rotation": (8, 11),
    "gripper_close": (11, 12),
}
HDF5_ACTION_LAYOUT = {
    "end_effector_position": (0, 3),
    "end_effector_rotation": (3, 6),
    "gripper_close": (6, 7),
    "base_motion": (7, 11),
    "control_mode": (11, 12),
}


def lerobot_to_env_action(a_lerobot: np.ndarray) -> np.ndarray:
    """Reorder ``[..., 12]`` on-disk LeRobot actions to env/HDF5 ordering."""
    out = np.zeros_like(a_lerobot)
    for key, (ls, le) in LEROBOT_ACTION_LAYOUT.items():
        hs, he = HDF5_ACTION_LAYOUT[key]
        out[..., hs:he] = a_lerobot[..., ls:le]
    return out


def env_to_lerobot_action(a_env: np.ndarray) -> np.ndarray:
    """Inverse of :func:`lerobot_to_env_action`."""
    out = np.zeros_like(a_env)
    for key, (hs, he) in HDF5_ACTION_LAYOUT.items():
        ls, le = LEROBOT_ACTION_LAYOUT[key]
        out[..., ls:le] = a_env[..., hs:he]
    return out
