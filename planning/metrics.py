"""Navigation planning metrics: a closed-form numpy re-implementation of the
`evo`-based metrics in NWM's `planning_eval.py` (`actions_to_traj`,
`evaluate`, `eval_metrics`; https://github.com/facebookresearch/nwm,
CC BY-NC 4.0, see NOTICE.md). Line references point at the CompACT version.

Derivation (why the closed forms equal evo's `ape`/`rpe` here): both
trajectories in `actions_to_traj` get the *same constant* orientation for
every pose (`orientations_quat_wxyz[:, -1] = 1`, i.e. `(w,x,y,z)=(0,0,0,1)`
— a 180-degree rotation about z, not actually identity despite the upstream
comment, but constant across all poses and both trajectories). `eval_metrics`
calls `evo`'s `ape`/`rpe` with `pose_relation=PoseRelation.translation_part`
and `align=False` (`correct_scale=False`), so:
  - APE (`ate`) reduces to `sqrt(mean_i ||t_pred_i - t_ref_i||^2)` — a shared
    constant rotation on positions that are otherwise identical between the
    two trajectories' z=0 embedding cancels out of a pure position subtraction
    (`positions_xyz[:, :2] = actions`, z always 0), so this is exactly RMSE
    over raw `(x, y)` in the planner's own frame.
  - RPE with `delta=1.0 frame` reduces to `sqrt(mean_i ||dt_pred_i -
    dt_ref_i||^2)` over the `H-1` consecutive-pose position deltas, same
    reasoning (`sync.associate_trajectories` is a no-op here: both
    trajectories share identical `timestamps = arange(H)`).
`ate`/`rpe_trans` take `[H, 2]` planar positions directly (the `z=0` padding
`actions_to_traj` does is irrelevant to a translation-only, unaligned metric).
"""

from __future__ import annotations

import numpy as np


def ate(pred: np.ndarray, gt: np.ndarray) -> float:
    """RMSE of per-pose position error. `pred`, `gt`: `[H, 2]` -> evo APE
    (`PoseRelation.translation_part`, `align=False`) equivalent."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    diff = pred - gt
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def rpe_trans(pred: np.ndarray, gt: np.ndarray) -> float:
    """RMSE of consecutive-pose relative-position error (`delta=1` frame).
    `pred`, `gt`: `[H, 2]` -> `[H-1]` deltas -> evo RPE
    (`PoseRelation.translation_part`, `align=False`, `delta=1.0` frames)
    equivalent."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    d_pred = pred[1:] - pred[:-1]
    d_gt = gt[1:] - gt[:-1]
    diff = d_pred - d_gt
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def pos_diff_norm(pred_final: np.ndarray, goal_xy: np.ndarray) -> float:
    """`||pred_final - goal_xy||`. `pred_final`, `goal_xy`: `[2]`."""
    pred_final = np.asarray(pred_final, dtype=np.float64)
    goal_xy = np.asarray(goal_xy, dtype=np.float64)
    return float(np.linalg.norm(pred_final - goal_xy))


def yaw_diff_norm(pred_yaw: float, goal_yaw: float) -> float:
    """`|atan2(sin(pred_yaw - goal_yaw), cos(pred_yaw - goal_yaw))|` — wrapped
    absolute yaw error, `planning_eval.py:755-758`."""
    d = float(pred_yaw) - float(goal_yaw)
    return float(abs(np.arctan2(np.sin(d), np.cos(d))))


def evaluate_sample(
    pred_actions: np.ndarray,
    pred_yaw: float,
    gt_actions: np.ndarray,
    goal_pos: np.ndarray,
) -> dict[str, float]:
    """`planning_eval.py:744-769`'s per-sample metric block.

    Args:
        pred_actions: `[H, 2]` predicted cumulative waypoint positions.
        pred_yaw: scalar predicted final yaw (`deltas[..., -1].sum()`).
        gt_actions: `[H, 3]` NWM fixed-frame ground-truth rows (xy in waypoint
            units; column 2 = yaw relative to the context frame, CUMULATIVE —
            `angle_difference(yaw[0], yaw)`, CompACT `datasets.py:355` — not
            the planner's per-step `deltas[..., 2]`). Only `[:, :2]` is read
            here, matching upstream's `actions_to_traj(gt_actions[i, :, :2])`.
        goal_pos: `[3]` = `(x, y, yaw)` goal position/heading (`goal_pos[i, 0]`
            upstream).

    Returns:
        `{"ate", "rpe_trans", "pos_diff_norm", "yaw_diff_norm"}`.
    """
    pred_actions = np.asarray(pred_actions, dtype=np.float64)
    gt_actions = np.asarray(gt_actions, dtype=np.float64)
    goal_pos = np.asarray(goal_pos, dtype=np.float64)
    gt_xy = gt_actions[:, :2]
    return {
        "ate": ate(pred_actions, gt_xy),
        "rpe_trans": rpe_trans(pred_actions, gt_xy),
        "pos_diff_norm": pos_diff_norm(pred_actions[-1], goal_pos[:2]),
        "yaw_diff_norm": yaw_diff_norm(pred_yaw, goal_pos[-1]),
    }
