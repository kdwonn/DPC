"""Live-pose decode of chunk-relative plans in the RoboCasa sim worker.

A u80 ``data.action_frame=chunk`` model emits, per plan, the arm GOAL of every row relative to the
pose of the observation the plan was made from (row 0, the anchor): A_k = g_k − p_0, R_k = G_k R_0ᵀ.
RoboCasa's HYBRID_MOBILE_BASE controller takes per-step deltas, built on the MEASURED pose in arm
mode ("achieved") and on the previous goal in base mode ("desired"). The open-loop inverse (plan
time) cannot know the measured pose and gives too small an arm command, so the worker
converts row k right before its ``env.step`` from the eef pose it has just observed:

  * arm-mode row k ≥ 1 (and row 0, whatever its mode: the encoder's row-0 rule):
        δp_k = (A_k − (p_k − p_0)) / 0.05,   δr_k = log(R_k (R_k^live R_0ᵀ)ᵀ) / 0.5
  * base-mode row k ≥ 1: the same on the previous goal the controller holds,
        δp_k = (A_k − ĝ_{k−1}) / 0.05,       δr_k = log(R_k Ĝ_{k−1}ᵀ) / 0.5
  * each δ clipped at ±1 per dim (``Controller.scale_action``'s input clip), then
    ĝ_k = base + 0.05·clip(δp_k), Ĝ_k = Exp(0.5·clip(δr_k))·base — the goal the controller now holds.
    Without a clip ĝ_k = A_k (to rounding), i.e. ``robocasa_goal_steps(..., live_pos, live_rot)``
    row for row; with one, a following base-mode row chains from what was commanded, not from a
    goal the controller never received.

The pose is the dataset's: ``observation.state`` columns 7-9 / 10-13 = the env obs
``robot0_base_to_eef_pos`` / ``robot0_base_to_eef_quat`` (xyzw, base "center" site frame;
robocasa/utils/lerobot_utils.py ``LEROBOT_STATE_TO_HDF5_STATE``, PandaOmron_modality.json), read by
``state16_from_obs`` exactly as the bench worker assembles the policy's 16-D state. The control mode
deciding "desired" is the row's COMMANDED mode (LeRobot column 4, what the env receives). The other
columns (base motion, torso, mode, gripper) are the step decode's.

numpy only (imported by the spawned sim workers; no torch).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from data.action_space import matrix_to_rotvec, rotvec_to_matrix
from data.robocasa_action_layout import HDF5_ACTION_LAYOUT, lerobot_to_env_action
from data.u80_space import (
    RC365_ACTION_EEF_POS,
    RC365_ACTION_EEF_ROT,
    RC365_ACTION_MODE,
    RC365_OSC_INPUT_MAX,
    RC365_OSC_POS_SCALE,
    RC365_OSC_ROT_SCALE,
    RC365_STATE_EEF_POS,
    RC365_STATE_EEF_QUAT,
    quat_xyzw_to_matrix,
)

# The LeRobot observation.state 16-D layout of RoboCasa365 PandaOmron, as env obs keys in column order
# (robocasa/utils/lerobot_utils.py LEROBOT_STATE_TO_HDF5_STATE + PandaOmron_modality.json; the official
# gym_wrapper.py map_obs reads the same keys): base_pos[0:3] + base_quat[3:7] + base_to_eef_pos[7:10] +
# base_to_eef_quat[10:14] (xyzw) + gripper_qpos[14:16].
STATE16_OBS_KEYS = (
    "robot0_base_pos", "robot0_base_quat",
    "robot0_base_to_eef_pos", "robot0_base_to_eef_quat",
    "robot0_gripper_qpos",
)
STATE16_DIM = 16
PLAN_KEYS = ("A", "R", "rows12", "anchor_state")
_ARM = slice(RC365_ACTION_EEF_POS[0], RC365_ACTION_EEF_ROT[1])            # LeRobot columns 5-10
_ENV_ARM = slice(HDF5_ACTION_LAYOUT["end_effector_position"][0], HDF5_ACTION_LAYOUT["end_effector_rotation"][1])
_ENV_MODE = HDF5_ACTION_LAYOUT["control_mode"][0]                          # env column 11


def state16_from_obs(obs: dict) -> np.ndarray | None:
    """The 16-D ``observation.state`` vector (float32) from raw env obs, or None if a key is missing.
    The bench worker's assembly of the policy's state (``eval/robocasa/robocasa_benchmark.py``)."""
    if any(k not in obs for k in STATE16_OBS_KEYS):
        return None
    return np.concatenate([np.asarray(obs[k], dtype=np.float32).ravel() for k in STATE16_OBS_KEYS])


def eef_pose16(state16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(position [..., 3], rotation [..., 3, 3]) float64 of the eef in the base frame, from 16-D states —
    the columns ``chunk_actions`` / ``decode_chunk_lerobot12`` read (``RC365_STATE_EEF_*``)."""
    s = np.asarray(state16, np.float64)
    if s.shape[-1] != STATE16_DIM:
        raise ValueError(f"expected a [..., {STATE16_DIM}] state, got {s.shape}")
    p = s[..., RC365_STATE_EEF_POS[0]:RC365_STATE_EEF_POS[1]]
    return p, quat_xyzw_to_matrix(s[..., RC365_STATE_EEF_QUAT[0]:RC365_STATE_EEF_QUAT[1]])


def check_plan(plan: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(A [L, 3], R [L, 3, 3], rows12 [L, 12], anchor_state [16])`` of ONE env's plan, validated."""
    miss = [k for k in PLAN_KEYS if k not in plan]
    if miss:
        raise ValueError(f"chunk goal plan: missing {miss} (need {PLAN_KEYS})")
    A = np.asarray(plan["A"], np.float64)
    R = np.asarray(plan["R"], np.float64)
    rows = np.asarray(plan["rows12"], np.float64)
    anchor = np.asarray(plan["anchor_state"], np.float32)
    L = A.shape[0] if A.ndim == 2 else -1
    if (A.shape != (L, 3) or R.shape != (L, 3, 3) or rows.shape != (L, 12) or anchor.shape != (STATE16_DIM,)
            or L < 1):
        raise ValueError(f"chunk goal plan: A {A.shape}, R {R.shape}, rows12 {rows.shape}, anchor "
                         f"{anchor.shape} (want [L, 3], [L, 3, 3], [L, 12], [{STATE16_DIM}])")
    other = np.delete(rows, np.r_[_ARM], axis=1)
    if not (np.isfinite(A).all() and np.isfinite(R).all() and np.isfinite(other).all() and np.isfinite(anchor).all()):
        raise ValueError("chunk goal plan: non-finite goals, non-arm columns or anchor")
    return A, R, rows, anchor


class LiveGoalExecutor:
    """One env's plan, decoded one row per env step from the pose measured before that step.

    ``plan``: ``{"A": [L, 3] m, "R": [L, 3, 3], "rows12": [L, 12] LeRobot rows (non-arm columns as
    commanded; arm columns ignored, typically NaN), "anchor_state": [16] the state the plan was made
    from}`` (``DPCPolicy.plan_chunk_goals`` per env, after the bench's caller-side edits).
    ``check_anchor``: row 0's measured state must equal the anchor exactly (the worker measures the
    very observation the plan was made from; a mismatch is a protocol bug, raised).
    """

    def __init__(self, plan: dict[str, Any], *, check_anchor: bool = True) -> None:
        self.A, self.R, self.rows12, self.anchor_state = check_plan(plan)
        self.p0, self.R0 = eef_pose16(self.anchor_state)
        self.check_anchor = bool(check_anchor)
        self.k = 0
        self._gp: np.ndarray | None = None               # the goal the controller holds, anchor-relative
        self._gR: np.ndarray | None = None
        self.unclipped: list[np.ndarray] = []            # [6] per executed row (controller units)
        self.commanded: list[np.ndarray] = []            # [12] LeRobot rows as commanded

    @property
    def n_rows(self) -> int:
        return int(self.A.shape[0])

    def lerobot_row(self, state16: np.ndarray) -> np.ndarray:
        """Row k's 12-D LeRobot action (float64) from the 16-D state measured right before its step."""
        k = self.k
        if k >= self.n_rows:
            raise IndexError(f"live goal plan has {self.n_rows} rows; row {k} requested")
        s32 = np.asarray(state16, np.float32)
        if s32.shape != (STATE16_DIM,):
            raise ValueError(f"live state must be [{STATE16_DIM}], got {s32.shape}")
        if k == 0 and self.check_anchor and not np.array_equal(s32, self.anchor_state):
            raise ValueError("live goal plan: the state measured before row 0 differs from the plan's anchor "
                             f"(max |diff| {float(np.abs(s32 - self.anchor_state).max()):.3g}); the plan must be "
                             "made from the observation the worker executes it from")
        p, Rm = eef_pose16(state16)
        row = self.rows12[k].copy()
        desired = bool(row[RC365_ACTION_MODE] > 0) and k > 0
        if desired:                                      # base mode: on the goal the controller holds
            bp, bR = self._gp, self._gR
        else:                                            # arm mode (and row 0): on the measured pose
            bp, bR = p - self.p0, Rm @ self.R0.T
        dp = (self.A[k] - bp) / RC365_OSC_POS_SCALE
        dr = matrix_to_rotvec(self.R[k] @ bR.T).astype(np.float64) / RC365_OSC_ROT_SCALE
        lim = RC365_OSC_INPUT_MAX
        dpc, drc = np.clip(dp, -lim, lim), np.clip(dr, -lim, lim)
        self._gp = bp + RC365_OSC_POS_SCALE * dpc
        self._gR = rotvec_to_matrix(RC365_OSC_ROT_SCALE * drc) @ bR
        row[RC365_ACTION_EEF_POS[0]:RC365_ACTION_EEF_POS[1]] = dpc
        row[RC365_ACTION_EEF_ROT[0]:RC365_ACTION_EEF_ROT[1]] = drc
        if not np.isfinite(row).all():
            raise ValueError(f"live goal plan: row {k} is not finite: {row}")
        self.unclipped.append(np.concatenate([dp, dr]))
        self.commanded.append(row)
        self.k = k + 1
        return row

    def env_action(self, state16: np.ndarray) -> np.ndarray:
        """Row k in env / HDF5 order, clipped to the env's [-1, 1] bounds — what the bench's
        ``plan_batched`` does to every decoded row before ``env.step``."""
        return np.clip(lerobot_to_env_action(self.lerobot_row(state16)), -1.0, 1.0)


CLIP_TOL = 1e-3          # |unclipped δ| > 1 + CLIP_TOL counts as clipped: the data has commands saturated at
#                          exactly ±1, which the decode returns as 1 ± ~2e-6
SAT_TOL = 1e-6           # |commanded δ| >= 1 − SAT_TOL counts as saturated


class ArmCmdStats:
    """Mean |commanded arm δ| (controller units; env columns 0-5 = dx dy dz rx ry rz) over executed rows.

    ``add(cmd_env)`` takes ONE plan's executed env-order rows (row index k = position in the plan).
    ``armmode_k_ge_1``: the arm-mode rows with k ≥ 1; ``all`` is every executed row. ``frac_saturated``: rows with
    some commanded arm dim at ±1
    (the data has them: teleop saturation). ``frac_clipped``: rows whose unclipped arm δ exceeded ±1 by more
    than ``CLIP_TOL`` in some dim, i.e. the arm was further from the goal than one step can command (the
    live decode only; None when no unclipped values were given)."""

    def __init__(self) -> None:
        self.sum_all = np.zeros(6)
        self.n_all = 0
        self.sum_am = np.zeros(6)
        self.n_am = 0
        self.n_sat = 0
        self.n_clip = 0
        self.n_unclipped = 0

    def add(self, cmd_env: np.ndarray, unclipped: np.ndarray | None = None) -> None:
        c = np.asarray(cmd_env, np.float64).reshape(-1, 12)
        if not len(c):
            return
        arm = np.abs(c[:, _ENV_ARM])
        am = (c[:, _ENV_MODE] <= 0) & (np.arange(len(c)) >= 1)
        self.sum_all += arm.sum(0)
        self.n_all += len(c)
        self.sum_am += arm[am].sum(0)
        self.n_am += int(am.sum())
        self.n_sat += int((arm >= RC365_OSC_INPUT_MAX - SAT_TOL).any(-1).sum())
        if unclipped is not None:
            u = np.asarray(unclipped, np.float64).reshape(-1, 6)
            self.n_clip += int((np.abs(u) > RC365_OSC_INPUT_MAX + CLIP_TOL).any(-1).sum())
            self.n_unclipped += len(u)

    def merge(self, other: ArmCmdStats) -> None:
        self.sum_all += other.sum_all
        self.n_all += other.n_all
        self.sum_am += other.sum_am
        self.n_am += other.n_am
        self.n_sat += other.n_sat
        self.n_clip += other.n_clip
        self.n_unclipped += other.n_unclipped

    def summary(self) -> dict[str, Any]:
        def mean(s, n):
            return (s / n).round(4).tolist() if n else None

        return {"dims": ["dx", "dy", "dz", "rx", "ry", "rz"],
                "armmode_k_ge_1_rows": self.n_am, "armmode_k_ge_1_mean_abs": mean(self.sum_am, self.n_am),
                "all_rows": self.n_all, "all_mean_abs": mean(self.sum_all, self.n_all),
                "frac_saturated": (round(self.n_sat / self.n_all, 4) if self.n_all else None),
                "frac_clipped": (round(self.n_clip / self.n_unclipped, 4) if self.n_unclipped else None)}


__all__ = ["ArmCmdStats", "CLIP_TOL", "LiveGoalExecutor", "PLAN_KEYS", "STATE16_OBS_KEYS", "check_plan", "eef_pose16",
           "state16_from_obs"]
