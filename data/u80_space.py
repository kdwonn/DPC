"""u80 — dpc's unified 80-D action / proprio space for multi-dataset pretraining.

In one paragraph: OpenWAM's
slot prefix (arm A 0-9, hand A 10-33, arm B 34-43, hand B 44-67); in the tail
only the slots RoboCasa365 already writes are named (action 68-72 = base vx,
vy, ω_z, torso, control mode; state 68-76 = base position + base rot6d), the
rest is reserved. Arm blocks hold the source's EEF action in its robot base
frame — ``[Δxyz, rot6d(Exp(g·ω)), gripper aperture]`` — where ω is the
rotation vector of the relative rotation, ``g`` one isotropic gain per dataset
(``rot_target / q99(|ω|)``) and rot6d the first two COLUMNS of R with identity
normalization (OpenWAM's rule; keeps the SO(3) structure). The gripper is an
aperture: raw 1 = open / 0 = closed, emitted −1 = closed / +1 = open. The
absolute pose lives in the proprio, rebuilt from the raw state columns per
source. What kind of signal "Δ" is (realized next-state difference, commanded
setpoint, teleop rate, lookahead residual) is per source (``delta_kind``);
per-dataset normalization equalizes scale, not meaning.

Three adapter kinds:

* ``arm`` — every OXE source, DROID and MimicGen. Actions reuse GAM's audited
  eef7 math (``data.action_space.canonicalize_eef_action``) with per-source
  fixes measured against each source's own proprio (``action_fix``: nyu_franka's
  Euler-difference residual; ur5 / cable_routing's tool-frame actions rotated
  into the base frame — ur5's translation only, its rotation is masked) and masks where the data cannot support a dim (``mask``). The proprio is built from the raw
  state columns per source — GAM's 7-D proprio is wrong for several sources
  (joint angles under xyz/rpy labels, a split quaternion, a joint angle in the
  gripper slot, a rotvec in Euler slots, mixed gripper polarities) and is NOT
  reused. Cached compact: action [N, 7] = [Δxyz, ω, aperture], state [N, 10] =
  [xyz, rot6d(R), aperture]; both land in slots 0-9.
* ``openwam_robocasa`` — RoboCasa365: the raw 12-D LeRobot action / 16-D state
  rows go through ``data.openwam_space.OpenWAMSpace`` verbatim (its own
  min-max, slot map and conventions), as in OpenWAM.
* ``bimanual`` — RoboCOIN and AgiBot (one entry per repo / task, generated into ``data/specs/mixture_*.json``).
  Two arms, arm A = LEFT in slots 0-9 and arm B = RIGHT in 34-43; per hand
  ``hand_dof`` joint targets / positions (10… / 44…); AgiBot's base command in
  action 68 / 70 and its odometry speed / turn rate in state 77 / 79. The arm
  action is the REALIZED next-pose change ``(p_{t+1} − p_t, log(R_{t+1} R_tᵀ))``
  in the robot base frame (the last row of an episode is 0 and
  ``action_tail_invalid = 1``), gripper / hand actions the recorded command
  (or the next state). Stats are pooled per ``OxeSpec.stats_group``
  (``u80/groups/<group>.json``); masks are group liveness AND spec liveness.
  RoboCOIN's pose and gripper columns are located by their info.json feature
  names (``ctx["names"]``; position only for a column without names and of
  the exact width). An episode with a non-finite ARM pose value or an arm
  quaternion norm outside ``QUAT_NORM_RANGE`` raises ``InvalidPoseEpisode``
  (the stats script leaves it out of the cache and the stats). An unusable
  ODOMETRY pose (same rule) never does: the episode is kept with state
  77 / 79 = 0, like dead odometry, and ``ctx["odometry_still"]`` is set (the
  stats script records it as ``odometry_still_episodes``).

Chunk-relative arm actions: the caches
keep the per-step rows above. ``U80Encoder(action_frame="chunk")`` turns a window's span of
rows (base row t … t + max(action delta)) into arm actions relative to row t at sample time
(``chunk_actions``; per source ``U80Source.chunk_rule``: ``chain`` sums /
composes the per-step increments; ``offset`` re-anchors a target-minus-current action on the
state pose; ``chain_xyz`` chains the translation and masks the rotation in chunk mode (the
controller-rate sources); ``robocasa_goal`` rebuilds RoboCasa's OSC goal per row from the
control mode), normalizes the translation with the group's chunk stats (``u80/chunk/<group>.json``,
``load_u80_chunk_stats``) and emits the rotation as rot6d(R_j) without a gain. Aperture, hands,
base and RoboCasa's gripper / base / torso / mode stay per-step. ``action_frame="step"`` (the
default everywhere but ``configs/data/oxe_u80.yaml``) is the per-step path.

The legacy ``eef_delta7`` / ``joint_pos`` spaces are untouched by this module.
Numpy only (pickles into DataLoader workers).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from data import oxe_specs as _oxe_specs
from data.action_space import (
    _rel_rotvec,
    canonicalize_eef_action,
    canonicalize_state,
    euler_zxy_to_matrix,
    matrix_to_rotvec,
    raw_state,
    rotvec_to_matrix,
    rpy_to_matrix,
    summarize,
)
from data.oxe_specs import ALL_SPECS, OxeSpec, stats_group_of
from data.robocasa_action_layout import LEROBOT_ACTION_LAYOUT

logger = logging.getLogger(__name__)

U80_DIM = 80
U80_TRANSFORM_VERSION = "u80-v1"
CONSTANT_DIM_THRESHOLD = 1e-6
DELTA_KINDS = ("realized", "commanded", "rate", "lookahead", "native")
# How a window's arm actions are formed (U80Source.chunk_rule) and
# which frame the encoder emits (U80Encoder action_frame / data.action_frame). STATE_CHUNK_RULES
# read the cached state pose (the loader always passes the state span).
CHUNK_RULES = ("chain", "offset", "chain_xyz", "robocasa_goal")
STATE_CHUNK_RULES = ("offset", "robocasa_goal")
ACTION_FRAMES = ("step", "chunk")
CHUNK_STATS_SCHEMA_VERSION = 1

# --------------------------------------------------------------------------- #
# Slot table                                                                  #
# --------------------------------------------------------------------------- #

ARM_A = tuple(range(0, 10))          # Δxyz 0-2, rot6d 3-8, gripper aperture 9 (state: absolute pose)
HAND_A = tuple(range(10, 34))        # hand A joints, front-aligned per hand family (reserved)
ARM_B = tuple(range(34, 44))         # second arm (reserved: aloha, AgiBot)
HAND_B = tuple(range(44, 68))
# Tail: only what RoboCasa365 already writes is named (its meaning is fixed by the
# RoboCasa-OpenWAM checkpoints); everything else is reserved and assigned by the
# source that first needs it.
ACTION_TAIL = {68: "base_vx", 69: "base_vy", 70: "base_wz", 71: "torso", 72: "control_mode"}
STATE_TAIL = {68: "base_x", 69: "base_y", 70: "base_z", **{71 + i: f"base_rot6d_{i}" for i in range(6)}}
# Assigned by AgiBot (bimanual adapter): the
# odometry forward speed / turn rate (STATE_TAIL keeps only what RoboCasa365 writes).
BASE_STATE_NAMES = {77: "base_fwd_speed", 79: "base_turn_rate"}
ARM_NAMES = ("dx", "dy", "dz", "r6_0", "r6_1", "r6_2", "r6_3", "r6_4", "r6_5", "gripper")
STATE_ARM_NAMES = ("x", "y", "z", "r6_0", "r6_1", "r6_2", "r6_3", "r6_4", "r6_5", "gripper")
ACTION_COMPACT_NAMES = ("dx", "dy", "dz", "wx", "wy", "wz", "aperture")
VIEWS = ("primary", "wrist", "aux")


@dataclass(frozen=True)
class JointSlots:
    """An arm source's joints in u80: action slots = the commanded joints minus
    the measured joints at the window's row 0 (the ``offset`` rule on joints, chunk frame only), state slots = the
    measured joints, both quantile-normalized. The rows come from a joint side-car beside the source's u80 cache
    (``joint_sidecar_dir``): the cache, its fingerprint and the arm slots are untouched, and a loader / server reads
    the joints only when asked (``data.u80_joints``)."""

    name: str
    cmd: str                                             # LeRobot column of the commanded joints (absolute, rad)
    meas: str                                            # LeRobot column of the measured joints (absolute, rad)
    dof: int
    slot0: int

    @property
    def slots(self) -> tuple[int, ...]:
        return tuple(range(self.slot0, self.slot0 + self.dof))


# Hand A's tail: no hand writes it (the registry's widest hand is 12-dof = 10-21 / 44-55), and 26-32 also clears a
# 16-dof hand (10-25).
JOINT_SOURCES: dict[str, JointSlots] = {
    "droid": JointSlots("droid", "action.joint_position", "observation.state.joint_position", dof=7, slot0=26),
}
JOINT_STATS_SCHEMA_VERSION = 1


def slot_names(kind: str = "action") -> list[str]:
    """Human-readable name of every one of the 80 slots (logs, tests)."""
    names = [f"reserved_{i}" for i in range(U80_DIM)]
    arm = ARM_NAMES if kind == "action" else STATE_ARM_NAMES
    for blk, tag in ((ARM_A, "armA"), (ARM_B, "armB")):
        for i, s in enumerate(blk):
            names[s] = f"{tag}_{arm[i]}"
    for blk, tag in ((HAND_A, "handA"), (HAND_B, "handB")):
        for i, s in enumerate(blk):
            names[s] = f"{tag}_j{i}"
    for s, n in (ACTION_TAIL if kind == "action" else {**STATE_TAIL, **BASE_STATE_NAMES}).items():
        names[s] = n
    return names


# --------------------------------------------------------------------------- #
# Rotation helpers                                                            #
# --------------------------------------------------------------------------- #


def matrix_to_rot6d(R: np.ndarray) -> np.ndarray:
    """``[..., 3, 3]`` → ``[..., 6]`` = ``[R[:, 0], R[:, 1]]`` (OpenWAM's column convention)."""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1).astype(np.float32)


def rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    """Gram-Schmidt inverse of :func:`matrix_to_rot6d` (batched)."""
    r6 = np.asarray(r6, dtype=np.float64)
    a1, a2 = r6[..., 0:3], r6[..., 3:6]
    b1 = a1 / np.clip(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-12, None)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.clip(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-12, None)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    row0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1)
    row1 = np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1)
    row2 = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return np.stack([row0, row1, row2], -2)


def rotvec_to_rot6d(w: np.ndarray, gain: float = 1.0, cap: float | None = None) -> np.ndarray:
    """``rot6d(Exp(gain · w))`` with ``|gain · w|`` capped at ``cap`` rad (keeps Exp a bijection)."""
    v = np.asarray(w, np.float64) * float(gain)
    if cap is not None:
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        v = v * np.minimum(1.0, float(cap) / np.clip(n, 1e-12, None))
    return matrix_to_rot6d(rotvec_to_matrix(v))


def _rot_from(repr_: str, s: np.ndarray, start: int) -> np.ndarray:
    """Rotation matrices ``[T, 3, 3]`` from raw state columns ``s`` [T, S]."""
    if repr_ == "rpy_xyz":              # extrinsic XYZ Euler, R = Rz Ry Rx (scipy "xyz")
        return rpy_to_matrix(s[:, start:start + 3])
    if repr_ == "quat_xyzw":
        return quat_xyzw_to_matrix(s[:, start:start + 4])
    if repr_ == "rotvec":
        return rotvec_to_matrix(s[:, start:start + 3])
    if repr_ == "euler_zxy":            # GAM's ZXY (z, x, y) → Ry Rx Rz (dlr_edan)
        return euler_zxy_to_matrix(s[:, start:start + 3])
    if repr_ == "yaw":                  # a single angle about z
        th = s[:, start:start + 1]
        z = np.zeros_like(th)
        return rpy_to_matrix(np.concatenate([z, z, th], -1))
    if repr_ == "mat4_colmajor":        # 16 values of a column-major 4x4 transform (austin_buds O_T_EE)
        m = np.asarray(s[:, start:start + 16], np.float64).reshape(-1, 4, 4)
        return np.swapaxes(m, -1, -2)[:, :3, :3]
    raise ValueError(f"unknown rotation representation {repr_!r}")


# --------------------------------------------------------------------------- #
# Per-source adapters                                                          #
# --------------------------------------------------------------------------- #

# robosuite finger qpos pair → opening in [0, 1]: (offset, scale) with
# aperture = (q0 - q1 - offset) / scale. Panda fingers [0, 0.04] / [-0.04, 0]
# (q0 - q1 = width, open-high); Rethink (Sawyer) [-0.0115, 0.020833] /
# [-0.020833, 0.0115] with "-1 => open" driving q0 - q1 DOWN to -0.023
# (robosuite rethink_gripper.py:56 vs panda_gripper.py:56; MimicGen demo-0 rows).
ROBOSUITE_APERTURE = {"Panda": (0.0, 0.08), "Sawyer": (0.041666, -0.064666)}


@dataclass(frozen=True)
class U80Source:
    """How one dataset enters u80.

    ``state_pos``: indices of the EEF position in the concatenated raw state
    (``data.action_space.raw_state``), or None (masked). ``state_rot``:
    (representation, start index) or None. ``state_grip``: (index, sign) — the
    aperture is ``sign * s[:, index]`` before per-dataset quantile scaling (so
    only the polarity matters: −1 for closedness / closed flags);
    ``("robosuite_qpos", i)`` = the finger-qpos pair ``s[i], s[i+1]`` mapped to
    an opening in [0, 1] per robot (``ROBOSUITE_APERTURE``). ``action_fix``:
    a per-source correction of GAM's reading, each measured against the
    source's own proprio —
    ``("euler_diff", i, scale)``: ``a[i:i+3] · scale`` is an element-wise
    Euler DIFFERENCE, the rotation is ``R(e_t + Δe) R(e_t)ᵀ`` with e_t = GAM's
    state Euler; ``("rate",)``: ``a[3:6]`` is a twist rate used as the rotation
    vector; ``("tool_frame",)``: GAM's Δxyz and ω are in the end-effector frame
    and are rotated into the base frame by the state orientation R_t
    (``("tool_frame", "xyz")``: the translation only).
    ``mask``: action parts the data cannot support (``rotation``, ``gripper``).
    ``delta_kind``: realized | commanded | rate | lookahead | native.
    ``cams``: native camera key per u80 view (None = missing view).

    ``kind="bimanual"`` only (legacy entries keep the defaults, which never
    enter their fingerprint): ``reader`` = which raw columns hold the poses
    (``robocoin``: ``eef_sim_pose_state`` + ``gripper_open_scale_*`` or the
    named hand joints; ``agibot``: ``observation.states.end.*`` + effector +
    base). ``hand_dof``: joints per hand (0 = parallel gripper → live aperture
    slots; > 0 → hand slots live, aperture slots masked). ``has_base``: the
    AgiBot base dims exist (action vx / ω_z, state forward speed / turn rate).
    ``grip_action`` / ``hand_action``: ``command`` (the recorded command) or
    ``next_state`` (the recorded command for that part is a copy of the current
    state → use the next row's state; last row: its own). ``base_live``: the
    (vx, ω_z) command dims that move in this task (dead
    dims are written as 0). ``base_state_live``: False → state 77 / 79 are 0
    on every row (a still task: odometry drift never reaches the slot).
    ``base_dead_episodes``: episodes whose odometry is dead → state
    77 / 79 = 0. ``steps``: where the per-row step text comes from
    (``subtask`` | ``action_config`` | None; read by the cache builder).
    ``grip_polarity`` (RoboCOIN gripper only): ``open_high`` (the
    ``gripper_open_scale_*`` value is the aperture) or ``open_low`` (aperture =
    1 − value, state and command); an explicit, fingerprinted per-spec decision
    (the registry generator's override list), never inferred at read time.
    ``hand_sign`` (dex hands only): ``()`` keeps the recorded joint values; otherwise
    2·``hand_dof`` factors of ±1 (left hand's joints, then the right's) applied to
    state and command alike so that + closes the hand on every joint (Unitree's Dex3 hands are mirrored and close toward −1.7 rad on
    the left fingers and the right thumb). Fingerprinted only when set, so specs
    without it keep their fingerprints.

    ``chunk_rule``: how ``chunk_actions`` forms a window's arm
    actions relative to its row 0 — ``chain`` (sum / compose the per-step increments; every
    kind), ``offset`` (each row's action is target minus current pose: re-anchored on the state
    pose, so it needs a live state position, and a live state rotation when the rotation is
    live), ``chain_xyz`` (chain the translation; the rotation slots are masked in chunk mode
    only) or ``robocasa_goal`` (kind ``openwam_robocasa`` only: the OSC goal rebuilt per row
    from the control-mode column). Relabeled rows give the same result under chain and
    offset. Validated at construction. NOT in ``spec_fingerprint``: it changes no cached
    row, only the sample-time transform and the chunk stats (``u80/chunk/<group>.json``
    records it per member and ``load_u80_chunk_stats`` refuses a mismatch). The legacy
    entries follow the table above ``U80_SOURCES``; registry
    (bimanual, relabeled) entries are ``chain``.
    """

    name: str
    kind: str = "arm"                                    # arm | openwam_robocasa | bimanual
    delta_kind: str = "commanded"
    state_pos: tuple[int, ...] | None = None
    state_rot: tuple[str, int] | None = None
    state_grip: tuple[Any, int] | None = None
    cams: dict[str, str | None] = field(default_factory=dict)
    action_fix: tuple | None = None
    mask: tuple[str, ...] = ()
    notes: str = ""
    reader: str | None = None                            # bimanual: robocoin | agibot
    hand_dof: int = 0                                    # bimanual: joints per hand (0 = gripper)
    has_base: bool = False                               # bimanual: AgiBot mobile base
    grip_action: str = "command"                         # command | next_state
    hand_action: str = "command"                         # command | next_state
    base_live: tuple[bool, bool] = (False, False)        # (vx, ω_z) command dims that move
    base_state_live: bool = False                        # False → state 77 / 79 = 0 on every row
    base_dead_episodes: tuple[int, ...] = ()             # dead odometry → state 77 / 79 = 0
    steps: str | None = None                             # subtask | action_config | None
    grip_polarity: str = "open_high"                     # RoboCOIN gripper: open_high | open_low
    hand_sign: tuple[int, ...] = ()                      # dex: per joint ±1 (left h, right h); () = as recorded
    chunk_rule: str = "chain"                            # CHUNK_RULES (not fingerprinted)

    def __post_init__(self) -> None:
        if self.chunk_rule not in CHUNK_RULES:
            raise ValueError(f"u80 source {self.name!r}: chunk_rule={self.chunk_rule!r} not in {CHUNK_RULES}")
        if self.chunk_rule == "robocasa_goal" and self.kind != "openwam_robocasa":
            raise ValueError(f"u80 source {self.name!r}: chunk_rule='robocasa_goal' reads RoboCasa's control-mode "
                             f"column (kind 'openwam_robocasa'), not kind {self.kind!r}")

    @property
    def camera_keys(self) -> list[str]:
        return [k for k in (self.cams.get(v) for v in VIEWS) if k]


_I = "observation.images."
_XYZ = (0, 1, 2)


def _c(primary, wrist=None, aux=None):
    return {"primary": _I + primary if primary else None,
            "wrist": _I + wrist if wrist else None,
            "aux": _I + aux if aux else None}


def _u(name, kind_, pos=_XYZ, rot=None, grip=None, cams=None, **kw) -> U80Source:
    return U80Source(name=name, delta_kind=kind_, state_pos=pos, state_rot=rot, state_grip=grip,
                     cams=cams or {}, **kw)


# chunk_rule per legacy source. Not fingerprinted: it changes no cache and no
# per-step stats. "same units" below = the least-squares offset gain g_j (realized D_j ≈ g_j O_j)
# rises from about 1/L at j = 0 (L = the action's lead) toward 1 (0.88–1.01 at j = 31, corr ≥ 0.97); the
# controller-unit sources stay at 0.07–0.48 there.
#   offset: the cached per-step action is target minus the CURRENT state pose, in the state's frame and units
#     droid              droid_target subtracts the state's own cartesian_position (the columns of state_pos /
#                        state_rot), rotation R_target R_curᵀ: identical by construction
#     fractal20220817_data  raw world_vector / Euler rotation (base_rpy_open, no rescale) vs state s[0:3] / quat;
#                        base frame measured (axis cos 0.93), same units (offset g 0.35 → 0.94)
#     bc_z               lookahead residual: the target rotation is Exp(s_rotvec + a) on the state's own rotvec
#                        (axis_angle_residual), translation raw in metres (lead 8, gain 0.91)
#     mimicgen           OSC_POSE × 0.05 m / × 0.5 rad (mimicgen_osc); robosuite's OSC (achieved mode, osc.py
#                        compute_goal_pos / compute_goal_ori) adds δ to the ACHIEVED grip-site position and
#                        left-multiplies Exp(δ) on its orientation, world frame for a fixed base; state = the
#                        world-frame eef pose (body vs grip-site orientation: a constant right factor, cancels
#                        in G R_tᵀ)
#     furniture_bench_dataset  local Euler delta conjugated by the state rotation (Exp(ω) R_t = R_t·local), the
#                        same state quaternion; translation raw metres (lead 5, gain 0.86)
#     stanford_hydra_dataset  raw Δxyz (±0.025 m) / Euler (base frame, axis cos 0.94) vs state s[0:3] / rpy
#     berkeley_autolab_ur5  action_fix ("tool_frame", "xyz") rotates Δxyz into the state's base frame by the state
#                        quaternion (corr 0.99 / 0.99 / 0.99); rotation masked (offset needs no state rotation)
#     taco_play          taco_world ÷ 50 / ÷ 20 undoes CALVIN's rel_action scaling → metres / radians in the world
#                        frame of robot_obs (= the state); offset g 0.94 → 1.01, corr 1.00. Rotation: GAM reads CALVIN's Euler difference Δe as R(Δe), not as the residual
#                        R(e + Δe) R(e)ᵀ (which matches the realized rotation less well, axis cos 0.60 vs 0.64: the notes); if
#                        the residual is the truth, offset is off by about one step's rotation per chunk row
#                        (CALVIN clips Δe to ±0.05 rad per axis), an error that does not add up over the chunk
#     dlr_edan_shared_control  raw Δxyz / ZXY Euler vs state s[0:3] / euler_zxy; the rotation IS the realized step
#                        (axis cos 1.00, rot g 1 under both rules); translation metric (offset g 0.44 → 0.96,
#                        corr 0.99) but noisy (per-step corr 0.34: a shared-control command)
#   chain_xyz: controller-rate sources (offset would add controller units to metres); rotation masked in chunk
#     mode only: austin_buds_dataset, austin_sailor_dataset, fmb_dataset, jaco_play, kuka
#   robocasa_goal: robocasa365_* (chunk_actions: the HYBRID_MOBILE_BASE goal per row)
#   chain: everything else — realized / relabeled (bridge, nyu_franka_play_dataset, cmu_stretch, every registry
#     entry), language_table, berkeley_cable_routing, and the sources without a state pose (utaustin_mutex,
#     austin_sirius_dataset, berkeley_fanuc_manipulation, roboturk, nyu_door_opening_surprising_effectiveness)
U80_SOURCES: dict[str, U80Source] = {s.name: s for s in (
    _u("bridge", "realized", rot=("rpy_xyz", 3), grip=(7, +1), cams=_c("image_0", None, "image_1"),
       notes="action = reached next-state residual (exact); image_1 (GAM's wrist) is a second EXTERNAL "
             "camera, black on ~60 % of frames (= a missing view to the model) -> aux; image_3 (the real "
             "wrist) is ~9 % populated -> no wrist view"),
    _u("droid", "commanded", rot=("rpy_xyz", 3), grip=(6, -1),
       cams=_c("exterior_2_left", "wrist_left", "exterior_1_left"), chunk_rule="offset",
       notes="action = absolute commanded target - current (leads the realized motion: probe gain 0.13 at k=1); "
             "gripper_position = closedness"),
    _u("taco_play", "commanded", rot=("rpy_xyz", 3), grip=None, cams=_c("rgb_static", "rgb_gripper"),
       chunk_rule="offset",
       notes="CALVIN rel_actions_world (pos x50, orientation x20), GAM's reading kept: the Euler-difference "
             "residual agrees LESS with the realized rotation (probe axis cos 0.60 vs 0.64); state[6] is a joint "
             "angle, not a gripper"),
    _u("utaustin_mutex", "rate", pos=None, rot=None, grip=(7, +1), cams=_c("image", "wrist_image"),
       notes="OSC controller units; observation.state = 7 Franka joints + finger width: no EEF pose"),
    _u("stanford_hydra_dataset", "commanded", rot=("rpy_xyz", 3), grip=(7, +1), cams=_c("image", "wrist_image"),
       chunk_rule="offset"),
    _u("berkeley_autolab_ur5", "commanded", rot=("quat_xyzw", 3), grip=(7, -1), cams=_c("image", "hand_image"),
       action_fix=("tool_frame", "xyz"), mask=("rotation",), chunk_rule="offset",
       notes="translation is in the TOOL frame (probe: corr with R_t^T dp 0.99/0.99/0.99 vs base -0.05/-0.02/-0.97) "
             "-> rotated to the base frame; the rotation matches the realized one in neither frame (axis cos "
             "0.37 base / 0.29 tool over the above-median rotations): masked"),
    _u("austin_sailor_dataset", "rate", rot=("quat_xyzw", 3), grip=(7, +1), cams=_c("image", "wrist_image"),
       chunk_rule="chain_xyz", notes="SpaceMouse / OSC controller units (yaw only)"),
    _u("austin_sirius_dataset", "rate", pos=None, rot=None, grip=(7, +1), cams=_c("image", "wrist_image"),
       notes="OSC controller units; observation.state = 7 Franka joints + width (+ all-zero rows): no EEF pose"),
    _u("berkeley_fanuc_manipulation", "commanded", pos=None, rot=None, grip=(7, -1), cams=_c("image", "wrist_image"),
       notes="observation.state = 6 joints + pad + closed flag: no EEF pose; gripper action masked (GAM)"),
    _u("jaco_play", "rate", rot=None, grip=None, cams=_c("image", "image_wrist"), chunk_rule="chain_xyz",
       notes="velocity-like xyz command; state quaternion split around a zero pad (order unproven): masked"),
    _u("fmb_dataset", "rate", rot=("quat_xyzw", 3), grip=(7, -1),
       cams=_c("image_side_1", "image_wrist_1", "image_side_2"), chunk_rule="chain_xyz",
       notes="SpaceMouse twist (counts/350) through GAM's rpy->rotvec; reading it as a rate vector agrees "
             "equally with the realized rotation (probe axis cos 0.76 both), so GAM's reading is kept"),
    _u("kuka", "commanded", rot=None, grip=None, cams=_c("image"), chunk_rule="chain_xyz",
       notes="Stanford Kuka multimodal (GAM's 'kuka'), not QT-Opt; a6 is not a gripper (masked); state "
             "quaternion order unproven (orientation masked)"),
    _u("fractal20220817_data", "commanded", rot=("quat_xyzw", 3), grip=(7, -1), cams=_c("image"), chunk_rule="offset",
       notes="commanded deltas, 4-40x the realized motion; state gripper = closedness"),
    _u("berkeley_cable_routing", "rate", rot=("quat_xyzw", 3), grip=None,
       cams=_c("image", "wrist45_image", "top_image"), action_fix=("tool_frame",),
       notes="velocity command (/fps), non-metric, in the TOOL frame (probe: corr with R_t^T dp 0.70/0.70/0.62 "
             "vs base 0.36/-0.32/-0.62; base-frame yaw axis cos -1.00) -> rotated to the base frame"),
    _u("roboturk", "commanded", pos=None, rot=None, grip=None, cams=_c("front_rgb"), mask=("rotation",),
       notes="state is all zeros; rotation representation unknowable from the data (masked)"),
    _u("dlr_edan_shared_control", "commanded", rot=("euler_zxy", 3), grip=None, cams=_c("image"),
       mask=("gripper",), chunk_rule="offset",
       notes="action gripper = frame-by-frame copy of the state flag, polarity PLAUSIBLY inverted and "
             "not checkable against the state (masked)"),
    _u("austin_buds_dataset", "rate", pos=(20, 21, 22), rot=("mat4_colmajor", 8), grip=(7, +1),
       cams=_c("image", "wrist_image"), chunk_rule="chain_xyz",
       notes="OSC units; state = 7 joints, width, O_T_EE column-major 4x4 (pose from the matrix)"),
    _u("nyu_franka_play_dataset", "realized", pos=(7, 8, 9), rot=("rpy_xyz", 10), grip=None,
       cams=_c("image", None, "image_additional_view"), action_fix=("euler_diff", 10, 1.0),
       notes="action = exact next-state difference incl. an Euler DIFFERENCE -> residual (GAM's axis is wrong)"),
    _u("nyu_door_opening_surprising_effectiveness", "commanded", pos=None, rot=None, grip=None,
       cams=_c("image"), mask=("rotation",),
       notes="state is all zeros; rotation frame/representation undocumented (masked)"),
    _u("cmu_stretch", "realized", pos=(0, 1, 2), rot=None, grip=None, cams=_c("image"),
       notes="action = exact next-state delta (x, z); state[3] is constant within an episode (semantics "
             "unproven: masked)"),
    _u("furniture_bench_dataset", "commanded", rot=("quat_xyzw", 3), grip=(7, +1), cams=_c("image", "wrist_image"),
       chunk_rule="offset",
       notes="local-frame Euler delta conjugated to the base frame (GAM); magnitude probed"),
    _u("bc_z", "lookahead", rot=("rotvec", 3), grip=None, cams=_c("image"), chunk_rule="offset",
       notes="xyz + axis-angle lookahead residual (~10x per-step motion); state rotation is a rotvec; "
             "state gripper polarity unknown (masked)"),
    _u("language_table", "commanded", pos=(0, 1), rot=None, grip=None, cams=_c("rgb"),
       notes="planar board-frame command (xy)"),
    U80Source(name="mimicgen", delta_kind="commanded", state_pos=(0, 1, 2), state_rot=("quat_xyzw", 3),
              state_grip=("robosuite_qpos", 7), chunk_rule="offset",
              cams={"primary": "agentview_image", "wrist": "robot0_eye_in_hand_image", "aux": None},
              notes="OSC_POSE x0.05 / x0.5 (metric); eef pose in the robosuite WORLD frame; gripper opening per "
                    "robot (24 Panda + 2 Sawyer files, whose finger qpos runs the other way)"),
    *(U80Source(name=n, kind="openwam_robocasa", delta_kind="native", chunk_rule="robocasa_goal",
                cams={"primary": _I + "robot0_agentview_left", "wrist": _I + "robot0_eye_in_hand",
                      "aux": _I + "robot0_agentview_right"},
                notes="OpenWAMSpace verbatim (data/openwam_space.py): OSC controller units, min-max with the "
                      "checkpoint's stats, slots 0-9 + 68-72 (action) / 0-9 + 68-76 (state)")
      for n in ALL_SPECS if n.startswith("robocasa365")),
)}


# --------------------------------------------------------------------------- #
# Generated two-arm entries (data/specs/mixture_*.json via data.oxe_specs)    #
# --------------------------------------------------------------------------- #

BIMANUAL_READERS = ("robocoin", "agibot")
PART_ACTIONS = ("command", "next_state")             # grip_action / hand_action
GRIP_POLARITIES = ("open_high", "open_low")          # RoboCOIN gripper_open_scale_* reading
STEP_SOURCES = (None, "subtask", "action_config")
_TUPLE_FIELDS = ("state_pos", "state_rot", "state_grip", "action_fix", "mask", "base_live",
                 "base_dead_episodes", "hand_sign")


def _tuplify(v: Any) -> Any:
    return tuple(_tuplify(x) for x in v) if isinstance(v, (list, tuple)) else v


def check_bimanual(src: U80Source) -> None:
    """Raise on a ``bimanual`` entry the adapter cannot read (the registry is generated: fail loudly)."""
    bad = []
    if src.reader not in BIMANUAL_READERS:
        bad.append(f"reader={src.reader!r} not in {BIMANUAL_READERS}")
    if not isinstance(src.hand_dof, int) or not 0 <= src.hand_dof <= len(HAND_A):
        bad.append(f"hand_dof={src.hand_dof!r} not an int in [0, {len(HAND_A)}]")
    for f in ("grip_action", "hand_action"):
        if getattr(src, f) not in PART_ACTIONS:
            bad.append(f"{f}={getattr(src, f)!r} not in {PART_ACTIONS}")
    if len(src.base_live) != 2:
        bad.append(f"base_live={src.base_live!r} needs 2 flags (vx, wz)")
    if src.steps not in STEP_SOURCES:
        bad.append(f"steps={src.steps!r} not in {STEP_SOURCES}")
    if src.chunk_rule not in CHUNK_RULES:
        bad.append(f"chunk_rule={src.chunk_rule!r} not in {CHUNK_RULES}")
    if src.grip_polarity not in GRIP_POLARITIES:
        bad.append(f"grip_polarity={src.grip_polarity!r} not in {GRIP_POLARITIES}")
    elif src.grip_polarity != "open_high" and (src.reader != "robocoin" or src.hand_dof > 0):
        bad.append("grip_polarity applies to RoboCOIN grippers only (AgiBot's conventions are fixed by "
                   "its reader; hands have no aperture)")
    if src.hand_sign and (src.hand_dof == 0 or len(src.hand_sign) != 2 * src.hand_dof
                          or any(s not in (1, -1) for s in src.hand_sign)):
        bad.append(f"hand_sign={src.hand_sign!r} must be () or 2 * hand_dof factors of +1 / -1 (dex hands only)")
    if src.reader == "robocoin" and src.has_base:
        bad.append("RoboCOIN has no base columns (has_base must be False)")
    if src.reader == "agibot" and src.hand_dof == 0 and src.grip_action != "command":
        bad.append("AgiBot's gripper state is in mm (closing-high) and its command in [0, 1]: "
                   "grip_action must be 'command'")
    if not src.has_base and (any(src.base_live) or src.base_state_live or src.base_dead_episodes):
        bad.append("base flags set on a source without has_base")
    if bad:
        raise ValueError(f"u80 bimanual source {src.name!r}: " + "; ".join(bad))


def _registry_source(name: str, kw: Mapping[str, Any]) -> U80Source:
    """One registry ``u80`` block (U80Source kwargs from JSON) → U80Source.

    JSON lists become tuples (frozen dataclass, stable fingerprint);
    ``base_dead_episodes`` is sorted; a bimanual entry without ``delta_kind`` is
    ``realized``; without ``cams`` the views come from the OxeSpec (primary /
    wrist, no aux). Unknown keys raise (the registry is generated and checked in).
    """
    d = {k: (_tuplify(v) if k in _TUPLE_FIELDS and v is not None else v) for k, v in dict(kw).items()}
    d.setdefault("name", name)
    if d["name"] != name:
        raise ValueError(f"registry u80 entry {name!r} carries name={d['name']!r}")
    if "base_live" in d:
        d["base_live"] = tuple(bool(x) for x in d["base_live"])
    if "base_dead_episodes" in d:
        d["base_dead_episodes"] = tuple(sorted(int(e) for e in d["base_dead_episodes"]))
    if d.get("kind") == "bimanual":
        d.setdefault("delta_kind", "realized")
    if "cams" not in d:
        spec = ALL_SPECS.get(name)
        d["cams"] = {"primary": spec.primary_cam if spec else None,
                     "wrist": spec.wrist_cam if spec else None, "aux": None}
    try:
        src = U80Source(**d)
    except TypeError as e:
        raise TypeError(f"registry u80 entry {name!r}: {e}") from None
    if src.kind == "bimanual":
        check_bimanual(src)
    elif src.chunk_rule not in CHUNK_RULES:
        raise ValueError(f"registry u80 entry {name!r}: chunk_rule={src.chunk_rule!r} not in {CHUNK_RULES}")
    return src


def _merge_registry(table: Mapping[str, Mapping[str, Any]]) -> None:
    for name, kw in table.items():
        if name in U80_SOURCES:
            raise ValueError(f"registry u80 entry {name!r} shadows a built-in u80 source")
        U80_SOURCES[name] = _registry_source(name, kw)


# MIXTURE_U80 (name → U80Source kwargs) is loaded from data/specs/mixture_*.json by
# data.oxe_specs at import; an older oxe_specs without it leaves the table as above.
_merge_registry(getattr(_oxe_specs, "MIXTURE_U80", None) or {})
_merge_registry(getattr(_oxe_specs, "ROBOTWIN_U80", None) or {})     # RoboTwin 2.0 (not in the pretrain)


def u80_source(name: str) -> U80Source:
    if name not in U80_SOURCES:
        raise ValueError(f"{name!r} has no u80 adapter; known: {sorted(U80_SOURCES)}")
    return U80_SOURCES[name]


_ROW_SPEC_FIELDS = ("kind", "action_transform", "state_transform", "action_key", "state_keys",
                    "extra_columns", "action_mask")
_ROW_SRC_FIELDS = ("kind", "state_pos", "state_rot", "state_grip", "action_fix", "mask")
# Hashed for kind == "bimanual" ONLY (they decide its cached rows; the column keys are in
# _ROW_SPEC_FIELDS already). Every other kind hashes the fields above only, so its
# fingerprint (stats JSON, cache meta) does not depend on them.
_ROW_BIMANUAL_FIELDS = ("reader", "hand_dof", "has_base", "grip_action", "hand_action", "base_live",
                        "base_state_live", "base_dead_episodes", "steps", "grip_polarity")
# Bimanual fields hashed only when they differ from their default (a spec that
# leaves them unset keeps its fingerprint).
_ROW_BIMANUAL_OPTIONAL = {"hand_sign": ()}


def spec_fingerprint(spec: OxeSpec, src: U80Source) -> str:
    """Hash of exactly what decides a dataset's cached u80 rows (not weights, notes or cameras):
    the GAM transform fields the action reuses, the u80 adapter fields and the version."""
    d_spec, d_src = asdict(spec), asdict(src)
    src_fields = _ROW_SRC_FIELDS + (_ROW_BIMANUAL_FIELDS if src.kind == "bimanual" else ())
    if src.kind == "bimanual":
        src_fields += tuple(k for k, dflt in _ROW_BIMANUAL_OPTIONAL.items() if getattr(src, k) != dflt)
    blob = json.dumps({"v": U80_TRANSFORM_VERSION,
                       "spec": {k: d_spec[k] for k in _ROW_SPEC_FIELDS},
                       "u80": {k: d_src[k] for k in src_fields}}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Canonicalization (offline, in compute_oxe_action_stats.py)                   #
# --------------------------------------------------------------------------- #


def arm_action_live(spec: OxeSpec, src: U80Source | None = None) -> np.ndarray:
    """Compact arm-action live dims [7] = [Δxyz, ω, aperture] from GAM's eef7 mask + the u80 masks."""
    src = src or u80_source(spec.name)
    m = np.asarray(spec.action_mask, dtype=bool).copy()
    rot = bool(m[3:6].any()) and "rotation" not in src.mask
    grip = bool(m[6]) and "gripper" not in src.mask
    return np.concatenate([m[0:3], np.repeat(rot, 3), [grip]])


def arm_state_live(src: U80Source) -> np.ndarray:
    live = np.zeros(10, dtype=bool)
    if src.state_pos is not None:
        live[: len(src.state_pos)] = True
    if src.state_rot is not None:
        live[3:9] = True
    if src.state_grip is not None:
        live[9] = True
    return live


def _arm_action(cols: dict[str, np.ndarray], spec: OxeSpec, src: U80Source, fps: float) -> np.ndarray:
    """Compact arm action [T, 7] = [Δxyz, ω (rotvec of R_Δ), aperture], unnormalized; masked dims 0."""
    state7 = canonicalize_state(cols, spec)            # GAM's state: what GAM's action transforms expect
    eef7 = canonicalize_eef_action(cols, spec, state7, fps)
    n = eef7.shape[0]
    fix = src.action_fix
    xyz = eef7[:, 0:3]
    if fix is None:
        w = eef7[:, 3:6]
    elif fix[0] == "tool_frame":
        if src.state_rot is None:
            raise ValueError(f"{spec.name}: the tool_frame fix needs the state orientation")
        R = _rot_from(src.state_rot[0], raw_state(cols, spec).astype(np.float64)[:n], int(src.state_rot[1]))
        xyz = np.einsum("nij,nj->ni", R, np.asarray(eef7[:, 0:3], np.float64))
        w = eef7[:, 3:6] if fix[1:] == ("xyz",) else np.einsum("nij,nj->ni", R, np.asarray(eef7[:, 3:6], np.float64))
    elif fix[0] == "euler_diff":
        a = np.asarray(cols[spec.action_key], np.float64)[:n]
        start, scale = int(fix[1]), float(fix[2])
        cur = np.asarray(state7[:n, 3:6], np.float64)  # the raw state Euler (taco s[3:6], nyu s[10:13])
        w = _rel_rotvec(rpy_to_matrix(cur + scale * a[:, start:start + 3]), rpy_to_matrix(cur))
    elif fix[0] == "rate":
        w = np.asarray(cols[spec.action_key], np.float32)[:n, 3:6]
    else:
        raise ValueError(f"unknown u80 action fix {fix!r}")
    aperture = 1.0 - np.clip(eef7[:, 6:7], 0.0, 1.0)
    out = np.concatenate([np.asarray(xyz, np.float32), np.asarray(w, np.float32), aperture], -1).astype(np.float32)
    return np.where(arm_action_live(spec, src), out, 0.0).astype(np.float32)


def _arm_state(cols: dict[str, np.ndarray], spec: OxeSpec, src: U80Source, robot: str | None = None) -> np.ndarray:
    """Compact arm state [T, 10] = [xyz, rot6d(R), aperture] from the raw state columns."""
    s = raw_state(cols, spec).astype(np.float64)
    out = np.zeros((s.shape[0], 10), np.float32)
    if src.state_pos is not None:
        out[:, : len(src.state_pos)] = s[:, list(src.state_pos)]
    if src.state_rot is not None:
        out[:, 3:9] = matrix_to_rot6d(_rot_from(src.state_rot[0], s, int(src.state_rot[1])))
    if src.state_grip is not None:
        key, sign = src.state_grip
        if key == "robosuite_qpos":
            if robot not in ROBOSUITE_APERTURE:
                raise ValueError(f"{spec.name}: robosuite gripper aperture needs the robot name "
                                 f"({sorted(ROBOSUITE_APERTURE)}), got {robot!r}")
            off, scale = ROBOSUITE_APERTURE[robot]
            out[:, 9] = (s[:, sign] - s[:, sign + 1] - off) / scale
        else:
            out[:, 9] = float(sign) * s[:, int(key)]
    return out


# --------------------------------------------------------------------------- #
# bimanual: RoboCOIN + AgiBot                                                 #
# --------------------------------------------------------------------------- #

ARM_SLOT0 = (ARM_A[0], ARM_B[0])                     # arm A = LEFT 0-9, arm B = RIGHT 34-43
HAND_SLOT0 = (HAND_A[0], HAND_B[0])                  # hand A = LEFT 10…, hand B = RIGHT 44…
BASE_ACTION_SLOTS = (68, 70)                         # command vx, ω_z (ACTION_TAIL base_vx / base_wz)
BASE_STATE_SLOTS = (77, 79)                          # odometry forward speed, turn rate (BASE_STATE_NAMES)
ROT6D_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
ODOM_K = 5                                           # backward odometry difference (rows)
_HAND_JOINT = re.compile(r"^(left|right)_hand_joint_(\d+)_rad$")
# RoboCOIN eef_sim_pose_* / gripper_open_scale_* feature names (the rotation
# is spelled ``rot`` in some repos and ``ori`` in others; the gripper names are the same in _state / _action).
_RC_POSE_NAME = re.compile(r"^(left|right)_eef_(pos|rot|ori)_([xyz])$")
_RC_GRIP_NAME = re.compile(r"^(left|right)_gripper_open_scale$")
# A quaternion is normalized before use; one this far from unit length is a broken row (a zero quaternion
# would become the identity and fake a large rotation step). A broken ARM quaternion makes its episode invalid
# (InvalidPoseEpisode); a broken odometry quaternion only sets state 77 / 79 to the still value.
QUAT_NORM_RANGE = (0.5, 1.5)

# Raw columns per reader (OxeSpec.action_key / state_keys / extra_columns list them).
RC_POSE = "eef_sim_pose_state"                       # [12] left xyz, roll/pitch/yaw | right xyz, rpy (by name)
RC_GRIP_STATE = "gripper_open_scale_state"           # [2] left, right (by name); [0, 1], open high unless grip_polarity
RC_GRIP_ACTION = "gripper_open_scale_action"
RC_STATE, RC_ACTION = "observation.state", "action"  # hand joints located by name (info.json)
AG_END_POS = "observation.states.end.position"       # [2, 3] left, right (base frame)
AG_END_ORI = "observation.states.end.orientation"    # [2, 4] xyzw
AG_EFF_STATE = "observation.states.effector.position"  # griffin [2] mm, closing high | dex [12] joints
AG_EFF_ACTION = "actions.effector.position"          # griffin [2] in [0, 1], 1 = closed | dex [12] targets
AG_BASE_CMD = "actions.robot.velocity"               # [2] x_vel, yaw_vel
AG_ODOM_POS = "observation.states.robot.position"    # [3] (power-on frame)
AG_ODOM_ORI = "observation.states.robot.orientation"  # [4] xyzw


def bimanual_widths(src: U80Source) -> tuple[int, int]:
    """(action, state) compact widths of a bimanual source: 14 + 2h + 2b, 20 + 2h + 2b."""
    h, b = int(src.hand_dof), int(bool(src.has_base))
    return 14 + 2 * h + 2 * b, 20 + 2 * h + 2 * b


def _bimanual_cols(src: U80Source) -> dict[str, Any]:
    """Compact column indices and their u80 slots, per arm / hand side (A = left, B = right).

    action  [armA Δxyz 3, ω 3, aperture 1 | armB Δxyz 3, ω 3, aperture 1 | handA h | handB h | vx, ω_z]
    state   [armA xyz 3, rot6d 6, aperture 1 | armB … | handA h | handB h | fwd speed, turn rate]
    """
    h, nb = int(src.hand_dof), 2 if src.has_base else 0

    def r(lo: int, n: int) -> tuple[int, ...]:
        return tuple(range(lo, lo + n))

    return {
        "a_xyz": (r(0, 3), r(7, 3)), "a_w": (r(3, 3), r(10, 3)), "a_ap": (6, 13),
        "a_hand": (r(14, h), r(14 + h, h)), "a_base": r(14 + 2 * h, nb),
        "s_xyz": (r(0, 3), r(10, 3)), "s_r6": (r(3, 6), r(13, 6)), "s_ap": (9, 19),
        "s_hand": (r(20, h), r(20 + h, h)), "s_base": r(20 + 2 * h, nb),
        "xyz_slot": tuple(r(s, 3) for s in ARM_SLOT0), "r6_slot": tuple(r(s + 3, 6) for s in ARM_SLOT0),
        "ap_slot": tuple(s + 9 for s in ARM_SLOT0), "hand_slot": tuple(r(s, h) for s in HAND_SLOT0),
        "a_base_slot": BASE_ACTION_SLOTS[:nb], "s_base_slot": BASE_STATE_SLOTS[:nb],
    }


def _bimanual_dst(src: U80Source) -> tuple[list[int], list[int]]:
    """u80 slot per compact column (action, state). The three ω columns of an arm feed its six
    rot6d slots through Exp; ``action_dst`` lists the first three of them (``layout`` also gives
    ``action_rot6d_dst``), so every entry is a valid, non-negative slot."""
    c = _bimanual_cols(src)
    aw, sw = bimanual_widths(src)
    a_dst, s_dst = [0] * aw, [0] * sw
    for k in range(2):
        for cols_, slots in ((c["a_xyz"][k], c["xyz_slot"][k]), (c["a_w"][k], c["r6_slot"][k][:3]),
                             ((c["a_ap"][k],), (c["ap_slot"][k],)), (c["a_hand"][k], c["hand_slot"][k])):
            for i, j in zip(cols_, slots, strict=True):
                a_dst[i] = j
        for cols_, slots in ((c["s_xyz"][k] + c["s_r6"][k], c["xyz_slot"][k] + c["r6_slot"][k]),
                             ((c["s_ap"][k],), (c["ap_slot"][k],)), (c["s_hand"][k], c["hand_slot"][k])):
            for i, j in zip(cols_, slots, strict=True):
                s_dst[i] = j
    for i, j in zip(c["a_base"], c["a_base_slot"], strict=True):
        a_dst[i] = j
    for i, j in zip(c["s_base"], c["s_base_slot"], strict=True):
        s_dst[i] = j
    return a_dst, s_dst


def _bimanual_names(src: U80Source) -> tuple[list[str], list[str]]:
    h = int(src.hand_dof)
    an: list[str] = []
    sn: list[str] = []
    for tag in ("armA", "armB"):
        an += [f"{tag}_{n}" for n in ACTION_COMPACT_NAMES]
        sn += [f"{tag}_{n}" for n in (*STATE_ARM_NAMES[:9], "aperture")]
    for tag in ("handA", "handB"):
        an += [f"{tag}_j{i}" for i in range(h)]
        sn += [f"{tag}_j{i}" for i in range(h)]
    if src.has_base:
        an += ["base_vx", "base_wz"]
        sn += ["base_fwd_speed", "base_turn_rate"]
    return an, sn


def _bimanual_static_live(src: U80Source) -> tuple[np.ndarray, np.ndarray]:
    """Compact dims the adapter can fill at all (before any stats): apertures only without
    hands (h = 0), the base dims per ``base_live`` / ``base_state_live``."""
    c = _bimanual_cols(src)
    aw, sw = bimanual_widths(src)
    a, s = np.ones(aw, dtype=bool), np.ones(sw, dtype=bool)
    if src.hand_dof > 0:
        a[list(c["a_ap"])] = False
        s[list(c["s_ap"])] = False
    if src.has_base:
        a[list(c["a_base"])] = np.asarray(src.base_live, dtype=bool)
        s[list(c["s_base"])] = bool(src.base_state_live)
    return a, s


def feature_names(names: Any) -> list[str]:
    """info.json ``features[col]["names"]`` → flat list of str (a list, ``{"motors": [...]}`` or nested lists)."""
    if isinstance(names, Mapping):
        names = names.get("motors") or next(iter(names.values()), None)
    if isinstance(names, (list, tuple)) and names and isinstance(names[0], (list, tuple)):
        names = [x for sub in names for x in sub]
    return [str(x) for x in names] if isinstance(names, (list, tuple)) else []


def _flat_row(r: Any) -> np.ndarray:
    if isinstance(r, np.ndarray):
        if r.dtype != object:
            return r.astype(np.float64).reshape(-1)
        r = r.reshape(-1).tolist()
    if isinstance(r, (list, tuple)):
        parts = [_flat_row(e) for e in r]
        return np.concatenate(parts) if parts else np.zeros(0, np.float64)
    return np.asarray([r], np.float64).reshape(-1)


def flatten_column(x: Any, width: int | None = None, what: str = "column") -> np.ndarray:
    """One raw column of an episode → float64 ``[T, D]``.

    Takes a numeric ``[T, …]`` array (``[T, 2, 3]`` → ``[T, 6]``, row-major: arm 0 first) or
    the object arrays pandas makes of parquet list / list-of-list columns (each row a list,
    or an object array of per-arm arrays). A 1-D numeric input of ``T · width`` values is
    read row-major. Raises, naming ``what``, on ragged rows or a width other than ``width``.
    """
    try:
        a = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError):                       # nested object rows: flatten row by row
        seq = x.tolist() if isinstance(x, np.ndarray) and x.ndim == 0 else x
        rows = [_flat_row(r) for r in (seq if isinstance(seq, (list, tuple, np.ndarray)) else [seq])]
        lens = sorted({len(r) for r in rows})
        if len(lens) > 1:
            raise ValueError(f"{what}: ragged rows (values per row {lens})") from None
        a = np.stack(rows) if rows else np.zeros((0, width or 0), np.float64)
    else:
        if a.ndim == 0:
            raise ValueError(f"{what}: a scalar is not a column")
        if a.ndim == 1:
            a = a.reshape(-1, width) if width and width > 1 and a.size % width == 0 else a.reshape(-1, 1)
        else:                                             # explicit D: reshape(0, -1) is undefined
            a = a.reshape(a.shape[0], int(np.prod(a.shape[1:])))
    if width is not None and a.shape[1] != width:
        raise ValueError(f"{what}: expected {width} values per row, got {a.shape[1]}")
    return a


def _col(cols: Mapping[str, Any], spec: OxeSpec, key: str, width: int | None = None,
         rows: int | None = None) -> np.ndarray:
    if key not in cols:
        raise ValueError(f"{spec.name}: the bimanual reader needs column {key!r} "
                         f"(OxeSpec.raw_columns = {list(spec.raw_columns)})")
    a = flatten_column(cols[key], width, f"{spec.name}:{key}")
    if rows is not None and a.shape[0] != rows:
        raise ValueError(f"{spec.name}:{key}: {a.shape[0]} rows, the arm pose has {rows}")
    return a


def _next_rows(x: np.ndarray) -> np.ndarray:
    """Row t → row t + 1 (the last row keeps its own value)."""
    return np.concatenate([x[1:], x[-1:]], 0) if len(x) else x


def _ctx_names(ctx: Mapping[str, Any] | None, spec: OxeSpec, key: str) -> list[str]:
    names = ((ctx or {}).get("names") or {}).get(key)
    if names is None:
        raise ValueError(f"{spec.name}: RoboCOIN hand joints are located by name: ctx['names'][{key!r}] "
                         "(the info.json feature names of that column) is required")
    return feature_names(names)


def _hand_columns(names: list[str], h: int, what: str) -> tuple[list[int], list[int]]:
    """Indices of ``{left,right}_hand_joint_<k>_rad`` in ``names``, each side ordered by the integer k."""
    found: dict[str, list[tuple[int, int]]] = {"left": [], "right": []}
    for i, n in enumerate(names):
        m = _HAND_JOINT.match(n)
        if m:
            found[m.group(1)].append((int(m.group(2)), i))
    out = []
    for side in ("left", "right"):
        js = sorted(found[side])
        if len(js) != h or len({k for k, _ in js}) != h:
            raise ValueError(f"{what}: expected {h} distinct {side}_hand_joint_<k>_rad names, "
                             f"found {[names[i] for _, i in js]}")
        out.append([i for _, i in js])
    return out[0], out[1]


def _rc_pose_index(names: list[str], what: str) -> list[int]:
    """Indices in ``names`` of the 12 pose values in the reader's order: left xyz, left roll / pitch /
    yaw, right xyz, right rpy (``{side}_eef_pos_{x,y,z}``, ``{side}_eef_{rot|ori}_{x,y,z}``).
    Raises, naming ``what``, on a missing name, a name in more than one column, or one side
    spelling its rotation both ``rot`` and ``ori``."""
    hits: dict[tuple[str, str, str], list[int]] = {}
    spelled: dict[str, set[str]] = {"left": set(), "right": set()}
    for i, n in enumerate(names):
        m = _RC_POSE_NAME.match(n)
        if m:
            side, part, ax = m.groups()
            if part != "pos":
                spelled[side].add(part)
            hits.setdefault((side, "pos" if part == "pos" else "rot", ax), []).append(i)
    bad = [f"{side} rotation named both *_rot_* and *_ori_*" for side in ("left", "right") if len(spelled[side]) > 1]
    idx: list[int] = []
    for side in ("left", "right"):
        for part in ("pos", "rot"):
            for ax in "xyz":
                h = hits.get((side, part, ax), [])
                if len(h) == 1:
                    idx.append(h[0])
                else:
                    label = f"{side}_eef_{'pos' if part == 'pos' else '{rot|ori}'}_{ax}"
                    bad.append(f"{label} {'missing' if not h else f'in {len(h)} columns'}")
    if bad:
        raise ValueError(f"{what}: cannot locate the arm pose by name ({'; '.join(bad)}); "
                         f"info.json names {names}")
    return idx


def _rc_grip_index(names: list[str], what: str) -> list[int]:
    """Indices in ``names`` of ``left_gripper_open_scale`` and ``right_gripper_open_scale`` (that order)."""
    hits: dict[str, list[int]] = {"left": [], "right": []}
    for i, n in enumerate(names):
        m = _RC_GRIP_NAME.match(n)
        if m:
            hits[m.group(1)].append(i)
    bad = [f"{side}_gripper_open_scale {'missing' if not h else f'in {len(h)} columns'}"
           for side, h in hits.items() if len(h) != 1]
    if bad:
        raise ValueError(f"{what}: cannot locate the gripper by name ({'; '.join(bad)}); info.json names {names}")
    return [hits["left"][0], hits["right"][0]]


_RC_NAMED = {RC_POSE: (12, _rc_pose_index), RC_GRIP_STATE: (2, _rc_grip_index),
             RC_GRIP_ACTION: (2, _rc_grip_index)}
_positional_noted: set[tuple[str, str]] = set()


def robocoin_named_columns(src: U80Source) -> list[str]:
    """The RoboCOIN columns the reader locates by name (beyond the hand joints): the pose, and
    the gripper state (+ command when ``grip_action`` is ``command``) of a gripper repo."""
    if src.hand_dof > 0:
        return [RC_POSE]
    return [RC_POSE, RC_GRIP_STATE] + ([RC_GRIP_ACTION] if src.grip_action == "command" else [])


def robocoin_column_index(spec: OxeSpec, key: str, names: Any) -> list[int] | None:
    """Indices of what the RoboCOIN reader takes from raw column ``key``, in its order, located by the
    info.json feature ``names`` of that column; None when the column has no names (it is then read
    by position, which ``_rc_named`` allows only at the exact width: 12 pose / 2 gripper values).
    Raises a ValueError naming the spec on a missing or ambiguous name."""
    n = feature_names(names)
    if not n:
        return None
    return _RC_NAMED[key][1](n, f"{spec.name}:{key}")


def _rc_named(cols: Mapping[str, Any], spec: OxeSpec, ctx: Mapping[str, Any] | None, key: str,
              rows: int | None = None) -> np.ndarray:
    """RoboCOIN column ``key`` → ``[T, 12]`` pose / ``[T, 2]`` gripper in the reader's order, located by
    the names in ``ctx["names"][key]``; by position when that column has no names (exact width only,
    noted once per spec and column)."""
    width = _RC_NAMED[key][0]
    names = ((ctx or {}).get("names") or {}).get(key)
    idx = robocoin_column_index(spec, key, names)
    if idx is None:
        if (spec.name, key) not in _positional_noted:
            _positional_noted.add((spec.name, key))
            logger.info("%s:%s has no info.json feature names: read by position (width %d)", spec.name, key, width)
        return _col(cols, spec, key, width, rows)
    return _col(cols, spec, key, len(feature_names(names)), rows)[:, idx]


class InvalidPoseEpisode(ValueError):
    """An episode whose pose rows cannot be trusted: a non-finite pose value, or a quaternion whose
    norm is outside ``QUAT_NORM_RANGE``. Raised by the bimanual reader only; the stats script
    leaves such an episode out of the cache and the stats (``excluded_episodes.invalid_pose``)."""


def _check_pose(spec: OxeSpec, ctx: Mapping[str, Any] | None, what: str, values: np.ndarray,
                quats: tuple[np.ndarray, ...] = ()) -> None:
    """Raise ``InvalidPoseEpisode`` when a row of ``values`` [T, D] is not finite or a quaternion
    [T, 4] of ``quats`` has a norm outside ``QUAT_NORM_RANGE``."""
    msgs = []
    nf = ~np.isfinite(values).all(1)
    if nf.any():
        msgs.append(f"{int(nf.sum())} row(s) with a non-finite {what} value (first row {int(np.flatnonzero(nf)[0])})")
    lo, hi = QUAT_NORM_RANGE
    for k, q in enumerate(quats):
        n = np.linalg.norm(q, axis=-1)
        off = np.isfinite(n) & ((n < lo) | (n > hi))
        if off.any():
            msgs.append(f"{int(off.sum())} {what} quaternion(s) [{k}] with a norm outside [{lo}, {hi}] "
                        f"(first row {int(np.flatnonzero(off)[0])}, norm {float(n[off][0]):.3g})")
    if msgs:
        ep = (ctx or {}).get("episode_index")
        raise InvalidPoseEpisode(f"{spec.name} episode {ep}: " + "; ".join(msgs))


def odometry_rates(pos: np.ndarray, quat: np.ndarray, fps: float, k: int = ODOM_K) -> np.ndarray:
    """Base forward speed and turn rate ``[T, 2]`` from the odometry pose (backward difference).

    v_t = (R(yaw_t)ᵀ (p_t − p_{t−k}))_x · fps / k and ω_t = (yaw_t − yaw_{t−k}) · fps / k on the
    unwrapped yaw (extrinsic-XYZ yaw of the xyzw quaternion); rows t < k are 0 (rows ≤ t only).
    """
    pos = np.asarray(pos, np.float64)
    q = np.asarray(quat, np.float64)
    T = pos.shape[0]
    out = np.zeros((T, 2), np.float64)
    if T <= k:
        return out
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = np.unwrap(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
    d = pos[k:, :2] - pos[:-k, :2]
    cy, sy = np.cos(yaw[k:]), np.sin(yaw[k:])
    rate = float(fps) / k
    out[k:, 0] = (cy * d[:, 0] + sy * d[:, 1]) * rate
    out[k:, 1] = (yaw[k:] - yaw[:-k]) * rate
    return out


def _bimanual_base_state(cols: Mapping[str, Any], spec: OxeSpec, src: U80Source, fps: float,
                         ctx: Mapping[str, Any] | None, T: int) -> np.ndarray:
    """State 77 / 79 rows: odometry rates, or the still value 0 (still task, dead episode, or an
    unusable odometry pose, which sets ``ctx["odometry_still"]``)."""
    if not src.base_state_live:
        return np.zeros((T, 2), np.float64)
    if src.base_dead_episodes:
        ep = (ctx or {}).get("episode_index")
        if ep is None:
            raise ValueError(f"{spec.name}: base_dead_episodes is set, so ctx['episode_index'] is required")
        if int(ep) in src.base_dead_episodes:
            return np.zeros((T, 2), np.float64)
    pos = _col(cols, spec, AG_ODOM_POS, 3, T)
    quat = _col(cols, spec, AG_ODOM_ORI, 4, T)
    if not _odometry_valid(pos, quat):
        # An unusable odometry pose (non-finite, or a quaternion norm outside QUAT_NORM_RANGE) is
        # treated like dead odometry: the episode is kept and 77 / 79 take the still
        # value. Only the arm poses can make an episode invalid. The stats script records it.
        if isinstance(ctx, dict):
            ctx["odometry_still"] = True
        return np.zeros((T, 2), np.float64)
    return odometry_rates(pos, quat, fps)


def _odometry_valid(pos: np.ndarray, quat: np.ndarray) -> bool:
    """True when every odometry row is finite and every quaternion norm lies in ``QUAT_NORM_RANGE``."""
    if not (np.isfinite(pos).all() and np.isfinite(quat).all()):
        return False
    n = np.linalg.norm(np.asarray(quat, np.float64), axis=-1)
    lo, hi = QUAT_NORM_RANGE
    return bool(((n >= lo) & (n <= hi)).all())


def _bimanual_rows(cols: Mapping[str, Any], spec: OxeSpec, src: U80Source, fps: float,
                   ctx: Mapping[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
    """One episode → compact (action [T, 14+2h+2b], state [T, 20+2h+2b]) float32.

    Raises ``InvalidPoseEpisode`` on a non-finite arm pose value or an AgiBot arm quaternion norm
    outside ``QUAT_NORM_RANGE``; an unusable odometry pose only zeroes state 77 / 79
    (``_bimanual_base_state``). RoboCOIN's pose / gripper columns are found by name."""
    check_bimanual(src)
    if not float(fps) > 0:
        raise ValueError(f"{spec.name}: fps must be > 0, got {fps!r}")
    h = int(src.hand_dof)
    # Arm poses in the robot base frame, index 0 = left = arm A.
    if src.reader == "robocoin":
        pose = _rc_named(cols, spec, ctx, RC_POSE)        # left xyz, rpy | right xyz, rpy (by name)
        _check_pose(spec, ctx, "arm pose", pose)
        p = (pose[:, 0:3], pose[:, 6:9])
        R = (rpy_to_matrix(pose[:, 3:6]), rpy_to_matrix(pose[:, 9:12]))   # extrinsic XYZ (never diff raw angles)
    else:
        pos = _col(cols, spec, AG_END_POS, 6)
        ori = _col(cols, spec, AG_END_ORI, 8, pos.shape[0])
        _check_pose(spec, ctx, "arm pose", np.concatenate([pos, ori], 1), (ori[:, 0:4], ori[:, 4:8]))
        p = (pos[:, 0:3], pos[:, 3:6])
        R = (quat_xyzw_to_matrix(ori[:, 0:4]), quat_xyzw_to_matrix(ori[:, 4:8]))   # normalized inside
    T = p[0].shape[0]
    # Gripper apertures (h = 0, open high after grip_polarity) or hand joints (h > 0), per side: (state, action).
    if h == 0:
        if src.reader == "robocoin":                     # [0, 1]; open_low → aperture = 1 − value
            flip = src.grip_polarity == "open_low"
            gs = _rc_named(cols, spec, ctx, RC_GRIP_STATE, T)
            gs = 1.0 - gs if flip else gs
            if src.grip_action == "command":
                ga = _rc_named(cols, spec, ctx, RC_GRIP_ACTION, T)
                ga = 1.0 - ga if flip else ga
            else:
                ga = _next_rows(gs)
        else:                                             # mm closing-high / command 1 = closed
            gs = -_col(cols, spec, AG_EFF_STATE, 2, T)
            ga = 1.0 - _col(cols, spec, AG_EFF_ACTION, 2, T)
        part_s = (gs[:, 0:1], gs[:, 1:2])
        part_a = (ga[:, 0:1], ga[:, 1:2])
    else:
        if src.reader == "robocoin":
            sn = _ctx_names(ctx, spec, RC_STATE)
            st = _col(cols, spec, RC_STATE, len(sn), T)
            li, ri = _hand_columns(sn, h, f"{spec.name}:{RC_STATE}")
            part_s = (st[:, li], st[:, ri])
            if src.hand_action == "command":
                an = _ctx_names(ctx, spec, RC_ACTION)
                ac = _col(cols, spec, RC_ACTION, len(an), T)
                li, ri = _hand_columns(an, h, f"{spec.name}:{RC_ACTION}")
                part_a = (ac[:, li], ac[:, ri])
            else:
                part_a = (_next_rows(part_s[0]), _next_rows(part_s[1]))
        else:                                             # effector [2h]: 0..h-1 left, h..2h-1 right
            st = _col(cols, spec, AG_EFF_STATE, 2 * h, T)
            part_s = (st[:, :h], st[:, h:])
            if src.hand_action == "command":
                ac = _col(cols, spec, AG_EFF_ACTION, 2 * h, T)
                part_a = (ac[:, :h], ac[:, h:])
            else:
                part_a = (_next_rows(part_s[0]), _next_rows(part_s[1]))
        if src.hand_sign:                                 # per joint: + = closing (state and command alike)
            sg = (np.asarray(src.hand_sign[:h], np.float64), np.asarray(src.hand_sign[h:], np.float64))
            part_s = (part_s[0] * sg[0], part_s[1] * sg[1])
            part_a = (part_a[0] * sg[0], part_a[1] * sg[1])
    c = _bimanual_cols(src)
    aw, sw = bimanual_widths(src)
    act = np.zeros((T, aw), np.float64)
    sta = np.zeros((T, sw), np.float64)
    for k in range(2):
        if T > 1:                                         # realized next-pose change; last row stays 0
            act[:-1, list(c["a_xyz"][k])] = p[k][1:] - p[k][:-1]
            act[:-1, list(c["a_w"][k])] = _rel_rotvec(R[k][1:], R[k][:-1])
        sta[:, list(c["s_xyz"][k])] = p[k]
        sta[:, list(c["s_r6"][k])] = matrix_to_rot6d(R[k])
        if h == 0:
            act[:, [c["a_ap"][k]]] = part_a[k]
            sta[:, [c["s_ap"][k]]] = part_s[k]
        else:
            act[:, list(c["a_hand"][k])] = part_a[k]
            sta[:, list(c["s_hand"][k])] = part_s[k]
    if src.has_base:
        cmd = _col(cols, spec, AG_BASE_CMD, 2, T)
        act[:, list(c["a_base"])] = np.where(np.asarray(src.base_live, dtype=bool), cmd, 0.0)
        sta[:, list(c["s_base"])] = _bimanual_base_state(cols, spec, src, fps, ctx, T)
    return act.astype(np.float32), sta.astype(np.float32)


def canonicalize_u80(
    cols: dict[str, np.ndarray], spec: OxeSpec, fps: float, robot: str | None = None,
    ctx: Mapping[str, Any] | None = None, src: U80Source | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Raw columns of one episode → compact (action [T, Da], state [T, Ds]), unnormalized.

    ``arm``: action [T, 7] = [Δxyz, ω, aperture], state [T, 10] = [xyz, rot6d, aperture].
    ``openwam_robocasa``: the raw 12-D LeRobot action and 16-D state (OpenWAMSpace
    maps them at sample time). ``robot``: the robosuite robot of a MimicGen file
    (``env_args``), for its gripper opening. ``bimanual``: float32 [T, 14+2h+2b] /
    [T, 20+2h+2b] (``_bimanual_cols``), T = the episode's rows; ``ctx`` =
    ``{"names": {column: info.json feature names}, "episode_index": int}`` (names:
    RoboCOIN hands, pose and gripper columns, ``robocoin_column_index``; a pose / gripper
    column without names is read by position at its exact width; episode_index:
    ``base_dead_episodes``). Raises ``InvalidPoseEpisode`` on an unusable ARM pose row; an
    unusable odometry pose keeps the episode (state 77 / 79 = 0) and sets ``ctx["odometry_still"]``
    when ``ctx`` is a dict. ``src``: an explicit adapter entry (default: ``U80_SOURCES[spec.name]``).
    """
    src = src if src is not None else u80_source(spec.name)
    if src.kind == "bimanual":
        return _bimanual_rows(cols, spec, src, fps, ctx)
    if src.kind == "openwam_robocasa":
        a = np.asarray(cols[spec.action_key], np.float32)
        st = raw_state(cols, spec).astype(np.float32)
        if a.shape[-1] != 12 or st.shape[-1] != 16:
            raise ValueError(f"{spec.name}: expected 12-D action / 16-D state, got {a.shape} / {st.shape}")
        n = min(a.shape[0], st.shape[0])
        return a[:n], st[:n]
    act = _arm_action(cols, spec, src, fps)
    st = _arm_state(cols, spec, src, robot)
    n = min(act.shape[0], st.shape[0])
    return act[:n], st[:n]


def layout(spec: OxeSpec, src: U80Source | None = None) -> dict[str, Any]:
    """Static per-dataset layout recorded in the cache meta / stats JSON (JSON-serializable).

    ``bimanual``: ``action_dst`` / ``state_dst`` = the u80 slot of every compact column
    (an arm's three ω columns list the first three of its rot6d slots; all six are in
    ``action_rot6d_dst``), compact ``action_names`` / ``state_names``, the static
    ``action_live`` / ``state_live``, ``state_mode`` and ``action_tail_invalid = 1``
    (the last row of every episode has no next pose: its arm action is 0, never a target).
    """
    src = src if src is not None else u80_source(spec.name)
    base = {"adapter": src.kind, "delta_kind": src.delta_kind, "fingerprint": spec_fingerprint(spec, src)}
    if src.kind == "openwam_robocasa":
        return {**base, "action_width": 12, "state_width": 16}
    if src.kind == "bimanual":
        aw, sw = bimanual_widths(src)
        c = _bimanual_cols(src)
        a_dst, s_dst = _bimanual_dst(src)
        a_live, s_live = _bimanual_static_live(src)
        an, sn = _bimanual_names(src)
        mode = ["quantile"] * sw
        for i in c["s_r6"][0] + c["s_r6"][1]:
            mode[i] = "identity"
        return {
            **base, "delta_kind": "realized",              # the arm action is computed from the next pose
            "reader": src.reader, "hand_dof": int(src.hand_dof), "has_base": bool(src.has_base),
            "action_width": aw, "state_width": sw, "action_dst": a_dst, "state_dst": s_dst,
            "action_rot6d_dst": [list(x) for x in c["r6_slot"]],
            "action_names": an, "state_names": sn,
            "action_live": a_live.tolist(), "state_live": s_live.tolist(), "state_mode": mode,
            "action_tail_invalid": 1,
        }
    return {
        **base, "action_width": 7, "state_width": 10,
        "action_dst": {"xyz": [0, 1, 2], "rot6d": [3, 4, 5, 6, 7, 8], "aperture": 9},
        "state_dst": list(ARM_A),
        "action_live": arm_action_live(spec, src).tolist(), "state_live": arm_state_live(src).tolist(),
        "state_mode": ["quantile"] * 3 + ["identity"] * 6 + ["quantile"],
    }


def _rot_stats(w: np.ndarray, rot_probe_target: float, max_rows: int, seed: int) -> tuple[float, list[bool]]:
    """(q99 of |ω|, which of the 6 rot6d slots of Exp(g ω) move) over the FINITE rows of ``w`` [N, 3].

    Non-finite rows are dropped first, as ``summarize`` drops them from the other blocks: one NaN
    pose row would otherwise make q99 NaN and silently mask the rotation for the whole group
    (the encoder's ``q99 > thr`` is False for NaN). With every row finite (every legacy cache)
    the subsample draws and the result are unchanged."""
    w = np.asarray(w, np.float64)
    w = w[np.isfinite(w).all(-1)]
    if len(w) > max_rows:
        w = w[np.random.default_rng(seed).choice(len(w), max_rows, replace=False)]
    nrm = np.linalg.norm(w, axis=-1)
    q99 = float(np.percentile(nrm, 99)) if len(nrm) else 0.0
    if q99 > CONSTANT_DIM_THRESHOLD:
        r6 = rotvec_to_rot6d(w, rot_probe_target / q99, cap=2.5)
        return q99, ((r6.max(0) - r6.min(0)) > CONSTANT_DIM_THRESHOLD).tolist()
    return q99, [False] * 6


RowMask = Callable[[int], "np.ndarray | None"]


def summarize_live(x: np.ndarray, rows_of: RowMask) -> dict[str, list[float]]:
    """``summarize`` with a per-dim row selection: q01 / q99 / mean / std of dim d over the rows
    ``rows_of(d)`` (bool [N]; None = every row), min / max over EVERY row.

    The quantiles set the normalization scale, so they skip rows where the dim is 0 by
    construction (a base dim of a still task, odometry rows t < ODOM_K, a dim dead over a whole
    member); min / max stay the liveness range the encoder masks with, unchanged. A dim with no
    selected row falls back to every row. With no selection at all this IS ``summarize``."""
    x = np.asarray(x, np.float32)
    x = x[np.isfinite(x).all(-1)]
    if x.shape[0] == 0:
        raise ValueError("no finite rows")
    masks = [rows_of(d) for d in range(x.shape[1])]
    if all(m is None for m in masks):
        return summarize(x)
    out: dict[str, list[float]] = {k: [] for k in ("q01", "q99", "mean", "std", "min", "max")}
    for d, m in enumerate(masks):
        col = x[:, d]
        sel = col if m is None else col[np.asarray(m, bool)]
        if sel.shape[0] == 0:
            sel = col
        q01, q99 = np.percentile(sel, [1, 99])
        out["q01"].append(float(np.float32(q01)))
        out["q99"].append(float(np.float32(q99)))
        out["mean"].append(float(sel.mean()))
        out["std"].append(float(sel.std()))
        out["min"].append(float(col.min()))
        out["max"].append(float(col.max()))
    return out


def derive_stats(spec: OxeSpec, a: np.ndarray, s: np.ndarray, rot_probe_target: float = 0.5,
                 max_rows: int = 1_000_000, seed: int = 0, src: U80Source | None = None,
                 a_rows: RowMask | None = None, s_rows: RowMask | None = None) -> dict[str, Any]:
    """Per-dataset u80 statistics from compact rows (the stats rows: DROID's non-idle only).

    ``action`` / ``state``: q01 / q99 / mean / std / min / max per compact dim.
    ``rot_norm_q99``: q99 of |ω| over the live rows (the rotation gain is
    ``rot_target / rot_norm_q99``, chosen at load time). ``rot6d_varies``: which
    of the 6 rot6d slots move at all (yaw-only sources keep R20 = R21 = 0 →
    those slots are masked, not supervised as constants). ``bimanual``: both are
    per arm, ``[armA, armB]`` (a group's stats are this over the pooled member rows).
    ``a_rows`` / ``s_rows`` (bimanual group stats, pass 2): per compact dim, the rows
    where that dim is live (``summarize_live``); an arm's rotation stats use the rows
    where any of its ω dims is live. None = every row (pass 1, legacy)."""
    a = np.asarray(a)
    out: dict[str, Any] = {"action": summarize(a) if a_rows is None else summarize_live(a, a_rows),
                           "state": summarize(s) if s_rows is None else summarize_live(s, s_rows)}
    src = src if src is not None else u80_source(spec.name)
    if src.kind == "bimanual":
        c = _bimanual_cols(src)

        def arm_rows(k: int) -> np.ndarray:
            w = a[:, list(c["a_w"][k])]
            ms = [None if a_rows is None else a_rows(d) for d in c["a_w"][k]]
            if any(m is None for m in ms):
                return w
            keep = np.logical_or.reduce([np.asarray(m, bool) for m in ms])
            return w[keep] if keep.any() else w

        per_arm = [_rot_stats(arm_rows(k), rot_probe_target, max_rows, seed) for k in range(2)]
        out["rot_norm_q99"] = [q for q, _ in per_arm]
        out["rot6d_varies"] = [v for _, v in per_arm]
        return out
    if src.kind != "arm":
        return out
    out["rot_norm_q99"], out["rot6d_varies"] = _rot_stats(a[:, 3:6], rot_probe_target, max_rows, seed)
    return out


# --------------------------------------------------------------------------- #
# Chunk-relative arm actions                                                  #
# --------------------------------------------------------------------------- #

# RoboCasa365 (PandaOmron) OSC_POSE: one controller unit of the recorded eef action is
# 0.05 m / 0.5 rad: see robosuite controllers/config/robots/
# default_pandaomron.json (arms.right: OSC_POSE, input ±1, output_max [0.05]*3 + [0.5]*3,
# input_type delta, input_ref_frame base) and OpenWAM benchmarks/utils/action_conversion.py
# ("controller metadata declares output_max=[0.05]*3+[0.5]*3"). Controller.scale_action clips
# the input to ±1, then scales linearly; OSC.compute_goal_ori applies Exp(δ) on the LEFT of
# the current orientation, in the base frame (= the frame of the state's robot0_base_to_eef_*).
# The goal update mode switches PER ROW with the action's control mode: PandaOmron's composite
# controller is HYBRID_MOBILE_BASE, whose set_goal (robosuite 1.5.2 composite_controller.py
# 251-264) sets the arm's goal_update_mode = "desired" when control_mode > 0 (base mode: δ is
# added to the previous DESIRED goal) and "achieved" otherwise (arm mode: δ is added to the
# ACHIEVED pose, target − current, DROID-like). Neither chain nor offset is right on every row,
# so RoboCasa uses ``chunk_rule="robocasa_goal"`` (``chunk_actions``): per span row k the goal
# is Exp-composed δ_k on top of goal_{k−1} (control_mode_k > 0, LeRobot column 4) or the measured
# pose_k (otherwise), and action j = goal_{t+d_j} relative to pose_t. Frames (robosuite 1.5.2):
# the arm controller's origin is the site robot0_right_center at the Panda link0, which
# add_mobile_base mounts on the Omron "support" body with an identity transform, i.e. at the
# mobile base's "center" site that robot0_base_to_eef_pos / _quat are expressed in; the OSC
# reference is the gripper's grip_site, the same site robot0_base_to_eef_pos reads (the quat reads
# the hand BODY: a constant right factor, which cancels in G R_tᵀ). So the state eef pose is in
# the frame the δ's are applied in.
RC365_OSC_POS_SCALE = 0.05                           # m per controller unit
RC365_OSC_ROT_SCALE = 0.5                            # rad per controller unit
RC365_OSC_INPUT_MAX = 1.0                            # Controller.scale_action clips to ±input_max
RC365_ACTION_MODE = LEROBOT_ACTION_LAYOUT["control_mode"][0]           # 4 of the 12-D LeRobot action (> 0 = base mode)
RC365_ACTION_EEF_POS = LEROBOT_ACTION_LAYOUT["end_effector_position"]   # (5, 8) of the 12-D LeRobot action
RC365_ACTION_EEF_ROT = LEROBOT_ACTION_LAYOUT["end_effector_rotation"]   # (8, 11)
RC365_STATE_EEF_POS = (7, 10)                        # 16-D state robot0_base_to_eef_pos (openwam_space.STATE16_SLICES)
RC365_STATE_EEF_QUAT = (10, 14)                      # robot0_base_to_eef_quat, xyzw


@dataclass(frozen=True)
class _ChunkArm:
    """One arm block of a compact action row, as ``chunk_actions`` reads it.

    ``a_xyz`` / ``a_w``: compact action columns of the translation / rotation vector;
    ``xyz_live`` / ``rot_live``: the per-step liveness (a dead dim stays 0 in both rules);
    ``s_pos``: the compact state column of each xyz dim (None = no state position there);
    ``s_rot``: (``rot6d`` | ``quat_xyzw``, state columns) or None; ``pos_scale`` /
    ``rot_scale`` / ``in_clip``: per-step action units → physical (RoboCasa's OSC, else 1 / None);
    ``mode_col``: the action column whose value > 0 selects the "desired" goal update
    (RoboCasa's control mode; ``robocasa_goal`` only), else None.
    """

    a_xyz: tuple[int, ...]
    a_w: tuple[int, ...]
    xyz_live: tuple[bool, ...]
    rot_live: bool
    s_pos: tuple[int | None, ...]
    s_rot: tuple[str, tuple[int, ...]] | None
    pos_scale: float = 1.0
    rot_scale: float = 1.0
    in_clip: float | None = None
    mode_col: int | None = None


def _spec_src(spec_or_src: OxeSpec | U80Source, src: U80Source | None = None) -> tuple[OxeSpec | None, U80Source]:
    """(spec, adapter) from either. A U80Source alone finds its OxeSpec by name (None if unknown)."""
    if isinstance(spec_or_src, U80Source):
        return ALL_SPECS.get(spec_or_src.name), spec_or_src
    return spec_or_src, (src if src is not None else u80_source(spec_or_src.name))


def _r(lo_hi: tuple[int, int]) -> tuple[int, ...]:
    return tuple(range(int(lo_hi[0]), int(lo_hi[1])))


def _chunk_arms(spec: OxeSpec | None, src: U80Source) -> list[_ChunkArm]:
    """The arm blocks of ``src``'s compact action rows (arm: 1, bimanual: 2, RoboCasa: 1)."""
    if src.kind == "openwam_robocasa":
        return [_ChunkArm(a_xyz=_r(RC365_ACTION_EEF_POS), a_w=_r(RC365_ACTION_EEF_ROT), xyz_live=(True,) * 3,
                          rot_live=True, s_pos=_r(RC365_STATE_EEF_POS), s_rot=("quat_xyzw", _r(RC365_STATE_EEF_QUAT)),
                          pos_scale=RC365_OSC_POS_SCALE, rot_scale=RC365_OSC_ROT_SCALE, in_clip=RC365_OSC_INPUT_MAX,
                          mode_col=RC365_ACTION_MODE)]
    if src.kind == "bimanual":
        c = _bimanual_cols(src)
        a_live, _ = _bimanual_static_live(src)
        return [_ChunkArm(a_xyz=c["a_xyz"][k], a_w=c["a_w"][k],
                          xyz_live=tuple(bool(a_live[i]) for i in c["a_xyz"][k]),
                          rot_live=bool(a_live[list(c["a_w"][k])].any()),
                          s_pos=c["s_xyz"][k], s_rot=("rot6d", c["s_r6"][k])) for k in range(2)]
    if src.kind != "arm":
        raise ValueError(f"{src.name}: no chunk-relative actions for adapter kind {src.kind!r}")
    if spec is not None:
        live = arm_action_live(spec, src)
    else:                                                # a synthetic adapter without an OxeSpec: its own masks
        rot = "rotation" not in src.mask
        live = np.asarray([True] * 3 + [rot] * 3 + ["gripper" not in src.mask], bool)
    n_pos = 0 if src.state_pos is None else len(src.state_pos)
    return [_ChunkArm(a_xyz=(0, 1, 2), a_w=(3, 4, 5), xyz_live=tuple(bool(x) for x in live[0:3]),
                      rot_live=bool(live[3]), s_pos=tuple(k if k < n_pos else None for k in range(3)),
                      s_rot=None if src.state_rot is None else ("rot6d", tuple(range(3, 9))))]


def check_chunk_rule(spec_or_src: OxeSpec | U80Source, *, src: U80Source | None = None,
                     rule: str | None = None) -> None:
    """Raise unless ``rule`` (default: the source's ``chunk_rule``) can be applied to the source.

    ``offset`` / ``robocasa_goal`` (``STATE_CHUNK_RULES``) anchor on the state pose, so every
    live action xyz dim needs a live state position dim, and a live rotation needs a live state
    rotation (a masked rotation needs none). ``robocasa_goal`` also reads the control-mode
    column: kind ``openwam_robocasa`` only. ``chain`` / ``chain_xyz`` work for every source."""
    spec, src = _spec_src(spec_or_src, src)
    rule = src.chunk_rule if rule is None else rule
    if rule not in CHUNK_RULES:
        raise ValueError(f"{src.name}: chunk_rule={rule!r} not in {CHUNK_RULES}")
    if rule == "robocasa_goal" and src.kind != "openwam_robocasa":
        raise ValueError(f"{src.name}: chunk_rule='robocasa_goal' reads RoboCasa's control-mode column (kind "
                         f"'openwam_robocasa'), not kind {src.kind!r}")
    if rule not in STATE_CHUNK_RULES:
        return
    for k, arm in enumerate(_chunk_arms(spec, src)):
        what = f"{src.name}" + (f" arm {'AB'[k]}" if src.kind == "bimanual" else "")
        miss = [ax for ax, live, col in zip("xyz", arm.xyz_live, arm.s_pos, strict=True) if live and col is None]
        if miss:
            raise ValueError(f"{what}: chunk_rule={rule!r} needs a live state position for every live action "
                             f"xyz dim (none for {miss}); use chunk_rule='chain'")
        if arm.rot_live and arm.s_rot is None:
            raise ValueError(f"{what}: chunk_rule={rule!r} needs a live state rotation (the action rotation is "
                             "live); use chunk_rule='chain'")


def _window_deltas(deltas: Any, span: int) -> np.ndarray:
    """Action deltas as int64 [L], each a row of the span (0 = the base row t, the anchor)."""
    d = np.asarray(deltas)
    if d.ndim != 1 or d.size == 0 or not np.issubdtype(d.dtype, np.integer):
        raise ValueError(f"action deltas must be a non-empty 1-D integer array, got {d!r}")
    d = d.astype(np.int64)
    if int(d.min()) < 0 or int(d.max()) >= int(span):
        raise ValueError(f"action deltas {d.tolist()} outside the span rows 0 … {int(span) - 1} "
                         "(the span is base row t … t + max(action delta))")
    return d


def _state_rotation(arm: _ChunkArm, s: np.ndarray) -> np.ndarray:
    assert arm.s_rot is not None
    kind_, cols = arm.s_rot
    x = s[..., list(cols)]
    if kind_ == "rot6d":
        return rot6d_to_matrix(x)
    if kind_ == "quat_xyzw":
        return quat_xyzw_to_matrix(x)
    raise ValueError(f"unknown state rotation {kind_!r}")


def chunk_actions(spec_or_src: OxeSpec | U80Source, a_span: np.ndarray, s_span: np.ndarray | None,
                  deltas: np.ndarray, *, src: U80Source | None = None, rule: str | None = None,
                  joints: int | None = None) -> np.ndarray:
    """A window's chunk-relative compact action rows, unnormalized: ``[len(deltas), Da]`` float32.

    ``a_span`` / ``s_span``: the cached compact action / state rows of ONE contiguous span,
    row i = episode row t + i, where t is the window's base row (the anchor) and the span
    covers at least t … t + max(deltas); also ``[B, S, D]`` (a batch of spans, same deltas).
    ``deltas``: the action deltas (≥ 0; row j of the output is delta ``deltas[j]``).
    ``s_span`` may be None for ``chain`` / ``chain_xyz``. ``rule``: overrides ``src.chunk_rule``
    (tests).

    Per arm block, with per-step (Δp_i, ω_i), d = deltas[j], (p, R) the state pose:

    * ``chain``:     A_j = Σ_{i=0}^{d} Δp_i,      R_j = Exp(ω_d) ⋯ Exp(ω_0)
    * ``offset``:    A_j = (p_d − p_0) + Δp_d,    R_j = Exp(ω_d) R_d R_0ᵀ
    * ``chain_xyz``: A_j as ``chain``; the rotation columns are 0 (masked in chunk mode)
    * ``robocasa_goal`` (RoboCasa's HYBRID_MOBILE_BASE OSC goal, see the RC365 comment): per span
      row k the base is the previous goal (g_{k−1}, G_{k−1}) when the row's control mode
      (``mode_col``) is > 0 ("desired") and the measured pose (p_k, R_k) otherwise ("achieved");
      g_k = base + Δp_k, G_k = Exp(ω_k) · base. A_j = g_d − p_0, R_j = G_d R_0ᵀ. ASSUMPTION at the
      span's row 0: the goal before it is unknown, so row 0 is built on the measured pose p_0, R_0
      whatever its mode — exact when row 0 is an arm-mode row or the episode's first row (robosuite
      starts the goal at the achieved pose), off by the arm's tracking error at that row when a
      window starts inside a base-mode stretch. Every mode ≤ 0 gives ``offset``; every mode > 0
      after row 0 gives ``chain``.

    stored as (A_j, rotvec(R_j)) in the per-step columns, so the row keeps the per-step width
    and order; every other column (aperture, hands, base; RoboCasa's base / mode / gripper) is
    the per-step value at row d. Relabeled rows (Δp_i = p_{i+1} − p_i, Exp(ω_i) = R_{i+1} R_iᵀ)
    give A_j = p_{d+1} − p_0 and R_j = R_{d+1} R_0ᵀ under chain and offset. A dim that is dead per
    step (a masked rotation, a dead xyz dim) stays 0. RoboCasa: the eef columns are converted to
    physical units first (clip ±1, × 0.05 m / × 0.5 rad: ``RC365_OSC_*``), so its chunk rows hold
    metres / radians in columns 5-10 of the 12-D LeRobot order.

    ``joints`` (``JointSlots``; arm kind with the ``offset`` rule only): the spans carry ``joints`` more
    columns after the arm row, the commanded joints in the action span (columns 7 …) and the measured joints in
    the state span (columns 10 …), both absolute; output column 7 + i is q_cmd[t + d] − q_meas[t] (the offset
    rule on joints: the target at the row minus the joints at the anchor row 0). The arm columns are computed
    exactly as without it. None (default): no joint columns.
    """
    spec, src = _spec_src(spec_or_src, src)
    rule = src.chunk_rule if rule is None else rule
    check_chunk_rule(spec, src=src, rule=rule)
    if joints:
        if src.kind != "arm" or rule != "offset":
            raise ValueError(f"{src.name}: joint columns need an arm source with chunk_rule 'offset', not kind "
                             f"{src.kind!r} / rule {rule!r}")
        aw, sw = len(ACTION_COMPACT_NAMES) + int(joints), len(STATE_ARM_NAMES) + int(joints)
        if np.shape(a_span)[-1] != aw or s_span is None or np.shape(s_span)[-1] != sw:
            raise ValueError(f"{src.name}: with {int(joints)} joint columns the action / state spans must be "
                             f"{aw} / {sw} wide, got {np.shape(a_span)} / {None if s_span is None else np.shape(s_span)}")
    a = np.asarray(a_span, np.float64)
    if a.ndim < 2:
        raise ValueError(f"{src.name}: a_span must be [S, Da] (or [B, S, Da]), got {a.shape}")
    d = _window_deltas(deltas, a.shape[-2])
    s = None
    if rule in STATE_CHUNK_RULES:
        if s_span is None:
            raise ValueError(f"{src.name}: chunk_rule={rule!r} needs the state span")
        s = np.asarray(s_span, np.float64)
        if s.shape[:-1] != a.shape[:-1]:
            raise ValueError(f"{src.name}: state span {s.shape} and action span {a.shape} differ in rows")
    n = int(d.max()) + 1
    out = a[..., d, :].copy()
    head = a[..., :n, :]
    for arm in _chunk_arms(spec, src):
        xyz, w = head[..., list(arm.a_xyz)], head[..., list(arm.a_w)]
        if arm.in_clip is not None:
            xyz = np.clip(xyz, -arm.in_clip, arm.in_clip)
            w = np.clip(w, -arm.in_clip, arm.in_clip)
        xyz, w = xyz * arm.pos_scale, w * arm.rot_scale
        keep = None                                      # robocasa_goal: [..., n] True = build on the previous goal
        if rule == "robocasa_goal":
            assert arm.mode_col is not None
            keep = head[..., arm.mode_col] > 0
        if rule in ("chain", "chain_xyz"):
            A = np.cumsum(xyz, axis=-2)[..., d, :]
        else:
            assert s is not None
            p = np.zeros(s.shape[:-1] + (3,), np.float64)
            for k, col in enumerate(arm.s_pos):
                if col is not None:
                    p[..., k] = s[..., col]
            if rule == "offset":
                A = (p[..., d, :] - p[..., :1, :]) + xyz[..., d, :]
            else:
                assert keep is not None
                g = np.empty_like(xyz)                   # goal positions [..., n, 3]
                g[..., 0, :] = p[..., 0, :] + xyz[..., 0, :]   # row 0: on the measured pose (assumption)
                for i in range(1, n):
                    g[..., i, :] = np.where(keep[..., i, None], g[..., i - 1, :], p[..., i, :]) + xyz[..., i, :]
                A = g[..., d, :] - p[..., :1, :]
        out[..., list(arm.a_xyz)] = np.where(np.asarray(arm.xyz_live, bool), A, 0.0)
        if not arm.rot_live or rule == "chain_xyz":
            out[..., list(arm.a_w)] = 0.0
            continue
        E = rotvec_to_matrix(w)                          # [..., n, 3, 3] per-step increments
        if rule == "chain":
            cum = np.empty_like(E)
            acc = E[..., 0, :, :]
            cum[..., 0, :, :] = acc
            for i in range(1, n):                        # base-frame increments compose on the left
                acc = E[..., i, :, :] @ acc
                cum[..., i, :, :] = acc
            Rj = cum[..., d, :, :]
        elif rule == "offset":
            assert s is not None
            Rs = _state_rotation(arm, s[..., :n, :])
            Rj = E[..., d, :, :] @ Rs[..., d, :, :] @ np.swapaxes(Rs[..., :1, :, :], -1, -2)
        else:
            assert s is not None and keep is not None
            Rs = _state_rotation(arm, s[..., :n, :])
            G = np.empty_like(E)                         # goal orientations [..., n, 3, 3]
            G[..., 0, :, :] = E[..., 0, :, :] @ Rs[..., 0, :, :]
            for i in range(1, n):                        # Exp(δ) on the LEFT of the base (OSC.compute_goal_ori)
                G[..., i, :, :] = E[..., i, :, :] @ np.where(keep[..., i, None, None], G[..., i - 1, :, :],
                                                             Rs[..., i, :, :])
            Rj = G[..., d, :, :] @ np.swapaxes(Rs[..., :1, :, :], -1, -2)
        out[..., list(arm.a_w)] = matrix_to_rotvec(Rj)
    if joints:
        assert s is not None
        ja, js = len(ACTION_COMPACT_NAMES), len(STATE_ARM_NAMES)
        j = int(joints)
        out[..., ja:ja + j] = a[..., d, ja:ja + j] - s[..., :1, js:js + j]
    return out.astype(np.float32)


def robocasa_goal_steps(A: np.ndarray, R: np.ndarray, desired: np.ndarray, *,
                        live_pos: np.ndarray | None = None,
                        live_rot: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of ``chunk_actions``' ``robocasa_goal`` rule (serving): the per-row OSC deltas in
    controller units, UNCLIPPED, ``(δp [..., L, 3], δr [..., L, 3])`` float64, of a window whose rows
    are the contiguous deltas 0 … L − 1 (row 0 = the anchor, the window's base row t).

    ``A`` [..., L, 3] (metres) and ``R`` [..., L, 3, 3]: the goal sequence relative to the measured
    pose at row 0, A_k = g_k − p_0 and R_k = G_k R_0ᵀ (``chunk_actions``' rows, or the model's decoded
    ones). ``desired`` [..., L] bool: the row's control mode > 0 (HybridMobileBase's "desired" update).

    * open loop (``live_*`` None; all serving can compute at plan time): every row k ≥ 1 is built on
      the previous goal, δp_k = (A_k − A_{k−1}) / 0.05, δr_k = log(R_k R_{k−1}ᵀ) / 0.5; row 0 on the
      measured pose, δp_0 = A_0 / 0.05, δr_0 = log(R_0) / 0.5. The anchor pose cancels. Exact on
      "desired" rows and on "achieved" rows whose measured pose is the previous goal (p_k = g_{k−1},
      R_k = G_{k−1}); any other "achieved" row comes out as the goal's own per-step change instead of
      target − current, off by exactly (p_k − g_{k−1}) / 0.05 in translation (the controller's tracking
      lag at that row) and by the matching rotation.
    * live (``live_pos`` [..., L, 3], ``live_rot`` [..., L, 3, 3]: the measured eef pose before row k
      relative to row 0, p_k − p_0 and R_k R_0ᵀ, so row 0 is (0, I)): "achieved" rows are built on it,
      "desired" rows on the previous goal — the encoder's own rule, so with the recorded states this
      returns the recorded δ of every row (its ±1 clip aside). Needs the pose at every executed step.

    Row 0 is built on the measured pose whatever its mode in both: the encoder's row-0 assumption.
    """
    A = np.asarray(A, np.float64)
    R = np.asarray(R, np.float64)
    keep = np.asarray(desired, bool)
    if A.shape[-1] != 3 or R.shape[-2:] != (3, 3) or A.shape[:-1] != R.shape[:-2] or keep.shape != A.shape[:-1]:
        raise ValueError(f"robocasa_goal_steps: A {A.shape}, R {R.shape}, desired {keep.shape} do not match "
                         "([..., L, 3], [..., L, 3, 3], [..., L])")
    if (live_pos is None) != (live_rot is None):
        raise ValueError("robocasa_goal_steps: pass both live_pos and live_rot, or neither")
    bp = np.zeros_like(A)                                # base of row k: the previous goal; row 0: the anchor (0, I)
    bR = np.broadcast_to(np.eye(3), R.shape).copy()
    bp[..., 1:, :] = A[..., :-1, :]
    bR[..., 1:, :, :] = R[..., :-1, :, :]
    if live_pos is not None:
        lp = np.asarray(live_pos, np.float64)
        lR = np.asarray(live_rot, np.float64)
        if lp.shape != A.shape or lR.shape != R.shape:
            raise ValueError(f"robocasa_goal_steps: live pose {lp.shape} / {lR.shape} != {A.shape} / {R.shape}")
        ach = ~keep
        ach[..., 0] = True                               # row 0: the measured pose whatever its mode
        bp = np.where(ach[..., None], lp, bp)
        bR = np.where(ach[..., None, None], lR, bR)
    dp = (A - bp) / RC365_OSC_POS_SCALE
    dr = matrix_to_rotvec(R @ np.swapaxes(bR, -1, -2)).astype(np.float64) / RC365_OSC_ROT_SCALE
    return dp, dr


def derive_chunk_stats(spec_or_src: OxeSpec | U80Source, rows: np.ndarray, *, src: U80Source | None = None,
                       a_rows: RowMask | None = None, max_rows: int = 1_000_000, seed: int = 0) -> dict[str, Any]:
    """The ``action`` / ``rot6d_varies`` blocks of a chunk stats JSON from pooled chunk rows [N, Da]
    (``chunk_actions`` over sampled windows, every window position; non-finite rows are dropped).

    ``action``: ``summarize`` (``a_rows`` given: ``summarize_live``, per-dim live rows).
    ``rot6d_varies``: which of the 6 rot6d slots of rot6d(Exp(ω)) — NO gain, no cap — move,
    per arm: ``[6]`` for ``arm`` / ``openwam_robocasa``, ``[2, 6]`` for ``bimanual`` (as
    ``derive_stats``); a dead rotation is all False, and so is a ``chain_xyz`` member's (its chunk
    rows carry ω = 0, i.e. the identity). The encoder ANDs it with the per-step mask."""
    spec, src = _spec_src(spec_or_src, src)
    rows = np.asarray(rows, np.float32)
    out: dict[str, Any] = {"action": summarize(rows) if a_rows is None else summarize_live(rows, a_rows)}
    varies = []
    for arm in _chunk_arms(spec, src):
        w = np.asarray(rows[:, list(arm.a_w)], np.float64)
        w = w[np.isfinite(w).all(-1)]
        if len(w) > max_rows:
            w = w[np.random.default_rng(seed).choice(len(w), max_rows, replace=False)]
        if not arm.rot_live or len(w) == 0:
            varies.append([False] * 6)
            continue
        r6 = rotvec_to_rot6d(w)
        varies.append(((r6.max(0) - r6.min(0)) > CONSTANT_DIM_THRESHOLD).tolist())
    out["rot6d_varies"] = varies if src.kind == "bimanual" else varies[0]
    return out


# --------------------------------------------------------------------------- #
# Stats + encoder (sample time)                                                #
# --------------------------------------------------------------------------- #


def stats_path(stats_dir: str | Path, name: str) -> Path:
    return Path(stats_dir) / "u80" / f"{name}.json"


def group_stats_path(stats_dir: str | Path, group: str) -> Path:
    """Pooled stats of a stats group (pass 2 of compute_oxe_action_stats.py --group-stats)."""
    return Path(stats_dir) / "u80" / "groups" / f"{group}.json"


def _block_range(block: Mapping[str, Any]) -> list[float]:
    return (np.asarray(block["max"], np.float64) - np.asarray(block["min"], np.float64)).tolist()


def load_u80_stats(stats_dir: str | Path, spec: OxeSpec, src: U80Source | None = None, *,
                   keep_digest: str | None = None) -> dict[str, Any]:
    """The stats an encoder normalizes ``spec`` with.

    ``spec.stats_group`` None (every legacy spec): the per-spec JSON. Set: the
    group JSON (``group_stats_path``), which must list ``spec.name`` in ``members`` with the
    spec's current fingerprint, plus the per-spec JSON's liveness — ``spec_action_range`` /
    ``spec_state_range`` (max − min per compact dim) and ``spec_rot_norm_q99`` /
    ``spec_rot6d_varies`` — so a dim constant over the whole spec (a parked arm, a dead
    hand column) is masked even when the group moves it.

    ``keep_digest`` (``build_sources(keep_ranges=True)``: the spec's ``KeepRanges.read`` digest): the
    stats must have been built over these keep ranges (``--from-cache``): the per-spec JSON's
    ``keep_digest`` and, for a group, the group JSON's ``keep_digests[spec.name]`` must equal it; a JSON
    without one (built over every row) is refused, and so is a group JSON whose pool left members out
    (``members_no_keep``: their kept stats were not current). None (default): no check. On a keep
    stats dir every rebuild hint names ``--from-cache`` over the spec's stats group, never the legacy passes.
    """
    p = stats_path(stats_dir, spec.name)
    group = getattr(spec, "stats_group", None) or None     # as data.oxe_specs.stats_group_of: "" = no group
    if group is not None:
        return _load_group_stats(stats_dir, spec, group, layout(spec, src)["fingerprint"], keep_digest)
    if not p.is_file():
        raise FileNotFoundError(
            f"No u80 stats for {spec.name!r} at {p}. Run:\n  "
            + _stats_fix(stats_dir, spec, keep_digest,
                         f"uv run python scripts/compute_oxe_action_stats.py --action-space u80 "
                         f"--datasets {spec.name} --out-dir {Path(stats_dir)}")
        )
    d = json.loads(p.read_text())
    if d.get("transform_version") != U80_TRANSFORM_VERSION:
        raise ValueError(f"{p}: transform_version {d.get('transform_version')!r} != {U80_TRANSFORM_VERSION!r}")
    want = layout(spec, src)["fingerprint"]
    if d.get("fingerprint") != want:
        raise ValueError(f"{p}: fingerprint {d.get('fingerprint')!r} != {want!r} (spec or adapter changed); "
                         "recompute the u80 stats + cache")
    _check_keep_digest(p, d, spec.name, keep_digest, member=False, fix=_keep_fix(stats_dir, spec))
    return d


def _load_group_stats(stats_dir: str | Path, spec: OxeSpec, group: str, want: str,
                      keep_digest: str | None = None) -> dict[str, Any]:
    gp, p = group_stats_path(stats_dir, group), stats_path(stats_dir, spec.name)
    for path, what in ((gp, f"group {group!r} (pass 2: --group-stats)"), (p, f"{spec.name!r} (pass 1)")):
        if not path.is_file():
            raise FileNotFoundError(
                f"No u80 stats for {what} at {path}. Run:\n  "
                + _stats_fix(stats_dir, spec, keep_digest,
                             f"uv run python scripts/compute_oxe_action_stats.py --action-space u80 "
                             f"--datasets {spec.name} --out-dir {Path(stats_dir)}  (then --group-stats)"))
    g, d = json.loads(gp.read_text()), json.loads(p.read_text())
    for path, x in ((gp, g), (p, d)):
        if x.get("transform_version") != U80_TRANSFORM_VERSION:
            raise ValueError(f"{path}: transform_version {x.get('transform_version')!r} != "
                             f"{U80_TRANSFORM_VERSION!r}")
    if g.get("group", group) != group:
        raise ValueError(f"{gp}: group {g.get('group')!r} != {group!r}")
    members = g.get("members") or {}
    if spec.name not in members:
        raise ValueError(f"{gp}: {spec.name!r} is not a member of group {group!r} "
                         f"({len(members)} members); rerun --group-stats")
    if members[spec.name] != want:
        raise ValueError(f"{gp}: member {spec.name!r} has fingerprint {members[spec.name]!r} != {want!r} "
                         "(spec or adapter changed); rebuild its cache and rerun --group-stats")
    if d.get("fingerprint") != want:
        raise ValueError(f"{p}: fingerprint {d.get('fingerprint')!r} != {want!r} (spec or adapter changed); "
                         "recompute the u80 stats + cache")
    fix = _keep_fix(stats_dir, spec)
    _check_keep_digest(gp, g, spec.name, keep_digest, member=True, fix=fix)
    _check_keep_digest(p, d, spec.name, keep_digest, member=False, fix=fix)
    _check_members_no_keep(gp, g, keep_digest, fix)
    out = dict(g)
    out["spec_action_range"] = _block_range(d["action"])
    out["spec_state_range"] = _block_range(d["state"])
    out["spec_rot_norm_q99"] = d.get("rot_norm_q99")
    out["spec_rot6d_varies"] = d.get("rot6d_varies")
    return out


def chunk_stats_path(stats_dir: str | Path, group: str) -> Path:
    """Chunk-relative action stats of a stats group (``--chunk-stats``). ``group`` =
    ``stats_group_of(spec)``: a legacy spec is its own group."""
    return Path(stats_dir) / "u80" / "chunk" / f"{group}.json"


def load_u80_chunk_stats(stats_dir: str | Path, spec: OxeSpec, window: int,
                         src: U80Source | None = None, *, reach: int | None = None,
                         keep_digest: str | None = None, tail_pad_min_rows: int | None = None) -> dict[str, Any]:
    """The chunk stats ``U80Encoder(action_frame="chunk")`` normalizes ``spec`` with.

    Reads ``chunk_stats_path(stats_dir, stats_group_of(spec))`` and checks that it is the
    current schema / transform version, that ``window`` (= max action delta + 1 of the loader)
    matches the stats', that ``spec.name`` is a member with its current fingerprint, and that
    the rule the stats were built with (``rules[spec.name]``) is the source's ``chunk_rule``.
    ``reach`` (``build_sources`` always passes it): the loader's max delta over video / state /
    action, which bounds its valid window starts (t + reach ≤ length − 1); the stats must have
    sampled their windows under the same bound, compared as the stats pass applies it,
    max(reach, window − 1). None skips that check (tools without a loader window).
    ``keep_digest`` (keep_ranges on): ``keep_digests[spec.name]`` must equal it (windows drawn inside the
    spec's keep runs, ``--from-cache``) and ``members_no_keep`` must be empty; None (default): no check.
    ``tail_pad_min_rows`` (``data.tail_pad`` on: its m; ``build_sources`` passes it only then): the stats
    must have drawn their window starts under the same tail padding and kept only the real action rows
    (``tail_pad`` / ``tail_pad_min_rows`` of the JSON; absent = off); None (default) = a loader without
    tail padding, whose chunk stats must not be tail-padded either.
    Every failure names the command that rebuilds the file (no cache rebuild needed)."""
    src = src if src is not None else u80_source(spec.name)
    group = stats_group_of(spec)
    p = chunk_stats_path(stats_dir, group)
    cw = (f" --chunk-window {int(window)}" + ("" if reach is None else f" --chunk-reach {int(reach)}")
          + ("" if tail_pad_min_rows is None else f" --tail-pad --tail-pad-min-rows {int(tail_pad_min_rows)}"))
    fix = _stats_fix(stats_dir, spec, keep_digest,
                     f"rerun  uv run python scripts/compute_oxe_action_stats.py --action-space u80 "
                     f"--datasets {spec.name} --out-dir {Path(stats_dir)} --chunk-stats{cw}", keep_extra=cw)
    if not p.is_file():
        raise FileNotFoundError(f"No u80 chunk stats for {spec.name!r} (group {group!r}) at {p}; {fix}")
    d = json.loads(p.read_text())
    if d.get("schema_version") != CHUNK_STATS_SCHEMA_VERSION:
        raise ValueError(f"{p}: schema_version {d.get('schema_version')!r} != {CHUNK_STATS_SCHEMA_VERSION}; {fix}")
    if d.get("transform_version") != U80_TRANSFORM_VERSION:
        raise ValueError(f"{p}: transform_version {d.get('transform_version')!r} != {U80_TRANSFORM_VERSION!r}; "
                         f"{fix}")
    if d.get("group", group) != group:
        raise ValueError(f"{p}: group {d.get('group')!r} != {group!r}; {fix}")
    if d.get("window") is None or int(d["window"]) != int(window):
        raise ValueError(f"{p}: chunk window {d.get('window')!r} != the loader's {int(window)} "
                         f"(max action delta + 1); {fix}")
    if reach is not None:
        span = int(window) - 1
        if d.get("reach") is None or max(int(d["reach"]), span) != max(int(reach), span):
            raise ValueError(f"{p}: chunk stats sampled window starts for reach {d.get('reach')!r}, the loader's reach "
                             f"is {int(reach)} (its max delta over video / state / action; valid starts t + reach "
                             f"<= length - 1), so the stats describe other windows than the loader draws; {fix}")
    pad_on, got_m = bool(d.get("tail_pad", False)), d.get("tail_pad_min_rows")    # absent: built without padding
    if pad_on != (tail_pad_min_rows is not None) or (
            pad_on and (got_m is None or int(got_m) != int(tail_pad_min_rows))):
        mine = "off" if tail_pad_min_rows is None else f"on with tail_pad_min_rows {int(tail_pad_min_rows)}"
        raise ValueError(f"{p}: chunk stats built with tail_pad {d.get('tail_pad')!r} / tail_pad_min_rows {got_m!r}, "
                         f"the loader's data.tail_pad is {mine}: other window starts and other real action rows; {fix}")
    members = d.get("members") or {}
    want = layout(spec, src)["fingerprint"]
    if spec.name not in members:
        raise ValueError(f"{p}: {spec.name!r} is not a member of group {group!r} ({len(members)} members); {fix}")
    if members[spec.name] != want:
        raise ValueError(f"{p}: member {spec.name!r} has fingerprint {members[spec.name]!r} != {want!r} "
                         f"(spec or adapter changed; rebuild its cache first if its rows changed); {fix}")
    rule = (d.get("rules") or {}).get(spec.name)
    if rule != src.chunk_rule:
        raise ValueError(f"{p}: chunk stats of {spec.name!r} were built with chunk_rule {rule!r}, the source now "
                         f"has {src.chunk_rule!r}; {fix}")
    _check_keep_digest(p, d, spec.name, keep_digest, member=True, fix=fix)
    _check_members_no_keep(p, d, keep_digest, fix)
    return d


def joint_stats_path(stats_dir: str | Path, name: str) -> Path:
    """Joint stats of a ``JOINT_SOURCES`` source: ``state`` (absolute measured joints) + ``chunk.action``
    (commanded minus measured-at-row-0 over the source's chunk-stats windows)."""
    return Path(stats_dir) / "u80" / "joint" / f"{name}.json"


def joint_sidecar_dir(stats_dir: str | Path, name: str) -> Path:
    """The joint side-car of a ``JOINT_SOURCES`` source: ``q_cmd.npy`` / ``q_meas.npy`` [N, dof] float32, row r =
    row r of its u80 cache, + ``meta.json`` (the cache it is aligned with)."""
    return Path(stats_dir) / "joint" / name


def load_u80_joint_stats(stats_dir: str | Path, spec: OxeSpec, window: int, *, reach: int | None = None,
                         keep_digest: str | None = None, tail_pad_min_rows: int | None = None) -> dict[str, Any]:
    """The joint stats ``U80Encoder(joint_stats=...)`` normalizes ``spec``'s joint slots with.

    Checks, as ``load_u80_chunk_stats`` does for the arm slots: schema / kind / transform version, the source's
    ``JointSlots`` (columns, dof), the u80 cache fingerprint the side-car was cut from (``parent_fingerprint`` =
    the spec's current one), the chunk window / reach / tail padding of the windows, the keep digest (when keep
    ranges are on) and the side-car's meta.json (its sha256 is recorded: a side-car rebuilt after the stats is
    refused)."""
    js = JOINT_SOURCES.get(spec.name)
    if js is None:
        raise ValueError(f"{spec.name}: no joint slots (JOINT_SOURCES: {sorted(JOINT_SOURCES)})")
    p = joint_stats_path(stats_dir, spec.name)
    fix = f"rebuild the joint side-car and its stats in {Path(stats_dir)}"
    if not p.is_file():
        raise FileNotFoundError(f"No u80 joint stats for {spec.name!r} at {p}; {fix}")
    d = json.loads(p.read_text())
    if d.get("schema_version") != JOINT_STATS_SCHEMA_VERSION or d.get("kind") != "u80_joint":
        raise ValueError(f"{p}: schema_version {d.get('schema_version')!r} / kind {d.get('kind')!r} != "
                         f"{JOINT_STATS_SCHEMA_VERSION} / 'u80_joint'; {fix}")
    if d.get("transform_version") != U80_TRANSFORM_VERSION:
        raise ValueError(f"{p}: transform_version {d.get('transform_version')!r} != {U80_TRANSFORM_VERSION!r}; {fix}")
    if d.get("dataset") != spec.name or int(d.get("dof", -1)) != js.dof or d.get("columns") != {"cmd": js.cmd,
                                                                                                   "meas": js.meas}:
        raise ValueError(f"{p}: dataset {d.get('dataset')!r} / dof {d.get('dof')!r} / columns {d.get('columns')!r} "
                         f"!= {spec.name!r} / {js.dof} / {js.cmd!r}, {js.meas!r}; {fix}")
    want = layout(spec)["fingerprint"]
    if d.get("parent_fingerprint") != want:
        raise ValueError(f"{p}: cut from the u80 cache with fingerprint {d.get('parent_fingerprint')!r}, the spec's is "
                         f"{want!r}; {fix}")
    for blk in (d["state"], d["chunk"]["action"]):
        if any(len(blk[k]) != js.dof for k in ("q01", "q99", "min", "max")):
            raise ValueError(f"{p}: a stats block is not {js.dof} wide; {fix}")
    c = d["chunk"]
    if int(c.get("window", -1)) != int(window):
        raise ValueError(f"{p}: joint chunk window {c.get('window')!r} != the loader's {int(window)}; {fix}")
    if reach is not None:
        span = int(window) - 1
        if c.get("reach") is None or max(int(c["reach"]), span) != max(int(reach), span):
            raise ValueError(f"{p}: joint windows sampled for reach {c.get('reach')!r}, the loader's is {int(reach)}; "
                             f"{fix}")
    pad_on, got_m = bool(c.get("tail_pad", False)), c.get("tail_pad_min_rows")
    if pad_on != (tail_pad_min_rows is not None) or (
            pad_on and (got_m is None or int(got_m) != int(tail_pad_min_rows))):
        raise ValueError(f"{p}: joint windows built with tail_pad {c.get('tail_pad')!r} / m {got_m!r}, the loader's "
                         f"tail_pad_min_rows is {tail_pad_min_rows!r}; {fix}")
    if keep_digest is not None and d.get("keep_digest") != keep_digest:
        raise ValueError(f"{p}: keep digest {str(d.get('keep_digest'))[:16]}… != {keep_digest[:16]}… of the current "
                         f"keep files; {fix}")
    meta_p = joint_sidecar_dir(stats_dir, spec.name) / "meta.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"{spec.name}: no joint side-car at {meta_p.parent}; {fix}")
    got = hashlib.sha256(meta_p.read_bytes()).hexdigest()
    if got != (d.get("sidecar") or {}).get("meta_sha256"):
        raise ValueError(f"{p}: built on another side-car (meta.json sha256 {got[:16]}… != "
                         f"{str((d.get('sidecar') or {}).get('meta_sha256'))[:16]}…); {fix}")
    return d


# --------------------------------------------------------------------------- #
# Keep ranges (scripts/data_prep/keep_ranges.py)                              #
# --------------------------------------------------------------------------- #

# <stats_dir>/keep/<spec>.json = {"<episode_index>": [[start, end], ...]} (end exclusive, rows of the
# episode; every kept episode listed, dropped / excluded ones absent: the loader's non-idle-range
# format) + <stats_dir>/keep/_header.json (the rule, and per spec the fingerprint / rows / created of
# the cache the ranges were computed on, ``spec_caches``). ``data.keep_ranges: true`` reads them in
# place of each spec's ``nonidle_ranges`` (build_sources), and the stats built over the kept rows
# (scripts/compute_oxe_action_stats.py --from-cache) record each spec's ``keep_digest``.
KEEP_SUBDIR = "keep"
KEEP_HEADER = "_header.json"


class KeepRangesMissing(FileNotFoundError):
    """A spec's keep file is absent (``build_sources``: an error under ``strict_sources``, else no keep filter)."""


def keep_dir_of(stats_dir: str | Path) -> Path:
    return Path(stats_dir) / KEEP_SUBDIR


def keep_path(keep_dir: str | Path, name: str) -> Path:
    return Path(keep_dir) / f"{name}.json"


def is_keep_stats_dir(stats_dir: str | Path) -> bool:
    """True for a versioned stats dir built over keep ranges (``<stats_dir>/keep/_header.json`` exists):
    its u80 stats come from ``--from-cache`` only, never from the legacy passes."""
    return (keep_dir_of(stats_dir) / KEEP_HEADER).is_file()


def cache_build_dir(stats_dir: str | Path) -> Path:
    """The dir whose ``canonical/`` a cache build (legacy pass 1, ``--out-dir``) must write: ``stats_dir`` itself,
    or for a versioned stats dir whose ``canonical`` is a symlink the dir the link points into; a keep stats dir without the link: the build dir its keep header names (``stats_dir``)."""
    c = Path(stats_dir) / "canonical"
    if c.is_symlink():
        return c.resolve().parent
    if is_keep_stats_dir(stats_dir):
        try:
            hdr = json.loads((keep_dir_of(stats_dir) / KEEP_HEADER).read_text()).get("stats_dir")
        except (OSError, ValueError):
            hdr = None
        if hdr:
            return Path(hdr)
    return Path(stats_dir)


def cache_rebuild_hint(stats_dir: str | Path, action_space: str, name: str) -> str:
    """The command that (re)builds the canonical cache of ``name`` for a loader reading ``stats_dir``: the legacy
    pass 1 into ``cache_build_dir(stats_dir)``; for a versioned keep stats dir also the follow-ups (the keep pass,
    then ``--from-cache``), since a rebuilt cache makes its keep ranges stale."""
    build = cache_build_dir(stats_dir)
    cmd = (f"uv run python scripts/compute_oxe_action_stats.py --action-space {action_space} --datasets {name} "
           f"--out-dir {build}")
    if build != Path(stats_dir) or is_keep_stats_dir(stats_dir):
        cmd += (f"  (the build dir: {Path(stats_dir)} only shares its caches), then rerun "
                f"scripts/data_prep/keep_ranges.py for the rebuilt cache and the --from-cache stats into "
                f"{Path(stats_dir)}")
    return cmd


def keep_digest(header_bytes: bytes, file_bytes: bytes) -> str:
    """The keep digest of one spec: sha256(header bytes + b"\\0" + keep-file bytes), hex. It changes whenever
    the header (any rerun of the keep pass rewrites it) or the spec's own keep file changes."""
    h = hashlib.sha256(header_bytes)
    h.update(b"\0")
    h.update(file_bytes)
    return h.hexdigest()


def parse_keep_ranges(raw: Mapping[str, Any]) -> dict[int, list[tuple[int, int]]]:
    """``{"<ep>": [[s, e], ...]}`` → ``{ep: [(s, e), ...]}``, empty runs dropped, an episode without a run left
    out: exactly how ``data.lerobot_mixture.load_filters`` parses non-idle ranges."""
    out: dict[int, list[tuple[int, int]]] = {}
    for ep, rr in raw.items():
        parsed = [(int(s), int(e)) for s, e in rr if int(e) > int(s)]
        if parsed:
            out[int(ep)] = parsed
    return out


class KeepRanges:
    """The keep files of one keep dir: the header read once (``status`` must start with "done"), each spec's
    ranges + digest on demand (``read``), and the stale check against the cache they index (``check``)."""

    def __init__(self, keep_dir: str | Path):
        self.dir = Path(keep_dir)
        p = self.dir / KEEP_HEADER
        if not p.is_file():
            raise FileNotFoundError(f"No keep-range header at {p}: keep_ranges needs <stats_dir>/{KEEP_SUBDIR}/ "
                                    "(scripts/data_prep/keep_ranges.py writes it)")
        self.header_bytes = p.read_bytes()
        self.header: dict[str, Any] = json.loads(self.header_bytes)
        status = str(self.header.get("status", ""))
        if not status.startswith("done"):
            raise ValueError(f"{p}: status {status!r}: the keep-range pass did not finish; rerun it")
        if not isinstance(self.header.get("spec_caches"), Mapping):
            raise ValueError(f"{p}: no spec_caches (the cache each spec's ranges were computed on)")
        self.header_sha256 = hashlib.sha256(self.header_bytes).hexdigest()

    def path(self, name: str) -> Path:
        return keep_path(self.dir, name)

    def read(self, name: str) -> tuple[dict[int, list[tuple[int, int]]], str]:
        """(ranges, keep digest) of ``name``; ``KeepRangesMissing`` when its file is absent."""
        p = self.path(name)
        if not p.is_file():
            raise KeepRangesMissing(f"{name}: no keep file at {p}")
        raw = p.read_bytes()
        return parse_keep_ranges(json.loads(raw)), keep_digest(self.header_bytes, raw)

    def digest(self, name: str) -> str:
        p = self.path(name)
        if not p.is_file():
            raise KeepRangesMissing(f"{name}: no keep file at {p}")
        return keep_digest(self.header_bytes, p.read_bytes())

    def check(self, name: str, meta: Mapping[str, Any], ranges: Mapping[int, Any] | None = None,
              episode_index: np.ndarray | None = None, length: np.ndarray | None = None) -> None:
        """Refuse keep ranges computed on another cache than ``meta`` (the cache's meta.json) describes: the
        header's ``spec_caches[name]`` must exist and match its fingerprint, and its ``rows`` / ``created``
        where both sides record them. With ``ranges`` + the cache's ``episode_index`` / ``length``: every listed
        episode must be in the cache and every run inside it (0 ≤ s, e ≤ length)."""
        fix = (f"the keep ranges in {self.dir} were computed on another {name} cache; rerun "
               "scripts/data_prep/keep_ranges.py (and the --from-cache stats) for the current caches")
        ent = (self.header.get("spec_caches") or {}).get(name)
        if ent is None:
            raise ValueError(f"{name}: {self.dir / KEEP_HEADER} lists no cache for it (spec_caches); {fix}")
        if ent.get("fingerprint") != meta.get("fingerprint"):
            raise ValueError(f"{name}: keep header fingerprint {ent.get('fingerprint')!r} != the cache's "
                             f"{meta.get('fingerprint')!r}; {fix}")
        for k_hdr, k_meta in (("rows", "n_rows"), ("created", "created")):
            a, b = ent.get(k_hdr), meta.get(k_meta)
            if a is not None and b is not None and a != b:
                raise ValueError(f"{name}: keep header {k_hdr} {a!r} != the cache's {k_meta} {b!r}; {fix}")
        if ranges is None or episode_index is None or length is None:
            return
        pos = {int(e): i for i, e in enumerate(np.asarray(episode_index).tolist())}
        ln = np.asarray(length, np.int64)
        for ep, rr in ranges.items():
            i = pos.get(int(ep))
            if i is None:
                raise ValueError(f"{name}: keep episode {ep} is not in the cache; {fix}")
            for s, e in rr:
                if int(s) < 0 or int(e) > int(ln[i]):
                    raise ValueError(f"{name}: keep run [{s}, {e}) of episode {ep} leaves its {int(ln[i])} rows; {fix}")


def _check_keep_digest(path: Path, d: Mapping[str, Any], name: str, want: str | None, *, member: bool,
                       fix: str) -> None:
    """``want`` None: no check (keep_ranges off). Else the JSON's digest of ``name`` (``keep_digests[name]`` of
    a group / chunk JSON, ``keep_digest`` of a per-spec JSON) must equal it; a JSON without one was built over
    every row and is refused too."""
    if want is None:
        return
    got = (d.get("keep_digests") or {}).get(name) if member else d.get("keep_digest")
    if got is None:
        raise ValueError(f"{path}: no keep digest for {name!r} (built over every row, not the keep ranges) but "
                         f"keep_ranges is on; {fix}")
    if got != want:
        raise ValueError(f"{path}: keep digest of {name!r} {str(got)[:16]}… != {want[:16]}… of the current keep "
                         f"files (the keep ranges changed since these stats); {fix}")


def _keep_fix(stats_dir: str | Path, spec: OxeSpec, extra: str = "") -> str:
    """The command that rebuilds the stats over the keep ranges of ``spec``: ``--from-cache`` over its WHOLE stats
    group (``select_specs`` takes the group id; a group / chunk JSON pools every member, and a member whose per-spec
    JSON is not current is left out of the pool, so one member rebuilt alone would be pooled alone), into the keep
    stats dir itself; never the legacy passes, which would replace the kept JSONs and write the caches through
    ``canonical``. ``extra``: further flags (the chunk window / reach)."""
    group = stats_group_of(spec)
    return (f"rerun  uv run python scripts/compute_oxe_action_stats.py --action-space u80 --from-cache "
            f"--out-dir {Path(stats_dir)} --datasets {group}{extra}  (the whole stats group {group!r}; every member needs "
            f"its keep file in {keep_dir_of(stats_dir)}; after a rerun of the keep pass every digest moved: rerun "
            "over every dataset the dir was built with)")


def _stats_fix(stats_dir: str | Path, spec: OxeSpec, keep_digest: str | None, legacy: str,
               keep_extra: str = "") -> str:
    """``legacy`` (the plain rebuild command) for a plain stats dir; ``_keep_fix`` when keep ranges are on
    (``keep_digest``) or ``stats_dir`` is a keep stats dir (``is_keep_stats_dir``: also with keep_ranges off, or a
    spec loaded without a keep file), where the legacy command would overwrite the kept stats."""
    if keep_digest is not None or is_keep_stats_dir(stats_dir):
        return _keep_fix(stats_dir, spec, keep_extra)
    return legacy


def _check_members_no_keep(path: Path, d: Mapping[str, Any], want: str | None, fix: str) -> None:
    """``want`` None: no check. Else a group / chunk JSON that left members out of its pool because their keep
    ranges or kept per-spec stats were not current (``members_no_keep``, ``--from-cache`` passes 2 / 3) is refused:
    it is not the pool a full rebuild gives (e.g. one member rebuilt alone after a rerun of the keep pass)."""
    if want is None:
        return
    left = list(d.get("members_no_keep") or ())
    if left:
        raise ValueError(f"{path}: pooled without {len(left)} member(s) whose keep ranges / kept stats were not "
                         f"current ({left[:5]}{' ...' if len(left) > 5 else ''}), but keep_ranges is on; {fix}")


def _quantile_params(block: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(offset, scale) with ``y = 2 (x − offset) / scale − 1``; scale 0 = constant dim."""
    q01 = np.asarray(block["q01"], np.float64)
    q99 = np.asarray(block["q99"], np.float64)
    lo = np.asarray(block["min"], np.float64)
    hi = np.asarray(block["max"], np.float64)
    scale = q99 - q01
    off = q01.copy()
    narrow = np.abs(scale) < CONSTANT_DIM_THRESHOLD
    # q01 == q99 but the dim does move (rare non-zero values, e.g. fanuc drot): fall back to min/max
    wide = narrow & ((hi - lo) >= CONSTANT_DIM_THRESHOLD)
    scale = np.where(wide, hi - lo, scale)
    off = np.where(wide, lo, off)
    scale = np.where(np.abs(scale) < CONSTANT_DIM_THRESHOLD, 0.0, scale)
    return off.astype(np.float32), scale.astype(np.float32)


class U80Encoder:
    """Compact canonical rows of one dataset → normalized 80-D vectors + masks.

    ``arm`` action: Δxyz quantile ``clip(2 (x − q01)/(q99 − q01) − 1, ±clip)``
    → slots 0-2; rotation ``rot6d(Exp(g · ω))`` with ``g = rot_target /
    q99(|ω|)``, ``|g ω|`` capped at ``rot_cap`` rad, identity-normalized →
    slots 3-8 (slots that never move for the source are masked); aperture
    ``2 a − 1`` → slot 9. ``arm`` state: xyz + gripper quantile, rot6d identity.
    A live dim that is constant in the dataset is masked. Absent / masked
    slots are exactly 0. ``openwam_robocasa``: OpenWAMSpace (its own min-max).

    ``bimanual`` (stats = the group's, from ``load_u80_stats``): the same rules per
    arm with one rotation gain per arm (``rot_norm_q99[0]`` A, ``[1]`` B); hand
    joints (absolute positions / targets), the base command and the odometry
    rates quantile in both action and state. A slot is live iff the adapter
    fills it (no apertures with hands, ``base_live`` / ``base_state_live``) AND
    it moves in the group AND it moves in the spec (``spec_*_range`` /
    ``spec_rot6d_varies``; without them the stats' own ranges).

    ``action_frame``: ``step`` (default) = the per-step rows as
    above. ``chunk`` (needs ``chunk_stats`` from ``load_u80_chunk_stats``, on top of the step
    stats / ``openwam_stats``) = ``action_window``: the window's arm actions relative to its
    row 0 (``chunk_actions`` with the source's ``chunk_rule``; an ``offset`` source without a
    state pose raises here), translation quantile-normalized with the CHUNK stats (q01 / q99,
    clip ±clip), rotation rot6d(R_j) identity-normalized with no gain; aperture, hands, base and
    RoboCasa's gripper / base / torso / mode exactly as the step path encodes the per-step row
    at each delta. ``action_mask80`` is the active frame's mask: in chunk mode the step mask
    with the arm rot6d slots ANDed with the chunk ``rot6d_varies`` (and cleared for a
    ``chain_xyz`` source) and the xyz slots with a non-zero chunk scale. ``action()`` /
    ``action_inverse()`` stay the per-step path in both frames. Decoding chunk actions is wired
    for RoboCasa (``robocasa_goal``) only: ``chunk_arm_relative`` (de-normalization),
    ``chunk_goal_rows`` (its plan-time half: goals + the non-arm columns, for the sim worker's live
    per-step decode, ``serving.chunk_live``) and ``decode_chunk_lerobot12`` (the per-step env actions,
    ``robocasa_goal_steps``).

    ``joint_stats`` (``load_u80_joint_stats``; an arm source in ``JOINT_SOURCES``, chunk frame, ``offset``
    rule): the source's joints join the arm slots. The compact rows the encoder takes then carry the joints after
    the arm row (action ``[.., 7 + dof]``: the commanded joints; state ``[.., 10 + dof]``: the measured joints;
    the loader's ``JointCanonicalCache``), ``action_window`` writes q_cmd[t + d] − q_meas[t] quantile-normalized
    with the joint chunk stats (clip ±clip, unclipped when ``extended``) and ``state`` the measured joints with the
    joint state stats, into ``JointSlots.slots`` of the action / state; both masks gain those slots. Every arm
    slot, mask and stats attribute is computed exactly as without it (the joint parameters live in their own
    ``j*`` attributes). ``chunk_joint_deltas`` is the serving inverse. None (default): ``j_dof`` 0.
    """

    def __init__(
        self,
        spec: OxeSpec,
        stats: dict[str, Any] | None,
        *,
        clip: float | None = 3.0,
        rot_target: float = 0.5,
        rot_cap: float = 2.5,
        openwam_stats: str | Path | None = None,
        src: U80Source | None = None,
        action_frame: str = "step",
        chunk_stats: Mapping[str, Any] | None = None,
        joint_stats: Mapping[str, Any] | None = None,
    ):
        if action_frame not in ACTION_FRAMES:
            raise ValueError(f"action_frame must be one of {ACTION_FRAMES}, got {action_frame!r}")
        if action_frame == "chunk" and chunk_stats is None:
            raise ValueError(f"{spec.name}: action_frame='chunk' needs the chunk stats (load_u80_chunk_stats; "
                             "scripts/compute_oxe_action_stats.py --chunk-stats)")
        self.action_frame = action_frame
        self.j_dof = 0                                   # joint slots (joint_stats): none
        self._init_step(spec, stats, clip, rot_target, rot_cap, openwam_stats, src)
        # The per-step path (action / action_inverse) always masks with the step mask;
        # action_mask80 is the active frame's (the same array in step mode).
        self._step_mask80 = self.action_mask80
        if action_frame == "chunk":
            assert chunk_stats is not None
            self._init_chunk(spec, chunk_stats)
        if joint_stats is not None:
            self._init_joints(joint_stats)

    def _init_step(self, spec: OxeSpec, stats: dict[str, Any] | None, clip: float | None, rot_target: float,
                   rot_cap: float, openwam_stats: str | Path | None, src: U80Source | None) -> None:
        self.name = spec.name
        self.src = src if src is not None else u80_source(spec.name)
        self.kind = self.src.kind
        self.clip = None if clip is None else float(clip)
        if self.kind == "openwam_robocasa":
            if not openwam_stats:
                raise ValueError(f"{spec.name}: the openwam_robocasa adapter needs data.openwam_stats "
                                 "(an OpenWAM checkpoint dir with normalization_stats.npy + config.yaml)")
            from data.openwam_space import OpenWAMSpace

            self.space = OpenWAMSpace(openwam_stats)
            self.action_mask80 = self.space.action_mask80.copy()
            self.state_mask80 = np.zeros(U80_DIM, dtype=bool)
            self.state_mask80[self.space.state_dst_index] = True
            return
        if stats is None:
            raise ValueError(f"{spec.name}: the u80 {self.kind} adapter needs its stats JSON")
        if not 0.0 < float(rot_cap) < np.pi:
            raise ValueError(f"rot_cap must be in (0, pi) rad, got {rot_cap}")
        lay = layout(spec, self.src)
        self.rot_cap = float(rot_cap)
        if self.kind == "bimanual":
            self._init_bimanual(stats, lay, float(rot_target))
            return
        self.a_off, self.a_scale = _quantile_params(stats["action"])
        self.s_off, self.s_scale = _quantile_params(stats["state"])
        a_live = np.asarray(lay["action_live"], bool)
        self.xyz_live = a_live[0:3] & (self.a_scale[0:3] > 0)
        q99 = float(stats.get("rot_norm_q99", 0.0))
        varies = np.asarray(stats.get("rot6d_varies", [False] * 6), bool)
        self.rot_live = bool(a_live[3]) and q99 > CONSTANT_DIM_THRESHOLD
        self.rot_gain = float(rot_target) / q99 if self.rot_live else 0.0
        self.rot6d_live = varies & self.rot_live
        self.grip_live = bool(a_live[6]) and bool(np.asarray(stats["action"]["max"])[6]
                                                  - np.asarray(stats["action"]["min"])[6] >= CONSTANT_DIM_THRESHOLD)
        self.s_mode = np.asarray(lay["state_mode"])
        s_rng = np.asarray(stats["state"]["max"], np.float64) - np.asarray(stats["state"]["min"], np.float64)
        self.s_live = np.asarray(lay["state_live"], bool) & (s_rng >= CONSTANT_DIM_THRESHOLD)
        self.action_mask80 = np.zeros(U80_DIM, dtype=bool)
        self.action_mask80[0:3] = self.xyz_live
        self.action_mask80[3:9] = self.rot6d_live
        self.action_mask80[9] = self.grip_live
        self.state_mask80 = np.zeros(U80_DIM, dtype=bool)
        self.state_mask80[0:10] = self.s_live

    def _init_bimanual(self, stats: dict[str, Any], lay: dict[str, Any], rot_target: float) -> None:
        thr = CONSTANT_DIM_THRESHOLD
        c = self._c = _bimanual_cols(self.src)
        aw, sw = int(lay["action_width"]), int(lay["state_width"])
        self.a_off, self.a_scale = _quantile_params(stats["action"])
        self.s_off, self.s_scale = _quantile_params(stats["state"])
        a_rng = np.asarray(_block_range(stats["action"]), np.float64)
        s_rng = np.asarray(_block_range(stats["state"]), np.float64)
        spec_a = np.asarray(a_rng if stats.get("spec_action_range") is None else stats["spec_action_range"],
                            np.float64)
        spec_s = np.asarray(s_rng if stats.get("spec_state_range") is None else stats["spec_state_range"],
                            np.float64)
        if not (len(self.a_off) == len(spec_a) == aw and len(self.s_off) == len(spec_s) == sw):
            raise ValueError(f"{self.name}: stats widths action {len(self.a_off)} / state {len(self.s_off)} "
                             f"(spec ranges {len(spec_a)} / {len(spec_s)}) != layout {aw} / {sw}: "
                             "stats of another adapter or group")
        a_static = np.asarray(lay["action_live"], bool)
        s_static = np.asarray(lay["state_live"], bool)
        a_moves = a_static & (spec_a >= thr)                 # filled by the adapter AND moves in the spec
        # Quantile action dims: Δxyz, hand targets, base command.
        self._qa = [*c["a_xyz"][0], *c["a_xyz"][1], *c["a_hand"][0], *c["a_hand"][1], *c["a_base"]]
        self._qa_slot = [*c["xyz_slot"][0], *c["xyz_slot"][1], *c["hand_slot"][0], *c["hand_slot"][1],
                         *c["a_base_slot"]]
        self._ap, self._ap_slot = list(c["a_ap"]), list(c["ap_slot"])
        live = np.zeros(aw, bool)
        live[self._qa] = a_moves[self._qa] & (self.a_scale[self._qa] > 0)
        live[self._ap] = a_moves[self._ap] & (a_rng[self._ap] >= thr)
        q99 = np.asarray(stats.get("rot_norm_q99", [0.0, 0.0]), np.float64).reshape(-1)
        varies = np.asarray(stats.get("rot6d_varies", [[False] * 6] * 2), bool)
        if q99.shape != (2,) or varies.shape != (2, 6):
            raise ValueError(f"{self.name}: bimanual stats need per-arm rot_norm_q99 [2] / rot6d_varies [2, 6], "
                             f"got {q99.shape} / {varies.shape}")
        spec_q99, spec_varies = stats.get("spec_rot_norm_q99"), stats.get("spec_rot6d_varies")
        self.rot_live, self.rot_gain, self.rot6d_live = [], [], []
        for k in range(2):
            w = list(c["a_w"][k])
            on = bool(a_moves[w].any()) and q99[k] > thr     # the group rotates this arm AND the spec does
            r6 = varies[k] & on
            if on and spec_q99 is not None and spec_varies is not None and float(spec_q99[k]) > thr:
                r6 = r6 & np.asarray(spec_varies[k], bool)   # rot6d slots constant over the spec
            self.rot_live.append(on)
            self.rot_gain.append(rot_target / float(q99[k]) if on else 0.0)
            self.rot6d_live.append(r6)
            live[w] = on
        self.a_live_c = live
        self.action_mask80 = np.zeros(U80_DIM, dtype=bool)
        self.action_mask80[self._qa_slot] = live[self._qa]
        self.action_mask80[self._ap_slot] = live[self._ap]
        for k in range(2):
            self.action_mask80[list(c["r6_slot"][k])] = self.rot6d_live[k]
        self.s_mode = np.asarray(lay["state_mode"])
        self.s_live = s_static & (s_rng >= thr) & (spec_s >= thr)
        self.s_dst = list(lay["state_dst"])
        self.state_mask80 = np.zeros(U80_DIM, dtype=bool)
        self.state_mask80[self.s_dst] = self.s_live

    def _init_chunk(self, spec: OxeSpec, chunk_stats: Mapping[str, Any]) -> None:
        """Chunk-frame normalization + mask on top of the step encoder's."""
        src = self.src
        check_chunk_rule(spec, src=src)                  # offset without a live state pose raises here
        rule = (chunk_stats.get("rules") or {}).get(self.name)
        if rule is not None and rule != src.chunk_rule:
            raise ValueError(f"{self.name}: chunk stats built with chunk_rule {rule!r}, the source has "
                             f"{src.chunk_rule!r}; rerun scripts/compute_oxe_action_stats.py --chunk-stats")
        self._spec = spec
        arms = _chunk_arms(spec, src)
        width = int(layout(spec, src)["action_width"])
        self.c_off, self.c_scale = _quantile_params(dict(chunk_stats["action"]))
        if len(self.c_off) != width:
            raise ValueError(f"{self.name}: chunk stats action width {len(self.c_off)} != compact action width "
                             f"{width}: stats of another adapter or group")
        if chunk_stats.get("rot6d_varies") is None:
            raise ValueError(f"{self.name}: chunk stats without rot6d_varies")
        varies = np.asarray(chunk_stats["rot6d_varies"], bool).reshape(-1, 6)
        if varies.shape[0] != len(arms):
            raise ValueError(f"{self.name}: chunk rot6d_varies has {varies.shape[0]} arm(s), the adapter "
                             f"{len(arms)}")
        win = chunk_stats.get("window")
        self.chunk_window = None if win is None else int(win)
        if self.kind == "openwam_robocasa":
            dst = [int(i) for i in self.space.action_dst_index]
            slots = [(dst[0:3], dst[3:9], True)]
        elif self.kind == "bimanual":
            c = self._c
            slots = [(list(c["xyz_slot"][k]), list(c["r6_slot"][k]), bool(self.rot_live[k])) for k in range(2)]
        else:
            slots = [([0, 1, 2], list(range(3, 9)), bool(self.rot_live))]
        mask = self._step_mask80.copy()
        self._chunk_cols = []
        rot_chunk = src.chunk_rule != "chain_xyz"          # chain_xyz: rotation masked in chunk mode only
        for arm, (xs, rs, on), var in zip(arms, slots, varies, strict=True):
            on = on and rot_chunk
            mask[xs] &= self.c_scale[list(arm.a_xyz)] > 0
            mask[rs] &= var & on
            self._chunk_cols.append((list(arm.a_xyz), list(arm.a_w), xs, rs, on))
        self.action_mask80 = mask

    def _init_joints(self, joint_stats: Mapping[str, Any]) -> None:
        """Joint slots on top of the chunk encoder: own normalization parameters and liveness, OR-ed into
        copies of the active action mask and the state mask (the arm parts of both are left as they are)."""
        js = JOINT_SOURCES.get(self.name)
        if js is None:
            raise ValueError(f"{self.name}: no joint slots (JOINT_SOURCES: {sorted(JOINT_SOURCES)})")
        if self.kind != "arm" or self.action_frame != "chunk" or self.src.chunk_rule != "offset":
            raise ValueError(f"{self.name}: joint slots need an arm source in the chunk frame with chunk_rule 'offset' "
                             f"(kind {self.kind!r}, frame {self.action_frame!r}, rule {self.src.chunk_rule!r})")
        thr = CONSTANT_DIM_THRESHOLD
        self.js_off, self.js_scale = _quantile_params(dict(joint_stats["state"]))
        self.jc_off, self.jc_scale = _quantile_params(dict(joint_stats["chunk"]["action"]))
        if not len(self.js_off) == len(self.jc_off) == js.dof:
            raise ValueError(f"{self.name}: joint stats widths {len(self.js_off)} / {len(self.jc_off)} != dof {js.dof}")
        s_rng = (np.asarray(joint_stats["state"]["max"], np.float64)
                 - np.asarray(joint_stats["state"]["min"], np.float64))
        self.js_live = (s_rng >= thr) & (self.js_scale > 0)
        self.jc_live = self.jc_scale > 0
        slots = list(js.slots)
        if self.action_mask80[slots].any() or self.state_mask80[slots].any():
            raise ValueError(f"{self.name}: joint slots {slots[0]}-{slots[-1]} are already live")
        self.j_dof, self.j_slots = js.dof, slots
        self.action_mask80 = self.action_mask80.copy()
        self.action_mask80[slots] = self.jc_live
        self.state_mask80 = self.state_mask80.copy()
        self.state_mask80[slots] = self.js_live

    def _check_arm_width(self, x: np.ndarray, base: int, what: str) -> None:
        """An arm source's compact rows: exactly ``base`` (+ ``j_dof`` with joint slots) columns, so rows with or
        without the joints never reach an encoder built for the other kind silently."""
        want = base + self.j_dof
        if x.ndim < 2 or x.shape[-1] != want:
            raise ValueError(f"{self.name}: {what} rows must be [..., {want}] ({base} arm"
                             + (f" + {self.j_dof} joint" if self.j_dof else "") + f" columns), got {x.shape}")

    def _q(self, x: np.ndarray, off: np.ndarray, scale: np.ndarray, clip: bool = True) -> np.ndarray:
        safe = np.where(scale > 0, scale, 1.0)
        y = np.where(scale > 0, 2.0 * (np.asarray(x, np.float32) - off) / safe - 1.0, 0.0)
        return np.clip(y, -self.clip, self.clip) if (clip and self.clip is not None) else y

    def action(self, rows: np.ndarray) -> np.ndarray:
        """``[L, Da]`` compact rows → ``[L, 80]`` (masked slots exactly 0)."""
        rows = np.asarray(rows, np.float32)
        if self.kind == "openwam_robocasa":
            return self.space.action_lerobot12_to_unified80(rows)
        if self.kind == "bimanual":
            return self._action_bimanual(rows)
        self._check_arm_width(rows, len(ACTION_COMPACT_NAMES), "action")
        out = np.zeros((rows.shape[0], U80_DIM), np.float32)
        out[:, 0:3] = self._q(rows[:, 0:3], self.a_off[0:3], self.a_scale[0:3])
        if self.rot_live:
            out[:, 3:9] = rotvec_to_rot6d(rows[:, 3:6], self.rot_gain, self.rot_cap)
        out[:, 9] = np.clip(2.0 * rows[:, 6] - 1.0, -1.0, 1.0)
        return np.where(self._step_mask80, out, 0.0).astype(np.float32)

    def action_window(self, a_span: np.ndarray, s_span: np.ndarray | None, deltas: np.ndarray,
                      *, extended: bool = False) -> np.ndarray:
        """One window's actions ``[L, 80]`` (masked slots exactly 0), for either frame.

        ``a_span`` / ``s_span``: the cached compact rows base row t … t + max(deltas) (span
        row i = episode row t + i; ``s_span`` may be None unless the source's rule reads the
        state: ``offset`` / ``robocasa_goal``), ``deltas``: the action deltas (≥ 0). ``step``:
        ``action(a_span[deltas])``, i.e. exactly the per-row path. ``chunk``: ``chunk_actions``
        + the chunk normalization.

        ``extended`` (the skip head's far action rows, which only condition the model): deltas
        may run past the chunk stats' window, and the chunk-relative translation is normalized
        with the window's stats but NOT clipped at ±clip, since rows far past the window
        outgrow the window's q01–q99. Step mode ignores it."""
        a_span = np.asarray(a_span)
        d = _window_deltas(deltas, a_span.shape[0])
        if self.action_frame == "step":
            return self.action(a_span[d])
        if not extended and self.chunk_window is not None and int(d.max()) >= self.chunk_window:
            raise ValueError(f"{self.name}: action delta {int(d.max())} is outside the chunk stats' window "
                             f"{self.chunk_window}")
        if self.kind == "arm":
            self._check_arm_width(a_span, len(ACTION_COMPACT_NAMES), "action span")
            if s_span is not None:
                self._check_arm_width(np.asarray(s_span), len(STATE_ARM_NAMES), "state span")
        rows = chunk_actions(self._spec, a_span, s_span, d, src=self.src, joints=self.j_dof or None)
        if self.kind == "openwam_robocasa":                  # gripper / base / torso / mode: the step path's
            out = self.space.action_lerobot12_to_unified80(np.asarray(a_span[d], np.float32))
        else:                                                # aperture / hands / base: the per-step values
            out = self.action(rows)
        for a_xyz, a_w, xs, rs, on in self._chunk_cols:
            out[:, xs] = self._q(rows[:, a_xyz], self.c_off[a_xyz], self.c_scale[a_xyz], clip=not extended)
            out[:, rs] = rotvec_to_rot6d(rows[:, a_w]) if on else 0.0
        if self.j_dof:                                       # Δq = q_cmd[t + d] − q_meas[t], the joint chunk stats
            ja = len(ACTION_COMPACT_NAMES)
            out[:, self.j_slots] = self._q(rows[:, ja:ja + self.j_dof], self.jc_off, self.jc_scale,
                                           clip=not extended)
        return np.where(self.action_mask80, out, 0.0).astype(np.float32)

    def state(self, rows: np.ndarray) -> np.ndarray:
        """``[T, Ds]`` compact rows → ``[T, 80]`` (masked slots exactly 0)."""
        rows = np.asarray(rows, np.float32)
        if self.kind == "openwam_robocasa":
            return self.space.state16_batch_to_unified80(rows)
        arm = rows
        if self.kind == "arm":
            self._check_arm_width(rows, len(STATE_ARM_NAMES), "state")
            arm = rows[:, :len(STATE_ARM_NAMES)]
        q = self._q(arm, self.s_off, self.s_scale)
        y = np.where(self.s_mode == "quantile", q, arm)
        out = np.zeros((rows.shape[0], U80_DIM), np.float32)
        if self.kind == "bimanual":
            out[:, self.s_dst] = np.where(self.s_live, y, 0.0)
            return out
        out[:, 0:10] = np.where(self.s_live, y, 0.0)
        if self.j_dof:                                       # the measured joints, the joint state stats
            out[:, self.j_slots] = np.where(self.js_live,
                                            self._q(rows[:, len(STATE_ARM_NAMES):], self.js_off, self.js_scale), 0.0)
        return out

    def _action_bimanual(self, rows: np.ndarray) -> np.ndarray:
        c = self._c
        out = np.zeros((rows.shape[0], U80_DIM), np.float32)
        out[:, self._qa_slot] = self._q(rows[:, self._qa], self.a_off[self._qa], self.a_scale[self._qa])
        for k in range(2):
            if self.rot_live[k]:
                out[:, list(c["r6_slot"][k])] = rotvec_to_rot6d(rows[:, list(c["a_w"][k])], self.rot_gain[k],
                                                                self.rot_cap)
        out[:, self._ap_slot] = np.clip(2.0 * rows[:, self._ap] - 1.0, -1.0, 1.0)
        return np.where(self._step_mask80, out, 0.0).astype(np.float32)

    def _action_inverse_bimanual(self, a80: np.ndarray) -> np.ndarray:
        c = self._c
        out = np.zeros((a80.shape[0], len(self.a_live_c)), np.float32)
        qa, sc, off = self._qa, self.a_scale[self._qa], self.a_off[self._qa]
        out[:, qa] = np.where(sc > 0, (a80[:, self._qa_slot] + 1.0) * 0.5 * sc + off, off)
        ident = np.asarray(ROT6D_IDENTITY, np.float32)
        for k in range(2):
            if self.rot_live[k]:
                slots = list(c["r6_slot"][k])
                # A masked rot6d slot never moves over the group, i.e. it holds its identity value.
                r6 = np.where(self.rot6d_live[k], a80[:, slots], ident)
                out[:, list(c["a_w"][k])] = matrix_to_rotvec(rot6d_to_matrix(r6)) / self.rot_gain[k]
        out[:, self._ap] = (a80[:, self._ap_slot] + 1.0) * 0.5
        return np.where(self.a_live_c, out, 0.0).astype(np.float32)

    def action_inverse(self, a80: np.ndarray) -> np.ndarray:
        """``[L, 80]`` → compact ``[L, 7]`` (``bimanual``: ``[L, 14+2h+2b]``; unnormalized; clipped /
        capped tails are not recoverable; masked dims are 0)."""
        a80 = np.asarray(a80, np.float32)
        if self.action_frame == "chunk":
            raise NotImplementedError(f"{self.name}: action_inverse inverts the per-step path; chunk-relative "
                                      "actions decode with decode_chunk_lerobot12 (RoboCasa only)")
        if self.kind == "openwam_robocasa":
            raise NotImplementedError("RoboCasa: use OpenWAMSpace.unified80_to_lerobot12 (serving)")
        if self.kind == "bimanual":
            return self._action_inverse_bimanual(a80)
        out = np.zeros((a80.shape[0], 7), np.float32)
        out[:, 0:3] = np.where(self.a_scale[0:3] > 0, (a80[:, 0:3] + 1.0) * 0.5 * self.a_scale[0:3] + self.a_off[0:3],
                               self.a_off[0:3])
        if self.rot_live:
            out[:, 3:6] = matrix_to_rotvec(rot6d_to_matrix(a80[:, 3:9])) / self.rot_gain
        out[:, 6] = (a80[:, 9] + 1.0) * 0.5
        live7 = np.concatenate([self.xyz_live, np.repeat(self.rot_live, 3), [self.grip_live]])
        return np.where(live7, out, 0.0).astype(np.float32)

    # ----- chunk decode (serving; RoboCasa robocasa_goal only) ----- #
    def _check_chunk_decode(self) -> None:
        if self.action_frame != "chunk":
            raise ValueError(f"{self.name}: chunk decoding needs action_frame='chunk' (this encoder is "
                             f"{self.action_frame!r}; a step run decodes with OpenWAMSpace.unified80_to_lerobot12)")
        if self.kind != "openwam_robocasa" or self.src.chunk_rule != "robocasa_goal":
            raise NotImplementedError(f"{self.name}: chunk decoding is wired for RoboCasa (kind openwam_robocasa, "
                                      f"chunk_rule robocasa_goal) only, not kind {self.kind!r} / rule "
                                      f"{self.src.chunk_rule!r}")

    def chunk_arm_relative(self, a80: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``[..., L, 80]`` chunk-frame actions → the arm goal relative to row 0: ``A`` [..., L, 3] metres
        (the chunk slots clipped at ±``clip`` as the encoder clips them, then the inverse of its
        quantile map with the chunk stats; a zero-scale dim gives its offset) and ``R`` [..., L, 3, 3]
        (Gram–Schmidt of the rot6d slots; a masked slot reads its identity value). Float64."""
        self._check_chunk_decode()
        a80 = np.asarray(a80, np.float32)
        if a80.shape[-1] != U80_DIM:
            raise ValueError(f"{self.name}: expected [..., {U80_DIM}] actions, got {a80.shape}")
        (a_xyz, _a_w, xs, rs, on), = self._chunk_cols
        y = a80[..., xs].astype(np.float64)
        if self.clip is not None:
            y = np.clip(y, -self.clip, self.clip)
        sc = self.c_scale[a_xyz].astype(np.float64)
        off = self.c_off[a_xyz].astype(np.float64)
        A = np.where(sc > 0, (y + 1.0) * 0.5 * sc + off, off)
        A = np.where(self.action_mask80[xs], A, 0.0)
        if not on:
            return A, np.broadcast_to(np.eye(3), a80.shape[:-1] + (3, 3)).copy()
        r6 = np.where(self.action_mask80[rs], a80[..., rs], np.asarray(ROT6D_IDENTITY, np.float32))
        return A, rot6d_to_matrix(r6)

    def chunk_goal_rows(self, a80: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The plan-time half of the chunk decode: ``[..., L, 80]`` chunk-frame actions of ONE window per
        leading index → ``(A, R, desired, rows12)``.

        ``A`` [..., L, 3] metres and ``R`` [..., L, 3, 3]: the arm goal relative to row 0
        (``chunk_arm_relative``); ``desired`` [..., L] bool: the decoded control mode > 0 (base mode, the
        "desired" goal update); ``rows12`` [..., L, 12] float32 LeRobot rows whose base / torso / mode /
        gripper columns are ``unified80_to_lerobot12``'s (the step decode) and whose arm
        columns 5-10 are NaN: they need the measured pose before each row (``decode_chunk_lerobot12``
        with ``live_state``, or the sim worker's per-step ``serving.chunk_live.LiveGoalExecutor``), so
        nothing executable leaves here undecoded."""
        self._check_chunk_decode()
        a80 = np.asarray(a80, np.float32)
        if a80.ndim < 2:
            raise ValueError(f"{self.name}: expected [..., L, {U80_DIM}] (one window per leading index), "
                             f"got {a80.shape}")
        out = np.asarray(self.space.unified80_to_lerobot12(a80), np.float32).copy()
        A, R = self.chunk_arm_relative(a80)
        desired = out[..., RC365_ACTION_MODE] > 0
        out[..., RC365_ACTION_EEF_POS[0]:RC365_ACTION_EEF_ROT[1]] = np.nan
        return A, R, desired, out

    def decode_chunk_lerobot12(self, a80: np.ndarray, *, live_state: np.ndarray | None = None) -> np.ndarray:
        """``[..., L, 80]`` chunk-frame actions of ONE window per leading index, rows = the action deltas
        0 … L − 1 (row 0 = the anchor) → ``[..., L, 12]`` LeRobot order, env-ready like
        ``OpenWAMSpace.unified80_to_lerobot12`` (the step decode).

        Base / torso / mode / gripper: ``unified80_to_lerobot12`` itself (min-max inverse, binarized
        mode and gripper), so those columns are the step decode's. Arm (columns 5-10):
        ``chunk_arm_relative`` → ``robocasa_goal_steps`` with the decoded mode (> 0 = "desired") →
        clipped at ±1 (``RC365_OSC_INPUT_MAX``, the controller's input clip, as the step decode clips).
        ``live_state`` None: the open-loop inverse (plan time; the anchor cancels). ``live_state``
        [..., L, 16]: the measured 16-D state before each row (row 0 = the anchor's), the live inverse.
        The plan-time half is ``chunk_goal_rows`` (shared with the sim worker's per-step decode)."""
        A, R, desired, out = self.chunk_goal_rows(a80)
        a80 = np.asarray(a80, np.float32)
        live_pos = live_rot = None
        if live_state is not None:
            s = np.asarray(live_state, np.float64)
            if s.shape[:-1] != a80.shape[:-1]:
                raise ValueError(f"{self.name}: live_state {s.shape} does not match the actions {a80.shape}")
            arm = _chunk_arms(self._spec, self.src)[0]
            p = s[..., list(arm.s_pos)]
            Rs = _state_rotation(arm, s)
            live_pos = p - p[..., :1, :]
            live_rot = Rs @ np.swapaxes(Rs[..., :1, :, :], -1, -2)
        dp, dr = robocasa_goal_steps(A, R, desired, live_pos=live_pos, live_rot=live_rot)
        lim = RC365_OSC_INPUT_MAX
        out[..., RC365_ACTION_EEF_POS[0]:RC365_ACTION_EEF_POS[1]] = np.clip(dp, -lim, lim)
        out[..., RC365_ACTION_EEF_ROT[0]:RC365_ACTION_EEF_ROT[1]] = np.clip(dr, -lim, lim)
        return out.astype(np.float32)

    # ----- chunk decode to absolute goals (DROID offset, bimanual chain) ----- #
    def _check_goal_decode(self) -> None:
        if self.action_frame != "chunk":
            raise ValueError(f"{self.name}: chunk goal decoding needs action_frame='chunk' (this encoder is "
                             f"{self.action_frame!r})")
        if self.kind not in ("arm", "bimanual") or self.src.chunk_rule not in GOAL_CHUNK_RULES:
            raise NotImplementedError(f"{self.name}: chunk goal decoding covers kinds arm / bimanual with rules "
                                      f"{GOAL_CHUNK_RULES} (an absolute goal per row from the anchor alone), not "
                                      f"kind {self.kind!r} / rule {self.src.chunk_rule!r} (RoboCasa: "
                                      "decode_chunk_lerobot12)")

    def chunk_arm_goals(self, a80: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """``[..., L, 80]`` chunk-frame actions → per arm (arm A first) the goal relative to row 0's pose:
        ``A`` [..., L, 3] metres and ``R`` [..., L, 3, 3], float64. The same inverse as
        ``chunk_arm_relative`` (clip at ±``clip``, inverse quantile with the chunk stats, a masked xyz
        dim → 0, rot6d Gram–Schmidt with a masked slot at its identity value, rotation off → I), for
        the rules whose rows need only the anchor: ``offset`` (row k = the commanded target at row k,
        A_k = g_k − p_0, R_k = G_k R_0ᵀ) and ``chain`` over realized rows (row k = the pose at row
        k + 1). The absolute goal is g_k = p_0 + A_k, G_k = R_k R_0 (``chunk_goals_absolute``)."""
        self._check_goal_decode()
        a80 = np.asarray(a80, np.float32)
        if a80.shape[-1] != U80_DIM:
            raise ValueError(f"{self.name}: expected [..., {U80_DIM}] actions, got {a80.shape}")
        out = []
        for a_xyz, _a_w, xs, rs, on in self._chunk_cols:
            y = a80[..., xs].astype(np.float64)
            if self.clip is not None:
                y = np.clip(y, -self.clip, self.clip)
            sc = self.c_scale[a_xyz].astype(np.float64)
            off = self.c_off[a_xyz].astype(np.float64)
            A = np.where(sc > 0, (y + 1.0) * 0.5 * sc + off, off)
            A = np.where(self.action_mask80[xs], A, 0.0)
            if not on:
                out.append((A, np.broadcast_to(np.eye(3), a80.shape[:-1] + (3, 3)).copy()))
                continue
            r6 = np.where(self.action_mask80[rs], a80[..., rs], np.asarray(ROT6D_IDENTITY, np.float32))
            out.append((A, rot6d_to_matrix(r6)))
        return out

    def chunk_apertures(self, a80: np.ndarray) -> np.ndarray:
        """``[..., L, 80]`` chunk-frame actions → the per-step gripper aperture per arm ``[..., L, n_arms]``
        in [0, 1] (1 = open, the u80 convention; the inverse of the encoder's ``2 a − 1``), NaN where
        the slot is masked (no gripper for that arm)."""
        self._check_goal_decode()
        a80 = np.asarray(a80, np.float32)
        slots = [9] if self.kind == "arm" else [int(s) for s in self._c["ap_slot"]]
        ap = np.clip((a80[..., slots].astype(np.float64) + 1.0) * 0.5, 0.0, 1.0)
        return np.where(self.action_mask80[slots], ap, np.nan)

    def chunk_joint_deltas(self, a80: np.ndarray) -> np.ndarray:
        """``[..., L, 80]`` chunk-frame actions → the joint deltas Δq [..., L, dof] rad, float64: the slots
        clipped at ±``clip`` as the encoder clips them, then the inverse of its quantile map with the joint chunk
        stats; a masked joint gives 0. The commanded joints are q_cmd_k = q_anchor + Δq_k with q_anchor the measured
        joints of the plan's observation (the proprio row)."""
        self._check_goal_decode()
        if not self.j_dof:
            raise ValueError(f"{self.name}: this encoder has no joint slots (built without joint_stats)")
        a80 = np.asarray(a80, np.float32)
        if a80.shape[-1] != U80_DIM:
            raise ValueError(f"{self.name}: expected [..., {U80_DIM}] actions, got {a80.shape}")
        y = a80[..., self.j_slots].astype(np.float64)
        if self.clip is not None:
            y = np.clip(y, -self.clip, self.clip)
        sc, off = self.jc_scale.astype(np.float64), self.jc_off.astype(np.float64)
        dq = np.where(sc > 0, (y + 1.0) * 0.5 * sc + off, off)
        return np.where(self.action_mask80[self.j_slots], dq, 0.0)


GOAL_CHUNK_RULES = ("offset", "chain", "chain_xyz")


def chunk_goals_absolute(A: np.ndarray, R: np.ndarray, p0: np.ndarray, R0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chunk-relative goals → absolute goals in the source's base frame: ``g = p0 + A``, ``G = R R0``.
    ``A`` [..., L, 3], ``R`` [..., L, 3, 3]; ``p0`` [..., 3], ``R0`` [..., 3, 3] = the anchor pose (the
    observation the plan was made from), broadcast over L. The inverse of ``chunk_actions``'
    ``A = p − p_0``, ``R = G R_0ᵀ`` (left composition: a base-frame relative rotation)."""
    p0 = np.asarray(p0, np.float64)[..., None, :]
    R0 = np.asarray(R0, np.float64)[..., None, :, :]
    return p0 + np.asarray(A, np.float64), np.asarray(R, np.float64) @ R0


__all__ = [
    "ACTION_COMPACT_NAMES", "ACTION_TAIL", "ARM_A", "ARM_B", "BASE_ACTION_SLOTS", "BASE_STATE_NAMES",
    "BASE_STATE_SLOTS", "BIMANUAL_READERS", "DELTA_KINDS", "GRIP_POLARITIES", "HAND_A", "HAND_B", "ODOM_K",
    "PART_ACTIONS",
    "ROBOSUITE_APERTURE", "STATE_TAIL", "STEP_SOURCES", "U80Encoder", "U80Source", "U80_DIM", "U80_SOURCES",
    "U80_TRANSFORM_VERSION", "VIEWS", "arm_action_live", "arm_state_live", "bimanual_widths",
    "JOINT_SOURCES", "JOINT_STATS_SCHEMA_VERSION", "JointSlots", "joint_sidecar_dir", "joint_stats_path",
    "load_u80_joint_stats",
    "canonicalize_u80", "check_bimanual", "derive_stats", "feature_names", "flatten_column", "summarize_live",
    "group_stats_path", "layout", "load_u80_stats", "matrix_to_rot6d", "odometry_rates",
    "quat_xyzw_to_matrix", "rot6d_to_matrix", "rotvec_to_rot6d", "slot_names", "spec_fingerprint",
    "stats_path", "u80_source",
    # chunk-relative actions
    "ACTION_FRAMES", "CHUNK_RULES", "CHUNK_STATS_SCHEMA_VERSION", "RC365_ACTION_MODE", "RC365_OSC_INPUT_MAX",
    "RC365_OSC_POS_SCALE", "RC365_OSC_ROT_SCALE", "STATE_CHUNK_RULES", "check_chunk_rule", "chunk_actions",
    "chunk_stats_path", "derive_chunk_stats", "load_u80_chunk_stats", "robocasa_goal_steps",
    # absolute chunk goals (DROID offset, bimanual chain)
    "GOAL_CHUNK_RULES", "chunk_goals_absolute",
    # RoboCOIN columns by name, invalid-pose episodes
    "InvalidPoseEpisode", "QUAT_NORM_RANGE", "robocoin_column_index", "robocoin_named_columns",
    # keep ranges
    "KEEP_HEADER", "KEEP_SUBDIR", "KeepRanges", "KeepRangesMissing", "keep_digest", "keep_dir_of", "keep_path",
    "parse_keep_ranges",
]
