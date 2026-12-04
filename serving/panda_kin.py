"""Franka Panda kinematics + DROID's per-tick Cartesian→joint step (RoboLab client). Pure numpy.

The u80 DROID pose is the panda_link8 flange in panda_link0 (DROID ``cartesian_position`` =
polymetis FK at ``panda_link8``). This module computes that pose from joint angles (Craig
modified DH + the 0.107 m flange) and turns an absolute flange goal into a joint target the way
DROID's controller turned its Cartesian commands into joint commands
(``droid/robot_ik/robot_ik_solver.py``, ``droid/franka/robot.py`` ``create_action_dict``):

* Cartesian delta from the LIVE pose to the goal: translation ``g − p``, rotation
  ``log(G Rᵀ)`` (base frame, left composition; DROID used the xyz-Euler difference of the same
  relative rotation, equal to first order);
* its translation norm capped at ``max_lin_delta`` 0.075 m and its rotation norm at
  ``max_rot_delta`` 0.15 rad (DROID's ``cartesian_velocity_to_delta``);
* a damped least-squares joint step on the link8 Jacobian, with a null-space pull to q = 0
  (DROID: ``nullspace_joint_position_reference=[0]*7``, gain 0.025) and a joint-limit margin
  of 0.3 rad (DROID: ``minimum_distance_from_joint_position_limit=0.3``);
* the joint step scaled as a whole so no joint moves more than ``max_joint_delta`` 0.2 rad
  (DROID's ``joint_velocity_to_delta``);
* command = q + Δq, an absolute joint target for one 15 Hz tick.

DROID solved the step as a constrained QP (dm_robotics ``Cartesian6dVelocityEffector``); this is the
unconstrained damped solve with the same caps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Craig modified DH (Franka documentation): a_{i-1}, d_i, alpha_{i-1}; then the 0.107 m flange.
DH_A = np.array([0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088])
DH_D = np.array([0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0])
DH_ALPHA = np.array([0.0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2])
FLANGE_D = 0.107
# Panda (FER) joint limits, rad — the RoboLab USD's limits (Panda, not FR3).
Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
# RoboLab / DROID home: [0, -pi/5, 0, -4pi/5, 0, 3pi/5, 0] (RoboLab robolab/robots/droid.py).
Q_HOME = np.array([0.0, -np.pi / 5, 0.0, -4 * np.pi / 5, 0.0, 3 * np.pi / 5, 0.0])
# RoboLab's Robotiq base_link in the link8 frame (read from the RoboLab USD: panda_hand_joint):
# p = (0, 0, 0.01817), R = M with base_link x = link8 z. M is symmetric and M M = I.
LINK8_TO_BASE_LINK_P = np.array([0.0, 0.0, 0.01817])
LINK8_TO_BASE_LINK_R = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])


def _dh(a: float, d: float, alpha: float, theta: np.ndarray) -> np.ndarray:
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    T = np.zeros(np.shape(theta) + (4, 4))
    T[..., 0, 0], T[..., 0, 1], T[..., 0, 3] = ct, -st, a
    T[..., 1, 0], T[..., 1, 1], T[..., 1, 2], T[..., 1, 3] = st * ca, ct * ca, -sa, -d * sa
    T[..., 2, 0], T[..., 2, 1], T[..., 2, 2], T[..., 2, 3] = st * sa, ct * sa, ca, d * ca
    T[..., 3, 3] = 1.0
    return T


def fk_frames(q: np.ndarray) -> np.ndarray:
    """``q`` [..., 7] → the 8 frames link1 … link7, flange as [..., 8, 4, 4] in panda_link0."""
    q = np.asarray(q, np.float64)
    out = np.zeros(q.shape[:-1] + (8, 4, 4))
    M = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
    for i in range(7):
        M = M @ _dh(DH_A[i], DH_D[i], DH_ALPHA[i], q[..., i])
        out[..., i, :, :] = M
    F = np.eye(4)
    F[2, 3] = FLANGE_D
    out[..., 7, :, :] = M @ F
    return out


def fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``q`` [..., 7] → flange (panda_link8) pose in panda_link0: ``p`` [..., 3], ``R`` [..., 3, 3]."""
    T = fk_frames(q)[..., 7, :, :]
    return T[..., :3, 3], T[..., :3, :3]


def base_link_from_link8(p8: np.ndarray, R8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RoboLab's Robotiq ``base_link`` pose (its ``ee_pos`` / ``ee_quat``) from the flange pose."""
    R8 = np.asarray(R8, np.float64)
    return np.asarray(p8) + R8 @ LINK8_TO_BASE_LINK_P, R8 @ LINK8_TO_BASE_LINK_R


def link8_from_base_link(pb: np.ndarray, Rb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R8 = np.asarray(Rb, np.float64) @ LINK8_TO_BASE_LINK_R.T
    return np.asarray(pb) - R8 @ LINK8_TO_BASE_LINK_P, R8


def jacobian(q: np.ndarray) -> np.ndarray:
    """Geometric Jacobian [6, 7] of the flange in panda_link0: rows 0-2 linear, 3-5 angular."""
    Ts = fk_frames(q)
    p_e = Ts[7, :3, 3]
    J = np.zeros((6, 7))
    for i in range(7):                  # joint i rotates about the z axis of frame i (modified DH)
        z = Ts[i, :3, 2]
        o = Ts[i, :3, 3]
        J[:3, i] = np.cross(z, p_e - o)
        J[3:, i] = z
    return J


def rot_log(R: np.ndarray) -> np.ndarray:
    """SO(3) log → rotation vector (robust near 0 and π)."""
    R = np.asarray(R, np.float64)
    c = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    th = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-6:
        return 0.5 * w
    if np.pi - th < 1e-4:               # near π: axis from the diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1.0) * 0.5, 0.0))
        i = int(np.argmax(ax))
        ax[(i + 1) % 3] = np.copysign(ax[(i + 1) % 3], R[i, (i + 1) % 3] + R[(i + 1) % 3, i])
        ax[(i + 2) % 3] = np.copysign(ax[(i + 2) % 3], R[i, (i + 2) % 3] + R[(i + 2) % 3, i])
        return th * ax / max(np.linalg.norm(ax), 1e-12)
    return th / (2.0 * np.sin(th)) * w


def rot_exp(w: np.ndarray) -> np.ndarray:
    """Rotation vector → SO(3) (Rodrigues; the inverse of :func:`rot_log`)."""
    w = np.asarray(w, np.float64)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


@dataclass
class DroidIKStep:
    """DROID's per-tick Cartesian→joint step (constants from ``droid/robot_ik/robot_ik_solver.py``)."""

    max_lin_delta: float = 0.075        # m per tick
    max_rot_delta: float = 0.15         # rad per tick
    max_joint_delta: float = 0.2        # rad per tick, every joint
    damping: float = 0.1                # DLS λ (λ² = 1e-2 = DROID's regularization_weight)
    nullspace_gain: float = 0.025       # pull to q_null per tick, in the null space
    limit_margin: float = 0.3           # rad from a joint limit
    q_null: tuple[float, ...] = (0.0,) * 7

    def cart_delta(self, q: np.ndarray, g: np.ndarray, G: np.ndarray) -> np.ndarray:
        """The capped 6-D Cartesian delta from the live flange pose to the goal (g, G)."""
        p, R = fk(q)
        dp = np.asarray(g, np.float64) - p
        dr = rot_log(np.asarray(G, np.float64) @ R.T)
        n = np.linalg.norm(dp)
        if n > self.max_lin_delta:
            dp = dp * (self.max_lin_delta / n)
        n = np.linalg.norm(dr)
        if n > self.max_rot_delta:
            dr = dr * (self.max_rot_delta / n)
        return np.concatenate([dp, dr])

    def capped_target(self, q: np.ndarray, g: np.ndarray, G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The absolute flange target this tick actually aims at: the live pose + the capped delta (``p + dp``,
        ``Exp(dr) R``), what DROID records as ``action.cartesian_position`` (= (g, G) when the cap does not bind)."""
        p, R = fk(q)
        d = self.cart_delta(q, g, G)
        return p + d[:3], rot_exp(d[3:]) @ R

    def __call__(self, q: np.ndarray, g: np.ndarray, G: np.ndarray) -> np.ndarray:
        """Live joints ``q`` [7] + the tick's absolute flange goal → the absolute joint target [7]."""
        q = np.asarray(q, np.float64)
        d = self.cart_delta(q, g, G)
        J = jacobian(q)
        JJt = J @ J.T + (self.damping ** 2) * np.eye(6)
        Jp = J.T @ np.linalg.solve(JJt, np.eye(6))           # damped pseudo-inverse [7, 6]
        dq = Jp @ d
        # the posture pull lives in the EXACT null space (undamped pseudo-inverse), so it never leaks into the
        # Cartesian task (a damped projector leaves a steady-state pull; DROID's QP solves the null-space
        # term as a second, lower-priority problem)
        N = np.eye(7) - np.linalg.pinv(J) @ J
        dq = dq + N @ (self.nullspace_gain * (np.asarray(self.q_null) - q))
        # joint-limit margin: no step into the last `limit_margin` rad of a limit; a joint already
        # inside the margin may only move back toward the interior
        lo, hi = Q_LO + self.limit_margin, Q_HI - self.limit_margin
        dq = np.where(dq < 0, np.maximum(dq, np.minimum(0.0, lo - q)), dq)
        dq = np.where(dq > 0, np.minimum(dq, np.maximum(0.0, hi - q)), dq)
        m = float(np.max(np.abs(dq)))
        if m > self.max_joint_delta:
            dq = dq * (self.max_joint_delta / m)
        return q + dq


def full_ik(g: np.ndarray, G: np.ndarray, q0: np.ndarray, *, iters: int = 100, tol: float = 1e-6,
            damping: float = 0.05) -> tuple[np.ndarray, float]:
    """Iterated damped least squares to an absolute flange goal from ``q0`` (diagnostics / plan-time
    ablation): ``(q, final pose error norm)``."""
    q = np.asarray(q0, np.float64).copy()
    err = np.inf
    for _ in range(iters):
        p, R = fk(q)
        e = np.concatenate([np.asarray(g) - p, rot_log(np.asarray(G) @ R.T)])
        err = float(np.linalg.norm(e))
        if err < tol:
            break
        J = jacobian(q)
        q = q + J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
        q = np.clip(q, Q_LO, Q_HI)
    return q, err


__all__ = ["DroidIKStep", "Q_HI", "Q_HOME", "Q_LO", "base_link_from_link8", "fk", "fk_frames", "full_ik",
           "jacobian", "link8_from_base_link", "rot_log"]
