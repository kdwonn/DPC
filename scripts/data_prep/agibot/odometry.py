"""Odometry helpers of griffin_check.py (the phase-f odometry check): quaternion to roll / pitch / yaw and the
best-lag correlation of a measured velocity against the base command."""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def quat_xyzw_to_rpy(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (q[:, i].astype(np.float64) for i in range(4))
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], -1)


def lag_corr(c: np.ndarray, v: np.ndarray, lags) -> tuple[int, float, float]:
    """Lag L maximising |r| of v[t+L] vs c[t], that r (sign kept) and the LS scale v ≈ s·c."""
    best = (0, float("nan"), float("nan"))
    for L in lags:
        if L >= 0:
            a, b = c[: len(c) - L], v[L:]
        else:
            a, b = c[-L:], v[: len(v) + L]
        m = min(len(a), len(b))
        a, b = a[:m], b[:m]
        if m < 10 or a.std() < EPS or b.std() < EPS:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if np.isnan(best[1]) or abs(r) > abs(best[1]):
            best = (L, r, float((a * b).sum() / max((a * a).sum(), EPS)))
    return best
