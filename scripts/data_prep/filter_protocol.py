"""Per-row motion rates and the "static row" test used by keep_ranges.py.

A row is static when the end-effector speed is below 2 cm/s, its rotation rate below 5 deg/s and the gripper aperture
changes by less than 5 % of the source's q01-q99 range per second. Every rate is the mean of the row-to-row rates over
a centred window of about 0.5 s (m = max(2, int(0.5 fps + 0.5)) intervals, clipped at the episode ends). Sources
without a metric state pose use the action size relative to the median non-zero step (measure_oxe.source_plan).
"""

from __future__ import annotations

import math

import measure_oxe as M
import numpy as np

V_THR = 0.02                    # m/s
W_THR = math.radians(5.0)       # rad/s
G_THR = 0.05                    # fraction of the q01-q99 aperture range per second
SMOOTH_S = 0.5
REL_PRIMARY = 0.05              # action-relative sources: fraction of the median non-zero step
REL_CAP = 0.10                  # reference threshold for clipping the action-relative rate
CAP = 1e3                       # rates are clipped at CAP x threshold (and NaN -> CAP) before the window sum


def smooth_intervals(fps: float) -> int:
    """Number of row-to-row intervals in the centred smoothing window."""
    return max(2, int(SMOOTH_S * fps + 0.5))


class Seg:
    """Rows of each episode contiguous, in order; everything chunk-local."""

    def __init__(self, ep_len):
        self.ep_len = np.asarray(ep_len, np.int64)
        assert (self.ep_len > 0).all()
        self.ep_start = np.concatenate([[0], np.cumsum(self.ep_len)[:-1]]).astype(np.int64)
        self.n = int(self.ep_len.sum())
        self.ep_id = np.repeat(np.arange(len(self.ep_len)), self.ep_len)
        self.pos = np.arange(self.n, dtype=np.int64) - self.ep_start[self.ep_id]
        self.L = self.ep_len[self.ep_id]
        self.last = self.ep_start + self.ep_len - 1


def idiff(X, seg: Seg) -> np.ndarray:
    """|x_{i+1} - x_i| (norm over columns) for interval i = row i -> i+1; 0 at each episode's last row."""
    X = np.asarray(X, np.float64)
    if X.ndim == 1:
        X = X[:, None]
    d = np.zeros(seg.n)
    if seg.n > 1:
        d[:-1] = np.linalg.norm(X[1:] - X[:-1], axis=1)
    d[seg.last] = 0.0
    return d


def rot_rate_cols(cols, seg: Seg, fps: float) -> np.ndarray:
    """Geodesic rate from flattened rotation matrices: ||R1 - R0||_F = 2 sqrt2 sin(theta/2)."""
    chord = idiff(cols, seg)
    return 2.0 * np.arcsin(np.clip(chord / (2.0 * math.sqrt(2.0)), 0.0, 1.0)) * fps


def quat_rate(q, seg: Seg, fps: float) -> np.ndarray:
    q = np.asarray(q, np.float64)
    q = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-12, None)
    d = np.zeros(seg.n)
    if seg.n > 1:
        dot = (q[1:] * q[:-1]).sum(1)
        s = np.where(dot < 0, -1.0, 1.0)[:, None]
        d[:-1] = np.linalg.norm(q[1:] - s * q[:-1], axis=1)       # = 2 sin(theta/4)
    d[seg.last] = 0.0
    return 4.0 * np.arcsin(np.clip(d / 2.0, 0.0, 1.0)) * fps


def wmean(d, seg: Seg, m: int, rows: bool = False) -> np.ndarray:
    """Mean of d over m entries centred on each row (interval i spans rows i..i+1; window
    [p - m//2, p - m//2 + m - 1]), clipped to the episode's L-1 intervals (rows=True: L rows).
    d must be finite (windowed() clips it and replaces NaN before calling)."""
    d = np.asarray(d, np.float64)
    C = np.zeros(seg.n + 1)
    np.cumsum(d, out=C[1:])
    last = seg.L - (1 if rows else 2)
    lo = np.minimum(np.maximum(seg.pos - m // 2, 0), last)
    hi = np.minimum(seg.pos - m // 2 + m - 1, last)
    cnt = hi - lo + 1
    ok = (last >= 0) & (cnt > 0)
    g0 = seg.ep_start[seg.ep_id]
    out = np.zeros(seg.n)
    out[ok] = (C[(g0 + hi + 1)[ok]] - C[(g0 + lo)[ok]]) / cnt[ok]
    return out


def windowed(rates: dict, seg: Seg, m: int, caps: dict) -> dict:
    """{key: [component rates]} -> {key: max over components of the windowed mean}."""
    out = {}
    for k, comps in rates.items():
        ws = []
        for x in comps:
            x = np.nan_to_num(np.asarray(x, np.float64), nan=caps[k], posinf=caps[k])
            ws.append(wmean(np.minimum(x, caps[k]), seg, m, rows=(k == "rel")))
        out[k] = np.maximum.reduce(ws) if len(ws) > 1 else ws[0]
    return out


def static_flags(W: dict, rel: float = REL_PRIMARY, grip: bool = True) -> np.ndarray:
    if "rel" in W:
        s = W["rel"] < rel
    else:
        s = W["v"] < V_THR
        if "w" in W:
            s &= W["w"] < W_THR
    if grip and "g" in W:
        s &= W["g"] < G_THR
    return s


def caps_for(keys) -> dict:
    base = {"v": V_THR, "w": W_THR, "g": G_THR, "rel": REL_CAP}
    return {k: CAP * base.get(k, V_THR) for k in keys}


def cache_rates(plan, S, A, seg: Seg, fps: float, a_g_range: float) -> tuple[dict, list]:
    """(rates per term, description of the signals used) of one chunk under ``plan`` (measure_oxe.source_plan)."""
    r: dict = {}
    used = []
    if plan["adapter"] == "openwam_robocasa":
        r["v"] = [idiff(S[:, 7:10], seg) * fps, idiff(S[:, 0:3], seg) * fps]
        r["w"] = [quat_rate(S[:, 10:14], seg, fps), quat_rate(S[:, 3:7], seg, fps)]
        r["g"] = [idiff(S[:, 14] - S[:, 15], seg) * fps / max(plan["g_range"], 1e-9)]
        return r, ["v: max(base-rel eef, base) state", "w: max(eef, base) quat", "g: state width"]
    if plan["method"] == "state":
        r["v"] = [idiff(S[:, plan["state_pos_dims"]], seg) * fps]
        used.append(f"v: state xyz dims {plan['state_pos_dims']}")
        if plan["state_rot"]:
            r["w"] = [rot_rate_cols(M.rot6d_cols(S[:, 3:9]), seg, fps)]
            used.append("w: state rot6d")
    else:
        m = plan["act_med"]
        parts = []
        if plan["act_xyz_dims"]:
            parts.append(np.linalg.norm(A[:, plan["act_xyz_dims"]], axis=1) / max(m["t"], 1e-12))
            used.append(f"rel: |a_xyz{plan['act_xyz_dims']}|/{m['t']:.3g}")
        if plan["act_rot"]:
            parts.append(np.linalg.norm(A[:, 3:6], axis=1) / max(m["r"], 1e-12))
            used.append(f"rel: |a_rot|/{m['r']:.3g}")
        r["rel"] = parts
    if plan["method"] == "state" and plan["state_grip"]:
        r["g"] = [idiff(S[:, 9], seg) * fps / plan["g_range_state"]]
        used.append(f"g: state aperture / {plan['g_range_state']:.4g}")
    elif plan["act_grip"]:
        r["g"] = [idiff(A[:, 6], seg) * fps / a_g_range]
        used.append(f"g: action aperture / {a_g_range:.4g}")
    return r, used
