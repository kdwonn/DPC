"""Run-length helpers and the per-source choice of motion signal, used by keep_ranges.py.

``source_plan`` decides for a single-arm or RoboCasa u80 cache whether "moving" is tested on the state pose (metric)
or, when the state has no metric position, on the size of the action relative to the source's median non-zero step.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from data.oxe_specs import ALL_SPECS  # noqa: E402
from data.u80_space import U80_SOURCES, layout  # noqa: E402


def runs(flag: np.ndarray, ep_id: np.ndarray):
    n = flag.size
    brk = np.empty(n, bool)
    brk[0] = True
    brk[1:] = (flag[1:] != flag[:-1]) | (ep_id[1:] != ep_id[:-1])
    rstart = np.flatnonzero(brk)
    rid = np.cumsum(brk) - 1
    rlen = np.diff(np.append(rstart, n))
    return rid, rstart, rlen


def apply_rule(idle: np.ndarray, ep_id: np.ndarray, n_idle_min: int, n_keep_min: int, trim: int = 0) -> np.ndarray:
    """Row keep mask: cut idle runs of >= ``n_idle_min`` rows, then drop kept runs shorter than ``n_keep_min`` and
    trim ``trim`` rows off the end of each kept run. Runs never cross an episode boundary."""
    rid, _, rlen = runs(idle, ep_id)
    keep = ~(idle & (rlen[rid] >= n_idle_min))
    rid, _, rlen = runs(keep, ep_id)
    keep &= rlen[rid] >= n_keep_min
    if trim:
        rid, rstart, rlen = runs(keep, ep_id)
        pos = np.arange(keep.size) - rstart[rid]
        keep &= pos < rlen[rid] - trim
    return keep


def rot6d_cols(r6: np.ndarray) -> np.ndarray:
    """rot6d rows [n, 6] -> rotation matrices as columns [n, 9] (Gram-Schmidt)."""
    a1, a2 = r6[:, 0:3], r6[:, 3:6]
    b1 = a1 / np.clip(np.linalg.norm(a1, axis=1, keepdims=True), 1e-12, None)
    b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1
    b2 = b2 / np.clip(np.linalg.norm(b2, axis=1, keepdims=True), 1e-12, None)
    return np.concatenate([b1, b2, np.cross(b1, b2)], 1)


def subsample(arr, n_max=2_000_000, seed=0):
    N = arr.shape[0]
    if N <= n_max:
        return np.asarray(arr[:], np.float64)
    idx = np.sort(np.random.default_rng(seed).choice(N, n_max, replace=False))
    return np.asarray(arr[idx], np.float64)


def med_nonzero(x):
    x = x[x > 1e-9]
    return float(np.median(x)) if len(x) else 0.0


def source_plan(name: str, stats: dict, act, st) -> dict:
    """Which signals the idle test uses for this source, and the (relative) thresholds."""
    src = U80_SOURCES[name]
    plan = {"adapter": src.kind}
    if src.kind == "openwam_robocasa":
        S = subsample(st, 1_000_000)
        g = S[:, 14] - S[:, 15]
        A = subsample(act, 2_000_000)
        plan.update({
            "method": "state (eef base-relative + base pose + gripper width)",
            "units": "metric (base pos m, eef rel m, gripper qpos m)",
            "g_range": float(np.percentile(g, 99) - np.percentile(g, 1)),
            "act_med": {"t": med_nonzero(np.linalg.norm(A[:, 5:8], axis=1)),
                        "r": med_nonzero(np.linalg.norm(A[:, 8:11], axis=1)),
                        "b": med_nonzero(np.linalg.norm(A[:, 0:3], axis=1))},
        })
        return plan
    lay = layout(ALL_SPECS[name])
    s_live = np.asarray(lay["state_live"], bool)
    a_live = np.asarray(lay["action_live"], bool)
    s_rng = np.asarray(stats["state"]["max"], np.float64) - np.asarray(stats["state"]["min"], np.float64)
    a_rng = np.asarray(stats["action"]["max"], np.float64) - np.asarray(stats["action"]["min"], np.float64)
    pos = [i for i in range(3) if s_live[i] and s_rng[i] >= 1e-6]
    rot = bool(s_live[3]) and src.state_rot is not None
    sgrip = bool(s_live[9]) and s_rng[9] >= 1e-6
    agrip = bool(a_live[6]) and a_rng[6] >= 1e-6
    at = [i for i in range(3) if a_live[i] and a_rng[i] >= 1e-6]
    ar = bool(a_live[3]) and float(stats.get("rot_norm_q99") or 0.0) > 1e-6
    A = subsample(act, 2_000_000)
    plan.update({
        "state_pos_dims": pos, "state_rot": rot, "state_grip": sgrip, "act_xyz_dims": at, "act_rot": ar,
        "act_grip": agrip,
        "g_range_state": float(np.asarray(stats["state"]["q99"])[9] - np.asarray(stats["state"]["q01"])[9]),
        "act_med": {"t": med_nonzero(np.linalg.norm(A[:, at], axis=1)) if at else 0.0,
                    "r": med_nonzero(np.linalg.norm(A[:, 3:6], axis=1)) if ar else 0.0},
    })
    if pos:
        plan["method"] = "state"
        plan["units"] = "metric (state xyz in m)"
    else:
        plan["method"] = "action_rel"
        plan["units"] = "action units (non-metric or unproven) -> relative threshold of the median non-zero step"
    if plan["method"] == "state" and plan["g_range_state"] < 1e-6:
        plan["state_grip"] = False
    return plan
