"""RoboCOIN action-vs-state probe of one repo, imported by convert_robocoin.py (``probe_repo``).

Over up to ``n_eps`` episodes of a local LeRobot v2.1 repo it measures:
  * eef_sim_pose_action vs eef_sim_pose_state alignment: exact-equality fractions A[t]==S[t], A[t]==S[t+1],
    and the lag k in 0..5 minimising median |A_pos[t] - S_pos[t+k]|; correlation / gain of the commanded
    step (A_pos[t]-S_pos[t]) against the realised step S_pos[t+k]-S_pos[t];
  * the same for the raw joint `action` vs `observation.state` (README: actions may be derived from state);
  * gripper_open_scale ranges and action/state correlation; dex hand joint ranges;
  * Euler wraps (|dEuler| > pi between rows), position ranges per arm (frame sanity);
  * idle head / tail: leading / trailing rows with both EEFs below 1 mm/row and 0.005 rad/row and no
    gripper change, as fractions of the episode;
  * timestamp regularity (dt vs 1/fps) and the eef_velocity annotation class histogram.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd


def stack(col):
    return np.stack([np.asarray(x, dtype=np.float64) for x in col.values])


def names(feat):
    n = (feat or {}).get("names")
    if isinstance(n, dict):
        n = n.get("motors")
    return list(n or [])


def rot_wraps(r):
    d = np.abs(np.diff(r, axis=0))
    return int((d > np.pi).sum())


def lag_err(A, S, kmax=5):
    out = []
    T = len(A)
    for k in range(kmax + 1):
        if T - k < 2:
            out.append(np.nan)
            continue
        out.append(float(np.median(np.linalg.norm(A[: T - k] - S[k:], axis=-1))))
    return out


def step_corr(A, S, k):
    T = len(A)
    if T - k < 3:
        return np.nan, np.nan
    cmd = (A[: T - k] - S[: T - k]).ravel()
    real = (S[k:] - S[: T - k]).ravel()
    if cmd.std() < 1e-9 or real.std() < 1e-9:
        return np.nan, np.nan
    c = float(np.corrcoef(cmd, real)[0, 1])
    gain = float(np.dot(cmd, real) / max(np.dot(cmd, cmd), 1e-12))
    return c, gain


def idle_head_tail(S12, G2, pos_tol=1e-3, rot_tol=5e-3):
    if len(S12) < 3:
        return 0, 0
    dp = np.maximum(np.linalg.norm(np.diff(S12[:, 0:3], axis=0), axis=-1),
                    np.linalg.norm(np.diff(S12[:, 6:9], axis=0), axis=-1))
    dr = np.max(np.abs(np.diff(S12[:, [3, 4, 5, 9, 10, 11]], axis=0)), axis=-1)
    dr = np.where(dr > np.pi, 0.0, dr)
    moving = (dp > pos_tol) | (dr > rot_tol)
    if G2 is not None:
        moving |= np.max(np.abs(np.diff(G2, axis=0)), axis=-1) > 1e-2
    if not moving.any():
        return len(S12), 0
    head = int(np.argmax(moving))
    tail = int(np.argmax(moving[::-1]))
    return head, tail


def probe_repo(repo, root, n_eps):
    info = json.load(open(os.path.join(root, "meta/info.json")))
    f = info["features"]
    fps = float(info["fps"])
    files = sorted(
        os.path.join(dp, fn) for dp, _d, fns in os.walk(os.path.join(root, "data")) for fn in fns if fn.endswith(".parquet")
    )
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(files), size=min(n_eps, len(files)), replace=False).tolist())
    res = {"repo": repo, "robot_type": info.get("robot_type"), "fps": fps, "n_files": len(files), "episodes_probed": len(pick),
           "state_names": names(f.get("observation.state")), "action_names": names(f.get("action")),
           "has_sim": "eef_sim_pose_state" in f, "has_grip": "gripper_open_scale_state" in f}
    acc = {k: [] for k in ("eq_same", "eq_next", "lag", "corr1", "gain1", "corr2", "gain2", "corr3", "gain3",
                           "jeq_same", "jeq_next", "jlag", "wraps_s", "wraps_a", "head", "tail", "len", "dt_bad",
                           "g_corr", "g_min", "g_max", "posL", "posR")}
    vel_hist = {}
    hand_rng = {}
    sn, an = res["state_names"], res["action_names"]
    missing_cols = set()
    for i in pick:
        df = pd.read_parquet(files[i])
        T = len(df)
        missing_cols |= {k for k, v in f.items() if v.get("dtype") not in ("video", "image") and k not in df.columns}
        res["has_sim"] = "eef_sim_pose_state" in df.columns and "eef_sim_pose_action" in df.columns
        res["has_grip"] = "gripper_open_scale_state" in df.columns and "gripper_open_scale_action" in df.columns
        acc["len"].append(T)
        if "timestamp" in df:
            ts = df["timestamp"].to_numpy(dtype=np.float64)
            dt = np.diff(ts)
            acc["dt_bad"].append(float(np.mean(np.abs(dt - 1 / fps) > 0.25 / fps)) if len(dt) else 0.0)
        G = None
        if res["has_sim"]:
            S = stack(df["eef_sim_pose_state"])
            A = stack(df["eef_sim_pose_action"])
            acc["eq_same"].append(float(np.mean(np.all(np.abs(A - S) < 1e-6, axis=-1))))
            acc["eq_next"].append(float(np.mean(np.all(np.abs(A[:-1] - S[1:]) < 1e-6, axis=-1))) if T > 1 else np.nan)
            pos_idx = [0, 1, 2, 6, 7, 8]
            acc["lag"].append(lag_err(A[:, pos_idx], S[:, pos_idx]))
            for k in (1, 2, 3):
                c, g = step_corr(A[:, pos_idx], S[:, pos_idx], k)
                acc[f"corr{k}"].append(c)
                acc[f"gain{k}"].append(g)
            acc["wraps_s"].append(rot_wraps(S[:, [3, 4, 5, 9, 10, 11]]))
            acc["wraps_a"].append(rot_wraps(A[:, [3, 4, 5, 9, 10, 11]]))
            acc["posL"].append(S[:, 0:3].mean(0).tolist())
            acc["posR"].append(S[:, 6:9].mean(0).tolist())
            if res["has_grip"]:
                G = stack(df["gripper_open_scale_state"])
                GA = stack(df["gripper_open_scale_action"])
                acc["g_min"].append(float(min(G.min(), GA.min())))
                acc["g_max"].append(float(max(G.max(), GA.max())))
                if G.std() > 1e-6 and GA.std() > 1e-6:
                    acc["g_corr"].append(float(np.corrcoef(G.ravel(), GA.ravel())[0, 1]))
            h, t = idle_head_tail(S, G)
            acc["head"].append(h / T)
            acc["tail"].append(t / T)
        if "observation.state" in df and "action" in df:
            js = stack(df["observation.state"])
            ja = stack(df["action"])
            if js.shape == ja.shape:
                acc["jeq_same"].append(float(np.mean(np.all(np.abs(ja - js) < 1e-6, axis=-1))))
                acc["jeq_next"].append(float(np.mean(np.all(np.abs(ja[:-1] - js[1:]) < 1e-6, axis=-1))) if T > 1 else np.nan)
                arm = [j for j, n in enumerate(sn) if "arm_joint" in n]
                if arm:
                    acc["jlag"].append(lag_err(ja[:, arm], js[:, arm]))
            for side in ("left", "right"):
                for tag, arr, nm in (("s", js, sn), ("a", ja, an)):
                    idx = [j for j, n in enumerate(nm) if str(n).startswith(f"{side}_hand_joint")]
                    if idx and arr.shape[1] == len(nm):
                        lo, hi = arr[:, idx].min(0), arr[:, idx].max(0)
                        key = f"{tag}_{side}"
                        prev = hand_rng.get(key)
                        hand_rng[key] = (np.minimum(prev[0], lo), np.maximum(prev[1], hi)) if prev else (lo, hi)
            gi = [j for j, n in enumerate(sn) if "gripper" in str(n)]
            if gi and js.shape[1] == len(sn):
                res.setdefault("state_gripper_cols", [sn[j] for j in gi])
                lo, hi = js[:, gi].min(0), js[:, gi].max(0)
                prev = hand_rng.get("s_gripper_cols")
                hand_rng["s_gripper_cols"] = (np.minimum(prev[0], lo), np.maximum(prev[1], hi)) if prev else (lo, hi)
        if "eef_velocity_state" in df:
            v = stack(df["eef_velocity_state"]).astype(int).ravel()
            for val, cnt in zip(*np.unique(v, return_counts=True)):
                vel_hist[int(val)] = vel_hist.get(int(val), 0) + int(cnt)

    def med(x):
        x = [v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return round(float(np.median(x)), 4) if x else None

    out = {k: med(v) for k, v in acc.items() if k not in ("lag", "jlag", "posL", "posR")}
    for k in ("lag", "jlag"):
        if acc[k]:
            m = np.nanmedian(np.array(acc[k], dtype=np.float64), axis=0)
            out[k + "_err_by_k"] = [round(float(x), 5) for x in m]
            out[k + "_best_k"] = int(np.nanargmin(m))
    for k in ("posL", "posR"):
        if acc[k]:
            out[k + "_mean_xyz"] = [round(float(x), 3) for x in np.mean(np.array(acc[k]), axis=0)]
    out["len_s_median"] = round(float(np.median(acc["len"])) / fps, 2) if acc["len"] else None
    out["eef_velocity_hist"] = vel_hist
    out["info_columns_missing_in_parquet"] = sorted(missing_cols)
    out["hand_joint_range"] = {s: [np.round(lo, 3).tolist(), np.round(hi, 3).tolist()] for s, (lo, hi) in hand_rng.items()}
    res.update(out)
    return res
