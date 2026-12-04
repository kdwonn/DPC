#!/usr/bin/env python3
"""Keep ranges: the rows of every episode that training windows may use, after idle stretches are cut.

Input: the u80 stats directory written by ``scripts/compute_oxe_action_stats.py --action-space u80`` (canonical caches,
per-spec stats and group stats). Output: one keep file per spec, read by ``data.keep_ranges: true`` and by
``compute_oxe_action_stats.py --from-cache``.

The rule:
  * A row MOVES if any of
      - an arm's end-effector speed >= 2 cm/s or rotation rate >= 5 deg/s (each arm on its own);
      - a gripper aperture rate >= 0.05 x the spec's q01-q99 aperture range per second;
      - a dexterous-hand joint rate >= 0.05 x that joint's q01-q99 range per second;
      - AgiBot base: a non-zero command (action base_vx / base_wz), or odometry speed >= 2 cm/s or turn rate >= 5 deg/s.
    Every rate is averaged over a centred window of about 0.5 s. Single-arm and RoboCasa caches use
    filter_protocol.cache_rates with the signals chosen by measure_oxe.source_plan.
  * IDLE runs (consecutive non-moving rows) of >= ``--idle-cut-seconds`` (default 1.0 s) are cut anywhere in the
    episode; shorter idle gaps are kept. ``--idle-cut-seconds inf`` cuts none (used for RoboTwin).
  * An episode that loses more than 70 % of its frames is dropped whole.
  * AgiBot: rows from the first to the last labelled step are kept, and outside that span the rows where the base
    moves; the rest of the unlabelled lead-in / lead-out is trimmed.
  * DROID (any spec with nonidle_ranges): the ranges and blacklist of compute_droid_nonidle_ranges.py are used as is.
  * Spec blacklists, data/specs/video_audit_1010.json and data/specs/camera_audit_1010.json exclude whole episodes.
  * RoboCOIN rows labelled "abnormal" in subtask_annotation: an episode labelled abnormal end to end is excluded, an
    abnormal lead-in (starting at row 0) is cut, every other abnormal row is kept.

Window starts are counted with the delta_indices and the tail padding of ``--window-config`` (default
configs/data/oxe_u80.yaml, composed by Hydra with its defaults); ``--video-deltas`` / ``--action-deltas`` /
``--tail-pad`` replace them. The counts are a report: they do not change the keep files.

Outputs:
  <keep-dir>/<spec>.json   {"<episode_index>": [[start, end], ...]} (end exclusive); a dropped or excluded episode has
                           no entry, and the loader skips it
  <keep-dir>/_header.json  rule, window rule, inputs and the fingerprint of every cache the ranges were computed on
  <out>/per_spec/<spec>.json, <out>/summary.json, <out>/summary.txt   frame, hour and window-start counts

Usage (the pretraining mixture):
    python scripts/data_prep/keep_ranges.py --stats-dir $OXE_ROOT/_stats --keep-dir $OXE_STATS/keep \\
        --out $OUTPUT_DIR/keep_ranges --robocoin-root $OXE_ROOT/robocoin/v3 --workers 16 \\
        --video-deltas 0:65:4 --action-deltas 0:64 --tail-pad --tail-pad-min-rows 17
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO, REPO / "scripts", HERE):
    sys.path.insert(0, str(_p))

import filter_protocol as FP  # noqa: E402
import measure_oxe as M  # noqa: E402

from data.oxe_specs import ALL_SPECS, resolve_root, select_specs, stats_group_of  # noqa: E402

STATS = Path(".")                   # --stats-dir; set in main(), read by the forked workers
DATASETS = ("gam_all", "robocoin_all", "agibot_all", "agibot_dex_all")
WINDOW_CONFIG = REPO / "configs/data/oxe_u80.yaml"
VIDEO_AUDIT = REPO / "data/specs/video_audit_1010.json"      # episodes with broken videos
CAMERA_AUDIT = REPO / "data/specs/camera_audit_1010.json"    # episodes whose camera keys do not follow the registry

V_THR = 0.02                        # m/s, per arm
W_THR = math.radians(5.0)           # rad/s, per arm
G_THR = 0.05                        # fraction of the aperture's q01-q99 range per second
H_THR = 0.05                        # fraction of the joint's q01-q99 range per second
BASE_V_THR = 0.02                   # m/s, odometry forward speed
BASE_W_THR = math.radians(5.0)      # rad/s, odometry turn rate
CMD_EPS = 1e-3                      # |base command| above this = non-zero
IDLE_CUT_S = 1.0                    # --idle-cut-seconds
DROP_REMOVED_GT = 0.70              # dropped when 10 * kept < 3 * length
PARKED_FRAC = 0.10                  # spec range < this x the group's range: the part is parked, the group range is used
MIN_RANGE = 1e-6                    # spec and group range both below: the term is off (constant column)
CAP = FP.CAP
CHUNK_ROWS = 2_000_000
THR = {"v": V_THR, "w": W_THR, "g": G_THR, "hand": H_THR}

# Per-row labels: every frame of the cache gets exactly one.
LAB_KEPT, LAB_TRIM, LAB_LEAD, LAB_MID, LAB_TRAIL, LAB_DROP, LAB_EXCL, LAB_ABN = range(8)
LABELS = range(8)
EXCL_NAMES = {1: "excluded_blacklist", 2: "excluded_video_audit", 3: "excluded_no_range", 4: "excluded_camera_audit",
              5: "excluded_abnormal"}
REASONS = ("excluded_blacklist", "excluded_video_audit", "excluded_camera_audit", "excluded_abnormal",
           "excluded_no_range", "agibot_unlabelled_trim", "abnormal_lead",
           "idle_lead", "idle_mid", "idle_trail", "drop_no_kept_row", "drop_70")


def _rule() -> dict:
    """The rule in words, written to the keep header."""
    return {
        "moving": {"arm_speed_mps": V_THR, "arm_rot_degps": 5.0, "gripper_range_frac_per_s": G_THR,
                   "hand_joint_range_frac_per_s": H_THR, "agibot_base_cmd_abs_gt": CMD_EPS,
                   "agibot_odom_speed_mps": BASE_V_THR, "agibot_odom_turn_degps": 5.0},
        "smoothing": "centred mean over m = max(2, int(0.5 fps + 0.5)) row-to-row intervals, clipped at the episode "
                     "ends (filter_protocol.wmean); odometry and command are per row",
        "range": "per spec: q99 - q01 of the state column in u80/<spec>.json; below "
                 f"{PARKED_FRAC} x the group's range the group range is used; both below {MIN_RANGE}: the term is off",
        "idle_cut": ({"seconds": IDLE_CUT_S, "rows": "max(2, ceil(seconds * fps))", "where": "lead / mid / trail"}
                     if math.isfinite(IDLE_CUT_S) else
                     {"seconds": "off", "rows": "none: no idle run is cut (--idle-cut-seconds inf)",
                      "where": "nowhere"}),
        "keep_run_min_rows": 0,
        "episode_drop": f"removed > {DROP_REMOVED_GT:.0%} of the episode's frames (10 kept < 3 length), every "
                        "reason counted",
        "agibot": "keep [first, last] labelled row and, outside it, every row whose base term moves; idle runs found "
                  "on the full episode",
        "droid": "nonidle_ranges + blacklist as they are",
        "robocoin_abnormal": "episodes labelled abnormal end to end are excluded; an abnormal lead-in from row 0 is "
                             "cut; other abnormal rows are kept",
        "legacy_sources": "arm / openwam_robocasa caches: filter_protocol.cache_rates + measure_oxe.source_plan + "
                          "filter_protocol.static_flags",
    }


def cut_rows(fps: float, seconds: float) -> int:
    if not math.isfinite(seconds):    # --idle-cut-seconds inf: no idle run is ever this long
        return int(np.iinfo(np.int64).max)
    return max(2, int(math.ceil(seconds * float(fps) - 1e-9)))


# ----------------------------------------------------------------------------- #
# Window rule (data.lerobot_mixture.Source._build_valid)                        #
# ----------------------------------------------------------------------------- #


def parse_deltas(tokens: Any) -> list[int]:
    """A CLI delta list: ints, comma lists and Python ranges ``start:stop[:step]`` (stop exclusive), mixed freely:
    ``0:65:4`` = 0, 4, ..., 64; ``0:64`` = 0 ... 63; ``0,1,2`` or ``0 1 2``."""
    out: list[int] = []
    for tok in tokens if isinstance(tokens, (list, tuple)) else [tokens]:
        for part in str(tok).split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                r = [int(x) for x in part.split(":")]
                if len(r) not in (2, 3):
                    raise ValueError(f"delta range {part!r}: start:stop[:step]")
                out += list(range(*r))
            else:
                out.append(int(part))
    if not out:
        raise ValueError(f"empty delta list {tokens!r}")
    return out


def compose_config(path: Path) -> dict:
    """``path`` composed by Hydra as the loader sees it: its ``defaults`` chain merged in, as a plain dict with
    interpolations left unresolved (they are not needed here). A bare default name resolves next to ``path``."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    path = Path(path).resolve()
    with initialize_config_dir(config_dir=str(path.parent), version_base=None):
        cfg = compose(config_name=path.stem)
    return OmegaConf.to_container(cfg, resolve=False)


def window_rule(path: Path = WINDOW_CONFIG, video: list[int] | None = None, action: list[int] | None = None,
                tail_pad: bool | None = None, tail_pad_min_rows: int | None = None) -> dict:
    """The window rule: the delta_indices of the composed ``path``'s modality_configs (``video`` / ``action`` replace
    that modality's) and the tail-pad switch (None = the composed config's ``tail_pad`` / ``tail_pad_min_rows``,
    defaults chain included; absent = off). Under tail_pad every delta must be >= 0 and
    2 <= tail_pad_min_rows <= max_delta + 1 ."""
    path = Path(path)
    cfg = compose_config(path)
    mc = cfg["modality_configs"]
    d = {m: [int(x) for x in mc[m]["delta_indices"]] for m in ("video", "state", "action")}
    cli = []
    for mod, v in (("video", video), ("action", action)):
        if v is not None:
            d[mod] = [int(x) for x in v]
            cli.append(mod)
    all_d = d["video"] + d["state"] + d["action"]
    tp = cfg.get("tail_pad", False) if tail_pad is None else tail_pad
    if not isinstance(tp, bool):
        raise ValueError(f"{path}: tail_pad must be a bool, got {tp!r}")
    try:
        rel = str(path.resolve().relative_to(REPO))
    except ValueError:
        rel = str(path.resolve())
    win = {"config": rel, "deltas": d, "deltas_from_cli": cli, "min_delta": min(all_d), "max_delta": max(all_d),
           "max_action_delta": max(d["action"]), "tail_pad": tp, "tail_pad_from": "config" if tail_pad is None else "cli",
           "tail_pad_min_rows": None}
    if tp:
        mr = cfg.get("tail_pad_min_rows") if tail_pad_min_rows is None else tail_pad_min_rows
        if mr is None or isinstance(mr, bool) or int(mr) != mr:
            raise ValueError(f"tail_pad needs an integer tail_pad_min_rows (17 on the 65-row u80 window), got {mr!r}")
        if min(all_d) < 0:
            raise ValueError(f"tail_pad needs every delta >= 0 (the window starts at its base row), min {min(all_d)}")
        if not 2 <= int(mr) <= win["max_delta"] + 1:
            raise ValueError(f"tail_pad_min_rows {int(mr)} outside [2, max delta + 1 = {win['max_delta'] + 1}]")
        win["tail_pad_min_rows"] = int(mr)
    return win


def base_bounds(L, k_tail: int, win: dict):
    """(lo0, hi0[...]) of _build_valid: valid bases lo0 <= t < hi0 (hi0 <= lo0: none)."""
    L = np.asarray(L, np.int64)
    lo0 = max(0, -int(win["min_delta"]))
    hi0 = L - int(win["max_delta"])
    if int(k_tail) > 0:
        hi0 = np.minimum(hi0, L - (int(k_tail) + int(win["max_action_delta"])))
    return lo0, hi0


def pad_last_base(L, e, k_tail: int, win: dict) -> np.ndarray:
    """The last valid base of a kept run ending at ``e`` (exclusive; clipped to the episode) under the tail-pad rule: in a run [s, e) of an episode of L rows whose last k rows carry no action target, base b is valid iff
    s <= b, b + m <= e and b + m - 1 <= L - k (m = tail_pad_min_rows): its first m rows lie inside the run and its
    first m - 1 action rows before L - k. So the bases are s ... min(e - m, L - k - m + 1); the rest of the window
    is padding (inputs continue / repeat, the loss leaves it out).

    m = 17 on the 65-row u80 window makes latent 1 (last raw frame at video delta 16) and its 16 actions real. Frame 0
    is given clean and carries no latent loss, so a window that is real only at frame 0 trains nothing."""
    m = int(win["tail_pad_min_rows"])
    L = np.asarray(L, np.int64)
    return np.minimum(np.minimum(np.asarray(e, np.int64), L) - m, L - int(k_tail) - m + 1)


def windows_total(L, k_tail: int, win: dict) -> np.ndarray:
    if win.get("tail_pad"):                 # the whole episode is the one run [0, L)
        L = np.asarray(L, np.int64)
        return windows_in_runs(L, np.zeros_like(L), L, k_tail, win)
    lo0, hi0 = base_bounds(L, k_tail, win)
    return np.maximum(hi0 - lo0, 0)


def windows_in_runs(L_run, s, e, k_tail: int, win: dict) -> np.ndarray:
    """Window starts inside each kept run [s, e) of an episode of length L_run (one value per run): the no-pad rule
    of _build_valid, or under ``win["tail_pad"]`` the tail-pad rule (pad_last_base)."""
    if win.get("tail_pad"):
        return np.maximum(pad_last_base(L_run, e, k_tail, win) - np.asarray(s, np.int64) + 1, 0)
    lo0, hi0 = base_bounds(L_run, k_tail, win)
    lo = np.maximum(np.asarray(s, np.int64) - int(win["min_delta"]), lo0)
    hi = np.minimum(np.asarray(e, np.int64) - int(win["max_delta"]), hi0)
    return np.maximum(hi - lo, 0)


def window_text(w: dict) -> str:
    """The window line of summary.txt."""
    d = w["deltas"]
    if not w.get("tail_pad"):
        return (f"window: {w['config']} video {d['video'][-1]}, action 0...{w['max_action_delta']}: a base needs rows "
                f"t ... t + {w['max_delta']} in ONE kept run")
    m = int(w["tail_pad_min_rows"])
    cli = f" (CLI: {' / '.join(w['deltas_from_cli'])} deltas)" if w.get("deltas_from_cli") else ""
    return (f"window: {w['config']}{cli} video {d['video'][0]} ... {d['video'][-1]} ({len(d['video'])} frames), action "
            f"{min(d['action'])} ... {w['max_action_delta']}; TAIL PAD (m = {m}): a base t needs rows t ... t + {m - 1} "
            f"in ONE kept run and t + {m - 1} <= length - action_tail_invalid; rows past the run end are padding")


# ----------------------------------------------------------------------------- #
# Motion flags                                                                  #
# ----------------------------------------------------------------------------- #


def _q(stats: dict, block: str, which: str, n: int) -> np.ndarray:
    v = ((stats.get(block) or {}).get(which)) or [0.0] * n
    return np.asarray([np.nan if x is None else float(x) for x in v], np.float64)


def part_range(spec_rng: float, group_rng: float) -> tuple[float | None, str]:
    s = float(spec_rng) if np.isfinite(spec_rng) else 0.0
    g = float(group_rng) if np.isfinite(group_rng) else 0.0
    if s >= MIN_RANGE and s >= PARKED_FRAC * g:
        return s, "spec"
    if g >= MIN_RANGE:
        return g, "group (parked in this spec)"
    return None, "off (constant)"


def bimanual_plan(meta: dict, stats: dict, gstats: dict) -> dict:
    """Columns (located by the cache meta's state_names / action_names) and ranges of a bimanual spec."""
    sn, an = list(meta["state_names"]), list(meta["action_names"])
    si, ai = {n: i for i, n in enumerate(sn)}, {n: i for i, n in enumerate(an)}
    sw = len(sn)
    sq01, sq99 = _q(stats, "state", "q01", sw), _q(stats, "state", "q99", sw)
    gq01, gq99 = _q(gstats, "state", "q01", sw), _q(gstats, "state", "q99", sw)
    arms = [([si[f"{t}_{c}"] for c in "xyz"], [si[f"{t}_r6_{k}"] for k in range(6)]) for t in ("armA", "armB")]
    h = int(meta.get("hand_dof") or 0)
    cols = ([si["armA_aperture"], si["armB_aperture"]] if h == 0
            else [si[f"{t}_j{k}"] for t in ("handA", "handB") for k in range(h)])
    parts, terms = [], []
    for c in cols:
        r, how = part_range(sq99[c] - sq01[c], gq99[c] - gq01[c])
        parts.append({"col": sn[c], "spec_range": float(sq99[c] - sq01[c]), "group_range": float(gq99[c] - gq01[c]),
                      "range_used": r, "how": how})
        if r is not None:
            terms.append((c, r))
    base = None
    if meta.get("has_base"):
        base = {"odom": (si["base_fwd_speed"], si["base_turn_rate"]), "cmd": [ai["base_vx"], ai["base_wz"]]}
    desc = ["v, w: per arm, state xyz + rot6d (armA = left, armB = right)",
            f"{'g: gripper aperture' if h == 0 else f'hand: {2 * h} joint positions'} / range "
            f"({sum(p['how'] != 'spec' for p in parts)} part(s) not on the spec's own range)"]
    if base:
        desc.append("base: |state 77| odometry speed, |state 79| turn rate, any |action base_vx, base_wz| > "
                    f"{CMD_EPS} in the window")
    return {"arms": arms, "kind": "g" if h == 0 else "hand", "terms": terms, "parts": parts, "base": base,
            "desc": desc}


def bimanual_flags(S: np.ndarray, A: np.ndarray, seg, fps: float, P: dict, m: int):
    """(idle [n], {term: moving [n]}) of a bimanual chunk."""
    rates: dict[str, list] = {"v": [], "w": []}
    for xyz, r6 in P["arms"]:
        rates["v"].append(FP.idiff(S[:, xyz], seg) * fps)
        rates["w"].append(FP.rot_rate_cols(M.rot6d_cols(np.asarray(S[:, r6], np.float64)), seg, fps))
    if P["terms"]:
        rates[P["kind"]] = [FP.idiff(S[:, c], seg) * fps / r for c, r in P["terms"]]
    W = FP.windowed(rates, seg, m, {k: CAP * THR[k] for k in rates})
    arms_moving = (W["v"] >= V_THR) | (W["w"] >= W_THR)
    zero = np.zeros(seg.n, bool)
    terms = {"grip": W["g"] >= G_THR if "g" in W else zero, "hand": W["hand"] >= H_THR if "hand" in W else zero,
             "base": zero}
    if P["base"]:
        f, t = P["base"]["odom"]
        bv = np.minimum(np.nan_to_num(np.abs(np.asarray(S[:, f], np.float64)), nan=CAP), CAP * BASE_V_THR)
        bw = np.minimum(np.nan_to_num(np.abs(np.asarray(S[:, t], np.float64)), nan=CAP), CAP * BASE_W_THR)
        cmd = (np.abs(np.asarray(A[:, P["base"]["cmd"]], np.float64)) > CMD_EPS).any(1).astype(np.float64)
        terms["base"] = ((FP.wmean(bv, seg, m, rows=True) >= BASE_V_THR)
                         | (FP.wmean(bw, seg, m, rows=True) >= BASE_W_THR)
                         | (FP.wmean(cmd, seg, m, rows=True) > 1e-9))
    moving = arms_moving | terms["grip"] | terms["hand"] | terms["base"]
    return ~moving, terms


def legacy_flags(S: np.ndarray, A: np.ndarray, seg, fps: float, plan: dict, a_g_range: float, m: int):
    """The static flag of a single-arm or RoboCasa cache (filter_protocol)."""
    rates, used = FP.cache_rates(plan, S, A, seg, fps, a_g_range)
    W = FP.windowed(rates, seg, m, FP.caps_for(rates))
    idle = FP.static_flags(W)
    return idle, {"base": np.zeros(seg.n, bool)}, used


# ----------------------------------------------------------------------------- #
# Keep pass                                                                     #
# ----------------------------------------------------------------------------- #


def pre_labels(n: int, span: np.ndarray | None = None, cut: np.ndarray | None = None) -> np.ndarray | None:
    """Per-row labels of the removals decided before the runs, for keep_pass: rows outside ``span`` = LAB_TRIM
    (AgiBot), ``cut`` rows = LAB_ABN (RoboCOIN abnormal lead-in), 0 = none; None when neither applies."""
    if span is None and cut is None:
        return None
    pre = np.zeros(n, np.int8)
    if span is not None:
        pre[~np.asarray(span, bool)] = LAB_TRIM
    if cut is not None:
        pre[np.asarray(cut, bool) & (pre == 0)] = LAB_ABN
    return pre


def keep_pass(idle: np.ndarray, seg, n_cut: int, cons_ep: np.ndarray, pre: np.ndarray | None = None,
              drop: bool = True) -> dict:
    """The rule on one chunk: cut idle runs >= n_cut rows (runs on the full episode), remove the ``pre`` rows (per-row
    LAB_* of a removal decided before the runs, 0 = none: the AgiBot unlabelled trim, the RoboCOIN abnormal lead-in;
    pre_labels), drop episodes keeping < 30 % (every removal counted). ``cons_ep`` False = already excluded (every
    row labelled excluded). Returns the row keep mask and per-episode counts of every row label (a pre-removed row
    keeps its pre label, also in a dropped episode)."""
    n = seg.n
    L = seg.ep_len
    ep_id = seg.ep_id
    keep_idle = M.apply_rule(np.asarray(idle, bool), ep_id, int(n_cut), 0)
    cons = cons_ep[ep_id]
    pre = np.zeros(n, np.int8) if pre is None else np.asarray(pre, np.int8)
    sp = pre == LAB_KEPT
    keep0 = keep_idle & sp & cons
    kept0 = np.add.reduceat(keep0.astype(np.int64), seg.ep_start)
    dropped = (cons_ep & (10 * kept0 < 3 * L)) if drop else np.zeros(len(L), bool)
    keep = keep0 & ~dropped[ep_id]
    kept = np.add.reduceat(keep.astype(np.int64), seg.ep_start)
    surv = cons_ep & ~dropped & (kept > 0)
    big = np.int64(1) << 40
    first = np.minimum.reduceat(np.where(keep, seg.pos, big), seg.ep_start)
    last = np.maximum.reduceat(np.where(keep, seg.pos, -1), seg.ep_start)
    lab = np.full(n, LAB_KEPT, np.int8)
    lab[~cons] = LAB_EXCL
    lab[cons & ~sp] = pre[cons & ~sp]
    rm = cons & sp & ~keep
    rs = rm & surv[ep_id]
    lead = rs & (seg.pos < first[ep_id])
    trail = rs & (seg.pos > last[ep_id])
    lab[lead] = LAB_LEAD
    lab[trail] = LAB_TRAIL
    lab[rs & ~lead & ~trail] = LAB_MID
    lab[rm & ~surv[ep_id]] = LAB_DROP
    cnt = {k: np.add.reduceat((lab == k).astype(np.int64), seg.ep_start) for k in LABELS}
    norun = cons_ep & ~surv & (kept0 == 0)
    d70 = cons_ep & ~surv & (kept0 > 0)
    return {"keep": keep, "kept": kept, "cnt": cnt, "surv": surv, "norun": norun, "d70": d70}


def keep_runs(keep: np.ndarray, seg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kept runs as (chunk episode id, start, end) in episode positions, end exclusive."""
    ep, s, e, v = seg_runs(keep, seg)
    k = v.astype(bool)
    return ep[k], s[k], e[k]


def seg_runs(values: np.ndarray, seg):
    """Runs of equal values inside episodes: (chunk episode id, start, end, value), positions in the episode."""
    values = np.asarray(values)
    n = values.size
    brk = np.ones(n, bool)
    if n > 1:
        brk[1:] = (values[1:] != values[:-1]) | (seg.ep_id[1:] != seg.ep_id[:-1])
    st = np.flatnonzero(brk)
    ln = np.diff(np.append(st, n))
    return seg.ep_id[st], seg.pos[st], seg.pos[st] + ln, values[st]


def agibot_span(step: np.ndarray, seg) -> tuple[np.ndarray, np.ndarray]:
    """(span [n], has_label [E]): rows from the first to the last row with step >= 0, per episode."""
    lab = np.asarray(step) >= 0
    big = np.int64(1) << 40
    first = np.minimum.reduceat(np.where(lab, seg.pos, big), seg.ep_start)
    last = np.maximum.reduceat(np.where(lab, seg.pos, -1), seg.ep_start)
    span = (seg.pos >= first[seg.ep_id]) & (seg.pos <= last[seg.ep_id])
    return span, last >= 0


def abnormal_cuts(ab: np.ndarray, lab: np.ndarray, seg) -> tuple[np.ndarray, np.ndarray]:
    """The RoboCOIN "abnormal" rule on per-row flags: ``ab`` = abnormal in any slot, ``lab`` = carries a real step or
    'static' label. Returns (whole [E], lead [n]):
      * whole: abnormal rows and no other labelled row (labelled abnormal end to end) -> the episode is excluded;
      * lead: in the other episodes whose row 0 is abnormal, the rows before the first non-abnormal row -> cut.
    Abnormal rows anywhere else stay."""
    ab = np.asarray(ab, bool)
    other = np.asarray(lab, bool) & ~ab
    n_ab = np.add.reduceat(ab.astype(np.int64), seg.ep_start)
    whole = (n_ab > 0) & (np.add.reduceat(other.astype(np.int64), seg.ep_start) == 0)
    led = ab[seg.ep_start] & ~whole
    end = np.minimum.reduceat(np.where(ab, seg.L, seg.pos), seg.ep_start)      # first non-abnormal row
    lead = led[seg.ep_id] & (seg.pos < end[seg.ep_id])
    return whole, lead


def ranges_mask(seg, epi: np.ndarray, cons_ep: np.ndarray, ranges: dict) -> np.ndarray:
    ref = np.zeros(seg.n, bool)
    for k in np.flatnonzero(cons_ep):
        for s, e in ranges.get(int(epi[k]), ()):
            a, b = max(int(s), 0), min(int(e), int(seg.ep_len[k]))
            if b > a:
                ref[seg.ep_start[k] + a: seg.ep_start[k] + b] = True
    return ref


# ----------------------------------------------------------------------------- #
# One spec                                                                      #
# ----------------------------------------------------------------------------- #


def family_of(spec) -> str:
    if spec.nonidle_ranges:
        return "droid"
    return {"open_x_embodiment": "oxe", "mimicgen": "mimicgen", "robocasa365": "robocasa", "robocoin": "robocoin",
            "agibot": "agibot", "agibot_dex": "agibot_dex"}.get(spec.source, spec.source)


def _read(arr, start: np.ndarray, length: np.ndarray) -> np.ndarray:
    if len(start) > 1 and np.all(start[1:] == start[:-1] + length[:-1]):
        return np.asarray(arr[int(start[0]): int(start[0] + length.sum())])
    return np.concatenate([np.asarray(arr[int(s): int(s + n)]) for s, n in zip(start, length, strict=True)])


def _write_json(path: Path, obj: Any, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":")) if compact
                   else json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    tmp.replace(path)


def _add(acc: dict, key: str, v) -> None:
    acc[key] = acc.get(key, 0) + (float(v) if isinstance(v, float) else int(v))


def _norm_label(t: Any) -> str:
    return str(t).strip().strip(".").strip().lower()


def fill_subtask_flags(flags: dict, read: np.ndarray, ep: np.ndarray, fr: np.ndarray, sub: np.ndarray, ids: dict,
                       pos_of: dict[int, int], off: np.ndarray) -> int:
    """One data file's subtask_annotation rows -> the cache-row flags of the episodes in ``pos_of`` ({episode_index:
    position}): sorted by (episode, frame) to line up with the cache rows, each episode written at its cache offset
    ``off[k]``. A row is <kind> when any slot holds one of ``ids[kind]``. An episode whose row count differs from its
    cache length is left unread (flags False) and counted: returns that count."""
    if not len(ep):
        return 0
    order = np.lexsort((fr, ep))
    ep = ep[order]
    sub = np.asarray(sub)[order].reshape(len(order), -1)
    fl = {k: (np.isin(sub, v).any(1) if len(v) else np.zeros(len(ep), bool)) for k, v in ids.items()}
    cuts = np.flatnonzero(np.diff(ep)) + 1
    mismatch = 0
    for lo, hi in zip(np.r_[0, cuts].tolist(), np.r_[cuts, len(ep)].tolist(), strict=True):
        k = pos_of.get(int(ep[lo]))
        if k is None:
            continue
        if read[k]:
            raise ValueError(f"episode {int(ep[lo])} found in two data files")
        if hi - lo != int(off[k + 1] - off[k]):
            mismatch += 1
            continue
        for kind, v in fl.items():
            flags[kind][off[k]: off[k + 1]] = v[lo:hi]
        read[k] = True
    return mismatch


def robocoin_subtask_rows(root: Path, epi: np.ndarray, L: np.ndarray, need: np.ndarray) -> dict:
    """The raw subtask_annotation labels of a RoboCOIN repo on the spec's cache rows (episodes in ``epi`` order, ``L``
    rows each, concatenated), read once before the keep pass. ``flags`` =
    {"abnormal", "static", "real"} [sum L] bool, or None when the repo has no label to act on (``status`` says why);
    a row is abnormal / static when any slot maps to that text (strip, strip '.', lower), real when any slot holds a
    real step label (compute_oxe_action_stats.clean_step_text). Only the ``need`` episodes (not excluded for another
    reason) are read; one that is missing from the data files or whose row count differs from its cache length keeps
    flags False (its abnormal rows stay) and is counted (episodes_not_found / episodes_length_mismatch)."""
    import pyarrow.parquet as pq
    from compute_oxe_action_stats import arrow_matrix, clean_step_text, load_subtask_vocab

    from data.lerobot_mixture import load_v3_meta_narrow

    out: dict[str, Any] = {"root": str(root), "flags": None}
    info = json.loads((root / "meta/info.json").read_text())
    if "subtask_annotation" not in (info.get("features") or {}):
        out["status"] = "no subtask_annotation column"
        return out
    if not (root / "annotations/subtask_annotations.jsonl").is_file():
        out["status"] = "no annotations/subtask_annotations.jsonl"
        return out
    vocab = load_subtask_vocab(root)
    ids = {"abnormal": np.asarray(sorted(i for i, t in vocab.items() if _norm_label(t) == "abnormal"), np.int64),
           "static": np.asarray(sorted(i for i, t in vocab.items() if _norm_label(t) == "static"), np.int64),
           "real": np.asarray(sorted(i for i, t in vocab.items() if i >= 0 and clean_step_text(t) is not None),
                              np.int64)}
    out.update(abnormal_ids=ids["abnormal"].tolist(), static_ids=ids["static"].tolist(), vocab_size=len(vocab))
    if not len(ids["abnormal"]) and not len(ids["static"]):
        out["status"] = "vocabulary has no abnormal / static label"
        return out
    off = np.r_[0, np.cumsum(L)].astype(np.int64)
    flags = {k: np.zeros(int(off[-1]), bool) for k in ids}
    read = np.zeros(len(epi), bool)
    pos_of = {int(epi[k]): int(k) for k in np.flatnonzero(need)}
    _, eps_df, _ = load_v3_meta_narrow(root, [])
    files = sorted({str(root / info["data_path"].format(chunk_index=int(c), file_index=int(f)))
                    for c, f in zip(eps_df["data/chunk_index"], eps_df["data/file_index"], strict=True)})
    mismatch = 0
    for f in files:
        t = pq.read_table(f, columns=["episode_index", "frame_index", "subtask_annotation"], use_threads=False)
        ep = arrow_matrix(t, "episode_index", np.int64)[:, 0]
        fr = arrow_matrix(t, "frame_index", np.int64)[:, 0]
        sub = arrow_matrix(t, "subtask_annotation", np.int64)
        del t
        mismatch += fill_subtask_flags(flags, read, ep, fr, sub, ids, pos_of, off)
    out.update(flags=flags, read=read, episodes_length_mismatch=mismatch,
               episodes_not_found=int((np.asarray(need, bool) & ~read).sum()) - mismatch, status="ok")
    return out


def process_spec(name: str, cfg: dict) -> dict:
    """The rule on one spec's cache -> its keep file and its counts."""
    t0 = time.time()
    from data.lerobot_mixture import load_filters

    spec = ALL_SPECS[name]
    group, family = stats_group_of(spec), family_of(spec)
    win = cfg["window"]
    cdir = STATS / "canonical/u80" / name
    meta = json.loads((cdir / "meta.json").read_text())
    stats = json.loads((STATS / "u80" / f"{name}.json").read_text())
    fps = float(stats["fps"])
    m = FP.smooth_intervals(fps)
    n_cut = cut_rows(fps, IDLE_CUT_S)
    k_tail = int(meta.get("action_tail_invalid") or 0)
    eps = np.load(cdir / "episodes.npy")
    length_all = eps["length"].astype(np.int64)
    nz = length_all > 0
    epi, start, L = eps["episode_index"].astype(np.int64)[nz], eps["start"].astype(np.int64)[nz], length_all[nz]
    E = len(epi)
    ranges, blacklist = load_filters(spec, STATS, require=True)
    ranged = ranges is not None
    if ranged != bool(spec.nonidle_ranges):   # a missing / unreadable range file must never fall back to the rule
        raise ValueError(f"{name}: nonidle_ranges {spec.nonidle_ranges!r} but ranges loaded: {ranged}")
    ex = np.zeros(E, np.int8)                 # why an episode is excluded (EXCL_NAMES), 0 = considered
    if ranged:
        ex[np.asarray([not ranges.get(int(e)) for e in epi], bool)] = 3
    ex[np.isin(epi, np.asarray(sorted(cfg["camera_audit"].get(name, ())), np.int64))] = 4
    ex[np.isin(epi, np.asarray(sorted(cfg["audit"].get(name, ())), np.int64))] = 2
    ex[np.isin(epi, np.asarray(sorted(blacklist), np.int64))] = 1
    off = np.r_[0, np.cumsum(L)].astype(np.int64)        # episode k = rows off[k] ... off[k + 1] of the spec
    # RoboCOIN: the subtask labels are read before the pass, because they remove rows. A read error fails the spec.
    sub, abn_lead = None, None
    if family == "robocoin":
        sub = robocoin_subtask_rows(Path(resolve_root(spec, {"robocoin_root": cfg["robocoin_root"]})), epi, L, ex == 0)
        if sub["flags"] is not None and E:
            fl = sub["flags"]
            whole, abn_lead = abnormal_cuts(fl["abnormal"], fl["real"] | fl["static"], FP.Seg(L))
            ex[(ex == 0) & whole] = 5
    st = np.load(cdir / "state.npy", mmap_mode="r")
    act = np.load(cdir / "action.npy", mmap_mode="r")
    agibot = spec.source in ("agibot", "agibot_dex")
    step = None
    if agibot:
        if not meta.get("has_step_rows") or meta.get("steps_source") != "action_config":
            raise ValueError(f"{name}: AgiBot cache without action_config step rows (has_step_rows "
                             f"{meta.get('has_step_rows')}, steps_source {meta.get('steps_source')})")
        step = np.load(cdir / "step.npy", mmap_mode="r")
    adapter = meta.get("adapter") or stats.get("adapter")
    res: dict[str, Any] = {
        "name": name, "group": group, "family": family, "adapter": adapter, "fps": fps,
        "smooth_intervals": m, "idle_cut_rows": n_cut, "action_tail_invalid": k_tail,
        "cache_fingerprint": meta.get("fingerprint"), "stats_fingerprint": stats.get("fingerprint"),
        "cache_rows": int(meta.get("n_rows", -1)), "cache_created": meta.get("created"),
        "episodes_zero_length": int((~nz).sum()), "mode": "ranges_as_is" if ranged else "rule",
    }
    if adapter == "bimanual":
        gstats = json.loads((STATS / "u80/groups" / f"{group}.json").read_text())
        P = bimanual_plan(meta, stats, gstats)
        res["signals"], res["parts"] = P["desc"], P["parts"]

        def flags(S, A, seg):
            return bimanual_flags(S, A, seg, fps, P, m)
    else:
        plan = M.source_plan(name, stats, act, st)
        a_g_range = 1.0
        try:
            a_g_range = float(stats["action"]["q99"][6]) - float(stats["action"]["q01"][6])
            if not a_g_range > 1e-6:
                a_g_range = 1.0
        except (KeyError, IndexError, TypeError):
            pass
        res["plan"] = plan
        res["action_grip_range"] = a_g_range

        def flags(S, A, seg):
            idle, terms, res["signals"] = legacy_flags(S, A, seg, fps, plan, a_g_range, m)
            return idle, terms

    acc: dict[str, Any] = {k: 0 for k in ("episodes", "episodes_considered", "frames", "frames_considered", "kept",
                                          "episodes_kept", "episodes_dropped_no_kept_row", "episodes_dropped_70",
                                          "win_total", "win_alive", *REASONS)}
    keep_out: dict[int, list] = {}
    for k, nm in EXCL_NAMES.items():
        acc[f"episodes_{nm}"] = int((ex == k).sum())
    i = 0
    while i < E:
        j, rows = i, 0
        while j < E and (rows == 0 or rows + L[j] <= CHUNK_ROWS):
            rows += int(L[j])
            j += 1
        Lc, cons_ep = L[i:j], ex[i:j] == 0
        seg = FP.Seg(Lc)
        if ranged:                    # each range on its own, as _build_valid reads them (never merged)
            R = keep_pass(~ranges_mask(seg, epi[i:j], cons_ep, ranges), seg, 1, cons_ep, None, drop=False)
            trip = np.asarray([(int(k), int(s), int(e)) for k in np.flatnonzero(cons_ep)
                               for s, e in ranges[int(epi[i + k])]], np.int64).reshape(-1, 3)
            re_, rs_, rend = trip[:, 0], trip[:, 1], trip[:, 2]
            for k in np.flatnonzero(cons_ep):
                keep_out[int(epi[i + k])] = [[int(s), int(e)] for s, e in ranges[int(epi[i + k])]]
        else:
            S = _read(st, start[i:j], Lc)
            A = _read(act, start[i:j], Lc)
            idle, terms = flags(S, A, seg)
            del S, A
            span = None
            if agibot:                # outside the labelled span, the rows where the base moves are kept too
                span, _ = agibot_span(_read(step, start[i:j], Lc), seg)
                span = span | terms["base"]
            pre = pre_labels(seg.n, span, abn_lead[off[i]: off[j]] if abn_lead is not None else None)
            R = keep_pass(idle, seg, n_cut, cons_ep, pre, drop=True)
            re_, rs_, rend = keep_runs(R["keep"], seg)
            for k, s, e in zip(re_.tolist(), rs_.tolist(), rend.tolist(), strict=True):
                keep_out.setdefault(int(epi[i + k]), []).append([s, e])
        _add(acc, "episodes", j - i)
        _add(acc, "episodes_considered", int(cons_ep.sum()))
        _add(acc, "frames", int(Lc.sum()))
        _add(acc, "frames_considered", int(Lc[cons_ep].sum()))
        _add(acc, "kept", int(R["kept"].sum()))
        _add(acc, "episodes_kept", int(R["surv"].sum()))
        _add(acc, "episodes_dropped_no_kept_row", int(R["norun"].sum()))
        _add(acc, "episodes_dropped_70", int(R["d70"].sum()))
        for k, nm in EXCL_NAMES.items():
            _add(acc, nm, int(Lc[ex[i:j] == k].sum()))
        for nm, lab in (("agibot_unlabelled_trim", LAB_TRIM), ("abnormal_lead", LAB_ABN), ("idle_lead", LAB_LEAD),
                        ("idle_mid", LAB_MID), ("idle_trail", LAB_TRAIL)):
            _add(acc, nm, int(R["cnt"][lab].sum()))
        _add(acc, "drop_no_kept_row", int(R["cnt"][LAB_DROP][R["norun"]].sum()))
        _add(acc, "drop_70", int(R["cnt"][LAB_DROP][R["d70"]].sum()))
        _add(acc, "win_total", int(windows_total(Lc[cons_ep], k_tail, win).sum()))
        _add(acc, "win_alive", int(windows_in_runs(Lc[re_], rs_, rend, k_tail, win).sum()))
        i = j
    total = acc["kept"] + sum(acc[r] for r in REASONS)
    if total != acc["frames"]:
        raise AssertionError(f"{name}: kept + reasons = {total} != frames {acc['frames']}")
    res["acc"] = acc
    if sub is not None:
        res["subtask"] = {k: v for k, v in sub.items() if k not in ("flags", "read")}
    _write_json(Path(cfg["keep_dir"]) / f"{name}.json", {str(k): keep_out[k] for k in sorted(keep_out)}, compact=True)
    res["keep_file_episodes"] = len(keep_out)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def _md5(p: Path) -> str | None:
    if not p.is_file():
        return None
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _job(args: tuple[str, dict]) -> dict:
    name, cfg = args
    try:
        r = process_spec(name, cfg)
    except Exception as e:  # noqa: BLE001 — one spec's failure is reported, not fatal to the pool
        r = {"name": name, "error": repr(e), "traceback": traceback.format_exc()}
    _write_json(Path(cfg["out_dir"]) / "per_spec" / f"{name}.json", r)
    return r


def load_audit(path: Path) -> dict[str, list[int]]:
    raw = json.loads(Path(path).read_text())
    return {str(k): [int(e) for e in v] for k, v in (raw.get("episodes") or {}).items()}


def preflight(names: list[str]) -> list[str]:
    bad = []
    for n in names:
        cdir = STATS / "canonical/u80" / n
        sp = STATS / "u80" / f"{n}.json"
        if not (cdir / "meta.json").is_file() or not (cdir / "episodes.npy").is_file():
            bad.append(f"{n}: no u80 cache")
            continue
        if not sp.is_file():
            bad.append(f"{n}: no u80/{n}.json")
            continue
        st = json.loads(sp.read_text())
        meta = json.loads((cdir / "meta.json").read_text())
        if not st.get("fps"):
            bad.append(f"{n}: no fps in u80/{n}.json")
        if meta.get("fingerprint") != st.get("fingerprint"):
            bad.append(f"{n}: cache fingerprint {meta.get('fingerprint')} != stats {st.get('fingerprint')}")
        spec = ALL_SPECS[n]
        g = stats_group_of(spec)
        if meta.get("adapter") == "bimanual" and not (STATS / "u80/groups" / f"{g}.json").is_file():
            bad.append(f"{n}: no group stats u80/groups/{g}.json")
        # load_filters treats a missing range / blacklist file as "no filter": DROID would be re-cut by the rule and
        # an AgiBot blacklist would be ignored. Every filter file the spec names must exist.
        for what, rel in (("nonidle_ranges", spec.nonidle_ranges), ("blacklist", spec.blacklist)):
            if rel and not (STATS / rel).is_file():
                bad.append(f"{n}: {what} file {STATS / rel} missing")
    return bad

# ----------------------------------------------------------------------------- #
# Summary and driver                                                            #
# ----------------------------------------------------------------------------- #


def build_summary(results: list[dict], header: dict) -> dict:
    """Counts summed per stats group, per source family and over everything."""
    out: dict[str, dict] = {"by_group": {}, "by_family": {}, "total": {}}
    for r in results:
        if "error" in r:
            continue
        for level, key in (("by_group", r["group"]), ("by_family", r["family"]), ("total", "all")):
            a = out[level].setdefault(key, {"specs": 0, "hours": 0.0, "hours_kept": 0.0})
            a["specs"] += 1
            a["hours"] += r["acc"]["frames"] / r["fps"] / 3600.0
            a["hours_kept"] += r["acc"]["kept"] / r["fps"] / 3600.0
            for k, v in r["acc"].items():
                a[k] = a.get(k, 0) + v
    return {"header": header, **out, "errors": [{"name": r["name"], "error": r["error"]} for r in results if "error" in r]}


def report_text(summary: dict) -> str:
    def pct(x: float, n: float) -> str:
        return f"{100.0 * x / max(n, 1):.1f}"

    def line(key: str, r: dict) -> str:
        f = r["frames"]
        excl = sum(r[k] for k in EXCL_NAMES.values())
        return (f"| {key} | {r['specs']} | {r['episodes_kept']:,} / {r['episodes']:,} | {f:,} | {r['kept']:,} "
                f"({pct(r['kept'], f)}) | {r['hours']:.1f} | {r['hours_kept']:.1f} | {pct(excl, f)} | "
                f"{pct(r['agibot_unlabelled_trim'] + r['abnormal_lead'], f)} | {pct(r['idle_lead'], f)} / "
                f"{pct(r['idle_mid'], f)} / {pct(r['idle_trail'], f)} | {pct(r['drop_no_kept_row'] + r['drop_70'], f)} | "
                f"{r['win_total']:,} -> {r['win_alive']:,} ({pct(r['win_alive'], r['win_total'])}) |")

    head = ["| | specs | episodes kept / total | frames | kept (%) | hours | hours kept | excluded % | label trim % | "
            "idle lead / mid / trail % | dropped % | window starts |", "|---" * 12 + "|"]
    out = [window_text(summary["header"]["window"]), "", *head]
    for level in ("by_group", "by_family", "total"):
        out += [line(k, summary[level][k]) for k in sorted(summary[level])]
    out += [f"ERROR {e['name']}: {e['error']}" for e in summary["errors"]]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    global STATS, IDLE_CUT_S          # read by _rule() and by the forked workers
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats-dir", type=Path, required=True,
                    help="u80 stats dir with canonical/u80, u80/<spec>.json and u80/groups (the full, uncut build)")
    ap.add_argument("--keep-dir", type=Path, required=True, help="where the keep files go: <new stats dir>/keep")
    ap.add_argument("--out", type=Path, required=True, help="report dir (per_spec/, summary.json, summary.txt)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these spec names")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--robocoin-root", default=os.environ.get("ROBOCOIN_ROOT"),
                    help="RoboCOIN LeRobot v3 repos (default $ROBOCOIN_ROOT; needed for robocoin.* specs)")
    ap.add_argument("--video-audit", type=Path, default=VIDEO_AUDIT)
    ap.add_argument("--camera-audit", type=Path, default=CAMERA_AUDIT,
                    help="episodes whose camera keys do not follow the registry map (excluded_camera_audit)")
    ap.add_argument("--window-config", type=Path, default=WINDOW_CONFIG,
                    help="data config whose modality_configs give the window deltas (and tail_pad / "
                         "tail_pad_min_rows when it sets them), composed by Hydra with its defaults chain")
    ap.add_argument("--video-deltas", nargs="+", default=None,
                    help="replace the config's video delta_indices: ints, comma lists, start:stop[:step] ranges "
                         "(stop exclusive), e.g. 0:65:4")
    ap.add_argument("--action-deltas", nargs="+", default=None, help="replace the config's action delta_indices, "
                    "same syntax, e.g. 0:64")
    ap.add_argument("--tail-pad", action=argparse.BooleanOptionalAction, default=None,
                    help="count window starts under the tail-pad rule (default: the window config's tail_pad)")
    ap.add_argument("--tail-pad-min-rows", type=int, default=None,
                    help="m of the tail-pad rule (17 on the 65-row u80 window; default: the config's)")
    ap.add_argument("--idle-cut-seconds", type=float, default=IDLE_CUT_S,
                    help=f"cut idle runs of at least this many seconds (default {IDLE_CUT_S:g}); 'inf' cuts none, and "
                         "the 70 %% drop then removes nothing either")
    a = ap.parse_args(argv)
    if not (a.idle_cut_seconds > 0):
        ap.error(f"--idle-cut-seconds must be > 0 (or inf), got {a.idle_cut_seconds}")
    STATS, IDLE_CUT_S = a.stats_dir, float(a.idle_cut_seconds)
    print(f"[rule] idle cut: {'off (inf)' if not math.isfinite(IDLE_CUT_S) else f'{IDLE_CUT_S:g} s'}", flush=True)
    t0 = time.time()
    win = window_rule(a.window_config, None if a.video_deltas is None else parse_deltas(a.video_deltas),
                      None if a.action_deltas is None else parse_deltas(a.action_deltas), a.tail_pad,
                      a.tail_pad_min_rows)
    if a.tail_pad_min_rows is not None and not win["tail_pad"]:
        ap.error("--tail-pad-min-rows without the tail pad (--tail-pad, or tail_pad: true in the window config)")
    print(f"[window] {window_text(win)}", flush=True)
    names = [s.name for s in select_specs(list(a.datasets), "u80") if a.only is None or s.name in set(a.only)]
    if a.robocoin_root is None and any(ALL_SPECS[n].source == "robocoin" for n in names):
        ap.error("RoboCOIN specs need --robocoin-root (or ROBOCOIN_ROOT)")
    header = {"what": "keep ranges: rows left after the idle cut",
              "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "script": "scripts/data_prep/keep_ranges.py",
              "script_md5": _md5(Path(__file__).resolve()), "rule": _rule(), "window": win,
              "datasets": list(a.datasets), "specs": len(names), "stats_dir": str(a.stats_dir),
              "keep_dir": str(a.keep_dir), "out_dir": str(a.out), "robocoin_root": a.robocoin_root,
              "inputs": {"video_audit": str(a.video_audit), "video_audit_md5": _md5(a.video_audit),
                         "camera_audit": str(a.camera_audit), "camera_audit_md5": _md5(a.camera_audit),
                         "droid_nonidle_ranges_md5": _md5(STATS / "droid_nonidle_ranges.json"),
                         "droid_blacklist_md5": _md5(STATS / "droid_blacklist_eps.json")},
              "format": "{\"<episode_index>\": [[start, end], ...]} per spec, end exclusive, cache rows of the "
                        "episode (0 = its first row); every kept episode listed; dropped / excluded episodes absent"}
    bad = preflight(names)
    print(f"[preflight] specs {len(names)}; problems {len(bad)}", flush=True)
    for b in bad[:50]:
        print(f"  [preflight] {b}", flush=True)
    if bad:
        return 2
    a.keep_dir.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    _write_json(a.keep_dir / "_header.json", {**header, "status": "running"})
    cfg = {"keep_dir": str(a.keep_dir), "out_dir": str(a.out), "audit": load_audit(a.video_audit),
           "camera_audit": load_audit(a.camera_audit), "robocoin_root": a.robocoin_root, "window": win}
    rows = {n: int(json.loads((STATS / "canonical/u80" / n / "meta.json").read_text()).get("n_rows", 0)) for n in names}
    order = sorted(names, key=lambda n: (-rows[n], n))
    results = []
    # Import before the fork: every task forks a fresh child (maxtasksperchild=1), which would otherwise import torch
    # and pandas again for each spec.
    import compute_oxe_action_stats  # noqa: F401

    import data.lerobot_mixture  # noqa: F401
    with mp.get_context("fork").Pool(max(1, int(a.workers)), maxtasksperchild=1) as pool:
        for k, r in enumerate(pool.imap_unordered(_job, [(n, cfg) for n in order]), 1):
            results.append(r)
            if "error" in r:
                print(f"[{k}/{len(order)}] {r['name']} ERROR {r['error']}\n{r['traceback']}", flush=True)
            else:
                ac = r["acc"]
                print(f"[{k}/{len(order)}] {r['name']:<58s} kept {ac['kept']:>10,} / {ac['frames']:>10,} "
                      f"({100 * ac['kept'] / max(ac['frames'], 1):5.1f} %) win {ac['win_alive']:,}/{ac['win_total']:,} "
                      f"{r['seconds']}s  t={time.time() - t0:.0f}s", flush=True)
    header["stale_keep_files"] = sorted(p.name for p in a.keep_dir.glob("*.json")
                                        if p.name != "_header.json" and p.stem not in set(names))
    summary = build_summary(results, header)
    summary["seconds"] = round(time.time() - t0, 1)
    _write_json(a.out / "summary.json", summary)
    txt = report_text(summary)
    (a.out / "summary.txt").write_text(txt)
    print("\n" + txt, flush=True)
    header.update(status="done" if not summary["errors"] else f"done with {len(summary['errors'])} error(s)",
                  seconds=summary["seconds"],
                  spec_caches={r["name"]: {"fingerprint": r.get("cache_fingerprint"), "rows": r.get("cache_rows"),
                                           "created": r.get("cache_created"), "mode": r.get("mode"),
                                           "keep_file_episodes": r.get("keep_file_episodes")}
                               for r in sorted(results, key=lambda r: r["name"]) if "error" not in r})
    _write_json(a.keep_dir / "_header.json", header)
    print(f"keep ranges done: specs {len(results)}, errors {len(summary['errors'])}, {summary['seconds']} s", flush=True)
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
