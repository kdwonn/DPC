"""AgiBot World episode blacklists, base-motion flags and odometry check.

Writes the three files that scripts/build_mixture_specs.py (``--b3``) and scripts/data_prep/keep_ranges.py read:
``blacklist/task_<id>.json``, ``base_motion.json`` and ``odometry_alive.json``, into ``--meta-out``. The gripper
tasks are the Hugging Face mirror griffinlabs/AgiBot-World-Beta-no-torso-movement ("griffin" below); the
dexterous-hand tasks are the output of convert_dex.py. CPU only. Phases, cheapest first, each cached under
``--out/state`` so a restarted run resumes (``--resume``):

  census  meta/episodes of ALL griffin tasks + dirty lists (+ dex meta): workload sizes, full-run projection
  e       base-motion flag per task from meta/stats.json "actions.robot.velocity" (all griffin + all dex)
  a       per mp4 (task x cam x file): moov/stsz nb_frames == sum of mapped episode lengths; episodes sorted by
          from_timestamp tile the file (|from*fps - cumsum| <= 0.5, |(to-from)*fps - length| <= 0.5) and end
          inside it (round(from*fps) + length <= nb_frames)
  f       odometry alive check per episode of every moving task (griffin + dex), backward 5-row difference
  bc      seam decode (first + last frame of the first and of the last episode of every file) and the
          dirty-episode sparse decode ({0, len//2, len-1}, all 3 cams), one decoder open per file
  cf      FULL decode (every frame) of a seeded sample: dirty, clean (same-task control), clean_uniform (uniform
          over the clean episodes of ALL tasks in scope), 3 cams; plus every (b)/(c)-failed episode x failing cam
  d       blacklists {"episodes": dirty ∪ failures, "source", "reasons"} per griffin task + base_motion.json +
          odometry_alive.json (written to --meta-out)

Decoding mirrors the training loader exactly (data/lerobot_mixture.py): the decoder comes from the loader's own
``_DecoderPool.get(None, path)`` (VideoDecoder over an mmap tensor, num_ffmpeg_threads=1, seek_mode="approximate"),
frames via ``get_frames_at(indices=round(from_ts*fps) + i)``, and V3Source._frames_torchcodec's retry rule
(RuntimeError -> drop, reopen, retry once; anything else propagates). Each call is classified ok / flaky (first
attempt failed, retry ok: the clip loads) / fatal (_frames_torchcodec raises after its single retry; the clip is
lost and MixtureDataset.__getitem__ resamples another one, up to MAX_RETRIES=3, so training dies only if 4
picks in a row fail) / bad_shape / pts_mismatch (returned frame's pts is not index/fps: a silent wrong frame) /
crash (worker process died) / hang.

Meta duplicates: an episode_index can appear in several meta/episodes rows (griffin task_392 ep 59: 3 rows with
different lengths and spans). (a) and the seam lists use EVERY row (each is a real span of an mp4); everything
episode-keyed uses the loader's record (last row wins); duplicated episodes are blacklisted.

    python scripts/data_prep/agibot/griffin_check.py --griffin $OXE_ROOT/griffinlabs/AgiBot-World-Beta-no-torso-movement/tasks \
        --dex $OXE_ROOT/agibot_dex_lerobot/tasks --out <report dir> --meta-out $OXE_ROOT/agibot_meta/griffin --workers 16

``--meta-out`` must be ``agibot_meta/griffin`` beside the statistics directory ``$OXE_ROOT/_stats``: the registry names
the blacklists by the relative path ``../agibot_meta/griffin/blacklist/task_<id>.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import pickle
import random
import re
import struct
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FutTimeout
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
COMPARE_BASE = Path(__file__).resolve().parent / "odometry.py"
CAMS = ("observation.images.head", "observation.images.hand_left", "observation.images.hand_right")
SHORT = {c: c.rsplit(".", 1)[-1] for c in CAMS}
POS, ORI, VEL = "observation.states.robot.position", "observation.states.robot.orientation", "actions.robot.velocity"
EPS = 1e-6
K = 5                       # backward-difference window (rows)
LAGS = range(-15, 61)       # lag search for the odometry-vs-command correlation (rows)
FULL_CHUNK = 128            # frames per get_frames_at call in the full decode (128 x 921 KB = 118 MB)
FAILED = {"fatal", "bad_shape", "pts_mismatch", "crash", "hang", "worker_exception"}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.0f}s] {msg}", flush=True)


_SRC_RE = re.compile(r"/\S*?/src/torchcodec/\S+?:\d+:?\s*")


def fmt_exc(e: BaseException, n: int = 300) -> str:
    """Exception -> one line; torchcodec prefixes its messages with the C++ source path, which is dropped."""
    msg = re.sub(r",\s*,", ",", _SRC_RE.sub("", str(e))).replace("\n", " ")
    return f"{type(e).__name__}: {msg[:n]}"


# --------------------------------------------------------------------------------------------------------------- #
# moov/stsz parser (stdlib): the frame count of an mp4 from its container header                                  #
# --------------------------------------------------------------------------------------------------------------- #

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}


def boxes(buf, off, end):
    while off + 8 <= end:
        size, typ = struct.unpack(">I4s", buf[off:off + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", buf[off + 8:off + 16])[0]
            hdr = 16
        elif size == 0:
            size = end - off
        if size < hdr:
            return
        yield typ, off + hdr, off + size
        off += size


def sample_counts(buf, off, end, out):
    for typ, b0, b1 in boxes(buf, off, end):
        if typ in CONTAINERS:
            sample_counts(buf, b0, b1, out)
        elif typ == b"hdlr":
            out.append(("hdlr", buf[b0 + 8:b0 + 12]))
        elif typ == b"stsz":
            out.append(("n", struct.unpack(">I", buf[b0 + 8:b0 + 12])[0]))
        elif typ == b"stz2":
            out.append(("n", struct.unpack(">I", buf[b0 + 8:b0 + 12])[0]))


def frames(path):
    with open(path, "rb") as f:
        fsize = os.fstat(f.fileno()).st_size
        off = 0
        while off + 8 <= fsize:
            f.seek(off)
            h = f.read(16)
            size, typ = struct.unpack(">I4s", h[:8])
            if size == 1:
                size = struct.unpack(">Q", h[8:16])[0]
            elif size == 0:
                size = fsize - off
            if typ == b"moov":
                f.seek(off)
                buf = f.read(size)
                out = []
                sample_counts(buf, 0, len(buf), out)
                # pair each track's handler with its stsz count; keep the video track
                cur, vid = None, []
                for k, v in out:
                    if k == "hdlr":
                        cur = v
                    elif k == "n" and cur == b"vide":
                        vid.append(v)
                return (vid[0] if vid else -1), fsize
            if size < 8:
                break
            off += size
    return -1, fsize


# --------------------------------------------------------------------------------------------------------------- #
# Metadata                                                                                                        #
# --------------------------------------------------------------------------------------------------------------- #


def task_ids(root: Path) -> list[int]:
    return sorted(int(p.name.split("_")[1]) for p in root.glob("task_*") if p.is_dir())


def load_meta(tdir: Path, cams: tuple[str, ...]) -> dict:
    info = json.loads((tdir / "meta/info.json").read_text())
    files = sorted((tdir / "meta/episodes").rglob("file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no meta/episodes parquet under {tdir}")
    want = ["episode_index", "length", "data/chunk_index", "data/file_index", "episode_id"]
    for c in cams:
        want += [f"videos/{c}/{k}" for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    parts, missing = [], set()
    for f in files:
        names = set(pq.read_schema(f).names)
        cols = [c for c in want if c in names]
        missing |= {c for c in want if c not in names and c != "episode_id"}
        parts.append(pq.read_table(f, columns=cols).to_pandas())
    # stable: rows sharing an episode_index keep file order, so ep_records' last-row-wins == the loader's
    # _build_episode_records (which does not sort at all)
    df = pd.concat(parts, ignore_index=True).sort_values("episode_index", kind="stable").reset_index(drop=True)
    dup = df[df["episode_index"].duplicated(keep=False)]
    dups = {int(e): [[int(r["length"]), int(r["data/chunk_index"]), int(r["data/file_index"])] for _, r in g.iterrows()]
            for e, g in dup.groupby("episode_index")}
    return {"fps": float(info["fps"]), "info": {k: info[k] for k in ("fps", "data_path", "video_path", "total_episodes",
                                                                     "total_frames")},
            "hw": {c: tuple(info["features"][c]["shape"][:2]) for c in cams if c in info["features"]},
            "eps": df, "missing_cols": sorted(missing), "dups": dups}


def load_dirty(root: Path, removed_copy: Path, tasks: list[int]) -> tuple[dict[int, list[int]], list[str]]:
    dirty, notes = {}, []
    for t in tasks:
        p = root / f"task_{t}/meta/removed_episodes.json"
        c = removed_copy / f"task_{t}.json" if removed_copy is not None else None
        lst = None
        if p.is_file():
            d = json.loads(p.read_text())
            lst = sorted(int(e) for e in d["dirty_episodes"])
            if int(d.get("total_dirty_episodes", len(lst))) != len(lst):
                notes.append(f"task_{t}: total_dirty_episodes={d.get('total_dirty_episodes')} != len(list)={len(lst)}")
        if c is not None and c.is_file():
            lc = sorted(int(e) for e in json.loads(c.read_text())["dirty_episodes"])
            if lst is None:
                notes.append(f"task_{t}: only the saved copy has a dirty list ({len(lc)}); using it")
                lst = lc
            elif lc != lst:
                notes.append(f"task_{t}: mirror dirty list ({len(lst)}) != saved copy ({len(lc)})")
        elif lst is not None and removed_copy is not None:
            notes.append(f"task_{t}: mirror has removed_episodes.json but saved copy is missing")
        if lst is not None:
            dirty[t] = lst
    return dirty, notes


def ep_records(meta: dict) -> dict[int, dict]:
    """episode_index -> {length, data chunk/file, per cam (chunk, file, from_ts, to_ts)} (the loader's record:
    for a duplicated episode_index the LAST meta row wins, as in _build_episode_records)."""
    return {ep: rec for ep, rec in ep_rows(meta)}


def ep_rows(meta: dict) -> list[tuple[int, dict]]:
    """Every meta/episodes row as (episode_index, record), duplicates included (each is a real span of an mp4)."""
    df, out = meta["eps"], []
    cols = {c: df[c].to_numpy() for c in df.columns}
    for i in range(len(df)):
        ep = int(cols["episode_index"][i])
        rec = {"length": int(cols["length"][i]), "data": (int(cols["data/chunk_index"][i]), int(cols["data/file_index"][i])),
               "episode_id": (int(cols["episode_id"][i]) if "episode_id" in cols else -1), "videos": {}}
        for c in CAMS:
            if f"videos/{c}/chunk_index" not in cols:
                continue
            to = cols.get(f"videos/{c}/to_timestamp")
            rec["videos"][c] = (int(cols[f"videos/{c}/chunk_index"][i]), int(cols[f"videos/{c}/file_index"][i]),
                                float(cols[f"videos/{c}/from_timestamp"][i]), float(to[i]) if to is not None else None)
        out.append((ep, rec))
    return out


def video_path(root: Path, t: int, meta: dict, cam: str, chunk: int, file: int) -> str:
    return str(root / f"task_{t}" / meta["info"]["video_path"].format(video_key=cam, chunk_index=chunk, file_index=file))


# --------------------------------------------------------------------------------------------------------------- #
# Worker side: process pool with crash isolation                                                                  #
# --------------------------------------------------------------------------------------------------------------- #

_POOL = None          # the loader's _DecoderPool, one per worker process
_CB = None            # odometry.py module (lag_corr, quat_xyzw_to_rpy)
_INFLIGHT: Path | None = None


def _mark(uid: str) -> None:
    if _INFLIGHT is not None:
        try:
            _INFLIGHT.write_text(uid)
        except OSError:
            pass


def _init_decode(repo: str, inflight: str) -> None:
    global _POOL, _INFLIGHT
    sys.path.insert(0, repo)
    import torch

    torch.set_num_threads(1)
    from data.lerobot_mixture import _DecoderPool

    _POOL = _DecoderPool(4)
    _INFLIGHT = Path(inflight) / str(os.getpid())


def _init_odo(repo: str, inflight: str, cb_path: str) -> None:
    global _CB, _INFLIGHT
    sys.path.insert(0, repo)
    spec = importlib.util.spec_from_file_location("odometry", cb_path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    _CB = m
    _INFLIGHT = Path(inflight) / str(os.getpid())


def _close_decoders(path: str | None = None) -> None:
    """Remove decoders from the pool and close their mmaps (the loader never closes them; a long-lived checker
    worker opening ~1,000 files would otherwise leak one fd per file)."""
    keys = [k for k in _POOL.items if path is None or k[1] == path]
    mfs = []
    for k in keys:
        d = _POOL.items.pop(k)
        mfs.append(getattr(d, "_dpc_mmap", None))
        del d
    for mf in mfs:
        if mf is not None:
            try:
                mf.close()
            except Exception:  # noqa: BLE001  (BufferError if a view is still alive: let GC have it)
                pass


def _get_frames(path: str, indices: list[int]):
    """V3Source._frames_torchcodec, minus the permute: returns (FrameBatch, first_error or '')."""
    dec = _POOL.get(None, path)
    try:
        return dec.get_frames_at(indices=indices), ""
    except RuntimeError as e:
        first = fmt_exc(e)
        dec = None
        _close_decoders(path)                     # == _CPU_DECODERS.drop (+ close the mmap)
        dec = _POOL.get(None, path)
        return dec.get_frames_at(indices=indices), first


def _check_batch(fb, indices: list[int], hw: tuple[int, int], fps: float) -> dict:
    import torch

    data = fb.data
    shape_ok = tuple(data.shape) == (len(indices), 3, hw[0], hw[1]) and data.dtype == torch.uint8
    pts = fb.pts_seconds.double().numpy()
    dev = pts * fps - np.asarray(indices, np.float64)
    n_bad_pts = int((np.abs(dev) > 0.5).sum()) if len(dev) == len(indices) else len(indices)
    flat = 0
    if data.ndim == 4 and data.shape[0]:
        flat = int((data[:, :, ::16, ::16].float().flatten(1).std(1) < 1.0).sum())
    return {"shape_ok": bool(shape_ok), "shape": list(data.shape), "n_bad_pts": n_bad_pts,
            "max_pts_dev": float(np.abs(dev).max()) if len(dev) else 0.0,
            "pts_dev0": float(dev[0]) if len(dev) else 0.0, "flat": flat, "n": int(data.shape[0]) if data.ndim else 0}


def decode_unit(u: dict) -> list[dict]:
    """One work unit = one mp4 (cam x file) with its calls (seam / dirty3), or one (episode, cam) full decode."""
    _mark(u["uid"])
    recs = []
    path, hw, fps = u["path"], tuple(u["hw"]), u["fps"]
    try:
        for call in u["calls"]:
            t0 = time.perf_counter()
            base = {"uid": u["uid"], "task": u["task"], "cam": SHORT[u["cam"]], "chunk": u["chunk"], "file": u["file"],
                    "ep": call["ep"], "kind": call["kind"], "status": "ok", "err": "", "first_err": "",
                    "n_req": 0, "n_ok": 0, "n_bad_pts": 0, "max_pts_dev": 0.0, "pts_dev0": 0.0, "flat": 0, "shape": ""}
            if call["kind"] == "full":
                s, L = call["start"], call["length"]
                chunks = [list(range(s + i, min(s + i + FULL_CHUNK, s + L))) for i in range(0, L, FULL_CHUNK)]
            else:
                chunks = [call["idx"]]
            errs, firsts, bad_chunks = [], [], []
            for idx in chunks:
                base["n_req"] += len(idx)
                try:
                    fb, first = _get_frames(path, idx)
                except Exception as e:  # noqa: BLE001  fatal for the loader (no retry left / not a RuntimeError)
                    errs.append(fmt_exc(e))
                    if call["kind"] == "full":
                        bad_chunks.append(idx[0] - call["start"])
                    _close_decoders(path)
                    continue
                if first:
                    firsts.append(first)
                ck = _check_batch(fb, idx, hw, fps)
                del fb
                if ck["shape_ok"]:
                    base["n_ok"] += ck["n"]
                elif not base["shape"]:
                    base["shape"] = str(ck["shape"])
                base["n_bad_pts"] += ck["n_bad_pts"]
                base["flat"] += ck["flat"]
                if abs(ck["max_pts_dev"]) > abs(base["max_pts_dev"]):
                    base["max_pts_dev"] = ck["max_pts_dev"]
                if idx is chunks[0]:
                    base["pts_dev0"] = ck["pts_dev0"]
            base["n_chunks_fatal"] = len(errs)
            base["pos"] = call.get("pos", "")
            base["bad_rel"] = ""
            if errs and call["kind"] != "full":
                bad = []                                  # which of the requested frames fail, each on a fresh decoder
                for i in call["idx"]:
                    _close_decoders(path)
                    try:
                        _POOL.get(None, path).get_frames_at(indices=[i])
                    except Exception:  # noqa: BLE001
                        bad.append(i - call["idx"][0])
                base["bad_rel"] = ",".join(map(str, bad))
            elif errs:
                base["bad_rel"] = ",".join(str(c) for c in bad_chunks[:20])
            if errs:
                base["status"], base["err"] = "fatal", errs[0]
            elif base["shape"]:
                base["status"] = "bad_shape"
            elif base["n_bad_pts"]:
                base["status"] = "pts_mismatch"
            elif firsts:
                base["status"] = "flaky"
            base["first_err"] = firsts[0] if firsts else ""
            base["n_flaky_chunks"] = len(firsts)
            base["sec"] = time.perf_counter() - t0
            recs.append(base)
    finally:
        _close_decoders()
        _mark("")
    return recs


def _fixed(col, d: int) -> np.ndarray:
    a = col.combine_chunks() if hasattr(col, "combine_chunks") else col
    while hasattr(a, "flatten") and hasattr(a.type, "value_type"):
        a = a.flatten()
    v = a.to_numpy(zero_copy_only=False)
    if v.size % d:
        raise ValueError(f"column of {v.size} values is not a multiple of {d}")
    return v.reshape(-1, d)


def episode_metrics(pos: np.ndarray, quat: np.ndarray, cmd: np.ndarray, fps: float) -> tuple[dict, dict | None]:
    n = len(pos)
    fin = np.isfinite(pos).all(1) & np.isfinite(quat).all(1) & np.isfinite(cmd).all(1)
    if not fin.all():
        pos, quat, cmd = np.nan_to_num(pos), np.nan_to_num(quat), np.nan_to_num(cmd)
    nz = np.abs(cmd) > EPS
    rec = {"nonfinite_rows": int((~fin).sum()), "cmd_nonzero_frac": float(nz.any(1).mean()) if n else 0.0,
           "vx_cmd_frac": float(nz[:, 0].mean()) if n else 0.0, "w_cmd_frac": float(nz[:, 1].mean()) if n else 0.0,
           "cmd_max_vx": float(np.abs(cmd[:, 0]).max()) if n else 0.0, "cmd_max_w": float(np.abs(cmd[:, 1]).max()) if n else 0.0}
    yaw = np.unwrap(_CB.quat_xyzw_to_rpy(quat)[:, 2]) if n else np.zeros(0)
    rec["path_m"] = float(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).sum()) if n > 1 else 0.0
    rec["net_m"] = float(np.linalg.norm(pos[-1, :2] - pos[0, :2])) if n > 1 else 0.0
    rec["yaw_total_rad"] = float(np.abs(np.diff(yaw)).sum()) if n > 1 else 0.0
    rec["odom_repeat_frac"] = float((np.abs(np.diff(pos, axis=0)).max(1) < 1e-9).mean()) if n > 1 else 1.0
    commanded = rec["cmd_nonzero_frac"] > 0.01
    alive = not (commanded and rec["path_m"] < 0.01 and rec["yaw_total_rad"] < 0.01)
    rec.update(commanded=commanded, vx_commanded=rec["vx_cmd_frac"] > 0.01, w_commanded=rec["w_cmd_frac"] > 0.01, alive=alive)
    for k in ("lag_vx", "r_vx", "scale_vx", "lag_w", "r_w", "scale_w", "vx_abs_p99", "vy_abs_p99", "w_abs_p99"):
        rec[k] = float("nan")
    series = None
    if n > K + 10:
        dt = K / fps
        d = pos[K:, :2].astype(np.float64) - pos[:-K, :2].astype(np.float64)
        cy, sy = np.cos(yaw[K:]), np.sin(yaw[K:])           # R(yaw_t)^T (p_t - p_{t-K}): backward, rows <= t only
        vx = (cy * d[:, 0] + sy * d[:, 1]) / dt
        vy = (-sy * d[:, 0] + cy * d[:, 1]) / dt
        w = (yaw[K:] - yaw[:-K]) / dt
        c = cmd[K:].astype(np.float64)                        # aligned with row t
        rec["lag_vx"], rec["r_vx"], rec["scale_vx"] = _CB.lag_corr(c[:, 0], vx, LAGS)
        rec["lag_w"], rec["r_w"], rec["scale_w"] = _CB.lag_corr(c[:, 1], w, LAGS)
        rec["vx_abs_p99"] = float(np.quantile(np.abs(vx), 0.99))
        rec["vy_abs_p99"] = float(np.quantile(np.abs(vy), 0.99))
        rec["w_abs_p99"] = float(np.quantile(np.abs(w), 0.99))
        nzc = nz[K:]

        def lagged(dim: int, lag: float, r: float, commanded_dim: bool):
            # rows j of the realized series whose OWN-dim command at j - lag is non-zero (lag_corr pairs v[t+L]
            # with c[t]); only when that dim is commanded and tracks it (r >= 0.5), else the lag is noise
            if not commanded_dim or not (r >= 0.5):
                return None
            L, d = int(lag), nzc[:, dim]
            m = np.zeros(len(d), bool)
            if L >= 0:
                m[L:] = d[:len(d) - L]
            else:
                m[:len(d) + L] = d[-L:]
            return m

        series = {"vx": vx.astype(np.float32), "w": w.astype(np.float32), "cmd_nz": nzc.any(1),
                  "m_vx_lag": lagged(0, rec["lag_vx"], rec["r_vx"], rec["vx_commanded"]),
                  "m_w_lag": lagged(1, rec["lag_w"], rec["r_w"], rec["w_commanded"])}
    # weak: alive + commanded, but a commanded dim correlates < 0.5 (NaN r, i.e. a flat signal, counts as weak)
    rec["weak"] = bool(alive and commanded and ((rec["vx_commanded"] and not rec["r_vx"] >= 0.5)
                                                 or (rec["w_commanded"] and not rec["r_w"] >= 0.5)))
    # weak split: a commanded dim with r <= -0.5 (anti-correlated: a sign-convention / frame difference, or a spurious
    # match at the lag-window edge) vs merely low |r| (tiny command, slow tracking, flat odometry)
    rec["weak_neg_r"] = bool(rec["weak"] and ((rec["vx_commanded"] and rec["r_vx"] <= -0.5)
                                              or (rec["w_commanded"] and rec["r_w"] <= -0.5)))
    return rec, series


def odo_unit(u: dict) -> dict:
    """One data parquet of a moving task: per-episode odometry metrics + velocity samples for the quantiles."""
    _mark(u["uid"])
    rows, q = [], defaultdict(list)
    try:
        t0 = time.perf_counter()
        dirty = set(u.get("dirty", []))
        try:                                       # read + reshape: a failure here marks every episode of the file
            tab = pq.read_table(u["path"], columns=["episode_index", "frame_index", POS, ORI, VEL])
            epi = tab.column("episode_index").to_numpy()
            fi = tab.column("frame_index").to_numpy()
            pos, quat, cmd = _fixed(tab.column(POS), 3), _fixed(tab.column(ORI), 4), _fixed(tab.column(VEL), 2)
            if not len(pos) == len(quat) == len(cmd) == len(epi):
                raise ValueError(f"row count mismatch: epi {len(epi)} pos {len(pos)} quat {len(quat)} cmd {len(cmd)}")
            order = np.lexsort((fi, epi))
            epi, fi, pos, quat, cmd = epi[order], fi[order], pos[order], quat[order], cmd[order]
            uq, st, cnt = np.unique(epi, return_index=True, return_counts=True)
            where = {int(e): (int(s), int(c)) for e, s, c in zip(uq, st, cnt)}
        except Exception as e:  # noqa: BLE001
            for ep, length, eid in u["eps"]:
                rows.append({"src": u["src"], "task": u["task"], "episode_index": ep, "episode_id": eid, "length": length,
                             "dirty": ep in dirty, "status": "read_error", "err": fmt_exc(e)})
            return {"rows": rows, "q": {}, "n_rows": 0, "sec": time.perf_counter() - t0}
        for ep, length, eid in u["eps"]:
            base = {"src": u["src"], "task": u["task"], "episode_index": ep, "episode_id": eid, "length": length,
                    "dirty": ep in dirty, "status": "ok", "err": ""}
            if ep not in where:
                base.update(status="no_rows", rows=0)
                rows.append(base)
                continue
            s, c = where[ep]
            base["rows"] = c
            try:
                base["frame_index_ok"] = bool(np.array_equal(fi[s:s + c], np.arange(c)))
                if c != length:
                    base["status"] = "rows_ne_length"
                rec, series = episode_metrics(pos[s:s + c], quat[s:s + c], cmd[s:s + c], u["fps"])
            except Exception as e:  # noqa: BLE001  one bad episode must not take its whole file down
                base.update(status="metric_error", err=fmt_exc(e))
                rows.append(base)
                continue
            base.update(rec)
            rows.append(base)
            if series is not None and rec["alive"] and rec["commanded"]:
                m = series["cmd_nz"]
                q["vx_all"].append(series["vx"])
                q["w_all"].append(series["w"])
                q["vx_cmd"].append(series["vx"][m])
                q["w_cmd"].append(series["w"][m])
                if series["m_vx_lag"] is not None:
                    q["vx_lag"].append(series["vx"][series["m_vx_lag"]])
                if series["m_w_lag"] is not None:
                    q["w_lag"].append(series["w"][series["m_w_lag"]])
        return {"rows": rows, "q": {k: np.concatenate(v) for k, v in q.items()}, "n_rows": int(len(epi)),
                "sec": time.perf_counter() - t0}
    finally:
        _mark("")


# --------------------------------------------------------------------------------------------------------------- #
# Parent side: pool runner                                                                                        #
# --------------------------------------------------------------------------------------------------------------- #


def _new_pool(workers: int, init, initargs):
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=init, initargs=initargs)


def _kill_pool(ex) -> None:
    for p in list(getattr(ex, "_processes", {}) .values()):
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass
    ex.shutdown(wait=False, cancel_futures=True)


def _run_batch(label, todo, fn, workers, init, initargs, inflight: Path, hang_s, results, total, t0):
    for p in inflight.glob("*"):
        p.unlink(missing_ok=True)
    ex = _new_pool(min(workers, len(todo)), init, initargs)
    queue = iter(list(todo.items()))
    futs: dict = {}
    broken, hung = False, False

    def fill() -> bool:                       # keep <= 3 units per worker queued; False if the pool is broken
        while len(futs) < 3 * workers:
            nxt = next(queue, None)
            if nxt is None:
                return True
            try:
                futs[ex.submit(fn, nxt[1])] = nxt[0]
            except BrokenProcessPool:
                return False
        return True

    broken = not fill()
    last_done, next_log = time.time(), time.time() + 60
    while futs and not broken:
        done, _ = wait(set(futs), timeout=20, return_when=FIRST_COMPLETED)
        for f in done:
            uid = futs.pop(f)
            try:
                results[uid] = f.result()
                todo.pop(uid, None)
            except BrokenProcessPool:
                broken = True
            except Exception as e:  # noqa: BLE001  fn raised (bug): keep going, record it
                results[uid] = {"worker_exception": fmt_exc(e)}
                todo.pop(uid, None)
        if done:
            last_done = time.time()
        if broken or not fill():
            broken = True
            break
        if time.time() - last_done > hang_s:
            hung = True
            break
        if time.time() > next_log:
            n = len(results)
            el = time.time() - t0
            log(f"  [{label}] {n}/{total} units  {n / max(el, 1e-9):.2f}/s  eta {(total - n) / max(n / max(el, 1e-9), 1e-9) / 60:.1f} min")
            next_log = time.time() + 60
    sus = []
    if broken or hung:
        for p in inflight.glob("*"):
            try:
                s = p.read_text().strip()
            except OSError:
                continue
            if s and s in todo:
                sus.append(s)
        log(f"  [{label}] pool {'BROKE (worker died)' if broken else 'HUNG'}; in-flight suspects: {sus[:8]}")
        _kill_pool(ex)
    else:
        ex.shutdown(wait=True)
    return (broken or hung), sus


def _run_single(u, fn, init, initargs, timeout_s):
    ex = _new_pool(1, init, initargs)
    f = ex.submit(fn, u)
    try:
        r = f.result(timeout=timeout_s)
        ex.shutdown(wait=True)
        return "ok", r
    except BrokenProcessPool:
        _kill_pool(ex)
        return "crash", None
    except FutTimeout:
        _kill_pool(ex)
        return "hang", None
    except Exception as e:  # noqa: BLE001
        _kill_pool(ex)
        return "worker_exception", fmt_exc(e)


def run_units(label, units, fn, workers, init, initargs, inflight: Path, hang_s=900, split=None, crash_rec=None):
    """Run units over a spawn process pool. A worker death (segfault in FFmpeg, OOM kill) or a hang does not
    lose the phase: the units in flight at that moment are re-run one by one in isolated 1-worker pools, and a
    unit that still crashes is split into its calls (``split``) to pin the culprit, recorded via ``crash_rec``."""
    inflight.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results, todo, suspects, empty_breaks = {}, {u["uid"]: u for u in units}, {}, 0
    total = len(todo)
    while todo:
        bad, sus = _run_batch(label, todo, fn, workers, init, initargs, inflight, hang_s, results, total, t0)
        if not bad:
            break
        if not sus:
            empty_breaks += 1
            if empty_breaks >= 3:
                raise RuntimeError(f"{label}: pool broke {empty_breaks}x with no unit in flight (init failure?)")
        for uid in sus:
            suspects[uid] = todo.pop(uid)
    for uid, u in suspects.items():
        st, r = _run_single(u, fn, init, initargs, hang_s)
        log(f"  [{label}] isolated re-run of {uid}: {st}")
        if st == "ok":
            results[uid] = r
            continue
        parts = split(u) if split else [u]
        out = []
        for p in parts:
            st2, r2 = (st, None) if len(parts) == 1 else _run_single(p, fn, init, initargs, hang_s)
            if st2 == "ok":
                out.extend(r2 if isinstance(r2, list) else [r2])
            else:
                out.extend(crash_rec(p, st2) if crash_rec else [{"uid": p["uid"], "status": st2}])
                log(f"  [{label}]   {p['uid']}: {st2}")
        results[uid] = out
    log(f"  [{label}] done: {len(results)} units in {time.time() - t0:.0f}s ({len(suspects)} isolated)")
    return results


def _split_calls(u: dict) -> list[dict]:
    return [dict(u, uid=f"{u['uid']}#{i}", calls=[c]) for i, c in enumerate(u["calls"])]


def _crash_calls(u: dict, status: str) -> list[dict]:
    return [{"uid": u["uid"], "task": u["task"], "cam": SHORT[u["cam"]], "chunk": u["chunk"], "file": u["file"],
             "ep": c["ep"], "kind": c["kind"], "status": status, "err": f"worker {status}", "first_err": "",
             "n_req": c.get("length", len(c.get("idx", []))), "n_ok": 0, "n_bad_pts": 0, "max_pts_dev": 0.0,
             "pts_dev0": 0.0, "flat": 0, "shape": "", "n_chunks_fatal": 0, "n_flaky_chunks": 0, "sec": 0.0,
             "pos": c.get("pos", ""), "bad_rel": ""}
            for c in u["calls"]]


# --------------------------------------------------------------------------------------------------------------- #
# Phases                                                                                                          #
# --------------------------------------------------------------------------------------------------------------- #


class Ctx:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.state = args.out / "state"
        self.state.mkdir(parents=True, exist_ok=True)
        # cache key = the args that change results + this script's source (a cache from older code is never reused)
        cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
               if k not in ("workers", "threads", "resume", "out", "meta_out")}
        cfg["_code"] = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()
        self.key = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
        self.times: dict[str, float] = {}

    def cached(self, name: str, fn):
        p = self.state / f"{name}.pkl"
        if self.args.resume and p.is_file():
            try:
                d = pickle.loads(p.read_bytes())
                if d.get("key") == self.key:
                    self.times[name] = d.get("sec", 0.0)
                    log(f"[{name}] resumed from {p} (ran {d.get('sec', 0):.0f}s before)")
                    return d["data"]
            except Exception as e:  # noqa: BLE001
                log(f"[{name}] cache unreadable ({fmt_exc(e)}); recomputing")
        t0 = time.time()
        log(f"[{name}] start")
        data = fn()
        sec = time.time() - t0
        self.times[name] = sec
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps({"key": self.key, "sec": sec, "data": data}))
        os.replace(tmp, p)
        log(f"[{name}] done in {sec:.0f}s")
        return data


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    os.replace(tmp, p)


def phase_census(ctx: Ctx) -> dict:
    a = ctx.args
    gt, dt = task_ids(a.griffin), task_ids(a.dex)
    with ThreadPoolExecutor(a.threads) as ex:
        gm = dict(zip(gt, ex.map(lambda t: load_meta(a.griffin / f"task_{t}", CAMS), gt)))
        dm = dict(zip(dt, ex.map(lambda t: load_meta(a.dex / f"task_{t}", CAMS[:1]), dt)))
    dirty, notes = load_dirty(a.griffin, a.removed, gt)
    for n in notes:
        log(f"  dirty-list note: {n}")
    for t, m in gm.items():
        if m["missing_cols"]:
            log(f"  griffin task_{t}: meta/episodes lacks {m['missing_cols']}")
    n_files = sum(len({(c, f) for c, f in zip(m["eps"][f"videos/{cam}/chunk_index"], m["eps"][f"videos/{cam}/file_index"])})
                  for m in gm.values() for cam in CAMS)
    n_rows = sum(len(m["eps"]) for m in gm.values())
    n_eps = sum(int(m["eps"]["episode_index"].nunique()) for m in gm.values())
    n_frames = sum(int(m["eps"]["length"].sum()) for m in gm.values())          # every row (= every mp4 span)
    dups = {t: m["dups"] for t, m in gm.items() if m["dups"]}
    dups_dex = {t: m["dups"] for t, m in dm.items() if m["dups"]}
    info_mismatch = {t: {"meta_rows": len(m["eps"]), "unique": int(m["eps"]["episode_index"].nunique()),
                         "info_total_episodes": m["info"]["total_episodes"], "sum_len": int(m["eps"]["length"].sum()),
                         "info_total_frames": m["info"]["total_frames"]}
                     for t, m in gm.items()
                     if (int(m["eps"]["episode_index"].nunique()) != m["info"]["total_episodes"]
                         or len(m["eps"]) != m["info"]["total_episodes"]
                         or int(m["eps"]["length"].sum()) != m["info"]["total_frames"])}
    for t, d in dups.items():
        log(f"  DUPLICATE episode_index griffin task_{t}: {d}  ([length, data chunk, data file] per meta row; the "
            f"loader keeps the last row)")
    for t, d in dups_dex.items():
        log(f"  DUPLICATE episode_index dex task_{t}: {d}")
    for t, d in info_mismatch.items():
        log(f"  meta vs info.json griffin task_{t}: {d}")
    dl, cl = [], []
    for t, lst in dirty.items():
        L = dict(zip(gm[t]["eps"]["episode_index"].astype(int), gm[t]["eps"]["length"].astype(int)))
        s = set(lst)
        dl += [L[e] for e in lst if e in L]
        cl += [v for e, v in L.items() if e not in s]
    c = {"griffin_tasks": gt, "dex_tasks": dt, "griffin_meta": gm, "dex_meta": dm, "dirty": dirty, "dirty_notes": notes,
         "griffin_files_in_meta": n_files, "griffin_episodes": n_eps, "griffin_meta_rows": n_rows, "griffin_frames": n_frames,
         "duplicate_episode_index": dups, "duplicate_episode_index_dex": dups_dex, "meta_vs_info_mismatch": info_mismatch,
         "clean_episodes": n_eps - sum(len(set(lst) & set(gm[t]["eps"]["episode_index"].astype(int))) for t, lst in dirty.items()),
         "clean_episodes_in_dirty_tasks": sum(int(gm[t]["eps"]["episode_index"].nunique())
                                             - len(set(lst) & set(gm[t]["eps"]["episode_index"].astype(int)))
                                             for t, lst in dirty.items()),
         "dirty_tasks": len(dirty), "dirty_episodes": sum(map(len, dirty.values())),
         "dirty_not_in_meta": sum(len(set(lst) - set(gm[t]["eps"]["episode_index"].astype(int))) for t, lst in dirty.items()),
         "mean_len_dirty": float(np.mean(dl)) if dl else 0.0, "mean_len_clean_in_dirty_tasks": float(np.mean(cl)) if cl else 0.0}
    log(f"  census: griffin {len(gt)} tasks, {n_eps} episodes ({n_rows} meta rows; duplicated episode_index in "
        f"{len(dups)} tasks), {n_frames / 30 / 3600:.0f} h, {n_files} mp4 files in meta; clean {c['clean_episodes']} "
        f"({c['clean_episodes_in_dirty_tasks']} in dirty-list tasks); "
        f"dirty {c['dirty_episodes']} episodes in {c['dirty_tasks']} tasks (not in meta: {c['dirty_not_in_meta']}); "
        f"mean length dirty {c['mean_len_dirty']:.0f} / clean {c['mean_len_clean_in_dirty_tasks']:.0f}; "
        f"dex {len(dt)} tasks, {sum(len(m['eps']) for m in dm.values())} episodes")
    return c


def phase_e(ctx: Ctx, cen: dict) -> dict:
    a, out = ctx.args, {}
    for src, root, tasks in (("griffin", a.griffin, cen["griffin_tasks"]), ("dex", a.dex, cen["dex_tasks"])):
        for t in tasks:
            s = json.loads((root / f"task_{t}/meta/stats.json").read_text())
            if VEL not in s:
                out[f"{src}/task_{t}"] = {"moves": False, "max_abs": None, "error": f"{VEL} not in stats.json"}
                continue
            v = s[VEL]
            mx = np.maximum(np.abs(np.asarray(v["min"], np.float64)), np.abs(np.asarray(v["max"], np.float64)))
            out[f"{src}/task_{t}"] = {"moves": bool((mx > EPS).any()), "max_abs": [float(x) for x in mx],
                                      "moves_dims": [bool(x > EPS) for x in mx], "frames": (v.get("count") or [None])[0]}
    ng = sum(v["moves"] for k, v in out.items() if k.startswith("griffin/"))
    nd = sum(v["moves"] for k, v in out.items() if k.startswith("dex/"))
    log(f"  base motion: griffin {ng}/{len(cen['griffin_tasks'])} tasks move (expected 38/174), "
        f"dex {nd}/{len(cen['dex_tasks'])}: {[k for k, v in out.items() if k.startswith('dex/') and v['moves']]}")
    return out


def phase_a(ctx: Ctx, cen: dict, tasks: list[int]) -> dict:
    a = ctx.args
    file_eps = defaultdict(list)
    for t in tasks:
        m = cen["griffin_meta"][t]
        for ep, r in ep_rows(m):                      # every meta row: duplicated episodes are separate spans
            for cam, (ch, fi, fr, to) in r["videos"].items():
                file_eps[(t, cam, ch, fi)].append((ep, r["length"], fr, to))
    disk = set()
    for t in tasks:
        for cam in CAMS:
            for p in (a.griffin / f"task_{t}/videos/{cam}").glob("chunk-*/file-*.mp4"):
                disk.add((t, cam, int(p.parent.name.split("-")[1]), int(p.stem.split("-")[1])))
    keys = sorted(set(file_eps) | disk)

    def parse(k):
        t, cam, ch, fi = k
        p = video_path(a.griffin, t, cen["griffin_meta"][t], cam, ch, fi)
        if not os.path.isfile(p):
            return -2, -1, ""
        try:
            n, sz = frames(p)
            return n, sz, ""
        except Exception as e:  # noqa: BLE001
            return -1, -1, fmt_exc(e)

    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        nbf = dict(zip(keys, ex.map(parse, keys)))
    moov_sec = time.time() - t0
    rows, ep_fail = [], []
    for k in keys:
        t, cam, ch, fi = k
        fps = cen["griffin_meta"][t]["fps"]
        nb, sz, err = nbf[k]
        eps = sorted(file_eps.get(k, []), key=lambda e: e[2])
        cum, max_sd, max_dd, n_bad = 0, 0.0, 0.0, 0
        for ep, L, fr, to in eps:
            sd = fr * fps - cum
            dd = ((to - fr) * fps - L) if to is not None else 0.0
            first = int(round(fr * fps))
            why = []
            if nb == -2:
                why.append("file_missing")
            elif nb < 0:
                why.append("moov_unreadable")
            if abs(sd) > 0.5:
                why.append(f"start_off({sd:+.1f}f)")
            if abs(dd) > 0.5:
                why.append(f"dur_off({dd:+.1f}f)")
            if nb >= 0 and first + L > nb:
                why.append(f"past_end({first + L - nb}f)")
            if why:
                n_bad += 1
                ep_fail.append({"task": t, "cam": SHORT[cam], "chunk": ch, "file": fi, "ep": ep, "reason": ",".join(why)})
            max_sd, max_dd = max(max_sd, abs(sd)), max(max_dd, abs(dd))
            cum += L
        rows.append({"task": t, "cam": SHORT[cam], "chunk": ch, "file": fi, "on_disk": nb != -2, "bytes": sz,
                     "nb_frames": nb, "moov_err": err, "n_eps": len(eps), "sum_len": cum,
                     "diff": (nb - cum) if nb >= 0 else None, "n_bad_eps": n_bad, "max_start_dev": max_sd,
                     "max_dur_dev": max_dd, "first_ep": eps[0][0] if eps else None, "last_ep": eps[-1][0] if eps else None,
                     "first_ep_len": eps[0][1] if eps else None, "last_ep_len": eps[-1][1] if eps else None,
                     "first_ep_from": eps[0][2] if eps else None, "last_ep_from": eps[-1][2] if eps else None})
    fdf = pd.DataFrame(rows)
    mism = fdf[(fdf.n_eps > 0) & (fdf["diff"].fillna(-1) != 0)]
    orphan = fdf[fdf.n_eps == 0]
    log(f"  (a) {len(fdf)} files ({fdf.bytes.clip(lower=0).sum() / 1e9:.0f} GB) moov-parsed in {moov_sec:.1f}s "
        f"({len(fdf) / max(moov_sec, 1e-9):.0f} files/s); nb_frames != sum(len): {len(mism)}; orphan files: {len(orphan)}; "
        f"episode-level failures: {len(ep_fail)}; missing on disk: {int((~fdf.on_disk).sum())}")
    for _, r in mism.head(50).iterrows():
        log(f"    MISMATCH task_{r.task} {r.cam} chunk {r.chunk} file {r.file}: nb_frames {r.nb_frames} vs sum {r.sum_len} "
            f"({r.n_eps} eps, {r.n_bad_eps} bad) {r.moov_err}")
    return {"files": fdf, "ep_fail": pd.DataFrame(ep_fail, columns=["task", "cam", "chunk", "file", "ep", "reason"]),
            "moov_sec": moov_sec}


def phase_f(ctx: Ctx, cen: dict, flags: dict, gtasks: list[int], dtasks: list[int]) -> dict:
    a = ctx.args
    units = []
    for src, root, tasks, metas in (("griffin", a.griffin, gtasks, cen["griffin_meta"]), ("dex", a.dex, dtasks, cen["dex_meta"])):
        for t in tasks:
            if not flags.get(f"{src}/task_{t}", {}).get("moves"):
                continue
            m = metas[t]
            by_file = defaultdict(list)
            for ep, r in ep_records(m).items():
                by_file[r["data"]].append([ep, r["length"], r["episode_id"]])
            for j, ((ch, fi), eps) in enumerate(sorted(by_file.items())):
                if a.odo_max_files and j >= a.odo_max_files:
                    break
                units.append({"uid": f"{src}/{t}/{ch}/{fi}", "src": src, "task": t, "fps": m["fps"], "eps": eps,
                              "path": str(root / f"task_{t}" / m["info"]["data_path"].format(chunk_index=ch, file_index=fi)),
                              "dirty": cen["dirty"].get(t, []) if src == "griffin" else []})
    log(f"  (f) {len(units)} data files of {len({(u['src'], u['task']) for u in units})} moving tasks")
    if not units:
        return {"episodes": pd.DataFrame(), "quant": {}, "rows": 0, "sec": 0.0, "units": 0, "units_failed": []}
    t0 = time.time()
    res = run_units("f", units, odo_unit, ctx.args.workers, _init_odo, (str(REPO), str(ctx.out / "inflight"), str(COMPARE_BASE)),
                    ctx.out / "inflight")
    sec = time.time() - t0
    rows, q, n_rows, units_failed = [], defaultdict(lambda: defaultdict(list)), 0, []
    by_uid = {u["uid"]: u for u in units}
    for uid, r in res.items():
        if not isinstance(r, dict) or "rows" not in r:
            # worker_exception ({"worker_exception": ...}) or crash/hang after isolation ([{"uid", "status"}]): keep
            # every episode of the file in the table as unchecked, never silently "not dead"
            log(f"  (f) unit {uid} FAILED: {r}")
            u = by_uid[uid]
            units_failed.append(uid)
            for ep, length, eid in u["eps"]:
                rows.append({"src": u["src"], "task": u["task"], "episode_index": ep, "episode_id": eid, "length": length,
                             "dirty": ep in set(u["dirty"]), "status": "unit_failed", "err": str(r)[:300]})
            continue
        rows += r["rows"]
        n_rows += r["n_rows"]
        src, t = uid.split("/")[:2]
        for k, v in r["q"].items():
            q[(src, int(t))][k].append(v)
    quant = {}                    # reduce to quantiles here: the raw samples (~16 B/row) never reach the cache
    for key in list(q):
        vals = {kk: np.concatenate(vv) for kk, vv in q.pop(key).items()}
        qd = {}
        for name, vx_k, w_k in (("alive_dim_cmd_rows_lagged", "vx_lag", "w_lag"), ("alive_cmd_rows", "vx_cmd", "w_cmd"),
                                ("alive_commanded_episode_rows", "vx_all", "w_all")):
            vx, w = vals.get(vx_k, np.zeros(0)), vals.get(w_k, np.zeros(0))
            qd[name] = {"n": int(len(vx)), "n_w": int(len(w)),
                        "vx": [float(x) for x in np.quantile(vx, [0.01, 0.5, 0.99])] if len(vx) else None,
                        "w": [float(x) for x in np.quantile(w, [0.01, 0.5, 0.99])] if len(w) else None}
        quant[key] = qd
        del vals
    df = pd.DataFrame(rows)
    log(f"  (f) {len(df)} episodes, {n_rows} rows in {sec:.0f}s ({n_rows / max(sec, 1e-9):.0f} rows/s); "
        f"units failed {len(units_failed)}; status {dict(Counter(df.status)) if len(df) else {}}")
    if not df.empty and "r_vx" in df:
        for (src, t), g in df.sort_values("episode_index").groupby(["src", "task"]):
            for r in g.head(3).itertuples():
                log(f"    {src}/task_{t} ep {r.episode_index}: cmd {r.cmd_nonzero_frac:.3f} path {r.path_m:.2f} m yaw {r.yaw_total_rad:.2f} "
                    f"rad | vx r {r.r_vx:.3f} lag {r.lag_vx} scale {r.scale_vx:.3f} | w r {r.r_w:.3f} lag {r.lag_w} "
                    f"scale {r.scale_w:.3f} | alive {r.alive} weak {r.weak}")
    return {"episodes": df, "quant": quant, "rows": n_rows, "sec": sec, "units": len(units), "units_failed": units_failed}


def phase_bc(ctx: Ctx, cen: dict, tasks: list[int]) -> dict:
    """Seam decode (every file) + dirty sparse decode, one unit per (task, cam, file)."""
    a = ctx.args
    units = {}
    for t in tasks:
        m = cen["griffin_meta"][t]
        fps = m["fps"]
        by_file = defaultdict(list)
        for ep, r in ep_rows(m):                  # every meta row (a duplicated episode's spans are all checked)
            for cam, (ch, fi, fr, _to) in r["videos"].items():
                by_file[(cam, ch, fi)].append((fr, ep, r["length"]))
        dirty = set(cen["dirty"].get(t, []))
        if a.dirty_max_per_task:
            dirty = set(sorted(dirty)[: a.dirty_max_per_task])
        for (cam, ch, fi), eps in by_file.items():
            eps.sort()
            calls = []
            fr0, e0, L0 = eps[0]
            s0 = int(round(fr0 * fps))
            calls.append({"ep": e0, "kind": "seam_first_ep", "idx": [s0, s0 + L0 - 1], "pos": "first"})
            if len(eps) > 1:
                fr1, e1, L1 = eps[-1]
                s1 = int(round(fr1 * fps))
                calls.append({"ep": e1, "kind": "seam_last_ep", "idx": [s1, s1 + L1 - 1], "pos": "last"})
            for j, (fr, ep, L) in enumerate(eps):
                if ep in dirty:
                    s = int(round(fr * fps))
                    pos = "only" if len(eps) == 1 else "first" if j == 0 else "last" if j == len(eps) - 1 else "interior"
                    calls.append({"ep": ep, "kind": "dirty3", "idx": [s, s + L // 2, s + L - 1], "pos": pos})
            uid = f"{t}/{SHORT[cam]}/{ch}/{fi}"
            units[uid] = {"uid": uid, "task": t, "cam": cam, "chunk": ch, "file": fi, "fps": fps, "hw": list(m["hw"][cam]),
                          "path": video_path(a.griffin, t, m, cam, ch, fi), "calls": calls}
    ul = sorted(units.values(), key=lambda u: -len(u["calls"]))
    n_calls = sum(len(u["calls"]) for u in ul)
    log(f"  (bc) {len(ul)} files, {n_calls} decode calls "
        f"({sum(c['kind'] == 'dirty3' for u in ul for c in u['calls'])} dirty3)")
    t0 = time.time()
    res = run_units("bc", ul, decode_unit, a.workers, _init_decode, (str(REPO), str(ctx.out / "inflight")), ctx.out / "inflight",
                    split=_split_calls, crash_rec=_crash_calls)
    sec = time.time() - t0
    rows = [r for v in res.values() for r in (v if isinstance(v, list) else [])]
    bad = [uid for uid, v in res.items() if not isinstance(v, list)]
    for uid in bad:
        log(f"  (bc) unit {uid} returned {res[uid]}")
        rows += _crash_calls(units[uid], "worker_exception")
    df = pd.DataFrame(rows)
    log(f"  (bc) {len(df)} calls in {sec:.0f}s ({len(ul) / max(sec, 1e-9):.2f} files/s, {len(df) / max(sec, 1e-9):.2f} calls/s); "
        f"status {dict(Counter(df.status))}")
    return {"calls": df, "sec": sec, "n_files": len(ul)}


def phase_cf(ctx: Ctx, cen: dict, tasks: list[int], bc: pd.DataFrame) -> dict:
    """FULL decode, all 3 cams: seeded samples of dirty episodes, same-task clean episodes ("clean") and clean episodes
    drawn uniformly over every task in scope ("clean_uniform"); plus each (b)/(c)-failed episode on its failing
    cam(s) only ("bc_failed"; skipped when the episode is already in the dirty sample)."""
    a = ctx.args
    rng = random.Random(a.seed)
    pool_d = [(t, e) for t in tasks if t in cen["dirty"] for e in cen["dirty"][t]
              if e in set(cen["griffin_meta"][t]["eps"]["episode_index"].astype(int))]
    pool_d.sort()
    sd = rng.sample(pool_d, min(a.n_full_dirty, len(pool_d)))
    clean_by_t = {}
    for t in sorted({t for t, _ in pool_d}):
        ds = set(cen["dirty"][t])
        clean_by_t[t] = sorted(int(e) for e in cen["griffin_meta"][t]["eps"]["episode_index"].unique() if int(e) not in ds)
        rng.shuffle(clean_by_t[t])
    sc = []
    for t, _ in sd[: a.n_full_clean]:                         # same-task control: one clean episode per dirty draw
        if clean_by_t.get(t):
            sc.append((t, clean_by_t[t].pop()))
    rest = [(t, e) for t in sorted(clean_by_t) for e in clean_by_t[t]]
    rng.shuffle(rest)
    while len(sc) < a.n_full_clean and rest:
        sc.append(rest.pop())
    sample = {"dirty": sorted(sd), "clean": sorted(sc)}
    # clean_uniform: uniform over the clean episodes of EVERY task in scope (incl. the tasks without a dirty list),
    # minus the task-matched draws -> the estimate of undetected corruption in clean episodes at large
    taken, allclean = set(sc), []
    for t in tasks:
        ds = set(cen["dirty"].get(t, []))
        allclean += [(t, int(e)) for e in sorted(cen["griffin_meta"][t]["eps"]["episode_index"].unique())
                     if int(e) not in ds and (t, int(e)) not in taken]
    sample["clean_uniform"] = sorted(random.Random(a.seed + 2).sample(allclean, min(a.n_full_clean_uniform, len(allclean))))
    bc_failed_keys: list[tuple[int, int, str]] = []
    if a.full_failed_max and not bc.empty:              # how much of an episode-cam that failed (b)/(c) is damaged
        fl = bc[bc.status.isin(FAILED)][["task", "ep", "cam"]].drop_duplicates()
        bc_failed_keys = sorted((int(t), int(e), str(c)) for t, e, c in fl.itertuples(index=False))
        in_dirty = set(sd)                               # already full-decoded on all 3 cams in group "dirty"
        fl = [k for k in bc_failed_keys if (k[0], k[1]) not in in_dirty]
        if len(fl) > a.full_failed_max:                  # seeded sample, not the first N task ids
            log(f"  (cf) {len(fl)} (b)/(c)-failed episode-cams > --full-failed-max {a.full_failed_max}: sampling")
            fl = sorted(random.Random(a.seed + 1).sample(fl, a.full_failed_max))
        sample["bc_failed"] = fl
    write_json(ctx.out / "cf_sample.json", {k: [list(x) for x in v] for k, v in sample.items()})
    units, recs_by_t = [], {}
    long_cam = {SHORT[c]: c for c in CAMS}
    for grp, lst in sample.items():
        for key in lst:
            t, ep = key[0], key[1]
            m = cen["griffin_meta"][t]
            if t not in recs_by_t:
                recs_by_t[t] = ep_records(m)
            r = recs_by_t[t][ep]
            cams = [long_cam[key[2]]] if len(key) > 2 else list(r["videos"])
            for cam in cams:
                ch, fi, fr, _to = r["videos"][cam]
                uid = f"{grp}/{t}/{ep}/{SHORT[cam]}"
                units.append({"uid": uid, "group": grp, "task": t, "cam": cam, "chunk": ch, "file": fi, "fps": m["fps"],
                              "hw": list(m["hw"][cam]), "path": video_path(a.griffin, t, m, cam, ch, fi),
                              "calls": [{"ep": ep, "kind": "full", "start": int(round(fr * m["fps"])), "length": r["length"]}]})
    units.sort(key=lambda u: -u["calls"][0]["length"])
    n_frames = sum(u["calls"][0]["length"] for u in units)
    log(f"  (cf) {len(sd)} dirty + {len(sc)} clean (task-matched) + {len(sample['clean_uniform'])} clean_uniform episodes "
        f"x 3 cams, + {len(sample.get('bc_failed', []))} (b)/(c)-failed episode-cams not already in the dirty sample "
        f"(of {len(bc_failed_keys)}) -> {len(units)} (episode, cam) units, {n_frames} frames")
    t0 = time.time()
    res = run_units("cf", units, decode_unit, a.workers, _init_decode, (str(REPO), str(ctx.out / "inflight")),
                    ctx.out / "inflight", hang_s=1800, crash_rec=_crash_calls)
    sec = time.time() - t0
    grp_of = {u["uid"]: u["group"] for u in units}
    rows = []
    for uid, v in res.items():
        recs = v if isinstance(v, list) else _crash_calls(next(u for u in units if u["uid"] == uid), "worker_exception")
        for r in recs:
            rows.append(dict(r, group=grp_of[uid]))
    df = pd.DataFrame(rows)
    log(f"  (cf) {len(df)} units, {int(df.n_ok.sum())}/{n_frames} frames in {sec:.0f}s "
        f"({n_frames / max(sec, 1e-9):.0f} frames/s with {a.workers} workers); status {dict(Counter(df.status))}")
    return {"calls": df, "sample": sample, "sec": sec, "frames": n_frames, "bc_failed_keys": bc_failed_keys}


# --------------------------------------------------------------------------------------------------------------- #
# Outputs                                                                                                         #
# --------------------------------------------------------------------------------------------------------------- #


def odo_outputs(ctx: Ctx, cen: dict, F: dict) -> dict:
    df = F["episodes"]
    if df.empty:
        return {"tasks": pd.DataFrame(), "alive_json": {}, "quantiles": {}}
    fps = 30.0
    df = df.copy()
    df["hours"] = df["length"] / fps / 3600
    for col in ("alive", "weak", "weak_neg_r", "commanded", "vx_commanded", "w_commanded", "dirty"):
        if col not in df:
            df[col] = False
        df[col] = df[col].fillna(False).astype(bool)
    checked = df["status"].isin(["ok", "rows_ne_length"])
    df["dead"] = ~df["alive"] & checked
    df["unchecked"] = ~checked                 # read_error / metric_error / unit_failed / no_rows: neither alive nor dead
    tasks, alive_json, quant = [], {}, {}
    for (src, t), g in df.groupby(["src", "task"], sort=True):
        cm = g[g.commanded]
        row = {"src": src, "task": int(t), "episodes": len(g), "commanded": int(g.commanded.sum()),
               "alive": int(g.alive.sum()), "dead": int(g.dead.sum()), "weak": int(g.weak.sum()),
               "weak_neg_r": int(g.weak_neg_r.sum()), "unchecked": int(g.unchecked.sum()),
               "dead_dirty": int((g.dead & g.dirty).sum()), "status_not_ok": int((g.status != "ok").sum()),
               "hours": float(g.hours.sum()), "hours_commanded": float(cm.hours.sum()),
               "hours_dead": float(g[g.dead].hours.sum()), "hours_weak": float(g[g.weak].hours.sum()),
               "r_vx_med": float(cm[cm.vx_commanded].r_vx.median()) if cm.vx_commanded.any() else None,
               "r_w_med": float(cm[cm.w_commanded].r_w.median()) if cm.w_commanded.any() else None,
               "lag_vx_med": float(cm[cm.vx_commanded].lag_vx.median()) if cm.vx_commanded.any() else None,
               "lag_w_med": float(cm[cm.w_commanded].lag_w.median()) if cm.w_commanded.any() else None,
               "scale_vx_med": float(cm[cm.vx_commanded].scale_vx.median()) if cm.vx_commanded.any() else None,
               "scale_w_med": float(cm[cm.w_commanded].scale_w.median()) if cm.w_commanded.any() else None}
        empty = {"n": 0, "n_w": 0, "vx": None, "w": None}
        qd = F["quant"].get((src, int(t)), {})
        qd = {k: qd.get(k, empty) for k in ("alive_dim_cmd_rows_lagged", "alive_cmd_rows", "alive_commanded_episode_rows")}
        row.update({"q_vx_lag": qd["alive_dim_cmd_rows_lagged"]["vx"], "q_w_lag": qd["alive_dim_cmd_rows_lagged"]["w"],
                    "q_vx_cmd": qd["alive_cmd_rows"]["vx"], "q_w_cmd": qd["alive_cmd_rows"]["w"]})
        tasks.append(row)
        key = f"{src}/task_{int(t)}"
        quant[key] = qd
        alive_json[key] = {"dead": sorted(int(e) for e in g[g.dead].episode_index),
                           "weak": sorted(int(e) for e in g[g.weak].episode_index),
                           "weak_neg_r": sorted(int(e) for e in g[g.weak_neg_r].episode_index),
                           "unchecked": sorted(int(e) for e in g[g.unchecked].episode_index),
                           "episodes": len(g), "commanded": row["commanded"],
                           "vel_quantiles_q01_q50_q99": qd,
                           "vel_quantiles_note": "alive_dim_cmd_rows_lagged (recommended for normalization): per dim, rows "
                                                 "whose own command at t-lag is non-zero (episode best lag), alive "
                                                 "episodes whose dim is commanded with r >= 0.5; alive_cmd_rows: rows with "
                                                 "any command non-zero at t (no lag); alive_commanded_episode_rows: every "
                                                 "row of alive commanded episodes"}
    return {"tasks": pd.DataFrame(tasks), "alive_json": alive_json, "quantiles": quant, "episodes": df}


def blacklists(cen: dict, tasks: list[int], A: dict, BC: dict, CF: dict) -> dict:
    reasons: dict[int, dict[int, list[str]]] = {t: defaultdict(list) for t in tasks}
    for t in tasks:
        for e in cen["dirty"].get(t, []):
            reasons[t][int(e)].append("dirty(griffin removed_episodes)")
    for t in tasks:                     # several meta rows for one episode_index: ambiguous record -> blacklisted
        for e, segs in cen["griffin_meta"][t].get("dups", {}).items():
            reasons[t][int(e)].append(f"a:meta_duplicate_episode_index({len(segs)} rows, lengths "
                                      f"{[s[0] for s in segs]}; the loader keeps the last)")
    for r in A["ep_fail"].itertuples():
        reasons[int(r.task)][int(r.ep)].append(f"a:{r.cam}:{r.reason}")
    for name, D in (("b", BC), ("c", CF)):
        df = D["calls"]
        if df.empty:
            continue
        for r in df[df.status.isin(FAILED)].itertuples():
            tag = {"seam_first_ep": "b_seam", "seam_last_ep": "b_seam", "dirty3": "c_dirty3", "full": "c_full"}[r.kind]
            reasons[int(r.task)][int(r.ep)].append(f"{tag}:{r.cam}:{r.status}:{str(r.err or r.shape or '')[:120]}")
    out = {}
    for t in tasks:
        rs = reasons[t]
        out[t] = {"episodes": sorted(rs), "source": "", "reasons": {str(e): "; ".join(dict.fromkeys(v)) for e, v in sorted(rs.items())},
                  "counts": {"dirty": len(cen["dirty"].get(t, [])), "total": len(rs),
                             "added_by_checks": sum(1 for v in rs.values() if not any(x.startswith("dirty") for x in v))}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--griffin", type=Path, required=True, help="the tasks/ folder of the griffin mirror")
    ap.add_argument("--dex", type=Path, required=True, help="the tasks/ folder written by convert_dex.py")
    ap.add_argument("--removed", type=Path, default=None,
                    help="optional: a saved copy of every task's meta/removed_episodes.json (task_<id>.json), compared to the mirror")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--meta-out", type=Path, required=True, help="blacklist/, base_motion.json, odometry_alive.json go here")
    ap.add_argument("--tasks", type=int, nargs="*", default=None, help="griffin subset (default: all)")
    ap.add_argument("--dex-tasks", type=int, nargs="*", default=None, help="dex subset for (f) (default: all)")
    ap.add_argument("--n-full-dirty", type=int, default=300)
    ap.add_argument("--n-full-clean", type=int, default=300)
    ap.add_argument("--n-full-clean-uniform", type=int, default=150,
                    help="full-decode N clean episodes drawn uniformly over every task in scope (not task-matched)")
    ap.add_argument("--full-failed-max", type=int, default=1000,
                    help="full-decode up to N (b)/(c)-failed episode-cams (failing cam only; seeded sample above N)")
    ap.add_argument("--dirty-max-per-task", type=int, default=0, help="testing: cap dirty3 episodes per task (0 = all)")
    ap.add_argument("--odo-max-files", type=int, default=0, help="testing: cap data files per moving task (0 = all)")
    ap.add_argument("--seed", type=int, default=1008)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[], choices=["a", "f", "bc", "cf"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(args)
    log(f"griffin_check: out={args.out} meta_out={args.meta_out} key={ctx.key} workers={args.workers} "
        f"cpus={os.cpu_count()} python={sys.version.split()[0]}")

    cen = ctx.cached("census", lambda: phase_census(ctx))
    gtasks = sorted(set(args.tasks) & set(cen["griffin_tasks"])) if args.tasks else cen["griffin_tasks"]
    dtasks = sorted(set(args.dex_tasks) & set(cen["dex_tasks"])) if args.dex_tasks is not None else cen["dex_tasks"]
    full_scope = gtasks == cen["griffin_tasks"]
    log(f"scope: griffin {len(gtasks)} tasks {gtasks if len(gtasks) < 10 else ''} | dex {len(dtasks)} tasks "
        f"{dtasks if len(dtasks) < 10 else ''} | full scope: {full_scope}")

    # preflight: the loader's decoder path works in a worker before any long phase depends on it
    if "bc" not in args.skip or "cf" not in args.skip:
        t = gtasks[0]
        m = cen["griffin_meta"][t]
        r = next(iter(ep_records(m).values()))
        ch, fi, fr, _ = r["videos"][CAMS[0]]
        u = {"uid": "preflight", "task": t, "cam": CAMS[0], "chunk": ch, "file": fi, "fps": m["fps"], "hw": list(m["hw"][CAMS[0]]),
             "path": video_path(args.griffin, t, m, CAMS[0], ch, fi),
             "calls": [{"ep": -1, "kind": "seam_first_ep", "idx": [int(round(fr * m["fps"]))]}]}
        st, res = _run_single(u, decode_unit, _init_decode, (str(REPO), str(args.out / "inflight")), 300)
        log(f"preflight decode: {st} {res}")
        if st != "ok" or res[0]["status"] != "ok":
            raise SystemExit("preflight decode failed: the loader decoder path does not work in this image")

    # Every deliverable is written right after the phase that produces it: a death in the long cf phase must not cost
    # the outputs of the phases before it (rerun with --resume)
    E = ctx.cached("e", lambda: phase_e(ctx, cen))
    write_json(args.out / "e_base_motion.json", E)
    write_json(args.meta_out / "base_motion.json", E)

    empty_a = {"files": pd.DataFrame(), "ep_fail": pd.DataFrame(columns=["task", "cam", "chunk", "file", "ep", "reason"]),
               "moov_sec": 0}
    A = ctx.cached("a", lambda: phase_a(ctx, cen, gtasks)) if "a" not in args.skip else empty_a
    if not A["files"].empty:
        A["files"].to_parquet(args.out / "a_files.parquet", index=False)
        A["ep_fail"].to_parquet(args.out / "a_episode_failures.parquet", index=False)

    F = ctx.cached("f", lambda: phase_f(ctx, cen, E, gtasks, dtasks)) if "f" not in args.skip else \
        {"episodes": pd.DataFrame(), "quant": {}, "rows": 0, "sec": 0, "units": 0, "units_failed": []}
    O = odo_outputs(ctx, cen, F)
    if not O["tasks"].empty:
        O["episodes"].to_parquet(args.out / "f_odometry_episodes.parquet", index=False)
        O["tasks"].to_parquet(args.out / "f_odometry_tasks.parquet", index=False)
        O["tasks"].to_csv(args.out / "f_odometry_tasks.csv", index=False)
        write_json(args.out / "f_vel_quantiles.json", O["quantiles"])
    if O["alive_json"]:
        write_json(args.meta_out / "odometry_alive.json", O["alive_json"])

    stamp = time.strftime("%Y-%m-%d")
    src = (f"scripts/data_prep/agibot/griffin_check.py ({stamp}): griffin meta/removed_episodes.json (kept as is) ∪ duplicated "
           f"episode_index ∪ episodes failing (a) mp4 tiling/nb_frames, (b) seam decode, (c) dirty-sparse / full decode "
           f"on the loader's torchcodec path"
           + ("" if not {"a", "bc", "cf"} & set(args.skip) else f"; SKIPPED phases {sorted(args.skip)}"))

    def write_blacklists(BC_, CF_, final: bool) -> dict:
        bl = blacklists(cen, gtasks, A, BC_, CF_)
        for t, b in bl.items():
            b["source"] = src + ("" if final else "; PRELIMINARY: written after phase bc, before the cf full decodes")
            b["final"] = final
            write_json(args.meta_out / "blacklist" / f"task_{t}.json", b)
        log(f"(d) blacklists {'FINAL' if final else 'preliminary'}: {len(bl)} task files, "
            f"{sum(len(b['episodes']) for b in bl.values())} episodes -> {args.meta_out / 'blacklist'}")
        return bl

    no_calls = {"calls": pd.DataFrame(), "sec": 0, "n_files": 0}
    BC = ctx.cached("bc", lambda: phase_bc(ctx, cen, gtasks)) if "bc" not in args.skip else no_calls
    if not BC["calls"].empty:
        BC["calls"].to_parquet(args.out / "bc_calls.parquet", index=False)
    write_blacklists(BC, {"calls": pd.DataFrame()}, final=False)

    CF = ctx.cached("cf", lambda: phase_cf(ctx, cen, gtasks, BC["calls"])) if "cf" not in args.skip else \
        {"calls": pd.DataFrame(), "sample": {}, "sec": 0, "frames": 0, "bc_failed_keys": []}
    if not CF["calls"].empty:
        CF["calls"].to_parquet(args.out / "cf_calls.parquet", index=False)
    BL = write_blacklists(BC, CF, final=True)

    # ---- summary
    S = summarize(ctx, cen, E, A, F, O, BC, CF, BL, gtasks, dtasks)
    write_json(args.out / "summary.json", S)
    print_summary(S)
    log("GRIFFIN CHECK DONE")


def summarize(ctx, cen, E, A, F, O, BC, CF, BL, gtasks, dtasks) -> dict:
    a = ctx.args
    S = {"scope": {"griffin_tasks": len(gtasks), "dex_tasks": len(dtasks), "full": gtasks == cen["griffin_tasks"],
                   "griffin_task_ids": gtasks if len(gtasks) < 20 else "all", "workers": a.workers},
         "census": {k: cen[k] for k in ("griffin_files_in_meta", "griffin_episodes", "griffin_meta_rows", "griffin_frames",
                                         "dirty_tasks", "dirty_episodes", "dirty_not_in_meta", "clean_episodes",
                                         "clean_episodes_in_dirty_tasks", "mean_len_dirty", "mean_len_clean_in_dirty_tasks",
                                         "duplicate_episode_index", "duplicate_episode_index_dex", "meta_vs_info_mismatch")},
         "dirty_notes": cen["dirty_notes"], "phase_sec": ctx.times}
    S["census"]["griffin_hours"] = cen["griffin_frames"] / 30 / 3600
    gm = {k: v for k, v in E.items() if k.startswith("griffin/")}
    dm = {k: v for k, v in E.items() if k.startswith("dex/")}
    S["e_base_motion"] = {"griffin_moving": sum(v["moves"] for v in gm.values()), "griffin_tasks": len(gm),
                          "dex_moving": sum(v["moves"] for v in dm.values()), "dex_tasks": len(dm),
                          "dex_moving_ids": [k for k, v in dm.items() if v["moves"]],
                          "rule": "moves = max(|min|,|max|) of meta/stats.json actions.robot.velocity > 1e-6 (any dim)"}
    f = A["files"]
    if not f.empty:
        has = f[f.n_eps > 0]
        S["a_integrity"] = {"files": int(len(f)), "files_with_eps": int(len(has)), "missing_on_disk": int((~f.on_disk).sum()),
                            "orphan_files": int((f.n_eps == 0).sum()), "moov_unreadable": int((f.nb_frames == -1).sum()),
                            "nb_frames_ne_sum_len": int((has["diff"].fillna(-1) != 0).sum()),
                            "files_with_bad_tiling": int((has.n_bad_eps > 0).sum()),
                            "episode_failures": int(len(A["ep_fail"])),
                            "episodes_failed_unique": int(A["ep_fail"][["task", "ep"]].drop_duplicates().shape[0]),
                            "max_start_dev_frames": float(has.max_start_dev.max()), "max_dur_dev_frames": float(has.max_dur_dev.max()),
                            "moov_files_per_s": float(len(f) / max(A["moov_sec"], 1e-9)),
                            "mismatches": has[has["diff"].fillna(-1) != 0][["task", "cam", "chunk", "file", "nb_frames", "sum_len", "n_eps", "n_bad_eps"]]
                            .to_dict("records")[:500],
                            "episode_failure_list": A["ep_fail"].to_dict("records")[:2000]}
    bc = BC["calls"]
    if not bc.empty:
        seam = bc[bc.kind.isin(["seam_first_ep", "seam_last_ep"])]
        d3 = bc[bc.kind == "dirty3"]
        S["b_seam"] = {"files": BC["n_files"], "calls": int(len(seam)), "status": dict(Counter(seam.status)),
                       "files_failed": int(seam[seam.status.isin(FAILED)].uid.nunique()),
                       "failures": seam[seam.status.isin(FAILED | {"flaky"})][["task", "cam", "chunk", "file", "ep", "kind", "status", "err", "first_err", "shape"]]
                       .to_dict("records")[:500],
                       "pts_dev0_frames": {"min": float(seam.pts_dev0.min()), "max": float(seam.pts_dev0.max())},
                       "flat_frames": int(seam.flat.sum()), "sec": BC["sec"],
                       "files_per_s": float(BC["n_files"] / max(BC["sec"], 1e-9)), "calls_per_s": float(len(bc) / max(BC["sec"], 1e-9))}
        if not d3.empty:
            S["c_dirty3"] = {"calls": int(len(d3)), "status": dict(Counter(d3.status)),
                             "episodes": int(d3.groupby(["task", "ep"]).ngroups),
                             "episodes_failed": int(d3[d3.status.isin(FAILED)].groupby(["task", "ep"]).ngroups),
                             "episodes_flaky": int(d3[d3.status == "flaky"].groupby(["task", "ep"]).ngroups),
                             "reasons": dict(Counter((d3[d3.status.isin(FAILED | {"flaky"})].status + " | " +
                                                      d3[d3.status.isin(FAILED | {"flaky"})].apply(lambda r: str(r.err or r.first_err or r.shape)[:100], axis=1)))
                                             .most_common(20)) if (d3.status.isin(FAILED | {"flaky"})).any() else {},
                             "flat_frames": int(d3.flat.sum()),
                             "failed_by_pos": dict(Counter(d3[d3.status.isin(FAILED)].pos)),
                             "dirty_by_pos": dict(Counter(d3.drop_duplicates(["task", "ep", "cam"]).pos)),
                             "failed_list": d3[d3.status.isin(FAILED | {"flaky"})][["task", "ep", "cam", "pos", "status", "bad_rel", "err", "first_err"]]
                             .to_dict("records")[:1000]}
    cf = CF["calls"]
    if not cf.empty:
        out = {"frames": int(CF["frames"]), "frames_ok": int(cf.n_ok.sum()), "sec": CF["sec"],
               "frames_per_s": float(CF["frames"] / max(CF["sec"], 1e-9)), "status": dict(Counter(cf.status)),
               "note": "frames_ok counts whole 128-frame get_frames_at chunks; one bad frame loses its chunk, so lost "
                       "frames (frames_req - frames_ok) are an UPPER bound at 128-frame granularity. clean = task-matched "
                       "control (dirty-list tasks only); clean_uniform = uniform over the clean episodes of all tasks in "
                       "scope (the estimate for clean episodes at large), split by whether the task has a dirty list. "
                       "bc_failed = every (b)/(c)-failed episode-cam that was full-decoded, in any group"}
        dirty_tasks = set(cen["dirty"])
        keys = {tuple(k) for k in CF.get("bc_failed_keys", [])}
        cu = cf[cf.group == "clean_uniform"]
        subsets = {"dirty": cf[cf.group == "dirty"], "clean": cf[cf.group == "clean"], "clean_uniform": cu,
                   "clean_uniform_in_dirty_list_tasks": cu[cu.task.isin(dirty_tasks)],
                   "clean_uniform_in_no_dirty_list_tasks": cu[~cu.task.isin(dirty_tasks)],
                   "bc_failed": cf[np.array([(int(t), int(e), str(c)) in keys for t, e, c in zip(cf.task, cf.ep, cf.cam)],
                                            dtype=bool)]}
        out["bc_failed_episode_cams_total"] = len(keys)
        for grp, g in subsets.items():
            if g.empty:
                continue
            fe = g[g.status.isin(FAILED)]
            out[grp] = {"episodes": int(g.groupby(["task", "ep"]).ngroups),
                        "episodes_failed": int(fe.groupby(["task", "ep"]).ngroups),
                        "episode_fail_rate": float(fe.groupby(["task", "ep"]).ngroups / max(g.groupby(["task", "ep"]).ngroups, 1)),
                        "episode_cams_failed": int(len(fe)), "episode_cams": int(len(g)),
                        "episodes_flaky": int(g[g.status == "flaky"].groupby(["task", "ep"]).ngroups),
                        "frames_req": int(g.n_req.sum()), "frames_ok": int(g.n_ok.sum()),
                        "per_cam_failed": dict(Counter(fe.cam)), "flat_frames": int(g.flat.sum()),
                        "reasons": dict(Counter(fe.status + " | " + fe.apply(lambda r: str(r.err or r.shape)[:100], axis=1)).most_common(15))
                        if not fe.empty else {},
                        "failed_list": fe[["task", "ep", "cam", "status", "err", "n_ok", "n_req", "n_chunks_fatal", "bad_rel"]]
                        .to_dict("records")[:300]}
        S["c_full"] = out
    if not O["tasks"].empty:
        t = O["tasks"]
        S["f_odometry"] = {"tasks": int(len(t)), "episodes": int(t.episodes.sum()), "commanded": int(t.commanded.sum()),
                           "dead": int(t.dead.sum()), "weak": int(t.weak.sum()), "weak_neg_r": int(t.weak_neg_r.sum()),
                           "unchecked": int(t.unchecked.sum()), "units": int(F.get("units", 0)),
                           "units_failed": list(F.get("units_failed", [])),
                           "episodes_vs_meta": {f"{r.src}/task_{r.task}": [int(r.episodes), int(
                               (cen["griffin_meta"] if r.src == "griffin" else cen["dex_meta"])[int(r.task)]["eps"]
                               ["episode_index"].nunique())] for r in t.itertuples() if not a.odo_max_files},
                           "hours": float(t.hours.sum()),
                           "hours_dead": float(t.hours_dead.sum()), "hours_weak": float(t.hours_weak.sum()),
                           "rows": int(F["rows"]), "rows_per_s": float(F["rows"] / max(F["sec"], 1e-9)), "sec": F["sec"],
                           "status_not_ok": int(t.status_not_ok.sum()),
                           "per_task": t.to_dict("records")}
        ep = O["episodes"]
        if 598 in set(ep[ep.src == "griffin"].task):
            r0 = ep[(ep.src == "griffin") & (ep.task == 598) & (ep.episode_index == 0)]
            if len(r0):
                r0 = r0.iloc[0]
                S["f_odometry"]["check_598_ep0"] = {"alive": bool(r0.alive), "cmd_nonzero_frac": float(r0.cmd_nonzero_frac),
                                                    "path_m": float(r0.path_m), "yaw_total_rad": float(r0.yaw_total_rad)}
    S["d_blacklists"] = {"tasks": len(BL), "episodes": int(sum(len(b["episodes"]) for b in BL.values())),
                         "dirty": int(sum(b["counts"]["dirty"] for b in BL.values())),
                         "added_by_checks": int(sum(b["counts"]["added_by_checks"] for b in BL.values())),
                         "meta_out": str(a.meta_out)}
    # projection to the full run (from this run's rates and the census)
    W = max(a.workers, 1)
    proj = {}
    if "a_integrity" in S:
        proj["a_moov_s"] = cen["griffin_files_in_meta"] / max(S["a_integrity"]["moov_files_per_s"], 1e-9)
    if "b_seam" in S:
        n_calls_full = cen["griffin_files_in_meta"] * 2 + cen["dirty_episodes"] * 3
        proj["bc_s_per_worker_x"] = n_calls_full / max(S["b_seam"]["calls_per_s"] / W, 1e-9)
    if "c_full" in S:
        fr_full = (300 * cen["mean_len_dirty"] + 450 * cen["mean_len_clean_in_dirty_tasks"]) * 3   # full-run sample
        proj["cf_frames_full"] = fr_full
        proj["cf_s_per_worker_x"] = fr_full / max(S["c_full"]["frames_per_s"] / W, 1e-9)
    S["projection"] = {**proj, "note": "*_per_worker_x = seconds x workers; divide by the full run's worker count"}
    return S


def print_summary(S: dict) -> None:
    L = ["", "=" * 100, "GRIFFIN CHECK SUMMARY", "=" * 100]
    L.append(f"scope: {S['scope']}")
    c = S["census"]
    L.append(f"census: {c['griffin_episodes']} griffin episodes ({c['griffin_meta_rows']} meta rows; duplicated episode_index "
             f"{c['duplicate_episode_index']}) ({c['griffin_hours']:.0f} h), {c['griffin_files_in_meta']} mp4s in meta; "
             f"dirty {c['dirty_episodes']} eps / {c['dirty_tasks']} tasks (not in meta {c['dirty_not_in_meta']}); "
             f"clean {c['clean_episodes']} ({c['clean_episodes_in_dirty_tasks']} in dirty-list tasks); meta vs info.json "
             f"mismatch: {c['meta_vs_info_mismatch']}")
    e = S["e_base_motion"]
    L.append(f"(e) base motion: griffin {e['griffin_moving']}/{e['griffin_tasks']} move; dex {e['dex_moving']}/{e['dex_tasks']} {e['dex_moving_ids']}")
    if "a_integrity" in S:
        a = S["a_integrity"]
        L.append(f"(a) files {a['files']} (with eps {a['files_with_eps']}), nb_frames!=sum(len) {a['nb_frames_ne_sum_len']}, "
                 f"bad tiling files {a['files_with_bad_tiling']}, missing {a['missing_on_disk']}, orphan {a['orphan_files']}, "
                 f"moov unreadable {a['moov_unreadable']}, episode failures {a['episodes_failed_unique']} "
                 f"(max start dev {a['max_start_dev_frames']:.2f} f, dur dev {a['max_dur_dev_frames']:.2f} f)")
    if "b_seam" in S:
        b = S["b_seam"]
        L.append(f"(b) seam: {b['files']} files, {b['calls']} calls, status {b['status']}, files failed {b['files_failed']}, "
                 f"pts_dev0 range {b['pts_dev0_frames']}, {b['files_per_s']:.2f} files/s")
    if "c_dirty3" in S:
        d = S["c_dirty3"]
        L.append(f"(c) dirty3: {d['episodes']} dirty eps, {d['calls']} calls, status {d['status']}, eps failed {d['episodes_failed']}, "
                 f"flaky {d['episodes_flaky']}; failed calls by file position {d['failed_by_pos']} (all dirty calls {d['dirty_by_pos']})")
        L.append(f"      reasons {d['reasons']}")
        for r in d["failed_list"][:40]:
            L.append(f"      task_{r['task']} ep {r['ep']} {r['cam']} pos={r['pos']} {r['status']} bad frames(rel)={r['bad_rel']} {(r['err'] or r['first_err'])[:160]}")
    if "c_full" in S:
        f = S["c_full"]
        L.append(f"(c) full decode: {f['frames_ok']}/{f['frames']} frames ok (lost = upper bound, 128-frame chunks), "
                 f"{f['frames_per_s']:.0f} frames/s, status {f['status']}; (b)/(c)-failed episode-cams {f['bc_failed_episode_cams_total']}")
        for g in ("dirty", "clean", "clean_uniform", "clean_uniform_in_dirty_list_tasks",
                  "clean_uniform_in_no_dirty_list_tasks", "bc_failed"):
            if g in f:
                x = f[g]
                L.append(f"      {g}: {x['episodes_failed']}/{x['episodes']} episodes failed ({x['episode_fail_rate']:.3f}), "
                         f"flaky {x['episodes_flaky']}, frames {x['frames_ok']}/{x['frames_req']}, per cam {x['per_cam_failed']}; "
                         f"reasons {x['reasons']}")
    if "f_odometry" in S:
        o = S["f_odometry"]
        L.append(f"(f) odometry: {o['tasks']} moving tasks, {o['episodes']} eps ({o['hours']:.1f} h), commanded {o['commanded']}, "
                 f"dead {o['dead']} ({o['hours_dead']:.2f} h), weak {o['weak']} ({o['hours_weak']:.2f} h; r<=-0.5 "
                 f"{o['weak_neg_r']}), UNCHECKED {o['unchecked']} (units failed {len(o['units_failed'])}/{o['units']}), "
                 f"rows/s {o['rows_per_s']:.0f}, status!=ok {o['status_not_ok']}")
        bad = {k: v for k, v in o["episodes_vs_meta"].items() if v[0] != v[1]}
        L.append(f"      per-task episodes == meta unique episodes: {'all' if not bad else 'NO: ' + str(bad)}")
        if "check_598_ep0" in o:
            L.append(f"      task 598 ep 0 (known dead): {o['check_598_ep0']}")
        for r in o["per_task"]:
            L.append(f"      {r['src']}/task_{r['task']}: eps {r['episodes']} cmd {r['commanded']} dead {r['dead']} weak {r['weak']} "
                     f"(neg r {r['weak_neg_r']}) unchecked {r['unchecked']} r_vx {r['r_vx_med']} r_w {r['r_w_med']} "
                     f"lag_vx {r['lag_vx_med']} lag_w {r['lag_w_med']} q_vx_lag {r['q_vx_lag']} q_w_lag {r['q_w_lag']} "
                     f"(q_vx_cmd {r['q_vx_cmd']})")
    d = S["d_blacklists"]
    L.append(f"(d) blacklists: {d['tasks']} task files -> {d['meta_out']}/blacklist, {d['episodes']} episodes "
             f"(dirty {d['dirty']}, added by checks {d['added_by_checks']})")
    L.append(f"phase seconds: { {k: round(v) for k, v in S['phase_sec'].items()} }")
    L.append(f"projection: { {k: (round(v) if isinstance(v, float) else v) for k, v in S['projection'].items()} }")
    L.append("=" * 100)
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
