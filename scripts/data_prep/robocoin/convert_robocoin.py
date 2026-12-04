"""RoboCOIN LeRobot v2.1 → v3.0, one dataset per repo, plus the census ``robocoin_manifest.json``.

The census is the input of ``scripts/build_mixture_specs.py``. One v3 root per repo; the mp4s are HARDLINKED, never
copied, so ``--src`` and ``--dst`` must be on the same filesystem:
  src  <robocoin>/RoboCOIN/<repo>/   (v2.1: one parquet + one mp4 per camera per episode)
  dst  <robocoin>/v3/<repo>/         (v3.0: data concatenated into ~100 MB files, one mp4 per episode per camera)

Conversion rules:
  * ``index`` global and contiguous (0..N-1 over the kept episodes, in episode order);
  * ``episode_index`` verbatim (QC'd trees may have gaps; annotations/ stay keyed by it);
  * data rewritten to ``data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet``; every other column kept as is
    (annotation columns included, e.g. the per-frame ``subtask_annotation``);
  * videos ``videos/{video_key}/chunk-{c:03d}/file-{f:03d}.mp4`` with (c, f) = divmod(position, 1000), from_timestamp 0;
  * ``splits.train = 0:n``; ``info.yaml``, ``annotations/``, ``README.md`` and the v2.1 meta jsonl files copied;
  * ``tasks.parquet`` := tasks.jsonl with its task_index numbering; a slug task string (an id like
    ``Galbot_G1_wipe_mirror``, no spaces) is replaced by the instruction sentence from info.yaml, else from the
    website's consolidated_datasets.json, at the same index (sub_tasks[i] when the counts match, else
    task_instruction); the substitution is recorded in the manifest.
An episode is converted only if its parquet exists, has ``length`` rows with ``frame_index`` 0..L-1, and every
camera's mp4 exists with nb_frames (moov parse) == L. Everything else is skipped with a reason.
Census rules: cameras = declared ∪ camera directories on disk (30 Airbot repos
keep cam_high_rgb / cam_third_view on disk without declaring them; an undeclared camera is used only if complete);
the data schema is the union over every episode (majority type, missing columns null-filled), not episode 0's;
ee_kind / group come from the columns the parquet has (41 Leju / Unitree repos declare absent gripper columns);
slugs with stray spaces are caught; the data's task_index is checked against tasks.parquet and against each
episode's own episodes.jsonl text.

Census (manifest entry per repo): platform / end effector / fps / stats group, camera key map (OpenWAM head and
wrist rule) with resolution, codec + GOP + fps + start time probed on 2 files per camera, nb_frames vs rows, parquet
schema (declared-but-absent, present-but-undeclared, partial columns, type conflicts, list lengths), timestamp dt vs
1/fps, robot_type canonical, the website exclude list, action vs state per part (EEF, joints aligned by name, arm /
hand / gripper) with a verdict on ~12 episodes, gripper endpoints and polarity (from the gripper_mode annotation),
per-dimension liveness and q01/q99, subtask_annotation coverage against its vocabulary's null index, task text
checks, episode_index gaps.

Each repo is written to ``<dst>/.<repo>.tmp``, verified (episode table, contiguous index, schema, a round trip of
first/last episode vs the v2.1 parquet, torchcodec decode of first/last frames as the loader opens them), then
renamed. Re-runs skip repos whose final dir has meta/info.json; their census is re-read from ``<dst>/_census``.

    python scripts/data_prep/robocoin/convert_robocoin.py --src <root>/RoboCOIN --dst <root>/v3 \
        --pageassets <root>/pageassets --out <log dir> --workers 24

``<root>`` is the ``--root`` of download_robocoin.py and ``pageassets`` the files that fetch_pageassets.sh downloads.
Afterwards run episode_tasks.py --apply on ``<root>/v3``.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import multiprocessing
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aggregate as rc_agg  # noqa: E402  (stdlib: platform_of, pick_cams, classify)

CHUNKS_SIZE = 1000
DATA_FILE_BYTES = 100 * 2**20
SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-\.]*$")
LIVE_EPS = 1e-6
CENSUS_VERSION = "v2-1009"   # bump to re-census finished roots


# --------------------------------------------------------------------------- mp4 moov parse (stdlib)
_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}


def _boxes(buf, off, end):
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


def _sample_counts(buf, off, end, out):
    for typ, b0, b1 in _boxes(buf, off, end):
        if typ in _CONTAINERS:
            _sample_counts(buf, b0, b1, out)
        elif typ == b"hdlr":
            out.append(("hdlr", buf[b0 + 8:b0 + 12]))
        elif typ in (b"stsz", b"stz2"):
            out.append(("n", struct.unpack(">I", buf[b0 + 8:b0 + 12])[0]))


def mp4_frames(path: str) -> int:
    """Video-track sample count from the moov box (-1 = unreadable / no moov)."""
    try:
        with open(path, "rb") as f:
            fsize = os.fstat(f.fileno()).st_size
            off = 0
            while off + 8 <= fsize:
                f.seek(off)
                h = f.read(16)
                if len(h) < 8:
                    break
                size, typ = struct.unpack(">I4s", h[:8])
                if size == 1:
                    size = struct.unpack(">Q", h[8:16])[0]
                elif size == 0:
                    size = fsize - off
                if typ == b"moov":
                    f.seek(off)
                    buf = f.read(size)
                    out, cur, vid = [], None, []
                    _sample_counts(buf, 0, len(buf), out)
                    for k, v in out:
                        if k == "hdlr":
                            cur = v
                        elif k == "n" and cur == b"vide":
                            vid.append(v)
                    return vid[0] if vid else -1
                if size < 8:
                    break
                off += size
    except (OSError, struct.error):
        return -1
    return -1


def ffprobe_stream(path: str) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,start_time",
                        "-of", "json", path], capture_output=True, text=True, timeout=120)
    s = (json.loads(r.stdout or "{}").get("streams") or [{}])[0] if r.returncode == 0 else {}
    # keyframe spacing from packet flags (demux only, no decode)
    r2 = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=flags",
                         "-of", "csv=p=0", path], capture_output=True, text=True, timeout=300)
    flags = [ln.strip() for ln in r2.stdout.splitlines() if ln.strip()]
    kf = [i for i, f in enumerate(flags) if "K" in f]
    gaps = np.diff(kf) if len(kf) > 1 else np.array([len(flags)])
    s["packets"] = len(flags)
    s["keyframes"] = len(kf)
    s["gop_mean"] = float(np.mean(gaps)) if len(gaps) else None
    s["gop_max"] = int(np.max(gaps)) if len(gaps) else None
    return s


# --------------------------------------------------------------------------- helpers
class Skip(Exception):
    pass


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def _num_matrix(col: pa.ChunkedArray) -> np.ndarray | None:
    """[n, d] float64 for numeric scalar / fixed or constant-length list columns, else None."""
    a = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    t = a.type
    if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t):
        return np.asarray(a.to_numpy(zero_copy_only=False), dtype=np.float64).reshape(-1, 1)
    if pa.types.is_fixed_size_list(t) or pa.types.is_list(t) or pa.types.is_large_list(t):
        vt = t.value_type
        if not (pa.types.is_integer(vt) or pa.types.is_floating(vt) or pa.types.is_boolean(vt)):
            return None
        lens = pc.list_value_length(a).to_numpy(zero_copy_only=False)
        if len(lens) == 0 or lens.min() != lens.max():
            return None
        flat = np.asarray(pc.list_flatten(a).to_numpy(zero_copy_only=False), dtype=np.float64)
        return flat.reshape(len(lens), int(lens[0]))
    return None


def _list_lengths(col) -> tuple[int, int] | None:
    a = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if pa.types.is_fixed_size_list(a.type) or pa.types.is_list(a.type) or pa.types.is_large_list(a.type):
        lens = pc.list_value_length(a).to_numpy(zero_copy_only=False)
        return (int(lens.min()), int(lens.max())) if len(lens) else (0, 0)
    return None


def _names(feat: dict | None) -> list[str]:
    n = (feat or {}).get("names")
    if isinstance(n, dict):
        n = n.get("motors") or next(iter(n.values()), None)
    return [str(x) for x in (n or [])] if isinstance(n, list) else []


def _is_slug(text: str, repo: str) -> bool:
    """A task id stored where an instruction sentence belongs: the repo name, an identifier without spaces
    (``Galbot_G1_wipe_mirror``), or one with stray spaces (``Galbot_G1_Pull the curtains_1``): two or more
    underscores, which instruction sentences do not carry."""
    t = (text or "").strip()
    if not t:
        return False
    if t == repo or (" " not in t and SLUG_RE.match(t) is not None and ("_" in t or "-" in t)):
        return True
    return t.count("_") >= 2


def _norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", str(t)).strip().rstrip(".").lower()


def _side(name: str, d: int | None) -> int | None:
    n = name.lower()
    if "left" in n:
        return 0
    if "right" in n:
        return 1
    return d if d in (0, 1) else None


class Website:
    """The RoboCOIN website's assets (fetch_pageassets.sh): instruction text, exclude list, robot aliases."""

    def __init__(self, d: Path | None):
        self.cons, self.hub, self.exclude, self.aliases, self.hub_to_site = {}, {}, set(), {}, {}
        if d is None:
            return
        self.cons = json.loads((d / "consolidated_datasets.json").read_text())
        self.hub = json.loads((d / "hub_dataset_names.json").read_text()).get("huggingface", {})
        self.exclude = set(json.loads((d / "exclude.json").read_text()))
        self.aliases = json.loads((d / "robot_aliases.json").read_text())
        self.hub_to_site = {v: k for k, v in self.hub.items()}

    def site_name(self, repo: str) -> str:
        return self.hub_to_site.get(repo, repo)

    def entry(self, repo: str) -> dict | None:
        return self.cons.get(self.site_name(repo)) or self.cons.get(repo)

    def excluded(self, repo: str) -> bool:
        return repo in self.exclude or self.site_name(repo) in self.exclude or self.hub.get(repo) in self.exclude

    def unmatched_excludes(self, repos: list[str]) -> list[str]:
        hit = {n for r in repos for n in (r, self.site_name(r), self.hub.get(r)) if n}
        return sorted(self.exclude - hit)

    def robot_alias(self, robot_type: str | None) -> str | None:
        if not robot_type:
            return None
        key = robot_type.lower().replace("-", "").replace("_", "")
        for k, v in self.aliases.items():
            names = [k, v.get("common_name", "")] + list(v.get("aliases", []))
            if any(key == str(n).lower().replace("-", "").replace("_", "") for n in names if n):
                return v.get("common_name") or k
        return None


# --------------------------------------------------------------------------- per repo
class Acc:
    """Per-column liveness / range accumulator over every row of the repo (q01/q99 on sampled rows)."""

    def __init__(self):
        self.lo: dict[str, np.ndarray] = {}
        self.hi: dict[str, np.ndarray] = {}
        self.lens: dict[str, list[int]] = {}
        self.nonnum: set[str] = set()
        self.sample: dict[str, list[np.ndarray]] = {}

    def add(self, table: pa.Table, sample_cols: tuple[str, ...]):
        for name in table.column_names:
            col = table.column(name)
            try:
                ll = _list_lengths(col)
                m = _num_matrix(col)
            except Exception:  # noqa: BLE001  (null lists etc.)
                ll, m = None, None
            if ll is not None:
                cur = self.lens.setdefault(name, [ll[0], ll[1]])
                cur[0], cur[1] = min(cur[0], ll[0]), max(cur[1], ll[1])
            if m is None:
                self.nonnum.add(name)
                continue
            if len(m) == 0 or not np.isfinite(m).any():
                continue
            lo, hi = np.nanmin(m, 0), np.nanmax(m, 0)
            if name in self.lo and self.lo[name].shape == lo.shape:
                self.lo[name] = np.minimum(self.lo[name], lo)
                self.hi[name] = np.maximum(self.hi[name], hi)
            elif name not in self.lo:
                self.lo[name], self.hi[name] = lo, hi
            if name in sample_cols and (name not in self.sample or self.sample[name][0].shape[1] == m.shape[1]):
                self.sample.setdefault(name, []).append(m[:: max(1, len(m) // 50)])

    def report(self, feats: dict) -> dict:
        out = {}
        for name in sorted(self.lo):
            span = self.hi[name] - self.lo[name]
            names = _names(feats.get(name))
            dead = [names[i] if i < len(names) else i for i in np.where(span <= LIVE_EPS)[0].tolist()]
            out[name] = {"dims": int(len(span)), "live": int((span > LIVE_EPS).sum()), "dead": dead[:64],
                         "min": [round(float(x), 5) for x in self.lo[name][:128]],
                         "max": [round(float(x), 5) for x in self.hi[name][:128]]}
        for name, s in self.sample.items():
            m = np.concatenate(s)
            out.setdefault(name, {})["q01"] = [round(float(x), 5) for x in np.nanquantile(m, 0.01, axis=0)[:128]]
            out[name]["q99"] = [round(float(x), 5) for x in np.nanquantile(m, 0.99, axis=0)[:128]]
        return out


def _eq_frac(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.mean(np.all(np.abs(A - B) < 1e-6, axis=-1))) if len(A) else float("nan")


class Sem:
    """Action vs state on the raw rows of sampled episodes: EEF (eef_sim_pose_*) and joints aligned by NAME
    (state and action widths differ on whole platforms), plus arm / hand / gripper subsets. Verdict per part:
    state_t (action[t] == state[t] on >= 95 % of rows), state_t+1 (action[t] == state[t+1]), lag_k (best k in 1..5
    halves the k=0 error), neither, or unmeasured."""

    def __init__(self, feats: dict, present: set[str]):
        sn, an = _names(feats.get("observation.state")), _names(feats.get("action"))
        self.pairs = [(sn.index(n), j, n) for j, n in enumerate(an) if n in sn]
        self.has_eef = {"eef_sim_pose_state", "eef_sim_pose_action"} <= present
        self.has_joint = bool(self.pairs) and {"observation.state", "action"} <= present
        self.acc: dict[str, list] = {"eef": [], "joint": [], "arm": [], "hand": [], "gripper": []}

    @staticmethod
    def _measure(A, S):
        errs = [float(np.median(np.abs(A[: len(A) - k] - S[k:]).mean(-1))) for k in range(6)]
        return _eq_frac(A, S), _eq_frac(A[:-1], S[1:]), errs

    def add(self, tab: pa.Table):
        if tab.num_rows < 12:
            return
        if self.has_eef:
            S, A = _num_matrix(tab.column("eef_sim_pose_state")), _num_matrix(tab.column("eef_sim_pose_action"))
            if S is not None and A is not None and S.shape == A.shape:
                self.acc["eef"].append(self._measure(A, S))
        if self.has_joint:
            S, A = _num_matrix(tab.column("observation.state")), _num_matrix(tab.column("action"))
            si, ai = [p[0] for p in self.pairs], [p[1] for p in self.pairs]
            if S is not None and A is not None and max(si) < S.shape[1] and max(ai) < A.shape[1]:
                As, Ss = A[:, ai], S[:, si]
                self.acc["joint"].append(self._measure(As, Ss))
                for grp, pat in (("arm", "arm_joint"), ("hand", "hand_joint"), ("gripper", "gripper")):
                    idx = [k for k, p in enumerate(self.pairs) if pat in p[2]]
                    if idx:
                        self.acc[grp].append(self._measure(As[:, idx], Ss[:, idx]))

    @staticmethod
    def verdict(ms: list) -> dict:
        if not ms:
            return {"verdict": "unmeasured"}
        same = float(np.median([m[0] for m in ms]))
        nxt = float(np.median([m[1] for m in ms]))
        errs = np.median(np.array([m[2] for m in ms]), axis=0)
        k = int(np.argmin(errs))
        if same >= 0.95:
            v = "state_t"
        elif nxt >= 0.95:
            v = "state_t+1"
        elif k > 0 and errs[k] < 0.5 * errs[0]:
            v = f"lag_{k}"
        else:
            v = "neither"
        return {"verdict": v, "eq_same": round(same, 4), "eq_next": round(nxt, 4), "best_lag": k,
                "err_by_lag": [round(float(e), 6) for e in errs], "episodes": len(ms)}

    def report(self) -> dict:
        return {**{g: self.verdict(ms) for g, ms in self.acc.items()}, "joint_dims_aligned_by_name": len(self.pairs)}


class Grip:
    """Gripper endpoints and polarity per repo. Polarity from the per-frame gripper_mode annotation (index →
    open / closed from annotations/gripper_mode_annotation.jsonl): the mean value on 'open' rows vs 'closed' rows;
    without it, the first-frame value against the mid-range (episodes start open)."""

    def __init__(self, src: Path, feats: dict, present: set[str]):
        voc = {int(r["gripper_mode_index"]): str(r["gripper_mode"]).lower()
               for r in _jsonl(src / "annotations" / "gripper_mode_annotation.jsonl")}
        self.open_i = [i for i, t in voc.items() if t.startswith("open")]
        self.closed_i = [i for i, t in voc.items() if t.startswith("clos")]
        self.mode_col = "gripper_mode_state" if "gripper_mode_state" in present and voc else None
        self.series: list[tuple[str, str, int, int | None]] = []
        if "gripper_open_scale_state" in present:
            gn = _names(feats.get("gripper_open_scale_state")) or ["left", "right"]
            for d, n in enumerate(gn):
                self.series.append((f"gripper_open_scale_state[{n}]", "gripper_open_scale_state", d, _side(n, d)))
        for d, n in enumerate(_names(feats.get("observation.state"))):
            if "gripper" in n.lower():
                self.series.append((f"observation.state[{n}]", "observation.state", d, _side(n, None)))
        self.st = {lab: {"open": [], "closed": [], "first": [], "last": [], "sample": []} for lab, *_ in self.series}

    def add(self, tab: pa.Table):
        if not self.series:
            return
        mats: dict[str, np.ndarray | None] = {}
        mode = _num_matrix(tab.column(self.mode_col)) if self.mode_col and self.mode_col in tab.column_names else None
        for lab, col, d, side in self.series:
            if col not in mats:
                mats[col] = _num_matrix(tab.column(col)) if col in tab.column_names else None
            M = mats[col]
            if M is None or d >= M.shape[1] or len(M) == 0:
                continue
            x, s = M[:, d], self.st[lab]
            s["first"].append(float(x[0]))
            s["last"].append(float(x[-1]))
            s["sample"].append(x[:: max(1, len(x) // 50)])
            if mode is not None and side is not None and side < mode.shape[1]:
                s["open"].append(x[np.isin(mode[:, side], self.open_i)])
                s["closed"].append(x[np.isin(mode[:, side], self.closed_i)])

    def report(self) -> dict:
        out = {}
        for lab, s in self.st.items():
            if not s["sample"]:
                continue
            smp = np.concatenate(s["sample"])
            q01, q99 = (float(v) for v in np.nanquantile(smp, [0.01, 0.99]))
            o = np.concatenate(s["open"]) if s["open"] else np.zeros(0)
            c = np.concatenate(s["closed"]) if s["closed"] else np.zeros(0)
            r = {"q01": round(q01, 5), "q99": round(q99, 5), "first_mean": round(float(np.mean(s["first"])), 5),
                 "last_mean": round(float(np.mean(s["last"])), 5), "open_rows": int(o.size), "closed_rows": int(c.size),
                 "open_mean": round(float(o.mean()), 5) if o.size else None,
                 "closed_mean": round(float(c.mean()), 5) if c.size else None}
            if o.size > 20 and c.size > 20 and abs(o.mean() - c.mean()) > 1e-6:
                r["polarity"], r["polarity_source"] = ("open_high" if o.mean() > c.mean() else "open_low"), "gripper_mode"
            elif q99 - q01 > 1e-6:
                r["polarity"] = "open_high" if r["first_mean"] > (q01 + q99) / 2 else "open_low"
                r["polarity_source"] = "first frame (episodes start open)"
            else:
                r["polarity"], r["polarity_source"] = "constant", "range"
            out[lab] = r
        return out


class Subtask:
    """subtask_annotation coverage: a fixed-width int list whose 'no subtask' marker is the vocabulary's
    'null' index (annotations/subtask_annotations.jsonl), so list-level nulls say nothing."""

    def __init__(self, src: Path, present: set[str]):
        self.voc = {int(r["subtask_index"]): str(r["subtask"])
                    for r in _jsonl(src / "annotations" / "subtask_annotations.jsonl")}
        self.null_i = [i for i, t in self.voc.items() if t.strip().strip(".").lower() in ("null", "none", "")]
        self.special = {t.strip().strip(".").lower(): i for i, t in self.voc.items()
                        if t.strip().strip(".").lower() in ("null", "end", "abnormal", "static")}
        self.on = "subtask_annotation" in present
        self.rows = self.slot0 = self.slots = self.oov = self.list_nulls = 0

    def add(self, tab: pa.Table):
        if not self.on or "subtask_annotation" not in tab.column_names:
            return
        col = tab.column("subtask_annotation")
        self.list_nulls += col.null_count
        try:
            M = _num_matrix(col)
        except Exception:  # noqa: BLE001
            M = None
        if M is None:
            return
        M = M.astype(np.int64)
        nn = ~np.isin(M, self.null_i)
        self.rows += len(M)
        self.slot0 += int(nn[:, 0].sum())
        self.slots += int(nn.sum())
        if self.voc:
            self.oov += int((~np.isin(M, list(self.voc))).sum())

    def report(self) -> dict:
        return {"present": self.on, "has_vocab_jsonl": bool(self.voc), "vocab_size": len(self.voc),
                "special_indices": self.special, "rows": self.rows, "list_nulls": self.list_nulls,
                "slot0_labelled_frac": round(self.slot0 / self.rows, 4) if self.rows else None,
                "labelled_slots_per_row": round(self.slots / self.rows, 3) if self.rows else None,
                "out_of_vocab_values": self.oov}


def _task_texts(repo: str, src: Path, site: Website) -> tuple[dict[int, str], dict]:
    tasks = {int(t["task_index"]): str(t["task"]) for t in _jsonl(src / "meta" / "tasks.jsonl")}
    note: dict = {"n_tasks": len(tasks), "substituted": {}, "slug_count": 0}
    slugs = {i: t for i, t in tasks.items() if _is_slug(t, repo)}
    note["slug_count"] = len(slugs)
    if not slugs:
        return tasks, note
    instr, subs, source = None, [], None
    y = src / "info.yaml"
    if y.exists():
        try:
            import yaml
            d = yaml.safe_load(y.read_text()) or {}
            instr, subs, source = d.get("task_instruction"), d.get("sub_tasks") or [], "info.yaml"
        except Exception as e:  # noqa: BLE001
            note["info_yaml_error"] = f"{type(e).__name__}: {e}"
    if not instr:
        e = site.entry(repo)
        if e:
            instr, subs, source = e.get("task_instruction"), e.get("sub_tasks") or [], "consolidated_datasets.json"
    instr_list = instr if isinstance(instr, list) else ([instr] if instr else [])
    order = sorted(tasks)
    for i, t in slugs.items():
        pos = order.index(i)                       # "at the same index": rank of the task_index
        new = None
        if len(instr_list) == len(tasks) and isinstance(instr_list[pos], str):
            new = instr_list[pos]
        elif len(slugs) > 1 and len(subs) == len(tasks) and isinstance(subs[pos], str):
            new = subs[pos]
        elif len(instr_list) == 1:
            new = str(instr_list[0])
        if new and not _is_slug(new, repo):
            tasks[i] = new.strip()
            note["substituted"][str(i)] = {"from": t, "to": tasks[i], "source": source}
        else:
            note.setdefault("unresolved_slugs", []).append(t)
    return tasks, note


def _probe_fps(p: dict) -> float | None:
    fr = p.get("avg_frame_rate") or p.get("r_frame_rate")
    try:
        a, b = (float(x) for x in str(fr).split("/"))
        return a / b if b else None
    except (TypeError, ValueError):
        return None


def convert_repo(repo: str, src_root: Path, dst_root: Path, tsv_row: dict, site: Website, threads: int,
                 do_semantics: bool) -> dict:
    t0 = time.time()
    src = src_root / repo
    final = dst_root / repo
    census_p = dst_root / "_census" / f"{repo}.json"
    err_p = dst_root / "_census" / f"{repo}.error.json"
    if (final / "meta" / "info.json").exists() and census_p.exists():
        c = json.loads(census_p.read_text())
        if c.get("census_version") == CENSUS_VERSION:
            c["status_this_run"] = "exists"
            return c
    census_p.parent.mkdir(parents=True, exist_ok=True)
    if not (src / "meta" / "info.json").exists():
        c = {"repo": repo, "status": "empty", "status_this_run": "empty", "census_version": CENSUS_VERSION,
             "episodes": {"declared": 0}, "note": "no meta/info.json in the mirror"}
        census_p.write_text(json.dumps(c, indent=1))
        return c
    info = json.loads((src / "meta" / "info.json").read_text())
    if info.get("codebase_version") != "v2.1":
        raise RuntimeError(f"{repo}: codebase_version {info.get('codebase_version')}")
    fps = float(info["fps"])
    feats = dict(info["features"])
    csize = int(info.get("chunks_size") or 1000)
    eps_meta = sorted(_jsonl(src / "meta" / "episodes.jsonl"), key=lambda e: int(e["episode_index"]))
    if not eps_meta:
        c = {"repo": repo, "status": "empty", "status_this_run": "empty", "census_version": CENSUS_VERSION,
             "robot_type": info.get("robot_type"), "episodes": {"declared": 0}}
        census_p.write_text(json.dumps(c, indent=1))
        return c
    tasks, task_note = _task_texts(repo, src, site)
    orig_to_new = {v["from"]: v["to"] for v in task_note["substituted"].values()}

    def dpath(ep):
        return src / info["data_path"].format(episode_chunk=ep // csize, episode_index=ep)

    def vpath(ep, k):
        return src / info["video_path"].format(episode_chunk=ep // csize, video_key=k, episode_index=ep)

    # cameras: declared in info.json vs camera directories on disk
    declared_v = [k for k, v in feats.items() if v.get("dtype") == "video"]
    disk_v = sorted({p.name for p in (src / "videos").glob("chunk-*/*") if p.is_dir()})
    undeclared = [k for k in disk_v if k not in declared_v]
    not_on_disk = [k for k in declared_v if k not in disk_v]
    vkeys = [k for k in declared_v if k in disk_v] + undeclared
    if not vkeys:
        raise RuntimeError(f"{repo}: no camera directories (declared {declared_v}, on disk {disk_v})")

    on_disk = {int(m.group(1)) for p in (src / "data").rglob("episode_*.parquet")
               if (m := re.search(r"episode_(\d+)\.parquet$", p.name))}
    declared = {int(e["episode_index"]) for e in eps_meta}
    skipped: dict[int, str] = {e: "parquet on disk but not in episodes.jsonl" for e in sorted(on_disk - declared)}

    # nb_frames of every mp4 (moov parse) and every parquet schema (footer), I/O bound → threads
    jobs = [(int(e["episode_index"]), k) for e in eps_meta for k in vkeys]
    with ThreadPoolExecutor(threads) as ex:
        nbf = dict(zip(jobs, ex.map(lambda j: mp4_frames(str(vpath(*j))) if vpath(*j).exists() else -2, jobs)))
        eps_i = [int(e["episode_index"]) for e in eps_meta]
        schemas = dict(zip(eps_i, ex.map(lambda ep: pq.read_schema(str(dpath(ep))) if dpath(ep).exists() else None,
                                         eps_i)))
    lens_meta = {int(e["episode_index"]): int(e["length"]) for e in eps_meta}
    cam_notes: dict = {}
    for k in list(undeclared):                     # an undeclared camera is used only if complete
        bad = sum(1 for ep in eps_i if nbf[(ep, k)] != lens_meta[ep])
        if bad:
            vkeys.remove(k)
            cam_notes[k] = f"undeclared camera dropped: {bad} episode(s) missing or with another frame count"
    # union schema over every episode, in first-seen order, majority type per column
    counts: collections.Counter = collections.Counter()
    types: dict[str, collections.Counter] = {}
    order: list[str] = []
    first_schema = next((s for s in schemas.values() if s is not None), None)
    for s in schemas.values():
        if s is None:
            continue
        for f in s:
            if f.name not in counts:
                order.append(f.name)
            counts[f.name] += 1
            types.setdefault(f.name, collections.Counter())[f.type] += 1
    if first_schema is None:
        raise RuntimeError(f"{repo}: no readable parquet")
    canon = pa.schema([pa.field(n, types[n].most_common(1)[0][0]) for n in order], metadata=first_schema.metadata)
    n_schema = sum(1 for s in schemas.values() if s is not None)
    schema_info = {"episodes_read": n_schema,
                   "columns_partial": {n: c for n, c in counts.items() if c < n_schema},
                   "type_conflicts": {n: {str(t): c for t, c in types[n].items()} for n in order if len(types[n]) > 1},
                   "distinct_schemas": len({tuple((f.name, str(f.type)) for f in s) for s in schemas.values() if s})}
    present = set(canon.names)

    tmp = dst_root / f".{repo}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "meta" / "episodes" / "chunk-000").mkdir(parents=True)

    acc = Acc()
    sample_cols = tuple(c for c in ("gripper_open_scale_state", "gripper_open_scale_action", "observation.state",
                                    "action", "eef_sim_pose_state", "eef_sim_pose_action") if c in present)
    sem = Sem(feats, present)
    grip = Grip(src, feats, present)
    sub = Subtask(src, present)
    sem_every = max(1, len(eps_meta) // 12)
    coerced, null_filled = 0, collections.Counter()
    writer, file_counter, file_bytes = None, -1, DATA_FILE_BYTES
    ep_rows: list[dict] = []
    total = 0
    links = {"link": 0, "copy": 0}
    dt_bad, dt_med, ts0 = [], [], []
    ti_missing_eps, ti_text_mismatch_eps = 0, 0
    ti_pairs: dict[tuple, int] = {}
    ep_slug_texts: set[str] = set()
    for n_e, e in enumerate(eps_meta):
        ep = int(e["episode_index"])
        L = int(e["length"])
        try:
            p = dpath(ep)
            if not p.exists():
                raise Skip("no parquet")
            tab = pq.read_table(str(p))
            if tab.num_rows != L:
                raise Skip(f"parquet has {tab.num_rows} rows, episodes.jsonl length {L}")
            fi = tab.column("frame_index").to_numpy() if "frame_index" in tab.column_names else None
            if fi is None or not np.array_equal(fi, np.arange(L)):
                raise Skip("frame_index is not 0..L-1")
            if "episode_index" in tab.column_names:
                ei = tab.column("episode_index").to_numpy()
                if not (ei == ep).all():
                    raise Skip(f"episode_index column {np.unique(ei)[:3].tolist()} != {ep}")
            for k in vkeys:
                n = nbf[(ep, k)]
                if n == -2:
                    raise Skip(f"missing mp4 {k}")
                if n != L:
                    raise Skip(f"{k} has {n} frames, parquet {L} rows")
            if not tab.schema.equals(canon, check_metadata=False):
                for f in canon:
                    if f.name not in tab.column_names:
                        tab = tab.append_column(f, pa.nulls(L, f.type))
                        null_filled[f.name] += 1
                try:
                    tab = tab.select(canon.names).cast(canon)
                except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError) as x:
                    raise Skip(f"schema cannot be cast to the repo's union schema: {x}") from x
                coerced += 1
        except Skip as s:
            skipped[ep] = str(s)
            continue
        # census on the raw rows
        acc.add(tab, sample_cols)
        grip.add(tab)
        sub.add(tab)
        if n_e % sem_every == 0:
            sem.add(tab)
        if "timestamp" in tab.column_names:
            ts = tab.column("timestamp").to_numpy().astype(np.float64)
            ts0.append(float(ts[0]) if L else 0.0)
            if L > 1:
                dt = np.diff(ts)
                dt_med.append(float(np.median(dt)))
                dt_bad.append(float(np.mean(np.abs(dt - 1 / fps) > 0.25 / fps)))
        ep_tasks = [tasks.get(int(t), str(t)) if isinstance(t, int) else orig_to_new.get(str(t), str(t))
                    for t in (e.get("tasks") or [])]
        ep_slug_texts |= {t for t in ep_tasks if _is_slug(t, repo)}
        if "task_index" in tab.column_names:      # the language the loader serves: tasks[data task_index]
            tis = sorted(set(np.unique(tab.column("task_index").to_numpy()).tolist()))
            if any(t not in tasks for t in tis):
                ti_missing_eps += 1
            ep_norm = {_norm_text(t) for t in ep_tasks}
            if ep_norm and any(t in tasks and _norm_text(tasks[t]) not in ep_norm for t in tis):
                ti_text_mismatch_eps += 1
                for t in tis:
                    if t in tasks and len(ti_pairs) < 40:
                        key = (int(t), tasks[t], ep_tasks[0] if ep_tasks else "")
                        ti_pairs[key] = ti_pairs.get(key, 0) + 1
        # rewrite index → global contiguous
        new_index = pa.array(np.arange(total, total + L, dtype=np.int64))
        if "index" in tab.column_names:
            tab = tab.set_column(tab.column_names.index("index"), pa.field("index", pa.int64()), new_index)
        else:
            tab = tab.append_column(pa.field("index", pa.int64()), new_index)
        if file_bytes >= DATA_FILE_BYTES:
            if writer is not None:
                writer.close()
            file_counter += 1
            path = tmp / "data" / f"chunk-{file_counter // CHUNKS_SIZE:03d}" / f"file-{file_counter % CHUNKS_SIZE:03d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            writer, file_bytes = pq.ParquetWriter(str(path), tab.schema, compression="snappy"), 0
        if not tab.schema.equals(writer.schema, check_metadata=False):
            tab = tab.cast(writer.schema)
        writer.write_table(tab, row_group_size=L)
        file_bytes += tab.nbytes
        pos = len(ep_rows)
        row = {"episode_index": ep, "tasks": ep_tasks, "length": L,
               "data/chunk_index": file_counter // CHUNKS_SIZE, "data/file_index": file_counter % CHUNKS_SIZE,
               "dataset_from_index": total, "dataset_to_index": total + L}
        for k in vkeys:
            dstv = tmp / "videos" / k / f"chunk-{pos // CHUNKS_SIZE:03d}" / f"file-{pos % CHUNKS_SIZE:03d}.mp4"
            dstv.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(vpath(ep, k), dstv)
                links["link"] += 1
            except OSError as x:
                raise RuntimeError(f"{repo}: hardlink failed for {vpath(ep, k)} ({x}); refusing to copy "
                                   "(--src and --dst must be on the same filesystem)") from x
            row.update({f"videos/{k}/chunk_index": pos // CHUNKS_SIZE, f"videos/{k}/file_index": pos % CHUNKS_SIZE,
                        f"videos/{k}/from_timestamp": 0.0, f"videos/{k}/to_timestamp": L / fps})
        row.update({"meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0})
        ep_rows.append(row)
        total += L
    if writer is not None:
        writer.close()
    if not ep_rows:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"{repo}: no convertible episodes ({len(skipped)} skipped: "
                           f"{dict(list(_reason_counts(skipped).items())[:5])})")

    # cameras: probe 2 files each (codec, GOP, fps, start time); undeclared ones get a feature entry
    vfeat = info.get("video_features") or {}
    cam_info = {}
    probe_eps = sorted({ep_rows[0]["episode_index"], ep_rows[len(ep_rows) // 2]["episode_index"]})
    for k in vkeys:
        probes = []
        for pe in probe_eps:
            try:
                probes.append(ffprobe_stream(str(vpath(pe, k))))
            except Exception as x:  # noqa: BLE001
                probes.append({"error": f"{type(x).__name__}: {x}"})
        p0 = next((p for p in probes if p.get("codec_name")), {})
        if k in undeclared:
            feats[k] = {"dtype": "video", "shape": [p0.get("height"), p0.get("width"), 3],
                        "names": ["height", "width", "channels"],
                        "info": {"video.height": p0.get("height"), "video.width": p0.get("width"),
                                 "video.codec": p0.get("codec_name"), "video.pix_fmt": p0.get("pix_fmt"),
                                 "video.fps": _probe_fps(p0), "video.is_depth_map": False, "has_audio": False},
                        "note": "on disk in the mirror but not declared in the v2.1 info.json"}
        fi = feats[k].get("info") or {}
        vf = vfeat.get(k) or {}
        vfps = fi.get("video.fps") or vf.get("fps")
        pf = _probe_fps(p0)
        starts = [float(p["start_time"]) for p in probes if p.get("start_time") not in (None, "N/A")]
        cam_info[k.replace("observation.images.", "")] = {
            "shape": feats[k].get("shape") or [], "declared": k not in undeclared,
            "declared_codec": fi.get("video.codec") or vf.get("codec"), "video_fps": vfps, "probed_fps": pf,
            "fps_matches_info": (vfps is None) or abs(float(vfps) - fps) < 1e-6,
            "probed_fps_matches_info": pf is not None and abs(pf - fps) < 1e-3,
            "start_time_max": max(starts) if starts else None, "probes": probes}

    # tasks.parquet (verbatim numbering, slugs substituted) and the episodes table
    import pandas as pd
    used_ti = sorted(tasks)
    pd.DataFrame({"task_index": used_ti}, index=[tasks[i] for i in used_ti]).to_parquet(tmp / "meta" / "tasks.parquet")
    ep_schema = pa.schema(
        [("episode_index", pa.int64()), ("tasks", pa.list_(pa.string())), ("length", pa.int64()),
         ("data/chunk_index", pa.int64()), ("data/file_index", pa.int64()),
         ("dataset_from_index", pa.int64()), ("dataset_to_index", pa.int64())]
        + [(f"videos/{k}/{f}", t) for k in vkeys for f, t in
           (("chunk_index", pa.int64()), ("file_index", pa.int64()), ("from_timestamp", pa.float64()),
            ("to_timestamp", pa.float64()))]
        + [("meta/episodes/chunk_index", pa.int64()), ("meta/episodes/file_index", pa.int64())])
    pq.write_table(pa.Table.from_pylist(ep_rows, schema=ep_schema),
                   str(tmp / "meta" / "episodes" / "chunk-000" / "file-000.parquet"), compression="snappy")
    for name in ("episodes.jsonl", "tasks.jsonl", "episodes_stats.jsonl", "stats.json"):
        if (src / "meta" / name).exists():
            shutil.copyfile(src / "meta" / name, tmp / "meta" / f"v21_{name}")
    for name in ("info.yaml", "README.md"):
        if (src / name).exists():
            shutil.copyfile(src / name, tmp / name)
    if (src / "annotations").is_dir():
        shutil.copytree(src / "annotations", tmp / "annotations")
    (tmp / "meta" / "skipped_episodes.json").write_text(json.dumps(
        {"total_skipped": len(skipped), "skipped": {str(k): v for k, v in sorted(skipped.items())}}, indent=1))

    v3_feats = {k: v for k, v in feats.items() if v.get("dtype") != "video" or k in vkeys}
    v3 = {k: v for k, v in info.items() if k not in ("total_chunks", "total_videos")}
    v3.update({"codebase_version": "v3.0", "total_episodes": len(ep_rows), "total_frames": total,
               "total_tasks": len(tasks), "chunks_size": CHUNKS_SIZE, "data_files_size_in_mb": 100,
               "video_files_size_in_mb": 500, "splits": {"train": f"0:{len(ep_rows)}"},
               "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
               "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
               "features": v3_feats,
               "dpc_conversion": {"from": f"RoboCOIN/{repo} (LeRobot v2.1)", "date": time.strftime("%Y-%m-%d"),
                                   "script": "scripts/data_prep/robocoin/convert_robocoin.py",
                                   "census_version": CENSUS_VERSION,
                                   "videos": "one hardlinked mp4 per episode per camera, from_timestamp 0",
                                   "episode_index": "verbatim (may have gaps)", "index": "global, contiguous",
                                   "schema": "union over episodes; columns missing in an episode are null-filled",
                                   "features": "verbatim from v2.1 (declared-but-absent columns kept); "
                                               "undeclared cameras on disk added"}})
    # the tmp dir only becomes <dst>/<repo> (the completion marker) after verify passes
    (tmp / "meta" / "info.json").write_text(json.dumps(v3, indent=4))
    try:
        checks = verify(tmp, v3, ep_rows, vkeys, dpath, tasks)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if final.exists():
        shutil.rmtree(final)
    os.rename(tmp, final)

    # ---------------------------------------------------------------- census
    keys_short = [k.replace("observation.images.", "") for k in vkeys]
    cams = rc_agg.pick_cams(vkeys)
    feats_present = {k: v for k, v in feats.items() if k in present or v.get("dtype") == "video"}
    cls = rc_agg.classify({**info, "features": feats_present})       # from the columns the parquet has
    cls_declared = rc_agg.classify(info)
    # as aggregate.py: the website's robot_name first, then info.json robot_type, then the name
    site_entry = site.entry(repo) or {}
    cons_name = site_entry.get("robot_name")
    if isinstance(cons_name, list):
        cons_name = cons_name[0] if cons_name else None
    platform = rc_agg.platform_of(str(cons_name or info.get("robot_type") or ""), f"RoboCOIN/{repo}")
    platform_clean = platform.replace(" [by repo name]", "")
    declared_cols = {k for k, v in feats.items() if v.get("dtype") not in ("video", "image")}
    sem_old = None
    if do_semantics:
        try:
            import semantics_probe as sp
            sem_old = sp.probe_repo(f"RoboCOIN/{repo}", str(src), 10)
            sem_old = {k: v for k, v in sem_old.items() if k not in ("state_names", "action_names")}
        except Exception as x:  # noqa: BLE001
            sem_old = {"error": f"{type(x).__name__}: {x}"}
    gaps = sorted(set(range(max(declared) + 1)) - declared) if declared else []
    conv_ids = {r["episode_index"] for r in ep_rows}
    conv_gaps = sorted(set(range(max(conv_ids) + 1)) - conv_ids)
    lengths = np.array([r["length"] for r in ep_rows])
    group = f"{platform_clean}|{cls.get('ee_kind')}|{fps:g}"
    census = {
        "repo": repo, "status": "ok", "status_this_run": "converted", "census_version": CENSUS_VERSION,
        "seconds": round(time.time() - t0, 1), "root": str(final),
        "robot_type": info.get("robot_type"),
        "robot_type_canonical": site.robot_alias(cons_name) or site.robot_alias(info.get("robot_type")) or platform_clean,
        "platform": platform, "website_robot_name": cons_name, "ee_kind": cls.get("ee_kind"),
        "ee_kind_declared": cls_declared.get("ee_kind"), "fps": fps, "group": group,
        "group_declared": f"{platform_clean}|{cls_declared.get('ee_kind')}|{fps:g}",
        "platform_matches_tsv": (tsv_row or {}).get("platform") in (None, platform),
        "tsv": {k: tsv_row.get(k) for k in ("platform", "platform_ee", "ee_kind", "cams", "gated")} if tsv_row else None,
        "website_excluded": site.excluded(repo),
        "classify": cls,
        "cameras": {"keys": keys_short, "openwam": cams, "per_camera": cam_info, "declared": declared_v,
                    "on_disk": disk_v, "on_disk_not_declared": undeclared, "declared_not_on_disk": not_on_disk,
                    "notes": cam_notes},
        "episodes": {"declared": len(declared), "on_disk": len(on_disk), "converted": len(ep_rows),
                     "skipped": len(skipped), "skip_reasons": _reason_counts(skipped),
                     "index_gaps_declared": len(gaps), "index_gaps": len(conv_gaps), "gaps_first": conv_gaps[:20],
                     "frames": int(total), "hours": round(total / fps / 3600, 3),
                     "len_rows": {"min": int(lengths.min()), "median": float(np.median(lengths)), "max": int(lengths.max())}},
        "schema": {"declared_absent": sorted(declared_cols - present), "undeclared_present": sorted(present - declared_cols),
                   "list_lengths": {k: v for k, v in acc.lens.items()}, "non_numeric": sorted(acc.nonnum),
                   "episodes_cast_to_union": coerced, "null_filled_columns": dict(null_filled), **schema_info,
                   "state_names": _names(feats.get("observation.state")), "action_names": _names(feats.get("action"))},
        "timestamps": {"dt_median": float(np.median(dt_med)) if dt_med else None, "one_over_fps": 1 / fps,
                       "frac_rows_dt_off_25pct_median": float(np.median(dt_bad)) if dt_bad else None,
                       "frac_rows_dt_off_25pct_max": float(np.max(dt_bad)) if dt_bad else None,
                       "first_ts_max": float(np.max(ts0)) if ts0 else None},
        "columns": acc.report(feats),
        "gripper": grip.report(),
        "subtask_annotation": sub.report(),
        "tasks": {**task_note, "texts": {str(i): t for i, t in sorted(tasks.items())},
                  "episodes_task_index_not_in_tasks": ti_missing_eps,
                  "episodes_task_text_differs_from_jsonl": ti_text_mismatch_eps,
                  "task_text_pairs": [{"task_index": k[0], "tasks_jsonl": k[1], "episodes_jsonl": k[2], "episodes": v}
                                      for k, v in ti_pairs.items()],
                  "episode_slug_texts": sorted(ep_slug_texts)[:20],
                  "underscore_texts": sorted({t for t in tasks.values() if "_" in t})[:20]},
        "semantics": sem.report(), "semantics_probe": sem_old, "videos": links, "checks": checks,
    }
    census_p.write_text(json.dumps(census, indent=1, default=str))
    if err_p.exists():
        err_p.unlink()
    return census


def _reason_counts(skipped: dict[int, str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in skipped.values():
        key = re.sub(r"\d+", "N", r)
        out[key] = out.get(key, 0) + 1
    return out


# --------------------------------------------------------------------------- verify
def verify(root: Path, info: dict, ep_rows: list[dict], vkeys: list[str], dpath, tasks: dict[int, str]) -> dict:
    eps = pq.read_table(str(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")).to_pandas()
    assert eps.episode_index.is_monotonic_increasing and eps.episode_index.is_unique, "episode_index order"
    assert int(eps.dataset_from_index.iloc[0]) == 0
    assert (eps.dataset_from_index.to_numpy()[1:] == eps.dataset_to_index.to_numpy()[:-1]).all(), "from/to gap"
    assert int(eps.length.sum()) == info["total_frames"] == int(eps.dataset_to_index.iloc[-1]), "frame totals"
    files = sorted((root / "data").rglob("*.parquet"))
    rows, schema0 = 0, None
    for p in files:
        s = pq.read_schema(str(p))
        schema0 = schema0 or s
        assert s.equals(schema0, check_metadata=False), f"{p}: schema differs between data files"
        cols = ["index", "episode_index", "frame_index"] + [c for c in ("task_index", "timestamp") if c in s.names]
        t = pq.read_table(str(p), columns=cols)
        idx = t.column("index").to_numpy()
        if "task_index" in cols:
            bad = set(np.unique(t.column("task_index").to_numpy()).tolist()) - set(tasks)
            assert not bad, f"{p}: data task_index {sorted(bad)[:5]} not in tasks.parquet"
        assert (np.diff(idx) == 1).all() and idx[0] == rows, f"{p}: index not contiguous"
        rows += len(idx)
    assert rows == info["total_frames"], f"data rows {rows} != {info['total_frames']}"
    # round trip: first and last episode, every column but index
    for r in (ep_rows[0], ep_rows[-1]):
        p = root / info["data_path"].format(chunk_index=r["data/chunk_index"], file_index=r["data/file_index"])
        got = pq.read_table(str(p), filters=[("episode_index", "=", r["episode_index"])])
        ref = pq.read_table(str(dpath(r["episode_index"])))
        for name in ref.column_names:
            if name == "index":
                continue
            a, b = got.column(name), ref.column(name).cast(got.schema.field(name).type)
            if not a.equals(b):
                ma, mb = _num_matrix(a), _num_matrix(b)
                assert ma is not None and mb is not None and np.array_equal(ma, mb, equal_nan=True), \
                    f"round trip {name} ep {r['episode_index']}"
        gi = got.column("index").to_numpy()
        assert gi[0] == r["dataset_from_index"] and gi[-1] == r["dataset_to_index"] - 1, "index range"
    # decode as the loader opens files (torchcodec, seek_mode approximate, 1 thread)
    from torchcodec.decoders import VideoDecoder
    pick = sorted({0, len(ep_rows) // 2, len(ep_rows) - 1})
    shapes = {}
    for i in pick:
        r = ep_rows[i]
        for k in vkeys:
            p = root / info["video_path"].format(video_key=k, chunk_index=r[f"videos/{k}/chunk_index"],
                                                 file_index=r[f"videos/{k}/file_index"])
            d = VideoDecoder(str(p), num_ffmpeg_threads=1, seek_mode="approximate")
            fr = d.get_frames_at(indices=[0, r["length"] - 1]).data
            assert fr.shape[0] == 2, f"{p}: decoded {fr.shape[0]} frames"
            shapes[k] = list(fr.shape[1:])
    # the training loader's own meta path: load_v3_meta_narrow + records + the per-mp4 duration check
    repo_root = str(HERE.parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from data.lerobot_mixture import drop_episodes_past_video_end, load_v3_meta_narrow
    from data.lerobot_robocasa import _build_episode_records, _drop_episodes_missing_shards
    li, edf, ltasks = load_v3_meta_narrow(root, vkeys)
    recs = _build_episode_records(edf, vkeys)
    assert len(_drop_episodes_missing_shards(root, li, recs)) == len(recs), "loader: missing shards"
    t0 = time.time()
    kept = drop_episodes_past_video_end(root, li, recs, float(li["fps"]), root.name)
    av_s = time.time() - t0
    assert len(kept) == len(recs), f"loader: {len(recs) - len(kept)} episodes past their mp4 end"
    # episodes.jsonl task strings vs tasks.jsonl (the data's task_index → tasks.parquet is what the loader reads)
    have = set(ltasks.values())
    off = [r["episode_index"] for r in ep_rows if not set(r["tasks"]) <= have]
    ex = sorted({t for r in ep_rows for t in r["tasks"] if t not in have})[:3]
    return {"data_files": len(files), "decoded_videos": len(pick) * len(vkeys), "round_trip_eps": 2,
            "decoded_shapes": shapes, "loader_meta_ok": True,
            "episodes_whose_jsonl_task_is_not_in_tasks_jsonl": len(off), "jsonl_task_examples": ex,
            "loader_av_open_ms_per_file": round(1000 * av_s / max(1, len(recs) * len(vkeys)), 2)}


# --------------------------------------------------------------------------- main
def _run(a):
    repo, src, dst, row, pageassets, threads, sem = a
    try:
        return convert_repo(repo, src, dst, row, Website(pageassets), threads, sem)
    except Exception:
        err = {"repo": repo, "status": "error", "status_this_run": "error", "error": traceback.format_exc()[-3000:]}
        p = dst / "_census" / f"{repo}.error.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(err, indent=1))
        return err


def summarize(results: list[dict], site: Website | None = None) -> dict:
    ok = [r for r in results if r.get("status") == "ok"]
    groups: dict[str, dict] = {}
    for r in ok:
        g = groups.setdefault(r["group"], {"repos": 0, "episodes": 0, "frames": 0, "hours": 0.0, "fps": r["fps"],
                                           "platform": r["platform"], "ee_kind": r["ee_kind"]})
        g["repos"] += 1
        g["episodes"] += r["episodes"]["converted"]
        g["frames"] += r["episodes"]["frames"]
        g["hours"] = round(g["hours"] + r["episodes"]["hours"], 3)
    codecs: dict[str, int] = {}
    for r in ok:
        for c in r["cameras"]["per_camera"].values():
            for pr in c["probes"]:
                key = f"{pr.get('codec_name')}/gop{int(round(pr['gop_mean'])) if pr.get('gop_mean') else '?'}"
                codecs[key] = codecs.get(key, 0) + 1
    skip_tot: collections.Counter = collections.Counter()
    for r in ok:
        skip_tot.update(r["episodes"]["skip_reasons"])
    verdicts = {part: collections.Counter() for part in ("eef", "joint")}
    vhours = {part: collections.Counter() for part in ("eef", "joint")}
    pol: collections.Counter = collections.Counter()
    for r in ok:
        for part in verdicts:
            v = (r["semantics"].get(part) or {}).get("verdict", "unmeasured")
            verdicts[part][v] += 1
            vhours[part][v] += r["episodes"]["hours"]
        for lab, g in r.get("gripper", {}).items():
            pol[f"{lab.split('[')[0]}:{g.get('polarity')}:{g.get('polarity_source')}"] += 1

    def lst(pred):
        return sorted(r["repo"] for r in ok if pred(r))
    qc = {
        "cameras_on_disk_not_declared": lst(lambda r: r["cameras"]["on_disk_not_declared"]),
        "cameras_declared_not_on_disk": lst(lambda r: r["cameras"]["declared_not_on_disk"]),
        "ee_kind_present_differs_from_declared": lst(lambda r: r["ee_kind"] != r["ee_kind_declared"]),
        "task_text_differs": {r["repo"]: r["tasks"]["episodes_task_text_differs_from_jsonl"] for r in ok
                              if r["tasks"]["episodes_task_text_differs_from_jsonl"]},
        "task_index_not_in_tasks": lst(lambda r: r["tasks"]["episodes_task_index_not_in_tasks"]),
        "unresolved_slugs": lst(lambda r: r["tasks"].get("unresolved_slugs")),
        "underscore_task_texts_left": {r["repo"]: r["tasks"]["underscore_texts"] for r in ok if r["tasks"]["underscore_texts"]},
        "episode_slug_texts": {r["repo"]: r["tasks"]["episode_slug_texts"] for r in ok if r["tasks"]["episode_slug_texts"]},
        "schema_partial_columns": {r["repo"]: r["schema"]["columns_partial"] for r in ok if r["schema"]["columns_partial"]},
        "schema_type_conflicts": {r["repo"]: r["schema"]["type_conflicts"] for r in ok if r["schema"]["type_conflicts"]},
        "probed_fps_mismatch": lst(lambda r: any(not c["probed_fps_matches_info"] for c in r["cameras"]["per_camera"].values())),
        "video_start_time_nonzero": lst(lambda r: any((c.get("start_time_max") or 0) > 1e-3
                                                      for c in r["cameras"]["per_camera"].values())),
        "website_exclude_names_unmatched": site.unmatched_excludes([r["repo"] for r in results]) if site else None,
        "skip_reason_totals": dict(skip_tot),
        "semantics_verdict_repos": {k: dict(v) for k, v in verdicts.items()},
        "semantics_verdict_hours": {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in vhours.items()},
        "gripper_polarity": dict(pol),
        "loader_build_av_open_s": round(sum((r["checks"].get("loader_av_open_ms_per_file") or 0) / 1000
                                            * r["episodes"]["converted"] * len(r["cameras"]["keys"]) for r in ok), 1),
    }
    return {"repos_ok": len(ok), "repos_empty": sorted(r["repo"] for r in results if r.get("status") == "empty"),
            "repos_error": sorted(r["repo"] for r in results if r.get("status") not in ("ok", "empty")),
            "episodes": sum(r["episodes"]["converted"] for r in ok),
            "skipped": sum(r["episodes"]["skipped"] for r in ok),
            "frames": sum(r["episodes"]["frames"] for r in ok),
            "hours": round(sum(r["episodes"]["hours"] for r in ok), 1),
            "hardlinks": sum(r["videos"]["link"] for r in ok),
            "website_excluded": sorted(r["repo"] for r in ok if r.get("website_excluded")),
            "groups": dict(sorted(groups.items(), key=lambda kv: -kv[1]["hours"])),
            "codec_gop_probe_counts": dict(sorted(codecs.items(), key=lambda kv: -kv[1])),
            "qc": qc}


NOT_DATASETS = {"pageAssets"}   # an org repo with the website's assets, not a dataset


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--repos-tsv", type=Path, default=None,
                    help="optional: the repos.tsv of aggregate.py, copied into the census for provenance only")
    ap.add_argument("--pageassets", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True, help="log / manifest copy dir")
    ap.add_argument("--repos", nargs="*", default=None, help="repo names (default: every dir under --src)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8, help="moov-parse threads per repo")
    ap.add_argument("--no-semantics", action="store_true")
    args = ap.parse_args()
    os.umask(0o002)
    args.dst.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = {}
    if args.repos_tsv is not None:
        with open(args.repos_tsv) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                rows[r["id"].split("/")[-1]] = r
    names = args.repos or sorted(p.name for p in args.src.iterdir() if p.is_dir() and p.name not in NOT_DATASETS)
    empty = sorted(n for n in names if not (args.src / n / "meta" / "info.json").exists())
    print(f"{len(names)} repos to convert (not datasets, skipped: {sorted(NOT_DATASETS)}); "
          f"without meta/info.json: {empty}", flush=True)

    def size(n):
        return sum(1 for _ in (args.src / n / "data").rglob("*.parquet")) if (args.src / n / "data").exists() else 0
    order = sorted(names, key=size, reverse=True)          # biggest first: the tail finishes together
    tasks = [(n, args.src, args.dst, rows.get(n, {}), args.pageassets, args.threads, not args.no_semantics)
             for n in order]
    results, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for i, r in enumerate(ex.map(_run, tasks, chunksize=1)):
            results.append(r)
            e = r.get("episodes") or {}
            print(f"[{i + 1}/{len(tasks)} {time.time() - t0:7.0f}s] {r['repo']}: {r.get('status_this_run')} "
                  f"eps {e.get('converted')} skipped {e.get('skipped')} h {e.get('hours')} "
                  f"{(r.get('error') or '').strip().splitlines()[-1] if r.get('error') else ''}", flush=True)
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "src": str(args.src), "dst": str(args.dst),
                "census_version": CENSUS_VERSION, "not_datasets": sorted(NOT_DATASETS),
                "empty_repo_dirs": empty, "summary": summarize(results, Website(args.pageassets)),
                "repos": {r["repo"]: r for r in sorted(results, key=lambda r: r["repo"])}}
    for p in (args.dst / "robocoin_manifest.json", args.out / "robocoin_manifest.json"):
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=1, default=str))
        os.replace(tmp, p)
    s = manifest["summary"]
    print(f"SUMMARY repos ok {s['repos_ok']}/{len(tasks)} episodes {s['episodes']} skipped {s['skipped']} "
          f"frames {s['frames']} hours {s['hours']} hardlinks {s['hardlinks']} errors {s['repos_error'][:10]}",
          flush=True)
    print(json.dumps({k: v for k, v in s.items() if k not in ("groups", "qc")}, indent=1), flush=True)
    print("QC " + json.dumps({k: (v if not isinstance(v, (dict, list)) or len(v) <= 12 else
                                  {"count": len(v), "first": list(v)[:12]}) for k, v in s["qc"].items()}, indent=1),
          flush=True)
    print("GROUPS " + json.dumps(s["groups"], indent=1), flush=True)
    return 1 if s["repos_error"] else 0


if __name__ == "__main__":
    sys.exit(main())
