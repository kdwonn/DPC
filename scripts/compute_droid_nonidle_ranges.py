#!/usr/bin/env python3
"""DROID non-idle frame ranges + episode blacklist (GAM pretraining filter).

Port of GAM's ``scripts/pretraining/compute_droid_nonidle_ranges.py`` (MIT)
onto the hand-rolled v3.0 reader (no ``lerobot`` dependency):

* frames where every joint velocity changes by < ``threshold`` vs the previous
  frame are "idle"; idle runs ≥ ``min_idle_len`` are cut out;
* remaining non-idle runs shorter than ``min_nonidle_len`` are dropped and the
  last ``trim_tail`` frames of each kept run are removed;
* episodes with no language instruction or no success signal are skipped
  entirely (they get no range → the loader skips them);
* episodes whose data/video shards are missing on disk are blacklisted.

Outputs (read by ``data.lerobot_mixture`` through ``OxeSpec.nonidle_ranges``):
    <out-dir>/droid_nonidle_ranges.json   {"<episode_index>": [[start, end], ...]}
    <out-dir>/droid_blacklist_eps.json    [episode_index, ...]

    uv run python scripts/compute_droid_nonidle_ranges.py --oxe-root $OXE_ROOT --workers 16
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LANG_COLS = ("language_instruction", "language_instruction_2", "language_instruction_3")


def _truthy(v) -> bool:
    return v is not None and str(v).strip().lower() not in {"", "none", "null", "nan", "not provided"}


def keep_ranges(vel: np.ndarray, *, min_idle_len: int, min_nonidle_len: int,
                trim_tail: int, threshold: float) -> list[list[int]]:
    vel = np.asarray(vel, dtype=np.float32)
    if vel.ndim != 2 or not len(vel):
        return []
    idle = np.concatenate(([False], np.all(np.abs(np.diff(vel, axis=0)) < threshold, axis=1)))
    padded = np.concatenate(([False], idle, [False]))
    ch = np.diff(padded.astype(np.int8))
    starts, ends = np.flatnonzero(ch == 1), np.flatnonzero(ch == -1)
    keep = np.ones(len(vel), dtype=bool)
    for s, e in zip(starts, ends, strict=True):
        if e - s >= min_idle_len:
            keep[s:e] = False
    padded = np.concatenate(([False], keep, [False]))
    ch = np.diff(padded.astype(np.int8))
    starts, ends = np.flatnonzero(ch == 1), np.flatnonzero(ch == -1)
    return [[int(s), int(e - trim_tail)] for s, e in zip(starts, ends, strict=True)
            if e - s >= min_nonidle_len and e - trim_tail > s]


def _work(args: tuple) -> tuple[dict[str, list[list[int]]], list[int]]:
    import pyarrow.parquet as pq

    path, params = args
    cols = ["episode_index", "frame_index", "action.joint_velocity", *LANG_COLS,
            "is_episode_successful", "reward"]
    df = pq.read_table(path, columns=cols).to_pandas()
    ranges: dict[str, list[list[int]]] = {}
    processed: list[int] = []
    for ep, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index")
        processed.append(int(ep))
        has_lang = any(_truthy(v) for c in LANG_COLS for v in g[c].to_numpy())
        succ = g["is_episode_successful"].to_numpy()
        rew = g["reward"].to_numpy(dtype=np.float32)
        has_success = bool(np.asarray(succ, dtype=bool).any() or np.abs(rew).any())
        if not has_lang or not has_success:
            continue
        vel = np.stack(g["action.joint_velocity"].to_numpy())
        rr = keep_ranges(vel, **params)
        if rr:
            ranges[str(int(ep))] = rr
    return ranges, processed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oxe-root", type=Path, default=os.environ.get("OXE_ROOT") or None, help="default $OXE_ROOT")
    ap.add_argument("--repo", default="lerobot/droid_1.0.1")
    ap.add_argument("--out-dir", type=Path, default=None, help="default <oxe-root>/_stats")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--min-idle-len", type=int, default=7)
    ap.add_argument("--min-nonidle-len", type=int, default=16)
    ap.add_argument("--trim-tail", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=1.0e-3)
    args = ap.parse_args()
    if args.oxe_root is None:
        ap.error("set --oxe-root or $OXE_ROOT")

    from data.lerobot_mixture import load_v3_meta_narrow
    from data.lerobot_robocasa import _build_episode_records, _drop_episodes_missing_shards
    from data.oxe_specs import OXE_SPECS

    root = args.oxe_root / args.repo
    out_dir = args.out_dir or (args.oxe_root / "_stats")
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = list(OXE_SPECS["droid"].cameras.values())
    info, eps_df, _ = load_v3_meta_narrow(root, cams)
    records = _build_episode_records(eps_df, cams)
    available = _drop_episodes_missing_shards(root, info, records)
    missing = sorted(set(records) - set(available))
    files = sorted({
        str(root / info["data_path"].format(chunk_index=r["data_chunk"], file_index=r["data_file"]))
        for r in available.values()
    })[:args.max_files]
    print(f"droid: {len(records)} episodes, {len(available)} with local shards, {len(files)} data files")
    params = dict(min_idle_len=args.min_idle_len, min_nonidle_len=args.min_nonidle_len,
                  trim_tail=args.trim_tail, threshold=args.threshold)
    t0 = time.time()
    ranges: dict[str, list[list[int]]] = {}
    processed: set[int] = set()
    tasks = [(f, params) for f in files]
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers) as pool:
            for i, (rr, pp) in enumerate(pool.imap_unordered(_work, tasks), 1):
                ranges.update(rr); processed.update(pp)
                if i % 10 == 0 or i == len(tasks):
                    print(f"  [{i}/{len(tasks)}] ranges={len(ranges)} {time.time() - t0:.0f}s", flush=True)
    else:
        for rr, pp in map(_work, tasks):
            ranges.update(rr); processed.update(pp)
    blacklist = sorted(set(missing) | (set(available) - processed))
    (out_dir / "droid_nonidle_ranges.json").write_text(json.dumps(ranges, sort_keys=True))
    (out_dir / "droid_blacklist_eps.json").write_text(json.dumps(blacklist))
    n_frames = sum(e - s for rr in ranges.values() for s, e in rr)
    print(json.dumps({
        "available_episodes": len(available), "blacklisted_episodes": len(blacklist),
        "processed_episodes": len(processed), "episodes_with_nonidle_ranges": len(ranges),
        "nonidle_frames": int(n_frames), "parquet_files": len(files), "seconds": round(time.time() - t0),
        "ranges": str(out_dir / "droid_nonidle_ranges.json"),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
