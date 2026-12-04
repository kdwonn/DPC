#!/usr/bin/env python
"""Write the per-episode instruction pools that `data.language_rows=pool` draws from.

A pool file is `<out>/<model tag>/_pool/<spec>.json`:

    {"spec": "<spec name>", "source": "<how it was built>", "cap": <int>,
     "episodes": {"<episode_index>": ["text", ...], ...}}

Texts are `lang_key` normalized and keep their order; duplicates are kept when the cap is 0, so a uniform draw over the
list follows the source's own weights. `scripts/precompute_lang_embeddings.py` unions these texts into the cache it
writes under the same `<model tag>`, and `data.lang_cache.LangPool` reads the file back. `_pool/` has no meta.json, so
serving does not list it as a dataset, and `write_atomic` of a spec dir cannot remove it.

droid     Fields 1-3 of each labelled episode (openpi draws uniformly over the three fields). Fields 2 and 3 are per-row
          columns of the data parquets. Parquets are read ONLY through the files meta/episodes references: the
          directory also holds stale files, and a glob attaches wrong instructions to many episodes.
robotwin  `seen` of instructions/episodeN.json. --cap 0 keeps the stored list with duplicates (a uniform
          draw from it is what OpenWAM's RoboTwin loader does). --cap K is the converter's text plus K-1 other
          distinct strings, chosen by random.Random(f"{spec}/{ep}"), which is stable across processes. The text of
          every episode is checked against meta/episodes, and it must be in `seen`, so a wrong episode mapping or a
          missing file stops the build instead of falling back to one string.

Usage (reads every instruction file; scripts/data_prep/robotwin/prepare_data.sh runs the robotwin form):
    build_lang_pool.py droid --out $LANG_CACHE_DIR [--oxe-root $OXE_ROOT] [--expect-episodes N --expect-unique N]
    build_lang_pool.py robotwin --group robotwin_clean50|robotwin_full --cap 0|8 --out $LANG_CACHE_DIR \
        --robotwin-root $ROBOTWIN_ROOT --hdf5 <extracted hdf5 dir> [--r500 <randomized_500 instructions>]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.lang_cache import lang_key, model_tag  # noqa: E402
from data.oxe_specs import resolve_root, select_specs  # noqa: E402

DEFAULT_MODEL = "google/umt5-xxl"
DROID_FIELDS = ("language_instruction", "language_instruction_2", "language_instruction_3")


def write_pool(out_root: Path, spec_name: str, source: str, cap: int, episodes: dict[int, list[str]]) -> Path:
    d = out_root / "_pool"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{spec_name}.json"
    tmp = d / f".{spec_name}.json.{os.getpid()}.tmp"
    payload = {"spec": spec_name, "source": source, "cap": cap,
               "episodes": {str(k): episodes[k] for k in sorted(episodes)}}
    tmp.write_text(json.dumps(payload, ensure_ascii=False))
    os.replace(tmp, path)
    return path


def read_meta_episodes(root: Path) -> pd.DataFrame:
    files = sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{root}/meta/episodes holds no parquet files")
    cols = ["episode_index", "tasks", "data/chunk_index", "data/file_index"]
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def episode_task(tasks) -> str:
    """meta/episodes `tasks` holds at most one text per episode in these repos; more is not a known layout."""
    tasks = list(tasks) if tasks is not None else []
    if len(tasks) > 1:
        raise ValueError(f"expected one task per episode, got {tasks!r}")
    return lang_key(tasks[0]) if tasks else ""


def build_droid(args) -> None:
    root = Path(args.oxe_root) / "lerobot/droid_1.0.1"
    meta = read_meta_episodes(root)
    if not meta["episode_index"].is_unique:
        raise ValueError(f"{root}: meta/episodes repeats an episode_index")
    want = {}
    for r in meta.itertuples(index=False):
        ep = int(r[0])
        want[ep] = (episode_task(r[1]), int(r[2]), int(r[3]))
    files = sorted({v[1:] for v in want.values()})
    print(f"[pool] droid: {len(want):,} episodes in meta, {len(files)} data parquets referenced", flush=True)
    pool: dict[int, list[str]] = {}
    n_partial = n_seen = 0
    for chunk, file in files:
        p = root / f"data/chunk-{chunk:03d}/file-{file:03d}.parquet"
        df = pd.read_parquet(p, columns=["episode_index", *DROID_FIELDS])
        for ep, g in df.groupby("episode_index", sort=False):
            ep = int(ep)
            if ep not in want or want[ep][1:] != (chunk, file):
                continue                     # meta says this episode lives in another file: this copy is stale
            n_seen += 1
            fields, nulls = [], []
            for c in DROID_FIELDS:
                if g[c].nunique(dropna=False) != 1:
                    raise ValueError(f"episode {ep}: {c} varies inside the episode ({p})")
                if pd.isna(g[c].iloc[0]):
                    nulls.append(c)
                fields.append(lang_key(g[c].iloc[0]))
            if not fields[0]:
                continue                     # an unlabelled episode has no field 1 and stays out of the pool
            if nulls:                        # lang_key(None) is the text "None", which would enter the pool
                raise ValueError(f"episode {ep}: null {nulls} in a labelled episode ({p})")
            if fields[0] != want[ep][0]:
                raise ValueError(f"episode {ep}: field 1 {fields[0]!r} != meta task {want[ep][0]!r} ({p})")
            texts = [t for t in fields if t]
            n_partial += len(texts) != 3
            pool[ep] = texts
    if n_seen != len(want):
        raise ValueError(f"read {n_seen:,} episodes, meta references {len(want):,}")
    unique = {t for v in pool.values() for t in v}
    print(f"[pool] droid: {len(pool):,} labelled episodes, {len(unique):,} unique texts, "
          f"{n_partial:,} with fewer than 3 fields", flush=True)
    if args.expect_episodes is not None and len(pool) != args.expect_episodes:
        raise SystemExit(f"labelled episodes {len(pool):,} != expected {args.expect_episodes:,}")
    if args.expect_unique is not None and len(unique) != args.expect_unique:
        raise SystemExit(f"unique texts {len(unique):,} != expected {args.expect_unique:,}")
    path = write_pool(Path(args.out) / model_tag(args.model), "droid", "droid fields 1-3 via meta/episodes", 0, pool)
    print(f"[pool] wrote {path}", flush=True)


def robotwin_instruction_file(hdf5: Path, r500: Path, task: str, variant: str, n: int) -> Path:
    if variant == "aloha-agilex_randomized_500":
        return r500 / task / f"episode{n}.json"
    return hdf5 / task / variant / "instructions" / f"episode{n}.json"


def build_robotwin(args) -> None:
    if not args.robotwin_root:
        raise SystemExit("set --robotwin-root or $ROBOTWIN_ROOT")
    if args.group == "robotwin_full" and not args.r500:
        raise SystemExit("--r500 is required for robotwin_full (scripts/data_prep/robotwin/fetch_r500_instructions.py)")
    roots = {"robotwin_root": args.robotwin_root}
    specs = select_specs(args.group, "u80")
    out_root = Path(args.out) / model_tag(args.model)
    hdf5, r500 = Path(args.hdf5), Path(args.r500 or "unused")
    tot_ep = n_short = 0
    unique: set[str] = set()
    for spec in specs:
        root = Path(resolve_root(spec, roots))
        rec = json.loads((root / "robotwin_episodes.json").read_text())
        task, variant = rec["task"], rec["variant"]
        m = read_meta_episodes(root)
        meta = {int(e): episode_task(t) for e, t in zip(m["episode_index"], m["tasks"], strict=True)}
        if {int(k) for k in rec["episodes"]} != set(meta):
            raise ValueError(f"{spec.name}: robotwin_episodes.json and meta/episodes list different episodes")
        pool: dict[int, list[str]] = {}
        for k, e in rec["episodes"].items():
            n = int(k)                       # the stored hdf5 paths are dead for most randomized tasks: parse only N
            text = lang_key(e["instruction"])
            if text != meta[n]:
                raise ValueError(f"{spec.name} ep {n}: converter text {text!r} != meta task {meta[n]!r}")
            p = robotwin_instruction_file(hdf5, r500, task, variant, n)
            seen = [lang_key(t) for t in json.loads(p.read_text())["seen"]]
            if not seen or not all(seen):
                raise ValueError(f"{p}: empty seen list or empty string")
            if text not in seen:
                raise ValueError(f"{spec.name} ep {n}: converter text {text!r} is not in {p}")
            if args.cap == 0:
                pool[n] = seen
            else:
                others = sorted(set(seen) - {text})
                k_other = min(args.cap - 1, len(others))
                n_short += k_other < args.cap - 1
                pool[n] = [text] + random.Random(f"{spec.name}/{n}").sample(others, k_other)
            unique.update(pool[n])
        write_pool(out_root, spec.name, f"robotwin seen cap {args.cap}", args.cap, pool)
        tot_ep += len(pool)
    print(f"[pool] {args.group}: {len(specs)} specs, {tot_ep:,} episodes, {len(unique):,} unique texts over all specs, "
          f"{n_short} episodes under the cap, cap {args.cap} -> {out_root}/_pool", flush=True)
    if args.expect_episodes is not None and tot_ep != args.expect_episodes:
        raise SystemExit(f"episodes {tot_ep:,} != expected {args.expect_episodes:,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    d = sub.add_parser("droid")
    d.add_argument("--oxe-root", default=os.environ.get("OXE_ROOT"), help="default $OXE_ROOT")
    d.add_argument("--expect-unique", type=int, default=None)
    r = sub.add_parser("robotwin")
    r.add_argument("--group", required=True, choices=["robotwin_clean50", "robotwin_full"])
    r.add_argument("--cap", type=int, required=True, help="0 keeps the stored seen list, K >= 1 keeps at most K distinct")
    r.add_argument("--robotwin-root", default=os.environ.get("ROBOTWIN_ROOT"), help="default $ROBOTWIN_ROOT")
    r.add_argument("--hdf5", required=True, help="extracted archives: <task>/<variant>/instructions/ of the clean set")
    r.add_argument("--r500", default=None, help="fetched randomized_500 files, robotwin_full only")
    for s in (d, r):
        s.add_argument("--out", required=True, help="the cache's --out-dir")
        s.add_argument("--model", default=DEFAULT_MODEL)
        s.add_argument("--expect-episodes", type=int, default=None)
    args = ap.parse_args()
    if args.kind == "droid" and not args.oxe_root:
        ap.error("set --oxe-root or $OXE_ROOT")
    (build_droid if args.kind == "droid" else build_robotwin)(args)


if __name__ == "__main__":
    main()
