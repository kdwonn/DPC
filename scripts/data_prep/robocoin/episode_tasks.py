"""RoboCOIN: train on each episode's own task text. Run after convert_robocoin.py.

The v3 roots of convert_robocoin.py serve ``tasks.parquet[task_index]`` (the ``tasks.jsonl`` text). In 204
RoboCOIN repos that text differs from the episode's own text in ``episodes.jsonl`` (which the roots keep in the ``tasks``
column of ``meta/episodes``), e.g. "with the one hand" vs "with the left hand", or "Take the bullet" vs "take the
beauty blender". This pass makes the loader serve the episode's text:

  * per episode, the episode text is used when the episode has exactly one text and one data ``task_index``, the text
    is not a slug (an id like ``Galbot_G1_hang_clothes_2``: 18 Galbot repos hold such ids in episodes.jsonl, while
    convert_robocoin.py already replaced their tasks.jsonl slug with a sentence), and it differs (whitespace / case / final period
    aside) from ``tasks[task_index]``;
  * ``tasks.parquet`` keeps every existing entry with its index and appends each new text once (index = max + 1);
  * the data parquet's ``task_index`` is rewritten for those episodes only (every other column unchanged, one row group
    per episode as before, files replaced atomically);
  * reversible and idempotent: the first apply copies ``meta/tasks.parquet`` to ``meta/tasks_tasksjsonl.parquet`` and
    writes ``meta/episode_task_rewrite.json`` ({episode: {"old", "new", "text", "was"}}); a re-run starts from the
    backup and that record;
  * ``info.json``: ``total_tasks`` and ``dpc_conversion.task_text`` updated.
Episodes left on the tasks.jsonl text are counted by reason (slug, several texts, several task_index values, no text).

    python scripts/data_prep/robocoin/episode_tasks.py --root <root>/v3 --out <dir> [--apply] [--repos ...] [--workers 16]
Without --apply nothing is written to the roots (dry run, report only).
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
import os
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

MAIN_CHECKOUT = Path(__file__).resolve().parents[3]     # the repository root: the training loader's load_tasks
SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-\.]*$")
BACKUP = "tasks_tasksjsonl.parquet"
RECORD = "episode_task_rewrite.json"


# --- copied from convert_robocoin.py ---
def _is_slug(text: str, repo: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if t == repo or (" " not in t and SLUG_RE.match(t) is not None and ("_" in t or "-" in t)):
        return True
    return t.count("_") >= 2


def _norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", str(t)).strip().rstrip(".").lower()
# ---


def read_tasks(p: Path) -> dict[int, str]:
    df = pd.read_parquet(p)
    if "task" not in df.columns:
        df = df.reset_index()
    col = "task" if "task" in df.columns else [c for c in df.columns if c != "task_index"][0]
    return {int(ti): str(t) for t, ti in zip(df[col], df["task_index"], strict=True)}


def write_tasks(p: Path, tasks: dict[int, str]) -> None:
    ti = sorted(tasks)
    tmp = p.with_suffix(".parquet.tmp")
    pd.DataFrame({"task_index": ti}, index=[tasks[i] for i in ti]).to_parquet(tmp)
    os.replace(tmp, p)


def _episode_task_index(r: Path, info: dict, files) -> dict[int, list[int]]:
    ep_ti: dict[int, list[int]] = {}
    for c, f in files:
        p = r / info["data_path"].format(chunk_index=c, file_index=f)
        t = pq.read_table(str(p), columns=["episode_index", "task_index"])
        df = pd.DataFrame({"e": t.column("episode_index").to_numpy(), "t": t.column("task_index").to_numpy()})
        for e, g in df.groupby("e")["t"]:
            ep_ti[int(e)] = sorted(set(int(x) for x in g.unique()))
    return ep_ti


def process(repo: str, root: Path, apply: bool) -> dict:
    t0 = time.time()
    r = root / repo
    meta = r / "meta"
    info = json.loads((meta / "info.json").read_text())
    base = read_tasks(meta / BACKUP if (meta / BACKUP).exists() else meta / "tasks.parquet")   # tasks.jsonl numbering
    prev = {int(e): v for e, v in json.loads((meta / RECORD).read_text()).items()} if (meta / RECORD).exists() else {}
    eps = pd.concat([pq.read_table(str(f), columns=["episode_index", "tasks", "data/chunk_index", "data/file_index"])
                     .to_pandas() for f in sorted((meta / "episodes").rglob("file-*.parquet"))], ignore_index=True)
    files = sorted({(int(c), int(f)) for c, f in zip(eps["data/chunk_index"], eps["data/file_index"])})
    ep_ti = _episode_task_index(r, info, files)
    for e, rec in prev.items():                                 # an earlier apply: count from the original index
        if ep_ti.get(e) == [rec["new"]]:
            ep_ti[e] = [rec["old"]]

    tasks = dict(base)
    by_text: dict[str, int] = {}
    for k in sorted(base, reverse=True):                        # lowest index wins for duplicate texts
        by_text[base[k]] = k
    plan: dict[int, dict] = {}
    why: collections.Counter = collections.Counter()
    new_texts: dict[str, int] = {}
    for e, texts in zip(eps["episode_index"], eps["tasks"]):
        e = int(e)
        texts = [str(x) for x in (list(texts) if texts is not None else [])]
        tis = ep_ti.get(e, [])
        if not texts:
            why["no episode text"] += 1
            continue
        if len(set(texts)) > 1:
            why["several episode texts: kept tasks.jsonl text"] += 1
            continue
        if len(tis) != 1:
            why["several task_index values: kept"] += 1
            continue
        txt, ti = texts[0].strip(), tis[0]
        if ti not in base:
            why["task_index not in tasks.jsonl: kept"] += 1
            continue
        if _norm_text(txt) == _norm_text(base[ti]):
            why["same text"] += 1
            continue
        if _is_slug(txt, repo):
            why["episode text is a slug: kept tasks.jsonl text"] += 1
            continue
        if txt not in by_text:
            by_text[txt] = max(tasks) + 1
            tasks[by_text[txt]] = txt
            new_texts[txt] = by_text[txt]
        plan[e] = {"old": ti, "new": by_text[txt], "text": txt, "was": base[ti]}
        why["rewritten to the episode text"] += 1
    uniq = list({v["text"]: v for v in plan.values()}.values())
    out = {"repo": repo, "episodes": int(len(eps)), "reasons": dict(why), "episodes_rewritten": len(plan),
           "new_texts": len(new_texts), "tasks_before": len(base), "tasks_after": len(tasks),
           "examples": [{"was": v["was"], "now": v["text"]} for v in uniq[:5]]}
    if not apply or (not plan and not prev):
        out.update({"status": "dry-run" if not apply else "unchanged", "seconds": round(time.time() - t0, 1)})
        return out

    # ---- apply: backup, tasks.parquet, data task_index, record, info.json, verify
    if not (meta / BACKUP).exists():
        shutil.copyfile(meta / "tasks.parquet", meta / BACKUP)
    write_tasks(meta / "tasks.parquet", tasks)
    want = {e: v["new"] for e, v in plan.items()}
    want.update({e: v["old"] for e, v in prev.items() if e not in plan})   # undo an earlier rewrite no longer planned
    touched = {(int(c), int(f)) for e, c, f in zip(eps["episode_index"], eps["data/chunk_index"], eps["data/file_index"])
               if int(e) in want}
    rows_changed = 0
    for c, f in sorted(touched):
        p = r / info["data_path"].format(chunk_index=c, file_index=f)
        pf = pq.ParquetFile(str(p))
        tab = pf.read()
        e_col = tab.column("episode_index").to_numpy()
        ti_col = tab.column("task_index").to_numpy().copy()
        for e, ti in want.items():
            m = e_col == e
            rows_changed += int(m.sum())
            ti_col[m] = ti
        i = tab.column_names.index("task_index")
        fld = tab.schema.field("task_index")
        tab = tab.set_column(i, fld, pa.array(ti_col, fld.type))
        rg = [pf.metadata.row_group(k).num_rows for k in range(pf.metadata.num_row_groups)]
        tmp = p.with_suffix(".parquet.tmp")
        with pq.ParquetWriter(str(tmp), pf.schema_arrow, compression="snappy") as w:
            off = 0
            for n in rg:                                        # keep one row group per episode
                w.write_table(tab.slice(off, n))
                off += n
        os.replace(tmp, p)
    (meta / RECORD).write_text(json.dumps({str(e): v for e, v in sorted(plan.items())}, indent=1))
    info["total_tasks"] = len(tasks)
    info.setdefault("dpc_conversion", {})["task_text"] = (
        "episodes.jsonl text per episode where it differs from tasks.jsonl and is not a slug "
        "(scripts/data_prep/robocoin/episode_tasks.py); tasks.jsonl numbering kept, new texts appended; "
        f"backup meta/{BACKUP}, per-episode record meta/{RECORD}")
    tmp = meta / "info.json.tmp"
    tmp.write_text(json.dumps(info, indent=4))
    os.replace(tmp, meta / "info.json")
    out.update(verify(r, info, plan, ep_ti, files))
    out.update({"status": "applied", "rows_changed": rows_changed, "files_rewritten": len(touched),
                "seconds": round(time.time() - t0, 1)})
    return out


def verify(r: Path, info: dict, plan: dict, ep_ti: dict, files) -> dict:
    """The training loader's own load_tasks serves the episode text for every rewritten episode; every other episode
    keeps its original task_index; every data task_index exists in tasks.parquet."""
    if str(MAIN_CHECKOUT) not in sys.path:
        sys.path.insert(0, str(MAIN_CHECKOUT))
    from data.lerobot_mixture import load_tasks
    tasks = load_tasks(r)
    assert len(tasks) == info["total_tasks"], "total_tasks"
    now = _episode_task_index(r, info, files)
    assert set(now) == set(ep_ti), "episode set changed"
    for e, got in now.items():
        assert set(got) <= set(tasks), f"episode {e}: task_index {got} outside tasks.parquet"
        if e in plan:
            assert got == [plan[e]["new"]] and tasks[plan[e]["new"]] == plan[e]["text"], f"episode {e} not rewritten"
        else:
            assert got == ep_ti[e], f"episode {e} changed: {got} vs {ep_ti[e]}"
    return {"verified_episodes": len(now)}


def _run(a):
    repo, root, apply = a
    try:
        return process(repo, root, apply)
    except Exception:
        return {"repo": repo, "status": "error", "error": traceback.format_exc()[-2000:]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repos", nargs="*", default=None)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.umask(0o002)
    a.out.mkdir(parents=True, exist_ok=True)
    repos = a.repos or sorted(p.name for p in a.root.iterdir() if (p / "meta" / "info.json").exists())
    print(f"{len(repos)} roots, apply={a.apply}", flush=True)
    res = []
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for i, r in enumerate(ex.map(_run, [(n, a.root, a.apply) for n in repos], chunksize=4)):
            res.append(r)
            if r["status"] == "error" or r.get("episodes_rewritten"):
                err = (r.get("error") or "").strip().splitlines()[-1:] if r.get("error") else ""
                print(f"[{i + 1}/{len(repos)}] {r['repo']}: {r['status']} rewritten {r.get('episodes_rewritten')}/"
                      f"{r.get('episodes')} new texts {r.get('new_texts')} {err}", flush=True)
    why: collections.Counter = collections.Counter()
    for r in res:
        why.update(r.get("reasons", {}))
    summ = {"apply": a.apply, "roots": len(res), "errors": [r["repo"] for r in res if r["status"] == "error"],
            "roots_rewritten": sum(1 for r in res if r.get("episodes_rewritten")),
            "episodes_rewritten": sum(r.get("episodes_rewritten", 0) for r in res),
            "new_texts": sum(r.get("new_texts", 0) for r in res),
            "rows_changed": sum(r.get("rows_changed", 0) for r in res), "reasons": dict(why)}
    name = "episode_tasks_applied.json" if a.apply else "episode_tasks_dryrun.json"
    payload = json.dumps({"summary": summ, "repos": {r["repo"]: r for r in res}}, indent=1, default=str)
    for p in [a.out / name] + ([a.root / f"_{name}"] if a.apply else []):
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(payload)
        os.replace(tmp, p)
    print("SUMMARY " + json.dumps(summ, indent=1), flush=True)
    for r in res:
        if r.get("examples"):
            print(f"EXAMPLE {r['repo']}: {json.dumps(r['examples'][:2])[:400]}", flush=True)
    return 1 if summ["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
