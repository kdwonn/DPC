#!/usr/bin/env python3
"""Success and score of a RoboLab-120 round (eval/robolab/run_round.sh), overall and per task category.

Reads every ``<results>/*/episode_results.jsonl`` (RoboLab's own per-episode rows) and groups the tasks with RoboLab's
task metadata: difficulty label (simple = "Easy" in the paper, moderate, complex) and attributes. The overall 95 %
interval is a task-level bootstrap, because the episodes of one task are not independent.

    python eval/robolab/summarize.py --results $OUT/results --robolab $ROBOLAB_DIR [--out summary.json]
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

DIFFICULTY = ("simple", "moderate", "complex")
ATTRIBUTES = ("affordance", "reorientation", "stacking", "conjunction", "counting", "spatial", "color", "semantics", "size")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="$OUT/results of run_round.sh")
    ap.add_argument("--robolab", default=os.environ.get("ROBOLAB_DIR"), help="RoboLab checkout, default $ROBOLAB_DIR")
    ap.add_argument("--tasks", type=int, default=120, help="expected number of tasks")
    ap.add_argument("--episodes", type=int, default=10, help="expected episodes per task")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=None, help="also write the table as JSON")
    a = ap.parse_args()
    if not a.robolab:
        ap.error("set --robolab or $ROBOLAB_DIR")
    metadata = Path(a.robolab) / "robolab/tasks/_metadata/task_metadata.json"
    meta = {t["task_name"]: t for t in json.loads(metadata.read_text())}

    by_task: dict[str, list[dict]] = defaultdict(list)
    for f in sorted(a.results.glob("*/episode_results.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                by_task[r["env_name"]].append(r)
    if not by_task:
        raise SystemExit(f"no episode_results.jsonl under {a.results}/*/")
    tasks = sorted(by_task)

    def members(col: str) -> list[str]:
        if col == "overall":
            return tasks
        if col in DIFFICULTY:
            return [t for t in tasks if meta[t]["difficulty_label"] == col]
        return [t for t in tasks if col in [x.strip() for x in meta[t]["attributes"].split(",")]]

    table = {}
    for col in ("overall", *DIFFICULTY, *ATTRIBUTES):
        rows = [r for t in members(col) for r in by_task[t]]
        table[col] = {"tasks": len(members(col)), "episodes": len(rows),
                      "succ_pct": 100 * float(np.mean([bool(r["success"]) for r in rows])) if rows else float("nan"),
                      "score": float(np.mean([float(r.get("score") or 0.0) for r in rows])) if rows else float("nan")}

    rng = np.random.default_rng(0)
    n = np.array([len(by_task[t]) for t in tasks])
    s = np.array([sum(bool(r["success"]) for r in by_task[t]) for t in tasks])
    boot = []
    for _ in range(a.boot):
        i = rng.integers(0, len(tasks), len(tasks))
        boot.append(s[i].sum() / n[i].sum())
    table["overall"]["succ_pct_ci95"] = [100 * float(np.percentile(boot, q)) for q in (2.5, 97.5)]

    print(f"{'category':14s} {'tasks':>5s} {'eps':>5s} {'succ%':>6s} {'score':>6s}")
    for col, r in table.items():
        print(f"{col:14s} {r['tasks']:5d} {r['episodes']:5d} {r['succ_pct']:6.1f} {r['score']:6.2f}")
    lo, hi = table["overall"]["succ_pct_ci95"]
    print(f"overall success, 95 % interval (task bootstrap): {lo:.1f} - {hi:.1f}")
    short = [f"{t}: {len(by_task[t])}" for t in tasks if len(by_task[t]) != a.episodes]
    complete = not short and len(tasks) == a.tasks
    if not complete:
        print(f"INCOMPLETE: {len(tasks)} of {a.tasks} tasks; episodes != {a.episodes}: {short}")
    if a.out:
        a.out.write_text(json.dumps({"complete": complete, "table": table, "per_task": {
            t: {"successes": int(k), "episodes": int(m), "difficulty": meta[t]["difficulty_label"]}
            for t, k, m in zip(tasks, s, n, strict=True)}}, indent=1))
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
