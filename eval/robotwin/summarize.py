#!/usr/bin/env python3
"""Easy (demo_clean) and Hard (demo_randomized) success of a RoboTwin evaluation output directory.

    python eval/robotwin/summarize.py <out> [--episodes 100] [--per-task]

Reads every results.json below <out> (eval/robotwin/eval.sh or scripts/launch/eval_robotwin.sh). A task with fewer episodes than --episodes is named. Standard library only.
"""
import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--tasks", type=int, default=50, help="expected number of tasks per config")
    ap.add_argument("--per-task", action="store_true")
    a = ap.parse_args()
    res = {}
    for f in sorted(a.out.rglob("results.json")):
        d = json.loads(f.read_text())
        res[(d["task_config"], d["task"])] = (d["successes"], d["episodes"])
    short = [f"{t} {c}: {n}" for (c, t), (_, n) in res.items() if n < a.episodes]
    rc = 1 if short else 0
    for cfg, name in (("demo_clean", "Easy"), ("demo_randomized", "Hard")):
        rows = {t: v for (c, t), v in res.items() if c == cfg}
        s, n = sum(v[0] for v in rows.values()), sum(v[1] for v in rows.values())
        print(f"{name} ({cfg}): {s}/{n} = {100 * s / max(n, 1):.1f} % over {len(rows)} of {a.tasks} tasks")
        if len(rows) != a.tasks:
            rc = 1
        if a.per_task:
            for t, (k, m) in rows.items():
                print(f"  {t:32s} {k}/{m}")
    if short:
        print(f"unfinished (fewer than {a.episodes} episodes): {short}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
