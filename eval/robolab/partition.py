#!/usr/bin/env python
"""Split the RoboLab-120 benchmark tasks over N lanes (= GPUs of run_round.sh).

Cost of a task = NVIDIA's measured wall time for it (``robolab/tasks/_metadata/task_timing.json``, shipped with the
RoboLab checkout). Longest-processing-time greedy: each task, longest first, goes to the lane with the least total.

    python eval/robolab/partition.py --robolab $ROBOLAB_DIR --lanes 8 --out $OUT/lanes.json
"""

import argparse
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robolab", default=os.environ.get("ROBOLAB_DIR"), help="RoboLab checkout, default $ROBOLAB_DIR")
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.robolab:
        ap.error("set --robolab or $ROBOLAB_DIR")
    meta = Path(a.robolab) / "robolab/tasks/_metadata"
    names = [t["task_name"] for t in json.load(open(meta / "task_metadata.json"))]
    cost = {t["task_name"]: t["wall_total_s"] for t in json.load(open(meta / "task_timing.json"))}
    missing = [n for n in names if n not in cost]
    assert not missing, f"no timing for {missing}"
    lanes = [{"tasks": [], "cost_s": 0.0} for _ in range(a.lanes)]
    for n in sorted(names, key=lambda n: -cost[n]):
        lane = min(lanes, key=lambda x: x["cost_s"])
        lane["tasks"].append(n)
        lane["cost_s"] += cost[n]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(lanes, indent=1))
    for i, lane in enumerate(lanes):
        print(f"lane {i}: {len(lane['tasks'])} tasks, {lane['cost_s'] / 3600:.2f} h at NVIDIA's speed")


if __name__ == "__main__":
    main()
