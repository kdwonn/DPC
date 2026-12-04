#!/usr/bin/env python3
"""Pool the two passes of eval/robocasa/run_suite.sh and print the RoboCasa-365 success rates.

Reads <out>/seed0/<suite>/<task>/results.json (episodes 0-29) and <out>/seed30/<suite>/<task>/results.json (30-49).
Prints the mean task success rate over 50 episodes per suite and the task-weighted total over the 18 / 16 / 16 tasks.
A task is refused when its two passes differ in a protocol flag or when the episode seeds are not exactly 0..49.
Standard library only.

    python eval/robocasa/pool.py <out>
"""
import argparse
import json
import sys
from pathlib import Path

SUITES = ("atomic", "composite_seen", "composite_unseen")
FLAGS = ("checkpoint_step", "rh", "context_blocks", "num_steps", "split", "horizon", "obs_codec", "exec_steps",
         "bf16", "ema", "success_rule", "serve_resize", "chunk_decode_mode", "lang_cond")


def tasks(suite: str) -> list[str]:
    lines = (Path(__file__).resolve().parent / f"tasks_{suite}.tsv").read_text().splitlines()
    return [ln.split("\t")[0] for ln in lines[1:] if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="OUT of run_suite.sh")
    a = ap.parse_args()
    means: dict[str, tuple[float, int]] = {}
    bad = 0
    for suite in SUITES:
        rates = []
        for task in sorted(tasks(suite)):
            files = [a.out / p / suite / task / "results.json" for p in ("seed0", "seed30")]
            missing = [str(f) for f in files if not f.is_file()]
            if missing:
                print(f"  {suite}/{task}: missing {missing}")
                bad += 1
                continue
            first, second = (json.loads(f.read_text()) for f in files)
            diff = [k for k in FLAGS if first.get(k) != second.get(k)]
            episodes = first["episodes"] + second["episodes"]
            seeds = sorted(e["seed"] for e in episodes)
            if diff or seeds != list(range(50)):
                print(f"  {suite}/{task}: REFUSED, flags that differ {diff}, {len(seeds)} episode seeds")
                bad += 1
                continue
            k = sum(e["success"] for e in episodes)
            rates.append(k / 50)
            print(f"  {suite:17s} {task:32s} {k:2d}/50")
        if rates:
            means[suite] = (100 * sum(rates) / len(rates), len(rates))
            print(f"{suite}: {means[suite][0]:.1f} % over {len(rates)} tasks")
    if bad or len(means) != len(SUITES):
        print(f"incomplete: {bad} task(s) missing or refused; no total")
        return 1
    total = sum(v * n for v, n in means.values()) / sum(n for _, n in means.values())
    print("total: " + " / ".join(f"{means[s][0]:.1f}" for s in SUITES) + f", task-weighted {total:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
