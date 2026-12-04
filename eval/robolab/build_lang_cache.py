#!/usr/bin/env python
"""umT5-XXL language cache for the 120 default instructions of RoboLab.

No training cache holds RoboLab's instructions, and a miss in the plan server would load umT5-XXL in fp32 next to the
simulator on every lane. This script encodes the texts once, with the live path of the server itself
(``serving.lang_embed.LangEmbedder``), and writes one ``data.lang_cache`` directory, so that the round runs with
``--lang-live never``.

Instructions: the ``default`` text of every task in RoboLab's ``robolab/tasks/_metadata/task_metadata.json``, which is
the text the u80 client sends. Needs one GPU and ``google/umt5-xxl`` in the Hugging Face cache (or access to the hub).

    CUDA_VISIBLE_DEVICES=0 python eval/robolab/build_lang_cache.py --robolab $ROBOLAB_DIR --out $LANG_CACHE_DIR

Writes ``<out>/google--umt5-xxl/robolab120_default/``. ``--list`` prints the instructions and stops (no GPU).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from data.lang_cache import lang_key, model_tag, write_lang_cache  # noqa: E402

MODEL = "google/umt5-xxl"
CACHE_CAP = 128          # max_tokens of the training caches


def default_instructions(robolab: Path) -> dict[str, str]:
    rows = json.loads((robolab / "robolab/tasks/_metadata/task_metadata.json").read_text())
    return {r["task_name"]: r["instruction_variants"]["default"] for r in sorted(rows, key=lambda r: r["task_name"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robolab", default=os.environ.get("ROBOLAB_DIR"), help="RoboLab checkout, default $ROBOLAB_DIR")
    ap.add_argument("--out", type=Path, default=None, help="cache root (LANG_CACHE_DIR)")
    ap.add_argument("--n-tasks", type=int, default=120)
    ap.add_argument("--list", action="store_true", help="print the instructions and stop")
    a = ap.parse_args()
    if not a.robolab:
        ap.error("set --robolab or $ROBOLAB_DIR")

    tasks = default_instructions(Path(a.robolab))
    if len(tasks) != a.n_tasks:
        raise SystemExit(f"{len(tasks)} tasks in the RoboLab metadata, expected {a.n_tasks}")
    texts = sorted({lang_key(t) for t in tasks.values()})
    print(f"{len(tasks)} tasks, {len(texts)} unique default instructions")
    if a.list:
        print("\n".join(texts))
        return
    if a.out is None:
        ap.error("--out is required")
    out = a.out / model_tag(MODEL) / "robolab120_default"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")

    from serving.lang_embed import LangEmbedder

    emb = LangEmbedder([], model_name=MODEL, live="auto", device="cuda", live_dtype="fp32", max_tokens=CACHE_CAP)
    rows = emb._encode_live(texts)
    meta = write_lang_cache(
        out, keys=texts, pooled=np.stack([p for p, _ in rows]), tokens=[t for _, t in rows], model=MODEL,
        max_tokens=CACHE_CAP,
        extra={"dataset": "robolab120_default", "encode_dtype": "fp32", "n_empty": 0,
               "source": "robolab/tasks/_metadata/task_metadata.json (instruction_variants.default)",
               "builder": "eval/robolab/build_lang_cache.py"})
    (out / "tasks.json").write_text(json.dumps(tasks, indent=1))
    print(f"wrote {out}: n={meta['n']} n_tokens={meta['n_tokens']}")


if __name__ == "__main__":
    main()
