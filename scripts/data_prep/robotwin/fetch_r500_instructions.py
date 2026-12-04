#!/usr/bin/env python
"""Fetch RoboTwin randomized_500 `seen` instruction files with range reads, without downloading the zips.

The instruction pool of the full RoboTwin fine-tune (scripts/build_lang_pool.py robotwin --r500 <out dir>) needs
instructions/episodeN.json for all 50 tasks, and fetch_convert.sh deletes most of the extracted archives. Each zip is
several GB, and only its central directory plus the instruction members are read. Writes <out>/<task>/episodeN.json
atomically and skips files already present, so a restart resumes. The Hugging Face URL is resolved once per zip, so range
reads hit the CDN and do not spend the resolver rate limit. Stdlib only.

Check: 500 files per task. With --compare <hdf5 dir>, the instruction files that are still there
(<hdf5 dir>/<task>/aloha-agilex_randomized_500/instructions/) must match byte for byte. Exits non-zero otherwise.
Usage: fetch_r500_instructions.py <out dir> [--workers 4] [--tasks a,b] [--compare <hdf5 dir>]
"""
import argparse
import concurrent.futures as cf
import filecmp
import io
import json
import os
import pathlib
import re
import time
import urllib.error
import urllib.request
import zipfile

REPO = "TianxingChen/RoboTwin2.0"
REVISION = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
VARIANT = "aloha-agilex_randomized_500"
SPECS = pathlib.Path(__file__).resolve().parents[3] / "data/specs/robotwin_r500_1024.json"   # names all 50 tasks
MEMBER = re.compile(r"(?:^|/)instructions/episode(\d+)\.json$")
EXPECT = 500


def retry(fn, tries=6):
    for t in range(tries):
        try:
            return fn()
        except (urllib.error.URLError, TimeoutError, ConnectionError, zipfile.BadZipFile, OSError) as e:
            if t == tries - 1:
                raise
            print(f"retry {t + 1}: {e!r}", flush=True)
            time.sleep(10 * (t + 1))


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file. Re-resolves the signed CDN URL if it expires."""

    def __init__(self, url):
        self.base, self.pos = url, 0
        self._resolve()

    def _resolve(self):
        r = urllib.request.urlopen(urllib.request.Request(self.base, method="HEAD"), timeout=60)
        self.url, self.size = r.geturl(), int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or not len(b):
            return 0

        def get():
            q = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + len(b) - 1}"})
            try:
                return urllib.request.urlopen(q, timeout=120).read()
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    self._resolve()
                raise

        d = retry(get)
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def fetch(task, out):
    dst = out / task
    dst.mkdir(parents=True, exist_ok=True)
    have = {p.name for p in dst.glob("episode*.json")}
    if len(have) == EXPECT:
        return task, 0, EXPECT
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/dataset/{task}/{VARIANT}.zip"

    def body():
        got = 0
        with zipfile.ZipFile(io.BufferedReader(RangeFile(url), 8 << 20)) as z:
            members = [(i, MEMBER.search(i.filename)) for i in z.infolist()]
            members = sorted(((i, m) for i, m in members if m), key=lambda x: x[0].header_offset)
            if len(members) != EXPECT:
                raise RuntimeError(f"{task}: {len(members)} instruction members, expected {EXPECT}")
            for i, m in members:
                name = f"episode{m.group(1)}.json"
                if name in have:
                    continue
                data = z.read(i)
                json.loads(data)                           # refuse a truncated read
                tmp = dst / f".{name}.tmp"
                tmp.write_bytes(data)
                os.replace(tmp, dst / name)
                have.add(name)
                got += 1
        return got

    got = retry(body)
    return task, got, len(have)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", default="", help="comma-separated subset; default all 50")
    ap.add_argument("--compare", type=pathlib.Path, default=None, help="extracted archives to check against")
    a = ap.parse_args()
    tasks = a.tasks.split(",") if a.tasks else sorted(
        s["spec"]["root"].split("/")[1] for s in json.loads(SPECS.read_text())["specs"])
    print(f"{len(tasks)} tasks -> {a.out}", flush=True)
    t0, bad = time.time(), []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for fut, task in [(ex.submit(fetch, t, a.out), t) for t in tasks]:
            try:
                t, got, total = fut.result()
                print(f"{time.time() - t0:6.0f}s {t}: fetched {got}, total {total}", flush=True)
                if total != EXPECT:
                    bad.append(t)
            except Exception as e:  # noqa: BLE001 - report every task, then fail
                print(f"FAILED {task}: {e!r}", flush=True)
                bad.append(task)
    compared = diff = 0
    for t in tasks if a.compare else []:
        ref = a.compare / t / VARIANT / "instructions"
        if ref.is_dir():
            for p in ref.glob("episode*.json"):
                compared += 1
                diff += not filecmp.cmp(p, a.out / t / p.name, shallow=False)
    summary = dict(tasks=len(tasks), failed=bad, files=sum(len(list((a.out / t).glob("episode*.json"))) for t in tasks),
                   files_compared=compared, files_different=diff, revision=REVISION, seconds=time.time() - t0)
    print(json.dumps(summary), flush=True)
    (a.out / "fetch_summary.json").write_text(json.dumps(summary, indent=1))
    if bad or diff or (a.compare and not compared):
        raise SystemExit("FETCH FAILED")
    print("FETCH PASS", flush=True)


if __name__ == "__main__":
    main()
