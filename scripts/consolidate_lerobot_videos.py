"""Re-aggregate a LeRobot v3.0 dataset's mp4s into fewer, larger files — losslessly.

Why: LeRobot v3 packs many episodes per mp4, but at the 500 MB default
(`video_files_size_in_mb`) a large dataset still has hundreds of files per
camera. torchcodec binds one NVDEC session per open file and a GPU allows only
a limited number of sessions, so GPU decode of a whole mixture keeps opening
and closing them. Fewer files per camera avoid that. Only useful for
``data.decode_device=cuda``; CPU decode does not need it.

What it does, per dataset and per selected camera key:
  * groups the existing files (chunk, file order) into ≤ ``--max-files``
    contiguous groups balanced by frame count,
  * concatenates each group with ``ffmpeg -f concat -c copy`` (packets are
    re-muxed, pixels untouched; timestamps become continuous),
  * rewrites ``meta/episodes/**.parquet``: ``videos/<key>/chunk_index`` → 0,
    ``file_index`` → group index, ``from_timestamp`` / ``to_timestamp`` shifted
    by the frames that precede the episode's original file inside its group,
  * writes ``meta/info.json`` with the new ``video_files_size_in_mb``; symlinks
    ``data``, the other ``meta`` files and every camera that was not selected,
    so the result is a complete v3.0 dataset (stock ``LeRobotDataset`` opens it),
  * verifies: per output file ``nb_frames`` == the sum of its inputs, and with
    ``--verify K`` decodes K episodes per camera from BOTH trees with torchcodec
    (frame-index addressing, first/last/stride-3 window) and requires
    bit-identical frames.

    python scripts/consolidate_lerobot_videos.py --specs droid \\
        --oxe-root $OXE_ROOT --dst-oxe-root <new root> --max-files 16 --verify 24
    python scripts/consolidate_lerobot_videos.py --src <dataset dir> --dst <dataset dir> --cams KEY ...

Re-runs skip datasets whose outputs already exist with matching frame counts.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
log = logging.getLogger("consolidate")


def _probe(path: Path) -> tuple[int, float]:
    """(nb_frames, duration_s) from the container header."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames,duration",
         "-of", "default=noprint_wrappers=1", str(path)], capture_output=True, text=True, check=True).stdout
    kv = dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)
    return int(kv["nb_frames"]), float(kv["duration"])


def _link(src: Path, dst: Path, replace: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not replace:
            return
        dst.unlink()
    dst.symlink_to(src.resolve())


def _groups(frames: list[int], max_files: int) -> list[list[int]]:
    """Contiguous groups of file positions, balanced by frame count."""
    n = len(frames)
    g = max(1, min(n, max_files))
    total = sum(frames)
    target = total / g
    groups: list[list[int]] = [[]]
    acc = 0
    for i, f in enumerate(frames):
        remaining_groups = g - len(groups)
        if groups[-1] and acc + f > target * len(groups) and remaining_groups > 0 and (n - i) >= remaining_groups:
            groups.append([])
        groups[-1].append(i)
        acc += f
    return groups


def _concat(inputs: list[Path], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.mp4")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as lf:
        for p in inputs:
            lf.write(f"file '{p.resolve()}'\n")
        list_path = lf.name
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", list_path,
             "-c", "copy", "-map", "0:v:0", str(tmp)], capture_output=True, text=True, check=False)
        if r.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg concat failed for {out}: {r.stderr.strip()[-400:]}")
        os.replace(tmp, out)
    finally:
        os.unlink(list_path)


def _video_path(root: Path, info: dict, key: str, chunk: int, file: int) -> Path:
    return root / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)


def consolidate(src: Path, dst: Path, cams: list[str], max_files: int, jobs: int, verify: int, force: bool) -> dict:
    t0 = time.time()
    info = json.load(open(src / "meta" / "info.json"))
    fps = float(info["fps"])
    ep_files = sorted((src / "meta" / "episodes").rglob("file-*.parquet"))
    tables = [pq.read_table(str(f)) for f in ep_files]
    cams = [k for k in cams if f"videos/{k}/file_index" in tables[0].column_names]
    rep: dict = {"dataset": str(src), "cams": {}, "seconds": 0.0}

    # -- plan per camera ----------------------------------------------------- #
    plan: dict[str, dict] = {}
    for key in cams:
        pairs = sorted({(int(c), int(f)) for t in tables
                        for c, f in zip(t.column(f"videos/{key}/chunk_index").to_pylist(),
                                        t.column(f"videos/{key}/file_index").to_pylist(), strict=True)})
        paths = [_video_path(src, info, key, c, f) for c, f in pairs]
        with ThreadPoolExecutor(jobs) as ex:
            probes = list(ex.map(_probe, paths))
        frames = [p[0] for p in probes]
        groups = _groups(frames, max_files)
        # (chunk, file) → (new file index, frame offset inside the new file)
        remap: dict[tuple[int, int], tuple[int, int]] = {}
        for j, grp in enumerate(groups):
            off = 0
            for i in grp:
                remap[pairs[i]] = (j, off)
                off += frames[i]
        plan[key] = dict(pairs=pairs, paths=paths, frames=frames, groups=groups, remap=remap)
        log.info("%s / %s: %d files, %d frames → %d files (max %d frames)", src.name, key, len(pairs), sum(frames),
                 len(groups), max(sum(frames[i] for i in g) for g in groups))

    # -- skip if done -------------------------------------------------------- #
    done = (dst / "meta" / "info.json").exists() and not force
    if done:
        for key, p in plan.items():
            for j, grp in enumerate(p["groups"]):
                out = _video_path(dst, info, key, 0, j)
                if not out.exists() or _probe(out)[0] != sum(p["frames"][i] for i in grp):
                    done = False
    if done:
        log.info("%s: already consolidated, skipping (use --force to redo)", src.name)
        rep["skipped"] = True
        return rep

    # -- concat -------------------------------------------------------------- #
    # Outputs of an earlier run with a different --max-files (or a stale meta)
    # would otherwise be mistaken for ours: drop every mp4 under the camera
    # dir that is not a planned output, and replace planned ones whose frame
    # count is wrong.
    assert dst.resolve() != src.resolve()
    jobs_list = []
    for key, p in plan.items():
        planned = {_video_path(dst, info, key, 0, j) for j in range(len(p["groups"]))}
        for stale in (dst / "videos" / key).rglob("*.mp4"):
            if stale not in planned:
                log.info("  removing stale %s", stale)
                stale.unlink()
        for j, grp in enumerate(p["groups"]):
            out = _video_path(dst, info, key, 0, j)
            want = sum(p["frames"][i] for i in grp)
            if (out.exists() or out.is_symlink()) and _probe(out)[0] == want:
                continue
            jobs_list.append((key, j, [p["paths"][i] for i in grp], out, want))

    def run(job):
        key, j, inputs, out, want = job
        t = time.time()
        if len(inputs) == 1:                     # nothing to merge: link the original file
            _link(inputs[0], out, replace=True)
        else:
            _concat(inputs, out)
        got = _probe(out)[0]
        if got != want:
            out.unlink(missing_ok=True)
            raise RuntimeError(f"{out}: frame count {got} != {want} (inputs {len(inputs)})")
        return key, j, len(inputs), got, time.time() - t, out.stat().st_size

    with ThreadPoolExecutor(jobs) as ex:
        for key, j, n_in, got, secs, size in ex.map(run, jobs_list):
            log.info("  %s file-%03d: %d inputs, %d frames, %.1f GB, %.0fs", key, j, n_in, got, size / 1e9, secs)

    # -- metadata ------------------------------------------------------------ #
    (dst / "meta" / "episodes").mkdir(parents=True, exist_ok=True)
    for f, t in zip(ep_files, tables, strict=True):
        for key, p in plan.items():
            ch = t.column(f"videos/{key}/chunk_index").to_numpy()
            fi = t.column(f"videos/{key}/file_index").to_numpy()
            fr = t.column(f"videos/{key}/from_timestamp").to_numpy().astype(np.float64)
            to = t.column(f"videos/{key}/to_timestamp").to_numpy().astype(np.float64)
            new_fi = np.empty_like(fi)
            off = np.empty(len(fi), dtype=np.float64)
            for r in range(len(fi)):
                j, o = p["remap"][(int(ch[r]), int(fi[r]))]
                new_fi[r] = j
                off[r] = o / fps
            for name, arr in ((f"videos/{key}/chunk_index", np.zeros_like(ch)), (f"videos/{key}/file_index", new_fi),
                              (f"videos/{key}/from_timestamp", fr + off), (f"videos/{key}/to_timestamp", to + off)):
                idx = t.column_names.index(name)
                t = t.set_column(idx, name, pa.array(arr, type=t.schema.field(name).type))
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, str(out))
    new_info = dict(info)
    biggest = max(_video_path(dst, info, key, 0, j).stat().st_size for key, p in plan.items() for j in range(len(p["groups"])))
    new_info["video_files_size_in_mb"] = int(np.ceil(biggest / 2**20))
    json.dump(new_info, open(dst / "meta" / "info.json", "w"), indent=4)
    for entry in (src / "meta").iterdir():
        if entry.name not in ("episodes", "info.json"):
            _link(entry, dst / "meta" / entry.name)
    for entry in src.iterdir():
        if entry.name not in ("meta", "videos"):
            _link(entry, dst / entry.name)
    for entry in (src / "videos").iterdir():
        if entry.name not in plan:
            _link(entry, dst / "videos" / entry.name)

    # -- verify by decoding -------------------------------------------------- #
    if verify > 0:
        import torch
        from torchcodec.decoders import VideoDecoder

        bad = 0
        checked = 0
        decs: dict[str, VideoDecoder] = {}

        def dec(path: Path, mode: str) -> VideoDecoder:
            # src: "exact" (scan every packet = ground truth). dst: "approximate" —
            # what the loader's decoder pools use; it trusts the container's
            # timestamps, which are exactly what the concat rewrote.
            d = decs.get(str(path))
            if d is None:
                d = decs[str(path)] = VideoDecoder(str(path), num_ffmpeg_threads=1, seek_mode=mode)
            return d

        for key, p in plan.items():
            rows = []
            for t in tables:
                rows.extend(zip(t.column("episode_index").to_pylist(), t.column("length").to_pylist(),
                                t.column(f"videos/{key}/chunk_index").to_pylist(),
                                t.column(f"videos/{key}/file_index").to_pylist(),
                                t.column(f"videos/{key}/from_timestamp").to_pylist(), strict=True))
            rng = np.random.default_rng(0)
            pick = rng.choice(len(rows), size=min(verify, len(rows)), replace=False)
            # always include the first and the last episode of every input file:
            # an offset error lands on the first, the split-episode edge on the last
            first_of_file: dict[tuple[int, int], int] = {}
            last_of_file: dict[tuple[int, int], int] = {}
            for r, (_ep, _ln, c, f, fr) in enumerate(rows):
                if (c, f) not in last_of_file or fr > rows[last_of_file[(c, f)]][4]:
                    last_of_file[(c, f)] = r
                if (c, f) not in first_of_file or fr < rows[first_of_file[(c, f)]][4]:
                    first_of_file[(c, f)] = r
            for r in sorted(set(pick.tolist()) | set(last_of_file.values()) | set(first_of_file.values())):
                ep, length, c, f, fr = rows[r]
                j, off = p["remap"][(int(c), int(f))]
                first_src = int(round(fr * fps))
                first_dst = first_src + off
                n_src = p["frames"][p["pairs"].index((int(c), int(f)))]
                idx = sorted({0, *range(0, min(length, 30), 3), max(0, length - 1)})
                idx = [i for i in idx if first_src + i < n_src]      # frames past the file end: the loader drops those episodes
                if not idx:
                    continue
                a = dec(_video_path(src, info, key, c, f), "exact").get_frames_at(indices=[first_src + i for i in idx]).data
                b = dec(_video_path(dst, info, key, 0, j), "approximate").get_frames_at(indices=[first_dst + i for i in idx]).data
                checked += 1
                if not torch.equal(a, b):
                    bad += 1
                    log.error("MISMATCH %s ep %d (file %d/%d → %d @%d): mean|Δ| %.3f", key, ep, c, f, j, off,
                              (a.int() - b.int()).abs().float().mean().item())
            rep["cams"][key] = dict(files_in=len(p["pairs"]), files_out=len(p["groups"]), frames=sum(p["frames"]))
        rep["verified_episodes"] = checked
        rep["mismatches"] = bad
        log.info("%s: verified %d episode windows across %d cameras, %d mismatches", src.name, checked, len(plan), bad)
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specs", nargs="*", help="dataset names from data/oxe_specs.py (used cameras only)")
    ap.add_argument("--oxe-root", default=os.environ.get("OXE_ROOT"), help="default $OXE_ROOT")
    ap.add_argument("--robocasa-root", default=os.environ.get("ROBOCASA_ROOT"),
                    help="default $ROBOCASA_ROOT")
    ap.add_argument("--dst-oxe-root")
    ap.add_argument("--dst-robocasa-root")
    ap.add_argument("--src", type=Path, help="explicit dataset dir (instead of --specs)")
    ap.add_argument("--dst", type=Path)
    ap.add_argument("--cams", nargs="*", help="video keys for --src mode")
    ap.add_argument("--max-files", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--verify", type=int, default=24, help="episodes per camera to decode-compare (0 = off)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", type=Path, default=None, help="write a JSON report here")
    args = ap.parse_args()

    work: list[tuple[Path, Path, list[str]]] = []
    if args.src:
        work.append((args.src, args.dst, list(args.cams or [])))
    else:
        from data.oxe_specs import ALL_SPECS, SOURCE_ROOT_KEY, resolve_root

        roots = {"oxe_root": args.oxe_root, "robocasa_root": args.robocasa_root}
        dsts = {"oxe_root": args.dst_oxe_root, "robocasa_root": args.dst_robocasa_root}
        for name in args.specs or []:
            spec = ALL_SPECS[name]
            if spec.kind != "lerobot_v3":
                log.info("%s is not a v3 mp4 dataset; skipped", name)
                continue
            key = SOURCE_ROOT_KEY[spec.source]
            if key in roots and not roots[key]:
                raise SystemExit(f"{name}: set --{key.replace('_', '-')} or ${key.upper()}")
            if not dsts.get(key):
                raise SystemExit(f"{name}: --dst-{key.replace('_root', '')}-root is required")
            work.append((Path(resolve_root(spec, roots)), Path(dsts[key]) / spec.root, list(spec.cameras.values())))
    reports = []
    for src, dst, cams in work:
        if not cams:
            info = json.load(open(src / "meta" / "info.json"))
            cams = [k for k, f in info["features"].items() if f.get("dtype") == "video"]
        reports.append(consolidate(src, dst, cams, args.max_files, args.jobs, args.verify, args.force))
        log.info("%s", json.dumps(reports[-1]))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(reports, indent=1))
    bad = sum(r.get("mismatches", 0) for r in reports)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
