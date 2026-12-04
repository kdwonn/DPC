"""Re-encode the mp4s of LeRobot v3.0 datasets into a sibling root (short-GOP AV1).

Why: RoboCasa365 ships GOP-200 H.264, so every random window decodes up to 200
frames. LeRobot's own encode settings (libsvtav1, yuv420p, crf 30) with a short
GOP decode the same window several times faster.

Layout: ``<dst_root>/<dataset>/`` gets ``meta`` and ``data`` as symlinks to the
source, ``videos/<key>/chunk-XXX/file-XXX.mp4`` re-encoded for ``--cams`` and
symlinked for every other camera, so the result is a drop-in root
(``ROBOCASA_ROOT=<dst_root>``). Timestamps, fps and frame counts are preserved
(``-fps_mode passthrough``) and verified from the container header; a file whose
count differs is deleted and reported. Re-runs skip finished files.

    python scripts/reencode_lerobot_videos.py \\
        --src-root <robocasa root> --dst-root $OXE_ROOT/robocasa_lerobot_av1 \\
        --datasets robocasa365/pretrain-composite robocasa365/pretrain-atomic \\
        --cams observation.images.robot0_agentview_left observation.images.robot0_eye_in_hand \\
        --gop 2 --crf 30 --preset 10 --jobs 3 --threads 4 --verify-psnr 4

The command above made the ``robocasa_lerobot_av1`` root of the released runs:
56 GB of GOP-200 H.264 become 219 GB of GOP-2 AV1 (every second frame is a
keyframe). SVT-AV1's ``lp=`` does not cap the CPU use: one process takes 6–8
cores, so ``--jobs`` is the real throttle.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
log = logging.getLogger("reencode")


def _nb_frames(path: Path) -> int | None:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=False).stdout.strip()
    return int(out) if out.isdigit() else None


def _drop_cache(path: Path) -> None:
    """Tell the kernel we are done with this file: streaming a few hundred GB
    through the page cache otherwise leaves the machine "low on memory" for every
    heuristic that does not count cache as free."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _encode(src: Path, dst: Path, args) -> tuple[Path, str, float, int, int]:
    """→ (dst, status, seconds, src_frames, dst_frames)."""
    t0 = time.time()
    n_src = _nb_frames(src)
    if dst.exists() and _nb_frames(dst) == n_src and n_src is not None:
        return dst, "skip", 0.0, n_src, n_src
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.mp4")
    cmd = [
        # -threads before -i bounds the H.264 decoder's threads. The encoder
        # dominates the CPU use (see the module docstring).
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-threads", str(args.threads), "-i", str(src),
        "-c:v", "libsvtav1", "-preset", str(args.preset), "-crf", str(args.crf), "-g", str(args.gop),
        "-pix_fmt", "yuv420p", "-svtav1-params", f"lp={args.threads}", "-fps_mode", "passthrough", "-an",
        str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        return dst, f"ffmpeg failed: {r.stderr.strip()[-300:]}", time.time() - t0, n_src or -1, -1
    n_dst = _nb_frames(tmp)
    if n_src is None or n_dst != n_src:
        tmp.unlink(missing_ok=True)
        return dst, f"frame count mismatch {n_src} -> {n_dst}", time.time() - t0, n_src or -1, n_dst or -1
    os.replace(tmp, dst)
    _drop_cache(src)
    _drop_cache(dst)
    return dst, "ok", time.time() - t0, n_src, n_dst


def _psnr_report(jobs: list[tuple[Path, Path]], n: int) -> None:
    """Quality check of a lossy re-encode: PSNR of the re-encoded frames against
    the source frames on n random 10-frame windows per file (torchcodec, CPU)."""
    import numpy as np
    from torchcodec.decoders import VideoDecoder

    rng = np.random.default_rng(0)
    vals = []
    for src, dst in jobs:
        a = VideoDecoder(str(src), num_ffmpeg_threads=1, seek_mode="approximate")
        b = VideoDecoder(str(dst), num_ffmpeg_threads=1, seek_mode="approximate")
        nf = min(a.metadata.num_frames, b.metadata.num_frames)
        for _ in range(n):
            base = int(rng.integers(0, max(1, nf - 30)))
            idx = list(range(base, min(nf, base + 30), 3))
            x = a.get_frames_at(indices=idx).data.float()
            y = b.get_frames_at(indices=idx).data.float()
            mse = ((x - y) ** 2).mean().item()
            vals.append(10 * np.log10(255.0 ** 2 / max(mse, 1e-6)))
    vals = np.asarray(vals)
    log.info("PSNR over %d windows (%d files): min %.1f dB, p10 %.1f, mean %.1f, max %.1f",
             len(vals), len(jobs), vals.min(), np.percentile(vals, 10), vals.mean(), vals.max())


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        return
    dst.symlink_to(src.resolve())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-root", type=Path, required=True)
    ap.add_argument("--dst-root", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", required=True, help="relative to the roots, e.g. robocasa365/pretrain-composite")
    ap.add_argument("--cams", nargs="+", required=True, help="video keys to re-encode; others are symlinked")
    ap.add_argument("--gop", type=int, default=2)
    ap.add_argument("--crf", type=int, default=30)
    ap.add_argument("--preset", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=3, help="concurrent ffmpeg processes (≈ 6–8 cores each)")
    ap.add_argument("--threads", type=int, default=4, help="SVT-AV1 lp= per process")
    ap.add_argument("--limit", type=int, default=None, help="encode only the first N files (smoke test)")
    ap.add_argument("--verify-psnr", type=int, default=0,
                    help="after encoding, decode N random 10-frame windows per file pair and report PSNR (min/mean)")
    args = ap.parse_args()

    jobs: list[tuple[Path, Path]] = []
    for ds in args.datasets:
        src, dst = args.src_root / ds, args.dst_root / ds
        info = json.load(open(src / "meta" / "info.json"))
        dst.mkdir(parents=True, exist_ok=True)
        for sub in ("meta", "data"):
            _link(src / sub, dst / sub)
        for extra in src.iterdir():
            if extra.name not in ("meta", "data", "videos"):
                _link(extra, dst / extra.name)
        for key, feat in info["features"].items():
            if feat.get("dtype") != "video":
                continue
            for f in sorted((src / "videos" / key).rglob("*.mp4")):
                rel = f.relative_to(src)
                if key in args.cams:
                    jobs.append((f, dst / rel))
                else:
                    _link(f, dst / rel)
    if args.limit:
        jobs = jobs[: args.limit]
    log.info("%d files to encode (gop %d, crf %d, preset %d, %d x %d threads) -> %s",
             len(jobs), args.gop, args.crf, args.preset, args.jobs, args.threads, args.dst_root)
    t0 = time.time()
    done = ok = skip = 0
    in_bytes = out_bytes = 0
    bad: list[str] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(_encode, s, d, args): (s, d) for s, d in jobs}
        for fut in as_completed(futs):
            s, d = futs[fut]
            dst, status, secs, n_src, n_dst = fut.result()
            done += 1
            if status == "ok" or status == "skip":
                ok += status == "ok"
                skip += status == "skip"
                in_bytes += s.stat().st_size
                out_bytes += dst.stat().st_size
            else:
                bad.append(f"{s}: {status}")
                log.error("%s: %s", s, status)
            if done % 10 == 0 or done == len(jobs):
                el = time.time() - t0
                log.info("%d/%d done (%d ok, %d skipped, %d bad) %.0fs; size x%.2f; last %s %d frames in %.0fs",
                         done, len(jobs), ok, skip, len(bad), el, out_bytes / max(1, in_bytes), d.name, n_dst, secs)
    log.info("finished in %.0fs: %d ok, %d skipped, %d bad; %.1f GB -> %.1f GB",
             time.time() - t0, ok, skip, len(bad), in_bytes / 1e9, out_bytes / 1e9)
    if args.verify_psnr and not bad:
        _psnr_report(jobs, args.verify_psnr)
    for b in bad:
        log.error("BAD %s", b)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
