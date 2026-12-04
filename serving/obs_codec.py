"""Training-video codec emulation for served frames: the same settings and code as ``_make_obs_codec`` of
``eval/robocasa/robocasa_benchmark.py``, importable from ``serving`` without the RoboCasa benchmark's imports.
``lerobot:30`` is the LeRobot writer's default encoder (libsvtav1, GOP 2, crf 30)."""

from __future__ import annotations

import os


def make_obs_codec(spec: str | None, svt_lp: int | None = None):
    """``"x264:23"`` -> f(HWC uint8) -> HWC uint8 after a one-frame (I-frame)
    yuv420p encode/decode through PyAV; None or "" -> identity. ``svt_lp`` (SVT-AV1 specs only): the encoder's
    logical-processor count (``svtav1-params lp=N``); None keeps SVT's default (every core). Threading only."""
    if not spec:
        return lambda x: x
    import io

    import av
    import numpy as np

    av.logging.set_level(av.logging.ERROR)
    name, crf = spec.split(":")
    codec = {"x264": "libx264", "svtav1": "libsvtav1", "lerobot": "libsvtav1"}[name]
    opts = {"crf": crf, "preset": "medium"} if name == "x264" else {"crf": crf}
    # "lerobot:30" = LeRobot's encode_video_frames default: libsvtav1 g=2
    # crf=30 preset=12 (the RoboCasa365 info.json "h264" tag is stale). The
    # frame goes in twice so SVT-AV1 codes it as an in-stream keyframe, not in
    # single-picture mode.
    n_feed = 1
    if name == "lerobot":
        opts, n_feed = {"g": "2", "crf": crf, "preset": "12"}, 2
    if codec == "libsvtav1":
        os.environ.setdefault("SVT_LOG", "1")  # SVT prints its config banner per encoder otherwise
        if svt_lp is not None:
            opts = {**opts, "svtav1-params": f"lp={int(svt_lp)}"}

    def rt(x):
        buf = io.BytesIO()
        out = av.open(buf, "w", format="matroska")
        st = out.add_stream(codec, rate=20)
        st.width, st.height, st.pix_fmt, st.options = x.shape[1], x.shape[0], "yuv420p", opts
        for _ in range(n_feed):
            for pkt in st.encode(av.VideoFrame.from_ndarray(x, format="rgb24")):
                out.mux(pkt)
        for pkt in st.encode(None):
            out.mux(pkt)
        out.close()
        buf.seek(0)
        inp = av.open(buf)
        y = next(inp.decode(video=0)).to_ndarray(format="rgb24")
        inp.close()
        return np.ascontiguousarray(y)

    rt.spec = spec
    return rt


_WORKER_CODECS: dict = {}


def _codec_frame(args):
    """Process-pool worker: one codec round trip (``CodecPool``), single-threaded SVT encoders per process."""
    spec, frame = args
    rt = _WORKER_CODECS.get(spec)
    if rt is None:
        rt = _WORKER_CODECS[spec] = make_obs_codec(spec, svt_lp=1)
    return rt(frame)


class CodecPool:
    """The codec round trips of many frames on a spawn process pool. The history read sends 9 frames per camera per env
    per plan; a round trip is mostly encoder setup, and threads gain little because of the GIL. Each worker runs
    ``make_obs_codec(spec, svt_lp=1)``; frames come back in order."""

    def __init__(self, spec: str, workers: int) -> None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        self.spec, self.workers = spec, int(workers)
        self.ex = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"))

    def map(self, frames: list) -> list:
        n = len(frames)
        return list(self.ex.map(_codec_frame, [(self.spec, f) for f in frames],
                                chunksize=max(1, n // (4 * self.workers))))
