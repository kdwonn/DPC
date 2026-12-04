"""AgiBot World Beta dexterous-hand tasks (raw release) → LeRobot v3.0, one dataset per task.

Source: the 19 dexterous-hand tasks of the raw AgiBot World Beta release
(https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta), extracted into
``<src>/observations/<task>/<episode>/videos/head_color.mp4``, ``<src>/proprio_stats/<task>/<episode>/proprio_stats.h5``
and ``<src>/task_info/task_<task>.json``. Only the head video is read.
Output: ``<dst>/tasks/task_<id>/{meta,data,videos}``, the per-task layout of the griffin
mirror (BAAI's any4lerobot conversion), so one reader covers both AgiBot halves.

Schema = griffin's gripper schema with the any4lerobot DEXHAND differences:
  * ``{observation.states,actions}.effector.position`` are [12] (6 hand joints per side, rad);
  * only ``observation.images.head`` (the dexterous-hand wrist views are fisheye cameras, not used);
  * same arrow types (fixed_size_list for 1-D, list<list<float>> + Array2D field metadata for
    ``end.*``), the same ``huggingface`` schema metadata, one row group per episode, ~100 MB files.
Additions griffin lacks:
  * ``actions.<g>.valid`` (bool) — row t is in the h5's ``action/<g>/index`` (the controller sent
    a command at t). The action arrays themselves are copied as BAAI does;
  * ``episode_id`` in meta/episodes — the raw AgiBot episode id;
  * ``meta/skipped_episodes.json`` — raw ids not written, with the reason.
Videos: one mp4 per episode, hardlinked from the raw tree (no re-encode, no copy; falls back to
a copy across filesystems), ``from_timestamp`` 0.
meta/stats.json covers the numeric features only (exact, over all frames of the task).

Per-frame semantics follow any4lerobot ``agibot_utils.load_local_dataset``: float64 → float32;
an empty action array → zeros; an action array shorter than the state → the state, with the
action scattered at ``action/<g>/index`` (``end`` falls back to the joint index); longer → skip.
An episode is written only if it has a task_info entry, a proprio h5 and a head mp4 whose frame
count equals the h5 row count.

Each task is written to ``tasks/.task_<id>.tmp``, verified (row counts, contiguity, schema vs a
griffin reference, h5 round trip, torchcodec decode of first/last frames), then renamed.
Re-runs skip tasks whose final dir has ``meta/info.json``.

    python scripts/data_prep/agibot/convert_dex.py --src <raw AgiBot World Beta> --dst $OXE_ROOT/agibot_dex_lerobot \
        --ref-schema $OXE_ROOT/griffinlabs/AgiBot-World-Beta-no-torso-movement/tasks/task_327/data/chunk-000/file-000.parquet
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 30
CHUNKS_SIZE = 1000
DATA_FILE_BYTES = 100 * 2**20
DEX_TASKS = [475, 536, 549, 554, 577, 578, 595, 608, 620, 622, 660, 679, 705, 710, 727, 730, 731, 749, 753]
HEAD = "observation.images.head"
VIDEO = dict(codec_name="av1", width=640, height=480, pix_fmt="yuv420p", r_frame_rate="30/1")

ARM = [f"{s}_arm_{i}" for s in ("left", "right") for i in range(7)]
HAND = [f"{s}_joint_{i}" for s in ("left", "right") for i in range(6)]
# (feature, h5 dataset, shape, motor names) in griffin's column order
STATES = [
    ("observation.states.effector.position", "state/effector/position", (12,), HAND),
    ("observation.states.end.orientation", "state/end/orientation", (2, 4), ["left_xyzw", "right_xyzw"]),
    ("observation.states.end.position", "state/end/position", (2, 3), ["left_xyz", "right_xyz"]),
    ("observation.states.head.position", "state/head/position", (2,), ["yaw", "patch"]),
    ("observation.states.joint.current_value", "state/joint/current_value", (14,), ARM),
    ("observation.states.joint.position", "state/joint/position", (14,), ARM),
    ("observation.states.robot.orientation", "state/robot/orientation", (4,), ["x", "y", "z", "w"]),
    ("observation.states.robot.position", "state/robot/position", (3,), ["x", "y", "z"]),
    ("observation.states.waist.position", "state/waist/position", (2,), ["pitch", "lift"]),
]
ACTIONS = [
    ("actions.effector.position", "action/effector/position", (12,), HAND),
    ("actions.end.orientation", "action/end/orientation", (2, 4), ["left_xyzw", "right_xyzw"]),
    ("actions.end.position", "action/end/position", (2, 3), ["left_xyz", "right_xyz"]),
    ("actions.head.position", "action/head/position", (2,), ["yaw", "patch"]),
    ("actions.joint.position", "action/joint/position", (14,), ARM),
    ("actions.robot.velocity", "action/robot/velocity", (2,), ["x_vel", "yaw_vel"]),
    ("actions.waist.position", "action/waist/position", (2,), ["pitch", "lift"]),
]
VALID_GROUPS = ["effector", "end", "head", "joint", "robot", "waist"]
INDEX_COLS = [("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"),
              ("index", "int64"), ("task_index", "int64")]

ACTION_CONFIG_T = pa.list_(pa.struct([("action_text", pa.string()), ("end_frame", pa.int64()),
                                      ("skill", pa.string()), ("start_frame", pa.int64())]))
V = f"videos/{HEAD}"
EPISODES_SCHEMA = pa.schema([
    ("episode_index", pa.int64()), ("tasks", pa.list_(pa.string())), ("length", pa.int64()),
    ("data/chunk_index", pa.int64()), ("data/file_index", pa.int64()),
    ("dataset_from_index", pa.int64()), ("dataset_to_index", pa.int64()),
    (f"{V}/chunk_index", pa.int64()), (f"{V}/file_index", pa.int64()),
    (f"{V}/from_timestamp", pa.float64()), (f"{V}/to_timestamp", pa.float64()),
    ("action_config", ACTION_CONFIG_T),
    ("meta/episodes/chunk_index", pa.int64()), ("meta/episodes/file_index", pa.int64()),
    ("episode_id", pa.int64()),
])


# --------------------------------------------------------------------------- schema
# list children are named "element", as parquet writes and reads them back (and as griffin's schema has)
def fixed_list(n: int) -> pa.DataType:
    return pa.list_(pa.field("element", pa.float32()), n)


LIST2D = pa.list_(pa.field("element", pa.list_(pa.field("element", pa.float32()))))


def _arrow_field(name: str, shape: tuple[int, ...]) -> pa.Field:
    if len(shape) == 1:
        return pa.field(name, fixed_list(shape[0]))
    return pa.field(name, LIST2D, metadata={
        "ARROW:extension:metadata": json.dumps([list(shape), "float32"]),
        "ARROW:extension:name": "datasets.features.features.Array2DExtensionType"})


def _hf_feature(shape: tuple[int, ...]) -> dict:
    if len(shape) == 1:
        return {"feature": {"dtype": "float32", "_type": "Value"}, "length": shape[0], "_type": "List"}
    return {"shape": list(shape), "dtype": "float32", "_type": "Array2D"}


def data_schema() -> pa.Schema:
    fields, hf = [], {}
    for name, _, shape, _ in STATES + ACTIONS:
        fields.append(_arrow_field(name, shape))
        hf[name] = _hf_feature(shape)
    for g in VALID_GROUPS:
        fields.append(pa.field(f"actions.{g}.valid", pa.bool_()))
        hf[f"actions.{g}.valid"] = {"dtype": "bool", "_type": "Value"}
    for name, dt in INDEX_COLS:
        fields.append(pa.field(name, pa.float32() if dt == "float32" else pa.int64()))
        hf[name] = {"dtype": dt, "_type": "Value"}
    return pa.schema(fields, metadata={"huggingface": json.dumps({"info": {"features": hf}})})


def info_features() -> dict:
    feats = {HEAD: {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "rgb"],
                    "info": {"video.height": 480, "video.width": 640, "video.codec": "av1",
                             "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "video.fps": FPS,
                             "video.channels": 3, "has_audio": False}}}
    for name, _, shape, motors in STATES + ACTIONS:
        feats[name] = {"dtype": "float32", "shape": list(shape), "names": {"motors": motors}}
    for g in VALID_GROUPS:
        feats[f"actions.{g}.valid"] = {"dtype": "bool", "shape": [1], "names": None}
    for name, dt in INDEX_COLS:
        feats[name] = {"dtype": dt, "shape": [1], "names": None}
    return feats


def _col(arr: np.ndarray, field: pa.Field) -> pa.Array:
    n = arr.shape[0]
    if pa.types.is_fixed_size_list(field.type):
        return pa.FixedSizeListArray.from_arrays(pa.array(arr.reshape(-1), pa.float32()), type=field.type)
    if pa.types.is_list(field.type):                                   # [n, a, b] → list<list<float>>
        a, b = arr.shape[1:]
        inner = pa.ListArray.from_arrays(pa.array(np.arange(0, n * a * b + 1, b, dtype=np.int32)),
                                         pa.array(arr.reshape(-1), pa.float32()), type=field.type.value_type)
        return pa.ListArray.from_arrays(pa.array(np.arange(0, n * a + 1, a, dtype=np.int32)), inner, type=field.type)
    return pa.array(arr, field.type)


# --------------------------------------------------------------------------- reading
class Skip(Exception):
    pass


def probe_video(path: Path) -> dict:
    if not path.exists():
        raise Skip("no head mp4")
    if path.stat().st_size == 0:
        raise Skip("zero-byte head mp4")
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames", "-of", "json", str(path)],
                       capture_output=True, text=True)
    streams = json.loads(r.stdout or "{}").get("streams") if r.returncode == 0 else None
    if not streams:
        raise Skip(f"ffprobe failed: {r.stderr.strip()[-200:]}")
    s = streams[0]
    for k, want in VIDEO.items():
        if s.get(k) != want:
            raise Skip(f"video {k}={s.get(k)} (want {want})")
    return {"frames": int(s["nb_frames"])}


def read_episode(h5_path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """(columns, valid masks, notes) for one episode, any4lerobot semantics."""
    notes: dict = {}
    with h5py.File(h5_path, "r") as f:
        n = len(f["state/joint/position"])
        if n == 0:
            raise Skip("empty proprio")
        cols: dict[str, np.ndarray] = {}
        for name, key, shape, _ in STATES:
            a = np.asarray(f[key], dtype=np.float32)
            if a.size == 0:
                a = np.zeros((n, *shape), np.float32)
                notes.setdefault("empty", []).append(name)
            if a.shape != (n, *shape):
                raise Skip(f"{key} shape {a.shape} != {(n, *shape)}")
            cols[name] = a
        idx: dict[str, np.ndarray] = {}
        for g in VALID_GROUPS:
            i = np.asarray(f[f"action/{g}/index"], dtype=np.int64) if f"action/{g}/index" in f else np.zeros(0, np.int64)
            if i.size and (i.min() < 0 or i.max() >= n):
                raise Skip(f"action/{g}/index out of range [0, {n})")
            idx[g] = i
        if idx["end"].size == 0:                       # any4lerobot: "agibot lost end index, replace it with joint"
            idx["end"] = idx["joint"]
        for name, key, shape, _ in ACTIONS:
            g = key.split("/")[1]
            a = np.asarray(f[key], dtype=np.float32)
            if a.size == 0:
                a = np.zeros((n, *shape), np.float32)
                notes.setdefault("empty", []).append(name)
            elif len(a) < n:
                skey = key.replace("action/", "state/")
                base = np.asarray(f[skey], dtype=np.float32) if skey in f else np.zeros(0, np.float32)
                base = base.copy() if base.shape == (n, *shape) else np.zeros((n, *shape), np.float32)
                if len(idx[g]) != len(a):
                    raise Skip(f"{key} has {len(a)} rows but its index has {len(idx[g])}")
                base[idx[g]] = a
                a = base
                notes.setdefault("scattered", []).append(name)
            elif len(a) > n:
                raise Skip(f"{key} has {len(a)} rows > {n} state rows")
            if a.shape != (n, *shape):
                raise Skip(f"{key} shape {a.shape} != {(n, *shape)}")
            cols[name] = a
    valid = {}
    for g in VALID_GROUPS:
        m = np.zeros(n, bool)
        if idx[g].size:
            m[idx[g]] = True
        else:
            m[:] = True
            notes.setdefault("no_index", []).append(g)
        valid[f"actions.{g}.valid"] = m
    return cols, valid, notes


# --------------------------------------------------------------------------- per task
def _stats(a: np.ndarray) -> dict:
    a = a.astype(np.float64)
    q = np.quantile(a, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(),
            "std": a.std(0).tolist(), "count": [int(a.shape[0])],
            "q01": q[0].tolist(), "q10": q[1].tolist(), "q50": q[2].tolist(), "q90": q[3].tolist(), "q99": q[4].tolist()}


def _place_video(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copyfile(src, dst)
        return "copy"


def convert_task(task: int, src: Path, dst: Path, ref_schema: Path | None, probe_threads: int) -> dict:
    t0 = time.time()
    final = dst / "tasks" / f"task_{task}"
    if (final / "meta" / "info.json").exists():
        return {"task": task, "status": "exists"}
    tmp = dst / "tasks" / f".task_{task}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "meta" / "episodes" / "chunk-000").mkdir(parents=True)

    entries = {int(e["episode_id"]): e for e in json.loads((src / "task_info" / f"task_{task}.json").read_text())}
    obs_ids = {int(p.name) for p in (src / "observations" / str(task)).iterdir() if p.name.isdigit()}
    h5_ids = {int(p.name) for p in (src / "proprio_stats" / str(task)).iterdir() if p.name.isdigit()}
    skipped: dict[int, str] = {}
    for e in sorted(obs_ids | h5_ids):
        if e not in entries:
            skipped[e] = "no task_info entry"
        elif e not in h5_ids:
            skipped[e] = "no proprio h5"
    for e in sorted(entries):
        if e not in obs_ids and e not in skipped:
            skipped[e] = "no observations dir"
    cand = [e for e in sorted(entries) if e in h5_ids and e in obs_ids]

    def probe(e):
        try:
            return e, probe_video(src / "observations" / str(task) / str(e) / "videos" / "head_color.mp4"), None
        except Skip as s:
            return e, None, str(s)
    with ThreadPoolExecutor(probe_threads) as ex:
        probes = {e: (v, err) for e, v, err in ex.map(probe, cand)}

    schema = data_schema()
    writer, file_counter, file_bytes = None, -1, DATA_FILE_BYTES
    ep_rows: list[dict] = []
    tasks_index: dict[str, int] = {}
    acc: dict[str, list[np.ndarray]] = {}
    notes_count: dict[str, int] = {}
    links = {"link": 0, "copy": 0}
    total = 0
    for e in cand:
        v, err = probes[e]
        if err:
            skipped[e] = err
            continue
        try:
            cols, valid, notes = read_episode(src / "proprio_stats" / str(task) / str(e) / "proprio_stats.h5")
        except Skip as s:
            skipped[e] = str(s)
            continue
        except (OSError, KeyError, ValueError) as x:
            skipped[e] = f"h5 read error: {type(x).__name__}: {x}"
            continue
        n = len(cols["observation.states.joint.position"])
        if v["frames"] != n:
            skipped[e] = f"head mp4 has {v['frames']} frames, h5 has {n} rows"
            continue
        for k, names in notes.items():
            for name in names:
                notes_count[f"{k}:{name}"] = notes_count.get(f"{k}:{name}", 0) + 1

        ent = entries[e]
        task_str = f"{ent['task_name']} | {ent.get('init_scene_text', '')}"
        ti = tasks_index.setdefault(task_str, len(tasks_index))
        ep = len(ep_rows)
        frame = np.arange(n, dtype=np.int64)
        idx_cols = {"timestamp": (frame / FPS).astype(np.float32), "frame_index": frame,
                    "episode_index": np.full(n, ep, np.int64), "index": total + frame,
                    "task_index": np.full(n, ti, np.int64)}
        allc = {**cols, **valid, **idx_cols}
        table = pa.Table.from_arrays([_col(allc[f.name], f) for f in schema], schema=schema)

        if file_bytes >= DATA_FILE_BYTES:
            if writer is not None:
                writer.close()
            file_counter += 1
            path = tmp / "data" / f"chunk-{file_counter // CHUNKS_SIZE:03d}" / f"file-{file_counter % CHUNKS_SIZE:03d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            writer, file_bytes = pq.ParquetWriter(str(path), schema, compression="snappy"), 0
        writer.write_table(table, row_group_size=n)
        file_bytes += table.nbytes

        vpath = tmp / "videos" / HEAD / f"chunk-{ep // CHUNKS_SIZE:03d}" / f"file-{ep % CHUNKS_SIZE:03d}.mp4"
        links[_place_video(src / "observations" / str(task) / str(e) / "videos" / "head_color.mp4", vpath)] += 1

        ac = [{"action_text": a.get("action_text"), "skill": a.get("skill"),
               "end_frame": None if a.get("end_frame") is None else int(a["end_frame"]),
               "start_frame": None if a.get("start_frame") is None else int(a["start_frame"])}
              for a in ent.get("label_info", {}).get("action_config", [])]
        ep_rows.append({
            "episode_index": ep, "tasks": [task_str], "length": n,
            "data/chunk_index": file_counter // CHUNKS_SIZE, "data/file_index": file_counter % CHUNKS_SIZE,
            "dataset_from_index": total, "dataset_to_index": total + n,
            f"{V}/chunk_index": ep // CHUNKS_SIZE, f"{V}/file_index": ep % CHUNKS_SIZE,
            f"{V}/from_timestamp": 0.0, f"{V}/to_timestamp": n / FPS,
            "action_config": ac, "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0, "episode_id": e,
        })
        for k in (*cols, *valid, *idx_cols):
            acc.setdefault(k, []).append(allc[k])
        total += n
    if writer is not None:
        writer.close()
    if not ep_rows:
        raise RuntimeError(f"task {task}: no convertible episodes ({len(skipped)} skipped)")

    pq.write_table(pa.Table.from_pylist(ep_rows, schema=EPISODES_SCHEMA),
                   str(tmp / "meta" / "episodes" / "chunk-000" / "file-000.parquet"), compression="snappy")
    pd.DataFrame({"task_index": list(tasks_index.values())}, index=list(tasks_index)).to_parquet(
        tmp / "meta" / "tasks.parquet")
    stats = {k: _stats(np.concatenate(v)) for k, v in acc.items()}
    (tmp / "meta" / "stats.json").write_text(json.dumps(stats, indent=4))
    (tmp / "meta" / "skipped_episodes.json").write_text(json.dumps(
        {"total_skipped": len(skipped), "skipped": {str(k): v for k, v in sorted(skipped.items())}}, indent=4))
    info = {"codebase_version": "v3.0", "robot_type": "a2d", "total_episodes": len(ep_rows), "total_frames": total,
            "total_tasks": len(tasks_index), "chunks_size": CHUNKS_SIZE, "data_files_size_in_mb": 100,
            "video_files_size_in_mb": 500, "fps": FPS, "splits": {"train": f"0:{len(ep_rows)}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": info_features()}

    checks = verify(tmp, info, ep_rows, src, task, ref_schema)
    (tmp / "meta" / "info.json").write_text(json.dumps(info, indent=4))  # written last: marks the task complete
    os.rename(tmp, final)
    density = {g: float(np.concatenate(acc[f"actions.{g}.valid"]).mean()) for g in VALID_GROUPS}
    return {"task": task, "status": "ok", "episodes": len(ep_rows), "frames": total, "tasks": len(tasks_index),
            "skipped": len(skipped), "skip_reasons": _reason_counts(skipped), "notes": notes_count,
            "valid_density": density, "videos": links, "data_files": file_counter + 1, "checks": checks,
            "seconds": round(time.time() - t0, 1)}


def _reason_counts(skipped: dict[int, str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in skipped.values():
        key = r.split(":")[0] if r.startswith(("ffprobe", "h5 read")) else ("frame mismatch" if "frames, h5 has" in r else r)
        out[key] = out.get(key, 0) + 1
    return out


# --------------------------------------------------------------------------- verify
def verify(root: Path, info: dict, ep_rows: list[dict], src: Path, task: int, ref_schema: Path | None) -> dict:
    eps = pq.read_table(str(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")).to_pandas()
    assert list(eps.episode_index) == list(range(len(eps))), "episode_index not contiguous"
    assert (eps.dataset_from_index.to_numpy()[1:] == eps.dataset_to_index.to_numpy()[:-1]).all(), "from/to gap"
    assert int(eps.length.sum()) == info["total_frames"] == int(eps.dataset_to_index.iloc[-1]), "frame totals"
    assert np.allclose(eps[f"{V}/to_timestamp"] - eps[f"{V}/from_timestamp"], eps.length / FPS), "video spans"

    files = sorted((root / "data").rglob("*.parquet"))
    rows = 0
    schema = data_schema()
    for p in files:
        s = pq.read_schema(str(p))
        assert s.equals(schema, check_metadata=False), f"{p}: schema differs from the writer's"
        t = pq.read_table(str(p), columns=["index", "episode_index", "frame_index"])
        idx = t.column("index").to_numpy()
        assert (np.diff(idx) == 1).all() and idx[0] == rows, f"{p}: index not contiguous"
        rows += len(idx)
    assert rows == info["total_frames"], f"data rows {rows} != {info['total_frames']}"

    ref = "skipped"
    if ref_schema is not None:
        rs, ours = pq.read_schema(str(ref_schema)), pq.read_schema(str(files[0]))
        ours_core = [n for n in ours.names if not n.endswith(".valid")]
        assert ours_core == rs.names, f"column order differs from griffin: {ours_core} vs {rs.names}"
        for name in rs.names:
            a, b = ours.field(name), rs.field(name)
            if "effector" in name:
                assert a.type == fixed_list(12) and b.type == fixed_list(2), f"{name}: {a.type} vs {b.type}"
            else:
                assert a.type == b.type and (a.metadata or {}) == (b.metadata or {}), f"{name}: {a} vs {b}"
        ref = "ok"

    # h5 round trip on the first and last episode
    for r in (ep_rows[0], ep_rows[-1]):
        p = root / info["data_path"].format(chunk_index=r["data/chunk_index"], file_index=r["data/file_index"])
        t = pq.read_table(str(p), filters=[("episode_index", "=", r["episode_index"])]).to_pydict()
        cols, valid, _ = read_episode(src / "proprio_stats" / str(task) / str(r["episode_id"]) / "proprio_stats.h5")
        for name in ("actions.joint.position", "observation.states.effector.position", "actions.end.position"):
            assert np.array_equal(np.asarray(t[name], np.float32), cols[name]), f"round trip {name} ep {r['episode_id']}"
        assert np.array_equal(np.asarray(t["actions.end.valid"]), valid["actions.end.valid"]), "round trip valid"

    # decode first/last frames of a few videos through the v3 path
    from torchcodec.decoders import VideoDecoder
    pick = sorted({0, len(ep_rows) - 1, len(ep_rows) // 2})
    for i in pick:
        r = ep_rows[i]
        p = root / info["video_path"].format(video_key=HEAD, chunk_index=r[f"{V}/chunk_index"],
                                             file_index=r[f"{V}/file_index"])
        d = VideoDecoder(str(p), seek_mode="exact", num_ffmpeg_threads=1)
        assert len(d) == r["length"], f"{p}: {len(d)} decoded frames != length {r['length']}"
        fr = d.get_frames_at(indices=[0, r["length"] - 1]).data
        assert tuple(fr.shape) == (2, 3, 480, 640), f"{p}: frame shape {tuple(fr.shape)}"
    return {"data_files": len(files), "ref_schema": ref, "decoded_videos": len(pick), "round_trip_eps": 2}


# --------------------------------------------------------------------------- main
def _run(args_tuple):
    task, src, dst, ref, threads = args_tuple
    try:
        return convert_task(task, src, dst, ref, threads)
    except Exception:
        return {"task": task, "status": "error", "error": traceback.format_exc()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--tasks", type=int, nargs="*", default=DEX_TASKS)
    ap.add_argument("--ref-schema", type=Path, default=None, help="a griffin data parquet to compare the schema to")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--probe-threads", type=int, default=4)
    args = ap.parse_args()
    os.umask(0o002)
    (args.dst / "tasks").mkdir(parents=True, exist_ok=True)

    def obs_bytes(t):
        return sum(p.stat().st_size for p in (args.src / "observations" / str(t)).glob("*/videos/head_color.mp4"))
    order = sorted(args.tasks, key=obs_bytes)      # smallest first: task 727 (19 eps) gates the rest
    first, rest = order[0], sorted(order[1:], key=obs_bytes, reverse=True)
    results = [_run((first, args.src, args.dst, args.ref_schema, args.probe_threads))]
    print(json.dumps(results[0]), flush=True)
    if results[0]["status"] == "error":
        print(f"first task {first} failed; not starting the rest", flush=True)
    else:
        # spawn, not fork: the parent imported torch (torchcodec) while verifying the first task
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for r in ex.map(_run, [(t, args.src, args.dst, args.ref_schema, args.probe_threads) for t in rest]):
                results.append(r)
                print(json.dumps(r), flush=True)

    summary_path = args.dst / "conversion_summary.json"
    prev = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    by_task = {**prev.get("tasks", {}), **{str(r["task"]): r for r in results if r["status"] != "exists"}}
    ok = [r for r in by_task.values() if r["status"] == "ok"]
    summary = {"episodes": sum(r["episodes"] for r in ok), "frames": sum(r["frames"] for r in ok),
               "skipped": sum(r["skipped"] for r in ok), "tasks_ok": len(ok),
               "tasks_error": sorted(int(t) for t, r in by_task.items() if r["status"] == "error"), "tasks": by_task}
    summary_path.write_text(json.dumps(summary, indent=1))
    print(f"SUMMARY tasks ok {len(ok)}/{len(args.tasks)} episodes {summary['episodes']} frames {summary['frames']} "
          f"({summary['frames'] / FPS / 3600:.1f} h) skipped {summary['skipped']} errors {summary['tasks_error']}",
          flush=True)
    return 1 if summary["tasks_error"] else 0


if __name__ == "__main__":
    sys.exit(main())
