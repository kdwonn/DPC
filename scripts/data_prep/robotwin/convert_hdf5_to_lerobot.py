#!/usr/bin/env python
"""RoboTwin 2.0 demos (native HDF5) -> LeRobot v3.0 in RoboCOIN's column schema, for the u80 source ``robotwin``.

No public RoboTwin LeRobot release carries end-effector poses (they are 14-D joint targets), and u80's arm blocks
need poses. So this reads the HDF5 files RoboTwin's collector writes (``dataset/<task>/aloha-agilex_clean_50.zip``
of HF ``TianxingChen/RoboTwin2.0``) and writes one v3.0 repo per task with the columns the existing ``bimanual``
adapter reads (``reader="robocoin"``, data/u80_space.py ``_bimanual_rows``):

* ``eef_sim_pose_state`` [12] = left xyz + roll/pitch/yaw, right xyz + rpy, named ``{side}_eef_pos_{x,y,z}`` /
  ``{side}_eef_rot_{x,y,z}``, in the ROBOT ROOT (footprint) frame, rpy = extrinsic XYZ (R = Rz Ry Rx,
  ``data.action_space.rpy_to_matrix``). Source: ``endpose/{left,right}_endpose`` = the MEASURED fl_link6 / fr_link6 pose in the SAPIEN
  world frame, quaternion **w x y z** (transforms3d ``mat2quat``). World ->
  root: ``p_r = R_rootᵀ (p_w − t_root)``, ``R_r = R_rootᵀ R_w`` with ``t_root = (0, −0.65, 0)``, ``R_root = Rz(+90°)``
  (aloha-agilex ``robot_pose`` [0, −0.65, 0, 0.707, 0, 0, 0.707], sapien wxyz, normalized = exactly Rz(90°)); the
  robot pose is never randomized. In this frame +x is forward, +y left, z up.
* ``gripper_open_scale_state`` [2] = ``endpose/{left,right}_gripper``: the commanded gripper in [0, 1], 1 = open
  (``grip_polarity open_high``; the u80 action is the next row's, ``grip_action next_state``).
* ``observation.state`` / ``action`` [14] = ``joint_action/vector`` (joint DRIVE targets: 6 arm + gripper per arm)
  and its next row (last row repeated): kept for a joint baseline; the u80 adapter does not read them.
* ``observation.images.{cam_high, cam_left_wrist, cam_right_wrist}`` <- ``observation/{head,left,right}_camera/rgb``
  (JPEG of RGB arrays written by ``cv2.imencode``: decoded bytes are already RGB), 240 x 320, AV1 by LeRobot's own
  writer (libsvtav1, g 2, crf 30: the same encoder settings as the DROID / RoboCasa mirrors). ``front_camera``
  (never sent by an eval client) is dropped.
* ``task``: ONE instruction per episode, a seeded draw (``random.Random(f"{task}/{ep}")``) from that episode's
  ``seen`` list (``instructions/episodeN.json``); the eval protocol uses ``unseen`` texts.
* fps label 15 (as the official LeRobot conversion; the collector saves every 15 physics steps of 1/250 s plus
  extra frames at motion-segment boundaries, ~16.7 Hz nominal, irregular).

Also writes ``<repo>/robotwin_episodes.json``: per episode the HDF5 file, its collection seed (``seed.txt``) and
the max round-trip error of the rpy encoding (checked: the adapter's rpy -> R reproduces the HDF5 rotation).

    python scripts/data_prep/robotwin/convert_hdf5_to_lerobot.py --src <extracted hdf5 dir> --out $ROBOTWIN_ROOT --workers 12

Run it in a separate environment with lerobot 0.5.1 (the v3.0 writer), h5py and opencv: this repo's own environment
has an older lerobot, which writes v2.x. ``--variant aloha-agilex_randomized_500`` converts the 500-demo
domain-randomized set (same HDF5 schema) into ``<out>/aloha-agilex_randomized_500/<task>``. ``fetch_convert.sh``
downloads and converts either set task by task and calls this script.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

VARIANT = "aloha-agilex_clean_50"
VARIANTS = ("aloha-agilex_clean_50", "aloha-agilex_randomized_500")
FPS = 15
T_ROOT = np.array([0.0, -0.65, 0.0])
Q_ROOT_WXYZ = np.array([0.707, 0.0, 0.0, 0.707])
CAMS = {"observation.images.cam_high": "head_camera", "observation.images.cam_left_wrist": "left_camera",
        "observation.images.cam_right_wrist": "right_camera"}
POSE_NAMES = [f"{s}_eef_{p}_{a}" for s in ("left", "right") for p in ("pos", "rot") for a in "xyz"]
GRIP_NAMES = ["left_gripper_open_scale", "right_gripper_open_scale"]
JOINT_NAMES = [f"{s}_joint_{i}" for s in ("left", "right") for i in range(6)]
JOINT_NAMES = JOINT_NAMES[:6] + ["left_gripper"] + JOINT_NAMES[6:] + ["right_gripper"]


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """Same as data/action_space.py rpy_to_matrix (extrinsic XYZ, R = Rz Ry Rx), copied so that this script does not import the repo."""
    r, p, y = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack([np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
                     np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
                     np.stack([-sp, cp * sr, cp * cr], -1)], -2)


def matrix_to_rpy(R: np.ndarray) -> np.ndarray:
    """Inverse of ``rpy_to_matrix``: pitch = −asin(R20), roll = atan2(R21, R22), yaw = atan2(R10, R00)."""
    pitch = -np.arcsin(np.clip(R[..., 2, 0], -1.0, 1.0))
    roll = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    yaw = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    return np.stack([roll, pitch, yaw], -1)


R_ROOT = quat_wxyz_to_matrix(Q_ROOT_WXYZ)


def world_to_root(ep7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[T, 7] world endpose (xyz + wxyz) -> root-frame (p [T, 3], R [T, 3, 3])."""
    p = (np.asarray(ep7[:, :3], np.float64) - T_ROOT) @ R_ROOT          # R_rootᵀ (p − t) for row vectors
    R = R_ROOT.T @ quat_wxyz_to_matrix(ep7[:, 3:7])
    return p, R


def rot_err(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    M = np.swapaxes(Ra, -1, -2) @ Rb
    return np.arccos(np.clip((np.trace(M, axis1=-2, axis2=-1) - 1) * 0.5, -1, 1))


def decode_jpegs(arr) -> np.ndarray:
    import cv2

    out = []
    for b in arr:
        img = cv2.imdecode(np.frombuffer(bytes(b), np.uint8), cv2.IMREAD_COLOR)   # bytes of RGB arrays -> RGB
        out.append(img)
    return np.stack(out)


def convert_task(task: str, src_root: str, out_root: str, overwrite: bool, variant: str = VARIANT,
                 parallel_encoding: bool = False, image_threads: int = 0) -> dict:
    import h5py
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = time.time()
    src = Path(src_root) / task / variant
    out = Path(out_root) / variant / task
    if out.exists():
        if (out / "robotwin_episodes.json").is_file() and not overwrite:
            return {"task": task, "skipped": True}
        shutil.rmtree(out)
    seeds = [int(s) for s in (src / "seed.txt").read_text().split()]
    eps = sorted(int(p.stem[len("episode"):]) for p in (src / "data").glob("episode*.hdf5"))
    features = {k: {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channel"]} for k in CAMS}
    features.update({
        "eef_sim_pose_state": {"dtype": "float32", "shape": (12,), "names": POSE_NAMES},
        "gripper_open_scale_state": {"dtype": "float32", "shape": (2,), "names": GRIP_NAMES},
        "observation.state": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "action": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
    })
    ds = LeRobotDataset.create(repo_id=f"robotwin2/{variant}/{task}", fps=FPS, features=features, root=out,
                               robot_type="aloha-agilex", use_videos=True, image_writer_threads=image_threads)
    meta: dict = {"task": task, "variant": variant, "fps_label": FPS, "frame": "robot root (footprint)",
                  "t_root": T_ROOT.tolist(), "q_root_wxyz_normalized": (Q_ROOT_WXYZ / np.linalg.norm(Q_ROOT_WXYZ)).tolist(),
                  "episodes": {}}
    max_pos_err = max_rot_err = 0.0
    for new_idx, e in enumerate(eps):
        if new_idx != e:
            raise ValueError(f"{task}: episode files not contiguous ({eps[:10]}...)")
        with h5py.File(src / "data" / f"episode{e}.hdf5", "r") as f:
            L, Rr = f["endpose/left_endpose"][()], f["endpose/right_endpose"][()]
            gl, gr = f["endpose/left_gripper"][()], f["endpose/right_gripper"][()]
            jv = f["joint_action/vector"][()].astype(np.float32)
            imgs = {k: decode_jpegs(f[f"observation/{v}/rgb"][()]) for k, v in CAMS.items()}
        T = L.shape[0]
        pl, Rl = world_to_root(L)
        pr, Rrr = world_to_root(Rr)
        rpy_l, rpy_r = matrix_to_rpy(Rl), matrix_to_rpy(Rrr)
        pose = np.concatenate([pl, rpy_l, pr, rpy_r], 1).astype(np.float32)
        # round trip through the adapter's own reader math, at the stored float32 precision
        p32 = pose.astype(np.float64)
        for (p, R), sl in (((pl, Rl), slice(0, 6)), ((pr, Rrr), slice(6, 12))):
            max_pos_err = max(max_pos_err, float(np.abs(p32[:, sl][:, :3] - p).max()))
            max_rot_err = max(max_rot_err, float(rot_err(rpy_to_matrix(p32[:, sl][:, 3:6]), R).max()))
        grip = np.stack([gl, gr], 1).astype(np.float32)
        act = np.concatenate([jv[1:], jv[-1:]], 0)
        instr = json.loads((src / "instructions" / f"episode{e}.json").read_text())
        text = random.Random(f"{task}/{e}").choice(instr["seen"])
        for t in range(T):
            frame = {k: imgs[k][t] for k in CAMS}
            frame.update({"eef_sim_pose_state": pose[t], "gripper_open_scale_state": grip[t],
                          "observation.state": jv[t], "action": act[t], "task": text})
            ds.add_frame(frame)
        # parallel_encoding runs lerobot's per-camera encode (_encode_video_worker, the same call as the serial path)
        # in a process pool: only outside our own pool, whose workers are daemonic (no nested process pool)
        ds.save_episode(parallel_encoding=parallel_encoding)
        meta["episodes"][str(e)] = {"hdf5": str(src / "data" / f"episode{e}.hdf5"), "seed": seeds[e], "length": T,
                                    "instruction": text}
    ds.finalize()
    meta["rpy_roundtrip_max_pos_m"] = max_pos_err
    meta["rpy_roundtrip_max_rot_rad"] = max_rot_err
    (out / "robotwin_episodes.json").write_text(json.dumps(meta, indent=1))
    return {"task": task, "episodes": len(eps), "seconds": round(time.time() - t0, 1),
            "rpy_max_pos_m": max_pos_err, "rpy_max_rot_rad": max_rot_err}


def _run(args_tuple):
    task, src, out, ow, variant, par, threads = args_tuple
    try:
        return convert_task(task, src, out, ow, variant, par, threads)
    except Exception as e:  # noqa: BLE001
        return {"task": task, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--variant", default=VARIANT, choices=VARIANTS)
    ap.add_argument("--summary", default=None, help="default <out>/<variant>/_convert_summary.json")
    # Speed knobs that do not change the written data: the three cameras' encodes of an episode run in parallel, and the frame PNGs are written by threads.
    ap.add_argument("--parallel-encoding", action="store_true", help="needs --workers 1 (tasks then run in-process)")
    ap.add_argument("--image-threads", type=int, default=0, help="lerobot image_writer_threads (0 = synchronous)")
    a = ap.parse_args()
    if a.parallel_encoding and a.workers != 1:
        ap.error("--parallel-encoding needs --workers 1 (pool workers are daemonic: no nested process pool)")
    tasks = a.tasks or sorted(p.name for p in Path(a.src).iterdir() if (p / a.variant / "data").is_dir())
    print(f"{len(tasks)} tasks -> {a.out}", flush=True)
    jobs = [(t, a.src, a.out, a.overwrite, a.variant, a.parallel_encoding, a.image_threads) for t in tasks]
    res = []

    def report(r: dict) -> None:
        print(json.dumps({k: v for k, v in r.items() if k != "tb"}), flush=True)
        if "error" in r:
            print(r["tb"], file=sys.stderr, flush=True)
        res.append(r)

    if a.workers == 1:
        for j in jobs:
            report(_run(j))
    else:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for r in pool.imap_unordered(_run, jobs):
                report(r)
    Path(a.out, a.variant).mkdir(parents=True, exist_ok=True)
    Path(a.summary or Path(a.out, a.variant, "_convert_summary.json")).write_text(json.dumps(res, indent=1))
    bad = [r for r in res if "error" in r]
    print(f"done: {len(res) - len(bad)} ok, {len(bad)} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
