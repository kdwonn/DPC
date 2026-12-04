#!/usr/bin/env python
"""RoboTwin 2.0 closed-loop client of the DPC u80 chunk-goal server (runs in the RoboTwin environment, not in this repo's).

Server: eval/robotwin/serve.sh. Launcher for all tasks: eval/robotwin/eval.sh.

Command path: one u80 row per ``TASK_ENV.take_action(row, action_type="ee")``, 16-D ``[L xyz, L quat wxyz, L grip,
R xyz, R quat wxyz, R grip]`` in the SAPIEN world frame. RoboTwin plans each row with cuRobo (per arm, from the measured
joints) and executes it to the goal; the episode's step budget counts these calls (``task_config/_eval_step_limit.yml``).

Frames (aloha-agilex): the u80 ``robotwin`` source lives in the robot ROOT (footprint) frame,
``p_r = R_rootᵀ (p_w − t_root)``, ``R_r = R_rootᵀ R_w`` with ``t_root = (0, −0.65, 0)``, ``R_root = Rz(90°)``
(convert_hdf5_to_lerobot.py does the same to the demos). The anchor of a plan is the MEASURED ``endpose`` of the
observation the plan is made from (left = arm A, right = arm B); the server returns root-frame goals
``g = p0 + A_k``, ``G = R_k R0``; this harness maps them back to world (``p_w = t_root + R_root g``,
``R_w = R_root G``) and to w-first quaternions (RoboTwin's convention). Gripper
command = the u80 aperture in [0, 1] (1 = open, RoboTwin's convention).

Loop (as script/eval_policy.py of RoboTwin): ``get_obs`` before every row, so that the episode video, written once per
take_action from the latest observation, shows every row; one plan every ``chunk_len`` rows.

Protocol: seeds from 100000 * (1 + seed); the scripted expert must solve a seed before it counts (``setup_demo`` +
``play_once``); one ``unseen`` instruction per episode from generate_episode_descriptions; up to --episodes episodes.

Writes ``<out>/results.json`` (per episode: seed, success, take_action count, plan count, timing), RoboTwin's own
``_result.txt`` line and videos ``<out>/videos/episode<i>.mp4`` (head camera, 10 fps) of every RT_VIDEO_EVERY-th episode
(environment, default 10). RT_FRAMES=1 also writes the measured poses and every 8th row's camera frames to
``<out>/frames/`` (about 22 MB per episode). ``<out>/partial.jsonl`` holds one record per finished episode, and a
restarted job continues after the last one.

    export ROBOTWIN_DIR=<RoboTwin checkout>       # https://github.com/RoboTwin-Platform/RoboTwin
    <RoboTwin python> <this repo>/eval/robotwin/run_robotwin.py --task adjust_bottle --task-config demo_clean \\
        --episodes 100 --port 5570 --out <dir>
"""

from __future__ import annotations

import argparse
import io
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch  # noqa: F401 — CUDA (and cuRobo) must initialise before SAPIEN

if not os.environ.get("ROBOTWIN_DIR"):
    sys.exit("set ROBOTWIN_DIR to the RoboTwin checkout")
RT = Path(os.environ["ROBOTWIN_DIR"]).resolve()
CALLER_CWD = Path.cwd()                      # --out is relative to it
sys.path[:0] = [str(RT), str(RT / "policy"), str(RT / "description" / "utils")]
os.chdir(RT)

import msgpack  # noqa: E402
import transforms3d as t3d  # noqa: E402
import yaml  # noqa: E402
import zmq  # noqa: E402

T_ROOT = np.array([0.0, -0.65, 0.0])
_q = np.array([0.707, 0.0, 0.0, 0.707])
R_ROOT = t3d.quaternions.quat2mat(_q / np.linalg.norm(_q))          # Rz(90°) exactly


# ----------------------------------------------------------------------------- wire
def _enc(o):
    if isinstance(o, np.ndarray):
        b = io.BytesIO()
        np.save(b, o, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": b.getvalue()}
    if isinstance(o, np.generic):
        return o.item()
    return o


def _dec(o):
    if isinstance(o, dict) and "__ndarray_class__" in o:
        return np.load(io.BytesIO(o["as_npy"]), allow_pickle=False)
    return o


class GoalClient:
    def __init__(self, port: int, host: str = "127.0.0.1", timeout_s: float = 900.0):
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(f"tcp://{host}:{port}")

    def call(self, endpoint, data=None):
        self.sock.send(msgpack.packb({"endpoint": endpoint, "data": data or {}}, default=_enc))
        rep = msgpack.unpackb(self.sock.recv(), object_hook=_dec)
        if isinstance(rep, dict) and "error" in rep:
            raise RuntimeError(f"goal server error: {rep['error']}")
        return rep

    def close(self):
        self.sock.close(linger=0)
        self.ctx.term()


# ----------------------------------------------------------------------------- frames
def world_to_root(ep7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ep7 = np.asarray(ep7, np.float64)
    return R_ROOT.T @ (ep7[:3] - T_ROOT), R_ROOT.T @ t3d.quaternions.quat2mat(ep7[3:7])


def root_to_world_quat(g: np.ndarray, G: np.ndarray) -> np.ndarray:
    """root-frame goal -> world [x, y, z, qw, qx, qy, qz] (transforms3d mat2quat = w first)."""
    p = T_ROOT + R_ROOT @ np.asarray(g, np.float64)
    q = t3d.quaternions.mat2quat(R_ROOT @ np.asarray(G, np.float64))
    return np.concatenate([p, q])


def obs_arms(obs: dict) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """observation -> ([(p_root, R_root) left, right], compact state row [20] of the robotwin source)."""
    ep = obs["endpose"]
    arms, row = [], np.zeros(20, np.float32)
    for k, side in enumerate(("left", "right")):
        p, R = world_to_root(np.asarray(ep[f"{side}_endpose"]))
        arms.append((p, R))
        o = 10 * k
        row[o:o + 3] = p
        row[o + 3:o + 9] = np.concatenate([R[:, 0], R[:, 1]])
        row[o + 9] = float(ep[f"{side}_gripper"])
    return arms, row


CAM_ROLES = {"primary": "head_camera", "wrist": "left_camera", "aux": "right_camera"}


class U80Policy:
    """Plans every chunk_len rows from the latest observation; one 'ee' row per call."""

    def __init__(self, client: GoalClient, key: str, source_name: str):
        self.client = client
        self.source_name = source_name           # robotwin.<task>: this task's own spec (its mask) decodes
        self.meta = client.call("get_metadata")
        if not str(self.meta.get("source", "")).startswith("robotwin."):
            raise ValueError(f"server source {self.meta.get('source')!r}: this harness drives a robotwin.* source")
        if self.meta.get("n_arms") != 2:
            raise ValueError(f"server source {self.meta.get('source')!r}: {self.meta.get('n_arms')} arm(s), want 2")
        self.L = int(self.meta["chunk_len"])
        self.key = key
        self.reset()

    def reset(self):
        self.plan, self.k, self.n_plan, self.plan_s = None, 0, 0, []

    def act(self, obs: dict, instruction: str) -> np.ndarray:
        grip_now = (float(obs["endpose"]["left_gripper"]), float(obs["endpose"]["right_gripper"]))
        if self.plan is None or self.k >= self.L:
            arms, row = obs_arms(obs)
            frames = {r: np.asarray(obs["observation"][c]["rgb"])[None] for r, c in CAM_ROLES.items() if r in self.meta["cameras"]}
            req = {"frames": frames, "proprio_state": row[None],
                   "anchors": [[a[0][None], a[1][None]] for a in arms], "lang": [instruction],
                   "keys": [self.key], "plan_index": [self.n_plan], "source": self.source_name}
            t0 = time.perf_counter()
            rep = self.client.call("plan", req)
            self.plan_s.append(time.perf_counter() - t0)
            self.plan = rep
            self.k = 0
            self.n_plan += 1
        g, G, ap = self.plan["g"][0], self.plan["G"][0], self.plan["aperture"][0]
        k = self.k
        self.k += 1
        out = []
        for arm in range(2):
            out.append(root_to_world_quat(g[arm, k], G[arm, k]))
            a = ap[k, arm]
            # a masked gripper slot (the arm's gripper never moves in this task's data): hold the current value
            out.append(np.array([grip_now[arm] if not np.isfinite(a) else float(np.clip(a, 0.0, 1.0))]))
        return np.concatenate(out)                                      # 16-D 'ee' row


# ----------------------------------------------------------------------------- env
def load_args(task: str, task_config: str) -> dict:
    from envs import CONFIGS_PATH

    with open(RT / "task_config" / f"{task_config}.yml") as f:
        args = yaml.safe_load(f)
    args["task_name"], args["task_config"], args["ckpt_setting"] = task, task_config, "dpc_u80"
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml")) as f:
        emb = yaml.safe_load(f)
    with open(os.path.join(CONFIGS_PATH, "_camera_config.yml")) as f:
        cams = yaml.safe_load(f)
    et = args["embodiment"]
    assert len(et) == 1, et
    rf = emb[et[0]]["file_path"]
    args["left_robot_file"] = args["right_robot_file"] = rf
    args["dual_arm_embodied"] = True
    with open(os.path.join(rf, "config.yml")) as f:
        ec = yaml.safe_load(f)
    args["left_embodiment_config"] = args["right_embodiment_config"] = ec
    hc = args["camera"]["head_camera_type"]
    args["head_camera_h"], args["head_camera_w"] = cams[hc]["h"], cams[hc]["w"]
    args["eval_mode"] = True
    args["render_freq"] = 0
    return args


def make_env(task: str):
    import importlib

    return getattr(importlib.import_module(f"envs.{task}"), task)()


def open_video(env, path: Path, hw: tuple[int, int]):
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                           "-video_size", f"{hw[1]}x{hw[0]}", "-framerate", "10", "-i", "-", "-pix_fmt", "yuv420p",
                           "-vcodec", "libx264", "-crf", "23", str(path)], stdin=subprocess.PIPE)
    env._set_eval_video_ffmpeg(ff)


def run_episode(env, args, seed, ep_num, policy, instruction, video_path, frames_dir, max_rows=None):
    """One episode; returns a record."""
    args = dict(args)
    args["eval_video_save_dir"] = Path(video_path).parent   # take_action writes frames
    tm = {"setup_s": 0.0, "get_obs_s": 0.0, "policy_s": 0.0, "take_action_s": 0.0}   # wall time per phase
    t_setup = time.perf_counter()
    env.setup_demo(now_ep_num=ep_num, seed=seed, is_test=True, **args)
    env.set_instruction(instruction=instruction)
    open_video(env, video_path, (args["head_camera_h"], args["head_camera_w"]))
    policy.reset()
    tm["setup_s"] = time.perf_counter() - t_setup
    rec = {"seed": int(seed), "instruction": instruction, "rows": 0}
    poses, frames = [], []
    t0 = time.time()
    limit = env.step_lim if max_rows is None else min(env.step_lim, max_rows)
    n = 0
    while env.take_action_cnt < limit:
        t1 = time.perf_counter()
        obs = env.get_obs()
        tm["get_obs_s"] += time.perf_counter() - t1
        if n == 0 or n % 8 == 0:
            frames.append({"row": n, **{c: np.asarray(obs["observation"][c]["rgb"]) for c in ("head_camera", "left_camera", "right_camera")}})
        poses.append(np.concatenate([obs["endpose"]["left_endpose"], obs["endpose"]["right_endpose"],
                                     [obs["endpose"]["left_gripper"], obs["endpose"]["right_gripper"]]]))
        t1 = time.perf_counter()
        row = policy.act(obs, instruction)
        tm["policy_s"] += time.perf_counter() - t1
        t1 = time.perf_counter()
        env.take_action(row, action_type="ee")
        tm["take_action_s"] += time.perf_counter() - t1
        n += 1
        if env.eval_success:
            break
    obs = env.get_obs()
    poses.append(np.concatenate([obs["endpose"]["left_endpose"], obs["endpose"]["right_endpose"],
                                 [obs["endpose"]["left_gripper"], obs["endpose"]["right_gripper"]]]))
    frames.append({"row": n, **{c: np.asarray(obs["observation"][c]["rgb"]) for c in ("head_camera", "left_camera", "right_camera")}})
    rec.update({"success": bool(env.eval_success), "take_action_cnt": int(env.take_action_cnt), "rows": n,
                "step_lim": int(env.step_lim), "seconds": round(time.time() - t0, 1),
                "timing": {k: round(v, 2) for k, v in tm.items()}})
    rec["plans"] = policy.n_plan
    rec["plan_s_mean"] = float(np.mean(policy.plan_s)) if policy.plan_s else None
    poses = np.asarray(poses)
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(frames_dir / f"seed{seed}.npz", poses=poses,
                            **{f"{c}_{f['row']:04d}": f[c] for f in frames for c in ("head_camera", "left_camera", "right_camera")})
    env._del_eval_video_ffmpeg()
    env.close_env(clear_cache=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--task-config", default="demo_clean", help="demo_clean (Easy) | demo_randomized (Hard)")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=5570)
    ap.add_argument("--instruction-type", default="unseen")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = CALLER_CWD / a.out
    (out / "videos").mkdir(parents=True, exist_ok=True)
    args = load_args(a.task, a.task_config)
    env = make_env(a.task)
    from generate_episode_instructions import generate_episode_descriptions

    results = []
    # resume: <out>/partial.jsonl holds one record per counted episode, appended as each one ends; a restart continues at
    # the next seed after the last counted one, exactly where an uninterrupted run would be
    part = out / "partial.jsonl"
    if part.exists():
        results = [json.loads(x) for x in part.read_text().splitlines() if x.strip()]
        results = sorted(results, key=lambda r: r["episode"])
        assert [r["episode"] for r in results] == list(range(len(results))), "partial.jsonl episodes not contiguous"
        print(f"resume: {len(results)} episodes from {part}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # timeout -> finally still writes results.json
    client = GoalClient(a.port)
    meta = client.call("get_metadata")
    try:
        seed = 100000 * (1 + a.seed)
        ep_num = 0
        if results:
            seed, ep_num = int(results[-1]["seed"]) + 1, len(results)
        t_exp, n_tried = time.perf_counter(), 0    # expert-check wall time and seeds tried before this episode
        while ep_num < a.episodes:
            n_tried += 1
            try:                                   # the protocol's expert check
                env.setup_demo(now_ep_num=ep_num, seed=seed, is_test=True, **args)
                info = env.play_once()
                ok = env.plan_success and env.check_success()
                env.close_env()
            except Exception as e:  # noqa: BLE001 — unstable / failed seeds are skipped by the protocol
                env.close_env()
                print(f"seed {seed}: expert setup failed ({type(e).__name__}); skipped", flush=True)
                seed += 1
                continue
            if not ok:
                seed += 1
                continue
            desc = generate_episode_descriptions(a.task, [info["info"]], 100)
            instr = str(np.random.choice(desc[0][a.instruction_type]))
            pol = U80Policy(client, f"{a.task}_seed{seed}", source_name=f"robotwin.{a.task}")
            expert_s = time.perf_counter() - t_exp
            # every episode records its video; the unkept ones are deleted after the episode
            vid_every = int(os.environ.get("RT_VIDEO_EVERY", "10"))
            vid = out / "videos" / f"episode{ep_num}.mp4"
            rec = run_episode(env, args, seed, ep_num, pol, instr, vid,
                              out / "frames" if os.environ.get("RT_FRAMES") == "1" else None, max_rows=a.max_rows)
            if ep_num % vid_every:
                vid.unlink(missing_ok=True)
            rec["episode"] = ep_num
            rec["timing"].update({"expert_check_s": round(expert_s, 2), "expert_seeds_tried": n_tried})
            t_exp, n_tried = time.perf_counter(), 0
            results.append(rec)
            with open(part, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            print(json.dumps(rec), flush=True)
            ep_num += 1
            seed += 1
    except Exception:
        traceback.print_exc()
        raise
    finally:
        client.close()
        suc = sum(r["success"] for r in results)
        summary = {"task": a.task, "task_config": a.task_config, "episodes": len(results), "successes": int(suc),
                   "server": {k: v for k, v in meta.items() if k != "action_mask80"}, "results": results}
        (out / "results.json").write_text(json.dumps(summary, indent=1, default=str))
        with open(out / "_result.txt", "w") as f:
            f.write(f"Task: {a.task}\nConfig: {a.task_config}\n"
                    f"Instruction Type: {a.instruction_type}\n\n{suc / max(len(results), 1)}\n")
        print(f"SUMMARY {a.task} {a.task_config}: {suc}/{len(results)}", flush=True)


if __name__ == "__main__":
    main()
