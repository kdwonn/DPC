"""Benchmark a trained DPC checkpoint in the RoboCasa simulator.

Receding-horizon (RH) control: from the current sim observation, sample the
model's autoregressive action rollout but keep only the first ``--rh`` action
chunks (RH < the T-1 chunks the model was trained on), execute those
``rh * action_chunk_size`` env actions open-loop, re-observe, and re-plan.
Success rate is measured with the official RoboCasa365 convention: sparse
``env._check_success()`` polled every env step, an episode counts as success
if it fires at ANY step within the per-task horizon from the dataset registry
(``get_task_horizon``; e.g. OpenFridge = 900 steps @ 20 Hz).

``--n-envs`` sim episodes run in parallel, one Kitchen env per worker process
(own MuJoCo instance + EGL context); their observations are batched into a
single ``sample()`` call per replan round. This is valid because every env
consumes exactly rh*K steps per plan, so active envs stay in lockstep, and
any per-env state (the ``--context-blocks`` rolling history) is keyed by
worker id inside DPCPolicy and reset at episode boundaries; scene resets
and video writes happen asynchronously so they don't stall the batch. The
model batch is padded to a constant n_envs so torch.compile sees one shape.
Per-episode scenes depend only on the episode seed (seed+ep), not on worker
assignment or n_envs — results are scene-reproducible across both modes.

Model loading + planning live in ``serving.dpc_policy.DPCPolicy`` (shared
with the RoboLab policy server): the model is rebuilt from the run dir's
``.hydra/config.yaml`` (NOT the base configs — num_frames / use_fa4 / encoder
differ per run) and the checkpoint's ``model.safetensors`` is loaded strict.
Match with training:
  * observations: env camera obs ``<cam>_image`` flipped upright ([::-1]),
    raw uint8 256x256 frames; ``--serve-resize`` picks the resize, the encoder
    applies /255 and the ImageNet norm;
  * ``--context-blocks`` (default 0 = auto: H = T - rh; memoryless for a run
    with frames_per_block > 1): the last H-1 observed frames + executed chunks
    are pinned as clean context (teacher-forcing layout), collected at replan
    boundaries so their spacing equals the training frame stride (requires
    ``--rh 1``; rh > 1 falls back to memoryless). ``--context-blocks 1``:
    memoryless z_0-only conditioning;
  * sampled actions are raw (normalization: none) LeRobot-ordered 12-D vectors;
    they are reordered to env/HDF5 ordering via ``lerobot_to_env_action`` and
    clipped to the env's [-1, 1] action bounds before ``env.step``;
  * language (``model.lang_cond=adaln`` or ``xattn``): the episode instruction from
    ``env.get_ep_meta()["lang"]`` is embedded per plan by
    ``serving.lang_embed.LangEmbedder`` — the training caches first
    (``--lang-cache-dir``, default ``$LANG_CACHE_DIR``; the run's
    ``data.lang_cache_dir`` is saved unresolved; ``xattn`` reads the caches'
    per-token states, so they must carry ``tokens.npy``), the same frozen
    T5 / umT5 encoder live for a miss (``--lang auto``; ``--lang cache``
    raises on a miss).
    ``--lang none`` evaluates the learned null instruction on purpose and
    tags the output dir ``_nolang``. results.json carries the per-episode
    provenance (``lang_source``: cache / live / empty) and the hit counts.
  * a u80 ``data.action_frame=chunk`` run is served memoryless only
    (``--context-blocks 1``, the auto pick at frames_per_block > 1) and needs
    ``--chunk-source`` (the RoboCasa spec whose chunk stats decode its actions,
    e.g. ``robocasa365_atomic``; ``--chunk-stats-dir`` where the run's
    ``data.stats_dir`` does not exist). Its arm actions are GOALS relative to
    the pose of the observation the plan was made from. ``--chunk-decode live``
    (the default for such a run): DPCPolicy.plan_chunk_goals
    hands each worker the plan's goal rows (A_k, R_k, the step-decoded non-arm
    columns, the anchor state) and the worker converts row k into the
    controller delta right before every env.step from the eef pose it has just
    measured (``robot0_base_to_eef_pos`` / ``_quat``, the dataset's state
    columns): arm-mode rows on the live pose, base-mode rows on the goal the
    controller holds, clip ±1 (``serving.chunk_live.LiveGoalExecutor``). Same
    rh*K rows per plan, no replanning; results.json logs the mean |commanded
    arm δ| per episode (``arm_cmd``). ``--chunk-decode open_loop``: the
    plan-time inverse as 12-D rows, whose arm command is too small (out dir
    tagged ``_chunkol``): smoke tests only. Chunk flags on a step run raise.

Outputs under ``--out`` (default ``<run-dir>/benchmark/<name>/``):
  * ``results.json``      — per-episode records + aggregate success rate
                            (rewritten after every episode; safe to interrupt).
  * ``ep###_success.mp4`` / ``ep###_fail.mp4`` — per-episode rollout videos
    (robot0_agentview_center 512x768, official robocasa video convention).

Usage (from an environment with ``robocasa`` and its assets installed):
    uv run python eval/robocasa/robocasa_benchmark.py \
        --run-dir $CKPT_DIR/<run> --task OpenFridge --rh 2 --context-blocks 1 --num-steps 10 --bf16 \
        --chunk-source robocasa365_atomic --chunk-stats-dir $OXE_STATS --obs-codec lerobot:30 \
        --lang-cache-dir $LANG_CACHE_DIR --n-episodes 50 --n-envs 4 --gpu 0
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from pathlib import Path


def _setup_headless_gl(gpu: int) -> None:
    # Must run before mujoco/robosuite/torch imports (parent and workers).
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    # ``--gpu`` indexes into the *visible* set, but robosuite asserts that
    # MUJOCO_EGL_DEVICE_ID is one of the *physical* ids listed in
    # CUDA_VISIBLE_DEVICES (binding_utils.py:33). When the caller already
    # exported CUDA_VISIBLE_DEVICES (per-run GPU pinning, e.g. six concurrent
    # runs each on their own device), setdefault keeps their physical id while
    # str(gpu) would be the visible index — the two disagree and every
    # non-zero-GPU run dies at import. Translate instead: physical id = the
    # gpu-th entry of the caller's visible list.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [d.strip() for d in visible.split(",") if d.strip()]
        egl_id = ids[gpu] if gpu < len(ids) else ids[0]
    else:
        egl_id = str(gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = egl_id
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", egl_id)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True,
                    help="Hydra run dir with .hydra/config.yaml + checkpoint-*/")
    ap.add_argument("--checkpoint", default=None,
                    help="explicit checkpoint-<step> dir (default: latest complete)")
    ap.add_argument("--policy", choices=["dpc"], default="dpc",
                    help="policy adapter (only dpc: rebuilds a DPC checkpoint)")
    ap.add_argument("--task", default=None,
                    help="robocasa env class (default: cfg.data.task_filter[0])")
    ap.add_argument("--rh", type=int, default=1,
                    help="receding horizon in model action chunks, 1..T-1")
    ap.add_argument("--n-episodes", type=int, default=50,
                    help="rollouts (official RoboCasa365 protocol: 50)")
    ap.add_argument("--n-envs", type=int, default=4,
                    help="parallel sim workers; obs batched into one sample() call")
    ap.add_argument("--context-blocks", type=int, default=0,
                    help="observed context blocks H conditioning each plan. "
                         "0 = auto (T - rh; 1 when --rh > 1 or the run has "
                         "frames_per_block > 1); 1 = memoryless z_0-only; "
                         ">1 pins the last H-1 observed frames + executed "
                         "chunks as clean context (requires --rh 1)")
    ap.add_argument("--num-steps", type=int, default=16,
                    help="Euler steps per block (trainer eval uses 16)")
    ap.add_argument("--exec-steps", type=int, default=0,
                    help="execute only the first N env actions of each rh*K plan, then "
                         "replan (0 = all rh*K). Keeps the sampled unit a full chunk "
                         "while shortening the open-loop horizon (e.g. --rh 2 at C=2, "
                         "K=16 with --exec-steps 4 replans every 4 steps)")
    ap.add_argument("--pooled-history", choices=["warmup", "pad"], default=None,
                    help="history for a temporally pooled, chunked run (DPCPolicy "
                         "pooled_history; needs --context-blocks 1+c*C): the worker returns "
                         "frames every K/g env steps and each plan reads the last "
                         "(H-1)*K steps. warmup = memoryless until that much history "
                         "exists; pad = repeat frame 0 / hold-still actions before step 0")
    ap.add_argument("--chunk-source", default=None,
                    help="(u80 data.action_frame=chunk runs only, required there) the RoboCasa spec whose "
                         "chunk stats decode the arm actions, e.g. robocasa365_atomic for the atomic tasks "
                         "(DPCPolicy chunk_source; memoryless --context-blocks 1 only)")
    ap.add_argument("--chunk-stats-dir", default=None,
                    help="(with --chunk-source) a stats dir holding u80/chunk/<group>.json, where the run's "
                         "data.stats_dir does not exist on this machine")
    ap.add_argument("--chunk-decode", choices=["live", "open_loop"], default=None,
                    help="(chunk runs only) live (default for a chunk run): the sim worker converts each goal row "
                         "from the eef pose measured right before every env step; open_loop: the plan-time inverse, "
                         "whose arm command is too small: smoke tests only, never closed-loop numbers; out dir "
                         "tagged _chunkol")
    ap.add_argument("--serve-resize", choices=["auto", "loader", "encoder"], default="auto",
                    help="where the camera frames are resized to the encoder input (DPCPolicy "
                         "serve_resize). auto (default): loader "
                         "for a data.lerobot_mixture run with data.image_size (its loader's resize_frames, uint8 "
                         "antialiased bilinear, applied to the frames after --obs-codec, before the encoder), "
                         "else encoder; encoder: the encoder's own bilinear resize without antialias "
                         "(out dir tagged _encresize on a mixture run)")
    ap.add_argument("--no-pin-masked-actions", action="store_true",
                    help="(80-D OpenWAM-decode checkpoints) do NOT pin the unused action dims "
                         "to their forward-process path tau*eps0 during sampling (DPCPolicy "
                         "pin_masked_actions=False; out dir tagged _nopin)")
    ap.add_argument("--max-env-steps", type=int, default=0,
                    help="episode cap; 0 = official get_task_horizon(task)")
    ap.add_argument("--split", default="pretrain",
                    choices=["pretrain", "target", "all", "none"],
                    help="scene/object split (pretrain = training distribution)")
    ap.add_argument("--seed", type=int, default=0,
                    help="episode e reseeds env.rng with seed+e before reset")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--obs-codec", default=None, metavar="CODEC:CRF",
                    help="lossy round trip of every policy camera frame inside the sim "
                         "worker (x264:23 | svtav1:30 | lerobot:30): the RoboCasa365 videos are "
                         "svt-av1 g2 crf30 (lerobot:30 matches them), the sim renders are clean")
    ap.add_argument("--dump-plans", action="store_true",
                    help="write <out>/plans_epNNN.npz per episode: every commanded "
                         "env-order chunk [n_plans, rh*K, 12], the obs frames at the "
                         "first plan (obs0_<cam>, uint8 HWC) and the instruction")
    ap.add_argument("--video-every", type=int, default=1,
                    help="record every Nth episode (0 = no videos)")
    ap.add_argument("--video-res", type=int, nargs=2, default=(512, 768),
                    metavar=("H", "W"))
    ap.add_argument("--video-camera", default="robot0_agentview_center")
    ap.add_argument("--ema", action="store_true",
                    help="fold EMA weights (custom_checkpoint_0.pkl) into the model")
    ap.add_argument("--bf16", action="store_true",
                    help="sample under bf16 autocast (training used bf16; fp32 default)")
    ap.add_argument("--weights-bf16", action="store_true",
                    help="cast the model parameters to bf16 after the strict load (halves "
                         "resident weights, for large models on small GPUs). "
                         "Implies --bf16.")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the per-block decode (DPCPolicy "
                         "compile_step). NOT bit-identical to eager; "
                         "never mix on/off within one comparison.")
    ap.add_argument("--arm-only", action="store_true",
                    help="zero base_motion and pin control_mode=-1 (arm mode)")
    ap.add_argument("--binarize-gripper", action="store_true",
                    help="threshold the gripper dim to ±1 before env.step "
                         "(decisive open/close); raw gripper stats are logged either way")
    ap.add_argument("--success-rule", choices=["any_step", "chunk_end", "both"],
                    default="any_step",
                    help="any_step (default): success if "
                         "env._check_success() fires at any env step, episode ends "
                         "there. chunk_end: success is read "
                         "only at the last step of each executed chunk and at the "
                         "horizon step, latched. both: roll out under chunk_end "
                         "termination and record both (primary 'success' = any_step, "
                         "'success_chunk_end' = the other rule), same rollouts")
    ap.add_argument("--reset-tries", type=int, default=10)
    ap.add_argument("--lang", choices=["auto", "cache", "none"], default="auto",
                    help="language-conditioned checkpoints: auto = cache lookup + live T5 "
                         "fallback on a miss; cache = cache only (a miss aborts); none = "
                         "run the learned null instruction (unconditional; out dir tagged "
                         "_nolang). Ignored by lang_cond=none checkpoints")
    ap.add_argument("--lang-cache-dir", default=None,
                    help="language cache root (default: the run's data.lang_cache_dir, "
                         "then $LANG_CACHE_DIR)")
    ap.add_argument("--lang-encoder", default=None,
                    help="HF text encoder id (default: the run's data.lang_encoder)")
    ap.add_argument("--lang-live-dtype", choices=["fp32", "bf16"], default="fp32",
                    help="compute dtype of the live encoder fallback (fp32 = the cache's "
                         "convention, ~19 GB for T5-XXL)")
    ap.add_argument("--sample-kwarg", action="append", default=[], metavar="KEY=VAL",
                    help="extra DPCModel.sample() kwarg (yaml-parsed value), e.g. "
                         "tau_grid=shifted_uniform tau_grid_a=shifted_uniform tau_shift_alpha_a=5.0")
    ap.add_argument("--model-override", action="append", default=[], metavar="KEY=VAL",
                    help="OmegaConf dotlist override applied to the run's model config "
                         "before instantiate (repeatable). For machine-specific paths only, "
                         "e.g. encoder.backbone_weights=<DINOv3 .pth>")
    return ap.parse_args()


def _json_int(x) -> int | None:
    # layout_id/style_id come back as numpy int64 — not JSON serializable.
    return None if x is None else int(x)


U80_SLOTS = ("primary", "wrist", "aux")


def env_camera_names(cams: list[str], chunk_source: str | None = None) -> list[str]:
    """The robosuite camera behind each of the policy's cameras, in order.

    A RoboCasa-trained run (``data.lerobot_robocasa``) names its cameras after the env's
    ``robot0_agentview_left`` ...): identity. A u80 mixture run (``data.lerobot_mixture``)
    names them by slot (``primary`` / ``wrist`` /
    ``aux``), and its loader read slot s from the u80 source's ``cams[s]`` video key
    (``data/u80_space.py``, ``camera_map``): primary = robot0_agentview_left, wrist =
    robot0_eye_in_hand, aux = robot0_agentview_right, the same for every robocasa365 source.
    Handing slot names to ``create_env`` fails every reset ("No camera with name primary")."""
    slots = [c in U80_SLOTS for c in cams]
    if not any(slots):
        return list(cams)
    if not all(slots):
        raise ValueError(f"cameras {cams} mix u80 slot names {U80_SLOTS} with env camera names")
    from data.u80_space import U80_SOURCES, _I
    maps = {n: dict(s.cams) for n, s in U80_SOURCES.items() if n.startswith("robocasa365")}
    src = chunk_source or "robocasa365_atomic"
    if src not in maps:
        raise ValueError(f"no robocasa365 u80 source {src!r}; known: {sorted(maps)}")
    if any(m != maps[src] for m in maps.values()):
        raise ValueError(f"the robocasa365 u80 sources disagree on their camera map: {maps}")
    out = []
    for c in cams:
        key = maps[src].get(c)
        if not key or not key.startswith(_I):
            raise ValueError(f"slot {c!r}: u80 source {src!r} has no env camera ({maps[src]})")
        out.append(key[len(_I):])
    return out


# --------------------------------------------------------------------------- #
# Worker process: owns one Kitchen env (own MuJoCo + EGL context). Replies in
# strict command order: reset->'ready', chunk->'stepped', finish->'finished'.
# Heavy imports live inside so the spawn re-import of this module stays cheap.
# --------------------------------------------------------------------------- #
def _make_obs_codec(spec: str | None):
    """``"x264:23"`` -> f(HWC uint8) -> HWC uint8 after a one-frame (I-frame)
    yuv420p encode/decode through PyAV; None -> identity."""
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

    return rt


def _live_goal_plans(g: dict, *, arm_only: bool = False, binarize_gripper: bool = False,
                     exec_steps: int = 0) -> tuple[list, list]:
    """``DPCPolicy.plan_chunk_goals``' batch -> one goal plan per env for the sim
    workers' ``("goals", plan)`` command (``serving.chunk_live.LiveGoalExecutor``), plus
    each env's raw (pre-binarize) gripper commands. The caller-side edits of
    ``plan_batched`` apply to the non-arm LeRobot columns (arm_only pins base motion 0
    and control mode -1, which the worker's goal rule then reads; binarize_gripper);
    ``exec_steps`` keeps the first N rows of every plan. The arm columns stay NaN: the
    worker decodes them from the pose it measures before each env step."""
    import numpy as np

    grip = 11   # gripper_close in the LeRobot action layout
    rows = np.asarray(g["rows12"]).astype(np.float64)               # [B, L, 12] LeRobot order
    if arm_only:
        rows[:, :, 0:4] = 0.0   # base_motion
        rows[:, :, 4] = -1.0    # control_mode: arm mode
    grip_raw = [ri[:, grip].copy() for ri in rows]
    if binarize_gripper:
        rows[:, :, grip] = np.where(rows[:, :, grip] > 0.0, 1.0, -1.0)
    n = exec_steps or rows.shape[1]
    plans = [{"A": np.asarray(g["A"][j, :n]), "R": np.asarray(g["R"][j, :n]), "rows12": rows[j, :n],
              "anchor_state": np.asarray(g["anchor_state"][j])} for j in range(rows.shape[0])]
    return plans, [gr[:n] for gr in grip_raw]


def _worker_main(conn, wid: int, wcfg: dict) -> None:
    _setup_headless_gl(wcfg["gpu"])
    try:
        import imageio.v2 as imageio
        import numpy as np
        from robocasa.utils.env_utils import create_env

        cams = wcfg["cams"]
        env_cams = wcfg.get("env_cams") or cams   # robosuite name per policy camera (env_camera_names)
        vh, vw = wcfg["video_res"]
        env = create_env(
            wcfg["task"], robots="PandaOmron", camera_names=list(env_cams),
            camera_widths=256, camera_heights=256, seed=wcfg["seed"],
            split=wcfg["split"],
        )

        # LeRobot observation.state 16-D layout (PandaOmron_modality.json):
        # base_position[0:3] + base_rotation[3:7] + end_effector_position_
        # relative[7:10] + end_effector_rotation_relative[10:14] +
        # gripper_qpos[14:16]. Env-obs source keys per the official
        # robocasa/wrappers/gym_wrapper.py. Raw units: a
        # state-conditioned model (state_dim > 0) normalizes internally via
        # its checkpoint buffers; state_dim == 0 checkpoints ignore the key.
        state_keys = (
            "robot0_base_pos", "robot0_base_quat",
            "robot0_base_to_eef_pos", "robot0_base_to_eef_quat",
            "robot0_gripper_qpos",
        )
        state_missing_warned = False

        obs_rt = _make_obs_codec(wcfg.get("obs_codec"))

        def state16(obs: dict) -> np.ndarray:
            return np.concatenate(
                [np.asarray(obs[k], dtype=np.float32).ravel() for k in state_keys]
            )

        def obs_frames(obs: dict) -> dict:
            # env obs images are bottom-up; flip upright like dataset videos.
            nonlocal state_missing_warned
            out = {c: obs_rt(np.ascontiguousarray(obs[f"{e}_image"][::-1]))
                   for c, e in zip(cams, env_cams, strict=True)}
            missing = [k for k in state_keys if k not in obs]
            if not missing:
                out["state"] = state16(obs)
            elif not state_missing_warned:
                print(f"[worker{wid}] proprio state unavailable — missing env "
                      f"obs keys {missing}", flush=True)
                state_missing_warned = True
            return out

        def video_frame():
            return env.sim.render(
                height=vh, width=vw, camera_name=wcfg["video_camera"]
            )[::-1]

        steps, record, frames = 0, False, []
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "close":
                env.close()
                return
            elif cmd == "reset":
                _, ep_seed, record = msg
                obs = None
                for t in range(wcfg["reset_tries"]):
                    try:
                        env.rng = np.random.default_rng(ep_seed)  # scene seed
                        obs = env.reset()
                        break
                    except Exception as e:  # PlacementError / SamplingError
                        print(f"[worker{wid}] reset attempt {t} failed: "
                              f"{type(e).__name__}: {e}", flush=True)
                if obs is None:
                    raise RuntimeError(
                        f"env.reset() failed {wcfg['reset_tries']} times"
                    )
                steps = 0
                cur_raw = obs   # raw env obs of the latest step (read by the live chunk decode)
                frames = [video_frame()] if record else []
                try:
                    lang = env.get_ep_meta().get("lang")
                except Exception:
                    lang = None
                conn.send(("ready", {
                    "obs": obs_frames(obs),
                    "layout_id": _json_int(getattr(env, "layout_id", None)),
                    "style_id": _json_int(getattr(env, "style_id", None)),
                    "lang": lang,
                }))
            elif cmd in ("chunk", "goals"):
                # "chunk": env-ordered 12-D actions (every decode but the live one).
                # "goals": a chunk run's goal plan (--chunk-decode live): row k becomes
                # the controller delta right before its env.step, from the eef pose measured on
                # the latest obs (serving.chunk_live.LiveGoalExecutor). Never mixed in one run.
                live = None
                if cmd == "goals":
                    if not wcfg.get("chunk_live"):
                        raise RuntimeError("a goal plan reached a worker that is not in chunk_live mode")
                    if str(Path(__file__).resolve().parents[2]) not in sys.path:
                        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
                    from serving.chunk_live import STATE16_OBS_KEYS, LiveGoalExecutor

                    if tuple(state_keys) != STATE16_OBS_KEYS:
                        raise RuntimeError(f"worker state keys {state_keys} != chunk_live's {STATE16_OBS_KEYS}")
                    _, plan = msg
                    live = LiveGoalExecutor(plan)
                    actions, n_rows, cmd_env = None, live.n_rows, []
                else:
                    if wcfg.get("chunk_live"):
                        raise RuntimeError("a chunk_live worker got 12-D actions: a live chunk run sends "
                                           "goal plans ('goals')")
                    _, actions = msg
                    n_rows = len(actions)
                success, done = False, False
                success_ce = False    # chunk-end rule (--success-rule chunk_end|both)
                rule = wcfg.get("success_rule", "any_step")
                hist = []
                stride = wcfg.get("hist_stride") or 0
                for i_act in range(n_rows):
                    if live is None:
                        act = actions[i_act]
                    else:
                        if any(k not in cur_raw for k in state_keys):
                            raise RuntimeError(f"live chunk decode: env obs lack "
                                               f"{[k for k in state_keys if k not in cur_raw]}")
                        act = live.env_action(state16(cur_raw))   # pose measured before this step
                        cmd_env.append(act)
                    obs, _reward, _done, _info = env.step(act)
                    cur_raw = obs
                    steps += 1
                    if stride and steps % stride == 0:
                        hist.append((steps, obs_frames(obs)))
                    if record:
                        frames.append(video_frame())
                    if rule == "any_step":
                        if env._check_success():   # success at any step
                            success, done = True, True
                            break
                    else:
                        ok = bool(env._check_success())
                        success = success or ok
                        # chunk-end rule: success is the value at the last step of
                        # the executed chunk, or at the horizon (truncation) step
                        if ok and (i_act == n_rows - 1 or steps >= wcfg["horizon"]):
                            success_ce, done = True, True
                            break
                    if steps >= wcfg["horizon"]:
                        done = True
                        break
                out = {"steps": steps, "success": success, "done": done,
                       "success_chunk_end": success_ce}
                if live is not None:   # what env.step received, and the arm δ before the ±1 clip
                    out["cmd_env"] = np.asarray(cmd_env, np.float32).reshape(-1, 12)
                    out["arm_unclipped"] = np.asarray(live.unclipped, np.float32).reshape(-1, 6)
                if stride:
                    out["hist"] = hist
                if not done:
                    out["obs"] = hist[-1][1] if hist and hist[-1][0] == steps else obs_frames(obs)
                conn.send(("stepped", out))
            elif cmd == "finish":
                _, video_path = msg
                if video_path and frames:
                    imageio.mimwrite(video_path, np.stack(frames),
                                     fps=20, macro_block_size=1)
                frames = []
                conn.send(("finished", {}))
    except Exception as e:
        import traceback
        conn.send(("error", f"worker {wid}: {type(e).__name__}: {e}\n"
                            f"{traceback.format_exc()}"))


def main() -> None:
    args = parse_args()
    _setup_headless_gl(args.gpu)

    import numpy as np
    from omegaconf import OmegaConf
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root

    from robocasa.utils.dataset_registry_utils import get_task_horizon
    from robosuite.environments.base import REGISTERED_ENVS

    from data.robocasa_action_layout import lerobot_to_env_action
    from serving.dpc_policy import DPCPolicy, parse_sample_kwargs, resolve_serve_resize
    from utils.checkpoint import load_run_config

    run_dir = Path(args.run_dir).resolve()

    # --context-blocks 0 -> auto: full history H = T - rh (T from the run's
    # own config — it differs per run). History needs rh == 1 (frame spacing
    # = training stride), so rh > 1 auto-resolves to memoryless.
    if args.context_blocks == 0:
        run_cfg = load_run_config(run_dir / ".hydra" / "config.yaml")
        T_ = int(run_cfg.model.num_frames)
        fpb = int(run_cfg.model.get("frames_per_block", 1) or 1)
        if fpb > 1:
            # Chunked blocks: the AR unit is a C-frame chunk. History
            # needs rh == 1 < C and the full-history H = T - 1 is off a chunk
            # boundary, so NO history protocol is chunk-aligned; the aligned
            # read is memoryless with rh a multiple of C. Never pick a
            # partial-chunk protocol silently for a long run.
            if args.rh % fpb != 0:
                raise SystemExit(
                    f"[bench] --context-blocks 0 (auto) has no chunk-aligned "
                    f"protocol for frames_per_block={fpb} with --rh {args.rh}: "
                    f"history needs rh == 1 < {fpb}, and H = T - 1 = {T_ - 1} is "
                    f"off a chunk boundary. Pass --rh {fpb} (memoryless, one full "
                    f"chunk per plan) or set --context-blocks explicitly to accept "
                    f"partial-chunk plans (sample() / DPCPolicy warn once)."
                )
            print(f"[bench] frames_per_block={fpb}: auto context resolves to "
                  f"memoryless (context_blocks=1; rh={args.rh} = {args.rh // fpb} "
                  f"full chunk(s) per plan)")
            args.context_blocks = 1
        else:
            args.context_blocks = T_ - args.rh if args.rh == 1 else 1

    # ----- policy (shared loader/planner; see serving/) ----- #
    N = max(1, min(args.n_envs, args.n_episodes))
    try:
        run_cfg = load_run_config(run_dir / ".hydra" / "config.yaml")
        lang_cond = str(OmegaConf.select(run_cfg, "model.lang_cond") or "none")
        lang = None
        if lang_cond != "none" and args.lang != "none":
            from serving.lang_embed import LangEmbedder

            lang = LangEmbedder.from_run_cfg(
                run_cfg, cache_dir=args.lang_cache_dir, model_name=args.lang_encoder,
                live="auto" if args.lang == "auto" else "never", device="cuda",
                live_dtype=args.lang_live_dtype,
            )
        policy = DPCPolicy(
            run_dir, args.checkpoint, ema=args.ema, device="cuda",
            rh=args.rh, num_steps=args.num_steps,
            bf16=args.bf16 or args.weights_bf16, weights_bf16=args.weights_bf16,
            compile_step=args.compile, pad_batch=N,
            context_blocks=args.context_blocks,
            lang=lang, unconditional=lang is None,
            model_overrides=args.model_override,
            sample_kwargs=parse_sample_kwargs(args.sample_kwarg),
            pooled_history=args.pooled_history is not None,
            pin_masked_actions=not args.no_pin_masked_actions,
            chunk_source=args.chunk_source, chunk_stats_dir=args.chunk_stats_dir,
            chunk_decode=args.chunk_decode,
            serve_resize=args.serve_resize,
        )
    except (FileNotFoundError, ValueError, NotImplementedError) as e:
        raise SystemExit(str(e)) from e
    lang_embedder = getattr(policy, "lang", None)
    lang_cond = str(getattr(policy, "lang_cond", "none") or "none")
    nolang = lang_cond != "none" and lang_embedder is None
    if lang_cond != "none":
        print(f"[bench] language: model.lang_cond={lang_cond} -> "
              + (f"{args.lang}: {lang_embedder.describe()}" if lang_embedder is not None
                 else "UNCONDITIONAL (learned null instruction; out dir tagged _nolang)"))
    cfg = policy.cfg
    step = policy.step
    print(f"[bench] run={run_dir.name} checkpoint step={step}")
    if args.ema:
        print("[bench] folded EMA weights into the model")

    # Chunk runs: "live" plans goal rows that the workers decode per env step; "open_loop" plans
    # 12-D rows as every other run does. None = not a chunk run.
    chunk_mode = getattr(policy, "chunk_decode", None)
    chunk_live = chunk_mode == "live"
    if chunk_mode is not None:
        from serving.chunk_live import ArmCmdStats
        print(f"[bench] chunk run: decode {chunk_mode}"
              + (" (worker-side, the eef pose measured before every env step)" if chunk_live else
                 " (smoke tests only)"))

    # Where the frames are resized to the encoder input (DPCPolicy serve_resize).
    serve_resize = getattr(policy, "serve_resize", None)
    if serve_resize is not None:
        print(f"[bench] serve resize: {policy.serve_resize_desc}")
    encresize = serve_resize == "encoder" and resolve_serve_resize(cfg, "auto")[0] == "loader"

    T = policy.num_frames
    K = policy.action_chunk_size
    adim = policy.action_dim
    cams = policy.cameras
    env_cams = env_camera_names(list(cams), args.chunk_source)   # u80 slot names -> robosuite cameras
    if args.exec_steps and not (0 < args.exec_steps <= args.rh * K and (getattr(policy, "context_blocks", 1) == 1 or args.pooled_history)):
        raise SystemExit(f"--exec-steps must be in (0, rh*K={args.rh * K}] and needs memoryless "
                         f"--context-blocks 1 or --pooled-history (the rolling history assumes whole chunks executed)")
    every = args.exec_steps or args.rh * K
    print(f"[bench] T={T} K={K} action_dim={adim} cameras={cams}"
          f"{f' (env cameras {env_cams})' if list(env_cams) != list(cams) else ''} rh={args.rh} "
          f"ctx={args.context_blocks} -> replan every {every} env steps, "
          f"{N} parallel envs")

    # ----- task ----- #
    task = args.task
    if task is None:
        tf = OmegaConf.select(cfg, "data.task_filter")
        if not tf:
            raise SystemExit("cfg.data.task_filter is empty — pass --task")
        task = str(tf[0])
    if task not in REGISTERED_ENVS:
        raise SystemExit(f"task {task!r} not a registered robosuite env")
    horizon = args.max_env_steps or int(get_task_horizon(task))
    print(f"[bench] task={task} horizon={horizon} split={args.split} "
          f"episodes={args.n_episodes}")

    out_dir = Path(args.out) if args.out else (
        run_dir / "benchmark"
        / f"{task}_step{step}_rh{args.rh}_ns{args.num_steps}_{args.split}_seed{args.seed}"
        f"{f'_ctx{args.context_blocks}' if args.context_blocks > 1 else ''}"
        f"{'_ema' if args.ema else ''}{'_armonly' if args.arm_only else ''}"
        f"{'_bingrip' if args.binarize_gripper else ''}{'_nolang' if nolang else ''}"
        f"{'_nopin' if args.no_pin_masked_actions else ''}"
        f"{'_chunkol' if args.chunk_decode == 'open_loop' else ''}"
        f"{'_encresize' if encresize else ''}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[bench] out={out_dir}")

    # ----- spawn sim workers ----- #
    wcfg = {
        "gpu": args.gpu,
        "task": task,
        "cams": cams,
        "env_cams": env_cams,
        "seed": args.seed,
        "split": None if args.split == "none" else args.split,
        "horizon": horizon,
        "reset_tries": args.reset_tries,
        "video_res": tuple(args.video_res),
        "video_camera": args.video_camera,
        "obs_codec": args.obs_codec,
        "exec_steps": args.exec_steps,
        "success_rule": args.success_rule,
        "hist_stride": getattr(policy, "hist_stride", 0) if args.pooled_history else 0,
        "chunk_live": chunk_live,
    }
    if args.pooled_history:
        if (args.exec_steps or args.rh * K) % policy.hist_stride:
            raise SystemExit(f"--pooled-history needs executed steps per plan to be a multiple of "
                             f"the frame stride {policy.hist_stride}")
        # hold-still pad action in the model space: zero deltas, gripper open,
        # arm mode (env order), through the loader's own conversion
        from data.robocasa_action_layout import env_to_lerobot_action
        still_env = np.zeros(12, np.float32)
        still_env[6] = -1.0    # gripper open
        still_env[11] = -1.0   # control mode: arm
        if policy.openwam_space is not None:
            pad_action = policy.openwam_space.action_lerobot12_to_unified80(env_to_lerobot_action(still_env))
        else:
            pad_action = env_to_lerobot_action(still_env)
        print(f"[bench] pooled history ({args.pooled_history}): H={policy.context_blocks} = "
              f"{policy.hist_raw_frames} raw frames every {policy.hist_stride} steps + "
              f"{policy.hist_steps} actions")
    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for wid in range(N):
        parent_conn, child_conn = ctx.Pipe()
        p = ctx.Process(target=_worker_main, args=(child_conn, wid, wcfg),
                        daemon=True)
        p.start()
        child_conn.close()
        conns.append(parent_conn)
        procs.append(p)

    # ----- batched planning ----- #
    GRIP = 11   # gripper_close slice start in the LeRobot action layout

    def plan_batched(obs_list: list, env_ids: list) -> tuple[list, list]:
        """B current obs -> per-env (rh*K, adim) env-ordered action chunks,
        plus each env's raw (pre-binarize) gripper commands for diagnostics.
        DPCPolicy pads the batch to a constant N so torch.compile sees one
        shape; env_ids (worker ids) key per-env rolling history when
        --context-blocks > 1; robocasa runs use normalization:none so a_pred
        is env-scaled already and only the LeRobot->HDF5 reorder + clip
        remain."""
        a = policy.plan_normalized(obs_list, env_ids=env_ids)     # LeRobot order
        a = a.astype(np.float64)
        if args.arm_only:
            a[:, :, 0:4] = 0.0   # base_motion
            a[:, :, 4] = -1.0    # control_mode: arm mode
        grip_raw = [ai[:, GRIP].copy() for ai in a]
        if args.binarize_gripper:
            # robosuite convention: -1 = open, +1 = close; 0 is the midpoint
            # of the [-1, 1] range.
            a[:, :, GRIP] = np.where(a[:, :, GRIP] > 0.0, 1.0, -1.0)
        if args.exec_steps:
            a = a[:, : args.exec_steps]
            grip_raw = [g[: args.exec_steps] for g in grip_raw]
        chunks = [np.clip(lerobot_to_env_action(ai), -1.0, 1.0) for ai in a]
        return chunks, grip_raw

    def plan_goals_batched(obs_list: list, env_ids: list) -> tuple[list, list]:
        """--chunk-decode live: B current obs -> per-env goal plans for the workers
        (_live_goal_plans), plus each env's raw gripper commands."""
        return _live_goal_plans(policy.plan_chunk_goals(obs_list, env_ids=env_ids),
                                arm_only=args.arm_only, binarize_gripper=args.binarize_gripper,
                                exec_steps=args.exec_steps)

    # ----- orchestration ----- #
    pending = deque(range(args.n_episodes))
    expecting: dict[int, deque] = {wid: deque() for wid in range(N)}
    st: dict[int, dict] = {}     # wid -> state of a ready (plannable) episode
    results: list[dict] = []
    plan_stats: list[tuple[int, float]] = []
    arm_total = ArmCmdStats() if chunk_mode is not None else None   # chunk runs: |commanded arm δ|

    def assign_next(wid: int) -> None:
        if not pending:
            return
        ep = pending.popleft()
        record = args.video_every > 0 and ep % args.video_every == 0
        conns[wid].send(("reset", args.seed + ep, record))
        expecting[wid].append({"tag": "ready", "ep": ep, "record": record})

    def write_results() -> None:
        n_succ = sum(r["success"] for r in results)
        summary = {
            "task": task,
            "policy": args.policy,
            "run_dir": str(run_dir),
            "checkpoint_step": step,
            "rh": args.rh,
            "context_blocks": args.context_blocks,
            "num_steps": args.num_steps,
            "split": args.split,
            "seed": args.seed,
            "horizon": horizon,
            "n_episodes_target": args.n_episodes,
            "n_episodes_done": len(results),
            "n_envs": N,
            "ema": args.ema,
            "bf16": args.bf16 or args.weights_bf16,
            "weights_bf16": args.weights_bf16,
            "compile": args.compile,
            "arm_only": args.arm_only,
            "binarize_gripper": args.binarize_gripper,
            "obs_codec": args.obs_codec,
            "exec_steps": args.exec_steps,
            "pooled_history": args.pooled_history,
            "lang_cond": lang_cond,
            "lang_mode": ("n/a" if lang_cond == "none" else ("none" if nolang else args.lang)),
            "lang_encoder": None if lang_embedder is None else lang_embedder.model_name,
            "lang_sources": None if lang_embedder is None else dict(lang_embedder.stats),
            "cameras": list(cams),
            "cameras_env": list(env_cams),
            "serve_resize": serve_resize,
            "serve_resize_size": getattr(policy, "serve_resize_size", None) if serve_resize else None,
            "serve_resize_desc": getattr(policy, "serve_resize_desc", None) if serve_resize else None,
            "success_rate": n_succ / len(results),
            "success_rule": args.success_rule,
            "success_rate_chunk_end": (
                sum(r["success_chunk_end"] for r in results) / len(results)
                if args.success_rule != "any_step" else None),
            "plan_s_mean": (sum(s for _, s in plan_stats) / len(plan_stats)
                            if plan_stats else None),
            "plan_batch_mean": (sum(b for b, _ in plan_stats) / len(plan_stats)
                                if plan_stats else None),
            "episodes": sorted(results, key=lambda r: r["episode"]),
        }
        if getattr(policy, "chunk_decode_desc", None):          # chunk runs only
            summary["chunk_decode"] = policy.chunk_decode_desc
        if chunk_mode is not None:
            summary["chunk_decode_mode"] = chunk_mode
            summary["arm_cmd"] = arm_total.summary()
        (out_dir / "results.json").write_text(json.dumps(summary, indent=2))

    def complete_episode(wid: int, s: dict) -> None:
        any_step_success = s["success"]
        if args.success_rule == "chunk_end":   # primary = the official chunk-end rule
            s["success"] = s["success_ce"]
        tag = "success" if s["success"] else "fail"
        vpath = str(out_dir / f"ep{s['ep']:03d}_{tag}.mp4") if s["record"] else None
        conns[wid].send(("finish", vpath))
        expecting[wid].append({"tag": "finished"})
        g = np.concatenate(s["grip"]) if s["grip"] else np.zeros(0)
        results.append({
            "episode": s["ep"],
            "seed": args.seed + s["ep"],
            "success": bool(s["success"]),
            **({"success_any_step": bool(any_step_success),
                "success_chunk_end": bool(s["success_ce"])}
               if args.success_rule != "any_step" else {}),
            "steps": s["steps"],
            "layout_id": s["layout_id"],
            "style_id": s["style_id"],
            "lang": s["lang"],
            "lang_source": (lang_embedder.source(s["lang"]) if lang_embedder is not None
                            else ("null" if nolang else None)),
            "n_plans": s["n_plans"],
            "wall_s": time.perf_counter() - s["t0"],
            # raw (pre-binarize) gripper command distribution; frac_close =
            # fraction of commands past the close threshold (0 in [-1, 1])
            "gripper": {
                "mean": float(g.mean()), "std": float(g.std()),
                "min": float(g.min()), "max": float(g.max()),
                "frac_close": float((g > 0.0).mean()),
            } if g.size else None,
            # chunk runs: mean |commanded arm δ| (controller units)
            **({"arm_cmd": s["arm"].summary()} if s.get("arm") is not None else {}),
        })
        if s.get("arm") is not None:
            arm_total.merge(s["arm"])
        write_results()
        if args.dump_plans:
            extra = {}
            if s.get("goals"):   # --chunk-decode live: the plans' goals; actions_env = what was commanded
                extra = {"goal_A": np.stack([q["A"] for q in s["goals"]]).astype(np.float32),
                         "goal_R": np.stack([q["R"] for q in s["goals"]]).astype(np.float32),
                         "goal_rows12": np.stack([q["rows12"] for q in s["goals"]]).astype(np.float32),
                         "anchor_state": np.stack([q["anchor_state"] for q in s["goals"]])}
            np.savez_compressed(
                out_dir / f"plans_ep{s['ep']:03d}.npz",
                actions_env=np.stack(s["plans"]) if s["plans"] else np.zeros((0, 0, 12), np.float32),
                success=np.array(bool(s["success"])), steps=np.array(s["steps"]),
                lang=np.array(s["lang"] or ""),
                **{f"obs0_{k}": np.asarray(v) for k, v in s["obs0"].items()},
                **extra,
            )
        n_succ = sum(r["success"] for r in results)
        arm_note = ""
        if s.get("arm") is not None:
            am = s["arm"].summary()["armmode_k_ge_1_mean_abs"]
            arm_note = f" arm|dx dy dz|={am[0]:.3f} {am[1]:.3f} {am[2]:.3f}" if am else " arm|d|=n/a"
        print(f"[bench] ep{s['ep']:03d} {'SUCCESS' if s['success'] else 'fail   '} "
              f"steps={s['steps']:4d} plans={s['n_plans']:3d} "
              f"running SR={n_succ}/{len(results)} = {n_succ / len(results):.3f}{arm_note}")
        assign_next(wid)

    def recv_checked(wid: int) -> tuple:
        tag, payload = conns[wid].recv()
        if tag == "error":
            raise SystemExit(payload)
        exp = expecting[wid].popleft()
        assert tag == exp["tag"], f"worker {wid}: expected {exp['tag']}, got {tag}"
        return exp, payload

    def pooled_window(s: dict):
        """The last hist_steps env steps of one env as DPCPolicy's window, or
        None (memoryless) while the history is short under --pooled-history warmup."""
        t, L, g = s["steps"], policy.hist_steps, policy.hist_stride
        if t < L and args.pooled_history == "warmup":
            return None
        fsteps = [max(0, t - L + k * g) for k in range(policy.hist_raw_frames)]
        frames = {c: np.stack([s["hist"][q][c] for q in fsteps]) for c in cams}
        acts = np.stack([s["acts"][q] if q >= 0 else pad_action for q in range(t - L, t)])
        return {"frames": frames, "actions": acts, "state0": s["hist"][fsteps[0]]["state"]}

    print(f"[bench] resetting {N} envs in parallel (first plan also pays "
          f"flex_attention compile) ...")
    for wid in range(N):
        assign_next(wid)

    while len(results) < args.n_episodes:
        # 1) harvest async replies (ready / finished) without blocking
        for wid in range(N):
            while expecting[wid] and conns[wid].poll(0):
                exp, payload = recv_checked(wid)
                if exp["tag"] == "ready":
                    policy.reset_env(wid)   # new episode -> drop rolling history
                    st[wid] = {
                        "ep": exp["ep"], "record": exp["record"],
                        "obs": payload["obs"],
                        "layout_id": payload["layout_id"],
                        "style_id": payload["style_id"],
                        "lang": payload["lang"],
                        "steps": 0, "success": False, "success_ce": False,
                        "n_plans": 0,
                        "grip": [],
                        "t0": time.perf_counter(),
                        "plans": [], "obs0": payload["obs"],
                        "hist": {0: payload["obs"]}, "acts": {},
                        **({"arm": ArmCmdStats(), "goals": []} if chunk_mode is not None else {}),
                    }
        active = sorted(st)
        if not active:
            time.sleep(0.02)   # all workers resetting / writing videos
            continue

        # 2) one batched plan for every ready env
        t0 = time.perf_counter()
        # "lang" rides along: the episode instruction from env.get_ep_meta()
        # for language-conditioned checkpoints (lang_cond=none ignores it).
        obs_in = [{**st[w]["obs"], "lang": st[w]["lang"]} for w in active]
        if args.pooled_history:
            for o, w in zip(obs_in, active, strict=True):
                o["window"] = pooled_window(st[w])
        chunks, grips = (plan_goals_batched if chunk_live else plan_batched)(obs_in, active)
        plan_stats.append((len(active), time.perf_counter() - t0))
        if args.pooled_history:  # the model-space actions each env is about to execute
            for j, w in enumerate(active):
                t_now = st[w]["steps"]
                for k in range(len(chunks[j])):
                    st[w]["acts"][t_now + k] = policy.last_model_actions[j, k]

        # 3) scatter chunks (goal plans under --chunk-decode live); workers step their envs in
        # parallel; gather
        sent = {}
        for w, chunk, grip in zip(active, chunks, grips, strict=True):
            conns[w].send(("goals" if chunk_live else "chunk", chunk))
            expecting[w].append({"tag": "stepped"})
            st[w]["grip"].append(grip)
            sent[w] = chunk
            if args.dump_plans and not chunk_live:
                st[w]["plans"].append(np.asarray(chunk, dtype=np.float32))
        for w in active:
            _, payload = recv_checked(w)
            s = st[w]
            if chunk_mode is not None:   # the rows this plan actually executed (episode end cuts it)
                n_exec = payload["steps"] - s["steps"]
                if chunk_live:
                    cmd = payload["cmd_env"]
                    if len(cmd) != n_exec:
                        raise SystemExit(f"worker {w}: {len(cmd)} commanded rows for {n_exec} env steps")
                    s["arm"].add(cmd, payload["arm_unclipped"])
                    if args.dump_plans:
                        full = np.full((len(sent[w]["A"]), 12), np.nan, np.float32)
                        full[:n_exec] = cmd
                        s["plans"].append(full)
                        s["goals"].append(sent[w])
                else:
                    s["arm"].add(np.asarray(sent[w])[:n_exec])
            s["steps"] = payload["steps"]
            # latched: under --success-rule both an any-step success can land in
            # an earlier chunk than the chunk-end one (any_step ends the episode
            # at the first success, so OR equals a plain assignment there)
            s["success"] = s["success"] or payload["success"]
            s["success_ce"] = s["success_ce"] or payload.get("success_chunk_end", False)
            s["n_plans"] += 1
            if args.pooled_history:
                s["hist"].update(payload.get("hist", ()))
                keep = s["steps"] - policy.hist_steps
                for d in (s["hist"], s["acts"]):
                    for k in [k for k in d if 0 < k < keep]:
                        del d[k]  # step 0 stays: the pad frame
            if payload["done"]:
                complete_episode(w, s)
                del st[w]
            else:
                s["obs"] = payload["obs"]

    # drain outstanding acks so the final videos finish writing, then close
    for wid in range(N):
        while expecting[wid]:
            recv_checked(wid)
        conns[wid].send(("close",))
    for p in procs:
        p.join(timeout=60)

    n_succ = sum(r["success"] for r in results)
    mean_plan = (sum(s for _, s in plan_stats) / len(plan_stats)
                 if plan_stats else 0.0)
    mean_b = (sum(b for b, _ in plan_stats) / len(plan_stats)
              if plan_stats else 0.0)
    lang_note = ("" if lang_embedder is None
                 else f"; instructions by source {dict(lang_embedder.stats)}")
    print(f"[bench] DONE {task} rh={args.rh}: success rate "
          f"{n_succ}/{len(results)} = {n_succ / len(results):.3f} "
          f"(plans: {mean_plan:.2f}s at mean batch {mean_b:.1f}){lang_note} -> {out_dir}")


if __name__ == "__main__":
    main()
