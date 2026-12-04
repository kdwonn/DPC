# Runs inside the RoboLab venv (python 3.11, isaacsim / isaaclab pins). Imports from the DPC repo only
# serving.panda_kin (pure numpy) and the msgpack codec shape below; nothing that needs the DPC venv.
"""RoboLab client for a DPC u80 chunk-goal plan server (``serving/goal_server.py``).

The model plans memoryless every L = rh · K = 32 env steps (15 Hz, the DROID rate). A plan is 32 ABSOLUTE
flange goals (panda_link8 in panda_link0 = RoboLab's env-local frame) + 32 gripper values, decoded on the
server from the u80 DROID rows (``chunk_rule offset``: row k = DROID's commanded target at step k).
Each env step this client turns the current row's goal into a joint target from the LIVE joints with
DROID's own per-tick rule (``serving.panda_kin.DroidIKStep``: capped Cartesian delta 0.075 m / 0.15 rad,
damped least squares, null space to q = 0, 0.2 rad per joint), and sends it to RoboLab's default
joint-position action (8-D: 7 absolute radians + a float gripper, > 0.5 closes).

Observation -> wire (per env, at each replan):
  * cameras, by u80 role: primary = ``over_shoulder_right_camera`` (DROID exterior_2_left), wrist =
    ``wrist_cam``, aux = ``over_shoulder_left_camera`` (DROID exterior_1_left); 720p RGB -> 180 x 320 with
    cv2.INTER_AREA (DROID's stored resolution; the server applies the codec + the loader's 224 resize);
  * the anchor = FK(arm_joint_pos) (the DROID pose frame; RoboLab's ee_pos is the Robotiq base_link, 18 mm
    away, so it is not used);
  * the compact DROID state row [xyz, rot6d(R) = R[:, 0], R[:, 1], −gripper_pos] (u80 droid ``_arm_state``:
    state_grip (6, −1); RoboLab gripper_pos = finger_joint / (π/4), 0 open .. 1 closed, like DROID's
    gripper_position);
  * the instruction text.

Joint slots (a run trained with ``data.u80_joints``: the server's ``joint_slots`` are non-empty): every plan
request also carries the measured joints (``joint_pos``, the proprio token's joint slots, in BOTH modes) and the
anchor joints (``anchor_q``). ``action_mode``:
  * ``eef`` (default): as above, the flange goals through the per-tick IK;
  * ``joint``: no IK; row k sends the server's q_cmd_k = q_anchor + Δq_k (the plan's decoded joint targets,
    clipped to the Panda limits ``Q_LO`` / ``Q_HI``) straight to the joint-position env, the gripper as in eef mode.
    Refused against a server without joint slots.

History read (a server started with ``--context-blocks 3``: its metadata carries ``history``): each env keeps
its current plan's base (the state row, pose and joints it was planned from), a wire frame every ``stride`` env steps
from that base and every command it executes (the flange goal and gripper aperture it targeted, the joint command
sent; the flange target is DROID's: the live pose + the per-tick capped delta toward the plan's goal, in both
modes). At the next replan, ``steps`` executed rows later, the row
asks for the history window: the previous base's state / anchor / joints and ``history`` = {frames (``raw_frames`` −
1 past frames; the current frame is the request's), the executed g / G / aperture / q_cmd}; the server plans from the
window whose base is that previous base and decodes the plan from it. An episode's first plan has no history and is
memoryless. Needs ``--open-loop-horizon`` = ``steps`` (the executed rows are the context).
"""

from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import msgpack
import numpy as np
import zmq
from robolab.eval.base_client import InferenceClient

try:
    from robolab.core.task.instruction import instruction_text
except ImportError:  # RoboLab 0.1.1 passes the instruction as a plain str and has no instruction module
    def instruction_text(instruction):
        return instruction

_DPC = os.environ.get("DPC_REPO", str(Path(__file__).resolve().parents[2]))
if _DPC not in sys.path:
    sys.path.insert(0, _DPC)
from serving.panda_kin import Q_HI, Q_LO, DroidIKStep, fk  # noqa: E402

ROLE_TO_ROBOLAB = {"primary": "over_shoulder_right_camera", "wrist": "wrist_cam", "aux": "over_shoulder_left_camera"}


def _enc(obj):
    if isinstance(obj, np.ndarray):
        b = io.BytesIO()
        np.save(b, obj, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": b.getvalue()}
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _dec(obj):
    if isinstance(obj, dict) and "__ndarray_class__" in obj:
        return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
    return obj


class GoalZMQClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 5560, timeout_s: float = 900.0) -> None:
        self.ctx = zmq.Context()
        self.addr, self.timeout_s = f"tcp://{host}:{port}", timeout_s
        self._connect()

    def _connect(self) -> None:
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, int(self.timeout_s * 1000))
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(self.addr)

    def call(self, endpoint: str, data: dict | None = None) -> Any:
        self.sock.send(msgpack.packb({"endpoint": endpoint, "data": data or {}}, default=_enc))
        try:
            msg = self.sock.recv()
        except zmq.error.Again as e:
            self.sock.close(linger=0)
            self._connect()
            raise RuntimeError(f"goal server at {self.addr} timed out") from e
        rep = msgpack.unpackb(msg, object_hook=_dec)
        if isinstance(rep, dict) and "error" in rep:
            raise RuntimeError(f"goal server error: {rep['error']}")
        return rep

    def close(self) -> None:
        self.sock.close(linger=0)
        self.ctx.term()


def to_wire(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    if img.shape[:2] != tuple(hw):
        img = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def droid_state_row(q: np.ndarray, gripper_closed: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Live joints + gripper closedness -> (state row [10], anchor p [3], anchor R [3, 3])."""
    p, R = fk(q)
    row = np.concatenate([p, R[:, 0], R[:, 1], [-float(gripper_closed)]]).astype(np.float32)
    return row, p, R


class DPCU80DroidClient(InferenceClient):
    """Batched plans (all envs in lockstep), per-env per-tick IK from the live joints."""

    def __init__(self, remote_host: str = "127.0.0.1", remote_port: int = 5560, open_loop_horizon: int | None = None,
                 episode_key: str = "", log_dir: str | None = None, ik: DroidIKStep | None = None,
                 recorded_anchor: str | None = None, action_mode: str = "eef") -> None:
        super().__init__()
        self.client = GoalZMQClient(remote_host, remote_port)
        meta = self.client.call("get_metadata")
        if meta.get("source") != "droid" or meta.get("chunk_rule") != "offset":
            raise ValueError(f"server source {meta.get('source')!r} / rule {meta.get('chunk_rule')!r}: this client "
                             "drives the DROID offset rule only")
        self.meta = meta
        self.joint_slots = list(meta.get("joint_slots") or [])
        if action_mode not in ("eef", "joint"):
            raise ValueError(f"action_mode {action_mode!r} (eef | joint)")
        if action_mode == "joint" and not self.joint_slots:
            raise ValueError("action_mode=joint needs a run with joint slots (data.u80_joints); this server has none")
        self.action_mode = action_mode
        self.n_clip = 0                                     # joint mode: targets clipped to the Panda limits
        self.roles = list(meta["cameras"])
        unknown = [r for r in self.roles if r not in ROLE_TO_ROBOLAB]
        if unknown:
            raise ValueError(f"server camera roles {unknown} have no RoboLab camera")
        self.wire_hw = tuple(meta["wire_hw"])
        self.chunk_len = int(meta["chunk_len"])
        self.open_loop_horizon = int(open_loop_horizon or self.chunk_len)
        if self.open_loop_horizon > self.chunk_len:
            raise ValueError(f"open_loop_horizon {self.open_loop_horizon} > chunk_len {self.chunk_len}")
        self.ik = ik or DroidIKStep()
        self.episode_key = episode_key
        self.log_dir = log_dir
        # diagnostic only: anchor each plan at the DEMO's measured joints of its base step (oracle npz raw/<key>/obs_q)
        self.rec_q = None
        if recorded_anchor:
            z = np.load(recorded_anchor)
            self.rec_q = {b: z[f"raw/{episode_key}env{b}/obs_q"] for b in range(64) if f"raw/{episode_key}env{b}/obs_q" in z}
        self._plans: dict[int, dict] = {}
        self._k: dict[int, int] = {}
        self._n_plan: dict[int, int] = {}
        self._log: dict[int, dict[str, list]] = {}
        self._episode = 0
        self.plan_s: list[float] = []
        # non-finite guard (a NaN PhysX state in one env would make the IK's pinv raise and stop every env): a
        # non-finite live state or goal holds the env's last finite command
        self._last_cmd: dict[int, np.ndarray] = {}
        self._last_q: dict[int, np.ndarray] = {}
        self.n_nonfinite = 0
        # history read: the server's cadence, and per env the current plan's base + its frames / commands
        self.history = meta.get("history") or None
        if self.history:
            self.h_stride, self.h_steps = int(self.history["stride"]), int(self.history["steps"])
            self.h_frames = int(self.history["raw_frames"]) - 1               # past frames; the current one rides
            if self.open_loop_horizon != self.h_steps or self.h_steps % self.h_stride or \
                    self.h_frames != self.h_steps // self.h_stride:
                raise ValueError(f"history read {self.history}: needs --open-loop-horizon {self.h_steps} (got "
                                 f"{self.open_loop_horizon}) and raw_frames = steps / stride + 1")
            if self.rec_q is not None:
                raise ValueError("--recorded-anchor (a diagnostic) cannot be combined with the history read")
        self._h: dict[int, dict] = {}
        self.n_hist_plans = 0

    # ---- planning (batched) ---- #
    def _plan_all(self, raw_obs: dict, instruction: Any) -> None:
        q = raw_obs["proprio_obs"]["arm_joint_pos"].cpu().numpy().astype(np.float64)          # [B, 7]
        g = raw_obs["proprio_obs"]["gripper_pos"].cpu().numpy().astype(np.float64)[:, 0]      # [B]
        B = q.shape[0]
        for b in range(B):                  # a broken env plans from its last finite state (its result is moot)
            if not (np.isfinite(q[b]).all() and np.isfinite(g[b])):
                q[b] = self._last_q.get(b, np.zeros(7))
                g[b] = 0.0
        rows, ps, Rs = zip(*(droid_state_row(q[b], g[b]) for b in range(B)), strict=True)
        anchor_q = q.copy()                                     # the joints the plan's dq are relative to
        if self.rec_q is not None:                              # recorded-anchor diagnostic: replace the live anchor
            ps, Rs = list(ps), list(Rs)
            for b in range(B):
                qa = self.rec_q[b][min(self.open_loop_horizon * self._n_plan.get(b, 0), len(self.rec_q[b]) - 1)]
                ps[b], Rs[b] = fk(qa)
                anchor_q[b] = qa
        frames = {r: np.stack([to_wire(im, self.wire_hw)
                               for im in raw_obs["image_obs"][ROLE_TO_ROBOLAB[r]].cpu().numpy()]) for r in self.roles}
        rows_now, ps_now, Rs_now, q_now = list(rows), list(ps), list(Rs), q.copy()
        history = None
        if self.history:                    # a row whose previous plan ran its full horizon plans from that plan's base
            rows, ps, Rs = list(rows), list(ps), list(Rs)
            history = [None] * B
            for b in range(B):
                h = self._h.get(b)
                if h is None or len(h["g"]) != self.h_steps or len(h["frames"][self.roles[0]]) != self.h_frames:
                    continue
                rows[b], ps[b], Rs[b], q[b], anchor_q[b] = h["row"], h["p"], h["R"], h["q"], h["q"]
                history[b] = {"frames": {r: np.stack(h["frames"][r]) for r in self.roles},
                              "g": np.stack(h["g"]), "G": np.stack(h["G"]), "ap": np.asarray(h["ap"], np.float64),
                              "q_cmd": np.stack(h["q_cmd"])}
            self.n_hist_plans += sum(x is not None for x in history)
            if self._n_plan and (sum(self._n_plan.values()) // B) % 8 == 0:
                print(f"[u80_client] history rows sent: {self.n_hist_plans} (of {sum(self._n_plan.values())} env plans)",
                      flush=True)
        req = {"frames": frames, "proprio_state": np.stack(rows), "anchors": [[np.stack(ps), np.stack(Rs)]],
               "lang": [instruction_text(instruction)] * B, "keys": [f"{self.episode_key}env{b}" for b in range(B)],
               "plan_index": [self._n_plan.get(b, 0) for b in range(B)]}
        if history is not None and any(x is not None for x in history):
            req["history"] = history
        if self.joint_slots:                # the proprio token's joint slots, whichever action this client executes
            req["joint_pos"] = q.astype(np.float32)
            req["anchor_q"] = anchor_q
        if self.log_dir is not None and not self._n_plan:      # first plan of the episode: what the policy sees
            os.makedirs(self.log_dir, exist_ok=True)
            for r in self.roles:
                raw = raw_obs["image_obs"][ROLE_TO_ROBOLAB[r]].cpu().numpy()
                for b in range(B):
                    tag = f"ep{self._episode}_env{b}_{r}"
                    cv2.imwrite(os.path.join(self.log_dir, f"{tag}_raw.jpg"), cv2.cvtColor(raw[b], cv2.COLOR_RGB2BGR))
                    cv2.imwrite(os.path.join(self.log_dir, f"{tag}_wire.png"), cv2.cvtColor(frames[r][b], cv2.COLOR_RGB2BGR))
        t0 = time.perf_counter()
        rep = self.client.call("plan", req)
        self.plan_s.append(time.perf_counter() - t0)
        for b in range(B):
            self._plans[b] = {"g": rep["g"][b, 0], "G": rep["G"][b, 0], "ap": rep["aperture"][b, :, 0],
                              "anchor_q": anchor_q[b].copy()}
            if self.joint_slots:
                self._plans[b]["q_cmd"] = rep["q_cmd"][b]
            self._k[b] = 0
            self._n_plan[b] = self._n_plan.get(b, 0) + 1
            if self.history:                # this plan's base = the observation just planned from
                self._h[b] = {"row": rows_now[b], "p": ps_now[b], "R": Rs_now[b], "q": q_now[b].copy(),
                              "frames": {r: [frames[r][b]] for r in self.roles}, "g": [], "G": [], "ap": [],
                              "q_cmd": []}

    def infer(self, obs: Any, instruction: Any, *, env_id: int = 0) -> dict:
        if env_id not in self._plans or self._k[env_id] >= self.open_loop_horizon:
            self._plan_all(obs, instruction)
        k = self._k[env_id]
        plan = self._plans[env_id]
        h = self._h.get(env_id) if self.history else None
        if h is not None and k > 0 and k % self.h_stride == 0:             # the window's frame at this step
            for r in self.roles:
                h["frames"][r].append(to_wire(obs["image_obs"][ROLE_TO_ROBOLAB[r]][env_id].cpu().numpy(), self.wire_hw))
        q_live = obs["proprio_obs"]["arm_joint_pos"][env_id].cpu().numpy().astype(np.float64)
        joint = self.action_mode == "joint"
        finite = (np.isfinite(q_live).all() and np.isfinite(plan["ap"][k])
                  and (np.isfinite(plan["q_cmd"][k]).all() if joint
                       else np.isfinite(plan["g"][k]).all() and np.isfinite(plan["G"][k]).all()))
        if finite:
            if joint:                                       # the decoded joint target, no IK
                q_cmd = np.clip(plan["q_cmd"][k], Q_LO, Q_HI)
                self.n_clip += int((q_cmd != plan["q_cmd"][k]).any())
            else:
                q_cmd = self.ik(q_live, plan["g"][k], plan["G"][k])
            closed = 1.0 - float(plan["ap"][k])             # u80 aperture (1 = open) -> DROID closedness
            action = np.concatenate([q_cmd, [closed]]).astype(np.float32)
            self._last_q[env_id], self._last_cmd[env_id] = q_live, action
        else:
            if self.n_nonfinite % 100 == 0:
                print(f"[u80_client] non-finite state/goal: env {env_id} plan-row {k} (q finite "
                      f"{bool(np.isfinite(q_live).all())}); holding the last finite command "
                      f"(count {self.n_nonfinite + 1})", flush=True)
            self.n_nonfinite += 1
            action = self._last_cmd.get(env_id)
            if action is None:
                action = np.concatenate([self._last_q.get(env_id, np.zeros(7)), [0.0]]).astype(np.float32)
            q_cmd = action[:7].astype(np.float64)
            closed = float(action[7])
        if h is not None:                   # the command this step executed, as the window's context row
            if finite and np.isfinite(plan["g"][k]).all() and np.isfinite(plan["G"][k]).all():
                # what DROID records as action.cartesian_position: the live flange pose + the per-tick capped delta
                # toward the plan's target (0.075 m / 0.15 rad; = the plan target unless the cap binds), in both modes
                g_k, G_k = self.ik.capped_target(q_live, plan["g"][k], plan["G"][k])
            elif finite:
                g_k, G_k = fk(q_cmd)
            else:                           # a held command: repeat the last executed goal (the base pose at first)
                g_k = h["g"][-1] if h["g"] else np.asarray(h["p"], np.float64)
                G_k = h["G"][-1] if h["G"] else np.asarray(h["R"], np.float64)
            h["g"].append(np.asarray(g_k, np.float64))
            h["G"].append(np.asarray(G_k, np.float64))
            h["ap"].append(1.0 - closed)
            h["q_cmd"].append(np.asarray(q_cmd, np.float64))
        self._k[env_id] = k + 1
        if self.log_dir is not None:
            p_live, _ = fk(q_live)
            L = self._log.setdefault(env_id, {"q": [], "q_cmd": [], "goal": [], "p": [], "grip": [], "k": [],
                                               "ee_pos": [], "ee_quat": [], "gripper_pos": []})
            po = obs["proprio_obs"]
            # RoboLab's own end-effector pose (Robotiq base_link) next to FK(q): the 18.17 mm / M frame check
            L["ee_pos"].append(po["ee_pos"][env_id].cpu().numpy() if "ee_pos" in po else np.full(3, np.nan))
            L["ee_quat"].append(po["ee_quat"][env_id].cpu().numpy() if "ee_quat" in po else np.full(4, np.nan))
            L["gripper_pos"].append(float(po["gripper_pos"][env_id, 0]))
            L["q"].append(q_live)
            L["q_cmd"].append(q_cmd)
            L["goal"].append(plan["g"][k])
            L["p"].append(p_live)
            L["grip"].append(closed)
            L["k"].append(k)
        return {"action": action, "viz": None}

    def dump_log(self, tag: str) -> None:
        if self.log_dir is None:
            return
        os.makedirs(self.log_dir, exist_ok=True)
        for e, L in self._log.items():
            np.savez_compressed(os.path.join(self.log_dir, f"{tag}_env{e}.npz"),
                                **{k: np.asarray(v) for k, v in L.items()})
        self._log.clear()

    def reset(self, *, env_id: int | None = None) -> None:
        # A failed log dump must not skip the state reset: stale plans would leak into the next run, and in
        # v0.3.2 the base class guard (_prepared_episode_idx) would abort the task. Reset state, then re-raise.
        error = None
        if env_id is None:
            if self._log:                                     # RoboLab resets the client at every episode end
                try:
                    self.dump_log(f"ep{self._episode}")
                except Exception as e:  # noqa: BLE001
                    error = e
                    self._log.clear()
            if self._n_plan:
                self._episode += 1
            self._plans.clear()
            self._k.clear()
            self._n_plan.clear()
            self._last_cmd.clear()
            self._last_q.clear()
            self._h.clear()
        else:
            for d in (self._plans, self._k, self._n_plan, self._last_cmd, self._last_q, self._h):
                d.pop(env_id, None)
        super().reset(env_id=env_id)
        if error is not None:
            raise error

    # unused base-class hooks (infer is overridden)
    def _extract_observation(self, raw_obs, *, env_id=0):
        return {}

    def _pack_request(self, extracted_obs, instruction):
        return {}

    def _query_server(self, request):
        return None

    def _unpack_response(self, response):
        return np.zeros((1, 8), np.float32)

    def close(self) -> None:
        self.client.close()
