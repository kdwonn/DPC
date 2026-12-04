"""Plan server for the simulator harnesses (RoboLab, RoboTwin): u80 chunk rows → absolute goals.

The simulator side (its own venv) owns its conventions: camera names, frame transforms into the
source's base frame, the anchor pose and the compact state row. This server owns the model side:
one planner produces normalized u80 chunk rows ``[B, L, 80]`` and :class:`U80ChunkSource` decodes
them to absolute goals with the training path's own stats. Every planner goes through the same
decode, so a random or oracle run exercises exactly the path a model run uses.

Planners:
  * ``model``  — ``DPCPolicy`` in goals mode (``plan_goal_rows``; frames, language, proprio token);
  * ``random`` — :func:`serving.u80_chunk.random_rows` (the model's shape and mask);
  * ``oracle`` — precomputed training-path rows per (episode key, plan index), from an ``.npz``
    written by the harness's oracle builder (``rows/<key>`` [n_plans, L, 80]).

Wire: ZMQ REQ/REP + msgpack-numpy (``serving.msgpack_numpy``). Endpoints: ``ping``,
``get_metadata``, ``plan``, ``reset``, ``get_stats``, ``kill``. A ``plan`` request::

    {"endpoint": "plan", "data": {
        "frames": {role: [B, H, W, 3] uint8},          # model camera roles (primary / wrist / aux)
        "proprio_state": [B, Ds] float32,              # the source's compact state row at the anchor
        "anchors": [[p0 [B, 3], R0 [B, 3, 3]], ...],   # per arm, source base frame
        "lang": [B] str,
        "keys": [B] str, "plan_index": [B] int}}       # oracle lookup (+ dump naming)

reply ``{"rows80", "g" [B, n, L, 3], "G" [B, n, L, 3, 3], "aperture" [B, L, n], "info"}``.

Joint slots (a run trained with ``data.u80_joints``; ``metadata()["joint_slots"]`` non-empty): the request
must also carry ``"joint_pos": [B, dof]`` (the measured joints at the observation; appended to the compact state
row, so the proprio token is the training one in EVERY execution mode) and may carry ``"anchor_q": [B, dof]`` (the
joints the plan's Δq are relative to, normally the same); the reply adds ``"dq" [B, L, dof]`` and, with
``anchor_q``, ``"q_cmd" = anchor_q + dq`` (absolute joint targets, unclipped: the client clips to its robot's
limits). The arm goals are decoded as always, so one server serves both the EEF and the joint execution.
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from serving import msgpack_numpy
from serving.u80_chunk import U80ChunkSource, random_rows


class RandomPlanner:
    name = "random"

    def __init__(self, source: U80ChunkSource, chunk_len: int, seed: int = 0) -> None:
        self.source, self.chunk_len, self.seed = source, int(chunk_len), int(seed)

    def rows(self, req: dict, source: U80ChunkSource | None = None) -> np.ndarray:
        src = source or self.source
        keys = list(req.get("keys") or [])
        plans = [int(p) for p in (req.get("plan_index") or [])]
        B = len(req["proprio_state"])
        out = []
        for b in range(B):
            # reproducible per (episode key, plan index): the same random plan for the same slot
            tag = f"{keys[b] if b < len(keys) else b}|{plans[b] if b < len(plans) else 0}|{self.seed}"
            rng = np.random.default_rng(hash_str(tag))
            out.append(random_rows(src, 1, self.chunk_len, rng)[0])
        return np.stack(out)


def hash_str(s: str) -> int:
    import hashlib

    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")


class OraclePlanner:
    name = "oracle"

    def __init__(self, path: str | Path, chunk_len: int) -> None:
        z = np.load(path, allow_pickle=False)
        self.rows_by_key = {k[len("rows/"):]: z[k] for k in z.files if k.startswith("rows/")}
        self.chunk_len = int(chunk_len)
        if not self.rows_by_key:
            raise ValueError(f"{path}: no rows/<key> arrays")
        self.path = str(path)

    def rows(self, req: dict, source: U80ChunkSource | None = None) -> np.ndarray:
        out = []
        for key, p in zip(req["keys"], req["plan_index"], strict=True):
            r = self.rows_by_key.get(str(key))
            if r is None:
                raise KeyError(f"oracle: no rows for episode key {key!r} in {self.path}")
            p = int(p)
            if p >= r.shape[0]:            # past the demo's last plan: hold the last plan's final row
                out.append(np.repeat(r[-1, -1:], self.chunk_len, axis=0))
            else:
                out.append(r[p, : self.chunk_len])
        return np.stack(out).astype(np.float32)


class ModelPlanner:
    name = "model"

    def __init__(self, policy: Any, obs_codec=None, codec_pool=None) -> None:
        # codec_pool (serving.obs_codec.CodecPool): the codec round trips of a request's frames on worker processes
        self.policy, self.codec, self.codec_pool = policy, obs_codec, codec_pool

    def rows(self, req: dict, source: U80ChunkSource | None = None) -> np.ndarray:
        if source is not None and source is not self.policy.goal_source:
            # a request for another spec of the same stats group (RoboTwin: one spec per task): its own mask
            # pins the sampler and decodes, exactly as that task's training samples were masked
            import torch

            self.policy.goal_source = source
            if self.policy.pin_masked_actions:
                self.policy._action_live = torch.from_numpy(source.action_mask80).to(self.policy.device)
        frames = req["frames"]
        B = len(req["proprio_state"])
        hist = req.get("history") or [None] * B
        ctx = req.get("_context_rows") or [None] * B
        cams = list(self.policy.cameras)
        cur = [[np.asarray(frames[c][b]) for c in cams] for b in range(B)]
        past = [None if h is None else [[np.asarray(f) for f in h["frames"][c]] for c in cams] for h in hist]
        if self.codec and self.codec_pool is not None:
            # every frame of the request once through the worker pool, in this order: current (row, camera), then the
            # history rows' past frames (row, camera, oldest first)
            flat = [x for row in cur for x in row] + [f for pr in past if pr is not None for pc in pr for f in pc]
            out = iter(self.codec_pool.map(flat))
            cur = [[next(out) for _ in cams] for _ in range(B)]
            past = [None if pr is None else [[next(out) for _ in pc] for pc in pr] for pr in past]
        elif self.codec:
            cur = [[self.codec(x) for x in row] for row in cur]
            past = [None if pr is None else [[self.codec(f) for f in pc] for pc in pr] for pr in past]
        obs_list = []
        for b in range(B):
            o = {c: cur[b][i] for i, c in enumerate(cams)}
            o["proprio_state"] = np.asarray(req["proprio_state"][b], np.float32)
            lang = req.get("lang")
            if lang is not None:
                o["lang"] = lang[b]
            if past[b] is not None:
                # history read: the past frames (oldest first, one every hist_stride steps) + the current one,
                # each through the codec as the current frame is; the context rows and the base state row from
                # GoalService.plan (proprio_state of a history row IS the window base's row)
                o["window"] = {"frames": {c: np.stack([*past[b][i], cur[b][i]]) for i, c in enumerate(cams)},
                               "actions": ctx[b], "state0": o["proprio_state"]}
            obs_list.append(o)
        return self.policy.plan_goal_rows(obs_list)


class GoalService:
    def __init__(self, source: U80ChunkSource, planner: Any, *, cameras: list[str], wire_hw: tuple[int, int],
                 chunk_len: int, dump_dir: str | Path | None = None, extra_meta: dict | None = None,
                 source_factory=None) -> None:
        self.source, self.planner = source, planner
        # per-request "source" (a spec of the same stats group; RoboTwin: robotwin.<task>), built on first use
        self.source_factory = source_factory
        self._sources: dict[str, U80ChunkSource] = {source.name: source}
        self.cameras, self.wire_hw, self.chunk_len = list(cameras), tuple(wire_hw), int(chunk_len)
        self.dump_dir = Path(dump_dir) if dump_dir else None
        self.extra_meta = dict(extra_meta or {})
        self.n_plan = 0
        self.n_hist_rows = 0                  # rows planned from a history window
        self.plan_s: list[float] = []

    def metadata(self) -> dict:
        return {"source": self.source.name, "planner": self.planner.name, "cameras": self.cameras,
                "wire_hw": list(self.wire_hw), "chunk_len": self.chunk_len, "n_arms": self.source.n_arms,
                "chunk_rule": self.source.encoder.src.chunk_rule,
                "action_mask80": self.source.action_mask80.astype(np.int8),
                "joint_slots": list(self.source.joint_slots), "state_width": self.source.state_width,
                "describe": self.source.describe(), **self.extra_meta}

    def _check_wire_hw(self, req: dict) -> None:
        """An exact-resize run (``image_size`` ``[H, W]``) stretches whatever arrives to (H, W) without complaint, and
        not every client reads ``wire_hw`` (the RoboTwin client sends the rendered array). So a frame of any other
        shape is refused here, so a changed sim camera raises instead of being stretched."""
        if not isinstance(getattr(getattr(self.planner, "policy", None), "serve_resize_size", None), tuple):
            return
        clips = [("frames", req["frames"].items())]
        for b, h in enumerate(req.get("history") or []):
            if h is not None:
                clips.append((f"history row {b}", h["frames"].items()))
        for where, cams in clips:
            for cam, arr in cams:
                for f in arr:
                    if tuple(np.shape(f)[:2]) != self.wire_hw:
                        raise ValueError(f"{where} {cam}: frame {tuple(np.shape(f))} != wire_hw {self.wire_hw}. This "
                                         "server resizes to the run's exact image_size, which would stretch it")

    def plan(self, req: dict) -> dict:
        t0 = time.perf_counter()
        self._check_wire_hw(req)
        source = self.source
        name = req.get("source")
        if name and name != self.source.name:
            if self.source_factory is None:
                raise ValueError(f"request for source {name!r}, but the server serves {self.source.name!r} only")
            if name not in self._sources:
                self._sources[name] = self.source_factory(name)
            source = self._sources[name]
            if (source.encoder.src.chunk_rule != self.source.encoder.src.chunk_rule or source.n_arms != self.source.n_arms
                    or source.joint_slots != self.source.joint_slots):
                raise ValueError(f"source {name!r} is not interchangeable with {self.source.name!r}")
        js = source.joint_slots
        if js:                       # the measured joints ride the proprio row in both execution modes
            jp = req.get("joint_pos")
            if jp is None:
                raise ValueError(f"{source.name}: this run has joint slots {js[0]}-{js[-1]}: a plan request needs "
                                 f"joint_pos [B, {len(js)}] (the measured joints), whichever action the client executes")
            st = np.asarray(req["proprio_state"], np.float32)
            jp = np.asarray(jp, np.float32)
            if jp.shape != (st.shape[0], len(js)):
                raise ValueError(f"{source.name}: joint_pos {jp.shape}, want ({st.shape[0]}, {len(js)})")
            req = {**req, "proprio_state": np.concatenate([st, jp], axis=1)}
        anchors = [(np.asarray(p, np.float64), np.asarray(R, np.float64)) for p, R in req["anchors"]]
        hist = req.get("history")
        if hist is not None:
            # history read: a row with history is planned from the window whose base is the client's previous
            # plan; its anchors / proprio_state / joint_pos / anchor_q are that base's, so the plan decodes from the
            # base pose as in training. The executed commands become the context rows here (the source encodes).
            if getattr(self.planner, "name", "") != "model":
                raise ValueError(f"history rows need the model planner, not {getattr(self.planner, 'name', '?')!r}")
            if not getattr(getattr(self.planner, "policy", None), "pooled_history", False):
                raise ValueError("history rows sent to a memoryless server (start it with --context-blocks 3)")
            if len(hist) != len(req["proprio_state"]) or len(anchors) != 1:
                raise ValueError(f"history: {len(hist)} rows for a batch of {len(req['proprio_state'])}, "
                                 f"{len(anchors)} arm anchor(s) (single-arm sources only)")
            aq = None if req.get("anchor_q") is None else np.asarray(req["anchor_q"], np.float64)
            ctx = []
            for b, h in enumerate(hist):
                if h is None:
                    ctx.append(None)
                    continue
                ctx.append(source.context_rows(h["g"], h["G"], h["ap"], anchors[0][0][b], anchors[0][1][b],
                                               q_cmd=h.get("q_cmd") if js else None,
                                               q0=None if (aq is None or not js) else aq[b]))
            req = {**req, "_context_rows": ctx}
            self.n_hist_rows += sum(c is not None for c in ctx)
        rows = np.asarray(self.planner.rows(req, source), np.float32)
        if rows.shape[1] < self.chunk_len:
            raise ValueError(f"planner returned {rows.shape[1]} rows < chunk_len {self.chunk_len}")
        rows = rows[:, : self.chunk_len]
        if js:
            live = [s_ for s_ in js if source.action_mask80[s_]]
            dead = [b for b in range(rows.shape[0]) if live and not rows[b][:, live].any()]
            if dead:                 # rows built without joint slots (an EEF-only oracle npz): 0 decodes to (q01 + q99) / 2
                raise ValueError(f"{source.name}: the {self.planner.name} planner returned rows with every joint slot "
                                 f"exactly 0 (batch rows {dead[:4]}): rows built without the joint slots (an oracle npz "
                                 "of an EEF-only run?) would command a constant joint offset; rebuild them with the "
                                 "joint run's config")
        dec = source.goals(rows, anchors)
        if js:
            dec["dq"] = source.joint_deltas(rows)
            if req.get("anchor_q") is not None:
                aq = np.asarray(req["anchor_q"], np.float64)
                if aq.shape != (rows.shape[0], len(js)):
                    raise ValueError(f"{source.name}: anchor_q {aq.shape}, want ({rows.shape[0]}, {len(js)})")
                dec["q_cmd"] = aq[:, None, :] + dec["dq"]
        dt = time.perf_counter() - t0
        self.n_plan += 1
        self.plan_s.append(dt)
        if self.dump_dir is not None:
            self._dump(req, rows, dec)
        out = {"rows80": rows, "source": source.name, "g": dec["g"].astype(np.float64), "G": dec["G"].astype(np.float64),
               "aperture": dec["aperture"].astype(np.float64), "info": {"server_s": dt, "n_plan": self.n_plan}}
        out.update({k: dec[k].astype(np.float64) for k in ("dq", "q_cmd") if k in dec})
        return out

    def _dump(self, req: dict, rows: np.ndarray, dec: dict) -> None:
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        keys = list(req.get("keys") or [f"b{b}" for b in range(rows.shape[0])])
        plans = list(req.get("plan_index") or [self.n_plan] * rows.shape[0])
        for b, (k, p) in enumerate(zip(keys, plans, strict=True)):
            out = {"rows80": rows[b], "g": dec["g"][b], "G": dec["G"][b], "aperture": dec["aperture"][b],
                   "proprio_state": np.asarray(req["proprio_state"][b])}
            ctx = (req.get("_context_rows") or [None] * rows.shape[0])[b]
            out["history"] = np.asarray(ctx is not None)
            if ctx is not None:
                out["context_rows"] = np.asarray(ctx)
            for k_ in ("dq", "q_cmd"):
                if k_ in dec:
                    out[k_] = dec[k_][b]
            if req.get("anchor_q") is not None:
                out["anchor_q"] = np.asarray(req["anchor_q"][b])
            for i, (p0, R0) in enumerate(req["anchors"]):
                out[f"anchor{i}_p"], out[f"anchor{i}_R"] = np.asarray(p0[b]), np.asarray(R0[b])
            if int(p) == 0 and req.get("frames"):          # the policy's view at the first plan only
                for cam, arr in req["frames"].items():
                    out[f"frame_{cam}"] = np.asarray(arr[b])
            safe = str(k).replace("/", "_")
            np.savez_compressed(self.dump_dir / f"{safe}_plan{int(p):03d}.npz", **out)

    def stats(self) -> dict:
        s = np.asarray(self.plan_s) if self.plan_s else np.zeros(1)
        out = {"n_plan": self.n_plan, "plan_s_mean": float(s.mean()), "plan_s_max": float(s.max()),
               "n_hist_rows": self.n_hist_rows}
        lang = getattr(getattr(self.planner, "policy", None), "lang", None)
        if lang is not None:                    # unique instructions by provenance (cache / live / empty)
            out["lang"] = dict(lang.stats)
        return out


def serve(service: GoalService, host: str = "127.0.0.1", port: int = 5560) -> None:
    import zmq

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.bind(f"tcp://{host}:{port}")
    meta = service.metadata()
    print(f"[goal_server] listening on tcp://{host}:{port}", flush=True)
    print(f"[goal_server] {json.dumps({k: v for k, v in meta.items() if k != 'action_mask80'})}", flush=True)
    while True:
        msg = sock.recv()
        endpoint = None
        try:
            req = msgpack_numpy.unpackb(msg)
            endpoint = req.get("endpoint")
            if endpoint == "ping":
                reply: Any = {"ok": True}
            elif endpoint == "get_metadata":
                reply = service.metadata()
            elif endpoint == "plan":
                reply = service.plan(req["data"])
            elif endpoint == "get_stats":
                reply = service.stats()
            elif endpoint == "reset":
                reply = {"ok": True}
            elif endpoint == "kill":
                sock.send(msgpack_numpy.packb({"ok": True}))
                print("[goal_server] kill requested", flush=True)
                break
            else:
                reply = {"error": f"unknown endpoint {endpoint!r}"}
        except Exception as e:  # noqa: BLE001 — answer the REQ, keep serving
            reply = {"error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"}
        sock.send(msgpack_numpy.packb(reply))
        if endpoint == "plan" and service.n_plan % 20 == 1:
            print(f"[goal_server] plan #{service.n_plan} {service.stats()}", flush=True)
    sock.close()
    ctx.term()


__all__ = ["GoalService", "ModelPlanner", "OraclePlanner", "RandomPlanner", "serve"]
