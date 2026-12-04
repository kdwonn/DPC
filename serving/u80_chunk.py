"""Source-generic serving side of a u80 ``action_frame=chunk`` run.

RoboCasa decodes its chunk rows with ``build_chunk_decoder`` + ``serving.chunk_live`` (the
``robocasa_goal`` rule mixes measured and commanded bases, so it needs the pose before every
step). The other rules the pretrain uses need only the anchor pose, so a plan decodes to
ABSOLUTE goals at plan time:

* ``offset`` (DROID): row k = the commanded target at row k, ``A_k = g_k − p_0``,
  ``R_k = G_k R_0ᵀ``;
* ``chain`` over realized rows (bimanual registry sources, RoboTwin): row k = the measured
  pose at row k + 1.

Either way ``g_k = p_0 + A_k``, ``G_k = R_k R_0`` in the source's base frame, and the
harness's executor turns each goal into the simulator's command.

A run trained with ``data.u80_joints`` (``data.u80_space.JOINT_SOURCES``: DROID's joints in slots
26-32) also decodes to joint deltas Δq_k (``joint_deltas``): the commanded joints are
q_cmd_k = q_anchor + Δq_k, q_anchor = the measured joints of the plan's observation. Its compact state row
carries the measured joints after the arm row ([10 + dof]), in both execution modes: the proprio token the
model was trained with does not depend on which decode the harness executes.

:class:`U80ChunkSource` builds the source's encoder the way the training loader does
(``data.lerobot_mixture.build_sources``: the same stats files, keep digest, chunk window,
reach and tail padding), so the oracle, the decoder and the proprio token all use the
training path's own normalization. :func:`random_rows` is the random policy of the harness
validation: it emits rows of the same shape and mask as the model.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from data.u80_space import (
    GOAL_CHUNK_RULES,
    STATE_ARM_NAMES,
    U80_DIM,
    KeepRanges,
    U80Encoder,
    chunk_goals_absolute,
    chunk_stats_path,
    joint_sidecar_dir,
    joint_stats_path,
    keep_dir_of,
    load_u80_chunk_stats,
    load_u80_joint_stats,
    load_u80_stats,
    rotvec_to_rot6d,
    stats_path,
    u80_source,
)


def _select(cfg: Any, key: str) -> Any:
    from omegaconf import OmegaConf

    return OmegaConf.select(cfg, key)


def loader_window(cfg: Any) -> tuple[int, int]:
    """``(window, reach)`` exactly as ``build_sources`` derives them from the run's data config:
    window = max action delta + 1 (the deltas must be 0 … W − 1), reach = the max delta over
    video / state / action."""
    deltas = {m: [int(x) for x in (_select(cfg, f"data.modality_configs.{m}.delta_indices") or ())]
              for m in ("video", "state", "action")}
    act = deltas["action"]
    if not act or act != list(range(len(act))):
        raise ValueError(f"chunk goals need the action deltas 0 … L−1, the run has {act[:4]}…{act[-2:]}")
    reach = max(max(v) for v in deltas.values() if v)
    return len(act), reach


@dataclass
class U80ChunkSource:
    """One u80 source's chunk encoder for serving: goals, proprio token, sampler mask."""

    name: str
    encoder: U80Encoder
    stats_files: dict[str, str] = field(default_factory=dict)       # path -> sha256[:16]
    window: int = 64

    @classmethod
    def from_run_cfg(cls, cfg: Any, source: str, *, stats_dir: str | Path | None = None) -> "U80ChunkSource":
        from data.oxe_specs import ALL_SPECS, stats_group_of

        if str(_select(cfg, "data.action_space")) != "u80" or str(_select(cfg, "data.action_frame")) != "chunk":
            raise ValueError("U80ChunkSource: the run is not data.action_space=u80, data.action_frame=chunk")
        if source not in ALL_SPECS:
            raise ValueError(f"chunk source {source!r} is not a registered spec")
        spec = ALL_SPECS[source]
        src = u80_source(spec.name)
        if src.kind not in ("arm", "bimanual") or src.chunk_rule not in GOAL_CHUNK_RULES:
            raise NotImplementedError(f"{source}: kind {src.kind!r} / rule {src.chunk_rule!r} has no plan-time goal "
                                      "decode (RoboCasa: serving.dpc_policy.build_chunk_decoder)")
        sd = Path(stats_dir if stats_dir is not None else _select(cfg, "data.stats_dir"))
        window, reach = loader_window(cfg)
        kdig: dict[str, str] = {}
        if _select(cfg, "data.keep_ranges"):
            _ranges, digest = KeepRanges(keep_dir_of(sd)).read(spec.name)
            kdig = {"keep_digest": digest}
        tpad = ({"tail_pad_min_rows": int(_select(cfg, "data.tail_pad_min_rows"))}
                if _select(cfg, "data.tail_pad") else {})
        u_stats = load_u80_stats(sd, spec, **kdig)
        chunk_stats = load_u80_chunk_stats(sd, spec, window, reach=reach, **kdig, **tpad)
        # data.u80_joints: the run's own config decides
        joints = [str(x) for x in (_select(cfg, "data.u80_joints") or ())]
        joint_stats = (load_u80_joint_stats(sd, spec, window, reach=reach, **kdig, **tpad)
                       if spec.name in joints else None)
        clip = _select(cfg, "data.clip")
        enc = U80Encoder(spec, u_stats, clip=None if clip is None else float(clip),
                         rot_target=float(_select(cfg, "data.rot_target")), rot_cap=float(_select(cfg, "data.rot_cap")),
                         action_frame="chunk", chunk_stats=chunk_stats, joint_stats=joint_stats)
        group = stats_group_of(spec)
        files = [stats_path(sd, spec.name) if getattr(spec, "stats_group", None) in (None, "")
                 else sd / "u80" / "groups" / f"{group}.json", chunk_stats_path(sd, group)]
        if joint_stats is not None:
            files += [joint_stats_path(sd, spec.name), joint_sidecar_dir(sd, spec.name) / "meta.json"]
        shas = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16] for p in files}
        return cls(name=spec.name, encoder=enc, stats_files=shas, window=window)

    # ---- masks ---- #
    @property
    def action_mask80(self) -> np.ndarray:
        """The chunk-frame loss mask = the dims the sampler pins (dead dims commit at exactly 0)."""
        return self.encoder.action_mask80.copy()

    @property
    def state_mask80(self) -> np.ndarray:
        return self.encoder.state_mask80.copy()

    @property
    def n_arms(self) -> int:
        return len(self.encoder._chunk_cols)

    @property
    def joint_slots(self) -> list[int]:
        """The joint action / state slots (empty for a run trained without ``data.u80_joints``)."""
        return list(getattr(self.encoder, "j_slots", [])) if self.encoder.j_dof else []

    @property
    def state_width(self) -> int | None:
        """The compact state row width ``proprio`` takes for an arm source: 10 (+ dof with joint slots)."""
        return len(STATE_ARM_NAMES) + self.encoder.j_dof if self.encoder.kind == "arm" else None

    # ---- proprio token ---- #
    def proprio(self, state_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compact state rows ``[B, Ds]`` (the source's canonical state layout, the loader's
        ``state`` row at the window base) → ``(lang_proprio [B, 80], lang_proprio_mask [B, 80])``,
        what the loader emits with ``proprio_token: u80``."""
        rows = np.asarray(state_rows, np.float32)
        if rows.ndim != 2 or (self.state_width is not None and rows.shape[1] != self.state_width):
            raise ValueError(f"{self.name}: state rows must be [B, {self.state_width or 'Ds'}]"
                             + (" (the arm row + the measured joints)" if self.joint_slots else "")
                             + f", got {rows.shape}")
        p80 = self.encoder.state(rows)
        m80 = np.broadcast_to(self.encoder.state_mask80, p80.shape).copy()
        return p80, m80

    # ---- decode ---- #
    def goals(self, a80: np.ndarray, anchors: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
        """``a80`` [B, L, 80] normalized chunk rows + per-arm anchor poses ``[(p0 [B, 3], R0 [B, 3, 3])]``
        (arm A first; the pose of the observation the plan was made from, in the source's base frame)
        → ``{"g": [B, n_arms, L, 3], "G": [B, n_arms, L, 3, 3], "A": …, "R": …, "aperture": [B, L, n_arms]}``.
        ``aperture`` is 1 = open (NaN for an arm without a live gripper slot)."""
        a80 = np.asarray(a80, np.float32)
        if a80.ndim != 3 or a80.shape[-1] != U80_DIM:
            raise ValueError(f"{self.name}: rows must be [B, L, 80], got {a80.shape}")
        rel = self.encoder.chunk_arm_goals(a80)
        if len(anchors) != len(rel):
            raise ValueError(f"{self.name}: {len(rel)} arm(s), {len(anchors)} anchor(s)")
        gs, Gs = [], []
        for (A, R), (p0, R0) in zip(rel, anchors, strict=True):
            g, G = chunk_goals_absolute(A, R, p0, R0)
            gs.append(g)
            Gs.append(G)
        return {"g": np.stack(gs, 1), "G": np.stack(Gs, 1), "A": np.stack([a for a, _ in rel], 1),
                "R": np.stack([r for _, r in rel], 1), "aperture": self.encoder.chunk_apertures(a80)}

    # ---- encode (history read) ---- #
    def context_rows(self, g: np.ndarray, G: np.ndarray, aperture: np.ndarray, p0: np.ndarray, R0: np.ndarray, *,
                     q_cmd: np.ndarray | None = None, q0: np.ndarray | None = None) -> np.ndarray:
        """The executed commands of a history window → its context action rows ``[L, 80]``, normalized exactly as
        the training loader normalizes window rows 0 … L−1 (``U80Encoder.action_window``, the offset rule).

        ``g`` [L, 3] / ``G`` [L, 3, 3]: the absolute commanded targets sent at steps base … base + L − 1 (the
        source's base frame, what DROID records as ``action.cartesian_position``); ``aperture`` [L]: the commanded
        gripper, 1 = open; ``p0`` / ``R0``: the measured pose at the window base (the anchor). A joint source also
        takes ``q_cmd`` [L, dof] (the commanded joints) and ``q0`` [dof] (the measured joints at the base). The
        per-step compact rows are rebuilt so that the loader's own ``action_window`` reproduces the training
        quantities: the state span is the base row at every step (``R_d = R0``) and row d carries
        ``Δp_d = g_d − p0`` and ``ω_d = log(G_d R0ᵀ)``, so ``A_d = (p_d − p0) + Δp_d = g_d − p0`` and
        ``R_d' = Exp(ω_d) R_d R0ᵀ = G_d R0ᵀ``, the same values the training rows hold (target − anchor), whatever
        the measured poses in between were. Single-arm offset sources only."""
        from data.action_space import matrix_to_rotvec

        enc = self.encoder
        if enc.kind != "arm" or enc.src.chunk_rule != "offset":
            raise NotImplementedError(f"{self.name}: context rows need a single-arm offset source "
                                      f"(kind {enc.kind!r}, rule {enc.src.chunk_rule!r})")
        g = np.asarray(g, np.float64)
        G = np.asarray(G, np.float64)
        ap = np.asarray(aperture, np.float64).reshape(-1)
        p0 = np.asarray(p0, np.float64).reshape(3)
        R0 = np.asarray(R0, np.float64).reshape(3, 3)
        L = g.shape[0]
        if g.shape != (L, 3) or G.shape != (L, 3, 3) or ap.shape != (L,):
            raise ValueError(f"{self.name}: context targets g {g.shape}, G {G.shape}, aperture {ap.shape} "
                             f"(want [L, 3], [L, 3, 3], [L])")
        if not (np.isfinite(g).all() and np.isfinite(G).all() and np.isfinite(ap).all()):
            raise ValueError(f"{self.name}: non-finite context targets")
        w = np.asarray(matrix_to_rotvec(G @ R0.T), np.float64)
        a = np.concatenate([g - p0, w, ap[:, None]], axis=1)                       # [L, 7] compact action rows
        s0 = np.concatenate([p0, R0[:, 0], R0[:, 1], [0.0]])                       # [10]; the gripper column is
        s = np.repeat(s0[None], L, axis=0)                                         # not read by the offset rule
        if self.joint_slots:
            if q_cmd is None or q0 is None:
                raise ValueError(f"{self.name}: joint slots {self.joint_slots[0]}-{self.joint_slots[-1]}: context "
                                 "rows need q_cmd [L, dof] and q0 [dof]")
            q_cmd = np.asarray(q_cmd, np.float64)
            q0 = np.asarray(q0, np.float64).reshape(-1)
            if q_cmd.shape != (L, enc.j_dof) or q0.shape != (enc.j_dof,):
                raise ValueError(f"{self.name}: q_cmd {q_cmd.shape} / q0 {q0.shape}, want ({L}, {enc.j_dof}) / "
                                 f"({enc.j_dof},)")
            a = np.concatenate([a, q_cmd], axis=1)
            s = np.concatenate([s, np.repeat(q0[None], L, axis=0)], axis=1)
        return enc.action_window(a, s, np.arange(L))

    def joint_deltas(self, a80: np.ndarray) -> np.ndarray:
        """``a80`` [B, L, 80] normalized chunk rows → Δq [B, L, dof] rad (float64): q_cmd_k = q_anchor + Δq_k."""
        a80 = np.asarray(a80, np.float32)
        if a80.ndim != 3 or a80.shape[-1] != U80_DIM:
            raise ValueError(f"{self.name}: rows must be [B, L, 80], got {a80.shape}")
        return self.encoder.chunk_joint_deltas(a80)

    def describe(self) -> str:
        enc = self.encoder
        files = ", ".join(f"{p} sha256 {s}" for p, s in self.stats_files.items())
        joints = f", joint slots {self.joint_slots[0]}-{self.joint_slots[-1]}" if self.joint_slots else ""
        return (f"u80 chunk goals ({enc.src.chunk_rule}, {self.n_arms} arm(s){joints}, clip {enc.clip}, window "
                f"{self.window}, live action slots {np.flatnonzero(enc.action_mask80).tolist()}): {files}")


def random_rows(source: U80ChunkSource, B: int, L: int, rng: np.random.Generator, *,
                rot_max: float = 0.5, grip_flip: float = 0.1) -> np.ndarray:
    """The random policy: ``[B, L, 80]`` normalized chunk rows with the model's mask.

    Per plan and arm: translation slots uniform in [−1, 1] (= anywhere in the chunk stats'
    q01–q99 box around the anchor), one held for each row with a small random walk; rotation =
    rot6d(Exp(ω)) with |ω| ≤ ``rot_max`` rad (an in-range relative rotation, not an arbitrary one);
    aperture ±1, flipped with probability ``grip_flip`` per row; joint slots a ramp per plan from
    Δq = 0 (the anchor joints) toward a uniform point of the joint chunk stats' q01–q99 box, plus the
    translation's small walk. Dead slots exactly 0."""
    out = np.zeros((B, L, U80_DIM), np.float32)
    enc = source.encoder
    for _a_xyz, _a_w, xs, rs, on in enc._chunk_cols:
        start = rng.uniform(-1.0, 1.0, size=(B, 1, 3))
        walk = np.cumsum(rng.normal(0.0, 0.05, size=(B, L, 3)), axis=1)
        out[..., xs] = np.clip(start + walk, -1.0, 1.0)
        if on:
            axis = rng.normal(size=(B, 1, 3))
            axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
            ang = rng.uniform(0.0, rot_max, size=(B, 1, 1)) * np.linspace(0.0, 1.0, L)[None, :, None]
            out[..., rs] = rotvec_to_rot6d((axis * ang).reshape(-1, 3)).reshape(B, L, 6)
    ap_slots = [9] if enc.kind == "arm" else [int(s) for s in enc._c["ap_slot"]]
    for s in ap_slots:
        g = np.where(rng.random((B, 1)) < 0.5, 1.0, -1.0)
        flips = np.cumprod(np.where(rng.random((B, L)) < grip_flip, -1.0, 1.0), axis=1)
        out[..., s] = g * flips
    if enc.j_dof:
        js = enc.j_slots
        sc = enc.jc_scale.astype(np.float64)
        y0 = np.where(sc > 0, 2.0 * (0.0 - enc.jc_off.astype(np.float64)) / np.where(sc > 0, sc, 1.0) - 1.0, 0.0)
        end = rng.uniform(-1.0, 1.0, size=(B, 1, len(js)))
        ramp = np.linspace(0.0, 1.0, L)[None, :, None]
        walk = np.cumsum(rng.normal(0.0, 0.05, size=(B, L, len(js))), axis=1)
        out[..., js] = np.clip(y0 + (end - y0) * ramp + walk * ramp, -1.0, 1.0)
    return np.where(enc.action_mask80, out, 0.0).astype(np.float32)


__all__ = ["U80ChunkSource", "loader_window", "random_rows"]
