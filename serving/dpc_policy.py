"""Checkpoint-backed DPC agent: current camera obs -> next ``rh*K`` actions.

Every simulator benchmark reduces to the same agent interaction: the sim hands
over per-camera frames (+ proprio state, language), the agent returns a chunk
of actions, the sim executes them open-loop and reports pass/fail. This module
owns the agent half of that loop, independent of which simulator drives it:

  * ``eval/robocasa/robocasa_benchmark.py`` calls :class:`DPCPolicy` in-process
    (RoboCasa/MuJoCo lives in this repo's venv);
  * ``scripts/serve_u80_goals.py`` exposes it over ZMQ for simulators that run
    in their own venv (RoboTwin, RoboLab; see ``eval/robolab/``).

``DPCPolicy.plan_normalized`` returns actions in the *dataset-normalized*
space the model was trained in. Mapping into a simulator's action space is a
separate, per-sim concern:

  * RoboCasa: identity (its data config uses ``normalization: none``) +
    LeRobot->HDF5 reorder, which stays in the benchmark script;
  * a per-step run whose reader normalized the actions: invert that
    normalization per action sub-key (:func:`build_action_decoder`), e.g.
    q01_q99 joints -> absolute radians, gripper untouched (raw [0, 1]);
  * a chunk-relative u80 run: ``serving/u80_chunk.py`` / ``serving/chunk_live.py``.
"""

from __future__ import annotations

import json
import logging
import os
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from serving.lang_embed import LangEmbedder
from utils.image_fit import check_image_fit

logger = logging.getLogger(__name__)


def parse_sample_kwargs(items) -> dict:
    """``--sample-kwarg KEY=VAL`` (repeatable) -> the ``sample_kwargs`` dict of
    :class:`DPCPolicy`; values are YAML-parsed (``5.0``, ``shifted_uniform``,
    ``true``). Shared by the bench and the serving verification scripts."""
    import yaml

    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--sample-kwarg expects KEY=VAL, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


# The chunk decodes DPCPolicy can be asked for. "live" (the default for a chunk run): plan_chunk_goals hands the goal
# rows to the sim worker, which converts row k from the eef pose it measures right before env.step
# (serving.chunk_live.LiveGoalExecutor). "open_loop" underestimates the arm command and runs only when named
# explicitly (smoke tests).
CHUNK_DECODES = ("live", "open_loop")


# Where the camera frames are resized to the encoder's input before the encoder. "loader": the mixture loader's own
# decode-time resize (data.lerobot_mixture.resize_frames, uint8 antialiased bilinear) to data.image_size, so the
# encoder's _ResizeAndNormalize (bilinear, no antialias) is the identity resize, as in training. "encoder": the frames
# reach the encoder as rendered. "auto" (the default): "loader" for a data.lerobot_mixture run with data.image_size
# set, else "encoder".
SERVE_RESIZES = ("auto", "loader", "encoder")
_MIXTURE_TARGET = "data.lerobot_mixture.build_loaders"


def resolve_serve_resize(cfg, mode: str | None = "auto") -> tuple[str, int | tuple[int, int] | None, str]:
    """``(mode, size, desc)`` for a run config: ``mode`` in ``("loader", "encoder")``, ``size`` the
    loader's ``data.image_size`` under ``"loader"`` (else None), ``desc`` one line for the logs.

    ``data.image_size`` as ``[H, W]`` (utils/image_fit.py): ``size`` is the tuple and the only route is
    ``"loader"`` through ``resize_exact``, because the encoder refuses any other input shape. No decode-time
    resize exists under a list, so the decode paths below do not matter; a mismatch with
    ``model.encoder.image_size``, a non-mixture target, ``"encoder"`` mode, ``crop_scale`` and cuda decode raise.

    The mixture loader resizes at decode time (``Source.sample``, data/lerobot_mixture.py): frames whose
    short side is not ``data.image_size`` go through ``resize_frames`` (shortest side -> S, uint8
    antialiased bilinear, center crop). That is the branch every CPU-torchcodec decode takes, and every
    ``crop_scale`` run. Two decode paths resize elsewhere, and ``resize_frames`` on the env's RGB frame
    does not reproduce them: ``decode_device: cuda`` without ``crop_scale`` (``gpu_resize_crop``, float)
    and an explicit ``decode_backend: pyav`` without ``crop_scale`` (swscale AREA on the YUV planes,
    ``decode_clip``). For those, ``"loader"`` raises and ``"auto"`` keeps the encoder path (with the
    reason in ``desc``). ``decode_backend: auto`` resolves to torchcodec wherever the torchcodec wheel
    finds FFmpeg."""
    from omegaconf import OmegaConf

    mode = "auto" if mode is None else str(mode)
    if mode not in SERVE_RESIZES:
        raise ValueError(f"serve_resize={mode!r} not in {SERVE_RESIZES}")
    target = str(OmegaConf.select(cfg, "data._target_") or "")
    size = OmegaConf.select(cfg, "data.image_size")
    hw = check_image_fit(size, OmegaConf.select(cfg, "model.encoder.image_size"))
    if hw is not None:
        return _resolve_exact_resize(cfg, mode, target, hw)
    mixture = target == _MIXTURE_TARGET and size is not None
    enc_desc = "encoder: frames reach the encoder as rendered, _ResizeAndNormalize resizes them (bilinear, no antialias)"
    if mode == "encoder" or (mode == "auto" and not mixture):
        return "encoder", None, enc_desc + (f" -- the mixture loader's resize to {int(size)} is OFF (A/B)"
                                            if mixture else "")
    if not mixture:
        raise ValueError(f"serve_resize='loader' reproduces the mixture loader's decode-time resize "
                         f"(data._target_ {_MIXTURE_TARGET} with data.image_size); this run has data._target_ "
                         f"{target or None!r}, data.image_size {size!r}")
    size = int(size)
    crop = OmegaConf.select(cfg, "data.crop_scale")
    dev = OmegaConf.select(cfg, "data.decode_device")
    devs = sorted({str(v) for v in OmegaConf.to_container(dev).values()} if OmegaConf.is_dict(dev)
                  else {str(dev or "cpu")})
    backend = str(OmegaConf.select(cfg, "data.decode_backend") or "auto")
    why_not = None
    if not crop and "cuda" in devs:
        why_not = (f"data.decode_device {devs} includes cuda, whose frames the loader resized with gpu_resize_crop "
                   "(float), not resize_frames")
    elif not crop and backend == "pyav":
        why_not = ("data.decode_backend pyav resized at decode time with swscale AREA on the YUV planes "
                   "(decode_clip), which the env's RGB frame cannot reproduce")
    if why_not:
        if mode == "loader":
            raise ValueError(f"serve_resize='loader': {why_not}. Pass serve_resize='encoder' to serve without it, "
                             "knowingly.")
        return "encoder", None, f"{enc_desc} -- auto: the loader's resize is NOT reproduced ({why_not})"
    return "loader", size, (f"loader: data.lerobot_mixture.resize_frames to {size}x{size} before the encoder (uint8 "
                            f"antialiased bilinear, shortest side + center crop; data.decode_backend {backend}, "
                            f"decode_device {devs}, crop_scale {crop})")


def _resolve_exact_resize(cfg, mode: str, target: str, hw: tuple[int, int]) -> tuple[str, tuple[int, int], str]:
    """``resolve_serve_resize`` under ``image_size`` ``[H, W]``. Keep the exact substring ``resize_exact to HxW ``
    (trailing space included) in the desc: log checks use it to tell this path from a center crop."""
    from omegaconf import OmegaConf

    if mode == "encoder":
        raise ValueError(f"serve_resize='encoder': data.image_size {list(hw)} has no encoder path, the encoder "
                         "normalizes only and refuses any other input shape")
    if target != _MIXTURE_TARGET:
        raise ValueError(f"data.image_size {list(hw)} is the mixture loader's exact resize (data._target_ "
                         f"{_MIXTURE_TARGET}); this run has data._target_ {target or None!r}")
    crop = OmegaConf.select(cfg, "data.crop_scale")
    if crop:
        raise ValueError(f"data.image_size {list(hw)} never crops, but data.crop_scale is {crop}")
    dev = OmegaConf.select(cfg, "data.decode_device")
    devs = sorted({str(v) for v in OmegaConf.to_container(dev).values()} if OmegaConf.is_dict(dev)
                  else {str(dev or "cpu")})
    if devs != ["cpu"]:
        raise ValueError(f"data.image_size {list(hw)} needs decode_device cpu, this run has {devs}")
    backend = str(OmegaConf.select(cfg, "data.decode_backend") or "auto")
    return "loader", hw, (f"loader: data.lerobot_mixture.resize_exact to {hw[0]}x{hw[1]} before the encoder (uint8 "
                          f"antialiased bilinear, squash, no crop; data.decode_backend {backend}, decode_device {devs})")


def is_u80_chunk(action_space, action_frame) -> bool:
    """A u80 run trained on chunk-relative arm actions (``data.action_frame: chunk``)."""
    return str(action_space or "") == "u80" and str(action_frame or "") == "chunk"


def check_u80_action_frame(action_space, action_frame, *, context_blocks: int | None = None,
                           pooled_history: bool = False, goals: bool = False) -> None:
    """Refuse to serve a u80 run trained on chunk-relative arm actions
    (``data.action_frame: chunk``) anywhere but :class:`DPCPolicy`'s memoryless read.

    Such a model emits every action of a window relative to the window's row 0
    (chunk-quantile translation, rot6d(R_j) without a gain). The chunk decoder
    (``U80Encoder.decode_chunk_lerobot12``) inverts that for the memoryless
    read, ``context_blocks=1`` without pooled history, where row 0 is the CURRENT
    observation and no past action is fed back. Every mode with an action history
    (``context_blocks > 1``, pooled history) re-feeds past chunks as context whose
    anchor would be an older frame, and the ``build_action_decoder`` path
    (``context_blocks`` None) has no chunk decode: both are refused. ``step``, or no
    ``data.action_frame`` at all, passes everywhere.

    ``goals``: a goals-mode source (DROID offset, ``serving/u80_chunk.py``) MAY be served with a pooled
    history (``pooled_history=True``, chunk-aligned ``context_blocks``): there the anchor is defined, because the
    caller (``serving.goal_server.GoalService``) re-encodes the executed commands relative to the window base
    (``U80ChunkSource.context_rows``), sends the base state as the proprio row and decodes the plan from the
    base pose, exactly the training window. A non-pooled history stays refused.
    """
    if not is_u80_chunk(action_space, action_frame):
        return
    if goals and pooled_history and context_blocks is not None:
        return
    if context_blocks is None:
        raise NotImplementedError(
            "this run was trained with data.action_space=u80, data.action_frame=chunk (chunk-relative "
            "arm actions): this serving path has no chunk decoder (it reads per-step actions). The "
            "chunk decode is wired only in DPCPolicy's memoryless read (context_blocks=1, no pooled "
            "history, chunk_source=<RoboCasa spec>). Serve a data.action_frame=step run here."
        )
    if int(context_blocks) != 1 or pooled_history:
        raise NotImplementedError(
            f"this run was trained with data.action_space=u80, data.action_frame=chunk (chunk-relative arm "
            f"actions): serving it with an action history (context_blocks={context_blocks}, "
            f"pooled_history={bool(pooled_history)}) is refused: the history re-feeds past chunks whose "
            "window row 0 (the chunk anchor) is an older frame, and that anchor handling is not designed. "
            "Use the memoryless read: context_blocks=1 without pooled history (the bench's --context-blocks 1, "
            "no --pooled-history)."
        )


def resolve_openwam_stats(cfg) -> str:
    """The OpenWAM stats dir a u80 / openwam80 run's loader normalized RoboCasa with
    (``data.openwam_stats``, else ``model.wan_pretrained.source``); a path from the
    training machine that does not exist here is remapped to ``$OPENWAM_CKPT``.
    The rule ``DPCPolicy.__init__`` applies to its own OpenWAMSpace."""
    from omegaconf import OmegaConf

    src = (OmegaConf.select(cfg, "data.openwam_stats")
           or OmegaConf.select(cfg, "model.wan_pretrained.source"))
    if src and not Path(str(src)).is_dir() and os.environ.get("OPENWAM_CKPT"):
        logger.warning("OpenWAM stats dir %s does not exist; using $OPENWAM_CKPT=%s",
                       src, os.environ["OPENWAM_CKPT"])
        src = os.environ["OPENWAM_CKPT"]
    if not src:
        raise ValueError("the OpenWAM proprio token / 80-D decode needs data.openwam_stats or "
                         "model.wan_pretrained.source (the OpenWAM ckpt dir with normalization_stats.npy "
                         "/ config.yaml)")
    return str(src)


def _is_goal_source(chunk_source: str) -> bool:
    """True when ``chunk_source`` is a u80 spec whose chunk rows decode to absolute goals from the anchor alone
    (kinds arm / bimanual, rules offset / chain / chain_xyz: serving/u80_chunk.py), False for RoboCasa
    (``robocasa_goal``, ``build_chunk_decoder``) or an unknown name (``build_chunk_decoder`` reports it)."""
    from data.oxe_specs import ALL_SPECS
    from data.u80_space import GOAL_CHUNK_RULES, u80_source

    if chunk_source not in ALL_SPECS:
        return False
    src = u80_source(chunk_source)
    return src.kind in ("arm", "bimanual") and src.chunk_rule in GOAL_CHUNK_RULES


def build_chunk_decoder(cfg, chunk_source: str, *, stats_dir: str | Path | None = None,
                        openwam_stats: str | Path | None = None, decode: str = "live"):
    """The chunk decoder of a u80 ``action_frame=chunk`` run for ONE RoboCasa source:
    ``(U80Encoder in chunk mode, description)``; ``U80Encoder.decode_chunk_lerobot12``
    maps the model's [B, L, 80] window actions to env-ready 12-D LeRobot rows.

    ``chunk_source``: the RoboCasa spec whose chunk stats de-normalize the arm slots
    (e.g. ``robocasa365_atomic`` for the atomic tasks). The model has no per-source
    input and every RoboCasa split has its own chunk stats, so this is the one choice
    the run config does not pin — it is never guessed. The stats are the run's own
    (``data.stats_dir``, or ``stats_dir`` on a machine where that path does not exist),
    read through ``load_u80_chunk_stats`` with the loader's window (max action delta
    + 1), clip and tail-pad setting, which checks the schema, window, rule and the
    source's fingerprint. The decode needs the window's action deltas to be 0 … L − 1
    (row k's predecessor is row k − 1). ``decode`` (``CHUNK_DECODES``) only names the decode in the
    description; the encoder serves both (``chunk_goal_rows`` for live, ``decode_chunk_lerobot12``)."""
    import hashlib

    from omegaconf import OmegaConf

    from data.oxe_specs import ALL_SPECS, stats_group_of
    from data.u80_space import U80Encoder, chunk_stats_path, load_u80_chunk_stats, u80_source

    if not is_u80_chunk(OmegaConf.select(cfg, "data.action_space"), OmegaConf.select(cfg, "data.action_frame")):
        raise ValueError("build_chunk_decoder: the run is not data.action_space=u80, data.action_frame=chunk")
    if decode not in CHUNK_DECODES:
        raise ValueError(f"build_chunk_decoder: decode={decode!r} not in {CHUNK_DECODES}")
    if not chunk_source or chunk_source not in ALL_SPECS:
        rc = sorted(n for n in ALL_SPECS if n.startswith("robocasa365"))
        raise ValueError(f"chunk_source={chunk_source!r}: name the RoboCasa spec whose chunk stats decode the "
                         f"actions, one of {rc} (atomic tasks: robocasa365_atomic)")
    spec = ALL_SPECS[chunk_source]
    src = u80_source(spec.name)
    if src.kind != "openwam_robocasa" or src.chunk_rule != "robocasa_goal":
        raise NotImplementedError(f"chunk_source={chunk_source!r} (kind {src.kind!r}, chunk_rule {src.chunk_rule!r}): "
                                  "the chunk decoder is wired for RoboCasa (robocasa_goal) sources only")
    deltas = [int(x) for x in (OmegaConf.select(cfg, "data.modality_configs.action.delta_indices") or ())]
    if not deltas or deltas != list(range(len(deltas))):
        raise ValueError(f"the chunk decoder needs the action deltas 0 … L−1 (row k's predecessor is row k−1); "
                         f"the run has {deltas[:4]}…{deltas[-2:]} ({len(deltas)})")
    window = len(deltas)                                # = data.lerobot_mixture.chunk_window(deltas) here
    sd = stats_dir if stats_dir is not None else OmegaConf.select(cfg, "data.stats_dir")
    if not sd:
        raise ValueError("no chunk stats dir: the run has no data.stats_dir; pass stats_dir")
    tpad = int(OmegaConf.select(cfg, "data.tail_pad_min_rows")) if OmegaConf.select(cfg, "data.tail_pad") else None
    cs = load_u80_chunk_stats(sd, spec, window, src, tail_pad_min_rows=tpad)
    clip = OmegaConf.select(cfg, "data.clip")
    enc = U80Encoder(spec, None, clip=None if clip is None else float(clip),
                     openwam_stats=openwam_stats if openwam_stats is not None else resolve_openwam_stats(cfg),
                     src=src, action_frame="chunk", chunk_stats=cs)
    p = chunk_stats_path(sd, stats_group_of(spec))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    how = ("live (the sim worker's measured eef pose before every env step)" if decode == "live"
           else "open loop (too small on RoboCasa: smoke tests only)")
    desc = (f"chunk decode ({src.chunk_rule}, {how}): {chunk_source} chunk stats {p} sha256 {sha[:16]} "
            f"(window {window}, clip {enc.clip}, built {cs.get('created')} at {cs.get('git_sha')})")
    return enc, desc


def pick_checkpoint(run_dir: Path) -> Path:
    """Latest checkpoint whose metadata.json exists (written last -> complete)."""
    cands = sorted(
        run_dir.glob("checkpoint-*"),
        key=lambda p: int(p.name.rsplit("-", 1)[-1]),
        reverse=True,
    )
    for c in cands:
        if (c / "metadata.json").is_file():
            return c
    raise FileNotFoundError(f"no complete checkpoint-* under {run_dir}")


class DPCPolicy:
    """Rebuild a trained DPC model from its Hydra run dir and plan with it.

    The model is instantiated from the run dir's ``.hydra/config.yaml`` (NOT
    the base configs — num_frames / use_fa4 / encoder differ per run) and the
    checkpoint's ``model.safetensors`` is loaded strict. Planning:

      * observations: raw uint8 HWC frames per model camera (resized as
        ``serve_resize`` says, /255 and ImageNet norm in the encoder); each
        current frame is encoded once
        (T=1) and its features passed to ``sample()`` as ``z_clean``;
      * ``context_blocks=1`` (default): only z_0 conditions the rollout
        (open_loop mode, memoryless); the shape-only action input is zeros;
      * ``context_blocks>1``: the last ≤ctx-1 observed frames + the chunks
        executed between them are pinned as the clean context prefix
        (teacher-forcing layout) — per-env rolling history keyed by
        ``env_ids``, reset via :meth:`reset_env` at episode boundaries;
      * the batch is padded to a constant ``pad_batch`` (replicating the last
        row) so torch.compile sees one shape; padded rows are sliced off;
      * language (``model.lang_cond != "none"``): each obs may
        carry ``"lang"``, the episode instruction as text; a
        :class:`LangEmbedder` (``serving/lang_embed.py``) turns it into the
        loader's tensors (cache lookup, live T5 / umT5 fallback) — under
        ``adaln`` the pooled ``lang_pooled`` / ``lang_valid`` that ``sample()``
        applies at every AdaLN site, under ``xattn`` (the Wan transition) the
        per-token ``lang_tokens`` [B, lang_max_tokens, D] / ``lang_mask`` /
        ``lang_valid`` that every block cross-attends. A language-conditioned
        checkpoint REFUSES to run without an embedder unless
        ``unconditional=True`` is passed explicitly — otherwise the null
        instruction (adaln's learned null / Wan's all-zero text) would be
        evaluated in silence.

    Args:
        run_dir:    Hydra run dir with ``.hydra/config.yaml`` + ``checkpoint-*/``.
        checkpoint: explicit checkpoint dir (default: latest complete).
        ema:        fold EMA weights (``custom_checkpoint_0.pkl``) into the model.
        rh:         receding horizon in model action chunks, 1..T-1.
        num_steps:  Euler steps per block (trainer eval uses 16).
        bf16:       sample under bf16 autocast (training used bf16).
        weights_bf16: additionally cast the PARAMETERS to bf16 after the
            strict load (buffers such as RoPE tables and norm stats stay fp32).
            Halves the resident weights, for large models on small GPUs. Off by
            default.
        compile_step: torch.compile the per-block incremental decode
            (``transition.forward_step``). NOT bit-identical to eager (kernel
            reduction order), so success rates move within sampling noise; do
            not mix on/off within one comparison.
        pad_batch:  constant batch size to pad to (default: no padding).
        context_blocks: max observed context blocks H (frames) conditioning
            each plan; 1 = memoryless z_0-only (default). Requires rh == 1
            when > 1 (history frames are collected at replan boundaries,
            which only match the training frame stride at one chunk/plan).
        lang:       :class:`~serving.lang_embed.LangEmbedder` for
            language-conditioned checkpoints (``adaln`` / ``xattn``;
            ``incontext`` is not wired; ignored, with a note, when the model
            has ``lang_cond="none"``). Under ``xattn`` its caches must carry
            token states (``tokens.npy``).
        unconditional: run a language-conditioned checkpoint on its learned
            null instruction on purpose (no embedder). Default False → a
            language-conditioned checkpoint without ``lang`` raises.
        chunk_source: (u80 ``data.action_frame=chunk`` runs only, required
            there) the RoboCasa spec whose chunk stats decode the arm actions,
            e.g. ``robocasa365_atomic`` (:func:`build_chunk_decoder`). Such a run
            is served memoryless only (``context_blocks=1``, no pooled history),
            through the inverse of the ``robocasa_goal`` chunk rule. Given for
            any other run, it raises.
        chunk_stats_dir: the stats dir holding ``u80/chunk/<group>.json`` when
            the run's ``data.stats_dir`` does not exist on this machine.
        chunk_decode: (chunk runs only; given for a step run it raises)
            ``"live"`` (the default):
            :meth:`plan_chunk_goals` returns each env's goal rows and the sim
            worker converts row k from the eef pose it measures right before
            that env step (``serving.chunk_live.LiveGoalExecutor``);
            :meth:`plan_normalized` then raises, since no executable arm command
            exists at plan time. ``"open_loop"``: :meth:`plan_normalized` returns
            the open-loop inverse, whose arm command is too small on RoboCasa
            arm-mode rows: smoke tests only, never closed-loop numbers.
        serve_resize: ``"auto"`` (default, None too), ``"loader"`` or
            ``"encoder"`` (:func:`resolve_serve_resize`). ``"loader"`` resizes
            every camera frame to the run's ``data.image_size`` with the mixture
            loader's own ``resize_frames`` before the encoder (after the
            ``crop_scale`` center crop), as the loader did in training; auto
            picks it for ``data.lerobot_mixture`` runs. ``"encoder"`` = the
            encoder's own bilinear resize, no antialias.
    """

    # Chunk decode: set in __init__ for a chunk run; the class default keeps
    # the step path (and instances built without __init__, e.g. test stubs) on None.
    chunk_decoder = None
    chunk_decode: str | None = None
    chunk_decode_desc: str | None = None
    goal_source = None                   # serving.u80_chunk.U80ChunkSource in "goals" mode
    # Serving resize (resolve_serve_resize): set in __init__; the class default is the encoder's own
    # resize, so instances built without __init__ (test stubs) keep it.
    serve_resize: str = "encoder"
    serve_resize_size: int | tuple[int, int] | None = None   # a tuple = image_size [H, W], resize_exact
    serve_resize_desc: str | None = None

    def __init__(
        self,
        run_dir: str | Path,
        checkpoint: str | Path | None = None,
        *,
        ema: bool = False,
        device: str | torch.device = "cuda",
        rh: int = 1,
        num_steps: int = 16,
        bf16: bool = False,
        weights_bf16: bool = False,
        compile_step: bool = False,
        pad_batch: int | None = None,
        context_blocks: int = 1,
        sample_kwargs: dict | None = None,
        lang: LangEmbedder | None = None,
        unconditional: bool = False,
        model_overrides: Sequence[str] | None = None,
        pooled_history: bool = False,
        pin_masked_actions: bool = True,
        chunk_source: str | None = None,
        chunk_stats_dir: str | Path | None = None,
        chunk_decode: str | None = None,
        serve_resize: str | None = None,
    ) -> None:
        import hydra.utils
        from omegaconf import OmegaConf
        from utils.checkpoint import load_run_config
        from safetensors.torch import load_file

        self.run_dir = Path(run_dir).resolve()
        cfg_path = self.run_dir / ".hydra" / "config.yaml"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"{cfg_path} not found — pass a Hydra run dir")
        # NOTE: never resolve the full config — trainer.run_name uses the
        # Hydra-only ${now:} resolver. Subtree access (cfg.model/cfg.data) is safe.
        self.cfg = load_run_config(cfg_path)
        # Dotlist overrides applied to cfg.model before instantiate — for
        # machine-specific paths saved in the run config (e.g. the DINOv3 init
        # file under encoder.backbone_weights, which strict load overwrites
        # anyway). Never for anything that changes the architecture.
        if model_overrides:
            self.cfg.model = OmegaConf.merge(
                self.cfg.model, OmegaConf.from_dotlist(list(model_overrides)))
        # Chunk-relative u80 actions: decoded in the memoryless read only
        # (build_chunk_decoder); every history mode is refused. The gate and the
        # decoder (stats checks) run before the (slow) model load.
        _space = OmegaConf.select(self.cfg, "data.action_space")
        _frame = OmegaConf.select(self.cfg, "data.action_frame")
        check_u80_action_frame(_space, _frame, context_blocks=context_blocks, pooled_history=pooled_history,
                               goals=bool(chunk_source) and _is_goal_source(str(chunk_source)))
        # A non-RoboCasa chunk source (DROID offset, bimanual chain) decodes to absolute goals at plan
        # time from the anchor alone (serving/u80_chunk.py): "goals" mode, no OpenWAMSpace, the source's
        # own proprio token and sampler mask.
        self.goal_source = None
        if is_u80_chunk(_space, _frame) and chunk_source and _is_goal_source(chunk_source):
            from serving.u80_chunk import U80ChunkSource

            if chunk_decode not in (None, "goals"):
                raise ValueError(f"chunk_source={chunk_source!r} decodes to absolute goals (chunk_decode='goals'), "
                                 f"not {chunk_decode!r}")
            self.goal_source = U80ChunkSource.from_run_cfg(self.cfg, chunk_source, stats_dir=chunk_stats_dir)
            self.chunk_decode = "goals"
            self.chunk_decode_desc = self.goal_source.describe()
            print(f"[dpc_policy] {self.chunk_decode_desc}")
        elif is_u80_chunk(_space, _frame):
            if not chunk_source:
                raise ValueError(
                    "this run was trained with data.action_frame=chunk: pass chunk_source=<the RoboCasa "
                    "spec whose chunk stats decode the actions> (bench: --chunk-source robocasa365_atomic for "
                    "the atomic tasks). The model has no per-source input, so it is never guessed.")
            if chunk_decode is None:
                chunk_decode = "live"
            if chunk_decode not in CHUNK_DECODES:
                raise ValueError(
                    f"chunk_decode={chunk_decode!r} not in {CHUNK_DECODES}: 'live' (default) = the sim worker "
                    "converts each goal row from the eef pose measured before every env step; 'open_loop' = the "
                    "plan-time inverse, which is not usable for evaluation (its arm command is too small on RoboCasa "
                    "arm-mode rows), smoke tests only.")
            if chunk_decode == "open_loop":
                logger.warning("chunk_decode='open_loop': the open-loop chunk decode underestimates the arm command "
                               "on arm-mode rows; smoke tests only, never closed-loop numbers")
            self.chunk_decode = chunk_decode
            self.chunk_decoder, self.chunk_decode_desc = build_chunk_decoder(
                self.cfg, chunk_source, stats_dir=chunk_stats_dir, decode=chunk_decode)
            print(f"[dpc_policy] {self.chunk_decode_desc}")
        elif chunk_source is not None or chunk_stats_dir is not None or chunk_decode is not None:
            raise ValueError(f"chunk_source={chunk_source!r} / chunk_stats_dir={chunk_stats_dir!r} / "
                             f"chunk_decode={chunk_decode!r} given, but the run is data.action_space={_space!r}, "
                             f"data.action_frame={_frame!r}: no chunk decode")
        # The loader's decode-time resize for mixture runs (resolved before the slow model load).
        self.serve_resize, self.serve_resize_size, self.serve_resize_desc = resolve_serve_resize(
            self.cfg, serve_resize)
        print(f"[dpc_policy] serve resize: {self.serve_resize_desc}")

        ckpt = Path(checkpoint) if checkpoint else pick_checkpoint(self.run_dir)
        self.checkpoint_dir = ckpt
        self.step = json.loads((ckpt / "metadata.json").read_text())["step"]

        self.device = torch.device(device)
        model = hydra.utils.instantiate(self.cfg.model)
        lattice = getattr(model, "lattice_line", lambda: None)()
        if lattice:
            print(f"[dpc_policy] {lattice}")   # must match the training log's line: no tensor carries grid or stride
        state = load_file(ckpt / "model.safetensors")
        model.load_state_dict(state, strict=True)
        if ema:
            ema_path = ckpt / "custom_checkpoint_0.pkl"
            if not ema_path.is_file():
                raise FileNotFoundError(f"ema requested but {ema_path} does not exist")
            ema_sd = torch.load(ema_path, map_location="cpu", weights_only=False)
            model.load_state_dict(
                {k[len("module."):]: v for k, v in ema_sd.items() if k != "n_averaged"},
                strict=True,
            )
        self.ema = ema
        if weights_bf16:
            # Modules the forward runs with autocast OFF stay fp32: the Wan
            # time MLPs (models/wan/transition.py `_time`, upstream asserts
            # fp32 time embeddings), which are small next to the blocks.
            keep_fp32 = {"time_embedding", "time_projection"}
            with torch.no_grad():
                for name, mod in model.named_modules():
                    if keep_fp32 & set(name.split(".")):
                        continue
                    for prm in mod.parameters(recurse=False):
                        prm.data = prm.data.to(torch.bfloat16)
        self.weights_bf16 = weights_bf16
        self.model = model.eval().to(self.device)
        self.lang_cond, self.lang = self._resolve_lang(model, lang, unconditional)
        # Extra ``sample()`` kwargs: the sampler knobs a checkpoint was trained
        # with, e.g. shifted grids {"tau_grid": "shifted_uniform",
        # "tau_grid_a": "shifted_uniform", "tau_shift_alpha_a": 5.0}.
        # Validated by sample() itself.
        self.sample_kwargs = dict(sample_kwargs or {})
        # A model with the OpenWAM proprio token takes the 19-D compact proprio
        # as an extra text token and, at action_dim 80, speaks the unified 80-D
        # action space. ``data.openwam_space.OpenWAMSpace`` (the loader's own
        # conversions) maps the harness's 16-D state in and the 80-D action back
        # to the 12-D LeRobot order.
        self.openwam_space = None
        self.openwam_decode = False
        self.model_action_dim = int(model.action_dim)
        # The proprio token and the 80-D decode are separate: a model with the
        # token always gets the space; an 80-D model WITHOUT it gets the decode
        # when its run's data spoke the unified space.
        self.openwam_proprio = getattr(model, "lang_proprio", None) is not None
        data_space = str(OmegaConf.select(self.cfg, "data.action_space") or "")
        if self.goal_source is None and (
                self.openwam_proprio or (self.model_action_dim == 80 and data_space in ("openwam80", "u80"))):
            from data.openwam_space import OpenWAMSpace

            # the stats the loader normalized with (data.openwam_stats) before
            # the pretrained source; a path from the training machine is
            # remapped to $OPENWAM_CKPT
            src = (OmegaConf.select(self.cfg, "data.openwam_stats")
                   or OmegaConf.select(self.cfg, "model.wan_pretrained.source"))
            if src and not Path(str(src)).is_dir() and os.environ.get("OPENWAM_CKPT"):
                logger.warning("OpenWAM stats dir %s does not exist; using $OPENWAM_CKPT=%s",
                               src, os.environ["OPENWAM_CKPT"])
                src = os.environ["OPENWAM_CKPT"]
            if not src:
                raise ValueError("the OpenWAM proprio token / 80-D decode needs data.openwam_stats or "
                                 "model.wan_pretrained.source (the OpenWAM ckpt dir with normalization_stats.npy "
                                 "/ config.yaml)")
            self.openwam_space = OpenWAMSpace(src)
            self.openwam_decode = self.model_action_dim == 80
        # The 80-D model's live action dims for sample(action_mask=...): the
        # unused dims ride their forward-process path τ·ε0 and commit at exactly
        # 0 (OpenWAM's sampler rule), so neither the next Euler step nor the
        # history buffers (last_model_actions / _chunks) ever see the
        # unconstrained velocity of those dims. The loader's mask for this space
        # is the same OpenWAMSpace.action_mask80. False = no pinning.
        self.pin_masked_actions = bool(pin_masked_actions)
        self._action_live = (
            torch.from_numpy(self.openwam_space.action_mask80.copy()).to(self.device)
            if self.pin_masked_actions and self.openwam_decode else None
        )
        if self.goal_source is not None:
            # goals mode: the sampler pins the source's own chunk loss mask (the loader's
            # action_mask for this source); the model must speak u80 (80-D)
            if self.model_action_dim != 80:
                raise ValueError(f"chunk goals need an 80-D u80 model, got model.action_dim={self.model_action_dim}")
            self._action_live = (torch.from_numpy(self.goal_source.action_mask80).to(self.device)
                                 if self.pin_masked_actions else None)

        self.num_frames = model.num_frames
        # A temporally pooled encoder (temporal_pool=mean, group g) makes
        # every latent frame t >= 1 the mean of g raw observations; the history
        # protocol feeds single observations one chunk apart, which is not that
        # cadence. Memoryless (context_blocks=1) encodes one frame -> one latent
        # frame and is exact; anything else is refused rather than pooled wrongly.
        _enc = getattr(model, "encoder", None)
        self.pooled_history = bool(pooled_history)
        if self.pooled_history:
            self._check_pooled_history(model, rh, context_blocks)
        elif int(getattr(_enc, "temporal_group", 1) or 1) > 1 and int(context_blocks) > 1:
            raise ValueError(
                f"context_blocks={context_blocks} is not supported for a temporally pooled encoder "
                f"(temporal_pool={getattr(_enc, 'temporal_pool', None)!r}, temporal_group="
                f"{getattr(_enc, 'temporal_group', None)}): use context_blocks=1 (memoryless)"
            )
        self.action_chunk_size = model.action_chunk_size
        # the EXPORTED action width: 12 (LeRobot order) when the OpenWAM
        # decoder is active, else the model's
        self.action_dim = 12 if self.openwam_decode else int(model.action_dim)
        self.state_dim = int(getattr(model, "state_dim", 0))
        self.cameras = list(model.cameras)
        # Eval-side center crop: mirror the run's train-time random crop
        # (data.crop_scale) with the deterministic center crop, matching the
        # val loader. None → full frame.
        cs = OmegaConf.select(self.cfg, "data.crop_scale")
        self.crop_scale = float(cs) if cs else None
        if not 1 <= rh <= self.num_frames - 1:
            raise ValueError(f"rh must be in [1, {self.num_frames - 1}] (T={self.num_frames})")
        if context_blocks > 1 and rh != 1 and not self.pooled_history:
            raise ValueError(
                "context_blocks > 1 requires rh == 1: history frames are "
                "collected at replan boundaries, which only match the "
                "training frame stride at one chunk per plan"
            )
        if not 1 <= context_blocks <= self.num_frames - rh:
            raise ValueError(
                f"context_blocks must be in [1, {self.num_frames - rh}] "
                f"(T={self.num_frames}, rh={rh})"
            )
        self.rh = rh
        self.chunk_len = rh * self.action_chunk_size
        if self.goal_source is not None and self.chunk_len > self.goal_source.window:
            raise ValueError(f"rh*K = {self.chunk_len} actions per plan exceed the chunk window "
                             f"{self.goal_source.window} the stats were built for")
        if self.chunk_decoder is not None:
            # the decode replaces the 80-D OpenWAM decode's arm columns; the sampler's
            # pinned dims (OpenWAMSpace.action_mask80) must be the chunk loss mask
            dec = self.chunk_decoder
            if not self.openwam_decode:
                raise ValueError("a data.action_frame=chunk run needs the 80-D OpenWAM decode path "
                                 f"(model.action_dim={self.model_action_dim}, data.action_space={data_space!r})")
            if not np.array_equal(dec.action_mask80, self.openwam_space.action_mask80):
                raise ValueError("the chunk-frame action mask differs from OpenWAMSpace.action_mask80 (the dims the "
                                 f"sampler pins): chunk {np.flatnonzero(dec.action_mask80).tolist()} vs step "
                                 f"{np.flatnonzero(self.openwam_space.action_mask80).tolist()}")
            for k in ("min", "max"):
                if not np.array_equal(dec.space.maps["action_stats"][k], self.openwam_space.maps["action_stats"][k]):
                    raise ValueError(f"the chunk decoder's OpenWAM action stats ({k}) differ from the policy's")
            if dec.chunk_window is not None and self.chunk_len > dec.chunk_window:
                raise ValueError(f"rh*K = {self.chunk_len} actions per plan exceed the chunk window "
                                 f"{dec.chunk_window} the stats were built for")
        # frames_per_block: the model's AR unit is a C-frame chunk;
        # rh frames off a multiple of C sample a PARTIAL chunk (well-defined,
        # warned once by sample()). Say so here too, where rh is chosen.
        fpb = int(getattr(self.model, "frames_per_block", 1) or 1)
        if fpb > 1 and rh % fpb != 0:
            logger.warning(
                "rh=%d is not a multiple of the model's frames_per_block=%d: "
                "each plan samples a partial last chunk (rh=%d would be one "
                "full chunk).", rh, fpb, fpb,
            )
        if fpb > 1 and (context_blocks - 1) % fpb != 0 and not self.pooled_history:
            logger.warning(
                "context_blocks=%d is not a chunk boundary under the model's "
                "frames_per_block=%d (boundaries are 1 + c*C): once the history "
                "is full, every plan denoises a partial first chunk beside clean "
                "same-chunk context frames. No history protocol is chunk-aligned "
                "(history needs rh == 1 < C); the aligned protocol is memoryless "
                "context_blocks=1 with rh a multiple of %d.", context_blocks, fpb, fpb,
            )
        self.num_steps = num_steps
        self.bf16 = bf16
        self.compile_step = bool(compile_step)
        if self.compile_step:
            # The decode sees ~2·T distinct (L_new, kv_len) shapes across
            # warm-up H values and block indices, above dynamo's default
            # cache_size_limit of 8, which would silently fall back to eager
            # for the overflow shapes. Raise it before the first plan.
            torch._dynamo.config.cache_size_limit = max(
                torch._dynamo.config.cache_size_limit, 32
            )
            self.model.transition.forward_step = torch.compile(
                self.model.transition.forward_step, dynamic=False
            )
        self.pad_batch = pad_batch
        self.context_blocks = context_blocks

        # Per-env rolling history (context_blocks > 1), keyed by the caller's
        # stable env id: encoded features of the last ≤ctx-1 observed frames,
        # the ≤ctx-1 commanded chunks executed between/after them, and (when
        # state_dim > 0) the raw state observed at each of those frames.
        self._feats: dict[int, deque[torch.Tensor]] = {}
        self._chunks: dict[int, deque[torch.Tensor]] = {}
        self._states: dict[int, deque[torch.Tensor]] = {}

    @staticmethod
    def _resolve_lang(
        model, lang: LangEmbedder | None, unconditional: bool
    ) -> tuple[str, LangEmbedder | None]:
        """``(model.lang_cond, embedder-or-None)`` with the safety gate: a
        language-conditioned model needs an embedder or an explicit
        ``unconditional=True``. Served variants: ``adaln`` (pooled vector)
        and ``xattn`` (per-token states — the embedder's caches must carry
        ``tokens.npy``, like the training loader's); ``incontext`` is not
        wired. ``wan`` is dpc.py's alias of ``xattn``."""
        lang_cond = str(getattr(model, "lang_cond", "none") or "none")
        if lang_cond == "wan":
            lang_cond = "xattn"
        if lang_cond == "none":
            if lang is not None:
                print("[dpc_policy] model.lang_cond=none — the LangEmbedder is not used")
            return lang_cond, None
        if lang is None:
            if not unconditional:
                raise ValueError(
                    f"language-conditioned checkpoint (model.lang_cond={lang_cond!r}) but no "
                    "LangEmbedder given: pass lang=LangEmbedder.from_run_cfg(cfg, ...) "
                    "(serving/lang_embed.py), or unconditional=True to evaluate the learned "
                    "null instruction ON PURPOSE"
                )
            null = "all-zero text" if lang_cond == "xattn" else "learned null instruction"
            print(f"[dpc_policy] WARNING: lang_cond={lang_cond!r} run UNCONDITIONAL "
                  f"({null}) — results are not the trained policy's")
            return lang_cond, None
        if lang_cond not in ("adaln", "xattn"):
            raise NotImplementedError(
                f"serving lang_cond={lang_cond!r} is not wired; "
                "pass unconditional=True to run the null condition"
            )
        want = int(getattr(model, "lang_dim", 0))
        if lang.dim is not None and lang.dim != want:
            raise ValueError(f"LangEmbedder d_model {lang.dim} != model.lang_dim {want}")
        if lang_cond == "xattn":
            if int(getattr(model, "lang_max_tokens", 0)) <= 0:
                raise ValueError("lang_cond='xattn' model without lang_max_tokens > 0")
            if not getattr(lang, "has_tokens", False):
                raise ValueError(
                    "lang_cond='xattn' needs per-token states but the LangEmbedder's language "
                    "caches are pooled-only (no tokens.npy) — recompute them without --pooled-only"
                )
        return lang_cond, lang

    def _check_pooled_history(self, model, rh: int, context_blocks: int) -> None:
        """Pooled-encoder history: chunk-aligned only. A context of H
        latent frames is ``1 + (H-1)·g`` raw frames at stride ``K / g`` env
        steps plus the ``(H-1)·K`` actions executed across them — the training
        window's own layout (latent frame 0 = one raw frame, then groups of g).
        The caller (the bench) keeps the per-env buffer and passes it as
        ``obs["window"]``; see :meth:`plan_normalized`."""
        enc = model.encoder
        g = int(getattr(enc, "temporal_group", 1) or 1)
        C = int(getattr(model, "frames_per_block", 1) or 1)
        K = int(model.action_chunk_size)
        if g < 2 or K % g != 0:
            raise ValueError(f"pooled_history needs a temporally pooled encoder with K % g == 0 (g={g}, K={K})")
        if (context_blocks - 1) % C != 0 or rh % C != 0 or context_blocks < 1:
            raise ValueError(
                f"pooled_history is chunk-aligned only: context_blocks - 1 and rh must be "
                f"multiples of frames_per_block={C} (got context_blocks={context_blocks}, rh={rh})")
        if context_blocks + rh > int(model.num_frames):
            raise ValueError(f"context_blocks + rh = {context_blocks + rh} > T = {model.num_frames}")
        if int(getattr(model, "state_dim", 0)) > 0:
            raise NotImplementedError("pooled_history with state tokens is not wired")
        self.hist_stride = K // g                       # env steps between raw frames
        self.hist_raw_frames = 1 + (context_blocks - 1) * g
        self.hist_steps = (context_blocks - 1) * K      # env steps spanned by the context

    def _proprio_mask80(self, B: int) -> torch.Tensor:
        """``lang_proprio_mask`` [B, 80] for a ``model.lang_proprio_mask``
        checkpoint (u80): RoboCasa's live state dims in the unified
        space — what the u80 loader's openwam_robocasa adapter emitted for
        every RoboCasa sample (``state_mask80[space.state_dst_index] = True``,
        data/u80_space.py) — never an all-ones mask, which would tell the
        model every dead dim is a live zero."""
        m = np.zeros(int(self.model.lang_proprio_dim), dtype=bool)
        m[self.openwam_space.state_dst_index] = True
        return torch.from_numpy(m)[None].repeat(B, 1).to(self.device)

    def _lang_batch(
        self, obs_list: list[dict[str, np.ndarray]]
    ) -> dict[str, torch.Tensor] | None:
        """Per-obs ``"lang"`` text → the ``sample()`` language kwargs, batch
        axis first — adaln: ``lang_pooled`` [B, D] fp16 + ``lang_valid`` [B];
        xattn: ``lang_tokens`` [B, L, D] fp16 + ``lang_mask`` [B, L] +
        ``lang_valid`` [B] with L = ``model.lang_max_tokens`` — or None when
        the model takes no language / runs unconditional. An obs without the
        key (or an empty string) is the null condition for that row, exactly
        like an empty task string in training."""
        if self.lang is None:
            return None
        texts = [o.get("lang") for o in obs_list]
        if self.lang_cond == "xattn":
            tokens, mask, valid = self.lang.embed_tokens(texts, int(self.model.lang_max_tokens))
            return {"lang_tokens": tokens, "lang_mask": mask, "lang_valid": valid}
        pooled, valid = self.lang.embed(texts)
        return {"lang_pooled": pooled, "lang_valid": valid}

    def reset_env(self, env_id: int) -> None:
        """Drop ``env_id``'s rolling history (call at every episode reset)."""
        self._feats.pop(env_id, None)
        self._chunks.pop(env_id, None)
        self._states.pop(env_id, None)

    def _encode(self, obs_list: list[dict[str, np.ndarray]]) -> torch.Tensor:
        """Encode the B current frames once (T=1) -> ``[B, N, D]`` features.

        Encoding a single frame here — instead of the frame replicated to T
        positions inside ``sample()`` — is what lets history mode reuse past
        features and memoryless mode skip the redundant x10 encode.
        """
        return self._encode_arrays(
            {cam: np.stack([o[cam] for o in obs_list])[:, None] for cam in self.cameras}
        )[:, 0]

    def loader_resize(self, arr: np.ndarray) -> np.ndarray:
        """``[n, T, H, W, 3]`` uint8 -> ``[n, T, S, S, 3]`` (S = ``serve_resize_size``, the run's
        ``data.image_size``; a tuple gives ``resize_exact``'s ``[n, T, *size, 3]``, whatever the frames'
        own shape) with the mixture loader's own branch (``Source.sample``,
        data/lerobot_mixture.py): ``center_crop`` when the short side already is S (the decoder
        scaled it), else ``resize_frames`` (uint8 antialiased bilinear shortest side + center crop)
        on the frames as a contiguous ``[L, H, W, 3]`` stack, the layout the loader hands it. Each
        frame's result is independent of the stack it rides in. Imported here: the loader module
        pulls av / pandas / pyarrow."""
        from data.lerobot_mixture import center_crop, resize_exact, resize_frames

        n, T, H, W, C = arr.shape
        if isinstance(self.serve_resize_size, tuple):
            hw = self.serve_resize_size
            flat = np.ascontiguousarray(arr).reshape(n * T, H, W, C)
            return np.ascontiguousarray(resize_exact(flat, hw)).reshape(n, T, *hw, C)
        S = int(self.serve_resize_size)
        flat = np.ascontiguousarray(arr).reshape(n * T, H, W, C)
        out = center_crop(flat, S) if min(H, W) == S else resize_frames(np.ascontiguousarray(flat), S)
        return np.ascontiguousarray(out).reshape(n, T, S, S, C)

    def _encode_arrays(self, frames: dict[str, np.ndarray]) -> torch.Tensor:
        """``{cam: [B, T, H, W, 3] uint8}`` -> ``[B, T_lat, N, D]``: one
        ``model.encoder`` call over the T raw frames, so a temporally pooled
        encoder pools (and norms) exactly as in training."""
        B = next(iter(frames.values())).shape[0]
        n = max(B, self.pad_batch or 0)  # constant encoder batch shape
        video = []
        for cam in self.cameras:
            arr = frames[cam]
            if n > B:
                arr = np.concatenate([arr, np.repeat(arr[-1:], n - B, axis=0)])
            if arr.dtype != np.uint8:
                raise TypeError(
                    f"{cam}: expected uint8 HWC frames, got {arr.dtype} — the "
                    f"encoder skips /255 for float inputs, silently shifting scale"
                )
            if self.crop_scale:  # deterministic center crop (= val loader)
                H, W = arr.shape[2:4]
                ch = max(1, round(H * self.crop_scale))
                cw = max(1, round(W * self.crop_scale))
                top, left = (H - ch) // 2, (W - cw) // 2
                arr = arr[:, :, top : top + ch, left : left + cw]
            if self.serve_resize == "loader":   # the mixture loader's resize (after its crop, as there)
                arr = self.loader_resize(arr)
            t = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 1, 4, 2, 3)  # [n,T,3,H,W]
            video.append(t.to(self.device))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            feats = self.model.encoder(video)                       # [n,T_lat,N,D]
        return feats[:B]

    def _plan_bucket(
        self,
        z_ctx: torch.Tensor,
        a_ctx: torch.Tensor | None,
        s_ctx: torch.Tensor | None = None,
        lang: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Sample ``rh`` chunks for one same-H sub-batch.

        ``z_ctx`` ``[b, H, N, D]``: clean context frame features, oldest ->
        current; ``a_ctx`` ``[b, H-1, K, adim]``: the chunks executed between
        them (``None`` iff H == 1); ``s_ctx`` ``[b, H, state_dim]`` (iff the
        model has ``state_dim > 0``): the RAW state observed at each context
        frame, oldest -> current — the model normalizes internally. Only the
        states of frames [0, H-1) are read (clean context-chunk pins); the
        current frame's state enters the model on the NEXT replan as history.
        ``lang``: the rows' ``sample()`` language kwargs from
        :meth:`_lang_batch` (batch axis first; None = no language /
        unconditional).
        Returns ``[b, rh, K, adim]`` on device.
        """
        T, K, adim = self.num_frames, self.action_chunk_size, self.model_action_dim
        b, H = z_ctx.shape[0], z_ctx.shape[1]
        n = max(b, self.pad_batch or 0)
        if n > b:  # pad by replicating the last row; sliced off below
            z_ctx = torch.cat([z_ctx, z_ctx[-1:].expand(n - b, -1, -1, -1)])
            if a_ctx is not None:
                a_ctx = torch.cat([a_ctx, a_ctx[-1:].expand(n - b, -1, -1, -1)])
            if s_ctx is not None:
                s_ctx = torch.cat([s_ctx, s_ctx[-1:].expand(n - b, -1, -1)])
        lang_kw: dict[str, torch.Tensor | None] = dict.fromkeys(
            ("lang_pooled", "lang_valid", "lang_tokens", "lang_mask"))
        if lang is not None:
            for k, v in lang.items():
                if n > b:  # padded rows replicate the last row, like the frames
                    v = torch.cat([v, v[-1:].expand(n - b, *v.shape[1:])])
                lang_kw[k] = v
        # slots >= H are never read in open_loop mode — filled purely for shape
        z_clean = torch.cat(
            [z_ctx, z_ctx[:, -1:].expand(-1, T - H, -1, -1)], dim=1
        )
        action = torch.zeros(n, (T - 1) * K, adim, device=self.device)
        if a_ctx is not None:
            action[:, : (H - 1) * K] = a_ctx.reshape(n, (H - 1) * K, adim)
        state = None
        if self.state_dim > 0:
            if s_ctx is None:
                raise ValueError("model has state_dim > 0 — obs must carry 'state'")
            state = torch.cat(
                [s_ctx, s_ctx[:, -1:].expand(-1, T - H, -1)], dim=1
            )  # slots >= H shape-only, like z_clean
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            out = self.model.sample(
                None, action, mode="open_loop", num_steps=self.num_steps,
                num_blocks=self.rh, n_context_blocks=H, z_clean=z_clean,
                state=state, action_mask=self._action_live, **lang_kw, **self.sample_kwargs,
            )
        # chunk index = block index - 1; blocks beyond H-1+rh are pure noise —
        # slicing exactly [H-1 : H-1+rh] is mandatory. (a_pred is already
        # action-only when state_dim > 0 — sample() slices the state part off.)
        return out["a_pred"][:b, H - 1 : H - 1 + self.rh]

    @torch.no_grad()
    def _plan_pooled(self, obs_list: list[dict]) -> np.ndarray:
        """Pooled-history planning. A row with ``obs["window"]`` =
        ``{"frames": {cam: [hist_raw_frames, H, W, 3] u8, oldest -> current},
        "actions": [hist_steps, model_adim] (model space, the executed steps),
        "state0": [16] (the state at the window's first frame)}`` plans from H =
        context_blocks latent frames; a row without it plans memoryless (H=1,
        current frame + current state), like the training window at base 0."""
        B = len(obs_list)
        K, adim, H = self.action_chunk_size, self.model_action_dim, self.context_blocks
        lang = self._lang_batch(obs_list)
        state0 = []
        for o in obs_list:
            w = o.get("window")
            st = w["state0"] if w is not None else o.get("state")
            if self.openwam_proprio and st is None:
                raise ValueError("OpenWAM proprio token needs obs 'state' / window 'state0'")
            state0.append(st)
        if self.openwam_proprio:
            p80 = self.openwam_space.state16_batch_to_unified80(np.stack(state0).astype(np.float32))
            lang = dict(lang or {})
            lang["lang_proprio"] = torch.from_numpy(p80).to(self.device)
            if getattr(self.model, "lang_proprio_mask", False):
                lang["lang_proprio_mask"] = self._proprio_mask80(B)
        a = torch.empty(B, self.rh, K, adim, device=self.device)
        hist = [i for i, o in enumerate(obs_list) if o.get("window") is not None]
        mem = [i for i in range(B) if i not in hist]
        for idx, is_hist in ((mem, False), (hist, True)):
            if not idx:
                continue
            lang_b = None if lang is None else {k: v[idx] for k, v in lang.items()}
            if is_hist:
                ws = [obs_list[i]["window"] for i in idx]
                for w in ws:
                    for cam in self.cameras:
                        if w["frames"][cam].shape[0] != self.hist_raw_frames:
                            raise ValueError(f"window {cam}: {w['frames'][cam].shape[0]} frames, "
                                             f"expected {self.hist_raw_frames}")
                    if np.asarray(w["actions"]).shape != (self.hist_steps, adim):
                        raise ValueError(f"window actions {np.asarray(w['actions']).shape}, "
                                         f"expected {(self.hist_steps, adim)}")
                z_ctx = self._encode_arrays(
                    {cam: np.stack([w["frames"][cam] for w in ws]) for cam in self.cameras})
                if z_ctx.shape[1] != H:
                    raise ValueError(f"pooled encode gave {z_ctx.shape[1]} latent frames, expected {H}")
                a_ctx = torch.from_numpy(
                    np.stack([np.asarray(w["actions"], np.float32) for w in ws])
                ).to(self.device).view(len(idx), H - 1, K, adim)
                a[idx] = self._plan_bucket(z_ctx, a_ctx, lang=lang_b)
            else:
                feats = self._encode([obs_list[i] for i in idx])
                a[idx] = self._plan_bucket(feats[:, None], None, lang=lang_b)
        out = a.reshape(B, self.chunk_len, adim).float().cpu().numpy()
        self.last_model_actions = out.copy()
        if self.openwam_decode:
            out = self.openwam_space.unified80_to_lerobot12(out)
        return out

    @torch.no_grad()
    def plan_normalized(
        self,
        obs_list: list[dict[str, np.ndarray]],
        env_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """B current obs -> ``[B, rh*K, action_dim]`` float32, dataset-normalized.

        Each obs is ``{camera_short_name: HWC uint8 frame}`` covering every
        name in ``self.cameras``, plus ``"lang"`` (the episode instruction as
        text) for a language-conditioned checkpoint — embedded per plan by the
        :class:`LangEmbedder`, never stored in the history (a missing key or
        empty string is that row's null condition). Frame size is free (the encoder resizes),
        but feed the training resolution: the encoder's resize has no antialias,
        so downsample large sim renders *before* calling this.
        A mixture run (``serve_resize="loader"``) resizes here with the
        loader's own function, so feed it the frames its videos were stored at.

        With ``context_blocks > 1``, ``env_ids`` (one stable id per obs, e.g.
        the sim worker index) keys each env's rolling history; call
        :meth:`reset_env` at every episode boundary. History length varies per
        env during warm-up (H grows 1 -> ctx over the first ctx-1 replans), so
        the batch is planned in same-H buckets. The stored chunk is the
        *commanded* one (this function's return value) — caller-side edits
        (env clipping, arm_only zeroing) are not reflected in the history.

        When the model has ``state_dim > 0``, each obs must also carry
        ``"state"`` — the RAW ``state_dim``-vector in the dataset's
        ``observation.state`` layout (RoboCasa PandaOmron: base_pos[3] +
        base_quat[4] + base_to_eef_pos[3] + base_to_eef_quat[4] +
        gripper_qpos[2]). Normalization happens inside the model (checkpoint
        buffers). States ride the same rolling history as frames/chunks.
        """
        if self.chunk_decode == "goals":
            raise RuntimeError("chunk_decode='goals': call plan_goal_rows (normalized u80 rows) and decode them with "
                               "self.goal_source.goals(rows, anchors) (serving/u80_chunk.py)")
        if self.chunk_decode == "live":
            raise RuntimeError(
                "chunk_decode='live': this chunk run's arm command needs the eef pose measured before every env "
                "step, so plan_normalized has nothing executable to return. Call plan_chunk_goals and convert each "
                "row in the sim with serving.chunk_live.LiveGoalExecutor (eval/robocasa/robocasa_benchmark.py does).")
        if self.pooled_history:
            return self._plan_pooled(obs_list)
        out = self._sample_rows(obs_list, env_ids)
        if self.chunk_decoder is not None:
            # Memoryless only: row k = action delta k of the window anchored at
            # this obs; open-loop robocasa_goal inverse -> [B, rh*K, 12] LeRobot order
            out = self.chunk_decoder.decode_chunk_lerobot12(out)
        elif self.openwam_decode:
            out = self.openwam_space.unified80_to_lerobot12(out)         # [B, rh*K, 12] LeRobot order
        return out

    @torch.no_grad()
    def plan_goal_rows(
        self,
        obs_list: list[dict[str, np.ndarray]],
        env_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Goals mode: B current obs -> ``[B, rh*K, 80]`` normalized u80 chunk rows, memoryless.

        Each obs carries the model cameras' frames, ``"lang"`` and ``"proprio_state"`` (the source's compact
        state row at this observation, the anchor). Decode with ``self.goal_source.goals(rows, anchors)``.
        With a pooled history an obs may carry ``"window"`` instead: see :meth:`_plan_pooled_goals`."""
        if self.goal_source is None:
            raise ValueError("plan_goal_rows: no goals-mode chunk source (chunk_source must be a u80 arm / bimanual "
                             "spec with an offset / chain rule)")
        if self.pooled_history:
            return self._plan_pooled_goals(obs_list)
        return self._sample_rows(obs_list, env_ids)

    @torch.no_grad()
    def _plan_pooled_goals(self, obs_list: list[dict]) -> np.ndarray:
        """Goals mode with a pooled history. A row with ``obs["window"]`` = ``{"frames": {cam:
        [hist_raw_frames, H, W, 3] u8, oldest -> current, one every hist_stride env steps}, "actions":
        [hist_steps, 80] (the executed commands as normalized u80 rows relative to the window base:
        ``U80ChunkSource.context_rows``), "state0": the source's compact state row at the window base}`` plans
        from H = context_blocks latent frames, the training window whose base row is hist_steps steps ago; a row
        without it plans memoryless from its ``obs[cam]`` / ``obs["proprio_state"]`` (the window at base 0).
        Returns ``[B, rh*K, 80]``: a history row's plan is relative to its window base, a memoryless row's to the
        current observation; the caller decodes each with that anchor."""
        B = len(obs_list)
        K, adim, H = self.action_chunk_size, self.model_action_dim, self.context_blocks
        lang = dict(self._lang_batch(obs_list) or {})
        if self.openwam_proprio:
            rows = []
            for i, o in enumerate(obs_list):
                w = o.get("window")
                st = w.get("state0") if w is not None else o.get("proprio_state")
                if st is None:
                    raise ValueError(f"obs {i}: the u80 proprio token needs "
                                     + ("window 'state0'" if w is not None else "'proprio_state'"))
                rows.append(np.asarray(st, np.float32))
            p80, m80 = self.goal_source.proprio(np.stack(rows))
            lang["lang_proprio"] = torch.from_numpy(p80).to(self.device)
            if getattr(self.model, "lang_proprio_mask", False):
                lang["lang_proprio_mask"] = torch.from_numpy(m80).to(self.device)
        a = torch.empty(B, self.rh, K, adim, device=self.device)
        hist = [i for i, o in enumerate(obs_list) if o.get("window") is not None]
        mem = [i for i in range(B) if i not in hist]
        for idx, is_hist in ((mem, False), (hist, True)):
            if not idx:
                continue
            lang_b = {k: v[idx] for k, v in lang.items()} or None
            if is_hist:
                ws = [obs_list[i]["window"] for i in idx]
                for w in ws:
                    for cam in self.cameras:
                        if np.asarray(w["frames"][cam]).shape[0] != self.hist_raw_frames:
                            raise ValueError(f"window {cam}: {np.asarray(w['frames'][cam]).shape[0]} frames, "
                                             f"expected {self.hist_raw_frames}")
                    if np.asarray(w["actions"]).shape != (self.hist_steps, adim):
                        raise ValueError(f"window actions {np.asarray(w['actions']).shape}, "
                                         f"expected {(self.hist_steps, adim)}")
                z_ctx = self._encode_arrays(
                    {cam: np.stack([np.asarray(w["frames"][cam]) for w in ws]) for cam in self.cameras})
                if z_ctx.shape[1] != H:
                    raise ValueError(f"pooled encode gave {z_ctx.shape[1]} latent frames, expected {H}")
                a_ctx = torch.from_numpy(
                    np.stack([np.asarray(w["actions"], np.float32) for w in ws])
                ).to(self.device).view(len(idx), H - 1, K, adim)
                a[idx] = self._plan_bucket(z_ctx, a_ctx, lang=lang_b)
            else:
                feats = self._encode([obs_list[i] for i in idx])
                a[idx] = self._plan_bucket(feats[:, None], None, lang=lang_b)
        out = a.reshape(B, self.chunk_len, adim).float().cpu().numpy()
        self.last_model_actions = out.copy()
        return out

    @torch.no_grad()
    def plan_chunk_goals(
        self,
        obs_list: list[dict[str, np.ndarray]],
        env_ids: Sequence[int] | None = None,
    ) -> dict[str, np.ndarray]:
        """Chunk runs: B current obs -> each env's GOAL plan for the live decode.

        ``{"A": [B, rh*K, 3] metres, "R": [B, rh*K, 3, 3], "rows12": [B, rh*K, 12] float32 LeRobot rows
        (base motion / torso / mode / gripper = the step decode, bit for bit; arm columns NaN),
        "anchor_state": [B, 16] float32}``: the arm goal of row k relative to the eef pose of the
        observation the plan is made from (``U80Encoder.chunk_goal_rows``, the run's chunk stats), and
        that observation's 16-D state, which must ride in each obs as ``"state"``. The sim worker turns
        row k into the controller delta from the pose it measures right before that env step
        (``serving.chunk_live.LiveGoalExecutor``). Sampling is :meth:`plan_normalized`'s, memoryless."""
        if self.chunk_decoder is None:
            raise ValueError("plan_chunk_goals: this run is not a u80 data.action_frame=chunk run "
                             "(use plan_normalized)")
        missing = [i for i, o in enumerate(obs_list) if "state" not in o]
        if missing:
            raise ValueError(f"plan_chunk_goals: obs {missing} carry no 'state' (the 16-D state of the "
                             "observation the plan is anchored at)")
        anchor = np.stack([np.asarray(o["state"], dtype=np.float32) for o in obs_list])
        if anchor.shape[-1] != 16:
            raise ValueError(f"plan_chunk_goals: obs 'state' must be 16-D, got {anchor.shape}")
        out = self._sample_rows(obs_list, env_ids)               # [B, rh*K, 80]
        A, R, _desired, rows12 = self.chunk_decoder.chunk_goal_rows(out)
        return {"A": A, "R": R, "rows12": rows12, "anchor_state": anchor}

    @torch.no_grad()
    def _sample_rows(
        self,
        obs_list: list[dict[str, np.ndarray]],
        env_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """B current obs -> ``[B, rh*K, model_action_dim]`` float32 model-space rows (pre-decode; also
        kept as ``last_model_actions``). The non-pooled body of :meth:`plan_normalized`."""
        K, adim = self.action_chunk_size, self.model_action_dim
        B = len(obs_list)
        feats = self._encode(obs_list)                          # [B, N, D]
        lang = self._lang_batch(obs_list)                       # sample() lang kwargs | None
        if self.goal_source is not None and self.openwam_proprio:
            # goals mode: the source's compact state row at the anchor, encoded as the loader
            # encodes the window's first state row (proprio_token: u80) + the source's state mask
            missing = [i for i, o in enumerate(obs_list) if "proprio_state" not in o]
            if missing:
                raise ValueError(f"the u80 proprio token needs obs 'proprio_state' (the {self.goal_source.name} "
                                 f"compact state row); missing in obs {missing}")
            p80, m80 = self.goal_source.proprio(np.stack([np.asarray(o["proprio_state"], np.float32)
                                                          for o in obs_list]))
            lang = dict(lang or {})
            lang["lang_proprio"] = torch.from_numpy(p80).to(self.device)
            if getattr(self.model, "lang_proprio_mask", False):
                lang["lang_proprio_mask"] = torch.from_numpy(m80).to(self.device)
        elif self.openwam_proprio:
            missing = [i for i, o in enumerate(obs_list) if "state" not in o]
            if missing:
                raise ValueError(f"OpenWAM proprio token needs obs 'state' (16-D); missing in obs {missing}")
            p80 = self.openwam_space.state16_batch_to_unified80(
                np.stack([np.asarray(o["state"], dtype=np.float32) for o in obs_list]))
            lang = dict(lang or {})
            lang["lang_proprio"] = torch.from_numpy(p80).to(self.device)     # [B, 80]
            if getattr(self.model, "lang_proprio_mask", False):
                lang["lang_proprio_mask"] = self._proprio_mask80(B)         # [B, 80]

        s_now: torch.Tensor | None = None
        if self.state_dim > 0:
            missing = [i for i, o in enumerate(obs_list) if "state" not in o]
            if missing:
                raise ValueError(
                    f"model has state_dim={self.state_dim} but obs {missing} "
                    "carry no 'state' key"
                )
            s_now = torch.from_numpy(
                np.stack([np.asarray(o["state"], dtype=np.float32) for o in obs_list])
            ).to(self.device)                                   # [B, state_dim] raw

        if self.context_blocks == 1:                            # memoryless
            a = self._plan_bucket(
                feats[:, None], None,
                None if s_now is None else s_now[:, None],
                lang=lang,
            )                                                   # [B, rh, K, adim]
        else:
            if env_ids is None or len(env_ids) != B:
                raise ValueError(
                    "context_blocks > 1 needs one stable env_id per obs"
                )
            a = torch.empty(B, self.rh, K, adim, device=self.device)
            hist = [self._feats.get(e, ()) for e in env_ids]
            buckets: dict[int, list[int]] = {}
            for i, h in enumerate(hist):
                buckets.setdefault(1 + len(h), []).append(i)
            for H, idx in sorted(buckets.items()):
                z_ctx = torch.stack(
                    [torch.stack([*hist[i], feats[i]]) for i in idx]
                )                                               # [b, H, N, D]
                a_ctx = None
                if H > 1:
                    a_ctx = torch.stack(
                        [torch.stack(list(self._chunks[env_ids[i]])) for i in idx]
                    )                                           # [b, H-1, K, adim]
                s_ctx = None
                if s_now is not None:
                    s_ctx = torch.stack([
                        torch.stack(
                            [*self._states.get(env_ids[i], ()), s_now[i]]
                        )
                        for i in idx
                    ])                                          # [b, H, state_dim]
                lang_b = None if lang is None else {k: v[idx] for k, v in lang.items()}
                a[idx] = self._plan_bucket(z_ctx, a_ctx, s_ctx, lang=lang_b)
            maxlen = self.context_blocks - 1
            for i, e in enumerate(env_ids):
                self._feats.setdefault(e, deque(maxlen=maxlen)).append(feats[i])
                self._chunks.setdefault(e, deque(maxlen=maxlen)).append(
                    a[i, 0].clone()
                )
                if s_now is not None:
                    self._states.setdefault(e, deque(maxlen=maxlen)).append(
                        s_now[i].clone()
                    )
        out = a.reshape(B, self.chunk_len, adim).float().cpu().numpy()
        self.last_model_actions = out.copy()                    # pre-decode (history buffers)
        return out


def build_action_decoder(
    cfg_data, dataset_path: str | Path | None = None
) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    """Inverse of the data reader's action normalization, from a run's data cfg.

    Returns ``(decode, description)``. ``decode`` maps model-space actions
    ``[..., action_dim]`` to the dataset's raw action units (e.g. absolute
    joint radians for DROID). Sub-keys the reader never normalized (gripper,
    or everything under ``normalization: none``) pass through untouched.

    Normalized dims are clipped to [-1, 1] before inversion — the forward map
    clips there, and flow sampling can slightly overshoot. A u80 run with
    ``action_frame: chunk`` is refused (``check_u80_action_frame``).
    """
    check_u80_action_frame(getattr(cfg_data, "action_space", None), getattr(cfg_data, "action_frame", None))
    norm = str(getattr(cfg_data, "normalization", "none") or "none")
    if norm == "none":
        return (lambda a: np.asarray(a, dtype=np.float32)), "identity (normalization: none)"

    action_cfg = cfg_data.modality_configs.action
    if "modality_keys" not in action_cfg:
        # e.g. the RoboCasa v3.0 reader uses a `columns:` schema; only its
        # normalization:none configs are supported (identity above).
        raise NotImplementedError(
            f"normalization={norm!r} with a non-droid modality schema "
            f"({list(action_cfg.keys())}) — add an inverse for this reader"
        )
    keys = list(action_cfg.modality_keys)

    from data.lerobot_droid import _resolve_key

    root = Path(dataset_path or cfg_data.dataset_path)
    modality_meta = json.loads((root / "meta" / "modality.json").read_text())
    stats = json.loads((root / "meta" / "stats.json").read_text())
    skip = tuple(getattr(cfg_data, "skip_normalize_substrings", ("gripper",)))

    specs = [_resolve_key("action", k, modality_meta, stats, norm, skip) for k in keys]
    dims = sum(s["end"] - s["start"] for s in specs)
    parts_desc = []
    slices: list[tuple[slice, dict | None]] = []
    off = 0
    for s in specs:
        w = s["end"] - s["start"]
        slices.append((slice(off, off + w), s["normalize"]))
        parts_desc.append(f"{s['short']}[{w}]{'' if s['normalize'] else ' raw'}")
        off += w

    def decode(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        if a.shape[-1] != dims:
            raise ValueError(f"action dim {a.shape[-1]} != {dims} from data cfg")
        out = a.copy()
        for sl, n in slices:
            if n is None:
                continue
            if "lo" in n:  # q01_q99: x = clip(2*(raw-lo)/(hi-lo)-1)
                out[..., sl] = (np.clip(a[..., sl], -1.0, 1.0) + 1.0) / 2.0 * (
                    n["hi"] - n["lo"]
                ) + n["lo"]
            else:  # mean_std: x = (raw-mean)/std
                out[..., sl] = a[..., sl] * np.clip(n["std"], 1e-6, None) + n["mean"]
        return out

    return decode, f"{norm} inverse: " + " + ".join(parts_desc)


class DPCActionService:
    """Wire-schema adapter between an action server and :class:`DPCPolicy`.

    Observation schema (single obs or batched along a leading B axis):
      * ``video.<cam>``: uint8 HWC ``[H,W,3]`` or ``[B,H,W,3]`` per model camera;
      * ``annotation.language.*``: the first such key (str, or a list of B
        str) is forwarded as each obs's ``"lang"`` — used only by a
        language-conditioned policy built with a LangEmbedder; otherwise
        ignored;
      * ``state.*``: accepted and ignored (no proprio pathway on the wire yet;
        kept in the schema so adding it later is not a wire change).

    Reply actions are decoded to raw dataset units (for DROID joint positions:
    7 absolute radians + gripper [0, 1]).
    """

    def __init__(self, policy: DPCPolicy, decode: Callable[[np.ndarray], np.ndarray],
                 decode_desc: str = "") -> None:
        if policy.state_dim > 0:
            raise NotImplementedError(
                "state-conditioned checkpoint (state_dim > 0): the ZMQ service "
                "does not assemble proprio state from the wire schema yet — "
                "wire observation['state.*'] -> plan_normalized obs['state'] "
                "in the DROID layout before serving this model"
            )
        self.policy = policy
        self.decode = decode
        self.decode_desc = decode_desc

    def metadata(self) -> dict:
        p = self.policy
        return {
            "policy": "dpc",
            "run_dir": str(p.run_dir),
            "checkpoint_step": p.step,
            "ema": p.ema,
            "cameras": list(p.cameras),
            "action_dim": p.action_dim,
            "chunk_len": p.chunk_len,
            "rh": p.rh,
            "action_chunk_size": p.action_chunk_size,
            "num_frames": p.num_frames,
            "num_steps": p.num_steps,
            "action_space": "droid_jointpos_absolute",
            "action_decode": self.decode_desc,
            "image_hw": [180, 320],
        }

    def get_action(self, observation: dict) -> np.ndarray:
        frames = {}
        for cam in self.policy.cameras:
            key = f"video.{cam}"
            if key not in observation:
                raise KeyError(f"observation missing {key!r} (model cameras: {self.policy.cameras})")
            arr = np.asarray(observation[key])
            if arr.dtype != np.uint8:
                raise TypeError(f"{key}: expected uint8 HWC frames, got {arr.dtype}")
            if arr.ndim == 5 and arr.shape[1] == 1:  # tolerate [B,1,H,W,C]
                arr = arr[:, 0]
            if arr.ndim not in (3, 4):
                raise ValueError(f"{key}: expected [H,W,3] or [B,H,W,3], got {arr.shape}")
            frames[cam] = arr
        ndims = {c: f.ndim for c, f in frames.items()}
        if len(set(ndims.values())) != 1:
            raise ValueError(f"mixed batched/unbatched cameras in request: {ndims}")
        batched = frames[self.policy.cameras[0]].ndim == 4
        if batched:
            B = frames[self.policy.cameras[0]].shape[0]
            obs_list = [{c: frames[c][b] for c in frames} for b in range(B)]
        else:
            obs_list = [frames]
        lang_key_ = next((k for k in observation if str(k).startswith("annotation.language.")), None)
        if lang_key_ is not None and self.policy.lang is not None:
            lv = observation[lang_key_]
            texts = list(lv) if batched and not isinstance(lv, str) else [lv] * len(obs_list)
            if len(texts) != len(obs_list):
                raise ValueError(f"{lang_key_}: {len(texts)} instructions for {len(obs_list)} obs")
            for o, t in zip(obs_list, texts, strict=True):
                o["lang"] = None if t is None else str(t)
        a = self.policy.plan_normalized(obs_list)          # [B, rh*K, adim]
        a = self.decode(a).astype(np.float32)
        return a if batched else a[0]

    def reset(self) -> None:
        pass  # sampling is stateless — only z_0 of the current obs conditions it
