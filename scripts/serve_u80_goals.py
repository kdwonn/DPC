#!/usr/bin/env python
"""Serve u80 chunk-goal plans to a sim harness client (RoboLab / RoboTwin; serving/goal_server.py).

    # model (a fine-tuned u80 chunk run; goals mode of DPCPolicy, memoryless rh 2):
    uv run python scripts/serve_u80_goals.py --run-dir <run> --source droid --stats-dir $OXE_STATS \\
        --planner model --rh 2 --num-steps 10 --bf16 --codec lerobot:30 --lang-cache-dir $LANG_CACHE_DIR --port 5560 \\
        [--model-override use_fa4=false --model-override encoder.backbone_weights=<DINOv3 file>] [--lang-live never] \\
        [--lang-cfg 2.0]
    # harness validation without a checkpoint (the run's resolved config builds the encoder and the decoder):
    uv run python scripts/serve_u80_goals.py --run-cfg <resolved config.yaml> \\
        --source droid --stats-dir <dir> --planner random|oracle [--oracle <rows.npz>] --port 5560

``--source`` names the u80 spec whose chunk / step stats decode the rows: ``droid`` for RoboLab, a
``robotwin.*`` spec for RoboTwin (one stats group, so any member). It is never guessed: the model has no
per-source input. Binds 127.0.0.1 by default (the sim runs on the same machine).

``--lang-cfg W`` (model planner): language classifier-free guidance, ``sample(lang_guidance_scale=W)``;
every plan runs the conditioned rows and their null-text twins as one doubled batch and integrates
``v_u + W·(v_c − v_u)`` (models/dpc_sampling.py). W = 1 is the unguided plan up to fp, W = 0 the unconditioned
model. Refused for a checkpoint trained with ``lang_drop_prob`` 0 (its unconditioned input was never trained)
unless ``--lang-cfg-untrained`` is given; reported in the metadata (``planner_args.lang_cfg``).

``--context-blocks 3`` (model planner): the history read. A plan request row may carry ``history`` (the client's
previous plan: its past frames one every 4 env steps and its 32 executed commands, with the request's anchor /
proprio / joints set to that plan's base): the model plans from the 3-latent-frame window whose base is 32 steps ago,
the executed commands as clean context actions (re-encoded relative to the base, ``U80ChunkSource.context_rows``), and
the plan decodes from the base pose. Rows without history (an episode's first plan) plan memoryless. The metadata's
``history`` tells the client the cadence (``raw_frames``, ``stride``, ``steps``). Default 1 = memoryless.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

CAMERA_ROLES = ("primary", "wrist", "aux")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", help="Hydra run dir (planner model)")
    g.add_argument("--run-cfg", help="a resolved run config YAML (planners random / oracle: no checkpoint)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--source", required=True)
    ap.add_argument("--stats-dir", default=None, help="where the run's data.stats_dir files are on this machine")
    ap.add_argument("--planner", choices=("model", "random", "oracle"), required=True)
    ap.add_argument("--oracle", default=None, help="oracle rows npz (rows/<key> [n_plans, L, 80])")
    ap.add_argument("--rh", type=int, default=2)
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--codec", default="lerobot:30",
                    help="training-video codec emulation (model planner); an empty string turns it off")
    ap.add_argument("--lang-cache-dir", default=None)
    ap.add_argument("--lang-live", choices=("auto", "never"), default="auto",
                    help="a cache miss: encode live (umT5-XXL fp32, ~19 GB) or raise")
    ap.add_argument("--model-override", action="append", default=[], metavar="KEY=VAL",
                    help="dotlist override of cfg.model for machine-specific values (use_fa4=false without flash_attention_4, "
                         "the encoder.backbone_weights init file); repeatable, never architecture")
    ap.add_argument("--wire-hw", default="180,320", help="H,W the client sends (DROID 180,320; RoboTwin 240,320)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lang-cfg", type=float, default=None, metavar="W",
                    help="language CFG scale (model planner; default off = the unguided sampler)")
    ap.add_argument("--codec-workers", type=int, default=0,
                    help="model planner: codec round trips on N worker processes (0 = in-process; the "
                         "history read sends 9 frames per camera per env, use ~8)")
    ap.add_argument("--context-blocks", type=int, default=1,
                    help="model planner: 1 = memoryless (default); 3 = the history read (32 executed steps + 3 latent frames)")
    ap.add_argument("--lang-cfg-untrained", action="store_true",
                    help="allow --lang-cfg on a checkpoint trained with lang_drop_prob 0 (diagnostics only)")
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5560)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from omegaconf import OmegaConf
    from utils.checkpoint import load_run_config

    from serving.goal_server import GoalService, ModelPlanner, OraclePlanner, RandomPlanner, serve
    from serving.u80_chunk import U80ChunkSource

    wire_hw = tuple(int(x) for x in a.wire_hw.split(","))
    extra: dict = {"planner_args": {"rh": a.rh, "num_steps": a.num_steps, "bf16": a.bf16, "codec": a.codec,
                                    "lang_cfg": a.lang_cfg}}
    if a.lang_cfg is not None and a.planner != "model":
        raise SystemExit("--lang-cfg needs --planner model")
    if a.lang_cfg is not None and not math.isfinite(a.lang_cfg):
        raise SystemExit(f"--lang-cfg must be finite, got {a.lang_cfg}")
    if a.context_blocks < 1:
        raise SystemExit(f"--context-blocks must be >= 1, got {a.context_blocks}")
    if a.context_blocks != 1 and a.planner != "model":
        raise SystemExit("--context-blocks > 1 needs --planner model")
    extra["planner_args"]["context_blocks"] = a.context_blocks
    if a.planner == "model":
        import torch

        from serving.dpc_policy import DPCPolicy
        from serving.lang_embed import LangEmbedder
        from serving.obs_codec import make_obs_codec

        torch.manual_seed(a.seed)                 # the sampler's noise stream
        cfg = load_run_config(Path(a.run_dir) / ".hydra" / "config.yaml")
        lang = None
        if str(OmegaConf.select(cfg, "model.lang_cond") or "none") != "none":
            lang = LangEmbedder.from_run_cfg(cfg, cache_dir=a.lang_cache_dir, device=a.device, live=a.lang_live)
        sample_kwargs = {}
        if a.lang_cfg is not None:
            if lang is None:
                raise SystemExit("--lang-cfg needs a language-conditioned checkpoint (model.lang_cond != none)")
            drop = float(OmegaConf.select(cfg, "model.lang_drop_prob") or 0.0)
            extra["planner_args"]["lang_drop_prob"] = drop
            if drop <= 0.0 and not a.lang_cfg_untrained:
                raise SystemExit(f"--lang-cfg {a.lang_cfg}: {a.run_dir} trained with model.lang_drop_prob {drop}, so "
                                 "its unconditioned (null-text) input was never trained; pass --lang-cfg-untrained "
                                 "to run it anyway")
            sample_kwargs["lang_guidance_scale"] = float(a.lang_cfg)
        policy = DPCPolicy(a.run_dir, checkpoint=a.checkpoint, device=a.device, rh=a.rh, num_steps=a.num_steps,
                            bf16=a.bf16, ema=a.ema, lang=lang, chunk_source=a.source,
                            chunk_stats_dir=a.stats_dir, weights_bf16=False,
                            model_overrides=a.model_override or None, sample_kwargs=sample_kwargs or None,
                            **({"context_blocks": a.context_blocks, "pooled_history": True} if a.context_blocks > 1 else {}))
        if a.context_blocks > 1:
            extra["history"] = {"context_blocks": a.context_blocks, "raw_frames": int(policy.hist_raw_frames),
                                "stride": int(policy.hist_stride), "steps": int(policy.hist_steps)}
        source = policy.goal_source
        pool = None
        if a.codec_workers > 0 and a.codec:
            from serving.obs_codec import CodecPool

            pool = CodecPool(a.codec, a.codec_workers)
        extra["planner_args"]["codec_workers"] = a.codec_workers
        planner = ModelPlanner(policy, make_obs_codec(a.codec), codec_pool=pool)
        cameras = list(policy.cameras)
        chunk_len = policy.chunk_len
        extra["checkpoint"] = str(policy.checkpoint_dir)
        extra["serve_resize"] = policy.serve_resize_desc
        extra["model_overrides"] = list(a.model_override)
    else:
        cfg = load_run_config(a.run_cfg)
        source = U80ChunkSource.from_run_cfg(cfg, a.source, stats_dir=a.stats_dir)
        K = int(OmegaConf.select(cfg, "model.action_chunk_size"))
        chunk_len = a.rh * K
        cameras = [c for c in (OmegaConf.select(cfg, "model.cameras") or CAMERA_ROLES)]
        planner = (RandomPlanner(source, chunk_len, a.seed) if a.planner == "random"
                   else OraclePlanner(a.oracle, chunk_len))
    from data.oxe_specs import stats_group_of, ALL_SPECS

    group = stats_group_of(ALL_SPECS[a.source])

    def factory(name: str):
        if stats_group_of(ALL_SPECS[name]) != group:
            raise ValueError(f"source {name!r} is not in the stats group {group!r} of --source {a.source!r}")
        return U80ChunkSource.from_run_cfg(cfg, name, stats_dir=a.stats_dir)

    service = GoalService(source, planner, cameras=cameras, wire_hw=wire_hw, chunk_len=chunk_len,
                          dump_dir=a.dump_dir, extra_meta=extra, source_factory=factory)
    serve(service, a.host, a.port)


if __name__ == "__main__":
    main()
