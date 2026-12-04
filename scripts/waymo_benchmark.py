"""Waymo forecasting benchmark.

Standalone and post-hoc over a Hydra run dir. Per validation clip:

1. Encode the 16 frames once; keep ``z_clean``.
2. Replicate the 4 context blocks to N rows and call
   ``sample(mode="world_model", n_context_blocks=4, z_clean=...)`` — one call
   per chunk yields N independent futures.
3. Decode ``z_pred[:, 4:]`` (12 target frames) with the stage-2 heads (fp32,
   outside autocast).
4. Detections → ranked COCO mAP (Best/Median/Worst over N); depth → ranked
   AbsRel/RMSE/δ1.25. The two rankings may pick different futures per clip
   (per-metric ranking, by design). ORACLE (heads on GT target latents) is
   computed in every run.

Row semantics: flow checkpoints draw ``--n-futures``; regression checkpoints
commit ONE future and report a flat ``det`` block. Never compare det
recall/worst to flow without naming the two definitions.

Stub modes: ``--stub copy-last`` repeats the last context frame's latents
across all 12 horizons; ``--stub oracle`` decodes the GT target latents.
Alone (no run dir) they run on the pristine encoder and check the reader,
the slicing and the image_id wiring without a model. Combined with
``--run-dir`` they use the RUN's encoder + head and skip sampling: the
copy-last baseline an end-to-end checkpoint must be compared against.

Precision: encoder latents are ALWAYS extracted under bf16 autocast and
upcast — the exact ``extract_grid_latents`` recipe the stage-2 heads were
trained on. ``--bf16`` governs only the sample() rollout.

The head must match the protocol for the target: e2e runs need their own
stage-2 head, frozen runs and stubs the pristine head. This is checked at load
(``head_matches_target``); ``--allow-head-mismatch`` overrides (numbers are
then off-protocol).

Usage:
    uv run python scripts/waymo_benchmark.py --run-dir <run_dir> \
        --head <head_dir>/head_epoch10.pt --data-root $WAYMO_ROOT/val \
        --split val --heads det --n-futures 16 --gpus 0,1,2,3 --out <out_dir>
    uv run python scripts/waymo_benchmark.py --run-dir <run_dir> \
        --stub copy-last --head <head_dir>/head_epoch10.pt --heads det
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data.waymo import WaymoDataset  # noqa: E402
from models.heatmap_head import tokens_to_grid  # noqa: E402
from models.waymo_heads import LABEL_IMAGE_SIZE, WaymoTaskHead, decode_centernet  # noqa: E402
from utils.seeding import set_seed  # noqa: E402
from utils.waymo_metrics import (  # noqa: E402
    decoded_to_coco,
    depth_metrics,
    evaluate_plain_coco,
    evaluate_ranked_coco,
    mean_depth_metrics,
    ranked_depth,
)

N_CONTEXT = 4
IMAGE_SIZE = LABEL_IMAGE_SIZE  # LABEL frame (boxes/COCO/decode) — not the encoder input
# Depth head output is 4 x patches_per_side per side (128 at the 512² input,
# 64 at 256²); GT is downsampled to the head's own grid before scoring, so
# depth numbers are NOT comparable across encoder resolutions.


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--checkpoint", default=None,
                    help="explicit checkpoint-<step> dir (default: latest)")
    ap.add_argument("--stub", choices=["copy-last", "oracle"], default=None)
    ap.add_argument("--head", required=True,
                    help="stage-2 head checkpoint (scripts/train_waymo_heads.py)")
    ap.add_argument("--data-root",
                    default=(os.path.join(os.environ["WAYMO_ROOT"], "val")
                             if os.environ.get("WAYMO_ROOT") else None),
                    help="validation export tree (default: $WAYMO_ROOT/val)")
    ap.add_argument("--split", choices=["val_mini", "val"], default="val_mini",
                    help="val_mini (first subclip per parent video x camera) "
                         "for a quick read; val = the full split")
    ap.add_argument("--n-futures", type=int, default=16,
                    help="N futures per clip for flow checkpoints; regression "
                         "checkpoints always commit ONE future regardless.")
    ap.add_argument("--num-steps", type=int, default=10,
                    help="Euler steps per block.")
    ap.add_argument("--clip-batch", type=int, default=2)
    ap.add_argument("--future-batch", type=int, default=12,
                    help="max rows per sample() call")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--heads", default="det,depth",
                    help="Comma subset of det,depth. 'det' skips every "
                         "depth read/metric — required on trees without "
                         "validation_depth (the five-camera export).")
    ap.add_argument("--depth-head", choices=["stage2", "hook"],
                    default="stage2",
                    help="stage2 = the --head checkpoint's depth branch "
                         "(default). hook = the run's OWN "
                         "in-model task_hook=waymo DepthHead "
                         "(model.task_head.depth, trained in-loop on x_pred) "
                         "for the depth read; det still reads through "
                         "--head. Needs --run-dir of a task_hook=waymo run "
                         "and a tree with depth.")
    ap.add_argument("--per-camera", action="store_true",
                    help="Also emit cam{c}_-prefixed ranked COCO stats "
                         "bucketed by annotation camera_id.")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="run sample() under bf16 autocast. Encoder latents "
                         "are always bf16-extracted (the recipe the stage-2 "
                         "heads were trained on).")
    ap.add_argument("--allow-head-mismatch", action="store_true",
                    help="skip the head↔target protocol assert (e2e run → "
                         "own head, frozen/stub → pristine); also waives the "
                         "encoder image_size and feature-tap asserts in "
                         "load_head; results are then OFF-PROTOCOL")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau-grid", default=None,
                    choices=["quantile", "shifted_uniform", "uniform"],
                    help="z Euler grid (flow checkpoints only). "
                         "Omit = 'uniform' when --num-steps <= 10, "
                         "'shifted_uniform' above.")
    ap.add_argument("--guidance-scale", type=float, default=None,
                    help="history-guidance weight w: per Euler step "
                         "combine v_u + w*(v_c - v_u), where the uncond "
                         "branch drops the GT context prefix (dual KV "
                         "cache). None = vanilla sampler. "
                         "Doubles z NFEs. Flow checkpoints only.")
    ap.add_argument("--guidance-mode", default="history",
                    choices=["history", "full"],
                    help="uncond branch: 'history' drops only the GT "
                         "context (committed blocks stay — contrast decays "
                         "as commits leak GT info); 'full' = textbook CFG, "
                         "uncond is a bare single-block forward (pure prior, "
                         "full-strength contrast, cheaper). w does NOT "
                         "transfer across modes — screen per mode.")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpus", default=None,
                    help="comma list of GPU indices (e.g. 4,5,6,7) for "
                         "sharded multi-GPU eval: clips striped rank::world, "
                         "one spawned process per GPU, parent merges the "
                         "accumulators and scores once. Requires --out. "
                         "Omitted or a single index = one process.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.data_root:
        ap.error("pass --data-root or set WAYMO_ROOT (the default is "
                 "$WAYMO_ROOT/val)")
    if args.tau_grid is None:
        # Resolved here so results.json records the grid actually integrated,
        # never null.
        args.tau_grid = "uniform" if args.num_steps <= 10 else "shifted_uniform"
    return args


def head_matches_target(head_src: str, head_step: int | None,
                        target_src: str, target_step: int | None) -> bool:
    """Whether a stage-2 head belongs to the target's encoder.

    ``"pristine"`` matches only ``"pristine"``, and equal absolute run paths
    match. A run directory or head that was moved has another absolute path:
    then the run directory NAME must agree, and the checkpoint steps too when
    both are known. A head without ``encoder_step`` is accepted on the name
    with a warning."""
    if "pristine" in (head_src, target_src):
        return head_src == target_src
    if str(Path(head_src).resolve()) == target_src:
        return True
    if Path(head_src).name != Path(target_src).name:
        return False
    if head_step is None or target_step is None:
        print(f"WARNING: head and target runs have different paths; accepted on "
              f"the run name {Path(target_src).name!r} alone, the encoder step was "
              f"not verified (head {head_step}, target {target_step})", flush=True)
        return True
    return int(head_step) == int(target_step)


def load_model(run_dir: Path, checkpoint: str | None, device: torch.device):
    import hydra
    from omegaconf import OmegaConf
    from utils.checkpoint import load_run_config
    from safetensors.torch import load_file

    from serving.dpc_policy import pick_checkpoint

    cfg = load_run_config(run_dir / ".hydra/config.yaml")
    model = hydra.utils.instantiate(cfg.model)
    ckpt = Path(checkpoint) if checkpoint else pick_checkpoint(run_dir)
    model.load_state_dict(load_file(ckpt / "model.safetensors"), strict=True)
    model.eval().to(device)
    step = json.loads((ckpt / "metadata.json").read_text()).get("step")
    # e2e_run gates the head/target protocol check in run_shard ("e2e runs
    # -> own stage-2 head; frozen runs and stubs -> pristine"). A trained
    # backbone moves the features, and so does a trained selfattn resampler
    # even with trainable_backbone=false. Keyed on == "selfattn" (not
    # != "identity") because qformer has no grid contract and no stage-2 head.
    resampler_type = str(cfg.model.encoder.get("resampler_type", "identity"))
    e2e = bool(cfg.model.encoder.get("trainable_backbone", False)) or resampler_type == "selfattn"
    # expected_src: which encoder_source the readout head must carry.
    #   e2e run                  -> its own run dir (own stage-2 head)
    #   frozen run, init_from    -> the INIT PARENT's run dir (the backbone is
    #       frozen but its weights are the parent's, so the parent's own head
    #       is the on-protocol readout and a pristine head must be refused)
    #   frozen run, no init_from -> "pristine"
    # expected_step: the checkpoint step of that encoder (None = unknown).
    expected_src = str(run_dir) if e2e else "pristine"
    expected_step = step if e2e else None
    init_from = OmegaConf.select(cfg, "trainer.init_from")
    if not e2e and init_from:
        p = Path(str(init_from))
        parent = p.parent if p.name.startswith("checkpoint") else p
        expected_src = str(parent.resolve())
        tail = p.name.rsplit("-", 1)[-1]
        expected_step = int(tail) if parent != p and tail.isdigit() else None
    return model, ckpt, step, e2e, expected_src, expected_step


def load_pristine_encoder(device: torch.device, image_size: int = 512,
                          feature_layers: tuple[int, ...] | None = None):
    """Pristine encoder at ``image_size`` (the ENCODER input frame; the label
    frame is always ``IMAGE_SIZE``) and ``feature_layers`` (``None`` = the
    yaml's final-layer default). Both are taken from the head's protocol, the
    same way ``train_waymo_heads.build_encoder`` does."""
    import hydra
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(REPO / "configs/model/dpc_waymo.yaml")
    cfg.encoder.image_size = int(image_size)
    if feature_layers:
        cfg.encoder.feature_layers = list(feature_layers)
    encoder = hydra.utils.instantiate(cfg.encoder)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder.to(device)


def head_image_size(path_or_ckpt) -> int:
    """Encoder input size a stage-2 head was trained at (protocol
    ``image_size``; a head without one is 512)."""
    ckpt = (path_or_ckpt if isinstance(path_or_ckpt, dict)
            else torch.load(path_or_ckpt, map_location="cpu", weights_only=False))
    return int(ckpt.get("protocol", {}).get("image_size", IMAGE_SIZE))


def head_feature_layers(path_or_ckpt) -> tuple[int, ...] | None:
    """Encoder tap a stage-2 head was trained on (protocol
    ``feature_layers``; a head without one is final-layer)."""
    ckpt = (path_or_ckpt if isinstance(path_or_ckpt, dict)
            else torch.load(path_or_ckpt, map_location="cpu", weights_only=False))
    fl = ckpt.get("protocol", {}).get("feature_layers")
    return tuple(int(x) for x in fl) if fl else None


def load_head(path: str, input_dim: int, device: torch.device,
              expect_image_size: int | None = None,
              expect_tap: str | None = None, ckpt: dict | None = None):
    if ckpt is None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    proto = ckpt.get("protocol", {})
    hidden = int(proto.get("hidden_dim", 256))
    img = head_image_size(ckpt)
    # A head's target stride / decode grid (and, for plaindetr, its stride
    # ladder) are tied to the encoder input size it trained at. CenterNet
    # weights would load fine at another size and read plausible-but-wrong
    # AP, so refuse instead.
    if expect_image_size is not None and int(expect_image_size) != img:
        raise ValueError(
            f"head {path} was trained at encoder image_size {img} but this "
            f"encoder runs at {expect_image_size} — pair the head with an "
            f"encoder of the same input size"
        )
    # A head without a "tap" key was trained on the final-layer tap.
    tap = proto.get("tap", "final_layer_x_norm_patchtokens")
    if expect_tap is not None and tap != expect_tap:
        raise ValueError(
            f"head {path} was trained with tap={tap!r} but this encoder's "
            f"tap is {expect_tap!r} (protocol feature_layers="
            f"{proto.get('feature_layers')!r}) — a head trained on one tap "
            f"scored through another reads plausible-but-wrong AP"
        )
    if proto.get("head_arch", "centernet") == "plaindetr":
        from models.waymo_detr_head import WaymoDETRHead

        head = WaymoDETRHead(
            input_dim=input_dim, hidden_dim=hidden,
            num_queries_one2one=int(proto.get("queries_one2one", 300)),
            num_queries_one2many=int(proto.get("queries_one2many", 300)),
            det_fpn=bool(proto.get("det_fpn", False)),
            image_size=img,
        )
    else:
        # Missing keys default to the protocol head.
        head = WaymoTaskHead(input_dim=input_dim, hidden_dim=hidden,
                             det_up_steps=int(proto.get("up_steps", 1)),
                             det_neck=str(proto.get("det_neck", "ladder")))
    head.det.load_state_dict(ckpt["det"], strict=True)
    head.depth.load_state_dict(ckpt["depth"], strict=True)
    head.eval().to(device)
    return head, ckpt.get("encoder_source", "?")


@torch.no_grad()
def decode_rows(head, z_tokens: torch.Tensor, pps: int, depth_head=None):
    """[R, T', N, D] latent rows → (per-frame decoded dets, depth [R,T',h,w]).

    ``depth_head`` (``--depth-head hook``) replaces the stage-2 head's depth
    branch with another DepthHead on the same grid (same class, same
    log-depth [R·T', 1, 4H, 4W] output). fp32 outside autocast."""
    R, Tp, N, D = z_tokens.shape
    grid = tokens_to_grid(z_tokens.float().reshape(R * Tp, N, D), pps)
    out = head(grid)
    if getattr(head, "det_arch", "centernet") == "plaindetr":
        from models.waymo_detr_head import decode_plaindetr

        decoded = decode_plaindetr(out["det"], image_size=IMAGE_SIZE)
    else:
        decoded = decode_centernet(out["det"], image_size=IMAGE_SIZE)
    d_log = out["depth"] if depth_head is None else depth_head(grid)
    dh, dw = d_log.shape[-2:]
    depth = d_log.exp().squeeze(1).reshape(R, Tp, dh, dw)
    return decoded, depth.cpu()


@torch.no_grad()
def encode_clip_batch(encoder, videos: torch.Tensor, device):
    """bf16 autocast + upcast, ALWAYS — the exact latent recipe the stage-2
    heads trained on (``train_waymo_heads.extract_grid_latents``)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return encoder([videos.to(device, non_blocking=True)]).float()


_RANKED_FORK_STATE = None


def _ranked_cam_bucket(cam):
    """One per-camera ranked COCO pass in a fork child (CPU-pure).

    The parent pre-partitions dets/ids by camera BEFORE forking, so this child
    touches only its own slice. A child that scanned the full list would dirty
    every dict's refcount and copy the whole heap."""
    coco_gt, dets_by_cam, ids_by_cam = _RANKED_FORK_STATE
    return evaluate_ranked_coco(coco_gt, dets_by_cam[cam], ids_by_cam[cam])


def _shard_fingerprint(args) -> dict:
    """Everything that changes what a shard computes — a stale pickle from a
    different config in the same --out dir must be refused, not merged."""
    keys = ("run_dir", "checkpoint", "stub", "head", "data_root", "split",
            "n_futures", "num_steps", "clip_batch", "future_batch",
            "max_clips", "heads", "bf16", "seed", "tau_grid",
            "guidance_scale", "guidance_mode", "depth_head")
    return {k: getattr(args, k) for k in keys}


def run_shard(rank: int, world: int, gpu_index: int,
              args: argparse.Namespace) -> dict:
    """The full sampling pass over this shard's clips (range(n)[rank::world]).

    Setup order is seed -> model instantiate -> dataset. With world>1 the
    results are statistically equivalent to one process, not bitwise
    (per-shard seed = seed + rank, and batch composition moves bf16 encode
    numerics by ulps). Metrics are NOT
    computed here — accumulators go back to main(), which scores once.
    """
    device = torch.device(f"cuda:{gpu_index}")
    set_seed(args.seed + rank, device_specific=False)
    tag = "" if world == 1 else f" r{rank}"

    # ---- model / encoder -------------------------------------------------- #
    # The head's protocol names the encoder input size it was trained at and
    # its tap; the pristine encoder is built at that size / tap, a run's
    # encoder must already match (checked once load_head runs).
    head_ckpt = torch.load(args.head, map_location="cpu", weights_only=False)
    head_img = head_image_size(head_ckpt)
    head_layers = head_feature_layers(head_ckpt)
    run_dir = Path(args.run_dir).resolve() if args.run_dir else None
    if run_dir is not None:
        model, ckpt_dir, step, e2e_run, expected_src, expected_step = load_model(
            run_dir, args.checkpoint, device)
        encoder = model.encoder
        det_row = model.z_objective == "regression"
    else:
        model, ckpt_dir, step, det_row, e2e_run = None, None, None, False, False
        expected_src, expected_step = "pristine", None
        encoder = load_pristine_encoder(device, image_size=head_img,
                                        feature_layers=head_layers)
    if int(encoder.image_size) != head_img and not args.allow_head_mismatch:
        raise SystemExit(
            f"head {args.head} trained at encoder image_size {head_img}; this "
            f"target's encoder runs at {int(encoder.image_size)} — resolution "
            f"mismatch (pass --allow-head-mismatch to run off-protocol)"
        )
    # Dataset AFTER the model: an action-conditioned checkpoint
    # (action_dim > 0) hard-requires actions in every sample() call, so the
    # loader must emit them (ego-motion sidecar).
    need_actions = model is not None and not model.action_free
    heads_set = tuple(h.strip() for h in args.heads.split(",") if h.strip())
    if "det" not in heads_set:
        raise SystemExit("--heads must include det (the benchmark is "
                         "detection-ranked)")
    want_depth = "depth" in heads_set
    hook_depth = None
    if args.depth_head == "hook":
        if not want_depth:
            raise SystemExit("--depth-head hook needs --heads det,depth")
        if model is None or getattr(model, "task_hook_kind", None) != "waymo":
            raise SystemExit("--depth-head hook needs --run-dir of a "
                             "task_hook=waymo run (its model.task_head.depth)")
        hook_depth = model.task_head.depth.eval()
    ds = WaymoDataset(
        args.data_root, "validation", emit_depth=want_depth,
        emit_metadata=True, hflip_prob=0.0,  # never flip at eval
        val_mini=(args.split == "val_mini"), emit_actions=need_actions,
    )
    n_clips = len(ds) if args.max_clips == 0 else min(args.max_clips, len(ds))

    if args.stub:
        n_futures = 1
        default_out = (
            run_dir / f"benchmark_waymo/stub_{args.stub}_step{step}_{args.split}"
            if run_dir is not None
            else REPO / f"outputs/waymo_stub_{args.stub}"
        )
    else:
        n_futures = 1 if det_row else args.n_futures
        name = f"step{step}_N{n_futures}_k{args.num_steps}_{args.split}"
        default_out = run_dir / f"benchmark_waymo/{name}"
    out_dir = Path(args.out) if args.out else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    pps = int(encoder.patches_per_side)
    depth_res = 4 * pps  # DepthHead emits 4H x 4W
    head, head_src = load_head(
        args.head, int(encoder.backbone_dim), device,
        expect_image_size=(None if args.allow_head_mismatch
                           else int(encoder.image_size)),
        expect_tap=(None if args.allow_head_mismatch else encoder.tap_name),
        ckpt=head_ckpt,
    )
    # Head↔target protocol assert (the fairness rule): e2e runs read out
    # through their OWN stage-2 head; frozen runs and pristine-encoder
    # stubs through the shared pristine head. A mismatched pair runs fine
    # and prints plausible numbers — exactly the failure to refuse here.
    head_step = head_ckpt.get("encoder_step")
    if (not args.allow_head_mismatch
            and not head_matches_target(head_src, head_step,
                                        expected_src, expected_step)):
        raise SystemExit(
            f"head/target mismatch: head was trained on encoder_source="
            f"{head_src!r} (encoder_step={head_step}) but this target requires "
            f"{expected_src!r} (step={expected_step}) "
            f"(e2e runs → own stage-2 head; frozen init_from fine-tunes → "
            f"the init parent's head; plain frozen runs and stubs → "
            f"pristine). A moved head needs the same run directory name and "
            f"the same step (if it records one). Pass --allow-head-mismatch to run "
            f"off-protocol."
        )
    if rank == 0:
        print(f"[bench] {n_clips} clips ({args.split}); head from {args.head} "
              f"(encoder_source={head_src}); encoder image_size "
              f"{int(encoder.image_size)} (pps {pps}), label frame "
              f"{IMAGE_SIZE}, depth grid {depth_res}")
        print(f"[bench] tap={encoder.tap_name}")
        if world > 1:
            print(f"[bench] sharded over {world} GPUs (clips striped "
                  f"rank::world; per-shard seed = seed + rank)", flush=True)

    # ---- pass over clips --------------------------------------------------- #
    pred_dets: list[dict] = []      # COCO dicts, prediction_id-tagged
    oracle_dets: list[dict] = []
    target_ids: list[int] = []
    depth_detail: dict = defaultdict(dict)        # clip -> pid -> Eigen metrics
    oracle_depth_scores: list[dict] = []
    horizon_absrel = torch.zeros(16 - N_CONTEXT)
    horizon_n = 0
    t0 = time.time()
    n_done = 0
    my_clips = list(range(n_clips))[rank::world]
    n_shard = len(my_clips)

    def sample_rows(z_rep: torch.Tensor,
                    a_rep: torch.Tensor | None = None) -> torch.Tensor:
        outs = []
        for lo in range(0, z_rep.shape[0], args.future_batch):
            chunk = z_rep[lo : lo + args.future_batch].to(device)
            ctx = dict(video=None, mode="world_model",
                       n_context_blocks=N_CONTEXT, z_clean=chunk,
                       num_steps=args.num_steps, tau_grid=args.tau_grid,
                       guidance_scale=args.guidance_scale,
                       guidance_mode=args.guidance_mode)
            if a_rep is not None:
                ctx["action"] = a_rep[lo : lo + args.future_batch].to(device)
            if args.bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model.sample(**ctx)
            else:
                out = model.sample(**ctx)
            outs.append(out["z_pred"][:, N_CONTEXT:].float())
        return torch.cat(outs)

    for base in range(0, n_shard, args.clip_batch):
        idxs = my_clips[base : base + args.clip_batch]
        items = [ds[i] for i in idxs]
        videos = torch.stack([it["video"]["main"] for it in items])
        if want_depth:
            gt_depth = torch.stack([it["depth"] for it in items])  # [C,16,256,256]
            gt_depth = F.interpolate(
                gt_depth[:, N_CONTEXT:].reshape(-1, 1, 256, 256),
                size=(depth_res, depth_res), mode="bilinear",
                align_corners=False,
            ).reshape(len(items), 16 - N_CONTEXT, depth_res, depth_res)
        else:
            gt_depth = None
        z_clean = encode_clip_batch(encoder, videos, device)
        C = len(items)
        Th = 16 - N_CONTEXT

        def frame_meta(it):
            ids = it["image_ids"][N_CONTEXT:].tolist()
            hw = [it["orig_hw"].tolist()] * Th
            return ids, hw

        # ---- oracle: heads on GT target latents (every run) -------------- #
        dec_o, depth_o = decode_rows(head, z_clean[:, N_CONTEXT:], pps,
                                     hook_depth)
        for i, it in enumerate(items):
            ids, hw = frame_meta(it)
            target_ids.extend(ids)
            oracle_dets.extend(
                decoded_to_coco(dec_o[i * Th : (i + 1) * Th], ids, hw)
            )
            if want_depth:
                oracle_depth_scores.append(
                    depth_metrics(depth_o[i], gt_depth[i])
                )

        # ---- prediction rows ---------------------------------------------- #
        if args.stub == "oracle":
            n_done += C
            continue  # oracle IS the prediction; already recorded above
        if args.stub == "copy-last":
            z_rep = z_clean[:, N_CONTEXT - 1 : N_CONTEXT].expand(-1, Th, -1, -1)
            z_pred = z_rep
        else:
            z_rep = z_clean.repeat_interleave(n_futures, dim=0)
            a_rep = (
                torch.stack([it["action"] for it in items])
                .repeat_interleave(n_futures, dim=0)
                if need_actions else None
            )
            z_pred = sample_rows(z_rep, a_rep)  # [(C·N), Th, N, D]

        dec_p, depth_p = decode_rows(head, z_pred, pps, hook_depth)
        for i, it in enumerate(items):
            ids, hw = frame_meta(it)
            clip_key = int(it["clip_id"])
            for k in range(n_futures):
                r = i * n_futures + k
                fr = dec_p[r * Th : (r + 1) * Th]
                pred_dets.extend(
                    decoded_to_coco(fr, ids, hw,
                                    prediction_id=k if not det_row else None)
                )
                if want_depth:
                    depth_detail[clip_key][k] = depth_metrics(
                        depth_p[r], gt_depth[i])
                    per_h = torch.tensor([
                        depth_metrics(depth_p[r, t : t + 1],
                                      gt_depth[i, t : t + 1])
                        ["abs_rel"] for t in range(Th)
                    ])
                    horizon_absrel += per_h.nan_to_num(0.0)
                    horizon_n += 1
        n_done += C
        if (base // args.clip_batch) % 10 == 0:
            dt = time.time() - t0
            print(f"[bench{tag}] {n_done}/{n_shard} clips ({dt:.0f}s, "
                  f"{dt / max(1, n_done):.2f} s/clip)", flush=True)

    return {
        "pred_dets": pred_dets,
        "oracle_dets": oracle_dets,
        "target_ids": target_ids,
        "depth_detail": {k: dict(v) for k, v in depth_detail.items()},
        "oracle_depth_scores": oracle_depth_scores,
        "horizon_absrel": horizon_absrel,
        "horizon_n": horizon_n,
        "meta": {
            "step": step,
            "ckpt_dir": str(ckpt_dir) if ckpt_dir else None,
            "head_src": head_src,
            "e2e_run": bool(e2e_run),
            "det_row": det_row,
            "n_futures": n_futures,
            "pps": pps,
            "encoder_image_size": int(encoder.image_size),
            "depth_res": depth_res,
            "n_clips": n_clips,
            "want_depth": want_depth,
            "depth_head": args.depth_head,
            "heads": list(heads_set),
            "out_dir": str(out_dir),
        },
    }


def _shard_entry(rank: int, world: int, gpu_index: int,
                 args: argparse.Namespace) -> None:
    """Spawn target: run one shard, pickle the accumulators for the parent.
    An existing pickle is a completed shard from an interrupted run of the
    SAME config (fingerprint-checked at merge) — skip, free resume."""
    import pickle

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"shard_{rank}of{world}.pkl"
    if path.exists():
        print(f"[bench r{rank}] {path.name} exists — skipping (resume)")
        return
    res = run_shard(rank, world, gpu_index, args)
    res["shard_fingerprint"] = _shard_fingerprint(args)
    tmp = path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)


def main() -> None:
    args = parse_args()
    if args.run_dir is None and args.stub is None:
        raise SystemExit("pass --run-dir and/or --stub (--run-dir + --stub "
                         "= that stub under the run's own encoder + head)")
    gpus = ([int(g) for g in args.gpus.split(",") if g.strip()]
            if args.gpus else [args.gpu])
    world = len(gpus)
    if world > 1 and not args.out:
        raise SystemExit("--gpus with >1 GPU requires --out (shard pickles "
                         "and the merged results.json land there)")
    t0 = time.time()

    from pycocotools.coco import COCO

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(Path(args.data_root)
                            / "annotations/instances_val2020.json"))

    if world == 1:
        shards = [run_shard(0, 1, gpus[0], args)]
    else:
        # Parent stays CUDA-free (a stray context on gpus[0] would trip
        # other launchers' occupancy guards); children are spawned, not
        # forked — CUDA re-inits cleanly per process.
        import multiprocessing as mp
        import pickle

        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_shard_entry, args=(r, world, g, args))
                 for r, g in enumerate(gpus)]
        for pr in procs:
            pr.start()
        for pr in procs:
            pr.join()
        bad = [(r, pr.exitcode) for r, pr in enumerate(procs)
               if pr.exitcode != 0]
        if bad:
            raise SystemExit(
                f"shard workers failed (rank, exitcode): {bad} — completed "
                f"shards keep their pickles; rerun the same command to "
                f"resume from them")
        fp = _shard_fingerprint(args)
        shards = []
        for r in range(world):
            path = Path(args.out) / f"shard_{r}of{world}.pkl"
            ts = time.time()
            print(f"[bench] loading {path.name} "
                  f"({path.stat().st_size / 1e9:.1f} GB) ...", flush=True)
            with open(path, "rb") as f:
                s = pickle.load(f)
            print(f"[bench] loaded {path.name} ({time.time() - ts:.0f}s)",
                  flush=True)
            if s.get("shard_fingerprint") != fp:
                raise SystemExit(
                    f"{path} was produced by a DIFFERENT config — delete "
                    f"{args.out}/shard_*.pkl and rerun")
            shards.append(s)

    # ---- merge (rank order; every consumer below is order-invariant) ------ #
    pred_dets = [d for s in shards for d in s["pred_dets"]]
    oracle_dets = [d for s in shards for d in s["oracle_dets"]]
    target_ids = [i for s in shards for i in s["target_ids"]]
    depth_detail = {}
    for s in shards:
        depth_detail.update(s["depth_detail"])   # clip ids disjoint by shard
    oracle_depth_scores = [m for s in shards
                           for m in s["oracle_depth_scores"]]
    horizon_absrel = sum(s["horizon_absrel"] for s in shards)
    horizon_n = sum(s["horizon_n"] for s in shards)
    meta = shards[0]["meta"]
    step, det_row = meta["step"], meta["det_row"]
    n_futures, want_depth = meta["n_futures"], meta["want_depth"]
    out_dir = Path(meta["out_dir"])

    # ---- metrics + results.json -------------------------------------------- #
    print(f"[bench] merged: {len(pred_dets):,} pred dets, "
          f"{len(oracle_dets):,} oracle dets, {len(set(target_ids)):,} "
          f"frames — scoring (stages announce themselves)", flush=True)
    coco: dict = {}
    depth: dict = {}
    oracle = evaluate_plain_coco(coco_gt, oracle_dets, target_ids,
                                 prefix="Oracle", verbose=True)
    if want_depth:
        depth.update({f"oracle_{k}": v
                      for k, v in mean_depth_metrics(
                          oracle_depth_scores).items()})

    if args.stub == "oracle":
        semantics = "oracle"
    elif args.stub == "copy-last" or det_row:
        prefix = "CopyLast" if args.stub else "Det"
        coco = evaluate_plain_coco(coco_gt, pred_dets, target_ids,
                                   prefix=prefix, verbose=True)
        semantics = "single-future (no ranking; det recall ≠ flow recall)"
        if want_depth:
            flat = [pids[0] for pids in depth_detail.values()]
            depth.update(mean_depth_metrics(flat))
    else:
        coco = evaluate_ranked_coco(coco_gt, pred_dets, target_ids,
                                    verbose=True)
        semantics = f"ranked best/median/worst over N={n_futures}"
        if want_depth:
            # Selection by AbsRel; every Eigen metric reported for the
            # selected future (see utils.waymo_metrics.ranked_depth).
            depth.update(ranked_depth(depth_detail))
        if args.per_camera:
            # Clips are single-camera, so per-camera ranked stats = the
            # same instrument on the camera's (dets, ids) subset. The 5
            # passes fork in parallel (COW; CPU-pure children).
            cam_of = {int(i): int(img.get("camera_id", 1))
                      for i, img in coco_gt.imgs.items()}
            if not any("camera_id" in img for img in coco_gt.imgs.values()):
                raise SystemExit(
                    "--per-camera: no image in this tree's COCO GT carries "
                    "camera_id — every bucket would silently collapse to "
                    "cam1, duplicating the pooled result. Re-export the "
                    "tree with camera tags or drop the flag."
                )
            cams = sorted({cam_of.get(int(i), 1) for i in target_ids})
            tc = time.time()
            print(f"[bench] per-camera: forking {len(cams)} ranked passes "
                  f"(children run quiet, ~1/{len(cams)} data each) ...",
                  flush=True)
            # Partition once here (order-preserving).
            dets_by_cam = {c: [] for c in cams}
            for d in pred_dets:
                dets_by_cam.setdefault(
                    cam_of.get(int(d["image_id"]), 1), []).append(d)
            ids_by_cam = {c: [] for c in cams}
            for i in target_ids:
                ids_by_cam.setdefault(cam_of.get(int(i), 1), []).append(i)
            global _RANKED_FORK_STATE
            _RANKED_FORK_STATE = (coco_gt, dets_by_cam, ids_by_cam)
            try:
                import multiprocessing as _mp
                with _mp.get_context("fork").Pool(len(cams)) as pool:
                    for cam, r in zip(cams,
                                      pool.map(_ranked_cam_bucket, cams)):
                        coco.update({f"cam{cam}_{k}": v
                                     for k, v in r.items()})
            finally:
                _RANKED_FORK_STATE = None
            print(f"[bench] per-camera done ({time.time() - tc:.0f}s)",
                  flush=True)

    results = {
        "config": {
            "run_dir": args.run_dir,
            "checkpoint": meta["ckpt_dir"],
            "step": step,
            "stub": args.stub,
            "head": args.head,
            "head_encoder_source": meta["head_src"],
            "split": args.split,
            "n_futures": n_futures,
            "num_steps": args.num_steps,
            "n_clips": meta["n_clips"],
            "n_context_blocks": N_CONTEXT,
            "seed": args.seed,
            "tau_grid": args.tau_grid,
            "guidance_scale": args.guidance_scale,
            "guidance_mode": args.guidance_mode,
            "clip_batch": args.clip_batch,
            "heads": meta["heads"],
            "depth_head": meta.get("depth_head", "stage2"),
            "per_camera": bool(args.per_camera),
            "future_batch": args.future_batch,
            "encode_bf16": True,   # stage-2 parity, not a knob
            "sample_bf16": bool(args.bf16),
            # Encoder frame vs the 512-px label frame; depth is
            # scored on the head's own 4*pps grid (not cross-resolution).
            "encoder_image_size": meta["encoder_image_size"],
            "patches_per_side": meta["pps"],
            "label_image_size": IMAGE_SIZE,
            "depth_res": meta["depth_res"],
            "e2e_run": meta["e2e_run"],
            # Sharded eval: clips striped rank::world, one process
            # per GPU, merged + scored once here.
            "gpus": gpus,
            "world_size": world,
            "shard_seeds": [args.seed + r for r in range(world)],
            "evaluator_semantics": semantics,
            "ranking_note": "COCO and depth rank futures independently "
                            "(per-metric ranking, by design)",
        },
        "coco": {**coco, **oracle},
        "depth": depth,
        "depth_abs_rel_per_horizon": (
            (horizon_absrel / max(1, horizon_n)).tolist() if horizon_n else None
        ),
        "wall_clock_s": time.time() - t0,
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    if world > 1:
        for r in range(world):
            (Path(args.out) / f"shard_{r}of{world}.pkl").unlink(
                missing_ok=True)
    # AP_large (COCO-large only) is the headline: small and medium objects
    # are not resolvable from the 512² latents.
    key_line = {k: round(v, 2) for k, v in coco.items()
                if k.endswith(("_AP", "_AP_50", "_AP_large"))}
    print(f"[bench] {semantics}; {key_line}; "
          f"oracle AP={oracle.get('Oracle_AP', float('nan')):.2f}; "
          f"depth={ {k: round(v, 4) for k, v in depth.items()} } "
          f"→ {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
