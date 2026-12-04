"""Stage-2 offline Waymo head training + oracle check.

The stage-2 heads are the primary readout of the Waymo models. Both heads
(CenterNet or Plain-DETR det + log-depth) train JOINTLY in one loop: latent
extraction dominates the cost and the heads share no parameters, so the
summed loss is equivalent to separate runs. ``--heads`` picks a subset.

Protocol constants of the CenterNet head:
4 epochs, AdamW lr 1e-3, wd 1e-4, batch 8 clips (all 16 frames flattened
to (B·16) rows), bf16 autocast (head params fp32), additive latent noise
σ=0.1, grad clip 1.0, cosine anneal per epoch, seed 42. No latent cache.

Encoder source:
- default: the PRISTINE backbone from ``configs/model/dpc_waymo.yaml``
  (frozen-encoder runs share this one head);
- ``--run-dir``: a trained run's encoder from its checkpoint (REQUIRED
  for e2e runs — only own-encoder heads are valid readouts there).
The head file records it as ``encoder_source`` + ``encoder_step``.

Data roots (multi-camera corpus): the converter numbers clip_id and
image_id with per-run global counters, so each converter run owns its own
export tree. The 5-view corpus is therefore 16 shard trees
(``$WAYMO_ROOT/shard00..15``, each holding all 5 cameras; sharded only
for conversion speed). ``--data-roots`` takes a comma list and trains over
the concatenation; ``--data-root`` stays the single-root alias.
``--cameras`` keeps only the given ``camera_name`` values in EVERY dataset
this script builds (training AND the eval), so ``--cameras 1`` holds
the whole run front-only. The eval always reads ONE root
(``--eval-data-root``, default ``$WAYMO_ROOT/val``), because its COCO
GT file is per-tree. ``--max-boxes`` pads every root's box tensor
to one width; it is only needed when trees packaged at different widths are
mixed, because the default collate refuses to stack [16, 96, 5] with
[16, 128, 5].

One training run therefore produces ONE eval reading. ``--eval-only
<head.pt>`` scores an already-saved head against any other tree or camera
subset after the fact: it skips all training, reads the head's width, head
set and training provenance from the checkpoint, runs the SAME
``ksw1_oracle_eval``, and writes its own JSON (the head file and the
training-time ``ksw1_oracle.json`` are never touched).

Oracle check (after training, on validation val_mini, TARGET frames 4–15,
oracle latents): Oracle_AP_50 ≥ 10 AND oracle AbsRel ≤ 0.20. The third
leg — 64-clip train-subset overfit AP50 ≥ 30 — runs separately via
``--overfit-smoke`` (reduced protocol, no checkpoint written).

Study knobs (every default is the protocol value): ``--epochs``,
``--hidden-dim`` (CenterNet width), ``--latents-dir``
(pre-extracted bf16 tokens; skips the per-step encoder forward),
``--latents`` (the multi-root form: every root reads its OWN default latents
dir), ``--eval-epochs`` (mid-run oracle evals + checkpoints),
``--steps-per-epoch`` (cap the optimizer steps per epoch).

``--feature-layers`` (mean of the given 1-indexed DINOv3 blocks' final-LN'd
output, e.g. ``3,6,9,12``; unset = the single final-layer tap; incompatible
with ``--latents``/``--latents-dir``) and ``--hflip`` (per-clip random
horizontal flip p=0.5 on the TRAIN dataset only; incompatible with
``--latents``/``--latents-dir`` and ``--overfit-smoke``) are recorded in the
head protocol.

``--steps-per-epoch N`` lets corpora of different sizes run the SAME step
count on the SAME LR trajectory. The cap draws a fresh random subset every
epoch (``RandomSampler`` with ``num_samples``), so the epochs still see
different data. The cosine schedule is unchanged: ``T_max=epochs``, one
``scheduler.step()`` per epoch, exactly as uncapped.

Head architecture: ``--det-arch plaindetr`` swaps the CenterNet det head for
the DINOv3 frozen-backbone Plain-DETR recipe (``models/waymo_detr_head.py``).
Data, batch, seed, eval protocol and epoch grid are unchanged; the OPTIMIZER
follows the architecture's own recipe — AdamW lr 2e-4, wd 0.05 (norm/bias
excluded), grad clip 0.1, linear warmup min(1000, total/10) steps — because
DETR-family heads diverge under the CenterNet lr 1e-3. All recipe values land
in the checkpoint's ``protocol`` dict.

Usage (needs WAYMO_ROOT, or explicit --data-roots / --eval-data-root):
    # detection head of an end-to-end run, 4 GPUs
    torchrun --nproc_per_node=4 scripts/train_waymo_heads.py \\
        --run-dir <run_dir> --det-arch plaindetr --decoder-checkpoint \\
        --noise-std 0.0 --heads det --epochs 10 --hflip --eval-epochs 2,5,8 \\
        --eval-batch 24 --save-every-steps 500 --resume \\
        --out <head_dir>/head_epoch10.pt
    # re-score a saved head (camera 1 of the 5-camera val tree)
    uv run python scripts/train_waymo_heads.py --gpu 2 --run-dir <run_dir> \\
        --eval-only <head_dir>/head_epoch10.pt \\
        --eval-data-root $WAYMO_ROOT/val --cameras 1
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler, Subset

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data.waymo import (  # noqa: E402
    WaymoDataset,
    build_multi_root_dataset,
    latents_dir_name,
)
from models.heatmap_head import tokens_to_grid  # noqa: E402
from models.waymo_detr_head import (  # noqa: E402
    K_ONE2MANY,
    LAMBDA_ONE2MANY,
    WaymoDETRHead,
    build_detr_criterion,
    decode_plaindetr,
    plaindetr_loss,
)
from models.waymo_heads import (  # noqa: E402
    LABEL_IMAGE_SIZE,
    WaymoTaskHead,
    build_centernet_targets,
    centernet_loss,
    decode_centernet,
    silog_loss,
)
from utils.seeding import set_seed  # noqa: E402
from utils.waymo_metrics import (  # noqa: E402
    decoded_to_coco,
    depth_metrics,
    evaluate_plain_coco,
)

# Stage-2 protocol constants (CenterNet head).
EPOCHS = 4
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_CLIPS = 8
NOISE_STD = 0.1
GRAD_CLIP = 1.0
SEED = 42
N_CONTEXT = 4   # this eval and the benchmark score target frames 4..15
# Box / COCO / decode frame = the packaged labels' 512-px space, NOT the
# encoder input (--image-size). One source of truth: models.waymo_heads.
IMAGE_SIZE = LABEL_IMAGE_SIZE

# Standard protocol: train on all five cameras (the 16 shard trees under
# $WAYMO_ROOT), evaluate on the five-camera validation tree, detection only.
# Empty without WAYMO_ROOT; main() then asks for explicit roots.
_X5 = os.environ.get("WAYMO_ROOT", "")
DEFAULT_DATA_ROOTS = ",".join(f"{_X5}/shard{i:02d}" for i in range(16)) if _X5 else ""
DEFAULT_EVAL_ROOT = f"{_X5}/val" if _X5 else ""

# Plain-DETR recipe constants (--det-arch plaindetr; recorded in the
# checkpoint protocol dict — see the docstring for why they differ from
# the CenterNet protocol constants above).
DETR_LR = 2e-4
DETR_WEIGHT_DECAY = 0.05
DETR_GRAD_CLIP = 0.1
DETR_WARMUP_CAP = 1000



def build_encoder(run_dir: str | None, device: torch.device,
                  checkpoint: str | None = None,
                  image_size: int | None = None,
                  feature_layers: tuple[int, ...] | None = None):
    """Pristine encoder from the model config, or a run's trained encoder.
    Returns ``(encoder, source, step)``: ``"pristine"`` / None, or the run
    directory and the step of the checkpoint loaded.

    ``image_size`` is the ENCODER input size: for the pristine
    encoder it overrides the yaml's ``encoder.image_size`` (the encoder
    resizes the 512-px clips on the fly); for a run dir the run's own config
    is authoritative and a differing request is refused — a trained encoder
    is never re-instantiated at another resolution. The box/label frame is
    always 512 (``IMAGE_SIZE``), independent of this.

    ``feature_layers`` is the same shape of knob:
    for the pristine encoder it overrides the yaml's ``encoder.feature_layers``
    (``None`` = the final-layer tap, ``(3, 6, 9, 12)`` = the mean-pooled
    multi-layer tap); for a run dir the run's own value is authoritative and
    a differing request is refused.
    """
    import hydra
    from omegaconf import OmegaConf
    from utils.checkpoint import load_run_config

    if run_dir is None:
        cfg = OmegaConf.load(REPO / "configs/model/dpc_waymo.yaml")
        if image_size is not None:
            cfg.encoder.image_size = int(image_size)
        if feature_layers is not None:
            cfg.encoder.feature_layers = list(feature_layers)
        encoder = hydra.utils.instantiate(cfg.encoder)
        source, step = "pristine", None
    else:
        from serving.dpc_policy import pick_checkpoint

        rd = Path(run_dir).resolve()
        cfg = load_run_config(rd / ".hydra/config.yaml")
        run_img = int(cfg.model.encoder.get("image_size", 512))
        if image_size is not None and int(image_size) != run_img:
            raise SystemExit(
                f"--image-size {image_size} but run {rd} trained its encoder at "
                f"image_size {run_img}; the run config is authoritative — drop "
                f"--image-size or pass {run_img}"
            )
        run_layers = cfg.model.encoder.get("feature_layers", None)
        run_layers = tuple(int(x) for x in run_layers) if run_layers else None
        if feature_layers is not None and tuple(feature_layers) != run_layers:
            raise SystemExit(
                f"--feature-layers {list(feature_layers)} but run {rd} trained "
                f"its encoder with feature_layers "
                f"{list(run_layers) if run_layers else None}; the run config "
                f"is authoritative — drop --feature-layers or pass "
                + (",".join(str(x) for x in run_layers) if run_layers
                   else "nothing (this run's tap is final-layer)")
            )
        model = hydra.utils.instantiate(cfg.model)
        # Default: latest complete checkpoint; `checkpoint` pins another one.
        if checkpoint:
            ckpt = Path(checkpoint)
            if not ckpt.is_absolute():
                ckpt = rd / ckpt
            if not (ckpt / "model.safetensors").is_file():
                raise FileNotFoundError(f"no model.safetensors under {ckpt}")
        else:
            ckpt = pick_checkpoint(rd)
        from safetensors.torch import load_file

        model.load_state_dict(load_file(ckpt / "model.safetensors"), strict=True)
        encoder = model.encoder
        source = str(rd)
        meta = ckpt / "metadata.json"
        step = json.loads(meta.read_text()).get("step") if meta.is_file() else None
        print(f"[encoder] loaded from {ckpt}")
    # Stage-2 heads need the raw-patch-lattice contract: 'identity' provides
    # it verbatim; 'selfattn' keeps the same shape contract (patches_per_side /
    # num_query_tokens / out_dim) and is equally acceptable. Every param is
    # frozen right below (stage-2 extracts fixed features; it never trains the
    # encoder).
    if getattr(encoder, "resampler_type", None) not in ("identity", "selfattn"):
        raise ValueError(
            "stage-2 heads need the identity or selfattn resampler (grid-"
            f"preserving); got {getattr(encoder, 'resampler_type', None)!r}"
        )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    print(f"[encoder] image_size={int(encoder.image_size)} "
          f"patches_per_side={int(encoder.patches_per_side)} "
          f"(label frame {IMAGE_SIZE})", flush=True)
    print(f"[encoder] tap={encoder.tap_name}", flush=True)
    return encoder.to(device), source, step


def extract_grid_latents(
    encoder, video: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """uint8 [B, T, 3, H, W] → fp32 grid latents [(B·T), D, pps, pps]
    (pps = encoder.patches_per_side: 32 at the 512² input, 16 at 256²)."""
    B, T = video.shape[:2]
    H = int(encoder.patches_per_side)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        z = encoder([video.to(device, non_blocking=True)])  # [B, T, N, D]
    return tokens_to_grid(z.float().reshape(B * T, z.shape[2], z.shape[3]), H)


class _SkippableSampler(torch.utils.data.Sampler):
    """Materialize the base sampler's permutation and drop its first
    ``skip`` indices ONCE (the next ``__iter__`` starts from 0 again). With
    ``drop_last=True`` and ``skip = k * BATCH_CLIPS`` this yields exactly
    batches k, k+1, ... of the un-skipped epoch — the mid-epoch ``--resume``
    seam. The base sampler must be a pure function of its generator's seed
    (re-seeded per epoch in the training loop).

    Under torchrun (``world > 1``) the permutation is truncated to
    a multiple of ``batch_clips`` and rank ``r`` takes ``idx[skip:][r::world]``
    with a per-rank loader batch of ``batch_clips // world``: global step k
    on every rank draws from the SAME batch_clips-clip window the 1-GPU
    run's batch k holds, so the data schedule is launch-shape-invariant
    and every rank runs the same number of steps (no straggler collective).
    ``batch_clips`` is the GLOBAL batch."""

    def __init__(self, base, rank: int = 0, world: int = 1,
                 batch_clips: int = BATCH_CLIPS):
        self.base, self.skip = base, 0
        self.rank, self.world = rank, world
        self.batch_clips = int(batch_clips)

    def _n(self) -> int:
        return len(self.base) // self.batch_clips * self.batch_clips

    def __iter__(self):
        idx = list(self.base)[: self._n()]
        out, self.skip = idx[self.skip:], 0
        return iter(out[self.rank::self.world])

    def __len__(self) -> int:
        return (self._n() - self.skip) // self.world


class DetTargetDataset(torch.utils.data.Dataset):
    """Wraps the train dataset to build per-clip CenterNet targets in the
    DataLoader workers. The splat loop is row-independent, so per-clip
    building is value-identical to a per-batch call, but off the main
    process."""

    def __init__(self, base, grid: int):
        self.base, self.grid = base, int(grid)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        item = self.base[idx]
        if "boxes" in item:
            item["det_targets"] = build_centernet_targets(
                item["boxes"], item["boxes_count"], grid=self.grid,
                image_size=IMAGE_SIZE,
            )
        return item


def joint_loss(head, grid, batch, heads, device, detr_bundle=None):
    logs: dict[str, float] = {}
    total = grid.new_zeros(())
    if "det" in heads and detr_bundle is not None:
        criterion, weight_dict = detr_bundle
        det_out = head.det(grid)  # full Plain-DETR output dict (train mode)
        # Boxes stay on CPU: the per-frame target loop over GPU tensors
        # costs many device syncs per step; build_detr_targets moves the
        # filtered per-frame tensors to device itself.
        boxes = batch["boxes"].flatten(0, 1)                 # [(B·T), M, 5]
        counts = batch["boxes_count"].flatten(0, 1)
        det_loss, det_logs = plaindetr_loss(
            det_out, boxes, counts, criterion, weight_dict
        )
        total = total + det_loss
        logs.update(det_logs)
    elif "det" in heads:
        det_out = head.det(grid)
        if "det_targets" in batch:
            # Worker-built [B, T, ...] targets → [(B·T), ...] on device.
            tgt = {
                k: v.flatten(0, 1).to(device, non_blocking=True)
                for k, v in batch["det_targets"].items()
            }
        else:
            boxes = batch["boxes"].to(device).flatten(0, 1)  # [(B·T), M, 5]
            counts = batch["boxes_count"].to(device).flatten(0, 1)
            # Targets live on the head's OUTPUT grid.
            tgt = build_centernet_targets(
                boxes, counts, grid=det_out["heatmap"].shape[-1],
                image_size=IMAGE_SIZE,
            )
        det_loss, det_logs = centernet_loss(det_out, tgt)
        total = total + det_loss
        logs.update({k: float(v) for k, v in det_logs.items()})
    if "depth" in heads:
        gt = batch["depth"].to(device).flatten(0, 1)            # [(B·T), 256, 256]
        depth_loss = silog_loss(head.depth(grid), gt)
        total = total + depth_loss
        logs["depth_silog"] = float(depth_loss)
    return total, logs


# Fork-pool state for the per-camera COCOeval passes (ksw1_oracle_eval).
# Module-level so fork children inherit it copy-on-write; None outside the
# pool window.
_COCO_FORK_STATE = None


def _coco_eval_bucket(cam):
    """One COCOeval pass in a fork child: cam=None → pooled, else that
    camera's bucket. CPU-pure (pycocotools/numpy) — must never touch CUDA."""
    coco_gt, coco_dets, target_ids, cam_of = _COCO_FORK_STATE
    if cam is None:
        return evaluate_plain_coco(coco_gt, coco_dets, target_ids,
                                   prefix="Oracle")
    ids_c = [i for i in target_ids if cam_of.get(int(i), 1) == cam]
    dets_c = [
        d for d in coco_dets if cam_of.get(int(d["image_id"]), 1) == cam
    ]
    return evaluate_plain_coco(coco_gt, dets_c, ids_c,
                               prefix=f"Oracle_cam{cam}")


def emit_coco_dets(det_out, image_ids, orig_hw, top_k=100,
                   det_arch="centernet") -> list[dict]:
    """Decoded head outputs (512 space) → COCO dicts in ORIGINAL coords."""
    decode = decode_plaindetr if det_arch == "plaindetr" else decode_centernet
    decoded = decode(det_out, top_k=top_k, image_size=IMAGE_SIZE)
    return decoded_to_coco(decoded, image_ids, orig_hw, image_size=IMAGE_SIZE)


@torch.no_grad()
def ksw1_oracle_eval(encoder, head, data_root, device, heads,
                     cameras: tuple[int, ...] | None = None,
                     max_boxes: int | None = None,
                     val_mini: bool = True,
                     batch_clips: int | None = None,
                     per_camera: bool = False,
                     camera_breakdown: bool = False,
                     det_arch: str = "centernet") -> dict:
    """Decode ORACLE latents; COCO AP on target frames + depth.

    Heads run fp32 OUTSIDE autocast on upcast latents.

    ONE root on purpose: ``annotations/instances_val2020.json`` and the
    image_ids it keys on are per-export-tree, so a concatenated eval would
    mix two id spaces. ``cameras`` subsets the split before val_mini picks
    its first subclip per (parent_video, camera).

    ``val_mini=True`` (default) is the Oracle check split. ``val_mini=False``
    scores the WHOLE validation split (every subclip of every parent video);
    the mid-run gates always use val_mini. ``batch_clips``
    overrides BATCH_CLIPS for eval throughput (pure batching,
    value-identical).

    Two per-camera reports, both bucketing the SAME collected detections
    (restricting COCOeval to one camera's imgIds equals a separate per-camera
    pass; det only, depth means stay pooled):
    ``per_camera=True`` emits FLAT ``Oracle_cam{c}_*`` keys, bucketing by
    annotation ``camera_id`` in a fork pool;
    ``camera_breakdown=True`` emits a NESTED ``results["per_camera"]``
    dict keyed by the dataset's clip→camera map.
    """
    from pycocotools.coco import COCO

    ds = WaymoDataset(
        data_root, "validation", emit_depth="depth" in heads,
        emit_metadata=True, val_mini=val_mini, cameras=cameras,
        max_boxes=max_boxes,
        hflip_prob=0.0,  # never flip at eval
    )
    cam_of_clip = (
        {int(c): int(k) for c, k in zip(ds.df["clip_id"], ds.df["camera_name"])}
        if camera_breakdown else None
    )
    cam_ids: dict[int, list[int]] = {}
    # Own generator: keep the eval loader off the global CPU RNG so
    # mid-run evals do not shift later epochs' shuffle order.
    loader = DataLoader(ds, batch_size=int(batch_clips or BATCH_CLIPS),
                        shuffle=False, num_workers=4,
                        generator=torch.Generator().manual_seed(0))
    head.eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(Path(data_root) / "annotations/instances_val2020.json"))

    coco_dets: list[dict] = []
    target_ids: list[int] = []
    depth_scores: list[dict] = []
    n_clips = 0
    hm = dp = None
    # DPC_EVAL_PROFILE=1: per-phase wall-time accounting (loader wait /
    # GPU / host-side convert), printed every 10 batches. The cuda sync it
    # inserts changes timing only, never values.
    _prof = os.environ.get("DPC_EVAL_PROFILE") == "1"
    _tl = _tg = _tc = 0.0
    _nb = 0
    _t0 = time.perf_counter()
    for batch in loader:
        if _prof:
            _t1 = time.perf_counter()
            _tl += _t1 - _t0
        video = batch["video"]["main"]
        B, T = video.shape[:2]
        grid = extract_grid_latents(encoder, video, device)  # fp32, no noise
        out = head(grid)
        if _prof:
            torch.cuda.synchronize(device)
            _t2 = time.perf_counter()
            _tg += _t2 - _t1
        if "det" in heads:
            hm = {k: v.reshape(B, T, *v.shape[1:]) for k, v in out["det"].items()}
        if "depth" in heads:
            dp = out["depth"].reshape(B, T, *out["depth"].shape[2:])
        for i in range(B):
            ids = batch["image_ids"][i]
            tgt_slice = slice(N_CONTEXT, T)
            target_ids.extend(int(x) for x in ids[tgt_slice])
            if cam_of_clip is not None:
                cam = cam_of_clip[int(batch["clip_id"][i])]
                cam_ids.setdefault(cam, []).extend(
                    int(x) for x in ids[tgt_slice]
                )
            if "det" in heads:
                det_i = {k: v[i, tgt_slice] for k, v in hm.items()}
                coco_dets.extend(
                    emit_coco_dets(det_i, ids[tgt_slice],
                                   batch["orig_hw"][i].expand(T, 2)[tgt_slice],
                                   det_arch=det_arch)
                )
            if "depth" in heads:
                pred_m = dp[i, tgt_slice].exp().squeeze(1).cpu()  # [12, h, w]
                # GT is 256²; score at the head's output resolution (the
                # benchmark does the same resize).
                gt_m = F.interpolate(
                    batch["depth"][i, tgt_slice].unsqueeze(1),
                    size=pred_m.shape[-2:], mode="bilinear",
                    align_corners=False,
                ).squeeze(1)
                depth_scores.append(depth_metrics(pred_m, gt_m))
            n_clips += 1
        if _prof:
            _t0 = time.perf_counter()
            _tc += _t0 - _t2
            _nb += 1
            if _nb % 10 == 0:
                print(f"[prof] {_nb} batches ({n_clips} clips): "
                      f"load {_tl:.1f}s gpu {_tg:.1f}s conv {_tc:.1f}s",
                      flush=True)
        else:
            _t0 = time.perf_counter()

    results: dict = {"n_clips": n_clips}
    if "det" in heads:
        if not per_camera:
            results.update(
                evaluate_plain_coco(coco_gt, coco_dets, target_ids,
                                    prefix="Oracle")
            )
        else:
            # Pooled + per-camera COCOeval passes are independent — run them
            # in a fork Pool (COW-inherits coco_gt/dets/ids, nothing pickled
            # or re-parsed; children are CPU-pure, never touch CUDA). Cuts
            # the single-threaded pycocotools tail to ~the pooled pass.
            cam_of = {
                int(i): int(img.get("camera_id", 1))
                for i, img in coco_gt.imgs.items()
            }
            if not any("camera_id" in img for img in coco_gt.imgs.values()):
                raise SystemExit(
                    "--per-camera: no image in this tree's COCO GT carries "
                    "camera_id — every bucket would silently collapse to "
                    "cam1, duplicating the pooled result. Re-export the "
                    "tree with camera tags or drop the flag."
                )
            cams = sorted({cam_of.get(int(i), 1) for i in target_ids})
            global _COCO_FORK_STATE
            _COCO_FORK_STATE = (coco_gt, coco_dets, target_ids, cam_of)
            try:
                import multiprocessing as _mp

                with _mp.get_context("fork").Pool(1 + len(cams)) as pool:
                    for r in pool.map(_coco_eval_bucket, [None] + cams):
                        results.update(r)
            finally:
                _COCO_FORK_STATE = None
        if camera_breakdown:
            per_cam: dict[str, dict] = {}
            for cam in sorted(cam_ids):
                ids_c = set(cam_ids[cam])
                dets_c = [d for d in coco_dets if d["image_id"] in ids_c]
                r = evaluate_plain_coco(coco_gt, dets_c, cam_ids[cam],
                                        prefix="Oracle")
                r["n_clips"] = len(cam_ids[cam]) // (16 - N_CONTEXT)
                per_cam[str(cam)] = r
            results["per_camera"] = per_cam
    if "depth" in heads:
        from utils.waymo_metrics import mean_depth_metrics

        results.update(
            {f"oracle_{k}": v for k, v in mean_depth_metrics(depth_scores).items()}
        )
    return results


def run_eval_only(args) -> None:
    """Score an ALREADY-SAVED head against one validation tree. No training.

    Training runs ONE eval against ONE ``--eval-data-root``; other trees or
    camera subsets are scored post hoc. This path reuses ``ksw1_oracle_eval``
    verbatim — same eval, no second implementation.

    Everything about the head comes from the checkpoint: the architecture
    and the weights via ``scripts.waymo_benchmark.load_head`` (the one
    loader, shared with the benchmark), the head set from its recorded
    ``protocol["heads"]`` (``save_head`` always writes BOTH state dicts, so
    a det-only head carries a random-init depth head — scoring depth on it
    would be meaningless), and the training provenance, which is copied into
    the result JSON. A 5-view head scored on the front tree is therefore
    never confusable with a front head.
    """
    from scripts.waymo_benchmark import head_matches_target, load_head

    # Training-only flags: presence, not value — `--epochs 4` is the protocol
    # default, so a value comparison would let it through silently.
    forbidden = [
        "--epochs", "--steps-per-epoch", "--data-roots", "--data-root",
        "--overfit-smoke", "--overfit-epochs", "--latents", "--latents-dir",
        "--eval-epochs", "--eval-smoke", "--skip-oracle-eval", "--hidden-dim",
        "--heads", "--out", "--noise-std", "--up-steps", "--det-neck",
        "--det-arch", "--queries", "--o2m-queries", "--detr-lr",
        "--batch-clips",
        "--decoder-checkpoint", "--encoder-checkpoint", "--det-fpn",
        "--wandb-project", "--wandb-name", "--save-every-steps", "--resume",
        "--image-size", "--feature-layers", "--hflip",
    ]
    given = [
        f for f in forbidden
        if any(a == f or a.startswith(f + "=") for a in sys.argv[1:])
    ]
    if given:
        raise SystemExit(
            f"--eval-only trains nothing — drop {', '.join(given)}. It needs "
            f"no training data at all: the head set, the width, the encoder "
            f"input size and the protocol are read from the checkpoint, and "
            f"the only knobs are "
            f"--eval-data-root / --cameras / --max-boxes / --gpu "
            f"(+ --run-dir/--checkpoint for the encoder). Write the result "
            f"with --eval-out, not --out (--out is the training head path)."
        )

    head_path = Path(args.eval_only).resolve()
    if not head_path.is_file():
        raise SystemExit(f"--eval-only: no such head checkpoint: {head_path}")

    cameras = (
        tuple(int(c) for c in args.cameras.split(",") if c.strip())
        if args.cameras else None
    )
    if args.camera_breakdown and cameras is not None:
        raise SystemExit("--camera-breakdown scores every camera from one "
                         "pass; it contradicts a --cameras subset")
    if args.max_boxes < 0:
        raise SystemExit("--max-boxes must be >= 0 (0 = leave each root as packaged)")
    max_boxes = args.max_boxes or None
    if args.eval_data_root and "," in args.eval_data_root:
        raise SystemExit("--eval-data-root takes ONE tree (its COCO GT is per-tree)")
    eval_root = args.eval_data_root or DEFAULT_EVAL_ROOT
    if not eval_root:
        raise SystemExit("pass --eval-data-root or set WAYMO_ROOT")
    eval_gt = Path(eval_root) / "annotations/instances_val2020.json"
    if not eval_gt.is_file():
        raise SystemExit(f"eval root has no COCO GT: {eval_gt}")

    ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
    protocol = dict(ckpt.get("protocol", {}))
    heads = tuple(protocol.get("heads", ["det", "depth"]))
    if args.eval_heads:
        wanted = tuple(h.strip() for h in args.eval_heads.split(",") if h.strip())
        bad = [h for h in wanted if h not in heads]
        if bad:
            raise SystemExit(
                f"--eval-heads {bad} not among the head's trained heads "
                f"{list(heads)} — scoring an untrained head reads noise"
            )
        heads = wanted

    # Never touch the head file or the training-time gate artifacts. The
    # split tag keeps full-val JSONs from clobbering the val_mini ones.
    cam_tag = "-".join(str(c) for c in cameras) if cameras else "all"
    split_tag = "" if args.split == "val_mini" else "_fullval"
    out_json = (
        Path(args.eval_out).resolve() if args.eval_out
        else head_path.parent
        / f"ksw1_{head_path.stem}_{Path(eval_root).name}_cam{cam_tag}{split_tag}.json"
    )
    if out_json.suffix != ".json" or out_json.name in {
        "ksw1_oracle.json", "eval_history.json"
    }:
        raise SystemExit(
            f"--eval-out {out_json} would clobber a training artifact; pick a "
            f"fresh .json path"
        )
    out_json.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{args.gpu}")
    set_seed(SEED, device_specific=False)

    enc_img = int(protocol.get("image_size", IMAGE_SIZE))
    proto_layers = protocol.get("feature_layers")
    encoder, source, enc_step = build_encoder(
        args.run_dir, device, args.checkpoint, image_size=enc_img,
        feature_layers=tuple(int(x) for x in proto_layers) if proto_layers else None,
    )
    head_source = ckpt.get("encoder_source", "?")
    head_step = ckpt.get("encoder_step")
    if not head_matches_target(head_source, head_step, source, enc_step):
        raise SystemExit(
            f"encoder provenance mismatch: the head was trained on latents "
            f"from '{head_source}' (encoder_step={head_step}) but this eval "
            f"built '{source}' (step={enc_step}). Pass the "
            f"matching --run-dir (or omit it for the pristine backbone) — an "
            f"off-protocol pairing reads the wrong feature space. A moved head "
            f"needs the same run directory name and step (if it records one)."
        )
    head, _ = load_head(str(head_path), int(encoder.backbone_dim), device,
                        expect_image_size=int(encoder.image_size),
                        expect_tap=encoder.tap_name)
    n_det = sum(p.numel() for p in head.det.parameters())
    n_params = sum(p.numel() for p in head.parameters())
    print(f"[head] {n_params:,} params (det {n_det:,}, hidden_dim "
          f"{protocol.get('hidden_dim', 256)}, encoder image_size {enc_img}); "
          f"encoder source: {source}; heads={heads}")
    print(f"[eval-only] head: {head_path} "
          f"(epoch {ckpt.get('epoch')}, {ckpt.get('gradient_steps')} steps)")
    print(f"[eval-only] head trained on: roots={protocol.get('data_roots')} "
          f"cameras={protocol.get('cameras')} "
          f"clips={protocol.get('n_train_clips')} "
          f"steps/epoch={protocol.get('steps_per_epoch')}")
    print(f"[eval-only] eval root: {eval_root} | "
          f"cameras={list(cameras) if cameras else 'all'} | "
          f"max_boxes={max_boxes} | split={args.split}"
          + (" | per-camera breakdown" if args.camera_breakdown else ""))

    results = ksw1_oracle_eval(encoder, head, eval_root, device, heads,
                               cameras=cameras, max_boxes=max_boxes,
                               val_mini=(args.split == "val_mini"),
                               batch_clips=args.eval_batch or None,
                               per_camera=args.per_camera,
                               camera_breakdown=args.camera_breakdown,
                               det_arch=str(protocol.get("head_arch",
                                                         "centernet")))
    results["eval_split"] = args.eval_split
    ap50 = results.get("Oracle_AP_50", float("nan"))
    absrel = results.get("oracle_abs_rel", float("nan"))
    ok = ("det" not in heads or ap50 >= 10) and (
        "depth" not in heads or absrel <= 0.20
    )
    print("[eval-only] "
          + " ".join(f"{k}={v:.3f}" for k, v in results.items()
                     if isinstance(v, float)), flush=True)
    for cam, r in results.get("per_camera", {}).items():
        print(f"[eval-only][cam{cam}] "
              + " ".join(f"{k}={v:.3f}" for k, v in r.items()
                         if isinstance(v, float)), flush=True)
    print(f"[oracle] oracle AP50 = {ap50:.2f} (gate ≥ 10), "
          f"AbsRel = {absrel:.4f} (gate ≤ 0.20) → "
          f"{'PASS' if ok else 'FAIL'}")
    results["ks_w1_pass"] = bool(ok)
    results["epoch"] = ckpt.get("epoch")
    results["eval_data_root"] = eval_root
    results["split"] = args.split
    results["cameras"] = list(cameras) if cameras else None
    results["eval_max_boxes"] = max_boxes
    results["eval_only"] = True
    results["eval_heads"] = list(heads)
    results["head"] = str(head_path)
    results["encoder_source"] = source
    results["gradient_steps"] = ckpt.get("gradient_steps")
    results["train_protocol"] = protocol
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[eval-only] wrote {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", default=None,
                    help="single export tree; "
                         "alias of a one-element --data-roots")
    ap.add_argument("--data-roots", default=None,
                    help="comma list of export trees to TRAIN over "
                         "(concatenated). Each converter run owns its own "
                         "tree because clip_id/image_id are per-run global "
                         "counters. Default: $WAYMO_ROOT/shard00..15. "
                         "Mutually exclusive with --data-root")
    ap.add_argument("--eval-data-root", default=None,
                    help="root for the oracle eval (default: "
                         "$WAYMO_ROOT/val). Always exactly one root — the COCO "
                         "GT json is per-tree")
    ap.add_argument("--cameras", default=None,
                    help="comma list of camera_name values to keep, e.g. '1' "
                         "(front) or '1,2,3,4,5'; default: all cameras "
                         "present in each root. Applies to the training AND "
                         "the eval datasets")
    ap.add_argument("--max-boxes", type=int, default=0,
                    help="zero-pad the boxes tensor of EVERY root to this "
                         "width (0 = off). Only needed when roots packaged "
                         "at different widths mix; "
                         "collating mixed widths raises without it. "
                         "Widening is value-preserving (rows past "
                         "boxes_count are padding); narrowing raises")
    ap.add_argument("--run-dir", default=None,
                    help="trained run's dir (e2e runs MUST pass this); "
                         "default: pristine backbone")
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint", default=None,
                    help="explicit checkpoint dir (abs, or relative to "
                         "--run-dir) instead of the latest complete one; "
                         "the eval itself is unchanged. Pair with "
                         "--out to avoid clobbering an existing gate's "
                         "stage2_head/ artifacts.")
    ap.add_argument("--gpu", type=int, default=0,
                    help="single-process device. Under torchrun ("
                         "`torchrun --nproc_per_node=N scripts/"
                         "train_waymo_heads.py ...`) the device is "
                         "LOCAL_RANK and this flag is ignored — pick GPUs "
                         "with CUDA_VISIBLE_DEVICES. N must divide the "
                         "global batch (--batch-clips, default 8); each "
                         "rank takes batch/N clips of the SAME global "
                         "batch, so an N-GPU run is the same-batch 1-GPU "
                         "run N× faster")
    ap.add_argument("--eval-split", choices=["val_mini", "full"],
                    default="val_mini",
                    help="eval split: 'val_mini' = first subclip per "
                         "parent video x camera (default); 'full' = the whole "
                         "validation split (--eval-only path only).")
    ap.add_argument("--eval-batch", type=int, default=0,
                    help="Eval loader clips/batch (0 = BATCH_CLIPS). Pure "
                         "batching — value-identical, throughput only.")
    ap.add_argument("--per-camera", action="store_true",
                    help="Also emit Oracle_cam{c}_* metrics bucketed by "
                         "annotation camera_id (one encode pass).")
    ap.add_argument("--heads", default="det",
                    help="comma set; default det (the five-camera val tree "
                         "ships no depth). det,depth needs trees with depth")
    ap.add_argument("--skip-oracle-eval", action="store_true")
    ap.add_argument("--skip-final-fullval", action="store_true",
                    help="skip the post-gate FULL-split camera-breakdown "
                         "eval (pooled + per camera). The val_mini gate "
                         "still runs")
    ap.add_argument("--overfit-smoke", action="store_true",
                    help="64-clip overfit, eval on the same "
                         "clips, no checkpoint")
    ap.add_argument("--eval-smoke", action="store_true",
                    help="run ksw1_oracle_eval with a FRESH head and exit — "
                         "proves the eval path end-to-end before a "
                         "training run (numbers meaningless)")
    ap.add_argument("--overfit-epochs", type=int, default=90,
                    help="epochs for --overfit-smoke (90 = 720 optimizer "
                         "steps)")
    ap.add_argument("--epochs", type=int, default=EPOCHS,
                    help="protocol default 4")
    ap.add_argument("--hidden-dim", type=int, default=256,
                    help="CenterNet width (protocol 256)")
    ap.add_argument("--noise-std", type=float, default=NOISE_STD,
                    help="additive latent-noise std at TRAIN time (protocol "
                         "0.1). Eval always reads clean latents")
    ap.add_argument("--up-steps", type=int, default=1,
                    help="CenterNet neck up-steps: output stride = "
                         "16 / 2^up_steps (protocol 1 = stride 8). Forced "
                         "to 2 by --det-neck fusion")
    ap.add_argument("--det-neck", choices=["ladder", "fusion", "fpn"],
                    default="ladder",
                    help="ladder = ConvT ladder neck; fusion = ViTDet-lite "
                         "multi-scale fusion neck "
                         "(bilinear pyramid [1/2,1,2,4] merged at 128^2, "
                         "stride 4 by construction)")
    ap.add_argument("--latents-dir", default=None,
                    help="pre-extracted bf16 token latents "
                         "({clip_id}.pt per clip); replaces the "
                         "per-step encoder forward; PRISTINE "
                         "encoder only, incompatible with --run-dir. SINGLE "
                         "root only — use --latents for several roots")
    ap.add_argument("--latents", action="store_true",
                    help="multi-root form of --latents-dir: every training "
                         "root reads its OWN "
                         "{root}/training_dino_vits16_latents_bf16 (at "
                         "--image-size 512) or ..._r{N} (any other size; "
                         "data.waymo.latents_dir_name). A cache with the "
                         "wrong tokens/frame is refused at init")
    ap.add_argument("--image-size", type=int, default=IMAGE_SIZE,
                    help="ENCODER input size: the "
                         "pristine encoder resizes the 512-px clips on the "
                         "fly; for --run-dir the run's own value must match. "
                         "The box/label frame stays 512 regardless — only "
                         "the token grid (image_size/16 per side) and hence "
                         "the head's output stride in label px change. "
                         "Recorded in the head protocol; eval-only reads it "
                         "from the checkpoint")
    ap.add_argument("--feature-layers", default=None,
                    help="comma list of "
                         "1-indexed DINOv3 blocks whose final-LayerNorm'd "
                         "output is mean-pooled into the tap, e.g. '3,6,9,12' "
                         "(default: unset = the single final-layer tap). "
                         "Pristine encoder only — for --run-dir the run's own "
                         "encoder.feature_layers is authoritative and a "
                         "disagreeing flag is refused. Incompatible with "
                         "--latents/--latents-dir (those caches hold "
                         "final-layer tokens only). Recorded in the head "
                         "protocol as feature_layers + tap; eval-only reads "
                         "it from the checkpoint and load_head refuses a "
                         "head/encoder tap mismatch")
    ap.add_argument("--hflip", action="store_true",
                    help="per-clip "
                         "random horizontal flip, p=0.5, on the TRAIN "
                         "dataset only (video/boxes/depth/action flipped "
                         "together before det_targets are built). Every "
                         "eval/val dataset this script builds pins "
                         "hflip_prob=0 regardless. Incompatible with "
                         "--latents/--latents-dir (pre-extracted tokens are "
                         "unflipped) and --overfit-smoke (a memorization "
                         "gate — flipping would defeat it). Recorded in the "
                         "head protocol as hflip")
    ap.add_argument("--steps-per-epoch", type=int, default=0,
                    help="cap the optimizer steps per epoch (0 = the whole "
                         "dataset, as the protocol does). The capped subset "
                         "is redrawn at random every epoch; the cosine "
                         "schedule (T_max=epochs, one step per epoch) is "
                         "unchanged")
    ap.add_argument("--eval-epochs", default="",
                    help="comma list of epochs after which to run the "
                         "oracle eval and save a checkpoint "
                         "(e.g. '4,10,25'); the final epoch always evals")
    ap.add_argument("--eval-only", default=None,
                    help="path to an ALREADY-SAVED head .pt: skip ALL "
                         "training and just run the oracle eval "
                         "against --eval-data-root (+ --cameras, "
                         "--max-boxes). Architecture, head set and training "
                         "protocol are read from the checkpoint; the head "
                         "file and the training-time ksw1_oracle.json are "
                         "never touched. Rejects every training-only flag")
    ap.add_argument("--eval-out", default=None,
                    help="--eval-only result JSON (default "
                         "<head_dir>/ksw1_<head_stem>_<evalroot>_cam<...>.json)")
    ap.add_argument("--eval-heads", default=None,
                    help="--eval-only: comma subset of the head's trained "
                         "heads to score (e.g. 'det'). Needed when the eval "
                         "tree lacks a label modality — the x5 val tree "
                         "ships no depth, so det+depth heads eval there "
                         "with --eval-heads det. Default: all trained heads")
    ap.add_argument("--split", choices=["val_mini", "val"], default="val_mini",
                    help="--eval-only: val_mini (first subclip per parent "
                         "video x camera) or val (the "
                         "WHOLE validation split, every subclip). Training "
                         "gates always run val_mini")
    ap.add_argument("--camera-breakdown", action="store_true",
                    help="--eval-only: also report per-camera COCO stats "
                         "from the SAME pass (imgId-restricted COCOeval). "
                         "Det only; "
                         "incompatible with --cameras")
    ap.add_argument("--det-arch", default="centernet",
                    choices=["centernet", "plaindetr"],
                    help="det head architecture: plaindetr "
                         "= DINOv3 frozen-backbone Plain-DETR recipe with "
                         "its own optimizer constants (see docstring); "
                         "--hidden-dim is d_model there")
    ap.add_argument("--queries", type=int, default=300,
                    help="plaindetr one2one query count")
    ap.add_argument("--o2m-queries", type=int, default=300,
                    help="plaindetr one2many query count (0 disables the "
                         "hybrid branch)")
    ap.add_argument("--decoder-checkpoint", action="store_true",
                    help="plaindetr: activation-checkpoint the decoder "
                         "layers (numerics "
                         "identical, slower decoder, less VRAM)")
    ap.add_argument("--encoder-checkpoint", action="store_true",
                    help="plaindetr: activation-checkpoint the encoder "
                         "layers too (numerics identical)")
    ap.add_argument("--detr-lr", type=float, default=DETR_LR,
                    help="plaindetr base lr (recorded as protocol['lr'])")
    ap.add_argument("--batch-clips", type=int, default=BATCH_CLIPS,
                    help="GLOBAL batch in clips (protocol default 8). Under "
                         "torchrun the per-rank "
                         "loader batch is batch_clips // WORLD_SIZE. Any "
                         "non-default value is a non-protocol knob "
                         "(requires --out) and needs its own lr")
    ap.add_argument("--det-fpn", action="store_true",
                    help="plaindetr only: ViTDet conv/"
                         "deconv simple feature pyramid on the encoder "
                         "output at strides [4,8,16,32]; feeds two-stage "
                         "proposal scoring AND multi-level decoder K/V")
    ap.add_argument("--wandb-project", default="",
                    help="log train loss/lr + gate/full-val metrics to this "
                         "wandb project (empty = off; needs WANDB_API_KEY)")
    ap.add_argument("--wandb-name", default="",
                    help="wandb run name (default: --out parent dir name)")
    ap.add_argument("--save-every-steps", type=int, default=0,
                    help="write a rolling <out_dir>/resume.pt (head + "
                         "optimizer + scheduler + step + RNG) every N "
                         "optimizer steps and at every epoch boundary "
                         "(0 = off); pair with --resume")
    ap.add_argument("--resume", action="store_true",
                    help="if <out_dir>/resume.pt exists, continue from it "
                         "(same config fingerprint required); otherwise "
                         "start fresh. Data order is a pure function of "
                         "(SEED, epoch), so the resumed epoch replays "
                         "exactly the batches that were not yet consumed")
    args = ap.parse_args()

    # --eval-split full and --split val are two spellings of the same choice;
    # both attrs are kept in sync so the result-JSON keys ("eval_split",
    # "split") never disagree.
    if args.eval_split == "full" or args.split == "val":
        args.eval_split, args.split = "full", "val"

    if args.eval_only:
        run_eval_only(args)
        return
    if args.eval_out:
        raise SystemExit("--eval-out applies to --eval-only; the training "
                         "path writes <out_dir>/ksw1_oracle.json")
    if args.split != "val_mini" or args.camera_breakdown or args.per_camera:
        raise SystemExit("--split/--eval-split/--camera-breakdown/"
                         "--per-camera apply to --eval-only; the "
                         "training-time Oracle check is val_mini pooled by "
                         "definition")

    heads = tuple(h.strip() for h in args.heads.split(","))

    # ---- data roots + camera subset ---------------------------------- #
    if args.data_root and args.data_roots:
        raise SystemExit(
            "--data-root and --data-roots are the same knob; pass only one "
            "(--data-root = single tree, --data-roots = comma list)"
        )
    if args.data_root and "," in args.data_root:
        raise SystemExit("--data-root takes ONE tree; use --data-roots for a list")
    roots = [
        r.strip()
        for r in (args.data_roots or args.data_root or DEFAULT_DATA_ROOTS).split(",")
        if r.strip()
    ]
    if not roots:
        raise SystemExit("pass --data-roots / --data-root or set WAYMO_ROOT")
    if len(set(roots)) != len(roots):
        raise SystemExit(f"--data-roots has duplicates: {roots}")
    cameras = (
        tuple(int(c) for c in args.cameras.split(",") if c.strip())
        if args.cameras else None
    )
    feature_layers = (
        tuple(int(x) for x in args.feature_layers.split(",") if x.strip())
        if args.feature_layers else None
    )
    if args.max_boxes < 0:
        raise SystemExit("--max-boxes must be >= 0 (0 = leave each root as packaged)")
    max_boxes = args.max_boxes or None
    if args.eval_data_root and "," in args.eval_data_root:
        raise SystemExit("--eval-data-root takes ONE tree (its COCO GT is per-tree)")
    eval_root = args.eval_data_root or DEFAULT_EVAL_ROOT
    # Fail here, not after training: the gate is the last thing the script does.
    will_eval = not args.skip_oracle_eval or bool(args.eval_epochs)
    if will_eval and not args.overfit_smoke and not eval_root:
        raise SystemExit("pass --eval-data-root or set WAYMO_ROOT")
    eval_gt = Path(eval_root) / "annotations/instances_val2020.json"
    if will_eval and not args.overfit_smoke and not eval_gt.is_file():
        raise SystemExit(f"eval root has no COCO GT: {eval_gt}")
    if will_eval and not args.overfit_smoke and "depth" in heads and \
            not (Path(eval_root) / "validation_depth").is_dir():
        raise SystemExit(
            f"--heads includes depth but {eval_root} has no "
            f"validation_depth/ (the x5 val tree ships none). Use "
            f"--heads det, or an --eval-data-root that has depth")

    if args.det_fpn and args.det_arch != "plaindetr":
        raise SystemExit("--det-fpn is a plaindetr knob; CenterNet's "
                         "multi-scale neck is --det-neck fusion")
    if args.latents_dir and args.latents:
        raise SystemExit(
            "--latents-dir (one explicit dir) and --latents (each root's own "
            "default dir) are contradictory; pass one"
        )
    if args.latents_dir and len(roots) > 1:
        raise SystemExit(
            f"--latents-dir is a SINGLE cache dir but {len(roots)} training "
            f"roots were given — every root has its own latents dir. Use "
            f"--latents instead."
        )
    if (args.latents_dir or args.latents) and args.run_dir:
        raise SystemExit(
            "--latents-dir/--latents cache PRISTINE-encoder tokens; an e2e "
            "head trained on them would silently read the wrong feature "
            "space AND record false encoder_source provenance. e2e stage-2 "
            "must encode on the fly."
        )
    if (args.latents_dir or args.latents) and args.overfit_smoke:
        raise SystemExit(
            "--overfit-smoke re-encodes videos in its eval leg; drop "
            "--latents-dir/--latents for it"
        )
    if feature_layers is not None and (args.latents_dir or args.latents):
        raise SystemExit(
            "--feature-layers reads a multi-layer mean-pooled tap; "
            "--latents-dir/--latents cache FINAL-LAYER tokens only — "
            "an e2e --run-dir + --latents pairing is already refused above, "
            "so this is reachable only with the pristine encoder. Drop "
            "--feature-layers or --latents-dir/--latents"
        )
    if args.hflip and (args.latents_dir or args.latents):
        raise SystemExit(
            "--hflip flips clips at load time; --latents-dir/--latents "
            "cache tokens PRE-EXTRACTED from the unflipped video, so a "
            "flipped box target would pair with an unflipped latent grid. "
            "Drop --hflip or --latents-dir/--latents"
        )
    if args.hflip and args.overfit_smoke:
        raise SystemExit(
            "--overfit-smoke is a memorization gate over a fixed 64-clip "
            "subset; --hflip's per-item random flip would perturb the "
            "target it must memorize, defeating the gate. Drop --hflip or "
            "--overfit-smoke"
        )
    if args.steps_per_epoch < 0:
        raise SystemExit("--steps-per-epoch must be >= 0 (0 = whole dataset)")
    if args.steps_per_epoch and args.overfit_smoke:
        raise SystemExit(
            "--overfit-smoke has its own pinned budget (--overfit-epochs over "
            "the same 64 clips); --steps-per-epoch does not apply"
        )
    if args.overfit_smoke and len(roots) > 1:
        raise SystemExit(
            "--overfit-smoke evaluates against ONE tree's "
            "instances_train2020.json; pass a single --data-root"
        )
    if args.batch_clips <= 0:
        raise SystemExit("--batch-clips must be > 0")
    if args.batch_clips != BATCH_CLIPS and args.overfit_smoke:
        raise SystemExit("--overfit-smoke runs the pinned gate protocol; "
                         "drop --batch-clips")
    batch_clips = args.batch_clips
    non_protocol = (
        args.epochs != EPOCHS or args.hidden_dim != 256
        or bool(args.eval_epochs) or bool(args.latents_dir) or args.latents
        or bool(args.checkpoint)
        or len(roots) > 1 or cameras is not None
        or bool(args.steps_per_epoch) or bool(args.eval_data_root)
        or max_boxes is not None
        or args.det_arch != "centernet"
        or args.image_size != IMAGE_SIZE
        # An off-protocol global batch changes the whole trajectory.
        or batch_clips != BATCH_CLIPS
        # A head trained on another tap or with hflip must never
        # land on the default protocol path (clobber safety).
        or feature_layers is not None or args.hflip
    )
    if (non_protocol and not args.out
            and not (args.overfit_smoke or args.eval_smoke)):
        raise SystemExit(
            "non-protocol knobs (--epochs/--hidden-dim/--eval-epochs/"
            "--latents-dir/--latents/--checkpoint/--data-roots/--cameras/"
            "--steps-per-epoch/--eval-data-root/--max-boxes/--image-size/"
            "--feature-layers/--hflip) "
            "require an "
            "explicit --out: the default paths "
            "are the protocol heads "
            "(outputs/waymo_stage2_pristine/, <run_dir>/stage2_head/) and "
            "mid-run saves would clobber head_epoch4.pt + ksw1_oracle.json"
        )

    # ---- DDP: `torchrun --nproc_per_node=N scripts/train_waymo_heads.py`
    # Data-parallel over the frozen encoder + trainable head with the global
    # batch pinned at --batch-clips (per-rank batch_clips // N), so a 4-GPU run
    # is the 1-GPU protocol (same batches, same lr, same step count) wall-
    # clock-divided by N. Gradients are all-reduced by hand (AVG) after
    # backward — the criterion already all-reduces num_boxes, so AVG'd
    # per-rank grads equal the single-process gradient exactly. GPU choice
    # under torchrun is CUDA_VISIBLE_DEVICES (--gpu is ignored). Every eval,
    # save and wandb call is rank 0's; the post-train evals run after the
    # process group is torn down (ranks > 0 exit).
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0
    dist = None
    if world > 1:
        import datetime

        import torch.distributed as dist  # noqa: F811

        if batch_clips % world:
            raise SystemExit(f"WORLD_SIZE {world} must divide the global "
                             f"batch --batch-clips {batch_clips}")
        if not args.out:
            raise SystemExit("torchrun launches need an explicit --out")
        if args.overfit_smoke or args.eval_smoke:
            raise SystemExit("--overfit-smoke/--eval-smoke are single-process")
        device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
        torch.cuda.set_device(device)
        # Long timeout: ranks > 0 park in a barrier while rank 0 runs the
        # mid-run val_mini gate evals (minutes, not hours).
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=6))
        if not is_main:
            rank_log = Path(args.out).resolve().parent / f"log_rank{rank}.txt"
            rank_log.parent.mkdir(parents=True, exist_ok=True)
            sys.stdout = sys.stderr = open(rank_log, "a", buffering=1)
        print(f"[ddp] rank {rank}/{world} on {device} "
              f"(per-rank batch {batch_clips // world})", flush=True)
    else:
        device = torch.device(f"cuda:{args.gpu}")
    set_seed(SEED, device_specific=False)

    encoder, source, enc_step = build_encoder(args.run_dir, device, args.checkpoint,
                                    image_size=args.image_size,
                                    feature_layers=feature_layers)
    if int(encoder.image_size) != args.image_size:
        raise SystemExit(f"encoder image_size {encoder.image_size} != "
                         f"--image-size {args.image_size}")
    if args.det_arch == "plaindetr":
        head = WaymoDETRHead(
            input_dim=int(encoder.backbone_dim), hidden_dim=args.hidden_dim,
            num_queries_one2one=args.queries,
            num_queries_one2many=args.o2m_queries,
            decoder_use_checkpoint=args.decoder_checkpoint,
            encoder_use_checkpoint=args.encoder_checkpoint,
            det_fpn=args.det_fpn,
            image_size=args.image_size,
        ).to(device)
    else:
        if args.det_neck in ("fusion", "fpn"):
            args.up_steps = 2  # stride-4 by construction (WaymoTaskHead asserts)
        head = WaymoTaskHead(
            input_dim=int(encoder.backbone_dim), hidden_dim=args.hidden_dim,
            det_up_steps=args.up_steps, det_neck=args.det_neck,
        ).to(device)
    if dist is not None:
        # Same SEED on every rank gives the same init already; the
        # broadcast makes it a guarantee rather than a seeding property.
        for t in list(head.parameters()) + list(head.buffers()):
            dist.broadcast(t.data, src=0)
    n_det = sum(p.numel() for p in head.det.parameters())
    n_params = sum(p.numel() for p in head.parameters())
    print(f"[head] {n_params:,} params (det {n_det:,}, arch {args.det_arch}, "
          f"hidden_dim {args.hidden_dim}); encoder source: {source}; "
          f"heads={heads}")

    if args.eval_smoke:
        results = ksw1_oracle_eval(encoder, head, eval_root, device, heads,
                                   cameras=cameras, max_boxes=max_boxes,
                                   det_arch=args.det_arch)
        print(f"[eval-smoke] path OK (fresh head, numbers meaningless): "
              f"{ {k: round(v, 3) if isinstance(v, float) else v for k, v in results.items()} }")
        return

    # One WaymoDataset per export tree, concatenated. A single root returns
    # that bare WaymoDataset (no wrapper), so the default path is the
    # protocol path unchanged.
    ds = build_multi_root_dataset(
        roots, "training", latents=args.latents,
        latents_image_size=args.image_size,
        emit_boxes="det" in heads, emit_depth="depth" in heads,
        cameras=cameras, max_boxes=max_boxes,
        # Cache/encoder resolution guard: refused at init if the cached
        # tokens/frame != the encoder's patch grid.
        expect_latent_tokens=int(encoder.patches_per_side) ** 2,
        # TRAIN dataset only: every eval/val dataset in this file
        # pins hflip_prob=0.0 explicitly (see ksw1_oracle_eval).
        hflip_prob=(0.5 if args.hflip else 0.0),
        **({"latents_dir": args.latents_dir} if args.latents_dir else {}),
    )
    latents_dir_used = (
        args.latents_dir if args.latents_dir
        else (latents_dir_name("training", args.image_size) if args.latents
              else None)
    )
    n_train_clips = len(ds)
    epochs = args.epochs
    if args.overfit_smoke:
        gen = torch.Generator().manual_seed(SEED)
        idx = torch.randperm(len(ds), generator=gen)[:64].tolist()
        ds = Subset(ds, idx)
        epochs = args.overfit_epochs
    if "det" in heads and not args.overfit_smoke and args.det_arch == "centernet":
        # Head output grid: patch lattice × 2^up_steps (64 at up_steps=1).
        # plaindetr matches against RAW batch boxes — no worker targets.
        det_grid = int(encoder.patches_per_side) * 2 ** head.det.up_steps
        ds = DetTargetDataset(ds, det_grid)
    uncapped_steps = n_train_clips // batch_clips
    if args.steps_per_epoch > uncapped_steps:
        raise SystemExit(
            f"--steps-per-epoch {args.steps_per_epoch} exceeds the {uncapped_steps} "
            f"steps this corpus holds ({n_train_clips} clips / {batch_clips}); "
            f"RandomSampler would silently repeat clips within one epoch"
        )
    # Data order is a pure function of (SEED, epoch): the sampler's generator
    # is re-seeded at the top of every epoch (see the loop), so a --resume
    # can replay the not-yet-consumed batches of the interrupted epoch via
    # _SkippableSampler. The capped path still draws a FRESH random subset
    # every epoch (randperm(N)[:num_samples] under that epoch's seed), so the
    # --steps-per-epoch semantics are unchanged.
    sampler_gen = torch.Generator()
    sampler_gen.manual_seed(SEED * 1_000_003)
    if args.steps_per_epoch:
        base_sampler = RandomSampler(
            ds, replacement=False,
            num_samples=args.steps_per_epoch * batch_clips,
            generator=sampler_gen,
        )
    else:
        base_sampler = RandomSampler(ds, generator=sampler_gen)
    sampler = _SkippableSampler(base_sampler, rank=rank, world=world,
                                batch_clips=batch_clips)
    per_rank_clips = batch_clips // world
    loader = DataLoader(
        ds, batch_size=per_rank_clips, sampler=sampler,
        drop_last=not args.overfit_smoke,
        # Workers scale with the per-rank batch: live decode of N clips
        # per step needs about N loaders.
        num_workers=max(2, min(12, per_rank_clips)), pin_memory=True,
        persistent_workers=True,
    )
    steps_per_epoch = len(loader)  # un-skipped length (sampler.skip == 0 here)
    print(f"[data] {len(roots)} root(s), {n_train_clips:,} train clips, "
          f"cameras={list(cameras) if cameras else 'all'} | "
          f"{steps_per_epoch} steps/epoch"
          + (f" (CAPPED from {uncapped_steps}, redrawn each epoch)"
             if args.steps_per_epoch else "")
          + f" x {epochs} epochs = {steps_per_epoch * epochs} steps")
    for r in roots:
        print(f"[data]   root: {r}")
    print(f"[data] eval root: {eval_root}")
    detr_bundle = None
    if args.det_arch == "plaindetr":
        criterion, weight_dict = build_detr_criterion()
        criterion.to(device)
        detr_bundle = (criterion, weight_dict) if "det" in heads else None
        # Plain-DETR recipe: upstream's wd_norm_mult 0.0 exclusion is
        # NAME-based — norms, biases, the BoxRPB cpb_mlp weights, and
        # level_embed all skip decay (a bare ndim<2 rule
        # over-decays the 24 cpb_mlp weights + level_embed).
        no_decay_keys = ("norm", "bias", "cpb_mlp", "level_embed")
        decay, no_decay = [], []
        for name, p in head.named_parameters():
            if not p.requires_grad:
                continue
            is_nd = p.ndim < 2 or any(k in name.lower() for k in no_decay_keys)
            (no_decay if is_nd else decay).append(p)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": DETR_WEIGHT_DECAY},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=args.detr_lr,
        )
        lr_used, wd_used, clip_used = args.detr_lr, DETR_WEIGHT_DECAY, DETR_GRAD_CLIP
        # Warmup must finish inside epoch 0: the per-epoch cosine holds
        # lr at base through epoch 0, so a linear ramp there composes
        # exactly; the len(loader) cap keeps tiny runs (overfit-smoke)
        # legal.
        warmup_steps = min(DETR_WARMUP_CAP,
                           max(1, epochs * len(loader) // 10), len(loader))
    else:
        optimizer = torch.optim.AdamW(head.parameters(), lr=LR,
                                      weight_decay=WEIGHT_DECAY)
        lr_used, wd_used, clip_used = LR, WEIGHT_DECAY, GRAD_CLIP
        warmup_steps = 0
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    eval_epochs = {int(x) for x in args.eval_epochs.split(",") if x.strip()}
    out_path = (
        Path(args.out).resolve() if args.out
        else (Path(args.run_dir).resolve() / f"stage2_head/head_epoch{epochs}.pt"
              if args.run_dir
              else REPO / f"outputs/waymo_stage2_pristine/head_epoch{epochs}.pt")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def build_protocol(epoch_count: int) -> dict:
        return {
            "epochs": epoch_count, "lr": lr_used,
            "weight_decay": wd_used,
            "batch_clips": batch_clips, "noise_std": args.noise_std,
            # world_size is recorded and fingerprinted, like batch_clips, so
            # a resume at another GPU count or global batch (another
            # trajectory) is refused rather than silently spliced.
            "world_size": world,
            "batch_clips_per_rank": batch_clips // world,
            "grad_clip": clip_used, "seed": SEED,
            "heads": list(heads), "hidden_dim": args.hidden_dim,
            "up_steps": args.up_steps, "det_neck": args.det_neck,
            "latents_cached": bool(args.latents_dir) or args.latents,
            "latents_dir": latents_dir_used,
            "max_boxes": max_boxes,
            # tap is derived from the built
            # encoder, not a literal — final_layer_x_norm_patchtokens when
            # feature_layers is None, else the mean-pooled multi-layer tap.
            # A head/encoder tap mismatch is refused at load (load_head).
            "tap": encoder.tap_name,
            # encoder-derived, not flag-derived: a --run-dir launch takes its
            # tap from the run's own config, so the local `feature_layers`
            # var is None there even if the encoder's tap is multi-layer.
            "feature_layers": (list(encoder.feature_layers)
                               if encoder.feature_layers is not None else None),
            # Per-clip random hflip p, TRAIN only.
            "hflip": 0.5 if args.hflip else 0.0,
            # Encoder input frame vs the fixed 512-px label frame: a 256 head
            # scored through a 512 encoder would read plausible-but-wrong AP,
            # so load_head asserts on this.
            "image_size": int(args.image_size),
            "patches_per_side": int(encoder.patches_per_side),
            "label_image_size": IMAGE_SIZE,
            # Corpus provenance: a 5-camera head must never be
            # mistaken for a front-only one at load time.
            "data_roots": list(roots),
            "cameras": list(cameras) if cameras else None,
            "n_train_clips": n_train_clips,
            "steps_per_epoch": steps_per_epoch,
            "eval_data_root": eval_root,
            "head_arch": args.det_arch,
            **({"queries_one2one": args.queries,
                "queries_one2many": args.o2m_queries,
                "k_one2many": K_ONE2MANY,
                "lambda_one2many": LAMBDA_ONE2MANY,
                "warmup_steps": warmup_steps,
                "det_fpn": args.det_fpn}
               if args.det_arch == "plaindetr" else {}),
        }

    # ---- mid-run resume (rolling <out_dir>/resume.pt) ------------------- #
    # Only a rolling file: head_epoch{N}.pt / ksw1_oracle.json stay the
    # training artifacts the --out guard above protects. Removed on
    # completion so a relaunch of a finished run starts fresh.
    resume_path = out_path.parent / "resume.pt"
    start_epoch, start_step_in_epoch, steps = 0, 0, 0
    eval_history: list[dict] = []
    wandb_run_id = None
    # Config fingerprint: keys that change the trajectory or the artifact.
    _fp_keys = ("head_arch", "hidden_dim", "heads", "up_steps", "det_neck",
                "data_roots", "cameras", "n_train_clips", "steps_per_epoch",
                "seed", "det_fpn", "queries_one2one", "queries_one2many",
                "lr", "noise_std", "latents_cached", "epochs", "image_size",
                "max_boxes", "eval_data_root", "latents_dir",
                "feature_layers", "hflip", "world_size", "batch_clips")
    if args.resume and resume_path.is_file() and not args.overfit_smoke:
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        cur = build_protocol(epochs)
        for k in _fp_keys:
            if ck["protocol"].get(k) != cur.get(k):
                raise SystemExit(
                    f"--resume: config fingerprint mismatch on {k!r}: "
                    f"resume.pt has {ck['protocol'].get(k)!r}, this launch "
                    f"has {cur.get(k)!r} — pick a fresh --out or drop --resume"
                )
        if ck.get("encoder_source") != source:
            raise SystemExit(
                f"--resume: encoder_source {ck.get('encoder_source')!r} != "
                f"{source!r}"
            )
        head.load_state_dict(ck["head"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"]["cpu"])
        torch.cuda.set_rng_state(ck["rng"]["cuda_device"], device=device)
        random.setstate(ck["rng"]["python"])
        start_epoch = int(ck["epoch"])
        start_step_in_epoch = int(ck["step_in_epoch"])
        steps = int(ck["steps"])
        eval_history = list(ck.get("eval_history", []))
        wandb_run_id = ck.get("wandb_run_id")
        print(f"[resume] {resume_path}: epoch {start_epoch} "
              f"step_in_epoch {start_step_in_epoch} (steps {steps}); "
              f"{len(eval_history)} gate eval(s) already recorded", flush=True)
    elif args.resume:
        print(f"[resume] no {resume_path} — starting fresh", flush=True)

    wb = None
    if args.wandb_project and not args.overfit_smoke and is_main:
        import wandb as wb  # noqa: F811

        wb.init(
            project=args.wandb_project,
            name=args.wandb_name or out_path.parent.name,
            **({"id": wandb_run_id, "resume": "must"} if wandb_run_id else {}),
            # One protocol dict (build_protocol) feeds the checkpoint, the
            # resume fingerprint and the wandb config.
            config={**build_protocol(epochs),
                    "det_arch": args.det_arch, "det_fpn": args.det_fpn,
                    "queries": args.queries, "o2m_queries": args.o2m_queries,
                    "warmup_steps": warmup_steps,
                    "save_every_steps": args.save_every_steps,
                    "resumed_from_step": steps if start_epoch or start_step_in_epoch else 0},
        )

    def save_head(path: Path, epoch_count: int, step_count: int) -> None:
        torch.save(
            {
                "det": head.det.state_dict(),
                "depth": head.depth.state_dict(),
                "epoch": epoch_count,
                "gradient_steps": step_count,
                "encoder_source": source,
                "encoder_step": enc_step,
                "protocol": build_protocol(epoch_count),
            },
            path,
        )

    def save_resume(epoch_i: int, step_in_epoch: int, step_count: int) -> None:
        """Atomic (tmp + rename) rolling resume checkpoint. ``epoch_i`` /
        ``step_in_epoch`` name the NEXT batch to consume."""
        tmp = resume_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "head": head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": int(epoch_i),
                "step_in_epoch": int(step_in_epoch),
                "steps": int(step_count),
                "eval_history": eval_history,
                "wandb_run_id": (wb.run.id if wb is not None else None),
                "encoder_source": source,
                "protocol": build_protocol(epochs),
                "rng": {
                    "cpu": torch.get_rng_state(),
                    "cuda_device": torch.cuda.get_rng_state(device),
                    "python": random.getstate(),
                },
            },
            tmp,
        )
        tmp.rename(resume_path)

    def gate_eval(done: int) -> None:
        """Mid-run val_mini gate at epoch ``done`` (rank 0; other ranks wait
        at the barrier). The already-recorded check lives INSIDE the rank-0
        branch: eval_history is rank 0's alone (only it saves/resumes it),
        so every rank must reach the barrier regardless of its content."""
        if is_main and any(int(r.get("epoch", -1)) == done for r in eval_history):
            print(f"[eval @ epoch {done}] already recorded (resume) — "
                  f"skipping", flush=True)
        elif is_main:
            save_head(out_path.parent / f"head_epoch{done}.pt", done, steps)
            r = ksw1_oracle_eval(encoder, head, eval_root, device, heads,
                                 cameras=cameras, max_boxes=max_boxes,
                                 det_arch=args.det_arch)
            r["epoch"] = done
            eval_history.append(r)
            if wb is not None:
                wb.log({f"gate/{k}": v for k, v in r.items()
                        if isinstance(v, (int, float))}, step=steps)
            with open(out_path.parent / "eval_history.json", "w") as f:
                json.dump(eval_history, f, indent=2)
            print(f"[eval @ epoch {done}] "
                  + " ".join(f"{k}={v:.3f}" for k, v in r.items()
                             if isinstance(v, float)), flush=True)
            if args.save_every_steps:
                save_resume(done, 0, steps)  # now carrying the eval record
        if dist is not None:
            dist.barrier()

    t0 = time.time()
    H = int(encoder.patches_per_side)
    if (start_epoch > 0 and start_step_in_epoch == 0 and start_epoch in eval_epochs
            and start_epoch != epochs and not args.overfit_smoke):
        # The epoch-boundary resume.pt was written BEFORE that epoch's gate
        # eval and the crash landed inside it: the restored head IS the
        # end-of-epoch head, so run the missing eval now (gate_eval skips
        # it when the record is present).
        print(f"[resume] epoch-{start_epoch} gate: re-running if its record "
              f"is missing", flush=True)
        gate_eval(start_epoch)
    for epoch in range(start_epoch, epochs):
        # Per-epoch re-seed: the permutation is a pure function of
        # (SEED, epoch); the resumed epoch skips its consumed prefix.
        sampler_gen.manual_seed(SEED * 1_000_003 + epoch)
        step_in_epoch = start_step_in_epoch if epoch == start_epoch else 0
        sampler.skip = step_in_epoch * batch_clips
        head.train()
        for batch in loader:
            if "latents" in batch:
                z = batch["latents"].to(device, non_blocking=True)
                B, T = z.shape[:2]
                grid = tokens_to_grid(
                    z.float().reshape(B * T, z.shape[2], z.shape[3]), H
                )
            else:
                grid = extract_grid_latents(
                    encoder, batch["video"]["main"], device
                )
            grid = grid + torch.randn_like(grid) * args.noise_std
            if steps < warmup_steps:
                # Linear warmup inside epoch 0; the last warmup step
                # restores the exact epoch-0 cosine lr, so no reset is
                # needed before scheduler.step().
                for g in optimizer.param_groups:
                    g["lr"] = lr_used * (steps + 1) / warmup_steps
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, logs = joint_loss(head, grid, batch, heads, device,
                                        detr_bundle=detr_bundle)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if dist is not None:
                # Fixed param order on every rank; a param the loss did not
                # reach contributes zeros so the collective set never
                # depends on the batch (no straggler hang).
                handles = []
                for p in head.parameters():
                    if not p.requires_grad:
                        continue
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    handles.append(dist.all_reduce(p.grad, op=dist.ReduceOp.AVG,
                                                   async_op=True))
                for h in handles:
                    h.wait()
            torch.nn.utils.clip_grad_norm_(head.parameters(), clip_used)
            optimizer.step()
            steps += 1
            step_in_epoch += 1
            if (args.save_every_steps and steps % args.save_every_steps == 0
                    and not args.overfit_smoke and is_main):
                save_resume(epoch, step_in_epoch, steps)
            if steps % 50 == 0 and is_main:
                extra = " ".join(f"{k}={v:.3f}" for k, v in logs.items())
                # Actual group lr, not scheduler state — during warmup
                # the two diverge.
                print(f"epoch {epoch} step {steps} loss={float(loss):.4f} {extra} "
                      f"lr={optimizer.param_groups[0]['lr']:.2e} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                if wb is not None:
                    wb.log({"train/loss": float(loss),
                            "train/lr": optimizer.param_groups[0]["lr"],
                            "epoch": epoch,
                            **{f"train/{k}": v for k, v in logs.items()}},
                           step=steps)
        scheduler.step()
        done = epoch + 1
        if args.save_every_steps and not args.overfit_smoke and is_main:
            # Epoch boundary: a crash during the (long) gate eval below must
            # not cost the epoch. The eval itself is re-run on resume if its
            # record is missing from eval_history (see the guard below).
            save_resume(done, 0, steps)
        if done in eval_epochs and done != epochs and not args.overfit_smoke:
            gate_eval(done)
            head.train()

    if dist is not None:
        # Training done on every rank: tear the group down BEFORE the
        # post-train evals so ranks > 0 exit instead of parking through the
        # full-split eval, and rank 0's COCO fork pool never sees live NCCL.
        dist.barrier()
        dist.destroy_process_group()
        if not is_main:
            return

    if args.overfit_smoke:
        # Eval on the SAME 64 train clips: readout capacity, not generalization.
        from pycocotools.coco import COCO

        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO(str(Path(roots[0])
                                / "annotations/instances_train2020.json"))
        # Subset -> ConcatDataset -> the single WaymoDataset (one root is
        # enforced above), because this leg reads `.df` rows directly.
        base = ds.dataset  # type: ignore[attr-defined]
        if isinstance(base, ConcatDataset):
            base = base.datasets[0]
        head.eval()
        coco_dets, target_ids = [], []
        with torch.no_grad():
            for k in ds.indices:  # type: ignore[attr-defined]
                row = base.df.iloc[k]
                item = base[k]
                video = item["video"]["main"].unsqueeze(0)
                grid = extract_grid_latents(encoder, video, device)
                out = head.det(grid)
                from data.waymo import _parse_int_list

                ids = _parse_int_list(row["image_ids"])[N_CONTEXT:]
                oh = _parse_int_list(row["original_height"])[0]
                ow = _parse_int_list(row["original_width"])[0]
                det_t = {kk: v[N_CONTEXT:] for kk, v in out.items()}
                orig_hw = torch.tensor([[oh, ow]]).expand(len(ids), 2)
                coco_dets.extend(emit_coco_dets(det_t, ids, orig_hw,
                                                det_arch=args.det_arch))
                target_ids.extend(ids)
        m = evaluate_plain_coco(coco_gt, coco_dets, target_ids, prefix="Overfit")
        print("[overfit check] full stats: "
              + " ".join(f"{k.removeprefix('Overfit_')}={v:.2f}"
                         for k, v in m.items()))
        ap50 = m.get("Overfit_AP_50", float("nan"))
        verdict = "PASS" if ap50 >= 30 else "FAIL (< 30)"
        print(f"[overfit check] 64-clip AP50 = {ap50:.2f} → {verdict}")
        return

    if start_epoch >= epochs:
        print(f"[resume] training already complete ({steps} steps) — "
              f"re-running only the post-train evals", flush=True)
    else:
        save_head(out_path, epochs, steps)
        print(f"[head] saved {out_path} after {steps} steps "
              f"({(time.time() - t0) / 60:.1f} min)")
    if args.save_every_steps and not args.overfit_smoke:
        # Training-complete marker (epoch == epochs): a crash inside the
        # post-train evals below must NOT relaunch training from scratch —
        # --resume re-enters here and re-runs only the evals. Removed at the
        # very end of main().
        save_resume(epochs, 0, steps)

    if not args.skip_oracle_eval:
        results = ksw1_oracle_eval(encoder, head, eval_root, device, heads,
                                   cameras=cameras, max_boxes=max_boxes,
                                   det_arch=args.det_arch)
        ap50 = results.get("Oracle_AP_50", float("nan"))
        absrel = results.get("oracle_abs_rel", float("nan"))
        ok = ("det" not in heads or ap50 >= 10) and (
            "depth" not in heads or absrel <= 0.20
        )
        print(f"[oracle] oracle AP50 = {ap50:.2f} (gate ≥ 10), "
              f"AbsRel = {absrel:.4f} (gate ≤ 0.20) → "
              f"{'PASS' if ok else 'FAIL'}")
        results["ks_w1_pass"] = bool(ok)
        results["epoch"] = epochs
        if wb is not None:
            wb.log({f"gate/{k}": v for k, v in results.items()
                    if isinstance(v, (int, float))}, step=steps)
        results["eval_data_root"] = eval_root
        results["cameras"] = list(cameras) if cameras else None
        if eval_history:
            results["eval_history"] = eval_history
        with open(out_path.parent / "ksw1_oracle.json", "w") as f:
            json.dump(results, f, indent=2)

    if not args.skip_oracle_eval and not args.skip_final_fullval:
        # Full split, pooled + per-camera, on the eval root. The val_mini
        # gate above stays the in-run health signal.
        full = ksw1_oracle_eval(encoder, head, eval_root, device, heads,
                                cameras=cameras, max_boxes=max_boxes,
                                val_mini=False,
                                batch_clips=args.eval_batch or None,
                                camera_breakdown=True,
                                det_arch=args.det_arch)
        full["epoch"] = epochs
        full["eval_data_root"] = eval_root
        full["split"] = "val"
        with open(out_path.parent / "ksw1_oracle_fullval.json", "w") as f:
            json.dump(full, f, indent=2)
        if wb is not None:
            flat = {f"fullval/{k}": v for k, v in full.items()
                    if isinstance(v, (int, float))}
            for cam, r in full.get("per_camera", {}).items():
                flat.update({f"fullval/cam{cam}/{k}": v for k, v in r.items()
                             if isinstance(v, (int, float))})
            wb.log(flat, step=steps)
        pooled = " ".join(f"{k}={v:.2f}" for k, v in full.items()
                          if k in ("Oracle_AP", "Oracle_AP_50",
                                   "Oracle_AP_large"))
        print(f"[fullval] pooled {pooled}", flush=True)
        for cam, r in sorted(full.get("per_camera", {}).items()):
            print(f"[fullval] cam{cam} "
                  + " ".join(f"{k}={v:.2f}" for k, v in r.items()
                             if k in ("Oracle_AP", "Oracle_AP_50",
                                      "Oracle_AP_large")), flush=True)

    if wb is not None:
        wb.finish()
    if resume_path.is_file():
        resume_path.unlink()
        print(f"[resume] run complete — removed {resume_path}")


if __name__ == "__main__":
    main()
