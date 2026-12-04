"""Waymo task heads: CenterNet-style detection + log-depth regression.

Both heads read latents on the spatial grid ``[(B·T), D, H, W]`` (use
``models.heatmap_head.tokens_to_grid`` for the reshape from DPC's token
layout). The grid is ``encoder image_size / 16`` per side (32×32 at the
512² input, 16×16 at 256²). TWO pixel frames exist and must never be
conflated: the ENCODER frame (whatever ``model.encoder.image_size`` is —
the converter clips are 512 px and the encoder resizes on the fly) and the
LABEL frame, which is ALWAYS ``LABEL_IMAGE_SIZE`` = 512 px (boxes on disk,
COCO emit, decode clamps). Every ``image_size`` argument in this module is
the LABEL frame; the head's output stride in label px is
``LABEL_IMAGE_SIZE / grid``.

Trained from scratch on Waymo — never from a pretrained detector. Each
world-model checkpoint gets its own stage-2 head
(``scripts/train_waymo_heads.py``); the co-trained hook
(``models/dpc.py``, ``task_hook="waymo"``) shares this module.

Box convention everywhere: ``(x1, y1, w, h, cls)`` float32 rows in the
512-pixel space of the converted clips, ``cls`` = COCO ``category_id`` ∈
{1 vehicle, 2 pedestrian, 3 cyclist} (0-padded rows are inert). The COCO
JSON stays in original camera coordinates; only
``scripts/package_waymo_labels.py`` (original→512) and the benchmark's
COCO emit (512→original) cross that boundary.

Precision discipline: head params are fp32; co-training and
stage-2 run under the ambient bf16 autocast; benchmark/eval decode runs in
fp32 OUTSIDE autocast on upcast latents.

Loss recipe (CenterNet/CornerNet): penalty-reduced pixelwise focal loss on
the class heatmaps (α=2, β=4), masked L1 on wh (λ=0.1) and offset (λ=1.0)
at object-center cells, all normalized by max(1, n_objects) — empty frames
are common on Waymo. Depth: SILog (λ=0.85) on log-depth against metric
DAv2 pseudo-labels clamped to [0.1, 80] m.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

WAYMO_NUM_CLASSES = 3  # category_id 1..3 = vehicle / pedestrian / cyclist
# Box / COCO / decode coordinate frame of the packaged labels (boxes_512).
# NEVER the encoder input size: at a 256² encoder input the boxes on disk
# are still 512-px, so every target/decode call keeps this frame.
LABEL_IMAGE_SIZE = 512


def _branch(input_dim: int, hidden_dim: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv2d(hidden_dim, out_ch, kernel_size=1),
    )


class FusionNeck(nn.Module):
    """ViTDet-lite multi-scale fusion: four levels built
    from the SINGLE input map by bilinear resize at scale ratios
    ``RATIOS = (1/2, 1, 2, 4)``, one Conv3×3+GN(1)+GELU per level applied
    AFTER the resize (so the 3×3 kernel covers 3·stride px of the image per
    level, i.e. real receptive-field diversity), everything bilinear-resized
    to the finest grid (4H) and fused by concat → Conv1×1 → Conv3×3. Merging
    at the FINEST grid keeps the resolution the pyramid adds. GN(1,C) is
    torch GroupNorm(1) — a channelwise-joint LayerNorm, not detectron2's
    per-position LN.

    Output stride is 4 at the Waymo geometry (128² from the 32² map), so
    the owning CenterNetHead reports ``up_steps == 2`` for the grid math.
    """

    RATIOS = (0.5, 1.0, 2.0, 4.0)

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.levels = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GroupNorm(1, hidden_dim),
                nn.GELU(),
            )
            for _ in self.RATIOS
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_dim * len(self.RATIOS), hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = int(x.shape[-2]), int(x.shape[-1])
        out_hw = (4 * H, 4 * W)
        feats = []
        for ratio, conv in zip(self.RATIOS, self.levels):
            hw = (max(1, round(H * ratio)), max(1, round(W * ratio)))
            lvl = x if hw == (H, W) else F.interpolate(
                x, size=hw, mode="bilinear", align_corners=False)
            lvl = conv(lvl)
            if hw != out_hw:
                lvl = F.interpolate(
                    lvl, size=out_hw, mode="bilinear", align_corners=False)
            feats.append(lvl)
        return self.fuse(torch.cat(feats, dim=1))


class SfpNeck(nn.Module):
    """ViTDet conv/deconv pyramid + the fusion merge.

    The pyramid BUILD is the vendored detectron2 SimpleFeaturePyramid, the
    module the Plain-DETR head uses (models/plain_detr/simple_fpn.py: learned
    deconv/maxpool resampling + 1x1+LN and 3x3+LN tails, out_channels=hidden),
    in place of FusionNeck's bilinear-resize-then-Conv3x3+GN(1). The MERGE is
    FusionNeck's: bilinear gather of every processed level to the finest grid
    (4H) then concat → Conv1x1 → GELU → Conv3x3 → GELU. Output stride 4; the
    owner reports up_steps == 2.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        from models.plain_detr.simple_fpn import SimpleFeaturePyramid

        # scale_factors high-res first: (4, 2, 1, 0.5) → 128²..16² at the
        # Waymo 32² geometry, the same level set as FusionNeck.RATIOS.
        self.sfp = SimpleFeaturePyramid(input_dim, hidden_dim)
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_dim * 4, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = int(x.shape[-2]), int(x.shape[-1])
        out_hw = (4 * H, 4 * W)
        feats = [
            lvl if lvl.shape[-2:] == out_hw else F.interpolate(
                lvl, size=out_hw, mode="bilinear", align_corners=False)
            for lvl in self.sfp(x)
        ]
        return self.fuse(torch.cat(feats, dim=1))


class CenterNetHead(nn.Module):
    """[B, D, H, W] → {heatmap [B,C,H',W'], wh [B,2,H',W'], offset [...]}
    with H' = H · 2^up_steps.

    ``up_steps`` upsampling stages (ConvT ×2 + Conv3×3) sit before the
    branches. up_steps=1 → stride-8 output (64×64 at the Waymo geometry);
    a stride-16 output is too coarse for small and medium objects.

    ``heatmap`` are per-class center logits (bias init −2.19 ≈ sigmoid 0.1,
    the CenterNet focal-loss init); ``wh`` are box sizes in OUTPUT-GRID
    units; ``offset`` are sub-cell center offsets in [0, 1).
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 256,
        num_classes: int = WAYMO_NUM_CLASSES,
        up_steps: int = 1,
        extra_convs: int = 0,
        neck_type: str = "ladder",
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.up_steps = int(up_steps)
        self.neck_type = str(neck_type)
        if self.neck_type in ("fusion", "fpn"):
            # Stride-4 by construction; the caller must agree so the grid
            # math (patches_per_side · 2^up_steps) stays a single source.
            if self.up_steps != 2:
                raise ValueError(
                    f"neck_type={self.neck_type!r} is stride-4 (up_steps=2 "
                    f"by construction); got up_steps={self.up_steps}")
            if int(extra_convs) != 0:
                raise ValueError("extra_convs is a ladder-only probe")
            neck_cls = FusionNeck if self.neck_type == "fusion" else SfpNeck
            self.neck = neck_cls(input_dim, hidden_dim)
            self.heatmap = _branch(hidden_dim, hidden_dim, self.num_classes)
            self.wh = _branch(hidden_dim, hidden_dim, 2)
            self.offset = _branch(hidden_dim, hidden_dim, 2)
            nn.init.constant_(self.heatmap[-1].bias, -2.19)
            return
        if self.neck_type != "ladder":
            raise ValueError(f"unknown neck_type: {self.neck_type!r}")
        neck: list[nn.Module] = []
        ch = input_dim
        for _ in range(self.up_steps):
            neck += [
                nn.ConvTranspose2d(ch, hidden_dim, kernel_size=2, stride=2),
                nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
            ]
            ch = hidden_dim
        # extra_convs: additional 3×3 stages after the neck, a capacity probe.
        # 0 = the default head.
        for _ in range(int(extra_convs)):
            neck += [
                nn.Conv2d(ch, hidden_dim, kernel_size=3, padding=1),
                nn.GELU(),
            ]
            ch = hidden_dim
        self.neck = nn.Sequential(*neck) if neck else nn.Identity()
        self.heatmap = _branch(ch, hidden_dim, self.num_classes)
        self.wh = _branch(ch, hidden_dim, 2)
        self.offset = _branch(ch, hidden_dim, 2)
        nn.init.constant_(self.heatmap[-1].bias, -2.19)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.neck(features)
        return {
            "heatmap": self.heatmap(x),
            "wh": self.wh(x),
            "offset": self.offset(x),
        }


class DepthHead(nn.Module):
    """[B, D, H, W] → log-depth [B, 1, 4H, 4W] (128×128 at H=W=32).

    ×4, not ×16: the 32×32 latent grid carries 1/16-resolution information;
    a ×16 decoder would spend capacity hallucinating detail.
    """

    def __init__(self, input_dim: int = 384, hidden_dim: int = 192):
        super().__init__()
        half = hidden_dim // 2
        self.network = nn.Sequential(
            nn.ConvTranspose2d(input_dim, hidden_dim, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose2d(hidden_dim, half, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(half, half, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(half, 1, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class WaymoTaskHead(nn.Module):
    """Both heads behind one module: forward → {"det": {...}, "depth": ...}."""

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 256,
        num_classes: int = WAYMO_NUM_CLASSES,
        det_extra_convs: int = 0,
        depth_hidden_dim: int = 192,
        det_up_steps: int = 1,
        det_neck: str = "ladder",
    ):
        super().__init__()
        # Defaults are the base head. Non-defaults exist
        # for wider or finer-stride readouts; the co-trained hook never
        # passes them.
        det_neck = str(det_neck)
        det_up_steps = 2 if det_neck in ("fusion", "fpn") else int(det_up_steps)
        self.arch = dict(
            input_dim=int(input_dim), hidden_dim=int(hidden_dim),
            num_classes=int(num_classes), det_extra_convs=int(det_extra_convs),
            depth_hidden_dim=int(depth_hidden_dim),
            det_up_steps=det_up_steps, det_neck=det_neck,
        )
        self.det = CenterNetHead(input_dim, hidden_dim, num_classes,
                                 up_steps=det_up_steps,
                                 extra_convs=det_extra_convs,
                                 neck_type=det_neck)
        self.depth = DepthHead(input_dim, hidden_dim=depth_hidden_dim)

    def forward(self, features: torch.Tensor) -> dict:
        return {"det": self.det(features), "depth": self.depth(features)}


# --------------------------------------------------------------------------
# Target building (pure; host-side; the ONLY builder — nothing on disk)
# --------------------------------------------------------------------------


def gaussian_radius(height: torch.Tensor, width: torch.Tensor, min_overlap: float = 0.7):
    """CornerNet radius: the largest center displacement (in grid cells)
    that keeps IoU ≥ ``min_overlap`` with the true box. Element-wise over
    same-shape tensors of grid-space box heights/widths."""
    a1 = 1.0
    b1 = height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = (b1 * b1 - 4 * a1 * c1).clamp(min=0).sqrt()
    r1 = (b1 - sq1) / (2 * a1)

    a2 = 4.0
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    sq2 = (b2 * b2 - 4 * a2 * c2).clamp(min=0).sqrt()
    r2 = (b2 - sq2) / (2 * a2)

    a3 = 4.0 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    sq3 = (b3 * b3 - 4 * a3 * c3).clamp(min=0).sqrt()
    r3 = (-b3 + sq3) / (2 * a3)
    return torch.minimum(r1, torch.minimum(r2, r3)).clamp(min=0)


def _draw_gaussian(heatmap: torch.Tensor, cx: int, cy: int, radius: int) -> None:
    """Splat a 2D Gaussian (σ = (2r+1)/6) onto ``heatmap`` [H, W], max-merge."""
    H, W = heatmap.shape
    r = int(radius)
    sigma = (2 * r + 1) / 6.0
    ys = torch.arange(-r, r + 1, device=heatmap.device, dtype=heatmap.dtype)
    g = torch.exp(-(ys[None, :] ** 2 + ys[:, None] ** 2) / (2 * sigma * sigma))
    x0, x1 = max(0, cx - r), min(W, cx + r + 1)
    y0, y1 = max(0, cy - r), min(H, cy + r + 1)
    gx0, gy0 = x0 - (cx - r), y0 - (cy - r)
    patch = g[gy0 : gy0 + (y1 - y0), gx0 : gx0 + (x1 - x0)]
    heatmap[y0:y1, x0:x1] = torch.maximum(heatmap[y0:y1, x0:x1], patch)


def build_centernet_targets(
    boxes: torch.Tensor,
    boxes_count: torch.Tensor,
    grid: int,
    image_size: int = LABEL_IMAGE_SIZE,
    num_classes: int = WAYMO_NUM_CLASSES,
    min_overlap: float = 0.7,
) -> dict[str, torch.Tensor]:
    """Padded boxes → dense CenterNet targets (``image_size`` = LABEL frame).

    boxes: float ``[B, M, 5]`` rows ``(x1, y1, w, h, category_id)`` in
    ``image_size`` space; boxes_count: int ``[B]``. Returns per grid cell:
    ``heatmap [B, C, g, g]`` (peak 1.0 at each center cell), ``wh
    [B, 2, g, g]`` (grid units), ``offset [B, 2, g, g]``, ``mask [B, g, g]``
    bool at center cells, ``n_objects`` int ``[B]``.

    Degenerate rows (w or h ≤ 0 after scaling) are skipped. When two
    objects share a center cell the later row wins the regression targets
    (standard CenterNet behavior); the heatmaps max-merge.

    Targets return on ``boxes``' device but are BUILT on the CPU: the
    per-object splat loop reads dozens of scalars per frame, and on CUDA
    every read is a stream sync. One H2D transfer of the dense targets
    replaces them.
    """
    B, M, _ = boxes.shape
    stride = image_size / grid
    dev = boxes.device
    boxes = boxes.detach().float().cpu()
    boxes_count = boxes_count.detach().cpu()
    heat = boxes.new_zeros(B, num_classes, grid, grid)
    wh = boxes.new_zeros(B, 2, grid, grid)
    off = boxes.new_zeros(B, 2, grid, grid)
    mask = torch.zeros(B, grid, grid, dtype=torch.bool)
    n_objects = boxes_count.long().clamp(max=M)

    for b in range(B):
        n = int(n_objects[b])
        if n == 0:
            continue
        rows = boxes[b, :n]
        gw, gh = rows[:, 2] / stride, rows[:, 3] / stride
        valid = (gw > 0) & (gh > 0)
        cls = rows[:, 4].long() - 1  # category_id 1..3 → 0-based
        valid &= (cls >= 0) & (cls < num_classes)
        cxs = ((rows[:, 0] + rows[:, 2] / 2) / stride).clamp(0, grid - 1e-3)
        cys = ((rows[:, 1] + rows[:, 3] / 2) / stride).clamp(0, grid - 1e-3)
        radii = gaussian_radius(gh, gw, min_overlap)
        gw_l, gh_l = gw.tolist(), gh.tolist()
        cxs_l, cys_l = cxs.tolist(), cys.tolist()
        radii_l, cls_l = radii.tolist(), cls.tolist()
        idxs = torch.nonzero(valid).flatten().tolist()
        for i in idxs:
            ix, iy = int(cxs_l[i]), int(cys_l[i])
            _draw_gaussian(heat[b, cls_l[i]], ix, iy, int(radii_l[i]))
            heat[b, cls_l[i], iy, ix] = 1.0
            wh[b, 0, iy, ix] = gw_l[i]
            wh[b, 1, iy, ix] = gh_l[i]
            off[b, 0, iy, ix] = cxs_l[i] - ix
            off[b, 1, iy, ix] = cys_l[i] - iy
            mask[b, iy, ix] = True
        n_objects[b] = len(idxs)

    out = {"heatmap": heat, "wh": wh, "offset": off, "mask": mask,
           "n_objects": n_objects}
    if dev.type != "cpu":
        out = {k: v.to(dev, non_blocking=True) for k, v in out.items()}
    return out


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------


def centernet_focal_loss(
    logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0
) -> torch.Tensor:
    """Penalty-reduced pixelwise focal loss (CornerNet eq. 1), summed, NOT
    yet normalized. ``target`` is the Gaussian-splatted heatmap in [0, 1]."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1.0)
    pos_loss = -((1 - p) ** alpha) * torch.log(p)
    neg_loss = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p)
    return torch.where(pos, pos_loss, neg_loss).sum()


def centernet_focal_loss_per_frame(
    logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0
) -> torch.Tensor:
    """Per-frame ``[B]`` variant of :func:`centernet_focal_loss` (same formula,
    summed over C/H/W per row instead of globally).
    ``per_frame.sum() == global`` up to fp summation order."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1.0)
    pos_loss = -((1 - p) ** alpha) * torch.log(p)
    neg_loss = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p)
    return torch.where(pos, pos_loss, neg_loss).sum(dim=(1, 2, 3))


def centernet_loss(
    out: dict[str, torch.Tensor],
    tgt: dict[str, torch.Tensor],
    lambda_wh: float = 0.1,
    lambda_off: float = 1.0,
    frame_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """(scalar loss, {det_focal, det_wh, det_off} detached logs).

    ``frame_weights``: optional ``[B]`` per-frame
    weights multiplying each frame's loss NUMERATOR — the normalizer stays
    the GLOBAL positive count, so ``frame_weights=None`` and all-ones are the
    same quantity up to summation order. ``None`` keeps the single-sum
    code path.
    """
    norm = tgt["n_objects"].sum().clamp(min=1).float()
    m = tgt["mask"].unsqueeze(1).float()
    if frame_weights is None:
        focal = centernet_focal_loss(out["heatmap"], tgt["heatmap"]) / norm
        wh_l1 = (
            F.l1_loss(out["wh"].float(), tgt["wh"], reduction="none") * m
        ).sum() / norm
        off_l1 = (
            F.l1_loss(out["offset"].float(), tgt["offset"], reduction="none") * m
        ).sum() / norm
    else:
        if frame_weights.shape != (out["heatmap"].shape[0],):
            raise ValueError(
                f"frame_weights must be [B={out['heatmap'].shape[0]}], got "
                f"{tuple(frame_weights.shape)}"
            )
        w = frame_weights.float()
        focal_f = centernet_focal_loss_per_frame(out["heatmap"], tgt["heatmap"])
        wh_f = (
            F.l1_loss(out["wh"].float(), tgt["wh"], reduction="none") * m
        ).sum(dim=(1, 2, 3))
        off_f = (
            F.l1_loss(out["offset"].float(), tgt["offset"], reduction="none") * m
        ).sum(dim=(1, 2, 3))
        focal = (w * focal_f).sum() / norm
        wh_l1 = (w * wh_f).sum() / norm
        off_l1 = (w * off_f).sum() / norm
    loss = focal + lambda_wh * wh_l1 + lambda_off * off_l1
    logs = {
        "det_focal": focal.detach(),
        "det_wh": wh_l1.detach(),
        "det_off": off_l1.detach(),
    }
    if frame_weights is not None:
        # Weighted rows above mean "hook loss on the frames the gate picked"
        # and are not comparable to a mean-mode run's curves. The _unw rows are
        # the pre-gate quantities (same reduction as frame_weights=None up to
        # fp order); use those to compare runs.
        logs["det_focal_unw"] = (focal_f.sum() / norm).detach()
        logs["det_wh_unw"] = (wh_f.sum() / norm).detach()
        logs["det_off_unw"] = (off_f.sum() / norm).detach()
        logs["det_total_unw"] = (
            (focal_f.sum() + lambda_wh * wh_f.sum() + lambda_off * off_f.sum())
            / norm
        ).detach()
    return loss, logs


def silog_loss(
    pred_log: torch.Tensor,
    gt_depth: torch.Tensor,
    lam: float = 0.85,
    min_depth: float = 0.1,
    max_depth: float = 80.0,
) -> torch.Tensor:
    """Scale-invariant log loss (Eigen). ``pred_log`` [B, 1, h, w] log-depth;
    ``gt_depth`` [B, H, W] metric meters — bilinearly resized to (h, w)
    inside (DAv2 labels are dense; no hole mask beyond the clamp)."""
    h, w = pred_log.shape[-2:]
    gt = gt_depth.unsqueeze(1).float()
    if gt.shape[-2:] != (h, w):
        gt = F.interpolate(gt, size=(h, w), mode="bilinear", align_corners=False)
    valid = (gt > min_depth) & (gt < max_depth)
    d = (pred_log.float() - torch.log(gt.clamp(min=min_depth)))[valid]
    if d.numel() == 0:
        return pred_log.sum() * 0.0
    return (d ** 2).mean() - lam * d.mean() ** 2


def silog_loss_per_frame(
    pred_log: torch.Tensor,
    gt_depth: torch.Tensor,
    lam: float = 0.85,
    min_depth: float = 0.1,
    max_depth: float = 80.0,
) -> torch.Tensor:
    """Per-frame ``[B]`` SILog: the scale-invariant
    ``mean(d²) − λ·mean(d)²`` computed WITHIN each frame — the reduction the
    per-sample hook gate needs (weighting the global-pixel version would let
    one frame's bias term cancel another's). Frames with no valid pixels get
    0. NOTE: the all-frames mean of this is NOT identical to
    :func:`silog_loss` (global λ·mean²)."""
    h, w = pred_log.shape[-2:]
    gt = gt_depth.unsqueeze(1).float()
    if gt.shape[-2:] != (h, w):
        gt = F.interpolate(gt, size=(h, w), mode="bilinear", align_corners=False)
    valid = (gt > min_depth) & (gt < max_depth)
    d = (pred_log.float() - torch.log(gt.clamp(min=min_depth))) * valid.float()
    n = valid.float().sum(dim=(1, 2, 3)).clamp(min=1.0)
    mean_d2 = (d ** 2).sum(dim=(1, 2, 3)) / n
    mean_d = d.sum(dim=(1, 2, 3)) / n
    per_frame = mean_d2 - lam * mean_d ** 2
    has_valid = valid.any(dim=1).any(dim=1).any(dim=1)
    return torch.where(has_valid, per_frame, torch.zeros_like(per_frame))


# --------------------------------------------------------------------------
# Decode
# --------------------------------------------------------------------------


def decode_centernet(
    out: dict[str, torch.Tensor],
    top_k: int = 100,
    kernel: int = 3,
    image_size: int = LABEL_IMAGE_SIZE,
    apply_sigmoid: bool = True,
) -> list[dict[str, torch.Tensor]]:
    """Head outputs → per-image detections in ``image_size`` space.

    3×3 max-pool NMS (keep-equal), global top-K over (class, y, x). Returns
    one dict per batch row: ``boxes`` float [K, 4] ``(x1, y1, w, h)``,
    ``scores`` float [K], ``classes`` long [K] as category_id ∈ {1..3}.
    Rescale per image to original coordinates before COCO emit.
    """
    heat = out["heatmap"].float()
    if apply_sigmoid:
        heat = torch.sigmoid(heat)
    B, C, H, W = heat.shape
    stride = image_size / W
    pooled = F.max_pool2d(heat, kernel, stride=1, padding=(kernel - 1) // 2)
    heat = heat * (pooled == heat)

    k = min(int(top_k), C * H * W)
    scores, idx = heat.reshape(B, -1).topk(k, dim=-1)
    cls = idx // (H * W)
    ys = (idx % (H * W)) // W
    xs = idx % W

    results = []
    for b in range(B):
        ox = out["offset"][b, 0, ys[b], xs[b]].float()
        oy = out["offset"][b, 1, ys[b], xs[b]].float()
        bw = out["wh"][b, 0, ys[b], xs[b]].float() * stride
        bh = out["wh"][b, 1, ys[b], xs[b]].float() * stride
        cx = (xs[b].float() + ox) * stride
        cy = (ys[b].float() + oy) * stride
        boxes = torch.stack((cx - bw / 2, cy - bh / 2, bw, bh), dim=-1)
        results.append(
            {"boxes": boxes, "scores": scores[b], "classes": cls[b] + 1}
        )
    return results
