"""Plain-DETR detection head for the Waymo stage-2 harness.

DINOv3's frozen-backbone detection recipe (arXiv 2508.10104, App. D.9)
ported to this harness: Plain-DETR with a STANDALONE transformer encoder
(not fused into the backbone — impossible when it is frozen), single
feature level, single backbone layer (the final-layer tap the latent
cache stores), two-stage + box refine + mixed selection +
look-forward-twice + reparam (absolute-pixel boxes, delta-space L1) +
hybrid one2one/one2many matching. Vendored model code in
``models/plain_detr/`` (see its files for provenance).

Scale adaptations vs the DINOv3 hub head (768-dim, 1500+1500 queries,
4-layer concat, windowed 7B backbone): d_model defaults to 256 (Plain-DETR's
own standard head width), 300+300 queries (enough for the boxes per Waymo
frame, and BoxRPB memory grows with the query count), one backbone layer at
stride 16.

Interface parity with ``WaymoTaskHead``: ``.det`` / ``.depth``
submodules (checkpoint + benchmark strict-load seams), forward →
``{"det": ..., "depth": ...}``. In train mode ``.det(grid)`` returns the
full Plain-DETR output dict (for the hybrid criterion); in eval mode it
returns ``{"logits": [(B·T), Q, C], "boxes": [(B·T), Q, 4]}`` — plain
tensors with a leading row dim, which is what ``ksw1_oracle_eval``
reshapes/slices generically.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.plain_detr import (
    DetectionHeadConfig,
    build_criterion_and_weights,
    build_model,
    train_hybrid,
)
from models.waymo_heads import LABEL_IMAGE_SIZE, WAYMO_NUM_CLASSES, DepthHead

# LABEL frame (boxes on disk / COCO emit / decode clamp) — always 512 px,
# whatever the encoder input size is. The encoder frame enters only through
# ``image_size`` in ``_make_config`` (the stride ladder scales so every
# internal proposal/reference coordinate lives in THIS frame).
IMAGE_SIZE = LABEL_IMAGE_SIZE

# Plain-DETR reparam recipe constants (upstream
# configs/swinv2_small_mim_pt_boxrpe_reparam.sh; DINOv3 D.9 states the
# same focal 2 / L1 1 / GIoU 2). Matcher costs mirror the loss weights.
DETR_COST_CLASS, DETR_COST_BBOX, DETR_COST_GIOU = 2.0, 1.0, 2.0
DETR_LOSS_CE, DETR_LOSS_BBOX, DETR_LOSS_GIOU = 2.0, 1.0, 2.0
K_ONE2MANY = 6
LAMBDA_ONE2MANY = 1.0
DEC_LAYERS = 6


def _make_config(
    hidden_dim: int,
    num_queries_one2one: int,
    num_queries_one2many: int,
    num_classes: int,
    decoder_use_checkpoint: bool,
    encoder_use_checkpoint: bool = False,
    sfp_decoder: bool = False,
    image_size: int = IMAGE_SIZE,
) -> DetectionHeadConfig:
    """DINOv3 hub detector kwargs, minus backbone windowing/multi-layer,
    scaled per the module docstring. Stride 16 in → proposal pyramid
    strides [8, 16, 32, 64] (0.5/1/2/4 × patch), exactly as the hub.

    sfp_decoder swaps the proposal pseudo-pyramid for a
    real ViTDet conv/deconv pyramid on the encoder output at strides
    [4, 8, 16, 32] (x4/x2/x1/x0.5 of the 32² map) that also becomes the
    decoder's multi-level K/V. Proposal wh stays 50·2^lvl px, so the same
    size ladder rides 2x finer grids.

    image_size is the ENCODER input size. The GT
    boxes, the decode clamp and COCO emit all live in the 512-px LABEL
    frame, so the stride knobs are expressed in label px per feature cell:
    ``label_scale = IMAGE_SIZE // image_size`` multiplies
    ``proposal_in_stride`` and ``proposal_tgt_strides`` (the two knobs every
    internal pixel quantity derives from — proposal centres, the validity
    window, the BoxRPB key lattice, delta2bbox clamps), while
    ``proposal_min_size`` stays 50 label px (same object-size prior, half
    the proposal density at 256²). At 512 ``label_scale == 1``."""
    if image_size <= 0 or IMAGE_SIZE % image_size:
        raise ValueError(
            f"encoder image_size {image_size} must divide the {IMAGE_SIZE}-px "
            f"label frame"
        )
    label_scale = IMAGE_SIZE // image_size  # a divisor of 512 = 2^9 → always a power of 2
    base_strides = [4, 8, 16, 32] if sfp_decoder else [8, 16, 32, 64]
    return DetectionHeadConfig(
        with_box_refine=True,
        two_stage=True,
        mixed_selection=True,
        look_forward_twice=True,
        k_one2many=K_ONE2MANY,
        lambda_one2many=LAMBDA_ONE2MANY,
        num_queries_one2one=num_queries_one2one,
        num_queries_one2many=num_queries_one2many,
        reparam=True,
        num_feature_levels=1,
        dec_layers=DEC_LAYERS,
        dim_feedforward=2048,
        dropout=0.0,
        norm_type="pre_norm",
        proposal_feature_levels=4,
        proposal_in_stride=16 * label_scale,
        proposal_tgt_strides=[s * label_scale for s in base_strides],
        proposal_min_size=50,
        sfp_decoder=sfp_decoder,
        decoder_type="global_rpe_decomp",
        decoder_use_checkpoint=decoder_use_checkpoint,
        decoder_rpe_hidden_dim=512,
        decoder_rpe_type="linear",
        add_transformer_encoder=True,
        num_encoder_layers=6,
        encoder_use_checkpoint=encoder_use_checkpoint,
        backbone_use_layernorm=False,
        num_classes=num_classes,
        aux_loss=True,
        topk=100,
        hidden_dim=hidden_dim,
        nheads=8,
    )


class PlainDETRDet(nn.Module):
    """The vendored Plain-DETR detector on precomputed stride-16 grids."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int = WAYMO_NUM_CLASSES,
        num_queries_one2one: int = 300,
        num_queries_one2many: int = 300,
        decoder_use_checkpoint: bool = False,
        encoder_use_checkpoint: bool = False,
        det_fpn: bool = False,
        image_size: int = IMAGE_SIZE,
    ):
        super().__init__()
        config = _make_config(
            hidden_dim, num_queries_one2one, num_queries_one2many,
            num_classes, decoder_use_checkpoint, encoder_use_checkpoint,
            sfp_decoder=det_fpn, image_size=image_size,
        )
        self.image_size = int(image_size)
        self.model = build_model(config, input_dim=input_dim)
        self.num_classes = num_classes

    def forward(self, grid: torch.Tensor) -> dict:
        outputs = self.model(grid)
        if self.training:
            return outputs
        # Eval seam: one2one branch only, plain tensors (generic reshape).
        return {"logits": outputs["pred_logits"], "boxes": outputs["pred_boxes"]}


class WaymoDETRHead(nn.Module):
    """Drop-in sibling of ``WaymoTaskHead`` with a Plain-DETR det head."""

    det_arch = "plaindetr"

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 256,
        num_classes: int = WAYMO_NUM_CLASSES,
        num_queries_one2one: int = 300,
        num_queries_one2many: int = 300,
        decoder_use_checkpoint: bool = False,
        encoder_use_checkpoint: bool = False,
        det_fpn: bool = False,
        depth_hidden_dim: int = 192,
        image_size: int = IMAGE_SIZE,
    ):
        super().__init__()
        self.arch = dict(
            input_dim=int(input_dim), hidden_dim=int(hidden_dim),
            num_classes=int(num_classes),
            num_queries_one2one=int(num_queries_one2one),
            num_queries_one2many=int(num_queries_one2many),
            det_fpn=bool(det_fpn),
            depth_hidden_dim=int(depth_hidden_dim),
            image_size=int(image_size),
        )
        self.det = PlainDETRDet(
            input_dim, hidden_dim, num_classes,
            num_queries_one2one, num_queries_one2many,
            decoder_use_checkpoint, encoder_use_checkpoint,
            det_fpn=det_fpn, image_size=image_size,
        )
        # Same depth module as WaymoTaskHead: satisfies the checkpoint
        # save/strict-load seam and the benchmark's depth decode path.
        self.depth = DepthHead(input_dim, hidden_dim=depth_hidden_dim)

    def forward(self, features: torch.Tensor) -> dict:
        return {"det": self.det(features), "depth": self.depth(features)}


def build_detr_criterion(num_classes: int = WAYMO_NUM_CLASSES):
    """Criterion + full weight dict (aux/_enc/_one2many suffixes included
    — a key missing from the weight dict silently drops that loss)."""
    return build_criterion_and_weights(
        num_classes=num_classes,
        dec_layers=DEC_LAYERS,
        cost_class=DETR_COST_CLASS,
        cost_bbox=DETR_COST_BBOX,
        cost_giou=DETR_COST_GIOU,
        loss_ce=DETR_LOSS_CE,
        loss_bbox=DETR_LOSS_BBOX,
        loss_giou=DETR_LOSS_GIOU,
        two_stage=True,
        k_one2many=K_ONE2MANY,
        reparam=True,
    )


def build_detr_targets(
    boxes: torch.Tensor, counts: torch.Tensor, device=None
) -> list[dict[str, torch.Tensor]]:
    """[(B·T), M, 5] px-512 (x1, y1, w, h, cls∈{1..3}) zero-padded rows +
    [(B·T)] counts → per-frame target dicts on ``device``.

    reparam=True contract: boxes are ABSOLUTE-pixel cxcywh float32 (the
    upstream Normalize transform skips the /wh division under reparam);
    labels are 0-based int64. Row filter mirrors build_centernet_targets:
    count-limited, then degenerate (w/h ≤ 0) and out-of-range classes
    dropped. Pass CPU boxes/counts — the per-frame loop over GPU tensors
    costs many device syncs per step; only the
    final small tensors move to ``device``.
    """
    targets = []
    for i in range(boxes.shape[0]):
        b = boxes[i, : int(counts[i])]
        valid = (b[:, 2] > 0) & (b[:, 3] > 0) & (b[:, 4] >= 1) & (b[:, 4] <= 3)
        b = b[valid].float()
        cxcywh = torch.stack(
            [b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2, b[:, 2], b[:, 3]],
            dim=-1,
        )
        t = {"boxes": cxcywh, "labels": b[:, 4].long() - 1}
        if device is not None:
            t = {k: v.to(device, non_blocking=True) for k, v in t.items()}
        targets.append(t)
    return targets


def _upcast(obj):
    """Recursively float() every tensor (dicts/lists of aux outputs)."""
    if torch.is_tensor(obj):
        return obj.float()
    if isinstance(obj, dict):
        return {k: _upcast(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_upcast(v) for v in obj]
    return obj


def plaindetr_loss(
    outputs: dict,
    boxes: torch.Tensor,
    counts: torch.Tensor,
    criterion,
    weight_dict: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Hybrid one2one + one2many loss on raw batch boxes.

    The forward runs under the harness bf16 autocast; matching and the
    losses run fp32 with autocast disabled (Hungarian cost matrices and
    delta-space L1 are precision-sensitive — same upcast-inside-loss
    convention as the CenterNet/silog losses).
    """
    device = outputs["pred_logits"].device
    targets = build_detr_targets(boxes, counts, device=device)
    with torch.autocast("cuda", enabled=False):
        outputs_f = _upcast(outputs)
        if outputs_f["pred_logits_one2many"].shape[1] == 0:
            # --o2m-queries 0: hybrid branch disabled. Mirrors upstream
            # engine.py, which gates train_hybrid on k_one2many > 0 —
            # running the criterion on an EMPTY one2many set yields NaN
            # loss logs.
            o2o = {k: v for k, v in outputs_f.items() if "one2many" not in k}
            loss_dict = criterion(o2o, targets)
        else:
            loss_dict = train_hybrid(
                outputs_f, targets, K_ONE2MANY, criterion, LAMBDA_ONE2MANY
            )
        total = sum(
            loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict
        )
    logs = {
        "detr_ce": float(loss_dict["loss_ce"]),
        "detr_bbox": float(loss_dict["loss_bbox"]),
        "detr_giou": float(loss_dict["loss_giou"]),
        "detr_card": float(loss_dict["cardinality_error"]),
        "detr_ce_o2m": float(loss_dict.get("loss_ce_one2many", 0.0)),
    }
    return total, logs


@torch.no_grad()
def decode_plaindetr(
    det_out: dict, top_k: int = 100, image_size: int = IMAGE_SIZE
) -> list[dict]:
    """Eval-mode outputs → the ``decoded_to_coco`` contract: one dict per
    row with ``boxes`` [K, 4] (x1, y1, w, h) in 512-px space, ``scores``
    [K], ``classes`` [K] int64 category_id ∈ {1..3}.

    Mirrors the vendored ``PostProcess`` (reparam branch): sigmoid, flat
    top-k over Q×C query-class pairs, absolute cxcywh → xyxy clamped to
    the image, no NMS. K = 100 for AR_100 parity with decode_centernet.
    """
    logits, boxes = det_out["logits"], det_out["boxes"]
    R, Q, C = logits.shape
    prob = logits.sigmoid().reshape(R, Q * C)
    k = min(top_k, Q * C)
    scores, idx = prob.topk(k, dim=1)
    q_idx, cls = idx // C, idx % C
    sel = boxes.gather(1, q_idx.unsqueeze(-1).expand(-1, -1, 4))  # cxcywh abs
    x1 = (sel[..., 0] - sel[..., 2] / 2).clamp(0, image_size)
    y1 = (sel[..., 1] - sel[..., 3] / 2).clamp(0, image_size)
    x2 = (sel[..., 0] + sel[..., 2] / 2).clamp(0, image_size)
    y2 = (sel[..., 1] + sel[..., 3] / 2).clamp(0, image_size)
    xywh = torch.stack([x1, y1, x2 - x1, y2 - y1], dim=-1)
    return [
        {
            "boxes": xywh[i].cpu(),
            "scores": scores[i].cpu(),
            "classes": (cls[i] + 1).long().cpu(),
        }
        for i in range(R)
    ]
