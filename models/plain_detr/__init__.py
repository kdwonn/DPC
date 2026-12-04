# dpc-port: vendored Plain-DETR detection head, from DINOv3 (dinov3/eval/detection,
# https://github.com/facebookresearch/dinov3, DINOv3 License) plus the training machinery of
# Plain-DETR (MIT). Self-contained: torch + numpy + scipy only. "dpc-port" marks every local
# change to upstream code. See NOTICE.md.

from .backbone_stub import PrecomputedBackbone
from .config import DetectionHeadConfig
from .criterion import SetCriterion, build_criterion_and_weights, sigmoid_focal_loss, train_hybrid
from .detr import MLP, PlainDETR, PlainDETRReParam, PostProcess, build_model
from .matcher import HungarianMatcher
from .position_encoding import PositionEmbeddingSine, PositionEncoding

__all__ = [
    "DetectionHeadConfig",
    "HungarianMatcher",
    "MLP",
    "PlainDETR",
    "PlainDETRReParam",
    "PositionEmbeddingSine",
    "PositionEncoding",
    "PostProcess",
    "PrecomputedBackbone",
    "SetCriterion",
    "build_criterion_and_weights",
    "build_model",
    "sigmoid_focal_loss",
    "train_hybrid",
]
