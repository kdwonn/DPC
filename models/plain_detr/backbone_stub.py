# dpc-port: new file. Replaces DINOBackbone + BackboneWithPositionEncoding (DINOv3 backbone.py,
# not vendored) for PRECOMPUTED single-level backbone features.

import torch
from torch import Tensor, nn

from .misc import NestedTensor
from .position_encoding import PositionEmbeddingSine


class PrecomputedBackbone(nn.Module):
    """Backbone stub for precomputed single-level features.

    The DETR head (detr.py) expects ``self.backbone(samples)`` to return
    ``(features, pos)`` where ``features`` is a list of NestedTensor and ``pos`` a
    list of position embeddings — the contract of BackboneWithPositionEncoding.
    Here the features are already computed upstream, so the forward only wraps the
    raw feature map in a NestedTensor with an all-False (nothing padded) mask and
    computes the sine position embedding on it.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.num_channels = [input_dim]
        self.strides = [16]
        self.position_embedding = PositionEmbeddingSine(num_pos_feats=hidden_dim // 2, normalize=True)

    def forward(self, feat: Tensor) -> tuple[list[NestedTensor], list[Tensor]]:
        assert feat.ndim == 4, f"expected [B, C, H, W] feature tensor, got shape {tuple(feat.shape)}"
        assert feat.shape[1] == self.num_channels[0], (
            f"expected {self.num_channels[0]} channels, got {feat.shape[1]}"
        )
        b, _, h, w = feat.shape
        # detr.py asserts mask is not None — all-False means no padded positions.
        mask = torch.zeros((b, h, w), dtype=torch.bool, device=feat.device)
        out = [NestedTensor(feat, mask)]
        # mirrors BackboneWithPositionEncoding.forward, incl. the .to(dtype) cast
        pos = [self.position_embedding(x).to(x.tensors.dtype) for x in out]
        return out, pos
