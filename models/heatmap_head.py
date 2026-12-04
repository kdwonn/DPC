# Copyright (c) 2025 Francois Porcher, FAIR (Fundamental AI Research), Meta
# HeatmapPatchPredictor, HeatmapPixelPredictor and HeatmapLatentPredictor are
# ported from FlowWM (https://github.com/facebookresearch/Flow-World-Models,
# models/models.py), licensed under CC BY-NC 4.0. See NOTICE.md. The
# architecture is unchanged; the surrounding helpers were rewritten.
"""Heatmap head, token-to-grid reshape and cross-entropy target helpers.

``HeatmapLatentPredictor`` holds four independent conv heads, {square, circle}
× {patch, pixel}. It is a toy-video readout; the released recipes only use
``tokens_to_grid`` from this module.

Input everywhere: latents on the spatial grid ``[(B·T), D, H, W]`` in DINOv3
row-major patch order (``tokens_to_grid`` does the reshape from DPC's
``[..., N, D]`` token layout).

Cross-entropy targets come from int16 ``(x, y)`` centers as flat class
indices: pixel ``y·W + x`` (65,536-way), patch ``clamp(y//16)·Wp +
clamp(x//16)`` (256-way).

The head's parameters are fp32. Training runs it under the ambient bf16
autocast; evaluation decodes run it in fp32 outside autocast on upcast latents.
"""
from __future__ import annotations

import torch
from torch import nn


class HeatmapPatchPredictor(nn.Module):
    """[B, D, H, W] → patch logits [B, 1, H, W] (16×16 grid at H=W=16)."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=1, stride=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_dim, 1, kernel_size=1, stride=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class HeatmapPixelPredictor(nn.Module):
    """[B, D, H, W] → pixel logits [B, 1, H·P, W·P] (256×256 at P=16)."""

    def __init__(
        self, input_dim: int, hidden_dim: int, patch_size: int, dropout: float = 0.0
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.ConvTranspose2d(hidden_dim, 1, kernel_size=patch_size, stride=patch_size),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class HeatmapLatentPredictor(nn.Module):
    """The four heads. Submodule names match the upstream state_dict."""

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 256,
        patch_size: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.square_heatmap_patch_predictor = HeatmapPatchPredictor(
            input_dim, hidden_dim, dropout
        )
        self.circle_heatmap_patch_predictor = HeatmapPatchPredictor(
            input_dim, hidden_dim, dropout
        )
        self.square_heatmap_pixel_predictor = HeatmapPixelPredictor(
            input_dim, hidden_dim, patch_size, dropout
        )
        self.circle_heatmap_pixel_predictor = HeatmapPixelPredictor(
            input_dim, hidden_dim, patch_size, dropout
        )

    def forward(self, latents: torch.Tensor) -> dict[str, torch.Tensor]:
        """latents [(B·T), D, H, W] → four logit maps (keys ``{shape}_{head}``)."""
        return {
            "square_patch": self.square_heatmap_patch_predictor(latents),
            "circle_patch": self.circle_heatmap_patch_predictor(latents),
            "square_pixel": self.square_heatmap_pixel_predictor(latents),
            "circle_pixel": self.circle_heatmap_pixel_predictor(latents),
        }


def tokens_to_grid(z: torch.Tensor, patches_per_side: int) -> torch.Tensor:
    """DPC token layout ``[..., N, D]`` → conv layout ``[..., D, H, W]``.

    ``N = patches_per_side²`` in DINOv3 row-major order (token n sits at
    row ``n // H``, col ``n % H``).
    Leading dims are flattened by the caller; this only moves the last two.
    """
    *lead, N, D = z.shape
    H = int(patches_per_side)
    if N != H * H:
        raise ValueError(f"expected N = {H * H} tokens, got {N}")
    return z.reshape(*lead, H, H, D).permute(*range(len(lead)), -1, -3, -2).contiguous()


def centers_to_class_targets(
    centers: torch.Tensor, image_size: int = 256, patch_size: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """int16 ``[..., 2]`` (x, y) centers → (pixel_target, patch_target) long.

    pixel = ``y·W + x`` over the ``image_size²`` grid; patch = floor-divide
    ``// patch_size`` clamped to the last cell, then ``py·Wp + px``.
    """
    c = centers.long()
    x, y = c[..., 0], c[..., 1]
    pixel = y * image_size + x
    wp = image_size // patch_size
    px = (x // patch_size).clamp(max=wp - 1)
    py = (y // patch_size).clamp(max=wp - 1)
    patch = py * wp + px
    return pixel, patch


def decode_logits_to_xy(logits: torch.Tensor) -> torch.Tensor:
    """Logit map ``[..., 1, H, W]`` (or ``[..., H, W]``) → argmax ``(x, y)``.

    ``x = idx % W``, ``y = idx // W``.
    Returns long ``[..., 2]``.
    """
    if logits.shape[-3:-2] == (1,):
        logits = logits.squeeze(-3)
    W = logits.shape[-1]
    flat = logits.reshape(*logits.shape[:-2], -1)
    idx = flat.argmax(dim=-1)
    return torch.stack((idx % W, idx // W), dim=-1)
