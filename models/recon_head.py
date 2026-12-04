"""Linear patch decoder — the ``task_hook="recon"`` head.

One per-token linear map from the latent (``encoder.out_dim``) to a
``patch_size × patch_size × 3`` pixel patch, unpatchified onto the encoder's
input frame — no neck, no upsampling, no nonlinearity. It reads the
x-space endpoint estimate on the DINOv3 patch lattice (``[(B·T), D, H, W]``
from ``models.heatmap_head.tokens_to_grid``) exactly like the det/depth
hook heads, and the target is the encoder's own preprocessed input
(``encoder.preprocess(frames)``: resize + center-crop + DINO mean/std) so
the MSE lives in the normalized pixel space the backbone sees.

Params are fp32, the forward runs under the ambient autocast, and the caller
takes the MSE in fp32.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class LinearPatchDecoder(nn.Module):
    """``[B, D, H, W]`` latent grid → ``[B, C, H·p, W·p]`` pixels, linear per token."""

    def __init__(self, input_dim: int, patch_size: int, out_channels: int = 3):
        super().__init__()
        self.patch_size = int(patch_size)
        self.out_channels = int(out_channels)
        # 1×1 conv == one Linear(D, C·p²) applied to every token.
        self.proj = nn.Conv2d(
            int(input_dim), self.out_channels * self.patch_size ** 2, kernel_size=1
        )

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        return F.pixel_shuffle(self.proj(grid), self.patch_size)
