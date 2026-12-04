"""Latent adapter boundary for the Wan transition.

One class covers every latent the transition may sit on: a ``LatentSpec``
names the channel count, the per-camera token grid and the patch, and
``WanPatchAdapter`` is Wan's ``patch_embedding`` (Conv3d, stride = patch) on
the way in and Wan's ``Head.head`` + ``unpatchify`` on the way out, over a
``[B, C, T, n_cams*H, W]`` grid with the cameras stacked VERTICALLY (the
``CrossAttnDecoderHead`` convention).

Token order: the conv output is read out ``(f, h, w)`` row-major over the
stacked grid — camera-major, row-major within a camera — i.e. exactly the
order ``DPCEncoder`` / ``_IdentityPatchifyLinear`` already use, so the
DINO instance (``C=384, grid=(14,14), patch=(1,ds,ds)``) is the existing
``z_in``/``z_head`` pair spelled as Wan's modules.

A Wan VAE latent is another ``LatentSpec`` (``C=48``, ``grid=(H_lat, W_lat)``,
``patch=(1,2,2)``, ``t_compress=4``, ``s_compress=16``) over VAE latents in
dpc's ``[B, T, N_raw, C]`` token form.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from utils.image_fit import patch_grid_hw


@dataclass(frozen=True)
class LatentSpec:
    channels: int
    grid: tuple[int, int]            # (H, W) tokens per frame PER CAMERA
    n_cams: int = 1
    patch: tuple[int, int, int] = (1, 1, 1)   # (t, h, w); t must be 1 (dpc blocks are frames)
    t_compress: int = 1              # informational: video frames per latent frame
    s_compress: int = 16             # informational: pixels per latent token side

    def __post_init__(self) -> None:
        if self.patch[0] != 1:
            raise ValueError("temporal patch must be 1: dpc's block layout is per latent frame")
        H, W = self.grid
        if H % self.patch[1] != 0 or W % self.patch[2] != 0:
            raise ValueError(f"grid {self.grid} not divisible by patch {self.patch[1:]}")

    @property
    def n_raw(self) -> int:
        return self.n_cams * self.grid[0] * self.grid[1]

    @property
    def rope_grid(self) -> tuple[int, int]:
        """(rows, cols) of the transition token lattice (cameras stacked)."""
        return self.n_cams * self.grid[0] // self.patch[1], self.grid[1] // self.patch[2]

    @property
    def n_tokens(self) -> int:
        r, c = self.rope_grid
        return r * c

    @staticmethod
    def from_encoder(encoder) -> "LatentSpec":
        """DINO/identity instance from a ``DPCEncoder``-like object; an
        encoder that carries its own ``latent_spec`` wins."""
        spec = getattr(encoder, "latent_spec", None)
        if isinstance(spec, LatentSpec):
            return spec
        H, W = patch_grid_hw(encoder)
        n_cam = int(getattr(encoder, "num_cameras", 1))
        ds = int(getattr(encoder, "identity_downsample", 1) or 1)
        if getattr(encoder, "resampler_type", "identity") not in ("identity", "selfattn"):
            raise ValueError("the Wan latent adapter needs the identity/selfattn resampler (a spatial token grid)")
        return LatentSpec(channels=int(encoder.out_dim), grid=(H, W), n_cams=n_cam, patch=(1, ds, ds))


class WanPatchEmbed(nn.Module):
    """``patch_embedding`` — Wan's Conv3d over the stacked token grid."""

    def __init__(self, spec: LatentSpec, dim: int):
        super().__init__()
        self.spec = spec
        self.patch_embedding = nn.Conv3d(spec.channels, dim, kernel_size=spec.patch, stride=spec.patch)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """``[..., T, N_raw, C] -> [..., T, N, dim]`` (leading batch dims kept)."""
        spec = self.spec
        lead = z.shape[:-3]
        T, N_raw, C = z.shape[-3:]
        if N_raw != spec.n_raw or C != spec.channels:
            raise ValueError(f"expected [.., T, {spec.n_raw}, {spec.channels}], got [.., {T}, {N_raw}, {C}]")
        H, W = spec.grid
        x = z.reshape(-1, T, spec.n_cams * H, W, C).permute(0, 4, 1, 2, 3)  # [B, C, T, rows, cols]
        x = self.patch_embedding(x)                                          # [B, dim, T, Hp, Wp]
        B, D = x.shape[0], x.shape[1]
        x = x.permute(0, 2, 3, 4, 1).reshape(B, T, -1, D)
        return x.reshape(*lead, T, spec.n_tokens, D)


class WanUnpatchify(nn.Module):
    """``head.head`` (Linear dim -> C*prod(patch)) + Wan's ``unpatchify``
    ``(x y z c)`` channel-minor, back to dpc's ``[.., T, N_raw, C]``."""

    def __init__(self, spec: LatentSpec, dim: int):
        super().__init__()
        self.spec = spec
        self.head = nn.Linear(dim, spec.channels * math.prod(spec.patch))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        spec = self.spec
        lead = h.shape[:-3]
        T, N, D = h.shape[-3:]
        if N != spec.n_tokens:
            raise ValueError(f"expected {spec.n_tokens} transition tokens, got {N}")
        rows, cols = spec.rope_grid
        pt, ph, pw = spec.patch
        y = self.head(h).reshape(-1, T, rows, cols, pt, ph, pw, spec.channels)
        # b f h w x y z c -> b c (f x) (h y) (w z)
        y = y.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(-1, spec.channels, T * pt, rows * ph, cols * pw)
        y = y.permute(0, 2, 3, 4, 1).reshape(-1, T * pt, spec.n_raw, spec.channels)
        return y.reshape(*lead, T * pt, spec.n_raw, spec.channels)
