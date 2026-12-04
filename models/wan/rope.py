# Port of OpenWAM (https://github.com/OpenWAM-Official/OpenWAM, Apache-2.0, commit d8dd33d), which derives from
# DiffSynth-Studio and Wan-Video/Wan2.2. Modified: fp32 cos/sin tables and real arithmetic. See NOTICE.md.
"""Wan 2.2 rotary embeddings (3-D video RoPE + OpenWAM's 1-D action RoPE).

Port of ``precompute_freqs_cis_3d`` / ``precompute_freqs_cis`` / ``rope_apply``
(OpenWAM ``wan/models/dit.py:103-123``, DiffSynth's copy of Wan-Video/Wan2.2
``rope_params`` / ``rope_apply``) and ``precompute_freqs_cis_1d`` /
``rope_apply_1d`` (OpenWAM ``action_backbone/components.py:30-62``).

Conventions that determine checkpoint compatibility (do not change):
  * pairs are ADJACENT elements ``(x[2j], x[2j+1])`` — Wan views the head as
    complex via ``reshape(..., -1, 2)`` — not MoT's half-split pairs;
  * the 3-D split of the ``head_dim/2`` complex pairs is
    ``[c - 2*(c//3), c//3, c//3]`` over (frame, row, col) with
    ``c = head_dim // 2`` (Wan: 22/21/21 at head_dim 128), each axis with its
    own base-θ frequencies ``θ^(-2j/d_axis)`` (``d_axis`` = the axis' REAL
    width), 1024 positions per axis;
  * the action RoPE rotates every pair by the action-step index with
    ``θ^(-2j/head_dim)``.

Storage deviates from Wan on purpose: the tables are fp32
cos/sin non-persistent buffers and the rotation is real arithmetic —
``Module.to(dtype)`` would corrupt a complex buffer and inductor does not
lower complex ops. ``exact=True`` reproduces Wan's fp64 complex multiply.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def wan_axis_widths(head_dim: int) -> tuple[int, int, int]:
    """Real widths (d_f, d_h, d_w) of the three RoPE axes.

    Upstream Wan-Video/Wan2.2 ``rope_params``: ``d_h = d_w = 2*(D//6)``,
    ``d_f = D - 4*(D//6)`` with ``D = head_dim`` (128: 44/42/42 = 22/21/21
    pairs). DiffSynth/OpenWAM's ``precompute_freqs_cis_3d`` uses
    ``D - 2*(D//3), D//3, D//3``, which coincides with upstream whenever
    ``D//3`` is even and is unbuildable otherwise (head_dim 64 would drop half
    a pair per spatial axis: 11+10+10 ≠ 32). This is upstream's rule:
    64 → 24/20/20, 96 → 32/32/32, 128 → 44/42/42.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    d_hw = 2 * (head_dim // 6)
    d_f = head_dim - 2 * d_hw
    assert d_f % 2 == 0 and d_f + 2 * d_hw == head_dim
    return d_f, d_hw, d_hw


def _axis_angles(width: int, n_pos: int, theta: float) -> torch.Tensor:
    """``[n_pos, width//2]`` fp64 angles ``pos * θ^(-2j/width)`` (Wan's
    ``precompute_freqs_cis`` before ``torch.polar``)."""
    if width % 2 != 0:
        raise ValueError(f"axis width must be even, got {width}")
    freqs = 1.0 / (theta ** (torch.arange(0, width, 2, dtype=torch.float64)[: width // 2] / width))
    return torch.outer(torch.arange(n_pos, dtype=torch.float64), freqs)


def apply_rope_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ADJACENT pairs of ``x`` [B, S, H, D] (Wan's ``b s n d`` layout)
    by ``cos``/``sin`` [S, D/2] (fp32 math, cast back to ``x.dtype``). Equals
    Wan's complex multiply ``view_as_complex(x.reshape(..., D/2, 2)) *
    polar(1, angle)``."""
    dtype = x.dtype
    xf = x.float().unflatten(-1, (-1, 2))
    xr, xi = xf[..., 0], xf[..., 1]
    c = cos.view(1, cos.shape[0], 1, cos.shape[1]).to(torch.float32)
    s = sin.view(1, sin.shape[0], 1, sin.shape[1]).to(torch.float32)
    out = torch.stack([xr * c - xi * s, xr * s + xi * c], dim=-1).flatten(-2)
    return out.to(dtype)


def apply_rope_pairs_exact(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Wan's exact path on ``x`` [B, S, H, D]: fp64 complex multiply with
    ``polar(1, angles)`` (``angles`` [S, D/2] fp64), result cast to
    ``x.dtype``. Oracle only."""
    freqs = torch.polar(torch.ones_like(angles), angles).view(1, angles.shape[0], 1, angles.shape[1])
    xc = torch.view_as_complex(x.to(torch.float64).reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * freqs.to(xc.device)).flatten(-2).to(x.dtype)


class WanRope3D(nn.Module):
    """Per-token (frame, row, col) → cos/sin ``[S, head_dim/2]`` tables.

    ``max_pos`` positions per axis (Wan: 1024). ``build(f, h, w)`` gathers
    the three axis tables in Wan's order (frame pairs, then row, then col).
    """

    def __init__(self, head_dim: int, max_pos: int = 1024, theta: float = 10000.0):
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_pos = int(max_pos)
        self.theta = float(theta)
        widths = wan_axis_widths(self.head_dim)
        self.widths = widths
        for name, width in zip(("f", "h", "w"), widths):
            ang = _axis_angles(width, self.max_pos, self.theta)
            self.register_buffer(f"cos_{name}", ang.cos().to(torch.float32), persistent=False)
            self.register_buffer(f"sin_{name}", ang.sin().to(torch.float32), persistent=False)

    def build(self, f: torch.Tensor, h: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos = torch.cat([self.cos_f[f], self.cos_h[h], self.cos_w[w]], dim=-1)
        sin = torch.cat([self.sin_f[f], self.sin_h[h], self.sin_w[w]], dim=-1)
        return cos, sin

    def angles_exact(self, f: torch.Tensor, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """fp64 angles ``[S, head_dim/2]`` for the oracle path (recomputed,
        not read from the fp32 buffers)."""
        parts = []
        for name, width, pos in zip(("f", "h", "w"), self.widths, (f, h, w)):
            parts.append(_axis_angles(width, self.max_pos, self.theta).to(pos.device)[pos])
        return torch.cat(parts, dim=-1)


class WanRope1D(nn.Module):
    """OpenWAM's action RoPE: every pair rotates by the action-step index."""

    def __init__(self, head_dim: int, max_pos: int = 1024, theta: float = 10000.0):
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_pos = int(max_pos)
        self.theta = float(theta)
        ang = _axis_angles(self.head_dim, self.max_pos, self.theta)
        self.register_buffer("cos_p", ang.cos().to(torch.float32), persistent=False)
        self.register_buffer("sin_p", ang.sin().to(torch.float32), persistent=False)

    def build(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos_p[p], self.sin_p[p]

    def angles_exact(self, p: torch.Tensor) -> torch.Tensor:
        return _axis_angles(self.head_dim, self.max_pos, self.theta).to(p.device)[p]
