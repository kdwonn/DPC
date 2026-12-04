# Port of OpenWAM (https://github.com/OpenWAM-Official/OpenWAM, Apache-2.0, commit d8dd33d), which derives from
# DiffSynth-Studio and Wan-Video/Wan2.2. Modified: split around DPC's joint attention, per-group fp32 modulation.
# See NOTICE.md.
"""The Wan 2.2 DiT block, split around the joint attention.

``WanDiTBlock.pre_attn`` = norm1 → modulate → q/k/v → norm_q/norm_k → RoPE
(OpenWAM ``wan_backbone.py:523-550`` / ``separate_action_dit.py:781-816``);
``post_attn`` = o → gate → text cross-attention on norm3 (ungated, τ-free)
→ FFN on modulated norm2 → gate (``wan_backbone.py:569-586`` /
``separate_action_dit.py:843-871``). The chunk order of ``modulation + e0``
is ``[shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]``.

``kind="video"`` uses Wan's attribute names (``norm1``, ``norm2``,
``norm3``); ``kind="action"`` OpenWAM's (``self_attn_norm``, ``ffn_norm``,
``context_attn_norm``). Everything else is shared, including
``modulation`` [1, 6, dim] initialised ``randn / sqrt(dim)``.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import (
    WanCrossAttention,
    WanLayerNorm,
    WanSelfAttentionProj,
    gate_grouped,
    modulate_grouped,
    wan_ffn,
)


class WanDiTBlock(nn.Module):
    def __init__(
        self, dim: int, attn_dim: int, n_heads: int, ffn_dim: int, eps: float = 1e-6, kind: str = "video",
    ):
        super().__init__()
        if kind not in ("video", "action"):
            raise ValueError(f"kind must be 'video' or 'action', got {kind!r}")
        self.kind = kind
        self.dim, self.attn_dim, self.n_heads = int(dim), int(attn_dim), int(n_heads)
        self.self_attn = WanSelfAttentionProj(dim, attn_dim, n_heads, eps)
        self.cross_attn = WanCrossAttention(dim, attn_dim, dim, n_heads, eps)
        if kind == "video":
            self.norm1 = WanLayerNorm(dim, eps, elementwise_affine=False)
            self.norm2 = WanLayerNorm(dim, eps, elementwise_affine=False)
            self.norm3 = WanLayerNorm(dim, eps, elementwise_affine=True)
        else:
            self.self_attn_norm = WanLayerNorm(dim, eps, elementwise_affine=False)
            self.ffn_norm = WanLayerNorm(dim, eps, elementwise_affine=False)
            self.context_attn_norm = WanLayerNorm(dim, eps, elementwise_affine=True)
        self.ffn = wan_ffn(dim, ffn_dim)
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    # attribute-name indirection (Wan vs OpenWAM names)
    @property
    def attn_norm(self) -> WanLayerNorm:
        return self.norm1 if self.kind == "video" else self.self_attn_norm

    @property
    def ctx_norm(self) -> WanLayerNorm:
        return self.norm3 if self.kind == "video" else self.context_attn_norm

    @property
    def mlp_norm(self) -> WanLayerNorm:
        return self.norm2 if self.kind == "video" else self.ffn_norm

    def pre_attn(
        self,
        x: torch.Tensor,
        e0: torch.Tensor,
        group: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        n_kv: int | None = None,
    ):
        """``x`` [B, G·group, dim] residual; ``e0`` [B, G, 6, dim] fp32 time
        modulation (``time_projection`` output). Returns RoPE'd ``q`` [B, n,
        H, D], ``k``/``v`` over the first ``n_kv`` rows, and the post-state
        ``(gate_msa, shift_mlp, scale_mlp, gate_mlp)`` each [B, G, dim]."""
        mod = (self.modulation.float() + e0.float()).unbind(dim=2)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod
        h = modulate_grouped(self.attn_norm(x), shift_msa, scale_msa, group)
        q, k, v = self.self_attn.qkv(h, cos, sin, n_kv=n_kv)
        return q, k, v, (gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def post_attn(
        self,
        x: torch.Tensor,
        attn_out: torch.Tensor,
        post: tuple[torch.Tensor, ...],
        group: int,
        text_k: torch.Tensor,
        text_v: torch.Tensor,
        text_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """``attn_out`` [B, n, attn_dim] is the un-projected joint-attention
        output for this tower's rows."""
        gate_msa, shift_mlp, scale_mlp, gate_mlp = post
        x = gate_grouped(x, gate_msa, self.self_attn.o(attn_out), group)
        x = x + self.cross_attn(self.ctx_norm(x), text_k, text_v, text_mask).to(x.dtype)
        h = modulate_grouped(self.mlp_norm(x), shift_mlp, scale_mlp, group)
        return gate_grouped(x, gate_mlp, self.ffn(h), group)


class WanHead(nn.Module):
    """Wan ``Head`` WITHOUT its ``head`` Linear: the final LayerNorm with
    the shift/scale modulation from the time EMBEDDING ``e`` (not ``e0``),
    keys ``head.modulation`` [1, 2, dim]. The output projection is dpc's
    ``z_head`` (or the latent adapter's ``head.head`` under the Wan VAE)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm = WanLayerNorm(dim, eps, elementwise_affine=False)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x: torch.Tensor, e: torch.Tensor, group: int) -> torch.Tensor:
        shift, scale = (self.modulation.float() + e.float()[:, :, None, :]).unbind(dim=2)
        return modulate_grouped(self.norm(x), shift, scale, group)
