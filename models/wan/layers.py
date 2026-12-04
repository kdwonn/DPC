# Port of OpenWAM (https://github.com/OpenWAM-Official/OpenWAM, Apache-2.0, commit d8dd33d), which derives from
# DiffSynth-Studio and Wan-Video/Wan2.2. Modified: PyTorch SDPA only, fp32 norms, per-group modulation.
# See NOTICE.md.
"""Wan 2.2 sublayers with Wan's parameter names.

Ported from OpenWAM ``wan/models/dit.py`` (DiffSynth's copy of
Wan-Video/Wan2.2 ``wan/modules/model.py``) and
``action_backbone/{separate_action_dit,components}.py``. Names, tensor
layouts and norm placement are the checkpoint contract; the numerics follow
upstream Wan (fp32 LayerNorm / modulation / gate, RMSNorm weight applied in
the activation dtype).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import apply_rope_pairs


# --------------------------------------------------------------------------- #
# Norms                                                                       #
# --------------------------------------------------------------------------- #


class WanLayerNorm(nn.Module):
    """Upstream ``WanLayerNorm``: LayerNorm in fp32, cast back to the input
    dtype. ``elementwise_affine=False`` for norm1/norm2 (no parameters),
    True for norm3 (``weight``/``bias``)."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
            self.bias = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = None if self.weight is None else self.weight.float()
        b = None if self.bias is None else self.bias.float()
        return F.layer_norm(x.float(), (self.dim,), w, b, self.eps).type_as(x)


class WanRMSNorm(nn.Module):
    """Wan ``RMSNorm``: fp32 rms over the FULL width (q/k norms act on
    ``n_heads*head_dim`` before the head split), weight applied in the
    activation dtype (upstream's bf16-parameter run; = qk_norm_cast_back)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


# --------------------------------------------------------------------------- #
# Time                                                                        #
# --------------------------------------------------------------------------- #


def wan_sinusoid(dim: int, position: torch.Tensor) -> torch.Tensor:
    """``sinusoidal_embedding_1d``: ``[cos(p·θ_j) ‖ sin(p·θ_j)]`` with
    ``θ_j = 10000^(-j/(dim/2))``, fp64 math, fp32 result."""
    half = dim // 2
    sinusoid = torch.outer(
        position.reshape(-1).to(torch.float64),
        torch.pow(10000.0, -torch.arange(half, dtype=torch.float64, device=position.device) / half),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(torch.float32).reshape(*position.shape, dim)


class WanSinusoid(nn.Module):
    """DPCModel's ``timestep`` for the Wan transition: the parameter-free
    sinusoid of ``t = 1000·τ`` (Wan's timestep scale). ``time_embedding``
    lives in the transition."""

    def __init__(self, freq_dim: int = 256, t_scale: float = 1000.0):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.t_scale = float(t_scale)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        return wan_sinusoid(self.freq_dim, tau.float() * self.t_scale)


class ActionTimestepEmbedding(nn.Module):
    """OpenWAM ``TimestepEmbedding`` (keys ``time_embedding.mlp.{0,2}``);
    the sinusoid is computed by the caller."""

    def __init__(self, freq_dim: int, dim: int):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, sinusoid: torch.Tensor) -> torch.Tensor:
        return self.mlp(sinusoid)


class ActionTimestepModulation(nn.Module):
    """OpenWAM ``TimestepModulation`` (keys ``time_projection.proj.1``)."""

    def __init__(self, dim: int, n_params: int = 6):
        super().__init__()
        self.n_params = int(n_params)
        self.proj = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * n_params))

    def forward(self, t_embed: torch.Tensor) -> torch.Tensor:
        return self.proj(t_embed).unflatten(-1, (self.n_params, -1))


# --------------------------------------------------------------------------- #
# Attention projections                                                       #
# --------------------------------------------------------------------------- #


def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """``[B, S, H·D] -> [B, S, H, D]`` (Wan's ``b s (n d)`` layout)."""
    B, S, HD = x.shape
    return x.view(B, S, n_heads, HD // n_heads)


class WanSelfAttentionProj(nn.Module):
    """Wan ``SelfAttention`` / OpenWAM ``ActionSelfAttention`` projections:
    ``q, k, v: in_dim -> attn_dim``, ``o: attn_dim -> in_dim``, ``norm_q`` /
    ``norm_k`` RMSNorm(attn_dim). The attention call itself lives in the
    transition (joint over both towers)."""

    def __init__(self, in_dim: int, attn_dim: int, n_heads: int, eps: float = 1e-6):
        super().__init__()
        self.in_dim, self.attn_dim, self.n_heads = int(in_dim), int(attn_dim), int(n_heads)
        self.head_dim = self.attn_dim // self.n_heads
        self.q = nn.Linear(in_dim, attn_dim)
        self.k = nn.Linear(in_dim, attn_dim)
        self.v = nn.Linear(in_dim, attn_dim)
        self.o = nn.Linear(attn_dim, in_dim)
        self.norm_q = WanRMSNorm(attn_dim, eps=eps)
        self.norm_k = WanRMSNorm(attn_dim, eps=eps)

    def qkv(
        self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, n_kv: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """RoPE'd ``q`` [B, n, H, D] over all rows and ``k``/``v`` over the
        first ``n_kv`` rows (all when None) — the fused two-pass projects K/V
        from the G rows only."""
        H = self.n_heads
        q = apply_rope_pairs(split_heads(self.norm_q(self.q(h)), H), cos, sin)
        h_kv = h if n_kv is None else h[:, :n_kv]
        k = apply_rope_pairs(split_heads(self.norm_k(self.k(h_kv)), H), cos[:h_kv.shape[1]], sin[:h_kv.shape[1]])
        v = split_heads(self.v(h_kv), H)
        return q, k, v


class WanCrossAttention(nn.Module):
    """Wan ``CrossAttention`` / OpenWAM ``BridgeCrossAttention`` (text K/V):
    ``q: in_dim -> attn_dim``, ``k, v: kv_dim -> attn_dim``, ``o``,
    ``norm_q`` / ``norm_k``. Dense SDPA over the L text keys; ``mask``
    [B, L] bool (True = attend) or None (attend all — Wan's zero-padded
    ``text_len`` context)."""

    def __init__(self, in_dim: int, attn_dim: int, kv_dim: int, n_heads: int, eps: float = 1e-6):
        super().__init__()
        self.in_dim, self.attn_dim, self.n_heads = int(in_dim), int(attn_dim), int(n_heads)
        self.head_dim = self.attn_dim // self.n_heads
        self.q = nn.Linear(in_dim, attn_dim)
        self.k = nn.Linear(kv_dim, attn_dim)
        self.v = nn.Linear(kv_dim, attn_dim)
        self.o = nn.Linear(attn_dim, in_dim)
        self.norm_q = WanRMSNorm(attn_dim, eps=eps)
        self.norm_k = WanRMSNorm(attn_dim, eps=eps)

    def kv(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Text K/V ``[B, H, L, D]`` from the projected context ``[B, L, kv_dim]``
        (τ-free — cached once per rollout by ``WanTransition.text_prefix``)."""
        H = self.n_heads
        k = split_heads(self.norm_k(self.k(ctx)), H).transpose(1, 2)
        v = split_heads(self.v(ctx), H).transpose(1, 2)
        return k, v

    def forward(
        self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
    ) -> torch.Tensor:
        B, n, _ = x.shape
        q = split_heads(self.norm_q(self.q(x)), self.n_heads).transpose(1, 2)  # [B, H, n, D]
        attn_mask = None if mask is None else mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=attn_mask)
        return self.o(out.transpose(1, 2).reshape(B, n, self.attn_dim))


def wan_ffn(dim: int, ffn_dim: int) -> nn.Sequential:
    """``ffn.0`` Linear → GELU(tanh) → ``ffn.2`` Linear (Wan and OpenWAM)."""
    return nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))


# --------------------------------------------------------------------------- #
# Grouped AdaLN arithmetic (fp32, per-group broadcast)                        #
# --------------------------------------------------------------------------- #


def modulate_grouped(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, group: int) -> torch.Tensor:
    """Wan ``modulate``: ``x·(1+scale)+shift`` in fp32 with per-GROUP params
    (``x`` [B, G·group, D]; ``shift``/``scale`` [B, G, D]); result in
    ``x.dtype``. Elementwise broadcast — bitwise equal to Wan's per-token
    ``[B, L, 6, dim]`` materialisation."""
    B, n, D = x.shape
    out = x.float().view(B, -1, group, D) * (1.0 + scale.float()[:, :, None]) + shift.float()[:, :, None]
    return out.view(B, n, D).to(x.dtype)


def gate_grouped(x: torch.Tensor, gate: torch.Tensor, y: torch.Tensor, group: int) -> torch.Tensor:
    """Wan ``GateModule``: ``x + gate·y`` in fp32 (upstream's fp32 autocast
    on the residual gate), result in ``x.dtype`` (the residual dtype)."""
    B, n, D = x.shape
    out = x.float().view(B, -1, group, D) + gate.float()[:, :, None] * y.float().view(B, -1, group, D)
    return out.view(B, n, D).to(x.dtype)
