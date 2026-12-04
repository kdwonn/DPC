"""The z-decoder DiT: a Wan 2.2 block stack without text cross-attention.

Sequence: one copy of the clip, ``T`` latent frames × ``n_cams·H/ph × W/pw``
tokens (cameras stacked vertically, camera-major / row-major — the order
``DPCEncoder`` emits z in). Each input token is the patch embedding of the
channel concat ``[x_τ (noisy VAE latent) ‖ z̃ (encoder z)]`` at the same
16-px cells, so z conditions every token at its own position and there are
no separate condition tokens.

Time: one noise level per latent frame (diffusion forcing). ``τ`` and the
condition-noise level ``σ`` each pass through Wan's sinusoid of ``1000·x``
and their own MLP; the two embeddings are summed into ``e`` [B, T, dim],
``time_projection`` maps it to the shared 6-vector ``e0`` and every block
adds its own ``modulation`` table (adaLN-single, Wan's layout). The σ MLP's
last Linear starts at zero, so σ enters as an exact no-op at init.

Blocks reuse ``models/wan/layers.py`` (``WanSelfAttentionProj``,
``WanLayerNorm``, ``wan_ffn``, the grouped fp32 modulate / gate) and
``WanRope3D``; the attention is dense bidirectional SDPA.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.wan.block import WanHead
from models.wan.latent import LatentSpec, WanPatchEmbed, WanUnpatchify
from models.wan.layers import WanLayerNorm, WanSelfAttentionProj, gate_grouped, modulate_grouped, wan_ffn, wan_sinusoid
from models.wan.rope import WanRope3D


class ZDecBlock(nn.Module):
    """Wan ``WanAttentionBlock`` minus ``norm3`` / ``cross_attn``: non-affine
    pre-LN → modulate → self-attention (q/k RMSNorm, 3-D RoPE) → gate →
    non-affine LN → modulate → GELU-tanh FFN → gate."""

    def __init__(self, dim: int, n_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim, self.n_heads = int(dim), int(n_heads)
        self.norm1 = WanLayerNorm(dim, eps, elementwise_affine=False)
        self.self_attn = WanSelfAttentionProj(dim, dim, n_heads, eps)
        self.norm2 = WanLayerNorm(dim, eps, elementwise_affine=False)
        self.ffn = wan_ffn(dim, ffn_dim)
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(self, x: torch.Tensor, e0: torch.Tensor, group: int, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """``x`` [B, T·group, dim]; ``e0`` [B, T, 6, dim] fp32."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.float() + e0.float()
        ).unbind(dim=2)
        h = modulate_grouped(self.norm1(x), shift_msa, scale_msa, group)
        q, k, v = self.self_attn.qkv(h, cos, sin)                       # [B, S, H, D]
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        B, H, S, D = out.shape
        x = gate_grouped(x, gate_msa, self.self_attn.o(out.transpose(1, 2).reshape(B, S, H * D)), group)
        h = modulate_grouped(self.norm2(x), shift_mlp, scale_mlp, group)
        return gate_grouped(x, gate_mlp, self.ffn(h), group)


class ZDecDiT(nn.Module):
    """``forward(x_t, z, tau, sigma) -> v̂``, all in dpc's raw token form:
    ``x_t`` [B, T, N_raw, C_lat], ``z`` [B, T, N_raw, C_z], ``tau`` /
    ``sigma`` [B, T], output [B, T, N_raw, C_lat]."""

    def __init__(
        self,
        *,
        dim: int = 1280,
        n_heads: int = 20,
        n_layers: int = 32,
        ffn_mult: int = 4,
        latent_channels: int = 48,
        z_channels: int = 768,
        grid: tuple[int, int] = (14, 14),
        n_cams: int = 3,
        patch: tuple[int, int] = (2, 2),
        freq_dim: int = 256,
        eps: float = 1e-6,
        max_frames: int = 64,
        rope_theta: float = 10000.0,
        init: str = "adaln_zero",
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim {dim} not divisible by n_heads {n_heads}")
        if init not in ("adaln_zero", "wan"):
            raise ValueError(f"init must be 'adaln_zero' or 'wan', got {init!r}")
        self.dim, self.n_heads, self.head_dim = int(dim), int(n_heads), int(dim) // int(n_heads)
        self.n_layers, self.freq_dim = int(n_layers), int(freq_dim)
        self.latent_channels, self.z_channels = int(latent_channels), int(z_channels)
        self.grad_checkpointing = bool(grad_checkpointing)
        p = (1, int(patch[0]), int(patch[1]))
        grid = (int(grid[0]), int(grid[1]))
        self.in_spec = LatentSpec(self.latent_channels + self.z_channels, grid, int(n_cams), p, 4, 16)
        self.out_spec = LatentSpec(self.latent_channels, grid, int(n_cams), p, 4, 16)
        self.rows, self.cols = self.in_spec.rope_grid
        self.n_tok = self.in_spec.n_tokens                                 # tokens per latent frame

        self.patch_in = WanPatchEmbed(self.in_spec, dim)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.sigma_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([ZDecBlock(dim, n_heads, int(ffn_mult) * dim, eps) for _ in range(n_layers)])
        self.head = WanHead(dim, eps)
        self.out = WanUnpatchify(self.out_spec, dim)
        self.rope = WanRope3D(self.head_dim, max_pos=max(int(max_frames), self.rows, self.cols, 2), theta=rope_theta)
        self.reset_parameters(init)

    @torch.no_grad()
    def reset_parameters(self, init: str) -> None:
        """Upstream ``WanModel.init_weights`` (xavier Linears and patch conv,
        zero biases, N(0, .02) time MLPs) plus the σ MLP's last Linear at zero.
        ``adaln_zero`` also zeroes ``time_projection``, every block's gate rows,
        the head modulation and the output Linear (the decoder outputs v̂ = 0
        at init, the WanTransition ``adaln_zero`` branch + dpc's zero head)."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        conv = self.patch_in.patch_embedding
        nn.init.xavier_uniform_(conv.weight.view(conv.weight.shape[0], -1))
        nn.init.zeros_(conv.bias)
        for seq in (self.time_embedding, self.sigma_embedding):
            for m in seq:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.sigma_embedding[2].weight)
        nn.init.zeros_(self.sigma_embedding[2].bias)
        if init == "adaln_zero":
            nn.init.zeros_(self.time_projection[1].weight)
            nn.init.zeros_(self.time_projection[1].bias)
            for blk in self.blocks:
                blk.modulation[:, 2].zero_()
                blk.modulation[:, 5].zero_()
            self.head.modulation.zero_()
            nn.init.zeros_(self.out.head.weight)
            nn.init.zeros_(self.out.head.bias)
        else:
            nn.init.zeros_(self.out.head.weight)   # Wan zeroes head.head.weight too

    def rope_tables(self, T: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """cos/sin ``[T·n_tok, head_dim/2]`` over (frame, row, col)."""
        f = torch.arange(T, device=device).repeat_interleave(self.n_tok)
        slot = torch.arange(self.n_tok, device=device).repeat(T)
        return self.rope.build(f, slot // self.cols, slot % self.cols)

    def embed_time(self, tau: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``e`` [B, T, dim] and ``e0`` [B, T, 6, dim], fp32 with autocast off."""
        with torch.autocast(device_type=tau.device.type, enabled=False):
            e = self.time_embedding(wan_sinusoid(self.freq_dim, tau.float() * 1000.0))
            e = e + self.sigma_embedding(wan_sinusoid(self.freq_dim, sigma.float() * 1000.0))
            e0 = self.time_projection(e).unflatten(-1, (6, self.dim))
        return e, e0

    def forward(self, x_t: torch.Tensor, z: torch.Tensor, tau: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        B, T = x_t.shape[:2]
        if tau.shape != (B, T) or sigma.shape != (B, T):
            raise ValueError(f"tau/sigma must be [B, T] = {(B, T)}, got {tuple(tau.shape)} / {tuple(sigma.shape)}")
        h = self.patch_in(torch.cat([x_t, z.to(x_t.dtype)], dim=-1))       # [B, T, n_tok, dim]
        h = h.reshape(B, T * self.n_tok, self.dim)
        e, e0 = self.embed_time(tau, sigma)
        cos, sin = self.rope_tables(T, h.device)
        g = self.n_tok
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                h = torch.utils.checkpoint.checkpoint(blk, h, e0, g, cos, sin, use_reentrant=False)
            else:
                h = blk(h, e0, g, cos, sin)
        h = self.head(h, e, g)
        return self.out(h.view(B, T, self.n_tok, self.dim))
