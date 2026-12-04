# The action tower and the joint attention are ported from OpenWAM (https://github.com/OpenWAM-Official/OpenWAM,
# Apache-2.0, commit d8dd33d), which derives from DiffSynth-Studio and Wan-Video/Wan2.2. Modified: DPC's interleaved
# sequence, block masks and KV cache. See NOTICE.md.
"""``WanTransition`` — the Wan 2.2 DiT stack as a DPC transition.

Implements the five-method contract ``DPCModel`` uses for the MoT
(``forward_single_pass``, ``forward_two_pass``, ``forward_two_pass_fused``,
``forward_step``, ``text_prefix``) plus ``grad_checkpointing``, on DPC's
interleaved sequence ``z_0 | z_1 a_0 | z_2 a_1 | …`` with DPC's
BlockMasks, and OpenWAM's dual-system joint self-attention on top of it:

* a STATE tower of Wan blocks (``blocks``, ``time_embedding``,
  ``time_projection``, ``text_embedding``, ``head`` — Wan's parameter
  names, strict-loadable from Wan2.2-TI2V-5B);
* an ACTION tower (``action.*``, OpenWAM ``ActionDiT`` names, width
  ``a_dim`` which may differ from ``dim``; q/k/v project into the shared
  ``n_heads·head_dim`` attention space, ``o`` back);
* ONE joint attention per layer over the interleaved rows — the two
  towers' RoPE'd q/k/v are scattered into DPC's order and attended with
  ``models.mot.flex_attention`` under the caller's BlockMask (FA4 / Triton
  dispatch, cached static masks); the output is split back per tower;
* text enters every block through cross-attention (dense SDPA over the
  L text keys, τ-free K/V — computed once per rollout by ``text_prefix``).

Residuals stay SPLIT inside the stack (``x_z`` at ``dim``, ``x_a`` at
``a_dim``); the interleaved ``[B, S, dim]`` input/output carries the a rows
zero-padded to ``dim`` when ``a_dim < dim``.

Time: ``t_emb_*`` are Wan sinusoids of ``1000·τ`` (``WanSinusoid`` on
DPCModel); the towers' ``time_embedding`` / ``time_projection`` run here
in fp32 (upstream), per frame group for z (compact broadcast) and per token
for a. The final z norm is Wan's ``Head`` norm + modulation of ``e``.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask

from models.mot import flex_attention

from .block import WanDiTBlock, WanHead
from .layers import (
    ActionTimestepEmbedding,
    ActionTimestepModulation,
)
from .rope import WanRope1D, WanRope3D
from .text import WanText


class WanLayerCache(NamedTuple):
    """Per-layer AR cache entry: RoPE'd self K/V ``[B, H, S_cached, D]``
    (interleaved order, no text) plus the τ-free text K/V of both towers
    and the text key mask. Opaque to ``DPCModel`` (never indexed there)."""

    k: torch.Tensor
    v: torch.Tensor
    k_txt_z: torch.Tensor
    v_txt_z: torch.Tensor
    k_txt_a: torch.Tensor | None
    v_txt_a: torch.Tensor | None
    text_mask: torch.Tensor | None


class WanActionTower(nn.Module):
    """OpenWAM ``ActionDiT`` minus ``action_encoder`` / ``action_decoder``
    (dpc's ``a_in`` / ``a_head``) and ``freqs`` (a buffer here)."""

    def __init__(
        self, a_dim: int, attn_dim: int, n_heads: int, ffn_dim: int, n_layers: int,
        text_dim: int, freq_dim: int, eps: float, head_dim: int, max_action_len: int, theta: float,
    ):
        super().__init__()
        self.a_dim = int(a_dim)
        self.blocks = nn.ModuleList(
            [WanDiTBlock(a_dim, attn_dim, n_heads, ffn_dim, eps, kind="action") for _ in range(n_layers)]
        )
        self.time_embedding = ActionTimestepEmbedding(freq_dim, a_dim)
        self.time_projection = ActionTimestepModulation(a_dim, 6)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, a_dim), nn.GELU(approximate="tanh"), nn.Linear(a_dim, a_dim)
        )
        self.rope = WanRope1D(head_dim, max_pos=max_action_len, theta=theta)


class WanTransition(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        n_heads: int,
        head_dim: int,
        ffn_dim: int,
        n_layers: int,
        text_dim: int,
        n_z_per_frame: int,
        rope_grid: tuple[int, int],
        action_chunk: int = 0,
        has_a: bool = True,
        a_dim: int | None = None,
        a_ffn_dim: int | None = None,
        freq_dim: int = 256,
        eps: float = 1e-6,
        max_frames: int = 1024,
        max_action_len: int = 1024,
        rope_theta: float = 10000.0,
        residual_dtype: str = "compute",
        init: str = "wan",
        # Pin each stacked camera's rows to a fixed stride: camera c sits at rows c*stride .. c*stride + cam_rows - 1
        # in RoPE space, in the ds-reduced lattice. None = cameras contiguous (slot // cols).
        cam_rows: int | None = None,
        cam_row_stride: int | None = None,
    ):
        super().__init__()
        self.dim, self.n_heads, self.head_dim = int(dim), int(n_heads), int(head_dim)
        self.attn_dim = self.n_heads * self.head_dim
        self.ffn_dim, self.n_layers = int(ffn_dim), int(n_layers)
        self.text_dim, self.freq_dim, self.eps = int(text_dim), int(freq_dim), float(eps)
        self.n_z = int(n_z_per_frame)
        self.rows, self.cols = int(rope_grid[0]), int(rope_grid[1])
        if self.rows * self.cols != self.n_z:
            raise ValueError(f"rope_grid {rope_grid} does not cover n_z_per_frame={n_z_per_frame}")
        self.cam_row_stride = None if cam_row_stride is None else int(cam_row_stride)
        self.cam_rows = None if self.cam_row_stride is None else int(cam_rows)
        n_row_pos = self.rows
        if self.cam_row_stride is not None:
            if self.cam_rows < 1 or self.rows % self.cam_rows != 0 or self.cam_row_stride < self.cam_rows:
                raise ValueError(f"cam_row_stride {cam_row_stride} needs cam_rows {cam_rows} to divide rows "
                                 f"{self.rows} and to be <= the stride")
            n_row_pos = (self.rows // self.cam_rows - 1) * self.cam_row_stride + self.cam_rows
        self.K = int(action_chunk)
        self.has_a = bool(has_a) and self.K > 0
        if residual_dtype not in ("compute", "fp32"):
            raise ValueError(f"residual_dtype must be 'compute' or 'fp32', got {residual_dtype!r}")
        self.residual_dtype = residual_dtype
        if init not in ("wan", "adaln_zero", "none"):
            raise ValueError(f"init must be 'wan', 'adaln_zero' or 'none', got {init!r}")
        # Per-layer activation checkpointing (single_pass / fused); off by
        # default, DPCModel wires it from ``model.grad_checkpointing``.
        self.grad_checkpointing = False

        # --- state tower (Wan names) ---------------------------------- #
        self.blocks = nn.ModuleList(
            [WanDiTBlock(dim, self.attn_dim, n_heads, ffn_dim, eps, kind="video") for _ in range(n_layers)]
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.head = WanHead(dim, eps)
        self.rope = WanRope3D(self.head_dim, max_pos=max(int(max_frames), n_row_pos, self.cols, 2), theta=rope_theta)

        # --- action tower (OpenWAM names) ----------------------------- #
        if self.has_a:
            self.a_dim = int(a_dim if a_dim is not None else dim)
            if self.a_dim > self.dim:
                raise ValueError(f"a_dim ({self.a_dim}) must be <= dim ({self.dim}) (a rows ride in the dim-wide sequence)")
            self.action = WanActionTower(
                self.a_dim, self.attn_dim, n_heads, int(a_ffn_dim if a_ffn_dim is not None else 4 * self.a_dim),
                n_layers, text_dim, freq_dim, eps, self.head_dim, max_action_len, rope_theta,
            )
        else:
            self.a_dim = self.dim
            self.action = None
        self.reset_parameters(init)

    # ------------------------------------------------------------------ #
    # init                                                                #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def reset_parameters(self, init: str) -> None:
        """``wan``: upstream ``WanModel.init_weights`` (xavier Linears, zero
        biases, N(0, .02) text/time embeddings, ``modulation = randn/√dim``
        kept from construction). ``adaln_zero``: on top of that, zero the
        ``time_projection`` Linear, the gate rows of every ``modulation`` and
        the head modulation — the block stack is the identity at init
        (DPC's MoT convention). ``none``: PyTorch defaults."""
        if init == "none":
            return
        towers = [self] + ([self.action] if self.action is not None else [])
        for tower in towers:
            for m in tower.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            for m in tower.text_embedding.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
            for m in tower.time_embedding.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
        if init == "adaln_zero":
            for tower in towers:
                proj = tower.time_projection[1] if tower is self else tower.time_projection.proj[1]
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)
                for blk in tower.blocks:
                    blk.modulation[:, 2].zero_()
                    blk.modulation[:, 5].zero_()
            self.head.modulation.zero_()

    # ------------------------------------------------------------------ #
    # shared pieces                                                       #
    # ------------------------------------------------------------------ #

    def _rope(self, pos_ids: torch.Tensor, z_idx: torch.Tensor, a_idx: torch.Tensor):
        """cos/sin tables for the z rows (Wan 3-D: frame, row, col with the
        cameras stacked vertically; ``cam_row_stride`` pins each camera's first
        row) and the a rows (OpenWAM 1-D on the global action step
        ``(frame−1)·K + k``)."""
        pz = pos_ids.index_select(0, z_idx)
        f = pz[:, 0]
        slot = pz[:, 1]
        row = slot // self.cols
        if self.cam_row_stride is not None:
            row = (row // self.cam_rows) * self.cam_row_stride + row % self.cam_rows
        cos_z, sin_z = self.rope.build(f, row, slot % self.cols)
        if self.has_a and a_idx.numel() > 0:
            pa = pos_ids.index_select(0, a_idx)
            p = (pa[:, 0] - 1) * self.K + (pa[:, 1] - self.n_z)
            cos_a, sin_a = self.action.rope.build(p.clamp_min(0))
        else:
            cos_a = sin_a = None
        return cos_z, sin_z, cos_a, sin_a

    def _time(self, t_emb_z: torch.Tensor, t_emb_a: torch.Tensor):
        """``e_z`` [B, G, dim], ``e0_z`` [B, G, 6, dim] (state), ``e_a``,
        ``e0_a`` [B, n_a, 6, a_dim] (action) — fp32, autocast off (upstream
        asserts fp32 time embeddings)."""
        dev = t_emb_z.device.type
        with torch.autocast(device_type=dev, enabled=False):
            e_z = self.time_embedding(t_emb_z.float())
            e0_z = self.time_projection(e_z).unflatten(-1, (6, self.dim))
            if self.has_a:
                e_a = self.action.time_embedding(t_emb_a.float())
                e0_a = self.action.time_projection(e_a)
            else:
                e_a = e0_a = None
        return e_z, e0_z, e_a, e0_a

    def _context(self, text: WanText | None, B: int, device, dtype):
        """Projected text context for both towers + key mask. ``None`` text
        = the null condition: zero tokens (Wan's padding), attend all."""
        if text is None:
            tokens = torch.zeros(B, 1, self.text_dim, device=device, dtype=dtype)
            mask = None
        else:
            tokens = text.tokens.to(dtype)
            mask = text.mask
        ctx_z = self.text_embedding(tokens)
        ctx_a = self.action.text_embedding(tokens) if self.has_a else None
        return ctx_z, ctx_a, mask

    def _split(self, x: torch.Tensor, z_idx: torch.Tensor, a_idx: torch.Tensor):
        x_z = x.index_select(1, z_idx)
        x_a = x.index_select(1, a_idx)[..., : self.a_dim] if self.has_a else None
        if self.residual_dtype == "fp32":
            x_z = x_z.float()
            x_a = None if x_a is None else x_a.float()
        return x_z, x_a

    def _merge_out(self, x_z, x_a, z_idx, a_idx, S: int, dtype) -> torch.Tensor:
        B, _, D = x_z.shape
        if not self.has_a or a_idx.numel() == 0:
            return x_z.to(dtype)
        out = x_z.new_empty(B, S, self.dim)
        out.index_copy_(1, z_idx, x_z)
        out.index_copy_(1, a_idx, F.pad(x_a, (0, self.dim - self.a_dim)))
        return out.to(dtype)

    @staticmethod
    def _merge_rows(t_z: torch.Tensor, t_a: torch.Tensor | None, z_idx, a_idx, S: int) -> torch.Tensor:
        """Scatter per-tower ``[B, n, H, D]`` rows into ``[B, H, S, D]``
        (either tower may be absent: a z-only or a-only sub-block)."""
        if t_z is None:
            return t_a.transpose(1, 2)
        if t_a is None or a_idx.numel() == 0:
            return t_z.transpose(1, 2)
        B, _, H, D = t_z.shape
        out = t_z.new_empty(B, S, H, D)
        out.index_copy_(1, z_idx, t_z)
        out.index_copy_(1, a_idx, t_a)
        return out.transpose(1, 2)

    def _attend(self, q, k, v, block_mask: BlockMask | None):
        """Joint attention ``[B, H, S_q, D] × [B, H, S_kv, D]``; flex under a
        BlockMask (FA4/Triton per ``models.mot`` dispatch), SDPA when None."""
        if block_mask is None:
            return F.scaled_dot_product_attention(q, k, v)
        return flex_attention(q, k, v, block_mask=block_mask)

    def _layer_io(self, i: int, x_z, x_a, e0_z, e0_a, z_group, rope, ctx, n_kv_z=None):
        """pre_attn on both towers → (q_z, k_z, v_z, post_z), (q_a, k_a, v_a, post_a)."""
        cos_z, sin_z, cos_a, sin_a = rope
        if x_z.shape[1] > 0:
            q_z, k_z, v_z, post_z = self.blocks[i].pre_attn(x_z, e0_z, z_group, cos_z, sin_z, n_kv=n_kv_z)
        else:  # an a-only sub-block step (decoupled block_layout)
            q_z = k_z = v_z = post_z = None
        if self.has_a and x_a is not None and x_a.shape[1] > 0:
            blk_a = self.action.blocks[i]
            q_a, k_a, v_a, post_a = blk_a.pre_attn(x_a, e0_a, 1, cos_a, sin_a)
        else:
            q_a = k_a = v_a = post_a = None
        return (q_z, k_z, v_z, post_z), (q_a, k_a, v_a, post_a)

    def _layer_post(self, i, x_z, x_a, out, post_z, post_a, z_group, z_idx, a_idx, ctx_kv, tmask):
        """Split the joint output and run both towers' post_attn."""
        B, H, S, D = out.shape
        out = out.transpose(1, 2).reshape(B, S, H * D)
        (kz, vz), (ka, va) = ctx_kv
        if post_z is not None:
            x_z = self.blocks[i].post_attn(x_z, out.index_select(1, z_idx), post_z, z_group, kz, vz, tmask)
        if post_a is not None:
            x_a = self.action.blocks[i].post_attn(x_a, out.index_select(1, a_idx), post_a, 1, ka, va, tmask)
        return x_z, x_a

    def _text_kv(self, i: int, ctx_z, ctx_a):
        kz, vz = self.blocks[i].cross_attn.kv(ctx_z)
        if self.has_a and ctx_a is not None:
            ka, va = self.action.blocks[i].cross_attn.kv(ctx_a)
        else:
            ka = va = None
        return (kz, vz), (ka, va)

    def _run_layer_prefill(self, i, x_z, x_a, e0_z, e0_a, z_group, rope, ctx_z, ctx_a, tmask,
                           z_idx, a_idx, S, block_mask, kv_cache=None):
        """One layer of the single-pass forward (also the prefill pass of the
        two-pass impl). Returns ``(x_z, x_a, k, v)``; with ``kv_cache`` the
        layer attends the given K/V instead of its own (the decode pass)."""
        (q_z, k_z, v_z, post_z), (q_a, k_a, v_a, post_a) = self._layer_io(i, x_z, x_a, e0_z, e0_a, z_group, rope, None)
        q = self._merge_rows(q_z, q_a, z_idx, a_idx, S)
        if kv_cache is None:
            k = self._merge_rows(k_z, k_a, z_idx, a_idx, S)
            v = self._merge_rows(v_z, v_a, z_idx, a_idx, S)
        else:
            k, v = kv_cache
        out = self._attend(q, k, v, block_mask)
        x_z, x_a = self._layer_post(i, x_z, x_a, out, post_z, post_a, z_group, z_idx, a_idx,
                                    self._text_kv(i, ctx_z, ctx_a), tmask)
        return x_z, x_a, k, v

    # ------------------------------------------------------------------ #
    # public entry points (the DPCModel contract)                         #
    # ------------------------------------------------------------------ #

    def forward_single_pass(self, x, z_idx, a_idx, block_mask, t_emb_z, t_emb_a, z_group, pos_ids, text=None):
        B, S, _ = x.shape
        x_z, x_a = self._split(x, z_idx, a_idx)
        e_z, e0_z, e_a, e0_a = self._time(t_emb_z, t_emb_a)
        rope = self._rope(pos_ids, z_idx, a_idx)
        ctx_z, ctx_a, tmask = self._context(text, B, x.device, x.dtype)
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled()
        for i in range(self.n_layers):
            if use_ckpt:
                def _fn(xz_, xa_, _i=i):
                    xz2, xa2, _, _ = self._run_layer_prefill(
                        _i, xz_, xa_, e0_z, e0_a, z_group, rope, ctx_z, ctx_a, tmask, z_idx, a_idx, S, block_mask)
                    return xz2, (xa2 if xa2 is not None else xz2.new_zeros(0))
                x_z, xa_out = torch.utils.checkpoint.checkpoint(_fn, x_z, x_a, use_reentrant=False)
                x_a = None if x_a is None else xa_out
            else:
                x_z, x_a, _, _ = self._run_layer_prefill(
                    i, x_z, x_a, e0_z, e0_a, z_group, rope, ctx_z, ctx_a, tmask, z_idx, a_idx, S, block_mask)
        x_z = self.head(x_z, e_z, z_group)
        return self._merge_out(x_z, x_a, z_idx, a_idx, S, x.dtype)

    def forward_two_pass(self, x_kv, x_q, z_idx, a_idx, block_mask, t_emb_z, t_emb_a, z_group, pos_ids, text=None):
        """kv_cache training impl: K/V from ``x_kv`` (encoder-grad path), Q
        from ``x_q`` (detached z) — the decode pass re-projects q only."""
        B, S, _ = x_kv.shape
        e_z, e0_z, e_a, e0_a = self._time(t_emb_z, t_emb_a)
        rope = self._rope(pos_ids, z_idx, a_idx)
        ctx_z, ctx_a, tmask = self._context(text, B, x_kv.device, x_kv.dtype)
        kv_cache = []
        x_z, x_a = self._split(x_kv, z_idx, a_idx)
        for i in range(self.n_layers):
            x_z, x_a, k, v = self._run_layer_prefill(
                i, x_z, x_a, e0_z, e0_a, z_group, rope, ctx_z, ctx_a, tmask, z_idx, a_idx, S, block_mask)
            kv_cache.append((k, v))
        x_z, x_a = self._split(x_q, z_idx, a_idx)
        for i in range(self.n_layers):
            x_z, x_a, _, _ = self._run_layer_prefill(
                i, x_z, x_a, e0_z, e0_a, z_group, rope, ctx_z, ctx_a, tmask, z_idx, a_idx, S, block_mask,
                kv_cache=kv_cache[i])
        x_z = self.head(x_z, e_z, z_group)
        return self._merge_out(x_z, x_a, z_idx, a_idx, S, x_q.dtype)

    def forward_two_pass_fused(self, x, n_z_kv, z_idx_q, a_idx_q, z_idx_kv, a_idx_kv, block_mask,
                               t_emb_z, t_emb_a, z_group, pos_ids_q, pos_ids_kv, text=None):
        """``[G || F]`` in one pass: Q from every row, K/V from G only (the
        first ``n_z_kv`` z rows + the actions); ``block_mask`` is S' × S."""
        B, S_q, _ = x.shape
        S_kv = int(z_idx_kv.shape[0] + a_idx_kv.shape[0])
        x_z, x_a = self._split(x, z_idx_q, a_idx_q)
        e_z, e0_z, e_a, e0_a = self._time(t_emb_z, t_emb_a)
        rope = self._rope(pos_ids_q, z_idx_q, a_idx_q)  # F rows copy their G twin's position
        ctx_z, ctx_a, tmask = self._context(text, B, x.device, x.dtype)
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled()

        def _layer(i, x_z, x_a):
            (q_z, k_z, v_z, post_z), (q_a, k_a, v_a, post_a) = self._layer_io(
                i, x_z, x_a, e0_z, e0_a, z_group, rope, None, n_kv_z=n_z_kv)
            q = self._merge_rows(q_z, q_a, z_idx_q, a_idx_q, S_q)
            k = self._merge_rows(k_z, k_a, z_idx_kv, a_idx_kv, S_kv)
            v = self._merge_rows(v_z, v_a, z_idx_kv, a_idx_kv, S_kv)
            out = self._attend(q, k, v, block_mask)
            return self._layer_post(i, x_z, x_a, out, post_z, post_a, z_group, z_idx_q, a_idx_q,
                                    self._text_kv(i, ctx_z, ctx_a), tmask)

        for i in range(self.n_layers):
            if use_ckpt:
                def _fn(xz_, xa_, _i=i):
                    xz2, xa2 = _layer(_i, xz_, xa_)
                    return xz2, (xa2 if xa2 is not None else xz2.new_zeros(0))
                x_z, xa_out = torch.utils.checkpoint.checkpoint(_fn, x_z, x_a, use_reentrant=False)
                x_a = None if x_a is None else xa_out
            else:
                x_z, x_a = _layer(i, x_z, x_a)
        x_z = self.head(x_z, e_z, z_group)
        return self._merge_out(x_z, x_a, z_idx_q, a_idx_q, S_q, x.dtype)

    def text_prefix(self, text: WanText | None, batch_size: int | None = None, device=None, dtype=None):
        """The AR-cache seed: every layer's τ-free text K/V (both towers) with
        EMPTY self K/V. ``DPCModel.sample`` passes the result as
        ``kv_cache_past`` of the first step."""
        if text is None:
            assert batch_size is not None and device is not None and dtype is not None
            B = batch_size
        else:
            B = text.tokens.shape[0]
            device, dtype = text.tokens.device, (dtype or text.tokens.dtype)
        ctx_z, ctx_a, tmask = self._context(text, B, device, dtype)
        empty = torch.zeros(B, self.n_heads, 0, self.head_dim, device=device, dtype=dtype)
        out = []
        for i in range(self.n_layers):
            (kz, vz), (ka, va) = self._text_kv(i, ctx_z, ctx_a)
            out.append(WanLayerCache(empty, empty, kz, vz, ka, va, tmask))
        return out

    def forward_step(self, x_new, z_idx_new, a_idx_new, t_emb_z_new, t_emb_a_new, z_group, pos_ids_new,
                     kv_cache_past, text_valid=None):
        """Incremental step: the stepped sub-block attends the cached self
        K/V + itself with no mask (SDPA). ``text_valid`` is unused (the text
        is not on the self-attention key axis; its mask rides in the cache)."""
        B, L_new, _ = x_new.shape
        if kv_cache_past is None:
            kv_cache_past = self.text_prefix(None, batch_size=B, device=x_new.device, dtype=x_new.dtype)
        x_z, x_a = self._split(x_new, z_idx_new, a_idx_new)
        e_z, e0_z, e_a, e0_a = self._time(t_emb_z_new, t_emb_a_new)
        rope = self._rope(pos_ids_new, z_idx_new, a_idx_new)
        new_cache = []
        for i in range(self.n_layers):
            past = kv_cache_past[i]
            (q_z, k_z, v_z, post_z), (q_a, k_a, v_a, post_a) = self._layer_io(
                i, x_z, x_a, e0_z, e0_a, z_group, rope, None)
            q = self._merge_rows(q_z, q_a, z_idx_new, a_idx_new, L_new)
            k = torch.cat([past.k, self._merge_rows(k_z, k_a, z_idx_new, a_idx_new, L_new)], dim=2)
            v = torch.cat([past.v, self._merge_rows(v_z, v_a, z_idx_new, a_idx_new, L_new)], dim=2)
            out = F.scaled_dot_product_attention(q, k, v)
            x_z, x_a = self._layer_post(i, x_z, x_a, out, post_z, post_a, z_group, z_idx_new, a_idx_new,
                                        ((past.k_txt_z, past.v_txt_z), (past.k_txt_a, past.v_txt_a)), past.text_mask)
            new_cache.append(past._replace(k=k, v=v))
        if x_z.shape[1] > 0:
            x_z = self.head(x_z, e_z, z_group)
        return self._merge_out_step(x_z, x_a, z_idx_new, a_idx_new, L_new, x_new.dtype), new_cache

    def _merge_out_step(self, x_z, x_a, z_idx, a_idx, S, dtype):
        """Like ``_merge_out`` but tolerant of a z-free (a-only) sub-block."""
        if x_z.shape[1] == 0:
            return F.pad(x_a, (0, self.dim - self.a_dim)).to(dtype)
        return self._merge_out(x_z, x_a, z_idx, a_idx, S, dtype)
