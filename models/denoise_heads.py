"""Wide denoising heads for the z stream.

Both heads implement the (z, x_t) -> x_0 signature from the RAE / DDT / FlowWM
family: the narrow transition output conditions, and the noisy observation is
re-read AT FULL RESOLUTION, so the prediction does not have to pass through
the rank-``dim`` bottleneck of a single output Linear. References:

- RAE (2510.11690) Thm 1: a denoiser whose width < token dim carries an
  irreducible loss floor; their DDT head is shallow and wide.
- DDT (2504.05741) Eq. 4: the velocity decoder takes (x_t, t, z_t) — the
  noisy latent is a DIRECT decoder input, z_t is conditioning only.
- FlowWM (2606.29059): noisy x_tau is the token stream, context enters via
  cross-attention, RoPE on both streams.
- MAR (2406.11838) SimpleMLPAdaLN: per-token residual MLP over the noisy
  token, conditioned via AdaLN on t_emb + Linear(z); zero-init on every adaLN
  projection and the final output Linear.

Head contract (both classes):
    forward(h, x_t, tau) -> pred                     (clean-x or v, caller's
        h    [..., N_pack, trunk_dim]                 prediction_type decides)
        x_t  [..., N_raw, data_dim]
        tau  [...]          (one scalar per frame; leading dims match h/x_t)
        pred [..., N_raw, data_dim]

The caller (DPCModel) owns the detach discipline: ``x_t`` must arrive
detached wherever the two-stream split detaches the z input, so that
d loss_z(frame i) / d z_clean_i == 0 also holds through the head's direct
noisy-input route.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from models.mot import RotaryEmbedding, TimestepEmbedder, apply_rope


def _run_block(block: nn.Module, use_ckpt: bool, *args):
    """Per-block activation checkpointing (training forwards only; sampling
    runs under no_grad and takes the plain path). Trades one extra block
    forward per step for not storing the per-token activations. No RNG ops
    inside the blocks, so recompute is exact.
    """
    if use_ckpt and torch.is_grad_enabled():
        return torch.utils.checkpoint.checkpoint(
            block, *args, use_reentrant=False
        )
    return block(*args)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class _AdaLNFinalLayer(nn.Module):
    """MAR/DiT FinalLayer: LN (no affine) -> modulate(shift, scale) -> Linear.

    ``y`` must be broadcastable to ``x``'s shape on the last dim (per-token
    [..., N, W] or per-frame [..., 1, W]). The adaLN projection AND the output
    Linear are zero-initialized (MAR initialize_weights; DiT-style), so the
    head predicts exactly 0 at init.
    """

    def __init__(self, width: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.linear = nn.Linear(width, out_dim)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(y).chunk(2, dim=-1)
        return self.linear(_modulate(self.norm(x), shift, scale))


class _MARResBlock(nn.Module):
    """Residual block following MAR (``mar/models/diffloss.py``): LN ->
    modulate -> Linear -> SiLU -> Linear, gated residual. Square MLP (no FFN
    expansion); adaLN projection zero-initialized.
    """

    def __init__(self, width: int):
        super().__init__()
        self.in_ln = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = _modulate(self.in_ln(x), shift, scale)
        return x + gate * self.mlp(h)


class MLPAdaLNHead(nn.Module):
    """MAR-style per-token denoising MLP with co-located AdaLN conditioning.

    Per raw token: x_t (data_dim) is projected to ``width`` and refined by
    ``depth`` MAR ResBlocks. The conditioning vector is
    ``y = cond_embed(h) + time_embed(tau)`` — MAR's ``t + c`` — where
    ``cond_embed`` lifts each trunk token to its k x k raw-slot conditioning
    vectors (the caller passes an ``_IdentityLinearUnpatchify(trunk_dim,
    width, k, ...)``; for ds=1 that degenerates to a plain per-token Linear).
    Every raw token is conditioned by its OWN co-located slice of the
    transition output.
    """

    def __init__(
        self,
        cond_embed: nn.Module,
        data_dim: int,
        width: int,
        depth: int = 3,
    ):
        super().__init__()
        self.width = int(width)
        self.cond_embed = cond_embed
        self.input_proj = nn.Linear(data_dim, width)
        self.time_embed = TimestepEmbedder(width)
        self.blocks = nn.ModuleList(_MARResBlock(width) for _ in range(int(depth)))
        self.final_layer = _AdaLNFinalLayer(width, data_dim)
        self.grad_checkpointing = False
        self._init_weights()

    def _init_weights(self) -> None:
        # MAR _basic_init: xavier on Linears, zero bias; then zero the adaLN
        # and final layers again and use normal std 0.02 for the time embed.
        def basic_init(m: nn.Module) -> None:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.input_proj.apply(basic_init)
        self.cond_embed.apply(basic_init)
        self.time_embed.apply(basic_init)
        for blk in self.blocks:
            blk.mlp.apply(basic_init)
            nn.init.zeros_(blk.adaLN_modulation[-1].weight)
            nn.init.zeros_(blk.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)
        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02)

    def forward(
        self, h: torch.Tensor, x_t: torch.Tensor, tau: torch.Tensor
    ) -> torch.Tensor:
        y = self.cond_embed(h) + self.time_embed(tau).unsqueeze(-2)
        x = self.input_proj(x_t)
        for blk in self.blocks:
            x = _run_block(blk, self.grad_checkpointing, x, y)
        return self.final_layer(x, y)


class _DecoderBlock(nn.Module):
    """Pre-LN decoder block: self-attn -> cross-attn(memory) -> FFN, each
    sublayer AdaLN-zero-conditioned on the per-frame tau embedding. The
    transition output z enters through cross-attention, so AdaLN carries tau
    only. RoPE on q/k of both attentions; memory keys use raw-lattice
    coordinates scaled by the patchify kernel so query/key geometry is aligned.
    """

    def __init__(self, width: int, n_heads: int, ffn_mult: int, qk_norm: bool):
        super().__init__()
        if width % n_heads != 0:
            raise ValueError(f"width {width} not divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.head_dim = width // n_heads
        self.norm1 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.self_qkv = nn.Linear(width, 3 * width)
        self.self_out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.cross_q = nn.Linear(width, width)
        self.cross_kv = nn.Linear(width, 2 * width)
        self.cross_out = nn.Linear(width, width)
        self.norm3 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn_mult * width),
            nn.SiLU(),
            nn.Linear(ffn_mult * width, width),
        )
        if qk_norm:
            self.q_norm_self = nn.RMSNorm(self.head_dim)
            self.k_norm_self = nn.RMSNorm(self.head_dim)
            self.q_norm_cross = nn.RMSNorm(self.head_dim)
            self.k_norm_cross = nn.RMSNorm(self.head_dim)
        else:
            self.q_norm_self = self.k_norm_self = None
            self.q_norm_cross = self.k_norm_cross = None
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 9 * width))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        M, S, _ = x.shape
        return x.view(M, S, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,          # [M, Nq, W]
        mem: torch.Tensor,        # [M, Nkv, W]
        y: torch.Tensor,          # [M, 1, W] per-frame tau embedding
        rope_q: tuple[torch.Tensor, torch.Tensor],
        rope_kv: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        (s1, g1, gate1, s2, g2, gate2, s3, g3, gate3) = self.adaLN_modulation(
            y
        ).chunk(9, dim=-1)
        M, Nq, W = x.shape

        # Self-attention over the frame's raw tokens.
        hx = _modulate(self.norm1(x), s1, g1)
        q, k, v = self.self_qkv(hx).chunk(3, dim=-1)
        q, k, v = self._heads(q), self._heads(k), self._heads(v)
        if self.q_norm_self is not None:
            q = self.q_norm_self(q)
            k = self.k_norm_self(k)
        q = apply_rope(q, *rope_q)
        k = apply_rope(k, *rope_q)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + gate1 * self.self_out(attn.transpose(1, 2).reshape(M, Nq, W))

        # Cross-attention: transition output tokens as K/V.
        hx = _modulate(self.norm2(x), s2, g2)
        q = self._heads(self.cross_q(hx))
        k, v = self.cross_kv(mem).chunk(2, dim=-1)
        k, v = self._heads(k), self._heads(v)
        if self.q_norm_cross is not None:
            q = self.q_norm_cross(q)
            k = self.k_norm_cross(k)
        q = apply_rope(q, *rope_q)
        k = apply_rope(k, *rope_kv)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + gate2 * self.cross_out(attn.transpose(1, 2).reshape(M, Nq, W))

        # FFN.
        hx = _modulate(self.norm3(x), s3, g3)
        return x + gate3 * self.ffn(hx)


class CrossAttnDecoderHead(nn.Module):
    """Per-frame transformer decoder over raw noisy tokens, z as cross-attn KV.

    Queries are the frame's ``N_raw`` noisy tokens (full-rank input route);
    memory is the frame's ``N_pack`` transition-output tokens projected to
    ``width`` once at the input. Frames are independent (the transition
    already aggregated temporal context block-causally, so per-frame
    conditioning carries it — the DDT/RAE decomposition). 2D axial RoPE over
    the raw lattice on both attention paths. Multi-camera identity lattices:
    the encoder concatenates cameras along the token axis (camera-major,
    row-major within a camera), and the head stacks the per-camera lattices
    VERTICALLY in RoPE space — camera ``c`` occupies rows ``[c·H, (c+1)·H)`` —
    so every token has a distinct coordinate and the within-camera relative
    geometry is unchanged.

    ``patch_w``: the per-camera grid is ``patches_per_side`` rows by
    ``patch_w`` columns; None = square. ``cam_row_stride`` (raw patches): camera
    ``c`` starts at row ``c·stride``; None = ``patches_per_side``, the contiguous
    rule above. The RoPE tables are position-indexed, so at a larger size every
    position they share keeps its value.
    """

    def __init__(
        self,
        trunk_dim: int,
        data_dim: int,
        width: int,
        depth: int = 2,
        n_heads: int = 0,
        kernel: int = 1,
        patches_per_side: int = 32,
        ffn_mult: int = 4,
        qk_norm: bool = True,
        n_cameras: int = 1,
        patch_w: int | None = None,
        cam_row_stride: int | None = None,
    ):
        super().__init__()
        n_heads = int(n_heads) if n_heads else max(1, int(width) // 64)
        self.width = int(width)
        H = int(patches_per_side)
        W = H if patch_w is None else int(patch_w)
        stride = H if cam_row_stride is None else int(cam_row_stride)
        k = int(kernel)
        C = int(n_cameras)
        if C < 1:
            raise ValueError(f"n_cameras must be >= 1, got {C}")
        if H % k != 0:
            raise ValueError(f"patches_per_side {H} not divisible by kernel {k}")
        if W % k != 0:
            raise ValueError(f"patch_w {W} not divisible by kernel {k}")
        if stride < H:
            raise ValueError(f"cam_row_stride {stride} must be >= the per-camera rows {H}")
        Hk, Wk = H // k, W // k
        self.n_cameras = C
        self.cam_row_stride = stride
        self.n_raw = C * H * W
        self.n_pack = C * Hk * Wk
        self.mem_in = nn.Linear(trunk_dim, width)
        self.input_proj = nn.Linear(data_dim, width)
        self.time_embed = TimestepEmbedder(width)
        head_dim = width // n_heads
        self.rope = RotaryEmbedding(head_dim, max_t=C * stride, max_j=W)
        # Raw-lattice (row, col) coords for queries; packed tokens sit at their
        # block's top-left raw coordinate (uniform half-block offset — relative
        # geometry is preserved, which is all RoPE encodes). Camera c's rows
        # are offset by c·stride (vertical stacking; identity for C = 1).
        rr, cc = torch.arange(H, dtype=torch.long), torch.arange(W, dtype=torch.long)
        q_cam = torch.stack(
            [rr.repeat_interleave(W), cc.repeat(H)], dim=-1
        )  # [H*W, 2] row-major
        rp, cp = torch.arange(Hk, dtype=torch.long) * k, torch.arange(Wk, dtype=torch.long) * k
        kv_cam = torch.stack(
            [rp.repeat_interleave(Wk), cp.repeat(Hk)], dim=-1
        )  # [Hk*Wk, 2]
        cam_off = torch.tensor([[stride, 0]], dtype=torch.long)
        q_pos = torch.cat([q_cam + c * cam_off for c in range(C)], dim=0)      # [C*H*W, 2]
        kv_pos = torch.cat([kv_cam + c * cam_off for c in range(C)], dim=0)    # [C*Hk*Wk, 2]
        self.register_buffer("q_pos", q_pos, persistent=False)
        self.register_buffer("kv_pos", kv_pos, persistent=False)
        self.blocks = nn.ModuleList(
            _DecoderBlock(width, n_heads, ffn_mult, qk_norm) for _ in range(int(depth))
        )
        self.final_layer = _AdaLNFinalLayer(width, data_dim)
        self.grad_checkpointing = False

    def forward(
        self,
        h: torch.Tensor,
        x_t: torch.Tensor,
        tau: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``cond`` (skip head): an extra per-frame conditioning vector
        added to the AdaLN input ``y`` alongside the tau embedding. Shape
        ``[..., width]``, broadcastable against ``time_embed(tau)``'s
        ``[*lead, width]`` (a ``[1, width]`` constant is the shared-head
        own-frame case). The head owns no cond parameters, so the state_dict
        does not depend on it (the k/action embedders live in ``SkipCond``).
        """
        lead = x_t.shape[:-2]
        D = x_t.shape[-1]
        x = self.input_proj(x_t).reshape(-1, self.n_raw, self.width)
        mem = self.mem_in(h).reshape(-1, self.n_pack, self.width)
        if cond is None:
            y = self.time_embed(tau).reshape(-1, 1, self.width).to(x.dtype)
        else:
            y = (self.time_embed(tau) + cond).reshape(-1, 1, self.width).to(x.dtype)
        rope_q = self.rope.build_cos_sin(self.q_pos)
        rope_kv = self.rope.build_cos_sin(self.kv_pos)
        for blk in self.blocks:
            x = _run_block(blk, self.grad_checkpointing, x, mem, y, rope_q, rope_kv)
        out = self.final_layer(x, y)
        return out.reshape(*lead, self.n_raw, D)


class SkipCond(nn.Module):
    """Conditioning embedder for the multi-skip head of the navigation model.

    Produces the vector added to a ``CrossAttnDecoderHead``'s AdaLN input:

        cond = k_embed(k / skip_k_norm) + a_embed(A_norm)

    ``k`` is embedded CONTINUOUSLY through a ``TimestepEmbedder`` (not an
    nn.Embedding), so an unseen k — including the far-goal offsets that
    exceed the window, where ``k / skip_k_norm > 1`` — is still defined.
    ``A_norm`` is the composed endpoint displacement of the target frame in
    the anchor's body frame, divided by ``k * action_scales`` so it stays
    O(1) for every k.

    Lives OUTSIDE the head so that ``skip_head='shared'`` (one head serving
    both the own-frame and the skip query) and ``'separate'`` share exactly
    the same conditioning module and the head's state_dict is unchanged.
    """

    def __init__(self, width: int, action_dim: int = 3):
        super().__init__()
        self.width = int(width)
        self.action_dim = int(action_dim)
        self.k_embed = TimestepEmbedder(self.width)
        self.a_embed = nn.Sequential(
            nn.Linear(self.action_dim, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
        )

    def forward(self, k_norm: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        """``k_norm`` ``[...]`` (already divided by ``skip_k_norm``),
        ``a_norm`` ``[..., action_dim]`` -> ``[..., width]``."""
        return self.k_embed(k_norm) + self.a_embed(a_norm.to(self.a_embed[0].weight.dtype))


class SkipKCond(nn.Module):
    """k-only conditioner for the skip head (``skip_cond_type='k_only'``):
    ``cond = k_embed(k / skip_k_norm)``.

    The action-free version of ``SkipCond``, for world models without actions:
    the k-ahead target is the MARGINAL future at offset k. k is embedded
    continuously through a ``TimestepEmbedder``, as in ``SkipCond.k_embed``.
    """

    def __init__(self, width: int):
        super().__init__()
        self.width = int(width)
        self.k_embed = TimestepEmbedder(self.width)

    def forward(self, k_norm: torch.Tensor) -> torch.Tensor:
        """``k_norm`` ``[...]`` (already divided by ``skip_k_norm``) ->
        ``[..., width]``."""
        return self.k_embed(k_norm)


class _SlotBlock(nn.Module):
    """Pre-LN transformer block over the action-chunk slots: LN -> qkv ->
    SDPA over ALL slots (PAD included, no mask) -> proj; LN -> MLP (4x, GELU)."""

    def __init__(self, width: int, n_heads: int):
        super().__init__()
        if width % n_heads != 0:
            raise ValueError(f"width {width} not divisible by n_heads {n_heads}")
        self.n_heads = int(n_heads)
        self.head_dim = int(width) // self.n_heads
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [M, S, W]
        M, S, W = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(M, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(M, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(M, S, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(M, S, W))
        return x + self.mlp(self.norm2(x))


class SkipActionCond(nn.Module):
    """Action-sequence conditioner for the skip head
    (``skip_cond_type='action_seq'``).

    The manipulation action is a chunked control signal with no closed-form
    composition (unlike the SE(2) rows ``SkipCond`` composes), so the
    condition is the SEQUENCE of clean action chunks over the gap, tokenised
    one chunk per slot and padded to a FIXED number of slots with a learned
    ``pad`` token — the pad count is the implicit skip length (no explicit k
    embedding). A small pre-LN transformer over the slots (PAD included, no
    mask; ``slot_emb`` gives each slot its position) is mean-pooled and
    projected to the head's AdaLN width by a ZERO-initialised ``out`` Linear,
    so at init the skip head is exactly τ-only (the same AdaLN-zero rule as
    the head's own gates).

    ``forward(chunks [..., S, chunk_dim], real [..., S] bool) -> [..., out_dim]``:
    ``token = where(real, in_proj(chunk), pad) + slot_emb``; ``S`` must equal
    ``n_slots``. The chunk CONTENT of a PAD slot is never read.
    """

    def __init__(
        self,
        chunk_dim: int,
        n_slots: int,
        width: int = 512,
        depth: int = 2,
        n_heads: int = 8,
        out_dim: int = 1536,
    ):
        super().__init__()
        self.chunk_dim = int(chunk_dim)
        self.n_slots = int(n_slots)
        self.width = int(width)
        self.out_dim = int(out_dim)
        self.in_proj = nn.Linear(self.chunk_dim, self.width)
        self.pad = nn.Parameter(torch.empty(self.width))
        self.slot_emb = nn.Parameter(torch.empty(self.n_slots, self.width))
        nn.init.normal_(self.pad, std=0.02)
        nn.init.normal_(self.slot_emb, std=0.02)
        self.blocks = nn.ModuleList(
            _SlotBlock(self.width, int(n_heads)) for _ in range(int(depth))
        )
        self.norm = nn.LayerNorm(self.width, eps=1e-6)
        self.out = nn.Linear(self.width, self.out_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, chunks: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        lead = chunks.shape[:-2]
        S = int(chunks.shape[-2])
        if S != self.n_slots:
            raise ValueError(
                f"SkipActionCond expects {self.n_slots} slots, got {S}"
            )
        x = self.in_proj(chunks.to(self.in_proj.weight.dtype))       # [..., S, W]
        x = torch.where(real[..., None], x, self.pad.to(x.dtype))
        x = x + self.slot_emb.to(x.dtype)
        x = x.reshape(-1, S, self.width)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x).mean(dim=1)                                  # [M, W]
        return self.out(x).reshape(*lead, self.out_dim)
