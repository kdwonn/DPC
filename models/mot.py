"""Mixture-of-Transformers backbone for DPC.

Per-modality parameters at every layer (QKV/O projections, FFN weights, RMSNorms,
AdaLN-zero MLPs); the only globally shared op is softmax(QK^T)V.

``action_expert`` controls whether the a-modality owns that second parameter
set. ``"separate"`` is the plain MoT. ``"shared"`` keeps the a-token
SLICES in the interleaved layout (same z_idx/a_idx/block masks/RoPE) but routes
them through the z modules: no a-side module is constructed at all and every
a-branch call site dispatches on ``self.shared_a``. The a modules are NOT
aliased to the z ones — ``accelerator.save_state`` writes a safetensors file,
which refuses shared storages.

Layout convention: the sequence is **interleaved** — z and a tokens alternate
by block, indexed by static integer buffers ``z_idx`` / ``a_idx`` (owned by
``DPCModel``). Each sublayer (attention QKV+output, FFN) does ONE split via
``index_select`` and ONE merge via ``index_copy_`` over the static indices;
all per-modality matmuls run on contiguous slices in between. This keeps the
index-copy traffic low and the inner loop free of host syncs.

Two-pass KV-cache routing for training: encoder gradient flows on K/V (prefill)
and z is detached on Q (decode). The KV cache stays in the same interleaved
``[B, H, S, Hd]`` shape, so ``DPCModel``'s incremental AR sampler
(``_velocity_step``) only needs ``z_idx`` / ``a_idx``.
"""
from __future__ import annotations

import math
from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn.attention.flex_attention import BlockMask
from torch.nn.attention.flex_attention import flex_attention as _flex_attention

# flex_attention dispatched to the FLASH backend (flash-attn 4 / CUTE DSL
# kernel; requires `flash-attn-4` installed and a Hopper+ GPU), which is faster
# than the default Triton backend. DPCModel._get_block_mask builds the BlockMask
# with BLOCK_SIZE=(256, 128) to satisfy FA4's tile_m=256 / tile_n=128
# constraint; the Triton backend below accepts the same BlockMask shape.
#
# FA4 only accepts fp16 / bf16 / fp8 inputs (asserts otherwise). For fp32 we
# fall back to the default Triton-backed flex_attention. Both paths apply the
# same mathematical mask via the same BlockMask, so results are equivalent up
# to kernel-level reduction order.
_FA4_DTYPES = (torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)
_flex_attention_fa4 = torch.compile(
    partial(_flex_attention, kernel_options={"BACKEND": "FLASH"}),
    dynamic=False,
)
_flex_attention_triton = torch.compile(_flex_attention, dynamic=False)

# Process-global toggle for the FA4 (FLASH) backend. The FA4 CUTE-DSL kernel
# requires a Hopper+ GPU (sm_90); on pre-Hopper cards (e.g. RTX 6000 Ada, sm_89)
# it raises "Block sparsity requires sparse_block_size[1]=64 to match tile_n".
# Set False (via `set_use_fa4`, wired from the model config flag `use_fa4`) to
# force the Triton backend for ALL dtypes — it accepts the same BlockMask and
# runs fp16/bf16/fp32, just slower. When True, FA4 handles fp16/bf16 (it asserts
# on fp32) and Triton transparently covers fp32.
_USE_FA4 = True


def set_use_fa4(use_fa4: bool) -> None:
    """Set the process-global FA4 backend toggle. See ``_USE_FA4``.

    Deliberately NOT guarded on compute capability: fp32 callers never
    dispatch FA4 (they fall back to Triton), so ``use_fa4=True`` is legitimate
    on pre-Hopper GPUs as long as no bf16/fp16 forward runs. The failure modes
    of bf16 on such GPUs are documented in configs/trainer/default.yaml.
    """
    global _USE_FA4
    _USE_FA4 = bool(use_fa4)


def flex_attention(q, k, v, *, block_mask):
    if _USE_FA4 and q.dtype in _FA4_DTYPES:
        return _flex_attention_fa4(q, k, v, block_mask=block_mask)
    return _flex_attention_triton(q, k, v, block_mask=block_mask)


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _modulate(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return x * (1 + gamma) + beta


def _modulate_grouped(
    x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, group: int
) -> torch.Tensor:
    """AdaLN modulate with per-GROUP params: ``x`` [B, G·group, D], ``gamma``/
    ``beta`` [B, G, D].

    All z tokens of one frame share their τ, so the AdaLN projections are
    computed once per (batch, frame) and broadcast over the frame's ``group``
    tokens here. The broadcast multiply-add is elementwise — bitwise identical
    to materializing the repeated per-token params.
    """
    B, S, D = x.shape
    out = x.view(B, -1, group, D) * (1 + gamma[:, :, None]) + beta[:, :, None]
    return out.view(B, S, D)


def _gate_grouped(x: torch.Tensor, gate: torch.Tensor, group: int) -> torch.Tensor:
    """Sublayer gate with per-GROUP params (see ``_modulate_grouped``)."""
    B, S, D = x.shape
    return (x.view(B, -1, group, D) * gate[:, :, None]).view(B, S, D)


class TextCond(NamedTuple):
    """Text-tower input for one forward (``lang_cond="incontext"``):
    projected instruction tokens ``x_l`` [B, L, dim], the τ-free per-sample
    conditioning row ``t_emb_l`` [B, 1, t_emb_dim], the valid-token mask
    ``l_mask`` [B, L] and the text RoPE positions ``pos_ids_l`` [L, 2]."""

    x_l: torch.Tensor
    t_emb_l: torch.Tensor
    l_mask: torch.Tensor
    pos_ids_l: torch.Tensor


class TextInput(NamedTuple):
    """Per-layer view of ``TextCond`` (RoPE tables built once per forward)."""

    x_l: torch.Tensor
    t_emb_l: torch.Tensor
    l_mask: torch.Tensor
    rope_cos_l: torch.Tensor
    rope_sin_l: torch.Tensor


def _scatter_two(
    B: int,
    S: int,
    D: int,
    x_z: torch.Tensor,
    x_a: torch.Tensor,
    z_idx: torch.Tensor,
    a_idx: torch.Tensor,
) -> torch.Tensor:
    """Write a z slice and an a slice into a single ``[B, S, D]`` tensor.

    Used at every sublayer "merge" step. Both inputs must already share dtype;
    the output adopts that dtype. ``z_idx`` and ``a_idx`` together cover
    ``[0, S)`` exactly once, so no position is left unwritten — we use
    ``new_empty`` rather than ``new_zeros`` (saves one full-tensor write per
    merge).
    """
    if a_idx.numel() == 0:
        # Single-modality fast path: with no a positions, ``z_idx`` covers
        # [0, S) exactly once and — in every DPC layout — in ascending
        # order, so the merge is the identity. Skips two index_copy kernels
        # per merge.
        return x_z
    out = x_z.new_empty(B, S, D)
    out.index_copy_(1, z_idx, x_z)
    out.index_copy_(1, a_idx, x_a)
    return out


# --------------------------------------------------------------------------- #
# RoPE                                                                        #
# --------------------------------------------------------------------------- #


class RotaryEmbedding(nn.Module):
    """2D axial RoPE for a (frame, intra-frame-slot) sequence layout.

    Of the ``head_dim/2`` rotation pairs (half-split convention: pair =
    ``(x[i], x[i + head_dim/2])``), the first ``head_dim/4`` rotate by the
    frame-index axis and the last ``head_dim/4`` rotate by the intra-frame-slot
    axis. ``head_dim`` must be divisible by 4.
    """

    def __init__(self, head_dim: int, max_t: int, max_j: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be divisible by 4 for 2D axial RoPE"
            )
        self.head_dim = head_dim
        axis_dim = head_dim // 2  # each axis owns half the pair frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, axis_dim, 2, dtype=torch.float32) / axis_dim)
        )
        t_args = torch.outer(torch.arange(max_t, dtype=torch.float32), inv_freq)
        j_args = torch.outer(torch.arange(max_j, dtype=torch.float32), inv_freq)
        self.register_buffer("t_cos", t_args.cos(), persistent=False)
        self.register_buffer("t_sin", t_args.sin(), persistent=False)
        self.register_buffer("j_cos", j_args.cos(), persistent=False)
        self.register_buffer("j_sin", j_args.sin(), persistent=False)

    def build_cos_sin(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather per-axis tables by ``pos_ids`` and concat to [S, head_dim/2]."""
        t_pos = pos_ids[:, 0]
        j_pos = pos_ids[:, 1]
        cos = torch.cat([self.t_cos[t_pos], self.j_cos[j_pos]], dim=-1)
        sin = torch.cat([self.t_sin[t_pos], self.j_sin[j_pos]], dim=-1)
        return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Half-split RoPE on a [B, H, S, head_dim] tensor.

    ``cos`` and ``sin`` have shape ``[S, head_dim/2]``. Computed in float32 for
    numerical stability and cast back to ``x.dtype``.
    """
    orig_dtype = x.dtype
    x = x.float()
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos_b = cos.view(1, 1, *cos.shape)
    sin_b = sin.view(1, 1, *sin.shape)
    rot1 = x1 * cos_b - x2 * sin_b
    rot2 = x1 * sin_b + x2 * cos_b
    return torch.cat([rot1, rot2], dim=-1).to(orig_dtype)


# --------------------------------------------------------------------------- #
# Timestep embedding                                                          #
# --------------------------------------------------------------------------- #


class TimestepEmbedder(nn.Module):
    """Sinusoidal embedding of per-token timesteps τ ∈ [0, 1] + 2-layer MLP."""

    def __init__(self, t_emb_dim: int, freq_dim: int = 256, max_period: float = 1000.0):
        super().__init__()
        if freq_dim % 2 != 0:
            raise ValueError("freq_dim must be even")
        self.freq_dim = freq_dim
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, t_emb_dim),
            nn.SiLU(),
            nn.Linear(t_emb_dim, t_emb_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: any shape with floats in [0, 1]; returns same shape with trailing t_emb_dim.
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        )
        args = t.float().unsqueeze(-1) * freqs * self.max_period
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


# --------------------------------------------------------------------------- #
# Per-modality AdaLN-zero                                                     #
# --------------------------------------------------------------------------- #


class ModalityAdaLN(nn.Module):
    """Per-modality timestep -> six modulation params (γ/β/gate × attn, ffn).

    Two ``nn.Linear`` heads (one per modality), each producing ``6 * dim``
    features, zero-initialized so the block starts as identity (DiT-style
    AdaLN-zero). Operates on COMPACT per-modality t_emb tensors: ``t_z`` is
    per z-GROUP (one row per frame — the N z tokens of a frame share their τ,
    so projecting per token would recompute identical rows N times per layer),
    ``t_a`` is per action token (independent τ per token). The caller
    broadcasts the z params over each group via ``_modulate_grouped`` /
    ``_gate_grouped``.

    ``shared_a`` (action_expert="shared"): no ``proj_a`` exists and the a rows
    go through ``proj_z``. The caller then hands in a ``t_a`` gathered from the
    z rows (each action token takes its frame's row) — ``proj_z`` being linear,
    gather-then-project equals project-then-gather.
    """

    def __init__(self, t_emb_dim: int, dim: int, has_a: bool = True,
                 shared_a: bool = False, text: str = "none"):
        super().__init__()
        self.dim = dim
        self.shared_a = bool(shared_a)
        self.proj_z = nn.Linear(t_emb_dim, 6 * dim, bias=True)
        nn.init.zeros_(self.proj_z.weight)
        nn.init.zeros_(self.proj_z.bias)
        if has_a and not self.shared_a:
            self.proj_a = nn.Linear(t_emb_dim, 6 * dim, bias=True)
            nn.init.zeros_(self.proj_a.weight)
            nn.init.zeros_(self.proj_a.bias)
        else:
            # Single-modality (action-free), or shared: no a-side projection.
            self.proj_a = None
        # Text tower (lang_cond="incontext"): "full" = six params like z/a;
        # "kv_only" (last block — its text output feeds nothing) = only the
        # attention-side γ/β that shape the K/V the z/a tokens read. Both
        # zero-init (AdaLN-zero). "none" = no text head.
        self.text = text
        if text == "full":
            self.proj_l = nn.Linear(t_emb_dim, 6 * dim, bias=True)
        elif text == "kv_only":
            self.proj_l = nn.Linear(t_emb_dim, 2 * dim, bias=True)
        else:
            self.proj_l = None
        if self.proj_l is not None:
            nn.init.zeros_(self.proj_l.weight)
            nn.init.zeros_(self.proj_l.bias)

    def text_params(self, t_l: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Text-tower modulation params from the per-SAMPLE text conditioning
        row ``t_l`` [B, 1, t_emb_dim]: ``(gamma_attn, beta_attn)`` for
        kv_only, the full 6-tuple for full."""
        assert self.proj_l is not None
        n = 2 if self.text == "kv_only" else 6
        return self.proj_l(t_l).chunk(n, dim=-1)

    def forward(
        self, t_z: torch.Tensor, t_a: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Returns ``(params_z, params_a)``, each a 6-tuple
        ``(gamma_attn, beta_attn, gate_attn, gamma_ffn, beta_ffn, gate_ffn)``.
        """
        params_z = self.proj_z(t_z).chunk(6, dim=-1)
        if self.shared_a:
            params_a = self.proj_z(t_a).chunk(6, dim=-1)
        elif self.proj_a is None:
            # Zero-width, correctly-shaped placeholders (t_a is [B, 0, ·]).
            empty = t_a.new_zeros(*t_a.shape[:-1], self.dim)
            params_a = (empty,) * 6
        else:
            params_a = self.proj_a(t_a).chunk(6, dim=-1)
        return params_z, params_a  # type: ignore[return-value]


# --------------------------------------------------------------------------- #
# Attention sublayer                                                          #
# --------------------------------------------------------------------------- #


class MoTAttention(nn.Module):
    """Per-modality QKV/O projections + optional per-modality qk RMSNorm.

    ``shared_a``: no a-side projection/norm is constructed and the a slices go
    through the z ones. Every a branch below tests ``shared_a`` BEFORE
    ``has_a`` — the ``has_a=False`` arms are zero-width passthroughs, which is
    only correct when the a slice is genuinely empty.

    Caller responsibility (lives in ``MoTBlock``):
        - Pre-normalize + AdaLN-modulate ``x`` per-modality before calling.
        - Apply the gate inside ``forward_*`` (we receive ``gate_z``/``gate_a``).

    What this module does in one sublayer call:
        1. ONE pair of ``index_select`` (already done by the caller, passed in
           as split tensors ``h_z`` and ``h_a``).
        2. Per-modality wq/wk/wv on contiguous tensors.
        3. (Optional) per-modality qk_norm.
        4. ONE ``index_copy_`` merge of stacked QKV to interleaved.
        5. RoPE on q and k.
        6. FlexAttention (prefill / decode) or SDPA (incremental step).
        7. ONE ``index_select`` to split attention output.
        8. Per-modality wo + gate on contiguous tensors.
        9. ONE ``index_copy_`` merge back to interleaved.
    """

    def __init__(
        self, dim: int, n_heads: int, qk_norm: bool = False, has_a: bool = True,
        qk_norm_cast_back: bool = False, shared_a: bool = False,
        text: str = "none",
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        if text not in ("none", "full", "kv_only"):
            raise ValueError(f"text must be 'none', 'full' or 'kv_only', got {text!r}")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qk_norm = qk_norm
        self.text = text
        # qk_norm's nn.RMSNorm holds fp32 weights, and F.rms_norm TYPE-PROMOTES
        # a bf16 input against them, so under bf16 autocast the normed q/k come
        # out fp32, the qkv cat promotes v too, and the whole attention runs in
        # fp32; FA4 then never engages (`q.dtype not in _FA4_DTYPES`). With
        # cast_back=True the normed q/k are cast back to the compute dtype (the
        # norm math itself stays fp32), which restores bf16 attention. This
        # changes numerics, so do not mix it within one comparison. No-op under
        # mixed_precision=no (fp32→fp32).
        self.qk_norm_cast_back = bool(qk_norm_cast_back)
        # has_a=False (single-modality / action-free): no a-side modules exist;
        # the a inputs are zero-width [B, 0, dim] tensors that pass through.
        self.has_a = has_a
        # shared_a (action_expert="shared"): a tokens exist and are full-width,
        # but no a-side module does — every a branch routes to the z module.
        # Checked BEFORE has_a at every site: the zero-width passthrough is
        # only correct when the a slice is genuinely empty.
        self.shared_a = bool(shared_a)

        # Per-modality projections (z = modality 0, a = modality 1).
        self.wq_z = nn.Linear(dim, dim, bias=False)
        self.wk_z = nn.Linear(dim, dim, bias=False)
        self.wv_z = nn.Linear(dim, dim, bias=False)
        self.wo_z = nn.Linear(dim, dim, bias=False)
        if has_a and not self.shared_a:
            self.wq_a = nn.Linear(dim, dim, bias=False)
            self.wk_a = nn.Linear(dim, dim, bias=False)
            self.wv_a = nn.Linear(dim, dim, bias=False)
            self.wo_a = nn.Linear(dim, dim, bias=False)

        if qk_norm:
            # Per-modality, normalize over head_dim. ``F.rms_norm`` does the
            # math in fp32 internally, whether or not input dtype == weight
            # dtype.
            self.q_norm_z = nn.RMSNorm(self.head_dim, eps=1e-6)
            self.k_norm_z = nn.RMSNorm(self.head_dim, eps=1e-6)
            if has_a and not self.shared_a:
                self.q_norm_a = nn.RMSNorm(self.head_dim, eps=1e-6)
                self.k_norm_a = nn.RMSNorm(self.head_dim, eps=1e-6)

        # Text tower (lang_cond="incontext", modality "l"). The text tokens
        # are a PREFIX on the key axis of every z/a attention: ``wk_l``/``wv_l``
        # produce the K/V the z/a queries read. "full" blocks also run the
        # text's own self-attention (``wq_l``/``wo_l``; text attends text
        # only). The K/V-only role is the last block, whose text output feeds
        # nothing (no unused params under DDP find_unused_parameters=False).
        if text != "none":
            self.wk_l = nn.Linear(dim, dim, bias=False)
            self.wv_l = nn.Linear(dim, dim, bias=False)
            if qk_norm:
                self.k_norm_l = nn.RMSNorm(self.head_dim, eps=1e-6)
        if text == "full":
            self.wq_l = nn.Linear(dim, dim, bias=False)
            self.wo_l = nn.Linear(dim, dim, bias=False)
            if qk_norm:
                self.q_norm_l = nn.RMSNorm(self.head_dim, eps=1e-6)

    # --- text tower ------------------------------------------------------- #

    def text_kv(
        self, h_l: torch.Tensor, rope_cos_l: torch.Tensor, rope_sin_l: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """RoPE'd text K/V ``[B, H, L, Hd]`` from the modulated text hidden
        ``h_l`` [B, L, dim] — the prefix every z/a query attends to, and the
        keys of the text's own self-attention."""
        B, L, _ = h_l.shape
        H, Hd = self.n_heads, self.head_dim
        k_l, v_l = self.wk_l(h_l), self.wv_l(h_l)
        if self.qk_norm:
            k_l = self.k_norm_l(k_l.unflatten(-1, (H, Hd))).flatten(-2)
            if self.qk_norm_cast_back:
                k_l = k_l.to(v_l.dtype)
        k_l = k_l.view(B, L, H, Hd).transpose(1, 2)
        v_l = v_l.view(B, L, H, Hd).transpose(1, 2)
        k_l = apply_rope(k_l, rope_cos_l, rope_sin_l)
        return k_l, v_l

    def text_attend(
        self,
        h_l: torch.Tensor,
        k_l: torch.Tensor,
        v_l: torch.Tensor,
        l_mask: torch.Tensor,
        rope_cos_l: torch.Tensor,
        rope_sin_l: torch.Tensor,
        gate_l: torch.Tensor,
    ) -> torch.Tensor:
        """Text self-attention (bidirectional over the VALID text tokens;
        padded rows attend only themselves so no softmax row is empty) +
        ``wo_l`` + gate. ``l_mask`` [B, L] marks valid tokens; ``gate_l`` is
        the per-sample [B, 1, dim] AdaLN gate."""
        B, L, _ = h_l.shape
        H, Hd = self.n_heads, self.head_dim
        q_l = self.wq_l(h_l)
        if self.qk_norm:
            q_l = self.q_norm_l(q_l.unflatten(-1, (H, Hd))).flatten(-2)
            if self.qk_norm_cast_back:
                q_l = q_l.to(v_l.dtype)
        q_l = apply_rope(q_l.view(B, L, H, Hd).transpose(1, 2), rope_cos_l, rope_sin_l)
        eye = torch.eye(L, dtype=torch.bool, device=h_l.device)
        attn_mask = (l_mask[:, None, None, :] | eye[None, None]).expand(B, 1, L, L)
        out = F.scaled_dot_product_attention(q_l, k_l, v_l, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, L, self.dim)
        return self.wo_l(out) * gate_l

    @staticmethod
    def _with_prefix(
        k: torch.Tensor, v: torch.Tensor,
        prefix: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepend the text K/V (already RoPE'd, [B, H, L, Hd]) on the key axis."""
        if prefix is None:
            return k, v
        return torch.cat([prefix[0], k], dim=2), torch.cat([prefix[1], v], dim=2)

    # --- private helpers ------------------------------------------------- #

    def _qkv_per_modality(
        self, h_z: torch.Tensor, h_a: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project Q, K, V per modality on contiguous slices, optionally
        apply per-modality qk_norm. Returns 6 tensors of shape
        ``[B, |modality|, dim]``.
        """
        q_z, k_z, v_z = self.wq_z(h_z), self.wk_z(h_z), self.wv_z(h_z)
        if self.shared_a:
            q_a, k_a, v_a = self.wq_z(h_a), self.wk_z(h_a), self.wv_z(h_a)
        elif self.has_a:
            q_a, k_a, v_a = self.wq_a(h_a), self.wk_a(h_a), self.wv_a(h_a)
        else:
            # Zero-width passthrough: h_a is [B, 0, dim].
            q_a = k_a = v_a = h_a
        if self.qk_norm:
            H, Hd = self.n_heads, self.head_dim
            # unflatten -> [B, L, H, Hd], norm over Hd, flatten back to [B, L, dim]
            q_z = self.q_norm_z(q_z.unflatten(-1, (H, Hd))).flatten(-2)
            k_z = self.k_norm_z(k_z.unflatten(-1, (H, Hd))).flatten(-2)
            if self.qk_norm_cast_back:
                q_z = q_z.to(v_z.dtype)
                k_z = k_z.to(v_z.dtype)
            if self.has_a:
                qn_a = self.q_norm_z if self.shared_a else self.q_norm_a
                kn_a = self.k_norm_z if self.shared_a else self.k_norm_a
                q_a = qn_a(q_a.unflatten(-1, (H, Hd))).flatten(-2)
                k_a = kn_a(k_a.unflatten(-1, (H, Hd))).flatten(-2)
                if self.qk_norm_cast_back:
                    q_a = q_a.to(v_a.dtype)
                    k_a = k_a.to(v_a.dtype)
        return q_z, k_z, v_z, q_a, k_a, v_a

    def _merge_qkv(
        self,
        B: int,
        S: int,
        q_z: torch.Tensor, k_z: torch.Tensor, v_z: torch.Tensor,
        q_a: torch.Tensor, k_a: torch.Tensor, v_a: torch.Tensor,
        z_idx: torch.Tensor, a_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stack (q, k, v) along the channel axis per modality and scatter once
        to interleaved ``[B, S, dim]``. Returns three views split by chunk.
        """
        qkv_z = torch.cat([q_z, k_z, v_z], dim=-1)
        qkv_a = torch.cat([q_a, k_a, v_a], dim=-1)
        qkv = _scatter_two(B, S, 3 * self.dim, qkv_z, qkv_a, z_idx, a_idx)
        q, k, v = qkv.chunk(3, dim=-1)
        H, Hd = self.n_heads, self.head_dim
        q = q.view(B, S, H, Hd).transpose(1, 2)
        k = k.view(B, S, H, Hd).transpose(1, 2)
        v = v.view(B, S, H, Hd).transpose(1, 2)
        return q, k, v

    def _wo_merge_gate(
        self,
        B: int,
        S: int,
        attn_out_interleaved: torch.Tensor,
        gate_z: torch.Tensor,
        gate_a: torch.Tensor,
        z_idx: torch.Tensor,
        a_idx: torch.Tensor,
        z_group: int,
    ) -> torch.Tensor:
        """Split SDPA output, per-modality wo + gate, scatter back.

        ``gate_z`` is per z-group ([B, G, dim], broadcast over the ``z_group``
        tokens of each group); ``gate_a`` is per action token.
        """
        out_z = _gate_grouped(
            self.wo_z(attn_out_interleaved.index_select(1, z_idx)), gate_z, z_group
        )
        if self.shared_a:
            out_a = self.wo_z(attn_out_interleaved.index_select(1, a_idx)) * gate_a
        elif self.has_a:
            out_a = self.wo_a(attn_out_interleaved.index_select(1, a_idx)) * gate_a
        else:
            out_a = attn_out_interleaved.index_select(1, a_idx)  # zero-width
        return _scatter_two(B, S, self.dim, out_z, out_a, z_idx, a_idx)

    # --- public entry points -------------------------------------------- #

    def forward_prefill(
        self,
        h_z: torch.Tensor,
        h_a: torch.Tensor,
        z_idx: torch.Tensor,
        a_idx: torch.Tensor,
        block_mask: BlockMask,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        gate_z: torch.Tensor,
        gate_a: torch.Tensor,
        z_group: int,
        kv_prefix: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``kv_prefix`` (text tower): RoPE'd text K/V prepended on the key
        axis; the returned K/V include it, so a KV cache seeded from this
        call carries the prefix. ``block_mask`` must then be ``S × (L + S)``."""
        B = h_z.shape[0]
        S = int(z_idx.shape[0] + a_idx.shape[0])
        q_z, k_z, v_z, q_a, k_a, v_a = self._qkv_per_modality(h_z, h_a)
        q, k, v = self._merge_qkv(B, S, q_z, k_z, v_z, q_a, k_a, v_a, z_idx, a_idx)
        q = apply_rope(q, rope_cos, rope_sin)
        k = apply_rope(k, rope_cos, rope_sin)
        k, v = self._with_prefix(k, v, kv_prefix)
        out = flex_attention(q, k, v, block_mask=block_mask)
        out = out.transpose(1, 2).reshape(B, S, self.dim)
        attn_out = self._wo_merge_gate(B, S, out, gate_z, gate_a, z_idx, a_idx, z_group)
        return attn_out, k, v

    def forward_decode(
        self,
        h_z: torch.Tensor,
        h_a: torch.Tensor,
        z_idx: torch.Tensor,
        a_idx: torch.Tensor,
        block_mask: BlockMask,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        gate_z: torch.Tensor,
        gate_a: torch.Tensor,
        z_group: int,
    ) -> torch.Tensor:
        """Q-only projection; reads K/V from cache (already RoPE'd, interleaved)."""
        B = h_z.shape[0]
        S = int(z_idx.shape[0] + a_idx.shape[0])
        H, Hd = self.n_heads, self.head_dim
        # Project Q only, per modality.
        q_z = self.wq_z(h_z)
        if self.shared_a:
            q_a = self.wq_z(h_a)
        else:
            q_a = self.wq_a(h_a) if self.has_a else h_a  # zero-width passthrough
        if self.qk_norm:
            q_z = self.q_norm_z(q_z.unflatten(-1, (H, Hd))).flatten(-2)
            if self.qk_norm_cast_back:
                q_z = q_z.to(k_cache.dtype)
            if self.has_a:
                qn_a = self.q_norm_z if self.shared_a else self.q_norm_a
                q_a = qn_a(q_a.unflatten(-1, (H, Hd))).flatten(-2)
                if self.qk_norm_cast_back:
                    q_a = q_a.to(k_cache.dtype)
        q = _scatter_two(B, S, self.dim, q_z, q_a, z_idx, a_idx)
        q = q.view(B, S, H, Hd).transpose(1, 2)
        q = apply_rope(q, rope_cos, rope_sin)
        out = flex_attention(q, k_cache, v_cache, block_mask=block_mask)
        out = out.transpose(1, 2).reshape(B, S, self.dim)
        return self._wo_merge_gate(B, S, out, gate_z, gate_a, z_idx, a_idx, z_group)

    def forward_step(
        self,
        h_z: torch.Tensor,
        h_a: torch.Tensor,
        z_idx_new: torch.Tensor,
        a_idx_new: torch.Tensor,
        rope_cos_new: torch.Tensor,
        rope_sin_new: torch.Tensor,
        k_past: torch.Tensor | None,
        v_past: torch.Tensor | None,
        gate_z: torch.Tensor,
        gate_a: torch.Tensor,
        z_group: int,
        text_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Incremental step: project Q/K/V from the new block, concat with past
        K/V, attend with no mask. Within a single block's denoising loop the
        mask is fully open (block-causal trivially satisfied), so SDPA suffices.

        ``z_idx_new`` and ``a_idx_new`` are block-LOCAL indices (within
        ``[0, L_new)``). Returns ``(out_new_interleaved, k_full, v_full)``.

        ``text_valid`` [B, L] (text tower): the cache's first L entries are the
        text prefix, of which only the valid tokens may be attended — the one
        per-sample structure in an otherwise open mask.
        """
        B = h_z.shape[0]
        L_new = int(z_idx_new.shape[0] + a_idx_new.shape[0])
        q_z, k_z, v_z, q_a, k_a, v_a = self._qkv_per_modality(h_z, h_a)
        q_new, k_new, v_new = self._merge_qkv(
            B, L_new, q_z, k_z, v_z, q_a, k_a, v_a, z_idx_new, a_idx_new
        )
        q_new = apply_rope(q_new, rope_cos_new, rope_sin_new)
        k_new = apply_rope(k_new, rope_cos_new, rope_sin_new)
        k_full = k_new if k_past is None else torch.cat([k_past, k_new], dim=2)
        v_full = v_new if v_past is None else torch.cat([v_past, v_new], dim=2)
        attn_mask = None
        if text_valid is not None:
            S_k = int(k_full.shape[2])
            rest = text_valid.new_ones(B, S_k - int(text_valid.shape[1]))
            attn_mask = torch.cat([text_valid, rest], dim=1)[:, None, None, :]
        out = F.scaled_dot_product_attention(q_new, k_full, v_full, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, L_new, self.dim)
        attn_out = self._wo_merge_gate(
            B, L_new, out, gate_z, gate_a, z_idx_new, a_idx_new, z_group
        )
        return attn_out, k_full, v_full

    def forward_prefill_fused(
        self,
        h_z: torch.Tensor,
        h_a: torch.Tensor,
        n_z_kv: int,
        z_idx_q: torch.Tensor,
        a_idx_q: torch.Tensor,
        z_idx_kv: torch.Tensor,
        a_idx_kv: torch.Tensor,
        block_mask: BlockMask,
        rope_cos_q: torch.Tensor,
        rope_sin_q: torch.Tensor,
        rope_cos_kv: torch.Tensor,
        rope_sin_kv: torch.Tensor,
        gate_z: torch.Tensor,
        gate_a: torch.Tensor,
        z_group: int,
        kv_prefix: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Single-pass two-pass ("fused") attention with asymmetric Q / K-V sets.

        Queries span the full ``[G || F]`` sequence (``h_z`` = all z queries,
        first ``n_z_kv`` of which are G's z_grad; ``h_a`` = the action queries).
        Keys/values are projected **only from G** — G's z_grad (the first
        ``n_z_kv`` z rows) and the actions — so no compute is spent on K/V for
        the appended z_frozen tokens, and the attention grid is ``S' × S`` rather
        than ``S' × S'``. ``block_mask`` is the ``S' × S`` block-causal mask;
        ``rope_*_q`` index the query positions, ``rope_*_kv`` the G positions.
        Returns the attention output for all ``S'`` query rows (interleaved).
        """
        B = h_z.shape[0]
        H, Hd = self.n_heads, self.head_dim
        S_q = int(z_idx_q.shape[0] + a_idx_q.shape[0])
        S_kv = int(z_idx_kv.shape[0] + a_idx_kv.shape[0])

        # Q from every token; K/V from G only (z_grad = first n_z_kv z rows + a).
        h_z_kv = h_z[:, :n_z_kv]
        q_z = self.wq_z(h_z)
        k_z, v_z = self.wk_z(h_z_kv), self.wv_z(h_z_kv)
        if self.shared_a:
            q_a = self.wq_z(h_a)
            k_a, v_a = self.wk_z(h_a), self.wv_z(h_a)
        elif self.has_a:
            q_a = self.wq_a(h_a)
            k_a, v_a = self.wk_a(h_a), self.wv_a(h_a)
        else:
            q_a = k_a = v_a = h_a  # zero-width passthrough
        if self.qk_norm:
            q_z = self.q_norm_z(q_z.unflatten(-1, (H, Hd))).flatten(-2)
            k_z = self.k_norm_z(k_z.unflatten(-1, (H, Hd))).flatten(-2)
            if self.qk_norm_cast_back:
                q_z = q_z.to(v_z.dtype)
                k_z = k_z.to(v_z.dtype)
            if self.has_a:
                qn_a = self.q_norm_z if self.shared_a else self.q_norm_a
                kn_a = self.k_norm_z if self.shared_a else self.k_norm_a
                q_a = qn_a(q_a.unflatten(-1, (H, Hd))).flatten(-2)
                k_a = kn_a(k_a.unflatten(-1, (H, Hd))).flatten(-2)
                if self.qk_norm_cast_back:
                    q_a = q_a.to(v_a.dtype)
                    k_a = k_a.to(v_a.dtype)

        q = _scatter_two(B, S_q, self.dim, q_z, q_a, z_idx_q, a_idx_q)
        k = _scatter_two(B, S_kv, self.dim, k_z, k_a, z_idx_kv, a_idx_kv)
        v = _scatter_two(B, S_kv, self.dim, v_z, v_a, z_idx_kv, a_idx_kv)
        q = q.view(B, S_q, H, Hd).transpose(1, 2)
        k = k.view(B, S_kv, H, Hd).transpose(1, 2)
        v = v.view(B, S_kv, H, Hd).transpose(1, 2)
        q = apply_rope(q, rope_cos_q, rope_sin_q)
        k = apply_rope(k, rope_cos_kv, rope_sin_kv)
        k, v = self._with_prefix(k, v, kv_prefix)
        out = flex_attention(q, k, v, block_mask=block_mask)
        out = out.transpose(1, 2).reshape(B, S_q, self.dim)
        return self._wo_merge_gate(B, S_q, out, gate_z, gate_a, z_idx_q, a_idx_q, z_group)


# --------------------------------------------------------------------------- #
# FFN sublayer                                                                #
# --------------------------------------------------------------------------- #


class MoTFeedForward(nn.Module):
    """Per-modality SwiGLU on contiguous splits; one merge at the end.

    Receives already-split, already-norm-and-modulated tensors from the block
    and returns an interleaved ``[B, S, dim]`` output with the FFN gate
    applied (caller does the residual add). ``shared_a``: no a-side SwiGLU is
    constructed; the a slice runs through ``w1_z``/``w2_z``/``w3_z``.
    """

    def __init__(self, dim: int, hidden_dim: int, has_a: bool = True,
                 shared_a: bool = False, text: str = "none"):
        super().__init__()
        self.shared_a = bool(shared_a)
        self.w1_z = nn.Linear(dim, hidden_dim, bias=False)
        self.w2_z = nn.Linear(hidden_dim, dim, bias=False)
        self.w3_z = nn.Linear(dim, hidden_dim, bias=False)
        if has_a and not self.shared_a:
            self.w1_a = nn.Linear(dim, hidden_dim, bias=False)
            self.w2_a = nn.Linear(hidden_dim, dim, bias=False)
            self.w3_a = nn.Linear(dim, hidden_dim, bias=False)
        # Text tower FFN — "full" blocks only (the kv_only last block has no
        # text output to feed).
        if text == "full":
            self.w1_l = nn.Linear(dim, hidden_dim, bias=False)
            self.w2_l = nn.Linear(hidden_dim, dim, bias=False)
            self.w3_l = nn.Linear(dim, hidden_dim, bias=False)
        self.has_a = has_a
        self.text = text
        self.dim = dim

    def text_ffn(self, h_l: torch.Tensor, gate_l: torch.Tensor) -> torch.Tensor:
        """Text-tower SwiGLU on the modulated text hidden [B, L, dim] + gate."""
        return self.w2_l(F.silu(self.w1_l(h_l)) * self.w3_l(h_l)) * gate_l

    def forward(
        self,
        h_z: torch.Tensor,
        h_a: torch.Tensor,
        z_idx: torch.Tensor,
        a_idx: torch.Tensor,
        gate_z: torch.Tensor,
        gate_a: torch.Tensor,
        z_group: int,
    ) -> torch.Tensor:
        B = h_z.shape[0]
        S = int(z_idx.shape[0] + a_idx.shape[0])
        out_z = _gate_grouped(
            self.w2_z(F.silu(self.w1_z(h_z)) * self.w3_z(h_z)), gate_z, z_group
        )
        if self.shared_a:
            out_a = self.w2_z(F.silu(self.w1_z(h_a)) * self.w3_z(h_a)) * gate_a
        elif self.has_a:
            out_a = self.w2_a(F.silu(self.w1_a(h_a)) * self.w3_a(h_a)) * gate_a
        else:
            out_a = h_a  # zero-width passthrough
        return _scatter_two(B, S, self.dim, out_z, out_a, z_idx, a_idx)


# --------------------------------------------------------------------------- #
# Block                                                                       #
# --------------------------------------------------------------------------- #


class MoTBlock(nn.Module):
    """Pre-norm Transformer block with per-modality experts.

    Per block:
        - 1 split of ``t_emb`` for AdaLN (yields 12 modulation tensors total).
        - 1 split + 1 merge per sublayer (attention, FFN), with internal merges
          for the SDPA path inside ``MoTAttention``.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        hidden_dim: int,
        t_emb_dim: int,
        qk_norm: bool = False,
        has_a: bool = True,
        qk_norm_cast_back: bool = False,
        shared_a: bool = False,
        text: str = "none",
    ):
        super().__init__()
        self.shared_a = bool(shared_a)
        # Pre-norms (per modality, per sublayer).
        self.attn_norm_z = nn.RMSNorm(dim, eps=1e-6)
        self.ffn_norm_z = nn.RMSNorm(dim, eps=1e-6)
        if has_a and not self.shared_a:
            self.attn_norm_a = nn.RMSNorm(dim, eps=1e-6)
            self.ffn_norm_a = nn.RMSNorm(dim, eps=1e-6)
        else:
            # Single-modality (action-free) or shared: no a-side norms exist.
            self.attn_norm_a = None
            self.ffn_norm_a = None
        # Text tower ("l", lang_cond="incontext"): "full" = own attention +
        # FFN sublayers (text attends text only) and K/V for the z/a
        # queries; "kv_only" = the last block, which only shapes the K/V the
        # z/a tokens read (its text output would feed nothing).
        self.text = text
        self.attn_norm_l = nn.RMSNorm(dim, eps=1e-6) if text != "none" else None
        self.ffn_norm_l = nn.RMSNorm(dim, eps=1e-6) if text == "full" else None
        self.attn = MoTAttention(dim, n_heads, qk_norm=qk_norm, has_a=has_a,
                                 qk_norm_cast_back=qk_norm_cast_back,
                                 shared_a=self.shared_a, text=text)
        self.ffn = MoTFeedForward(dim, hidden_dim, has_a=has_a,
                                  shared_a=self.shared_a, text=text)
        self.adaln = ModalityAdaLN(t_emb_dim, dim, has_a=has_a,
                                   shared_a=self.shared_a, text=text)

    # --- text tower ---

    def text_sublayers(
        self,
        x_l: torch.Tensor,
        t_emb_l: torch.Tensor,
        l_mask: torch.Tensor,
        rope_cos_l: torch.Tensor,
        rope_sin_l: torch.Tensor,
    ) -> tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
        """Run this block's text tower on ``x_l`` [B, L, dim].

        Returns ``(x_l_next, (k_l, v_l))``: the text residual after the
        text attention + FFN sublayers (None for the kv_only last block) and
        the RoPE'd text K/V prefix the z/a attention of THIS block reads.
        ``t_emb_l`` [B, 1, t_emb_dim] is the per-sample text conditioning row
        (τ-free: the prefix must be cacheable across the denoising loop);
        its AdaLN params are broadcast over the L tokens (group = L).
        """
        assert self.attn_norm_l is not None
        L = int(x_l.shape[1])
        params = self.adaln.text_params(t_emb_l)
        g_a, b_a = params[0], params[1]
        h_l = _modulate_grouped(self.attn_norm_l(x_l), g_a, b_a, L)
        k_l, v_l = self.attn.text_kv(h_l, rope_cos_l, rope_sin_l)
        if self.text == "kv_only":
            return None, (k_l, v_l)
        gate_a, g_f, b_f, gate_f = params[2], params[3], params[4], params[5]
        x_l = x_l + self.attn.text_attend(
            h_l, k_l, v_l, l_mask, rope_cos_l, rope_sin_l, gate_a
        )
        assert self.ffn_norm_l is not None
        h_l = _modulate_grouped(self.ffn_norm_l(x_l), g_f, b_f, L)
        x_l = x_l + self.ffn.text_ffn(h_l, gate_f)
        return x_l, (k_l, v_l)

    # --- shared utility ---

    def _adaln_params(
        self, t_emb_z: torch.Tensor, t_emb_a: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Project compact t_emb (per z-group / per a-token) to modulation
        params. The z params come out per GROUP and are broadcast over each
        group's tokens at the modulate/gate sites."""
        return self.adaln(t_emb_z, t_emb_a)

    def _attn_pre(
        self,
        x: torch.Tensor,
        z_idx: torch.Tensor,
        a_idx: torch.Tensor,
        gamma_z: torch.Tensor, beta_z: torch.Tensor,
        gamma_a: torch.Tensor, beta_a: torch.Tensor,
        z_group: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_z = x.index_select(1, z_idx)
        x_a = x.index_select(1, a_idx)
        h_z = _modulate_grouped(self.attn_norm_z(x_z), gamma_z, beta_z, z_group)
        if self.shared_a:
            h_a = _modulate(self.attn_norm_z(x_a), gamma_a, beta_a)
        elif self.attn_norm_a is None:
            h_a = x_a  # zero-width passthrough
        else:
            h_a = _modulate(self.attn_norm_a(x_a), gamma_a, beta_a)
        return h_z, h_a

    def _ffn_pre(
        self,
        x: torch.Tensor,
        z_idx: torch.Tensor,
        a_idx: torch.Tensor,
        gamma_z: torch.Tensor, beta_z: torch.Tensor,
        gamma_a: torch.Tensor, beta_a: torch.Tensor,
        z_group: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_z = x.index_select(1, z_idx)
        x_a = x.index_select(1, a_idx)
        h_z = _modulate_grouped(self.ffn_norm_z(x_z), gamma_z, beta_z, z_group)
        if self.shared_a:
            h_a = _modulate(self.ffn_norm_z(x_a), gamma_a, beta_a)
        elif self.ffn_norm_a is None:
            h_a = x_a  # zero-width passthrough
        else:
            h_a = _modulate(self.ffn_norm_a(x_a), gamma_a, beta_a)
        return h_z, h_a

    # --- forward variants ---

    def forward_prefill(
        self,
        x: torch.Tensor,
        z_idx: torch.Tensor,
        a_idx: torch.Tensor,
        block_mask: BlockMask,
        t_emb_z: torch.Tensor,
        t_emb_a: torch.Tensor,
        z_group: int,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        text: TextInput | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Returns ``(x, k, v, x_l_next)``. With ``text`` the text tower runs
        first, its K/V are prepended on the key axis (and thus land in the
        returned K/V), and ``x_l_next`` is the text residual for the next
        block (None without text / for the kv_only last block)."""
        (g_a_z, b_a_z, gate_a_z, g_f_z, b_f_z, gate_f_z), \
        (g_a_a, b_a_a, gate_a_a, g_f_a, b_f_a, gate_f_a) = self._adaln_params(t_emb_z, t_emb_a)

        x_l_next, kv_prefix = None, None
        if text is not None:
            x_l_next, kv_prefix = self.text_sublayers(
                text.x_l, text.t_emb_l, text.l_mask, text.rope_cos_l, text.rope_sin_l
            )

        h_z, h_a = self._attn_pre(x, z_idx, a_idx, g_a_z, b_a_z, g_a_a, b_a_a, z_group)
        attn_out, k, v = self.attn.forward_prefill(
            h_z, h_a, z_idx, a_idx, block_mask, rope_cos, rope_sin,
            gate_a_z, gate_a_a, z_group, kv_prefix=kv_prefix,
        )
        x = x + attn_out

        h_z, h_a = self._ffn_pre(x, z_idx, a_idx, g_f_z, b_f_z, g_f_a, b_f_a, z_group)
        x = x + self.ffn(h_z, h_a, z_idx, a_idx, gate_f_z, gate_f_a, z_group)
        return x, k, v, x_l_next

    def forward_decode(
        self,
        x: torch.Tensor,
        z_idx: torch.Tensor,
        a_idx: torch.Tensor,
        block_mask: BlockMask,
        t_emb_z: torch.Tensor,
        t_emb_a: torch.Tensor,
        z_group: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        (g_a_z, b_a_z, gate_a_z, g_f_z, b_f_z, gate_f_z), \
        (g_a_a, b_a_a, gate_a_a, g_f_a, b_f_a, gate_f_a) = self._adaln_params(t_emb_z, t_emb_a)

        h_z, h_a = self._attn_pre(x, z_idx, a_idx, g_a_z, b_a_z, g_a_a, b_a_a, z_group)
        attn_out = self.attn.forward_decode(
            h_z, h_a, z_idx, a_idx, block_mask, rope_cos, rope_sin,
            k_cache, v_cache, gate_a_z, gate_a_a, z_group,
        )
        x = x + attn_out

        h_z, h_a = self._ffn_pre(x, z_idx, a_idx, g_f_z, b_f_z, g_f_a, b_f_a, z_group)
        x = x + self.ffn(h_z, h_a, z_idx, a_idx, gate_f_z, gate_f_a, z_group)
        return x

    def forward_step(
        self,
        x_new: torch.Tensor,
        z_idx_new: torch.Tensor,
        a_idx_new: torch.Tensor,
        t_emb_z_new: torch.Tensor,
        t_emb_a_new: torch.Tensor,
        z_group: int,
        rope_cos_new: torch.Tensor,
        rope_sin_new: torch.Tensor,
        k_past: torch.Tensor | None,
        v_past: torch.Tensor | None,
        text_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (g_a_z, b_a_z, gate_a_z, g_f_z, b_f_z, gate_f_z), \
        (g_a_a, b_a_a, gate_a_a, g_f_a, b_f_a, gate_f_a) = self._adaln_params(t_emb_z_new, t_emb_a_new)

        h_z, h_a = self._attn_pre(
            x_new, z_idx_new, a_idx_new, g_a_z, b_a_z, g_a_a, b_a_a, z_group
        )
        attn_out, k_full, v_full = self.attn.forward_step(
            h_z, h_a, z_idx_new, a_idx_new, rope_cos_new, rope_sin_new,
            k_past, v_past, gate_a_z, gate_a_a, z_group, text_valid=text_valid,
        )
        x = x_new + attn_out

        h_z, h_a = self._ffn_pre(
            x, z_idx_new, a_idx_new, g_f_z, b_f_z, g_f_a, b_f_a, z_group
        )
        x = x + self.ffn(h_z, h_a, z_idx_new, a_idx_new, gate_f_z, gate_f_a, z_group)
        return x, k_full, v_full

    def forward_prefill_fused(
        self,
        x: torch.Tensor,
        n_z_kv: int,
        z_idx_q: torch.Tensor,
        a_idx_q: torch.Tensor,
        z_idx_kv: torch.Tensor,
        a_idx_kv: torch.Tensor,
        block_mask: BlockMask,
        t_emb_z: torch.Tensor,
        t_emb_a: torch.Tensor,
        z_group: int,
        rope_cos_q: torch.Tensor,
        rope_sin_q: torch.Tensor,
        rope_cos_kv: torch.Tensor,
        rope_sin_kv: torch.Tensor,
        text: TextInput | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fused single-pass two-pass block over the ``[G || F]`` sequence.

        The residual stream is the full ``S'`` sequence (G's z_grad + a, then F's
        z_frozen). AdaLN / norms run over all ``S'`` tokens via ``z_idx_q`` /
        ``a_idx_q``; K/V are projected only from G inside the attention (the first
        ``n_z_kv`` z rows + the actions). All per-modality params are shared with
        the kv_cache path, so G reproduces the prefill stream and F the decode
        stream exactly. Returns ``(x, x_l_next)`` (text tower as in
        ``forward_prefill``; the text K/V prefix sits before G on the key axis).
        """
        (g_a_z, b_a_z, gate_a_z, g_f_z, b_f_z, gate_f_z), \
        (g_a_a, b_a_a, gate_a_a, g_f_a, b_f_a, gate_f_a) = self._adaln_params(t_emb_z, t_emb_a)

        x_l_next, kv_prefix = None, None
        if text is not None:
            x_l_next, kv_prefix = self.text_sublayers(
                text.x_l, text.t_emb_l, text.l_mask, text.rope_cos_l, text.rope_sin_l
            )

        h_z, h_a = self._attn_pre(
            x, z_idx_q, a_idx_q, g_a_z, b_a_z, g_a_a, b_a_a, z_group
        )
        attn_out = self.attn.forward_prefill_fused(
            h_z, h_a, n_z_kv, z_idx_q, a_idx_q, z_idx_kv, a_idx_kv, block_mask,
            rope_cos_q, rope_sin_q, rope_cos_kv, rope_sin_kv,
            gate_a_z, gate_a_a, z_group, kv_prefix=kv_prefix,
        )
        x = x + attn_out

        h_z, h_a = self._ffn_pre(
            x, z_idx_q, a_idx_q, g_f_z, b_f_z, g_f_a, b_f_a, z_group
        )
        x = x + self.ffn(h_z, h_a, z_idx_q, a_idx_q, gate_f_z, gate_f_a, z_group)
        return x, x_l_next


# --------------------------------------------------------------------------- #
# Stack                                                                       #
# --------------------------------------------------------------------------- #


class MixtureOfTransformers(nn.Module):
    """Stack of MoT blocks with two-pass (prefill / decode) forward.

    The block-causal mask is supplied by the caller (a DPC-side helper that
    knows the (z, a) block layout). 2D axial RoPE is owned by this module and
    keyed on ``pos_ids`` passed into ``forward_two_pass``; cos/sin tables are
    built once per call and shared across all layers.

    ``action_expert="shared"`` drops the whole a-expert set and routes the a
    slices through the z modules; the caller must then hand ``t_emb_a`` rows
    gathered from ``t_emb_z`` (see ``DPCModel._t_emb_a``) rather than a τ_a
    embedding.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        hidden_dim: int,
        n_layers: int,
        n_modalities: int,
        t_emb_dim: int,
        max_t: int,
        max_j: int,
        qk_norm: bool = False,
        rope_base: float = 10000.0,
        qk_norm_cast_back: bool = False,
        action_expert: str = "separate",
        text: bool = False,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        if n_modalities not in (1, 2):
            raise ValueError(
                f"n_modalities must be 1 (z only — the single-tower action-free "
                f"variant) or 2 (z, a); got {n_modalities}"
            )
        if action_expert not in ("separate", "shared"):
            raise ValueError(
                f"action_expert must be 'separate' or 'shared', got "
                f"{action_expert!r}"
            )
        if action_expert == "shared" and n_modalities == 1:
            raise ValueError(
                "action_expert='shared' requires n_modalities=2 — there are no "
                "action tokens to route in the single-tower stack"
            )
        self.n_modalities = n_modalities
        # text=True (lang_cond="incontext"): a third per-modality tower for
        # the instruction tokens, fed as a PREFIX on every layer's key axis.
        # Text attends text only (bidirectional over the valid tokens), z/a
        # attend text + their block-causal scope — so the text K/V are
        # τ-free and cacheable (``text_prefix`` seeds the AR KV cache). The
        # last block is K/V-only (its text output would feed nothing).
        self.text = bool(text)
        self.action_expert = str(action_expert)
        # n_modalities=1: a plain single-tower transformer. No a-side modules
        # exist anywhere in the stack (attention/FFN/AdaLN/norm twins are
        # skipped); a_idx must be empty and the a inputs zero-width.
        has_a = n_modalities == 2
        # shared: the a tokens keep their slices (layout/mask/RoPE unchanged)
        # but every a-branch routes to the z modules; no a-side module is
        # constructed, and none is aliased (safetensors refuses shared
        # storages, which would kill the first accelerator.save_state).
        self.shared_a = has_a and self.action_expert == "shared"
        shared_a = self.shared_a
        self.dim = dim
        self.head_dim = dim // n_heads
        # Per-layer activation checkpointing for the training forwards
        # (single_pass / fused; NOT forward_two_pass — the kv_cache reference
        # impl needs its prefill K/V across the decode pass, and DPCModel
        # rejects the combination at init). Off by default; DPCModel wires it
        # from the ``grad_checkpointing`` model config flag. The blocks
        # contain no RNG ops (no dropout), so recompute is exact in eager;
        # under whole-model torch.compile parity holds up to kernel-reduction
        # order.
        self.grad_checkpointing = False

        def _text_role(i: int) -> str:
            if not self.text:
                return "none"
            return "kv_only" if i == n_layers - 1 else "full"

        self.layers = nn.ModuleList(
            [MoTBlock(dim, n_heads, hidden_dim, t_emb_dim, qk_norm=qk_norm,
                      has_a=has_a, qk_norm_cast_back=qk_norm_cast_back,
                      shared_a=shared_a, text=_text_role(i))
             for i in range(n_layers)]
        )
        # Final per-modality RMSNorm.
        self.final_norm_z = nn.RMSNorm(dim, eps=1e-6)
        self.final_norm_a = (
            nn.RMSNorm(dim, eps=1e-6) if (has_a and not shared_a) else None
        )
        self.rope = RotaryEmbedding(self.head_dim, max_t=max_t, max_j=max_j, base=rope_base)

    def _final_norm(
        self, x: torch.Tensor, z_idx: torch.Tensor, a_idx: torch.Tensor
    ) -> torch.Tensor:
        B, S, D = x.shape
        x_z = x.index_select(1, z_idx)
        x_a = x.index_select(1, a_idx)
        if self.shared_a:
            out_a = self.final_norm_z(x_a)
        elif self.final_norm_a is None:
            out_a = x_a  # zero-width passthrough
        else:
            out_a = self.final_norm_a(x_a)
        return _scatter_two(B, S, D, self.final_norm_z(x_z), out_a, z_idx, a_idx)

    # --- text tower plumbing ---------------------------------------------- #

    def _text_input(self, text: TextCond | None) -> TextInput | None:
        if text is None:
            return None
        if not self.text:
            raise ValueError("text conditioning given to a MoT built without text=True")
        cos_l, sin_l = self.rope.build_cos_sin(text.pos_ids_l)
        return TextInput(text.x_l, text.t_emb_l, text.l_mask, cos_l, sin_l)

    @staticmethod
    def _advance_text(ti: TextInput | None, x_l_next: torch.Tensor | None) -> TextInput | None:
        """Next layer's text input: same conditioning/mask/RoPE, new residual."""
        if ti is None or x_l_next is None:
            return None
        return ti._replace(x_l=x_l_next)

    def text_prefix(self, text: TextCond) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Run ONLY the text tower through the stack and return its per-layer
        RoPE'd K/V ``[B, H, L, Hd]`` — the seed of the AR KV cache
        (``DPCModel.sample``): every later block step attends the prefix as
        cached past, with ``text_valid`` masking the padded entries."""
        ti = self._text_input(text)
        assert ti is not None
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            x_l_next, kv = layer.text_sublayers(
                ti.x_l, ti.t_emb_l, ti.l_mask, ti.rope_cos_l, ti.rope_sin_l
            )
            out.append(kv)
            ti = self._advance_text(ti, x_l_next) or ti
        return out

    def forward_single_pass(
        self,
        x: torch.Tensor,
        z_idx: torch.Tensor,
        a_idx: torch.Tensor,
        block_mask: BlockMask,
        t_emb_z: torch.Tensor,
        t_emb_a: torch.Tensor,
        z_group: int,
        pos_ids: torch.Tensor,
        text: TextCond | None = None,
    ) -> torch.Tensor:
        """Single-pass forward — chains ``forward_prefill`` per layer, drops the
        KV cache. Used at inference / sampling time when the encoder-detached
        q-stream is not needed.
        """
        rope_cos, rope_sin = self.rope.build_cos_sin(pos_ids)
        ti = self._text_input(text)
        h = x
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled()
        for layer in self.layers:
            if use_ckpt:
                if ti is None:
                    h = torch.utils.checkpoint.checkpoint(
                        lambda h_, _layer=layer: _layer.forward_prefill(
                            h_, z_idx, a_idx, block_mask, t_emb_z, t_emb_a,
                            z_group, rope_cos, rope_sin,
                        )[0],
                        h,
                        use_reentrant=False,
                    )
                else:
                    def _ckpt_prefill(h_, xl_, _layer=layer, _ti=ti):
                        r = _layer.forward_prefill(
                            h_, z_idx, a_idx, block_mask, t_emb_z, t_emb_a,
                            z_group, rope_cos, rope_sin, text=_ti._replace(x_l=xl_),
                        )
                        return r[0], r[3]

                    h, x_l_next = torch.utils.checkpoint.checkpoint(
                        _ckpt_prefill, h, ti.x_l, use_reentrant=False,
                    )
                    ti = self._advance_text(ti, x_l_next) or ti
            else:
                h, _, _, x_l_next = layer.forward_prefill(
                    h, z_idx, a_idx, block_mask, t_emb_z, t_emb_a,
                    z_group, rope_cos, rope_sin, text=ti,
                )
                ti = self._advance_text(ti, x_l_next) or ti
        return self._final_norm(h, z_idx, a_idx)

    def forward_two_pass(
        self,
        x_kv: torch.Tensor,
        x_q: torch.Tensor,
        z_idx: torch.Tensor,
        a_idx: torch.Tensor,
        block_mask: BlockMask,
        t_emb_z: torch.Tensor,
        t_emb_a: torch.Tensor,
        z_group: int,
        pos_ids: torch.Tensor,
        text: TextCond | None = None,
    ) -> torch.Tensor:
        """Two-pass forward.

        - ``x_kv``: input where K, V at every layer are computed (encoder grad path).
        - ``x_q``: input where Q at every layer is computed (encoder-detached path
          for z; live for a). The output of the decode pass is what flows into
          the loss.
        The text tower runs in the prefill pass only; its K/V ride the cache
        into the decode pass (``block_mask`` is ``S × (L + S)`` with text).
        """
        rope_cos, rope_sin = self.rope.build_cos_sin(pos_ids)
        ti = self._text_input(text)

        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        h_kv = x_kv
        for layer in self.layers:
            h_kv, k, v, x_l_next = layer.forward_prefill(
                h_kv, z_idx, a_idx, block_mask, t_emb_z, t_emb_a,
                z_group, rope_cos, rope_sin, text=ti,
            )
            ti = self._advance_text(ti, x_l_next) or ti
            kv_cache.append((k, v))

        h_q = x_q
        for layer, (k, v) in zip(self.layers, kv_cache, strict=True):
            h_q = layer.forward_decode(
                h_q, z_idx, a_idx, block_mask, t_emb_z, t_emb_a, z_group,
                k, v, rope_cos, rope_sin,
            )

        return self._final_norm(h_q, z_idx, a_idx)

    def forward_two_pass_fused(
        self,
        x: torch.Tensor,
        n_z_kv: int,
        z_idx_q: torch.Tensor,
        a_idx_q: torch.Tensor,
        z_idx_kv: torch.Tensor,
        a_idx_kv: torch.Tensor,
        block_mask: BlockMask,
        t_emb_z: torch.Tensor,
        t_emb_a: torch.Tensor,
        z_group: int,
        pos_ids_q: torch.Tensor,
        pos_ids_kv: torch.Tensor,
        text: TextCond | None = None,
    ) -> torch.Tensor:
        """Single-forward equivalent of ``forward_two_pass``.

        ``x`` is the ``[G || F]`` sequence (G = original (z_grad, a); F = appended
        z_frozen). Each layer keeps the full ``S'`` residual stream but projects
        K/V only from G (asymmetric ``S' × S`` attention), so G reproduces the
        prefill stream and F the detached-z decode stream in one pass — no KV
        cache, one attention call per layer. Returns the full ``S'`` output;
        the caller slices F for z and G's actions for a. With ``text`` the
        key axis is ``L + S`` (text prefix before G).
        """
        rope_cos_q, rope_sin_q = self.rope.build_cos_sin(pos_ids_q)
        rope_cos_kv, rope_sin_kv = self.rope.build_cos_sin(pos_ids_kv)
        ti = self._text_input(text)
        h = x
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled()
        for layer in self.layers:
            if use_ckpt:
                if ti is None:
                    h = torch.utils.checkpoint.checkpoint(
                        lambda h_, _layer=layer: _layer.forward_prefill_fused(
                            h_, n_z_kv, z_idx_q, a_idx_q, z_idx_kv, a_idx_kv,
                            block_mask, t_emb_z, t_emb_a, z_group,
                            rope_cos_q, rope_sin_q, rope_cos_kv, rope_sin_kv,
                        )[0],
                        h,
                        use_reentrant=False,
                    )
                else:
                    def _ckpt_fused(h_, xl_, _layer=layer, _ti=ti):
                        return _layer.forward_prefill_fused(
                            h_, n_z_kv, z_idx_q, a_idx_q, z_idx_kv, a_idx_kv,
                            block_mask, t_emb_z, t_emb_a, z_group,
                            rope_cos_q, rope_sin_q, rope_cos_kv, rope_sin_kv,
                            text=_ti._replace(x_l=xl_),
                        )

                    h, x_l_next = torch.utils.checkpoint.checkpoint(
                        _ckpt_fused, h, ti.x_l, use_reentrant=False,
                    )
                    ti = self._advance_text(ti, x_l_next) or ti
            else:
                h, x_l_next = layer.forward_prefill_fused(
                    h, n_z_kv, z_idx_q, a_idx_q, z_idx_kv, a_idx_kv, block_mask,
                    t_emb_z, t_emb_a, z_group,
                    rope_cos_q, rope_sin_q, rope_cos_kv, rope_sin_kv, text=ti,
                )
                ti = self._advance_text(ti, x_l_next) or ti
        return self._final_norm(h, z_idx_q, a_idx_q)

    def forward_step(
        self,
        x_new: torch.Tensor,
        z_idx_new: torch.Tensor,
        a_idx_new: torch.Tensor,
        t_emb_z_new: torch.Tensor,
        t_emb_a_new: torch.Tensor,
        z_group: int,
        pos_ids_new: torch.Tensor,
        kv_cache_past: list[tuple[torch.Tensor, torch.Tensor]] | None,
        text_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Incremental block step for KV-cached AR sampling.

        Runs the layer stack on ``x_new`` only (``[B, L_new, dim]``); each
        layer attends Q from the new tokens to the concatenation of cached
        past K/V and freshly-projected K/V for ``x_new``. Returns the L_new
        residual and the new full per-layer cache. ``text_valid`` [B, L]:
        the cache starts with the text prefix (``text_prefix``); only its
        valid entries may be attended.
        """
        rope_cos_new, rope_sin_new = self.rope.build_cos_sin(pos_ids_new)
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        h = x_new
        for layer_idx, layer in enumerate(self.layers):
            if kv_cache_past is None:
                k_past, v_past = None, None
            else:
                k_past, v_past = kv_cache_past[layer_idx]
            h, k_full, v_full = layer.forward_step(
                h, z_idx_new, a_idx_new, t_emb_z_new, t_emb_a_new, z_group,
                rope_cos_new, rope_sin_new, k_past, v_past, text_valid=text_valid,
            )
            new_kv.append((k_full, v_full))
        return self._final_norm(h, z_idx_new, a_idx_new), new_kv
