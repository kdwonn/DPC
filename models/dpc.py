"""DPC: Denoising Predictive Coding.

``DPCModel`` trains a video latent encoder together with a block-causal
denoiser. The flow-matching convention is ``z_noisy = (1 − τ)·z + τ·ε``, so
τ = 0 is clean and τ = 1 is pure noise. It holds the interleaved (z, a)
sequence layout, the timestep draws, the transition model and all losses.

The paper method is ``two_pass_impl="replica"`` with
``context_mode="teacher_forcing"`` (set by the configs of this release; the
constructor defaults differ). One masked forward runs over two copies of the
clip, ``[G || R]``:

- G, the clean context stream: clean latents and actions at τ = 0. G blocks
  attend to G blocks up to and including their own.
- R, the noisy stream: each block is denoised against the G blocks strictly
  before it plus its own R block. It never reads its own clean copy.

Context-only gradient (``two_pass_training=True``): the z input of R, the
x-to-velocity conversion and the regression target are detached, so the z loss
reaches the encoder only through the earlier clean blocks in G.

Optional parts:

- Slow target encoder (``set_target_encoder``): an EMA copy ξ of the encoder
  gives the latents of R and the targets, while G keeps the online encoder.
- Wide head (``z_head_type``): a wide, shallow denoising head that reads the
  raw noisy latents next to the transition output.
- Skip head (``skip_head``): an auxiliary denoising head that predicts a
  latent several frames ahead of an anchor frame.

``two_pass_impl="kv_cache"`` and ``"fused"`` are two other realizations of a
two-pass split. They let the noisy stream read its own-frame context row and
are not the paper method (``scripts/verify_fused_two_pass.py`` compares them).

``forward`` takes the batch dict of the loaders in ``data/``. Unused keys are
accepted through ``**_``, so the trainer can call ``model(**batch)``.

The class body is split over mixin modules. This file keeps ``__init__``,
``grad_checkpointing``, the encoder attachments and ``forward``. The (z, a)
layout and block masks are in ``models/dpc_layout.py``, language conditioning
in ``models/dpc_lang.py``, the velocity forwards in ``models/dpc_velocity.py``,
the skip head and task hooks in ``models/dpc_aux_losses.py`` and the KV-cached
sampler in ``models/dpc_sampling.py``. Every method is called on ``self``.
"""
from __future__ import annotations

import logging
import operator
import random
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from models.augment import apply_color_jitter, color_jitter_factors, color_jitter_frames, crop_resize_frames
from models.encoder import DPCEncoder
from models.dpc_aux_losses import _DPCAuxLossesMixin, compose_body_frame_actions
from models.dpc_lang import _DPCLangMixin
from models.dpc_layout import _DPCLayoutMixin
from models.dpc_sampling import _DPCSamplingMixin
from models.dpc_velocity import _DPCVelocityMixin
from models.mot import MixtureOfTransformers, TimestepEmbedder, set_use_fa4
from models.regularizers import SIGReg, VICReg, gram_anchor_loss
from utils.image_fit import patch_grid_hw

__all__ = ["DPCModel", "TRANSITION_SIZE_PRESETS", "compose_body_frame_actions"]

logger = logging.getLogger("dpc.models.dpc")


# Per-modality transition-model size presets matching the DiT-X conventions
# (which themselves mirror ViT-X sizes). Each per-modality expert at every layer
# carries the parameter count of a ViT/DiT of the named size.
TRANSITION_SIZE_PRESETS: dict[str, dict[str, int]] = {
    "b":  {"dim": 768,  "n_heads": 12, "n_layers": 12, "ffn_mult": 4},
    "l":  {"dim": 1024, "n_heads": 16, "n_layers": 24, "ffn_mult": 4},
    "xl": {"dim": 1152, "n_heads": 16, "n_layers": 28, "ffn_mult": 4},
    # The exact Wan2.2-TI2V-5B state tower (transition_type="wan"; ffn 14336 is
    # set through wan_ffn_dim — 14336 / 3072 is not an integer multiple).
    "wan5b": {"dim": 3072, "n_heads": 24, "n_layers": 30, "ffn_mult": 4},
}


class _IdentityPatchifyLinear(nn.Module):
    """Per-camera k×k patchify (pixel-unshuffle) followed by a Linear.

    Input layout follows ``DPCEncoder``'s identity output: tokens are concatenated
    across cameras along the patch axis (cam0 patches, then cam1, …), and each
    camera's patches are row-major over an ``H × H`` grid. We group each k×k block
    into a single token by stacking its ``k²`` features along the channel axis,
    then project with a Linear. Mathematically equivalent in capacity to a k×k
    stride-k Conv2d (same param count), just spelled out as reshape + matmul.

    Shapes (any leading batch dims are preserved):
        in  : ``[..., n_cam * H * H, in_dim]``
        out : ``[..., n_cam * (H/k) * (H/k), out_dim]``
    """

    def __init__(self, in_dim: int, out_dim: int, kernel: int, n_cameras: int, patches_per_side: int):
        super().__init__()
        if patches_per_side % kernel != 0:
            raise ValueError(
                f"patches_per_side ({patches_per_side}) must be divisible by kernel ({kernel})"
            )
        self.n_cameras = int(n_cameras)
        self.H = int(patches_per_side)
        self.k = int(kernel)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.proj = nn.Linear(in_dim * kernel * kernel, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        leading = x.shape[:-2]
        N_raw, D = x.shape[-2], x.shape[-1]
        H, k = self.H, self.k
        Hk = H // k
        expected = self.n_cameras * H * H
        if N_raw != expected or D != self.in_dim:
            raise ValueError(
                f"expected last dims (n_cam*H*H={expected}, in_dim={self.in_dim}), got ({N_raw}, {D})"
            )
        # Patchify: split each spatial axis into (Hk, k), then move the two k axes
        # next to D and flatten so each output token sees its k×k block.
        x = x.reshape(*leading, self.n_cameras, Hk, k, Hk, k, D)
        n_lead = len(leading)
        # cam, Hk_row, Hk_col, k_row, k_col, D
        perm = (*range(n_lead), n_lead, n_lead + 1, n_lead + 3, n_lead + 2, n_lead + 4, n_lead + 5)
        x = x.permute(*perm).contiguous()
        x = x.reshape(*leading, self.n_cameras * Hk * Hk, k * k * D)
        return self.proj(x)


class _IdentityLinearUnpatchify(nn.Module):
    """Inverse of :class:`_IdentityPatchifyLinear`: Linear then k×k unpatchify.

    Projects each low-res token to ``out_dim * k²`` features, then pixel-shuffles
    those features back into a k×k block in raw token space. Same param count and
    expressive power as a k×k stride-k ConvTranspose2d.
    """

    def __init__(self, in_dim: int, out_dim: int, kernel: int, n_cameras: int, patches_per_side: int):
        super().__init__()
        if patches_per_side % kernel != 0:
            raise ValueError(
                f"patches_per_side ({patches_per_side}) must be divisible by kernel ({kernel})"
            )
        self.n_cameras = int(n_cameras)
        self.H = int(patches_per_side)
        self.k = int(kernel)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.proj = nn.Linear(in_dim, out_dim * kernel * kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        leading = x.shape[:-2]
        N_lo, D = x.shape[-2], x.shape[-1]
        H, k = self.H, self.k
        Hk = H // k
        expected = self.n_cameras * Hk * Hk
        if N_lo != expected or D != self.in_dim:
            raise ValueError(
                f"expected last dims (n_cam*(H/k)^2={expected}, in_dim={self.in_dim}), got ({N_lo}, {D})"
            )
        x = self.proj(x)  # [..., n_cam*Hk*Hk, out_dim*k*k]
        # Unpatchify: split the k*k features into (k, k), interleave with (Hk, Hk).
        x = x.reshape(*leading, self.n_cameras, Hk, Hk, k, k, self.out_dim)
        n_lead = len(leading)
        # cam, Hk_row, k_row, Hk_col, k_col, out_dim
        perm = (*range(n_lead), n_lead, n_lead + 1, n_lead + 3, n_lead + 2, n_lead + 4, n_lead + 5)
        x = x.permute(*perm).contiguous()
        return x.reshape(*leading, self.n_cameras * H * H, self.out_dim)


def masked_action_loss(pred: torch.Tensor, tgt: torch.Tensor, m: torch.Tensor | None,
                       norm: str = "element") -> torch.Tensor:
    """loss_a reduction (``model.action_loss_norm``).

    ``m`` None → ``F.mse_loss``. ``"element"``: one pooled mean over every
    supervised (mask=True) cell of the batch. ``"sample"``: each sample's mean
    over its own supervised cells, then the mean over the samples that have
    any (OpenWAM's per-sample normalisation), so a sample's weight does not
    grow with its number of live dims.
    """
    if m is None:
        return F.mse_loss(pred, tgt)
    mf = m.to(pred.dtype)
    if norm == "element":
        return ((pred - tgt).pow(2) * mf).sum() / mf.sum().clamp_min(1.0)
    if norm != "sample":
        raise ValueError(f"action_loss_norm must be element|sample, got {norm!r}")
    dims = tuple(range(1, mf.dim()))
    num = ((pred - tgt).pow(2) * mf).sum(dim=dims)
    den = mf.sum(dim=dims)
    has = (den > 0).to(pred.dtype)
    return (num / den.clamp_min(1.0) * has).sum() / has.sum().clamp_min(1.0)


class DPCModel(_DPCLayoutMixin, _DPCLangMixin, _DPCVelocityMixin, _DPCAuxLossesMixin, _DPCSamplingMixin, nn.Module):
    """Denoising Predictive Coding over (z_{0:T}, a_{0:T-1}); see the module docstring."""

    def __init__(
        self,
        encoder: DPCEncoder,
        num_frames: int = 10,
        # action_dim=0 (with action_chunk_size=0 and lambda_a=0) = action-free
        # video-only world modeling. The layout has no action tokens,
        # forward()/sample() accept action=None, loss_a is not computed, and
        # sample() supports mode='world_model' only. The transition is built
        # single-tower (n_modalities=1) without a-expert weights, a_in or
        # a_head. Action tensors become zero-width ([B, T-1, 0, 0]), so the
        # shared code paths run unchanged.
        action_chunk_size: int = 3,
        action_dim: int = 8,
        # Where the action tokens' transition weights come from:
        #   "separate" — MoT's second expert set (own QKV/O, FFN, norms and
        #                AdaLN head at every layer).
        #   "shared"   — the a tokens keep their place in the interleaved
        #                layout but run through the z modules; the a-expert
        #                set is not built. The a token then has no τ_a
        #                embedding: it takes its frame's AdaLN row
        #                (``_t_emb_a``). This fits actions that are pure
        #                conditioning (tau_a_sampler='clean') or sit at a
        #                constant τ_a (action_objective='regression'); the
        #                model cannot read a varying τ_a here (warned about).
        action_expert: str = "separate",
        # Block layout of the interleaved (z, a) sequence. It decides the
        # block-causal mask only: the physical token order
        # z_0 | z_1 a_0 | z_2 a_1 | …, z_idx/a_idx, the RoPE pos_ids and every
        # loss slice are the same in all three.
        #   "joint"    — block t = {z_t, a_{t-1}}: z_t and a_{t-1} read each
        #                other. Under teacher forcing the R action row reads
        #                the noisy detached z_t', so ∂loss_a/∂z_clean_t ≡ 0.
        #   "z_then_a" — z_t is block 2t-1, a_{t-1} block 2t: a_{t-1} reads
        #                z_t (G's clean z_t under teacher forcing, i.e. inverse
        #                dynamics); z_t no longer reads a_{t-1}, so the world
        #                model is one action behind.
        #   "a_then_z" — a_{t-1} is block 2t-1, z_t block 2t: a_{t-1} never
        #                reads z_t (a pure policy row); z_t reads G's clean
        #                a_{t-1}. idm mode then equals the policy readout.
        # sample() denoises each frame's sub-blocks in layout order, each
        # committed at τ=0 before the next starts. Forced to "joint" when
        # action-free (the three rules coincide at K=0). The clean-z_t
        # property needs replica + teacher_forcing (warned below).
        block_layout: str = "joint",
        # Chunked blocks: C = frames per block. Frame t >= 1 (and its action
        # chunk a_{t-1}) belongs to chunk c = (t-1)//C + 1; z_0 alone is
        # block 0 in every layout. The block-id rule above runs on these
        # chunks. joint: one bidirectional block {z_t, a_{t-1} : t in chunk c};
        # z_then_a: the chunk's C z frames, then its C action chunks;
        # a_then_z: the C action chunks, then the C z frames. The sampler's AR
        # unit is the chunk. C = 1 is the per-frame layout; (T-1) % C != 0
        # leaves a partial last chunk (allowed). Physical token order, pos_ids
        # and every loss slice do not change.
        frames_per_block: int = 1,
        # Proprioception: > 0 widens every action token to [action,
        # chunk-start state]. The raw state is min/max-normalized to [-1, 1]
        # inside the model via the ``state_lo``/``state_hi`` buffers, which
        # ``set_state_norm`` fills and which ship with the checkpoint (serving
        # passes raw state, no stats file needed).
        state_dim: int = 0,
        # How the state channels enter the flow.
        #   "denoise" — jointly denoised with the action. The block being
        #               sampled holds the current frame's state, so it starts
        #               from noise: the decision-time proprio is a prediction
        #               target, never an input.
        #   "clean"   — state channels are conditioning: never noised in
        #               training, pinned from the observed state at sampling,
        #               excluded from loss_a. When more than one block is
        #               sampled, the caller-replicated current state acts as a
        #               zero-order hold.
        state_mode: str = "denoise",
        # Per-dim action loss mask: when True, forward() raises if the batch
        # has no ``action_mask`` (``**_`` would otherwise hide a missing key).
        # Masked dims are excluded from loss_a and its per-dim diagnostics; an
        # absent mask supervises every dim.
        require_action_mask: bool = False,
        # loss_a reduction over the supervised (mask=True) cells: "element" =
        # one pooled mean over every supervised cell of the batch (a sample's
        # weight grows with its number of live dims); "sample" = each sample's
        # mean over its own live cells, then the mean over samples that have
        # any (OpenWAM).
        action_loss_norm: str = "element",
        # loss_a over action-slot subsets, logged only: {name: [lo, hi)}, e.g. {eef: [0, 10], joint: [26, 33]}
        # → loss_a_eef / loss_a_joint with loss_a's own reduction. The loss does not change and nothing is
        # registered, so state_dict and init RNG stream stay the same.
        loss_a_groups: dict[str, list[int]] | None = None,
        cameras: tuple[str, ...] = (),
        # Transition model size. Set ``size`` to one of ``"b"``/``"l"``/``"xl"``
        # for DiT-X presets (per-modality experts match ViT/DiT-X param counts);
        # the explicit ``dim``/``n_heads``/``n_layers``/``ffn_mult`` kwargs only
        # take effect when ``size`` is ``None`` (useful for tiny test configs).
        size: str | None = None,
        dim: int = 512,
        n_heads: int = 8,
        n_layers: int = 8,
        ffn_mult: int = 4,
        t_emb_dim: int = 256,
        qk_norm: bool = False,
        # qk_norm's fp32 RMSNorm weights type-promote the normed q/k (and, via
        # the qkv cat, v) to fp32 under bf16 autocast, so attention runs in
        # fp32 and use_fa4 never engages. True casts the normed q/k back to
        # the compute dtype: bf16 attention and FA4 eligibility. This affects
        # results; no-op under mixed_precision=no. See models.mot.MoTAttention.
        qk_norm_cast_back: bool = False,
        # Attention backend: True uses FlashAttention-4 (FLASH) for fp16/bf16
        # (Hopper+ only); False forces the Triton flex_attention backend for
        # all dtypes (required on pre-Hopper GPUs). See models.mot.set_use_fa4.
        # With qk_norm=true this only takes effect when qk_norm_cast_back=true
        # (else the attention inputs are fp32).
        use_fa4: bool = True,
        # Per-layer activation checkpointing on the transition stack (training
        # forwards only; sampling runs under no_grad and is unaffected). It
        # trades one extra transition forward per step for not storing
        # per-layer activations. Wired for the replica/fused/single-pass
        # forwards; rejected at init for the kv_cache impl instead of silently
        # doing nothing.
        grad_checkpointing: bool = False,
        # ----- transition architecture ------------------------------------- #
        # "mot"    — MixtureOfTransformers block-causal transition (default).
        # "wan"    — the Wan 2.2 DiT block as the transition; see below.
        # "flowwm" — not part of this release: __init__ raises
        #            NotImplementedError. The flowwm_* knobs are kept so that
        #            saved configs still load.
        transition_type: str = "mot",
        # Ignored under "mot" and "wan".
        flowwm_n_context_frames: int = 4,
        flowwm_hidden_size: tuple[int, int] = (256, 1024),
        flowwm_depth: tuple[int, int] = (2, 2),
        flowwm_num_heads: tuple[int, int] = (8, 16),
        flowwm_mlp_ratio: float = 4.0,
        flowwm_pos_embed_mode: str = "sincos_learnable",
        flowwm_use_qknorm: bool = True,
        flowwm_use_swiglu: bool = True,
        flowwm_use_rmsnorm: bool = True,
        flowwm_use_rope: bool = False,
        # "wan"    — the Wan 2.2 DiT block as the transition (models/wan):
        #            OpenWAM's dual-system joint self-attention on the
        #            interleaved block-causal sequence, text through per-block
        #            cross-attention (lang_cond="xattn"), Wan parameter names
        #            (strict-loadable from Wan2.2-TI2V-5B / OpenWAM via
        #            model.wan_pretrained in train.py). z_in / z_head are the
        #            Wan patch-embed / unpatchify latent adapter (models/wan/
        #            latent.py); timestep is Wan's sinusoid of 1000·τ
        #            (t_emb_dim must equal wan_freq_dim). The action tower
        #            may be narrower than dim (wan_a_dim; OpenWAM: 1024 vs
        #            3072); its rows are zero-padded in the dim-wide sequence.
        #            block_layout / frames_per_block / context_tau_sampler
        #            work unchanged (mask-driven). The composed skip head,
        #            jump_k, action_expert="shared" and the adaln / incontext
        #            language variants are rejected; the train-only
        #            skip_cond_type="action_seq" head is allowed.
        wan_ffn_dim: int | None = None,        # None = dim * ffn_mult (5B rung: 14336)
        wan_head_dim: int | None = None,       # None = dim // n_heads
        wan_a_dim: int | None = None,          # None = dim (OpenWAM 5B rung: 1024)
        wan_a_ffn_dim: int | None = None,      # None = a_dim * ffn_mult (OpenWAM: 4096)
        wan_freq_dim: int = 256,
        wan_eps: float = 1e-6,
        wan_text_len: int | None = None,       # None = lang_max_tokens (Wan pads to 512)
        wan_residual_dtype: str = "compute",   # "compute" | "fp32" (upstream promotes the residual)
        wan_init: str = "wan",                 # "wan" (upstream init_weights) | "adaln_zero" | "none"
        wan_rope_theta: float = 10000.0,
        # Each stacked camera's first row in RoPE space, in raw patches: camera c starts at raw row c*stride in the
        # wide heads and at c*stride/identity_downsample in the transition. None = the per-camera height (a
        # contiguous stack). No tensor carries it: a config that drops the knob still loads strictly and runs on
        # other positions, so compare lattice_line between the training and the serve log.
        rope_cam_row_stride: int | None = None,
        # {source, kind: wan|openwam, strict} — applied by train.py AFTER
        # construction (never here: serving/tests re-instantiate the config).
        wan_pretrained: dict | None = None,
        # Prediction parameterization. Loss is always v-loss; ``"x"`` mode has
        # the head predict clean x and converts to v on the fly via the
        # flow-matching identity ``v = (x_noisy - x_pred) / τ``. ``tau_min``
        # clamps τ in that conversion to keep the gradient finite at low noise.
        prediction_type: str = "v",
        x_pred_tau_min: float = 1e-3,
        # Action-stream parameterization. None (default) = follow
        # ``prediction_type`` on both streams. "v" | "x" set the a head's
        # output space alone (OpenWAM: z x-pred, a v-pred): ``_a_velocity``
        # and the a-side Euler sites convert with it while the z stream keeps
        # ``prediction_type``. The loss stays v-space on both streams.
        prediction_type_a: str | None = None,
        # z-stream output head:
        #   "linear"    — thin head: one Linear (dim → encoder_out_dim),
        #                 unpatchified under identity_ds>1.
        #   "mlp_adaln" — MAR-style per-raw-token residual MLP; conditioning =
        #                 co-located transition token (unpatchify-lifted) +
        #                 τ embedding, injected via AdaLN-zero.
        #   "xattn"     — per-frame transformer decoder over the raw noisy
        #                 tokens; transition tokens enter as cross-attention
        #                 K/V, τ via AdaLN-zero.
        # Both wide heads re-read the noisy z at full token width, so the
        # prediction is not squeezed through the rank-`dim` waist of a single
        # output Linear. They require the identity or selfattn resampler;
        # "xattn" stacks multi-camera lattices vertically in RoPE space.
        # z_head_depth/heads 0 = variant default (3 MAR blocks / 2 decoder
        # blocks, width//64 heads).
        z_head_type: str = "linear",
        z_head_width: int = 1024,
        z_head_depth: int = 0,
        z_head_heads: int = 0,
        # qk RMSNorm inside the xattn z-head's decoder blocks. None (default)
        # = follow ``qk_norm``; true/false sets the head independently. The
        # head's attention is SDPA, which is autocast-castable, so its q/k are
        # re-cast to bf16 at the SDPA boundary regardless (unlike the
        # transition's flex_attention, see qk_norm_cast_back).
        z_head_qk_norm: bool | None = None,
        # τ-weighting of loss_z (x-pred only, except "flow"):
        #   flow      — v-space MSE, uniform τ ⇒ implicit 1/max(τ,τ_min)² x-space
        #               weight.
        #   uniform_x — direct x-space MSE, weight 1 for all τ. For τ<τ_min the
        #               target is z itself, not the clamp-overshoot point the
        #               v-space loss trains there.
        #   equalized — x-space weight 1/(σ²(1−τ)² + τ²): equal expected gradient
        #               per τ for a blind linear denoiser of target std σ.
        # The loss is divided by the analytic E[w] under the active τ sampler so
        # the loss scale (and thus effective lr and the λ_z:λ_a:sigreg balance)
        # is preserved across modes.
        tau_weighting: str = "flow",
        tau_weight_sigma: float = 1.0,
        # τ sampler for tau_z:
        #   uniform      — U(0,1)
        #   logit_normal — SD3-style sigmoid(N(mean, std²)), concentrates mid/high τ
        #   shifted_logit_normal — logit_normal remapped by the SD3 shift
        #       shift_α(t) = α·t / (1 + (α−1)·t): α > 1 pushes density toward
        #       τ=1 (noise). α = 1 reduces exactly to logit_normal. This sampler
        #       also reshapes the z Euler grid in sample() to the same quantile
        #       spacing, so training marginal and inference grid move together.
        #   shifted_uniform — the SD3 shift of U(0,1).
        tau_sampler: str = "uniform",
        tau_logit_mean: float = 0.0,
        tau_logit_std: float = 1.0,
        tau_shift_alpha: float = 1.0,
        # τ_a training sampler. Training draws τ_z and τ_a independently, so
        # any pairing of the inference grids is in-distribution. The inference
        # action grid is uniform (except under shifted_uniform, see
        # ``_euler_grids``):
        #   uniform — U(0,1)
        #   beta    — Beta(α,β) on τ directly. (1.5, 1.0) reproduces the
        #             pi0/GR00T action sampler in the τ=1-is-noise convention:
        #             p(τ) ∝ √τ, a high-noise-emphasizing ramp.
        #   shifted_uniform — the SD3 shift of U(0,1), α = tau_shift_alpha.
        #   clean   — τ_a ≡ 0: the a tokens carry the clean actions and are
        #             pure conditioning (a_noisy == a_clean), exactly what
        #             world_model sampling feeds them. No action is denoised,
        #             so loss_a is neither computed nor logged, ``a_head`` is
        #             not built (it would take no gradient, which DDP
        #             find_unused_parameters=False rejects), and sample()
        #             serves mode='world_model' only. Requires lambda_a=0,
        #             action_dim>0, state_dim=0, context_actions=true,
        #             action_objective='flow'. Under action_expert='separate'
        #             the a stream's output is discarded, so the last layer's
        #             a-side output path and final_norm_a train on a zero
        #             gradient; this is harmless.
        tau_a_sampler: str = "uniform",
        tau_a_beta_alpha: float = 1.5,
        tau_a_beta_beta: float = 1.0,
        # One τ scalar per frames_per_block chunk on each stream (OpenWAM's
        # per-sample scalar, generalised to the chunked sequence). False
        # (default) = per-frame τ_z and per-action-token τ_a draws. True: τ_z
        # is drawn (B, 1 + n_chunks), slot 0 for frame 0 and one per chunk, and
        # τ_a (B, n_chunks), each expanded over the chunk's frames / action
        # tokens (z and a stay independent draws, the samplers are unchanged).
        # At frames_per_block=1 the z draw is the per-frame one and τ_a is
        # shared by the K tokens of a step. Incompatible with
        # clean_context_prob > 0, which re-draws inside a chunk.
        tau_per_chunk: bool = False,
        # Action-stream objective:
        #   flow       — flow-matching denoising of the action tokens.
        #   regression — the denoised action token is a fixed blank input at
        #                τ_a ≡ 1 (zeros: a_in's bias is the learned blank) and
        #                loss_a reduces exactly to MSE(a_head output, a_clean):
        #                with prediction_type="x", v̂ = (0 − â)/1 and the target
        #                is eps_a − a_clean with eps_a ≡ 0. The a-slots become a
        #                pure inverse-dynamics readout of the z context. Requires
        #                action_dim > 0, prediction_type="x", state_dim=0;
        #                sample() supports mode="world_model" only (own-block
        #                action tokens are blank@τ=1, as the R rows saw).
        action_objective: str = "flow",
        # Whether context action tokens (the teacher-forcing G stream's clean
        # a_clean in training, the committed/observed blocks at sampling)
        # carry the true actions. False blanks them (zeros @ τ=1), so no
        # action value enters the model through the context:
        #   regression — every action token everywhere is blank@τ=1; the only
        #                action signal left is loss_a's gradient into the
        #                clean z context.
        #   flow       — the context rows are blank@τ=1; the denoised rows keep
        #                their noisy a_noisy @ τ_a (a low-τ_a token still
        #                reveals a_clean). At world_model sampling every action
        #                token is blank@1 (own_tau_a=0 falls under the rule),
        #                so z_pred stays action-invariant.
        context_actions: bool = True,
        # z-stream objective:
        #   flow       — flow-matching denoising: z input is the τ-interpolation
        #                between z_clean and gaussian noise, τ ~ tau_sampler.
        #   regression — deterministic regression: z input is a fixed blank
        #                token (zeros; z_in's bias is the learned blank
        #                embedding) at τ ≡ 1, and the loss reduces exactly to
        #                MSE(z_head output, z_clean): with prediction_type="x"
        #                and tau_weighting="uniform_x" (both required), v̂ =
        #                (0 − x̂)/1 and x_pred = 0 − 1·v̂ = x̂, w(1) = w_norm = 1.
        #                The z prediction becomes a deterministic function of
        #                the (clean-context, own-block action) conditioning; at
        #                sampling each block's z is committed in one forward
        #                (blank @ τ=1) instead of an Euler integration. The
        #                action stream keeps flow matching. Requires
        #                context_mode="teacher_forcing" and forbids the
        #                clean-context mix.
        z_objective: str = "flow",
        # Clean-context training mix: with probability ``clean_context_prob`` a
        # sample draws a pivot b ~ U{1..T-1} and gets τ_z[:, :b] = 0 (clean
        # committed context — exactly the AR-eval regime for block b). Frames
        # forced to τ=0 are conditioning, not targets: they are masked out of
        # loss_z. ``pin_z0_clean`` always pins frame 0 clean (+ masks its loss
        # row), matching eval where z_0 is observed in every mode.
        clean_context_prob: float = 0.0,
        pin_z0_clean: bool = False,
        # Context dropout by masking. With probability p per training step
        # (per rank), pick h from context_dropout_lengths and hide G blocks < h
        # from every query of blocks >= h in both streams (one extra term on
        # the replica mask; a static pool of BlockMasks, one per h). Blocks
        # >= h then train as a shorter sequence (exact under relative RoPE);
        # blocks < h train as normal short-prefix rows. This matches the
        # unconditioned branch of the sampler's history guidance. Replica
        # two-pass only; never active under eval().
        context_dropout_prob: float = 0.0,
        context_dropout_lengths: tuple = (4, 8, 12),
        # Context-only gradient: detach the z input of the noisy stream, so
        # the encoder gets gradient through the context K/V only and cannot
        # collapse through the z input. False drops the detach: a single
        # full-grad forward, or under teacher forcing the same [G || R]
        # forward with an undetached R input.
        two_pass_training: bool = True,
        # How the two-pass split is realized:
        #   "kv_cache" — two forwards (build per-layer K/V from the encoder-grad
        #                prefill stream, then a detached-z decode stream attends
        #                to it). Two attention calls/layer.
        #   "fused"    — single forward over [G || F]: G = original (z_grad, a)
        #                block-causal tokens; F = appended z_frozen (= detached
        #                z) tokens that attend to G only. One attention call/layer.
        #   "replica"  — the paper method: single forward over [G || R] where R
        #                is a full detached replica whose block i attends G
        #                blocks ≤ i−1 plus its own R block. The own-frame
        #                encoder-gradient route that kv_cache/fused carry through
        #                the shared own-frame K/V is cut exactly:
        #                ∂loss_z(frame i)/∂z_clean_i ≡ 0.
        # kv_cache and fused are mathematically equivalent (same loss, same
        # grads up to attention-kernel reduction order). See
        # scripts/verify_fused_two_pass.py.
        two_pass_impl: str = "kv_cache",
        # Context regime for the replica two-pass (teacher forcing is rejected
        # for kv_cache/fused, whose masks let the noisy stream read its
        # own-frame G row):
        #   "diffusion_forcing" — G carries the noisy (z, a) at their drawn τ;
        #       loss_a reads G.
        #   "teacher_forcing"   — the paper method. G carries the clean
        #       (z_clean, a_clean) at τ ≡ 0, the same stream the AR sampler
        #       prefills, so every R block denoises against a fully clean
        #       context (all T blocks supervised in one forward). loss_a reads
        #       R: G's clean actions carry no denoising task, and noisy actions
        #       in G would contaminate the context every later block reads.
        #       Under block_layout="joint" ∂loss_a(a_{t−1})/∂z_clean_t ≡ 0 (the
        #       gradient into clean z_{≤t−1} survives), and frame T−1 receives
        #       no task gradient.
        context_mode: str = "diffusion_forcing",
        # Decoupled context noise for the diffusion-forcing replica G stream:
        #   None      — G carries the same (τ_z, ε_z) as its R twin per frame.
        #               Under a strongly noise-shifted τ sampler, context near
        #               τ=0 (what the sampler feeds) is then rare in training.
        #   "uniform" — G draws its own τ_G ~ U(0,1) and ε_G per frame,
        #               independent of R's (τ_z, ε_z), so near-clean context is
        #               common, while R keeps its τ sampler for its own-frame
        #               denoising. R block i never attends G block i, so no loss
        #               term sees both draws of one frame. The encoder gradient
        #               through the context path scales by (1−τ_G). Requires
        #               context_mode='diffusion_forcing', two_pass_impl=
        #               'replica', two_pass_training=true, z_objective='flow',
        #               transition_type='mot' | 'wan', and no clean_context_prob
        #               (its random pivot pins act on R's τ_z only).
        #               pin_z0_clean also pins τ_G[:, 0] ≡ 0, so the observed
        #               frame z_0 is clean on both streams, as at sampling.
        context_tau_sampler: str | None = None,
        # Truncated uniform for the decoupled G draw: τ_G ~ U(0,
        # context_tau_max). A cap keeps the context informative and the
        # encoder gradient through it alive (τ_G ≡ 1 puts zero gradient on
        # z_clean). Only read when context_tau_sampler is set.
        context_tau_max: float = 1.0,
        # Under diffusion forcing feed G's action rows clean at τ_a ≡ 0 (what
        # the AR prefill commits), as teacher forcing does, so only the z
        # context is noised. loss_a then moves to R's action rows, so the
        # action loss reaches the encoder through the earlier-block context
        # only. Requires diffusion_forcing + replica two-pass. False = tied
        # noisy G actions (loss_a on G's rows).
        context_actions_clean: bool = False,
        # Mask frame 0 out of loss_z without pinning its τ (pin_z0_clean does
        # both). Under replica two-pass R's z_0 row attends no context, so its
        # loss is a near-unconditional term without encoder gradient; z_0 keeps
        # its drawn τ on both streams.
        mask_z0_loss: bool = False,
        # For loaders whose windows may run past the end of an episode or kept
        # run (tail padding). Such a loader emits frame_valid [B, T]: latent t
        # is real iff its last raw frame lies inside the run; padded latents
        # are model inputs only. True ⇒ forward() requires frame_valid and ANDs
        # it into loss_mask_z on every loss_z path, so a padded latent carries
        # no loss_z (and drops out of xerr_tau_bin* and loss_a_tauz_bin*).
        # loss_a follows the loader's action_mask, which is all-False on padded
        # action rows; with state_dim > 0 under state_mode='denoise' a padded
        # row's state channels leave loss_a and loss_a_state with it. The
        # action_seq skip head keeps its own rule (see its call in forward()).
        # Refused with a task hook or the composed skip head, which read every
        # window frame as a target. With the flag on, loss_z uses the masked
        # reduction instead of F.mse_loss (same mean when frame_valid is all
        # True, not bitwise). False: only the action_seq skip head reads
        # frame_valid.
        mask_padded_latents: bool = False,
        # True: this config needs the EMA target encoder ξ
        # (trainer.target_encoder_decay), e.g. when sigreg / vicreg are 0. A
        # model YAML cannot set the trainer key, and train.py builds no ξ when
        # it is unset, so train.py then refuses the config before the loaders
        # build (utils.ema.check_target_encoder_cfg) and a training forward
        # without ξ attached raises. Eval, sampling and serving never read ξ.
        require_target_encoder: bool = False,
        # Loss weights.
        lambda_z: float = 1.0,
        lambda_a: float = 1.0,
        # Optional geometry / anti-collapse regularizers on the clean encoder
        # output. VICReg and SIGReg are alternatives, gated by independent
        # weights; the model configs of this release set both to 0.
        vicreg_weight: float = 0.0,
        vicreg_var_weight: float = 1.0,
        vicreg_cov_weight: float = 0.04,
        vicreg_var_target: float = 1.0,
        # SIGReg (LeJEPA): sliced isotropic-Gaussian test. ``sigreg_weight`` plays
        # the role of LeJEPA's λ; the statistic is O(1) and batch-size-stable.
        sigreg_weight: float = 0.0,
        sigreg_num_slices: int = 256,
        sigreg_knots: int = 17,
        sigreg_t_max: float = 3.0,
        # Co-trained task hook: false | "bshapes" | "waymo" | "recon" (bool
        # True maps to "bshapes"). Heads on the x-space endpoint estimate
        # x_pred = z_noisy.detach() − clamp(τ)·v̂, added to the loss as
        # weight × gate × task term. Gate = batch-mean (1−τ_z)^gamma under
        # flow; ≡ 1 under z_objective="regression" (τ≡1 would zero it).
        # Requires the single-camera identity or selfattn resampler (the heads
        # read the DINOv3 patch lattice) and the matching labels in the batch:
        #   bshapes → square_center/circle_center (this release has no loader
        #             that emits them)
        #   waymo   → boxes/boxes_count + depth (data.emit_boxes=true AND
        #             data.emit_depth=true)
        #   recon   → no labels (the input frame is the target)
        task_hook: bool | str = False,
        task_hook_weight: float = 0.05,
        task_hook_gamma: float = 15.0,
        # How the (1−τ_z)^γ gate is applied to the hook loss. "mean" (default):
        # one batch-mean scalar multiplies the already-reduced hook loss, so γ
        # only scales the loss under a fixed τ marginal. "per_sample": each
        # frame's hook loss is weighted by its own (1−τ_i)^γ divided by the
        # analytic Z = E[(1−τ)^γ] under the configured τ_z sampler (quadrature
        # at init), so E[weight] = 1. Inert for z_objective='regression' (τ≡1,
        # gate≡1 in both modes). Refused with clean_context_prob>0 /
        # pin_z0_clean, whose τ=0 pins are outside the sampler marginal.
        task_hook_gate: str = "mean",
        # per_sample only: divide the per-frame weights by Z (default) so that
        # E[weight] = 1. false = the literal FlowWM form w·mean[(1−τ_i)^γ·loss_i]:
        # same τ shape, but the effective weight becomes w·Z. Ignored in "mean"
        # mode.
        task_hook_gate_normalize: bool = True,
        # Per-head weights for the waymo hook (bshapes uses task_hook_weight).
        task_hook_weight_det: float = 0.05,
        task_hook_weight_depth: float = 0.05,
        # Weight of the recon hook's pixel MSE (task_hook="recon": a linear
        # patch decoder on x_pred → the encoder's preprocessed input frame).
        task_hook_weight_recon: float = 0.1,
        # Language conditioning. "none": no language parameters exist.
        # "adaln": a precomputed frozen-text-encoder pooled embedding (loader
        # key ``lang_pooled`` [B, lang_dim], fp16 masked mean of the encoder
        # states; data/lang_cache.py) is LayerNorm'd (no affine), projected to
        # t_emb_dim by a 2-layer MLP and added to the τ embedding at every
        # AdaLN site: z and a streams, all training impls and every sampling
        # path. AdaLN-zero's zero-init projections gate it to nothing at init.
        # "incontext" (MM-DiT style): everything "adaln" does plus the
        # per-token encoder states (loader keys ``lang_tokens`` [B, L,
        # lang_dim] fp16 zero-padded, ``lang_mask`` [B, L]) LayerNorm'd,
        # projected to ``dim`` and fed as a prefix to the transition through a
        # third MoT tower (models/mot.py, modality "l"). Text attends text only
        # (bidirectional over the valid tokens); every z/a token attends the
        # valid text + its block-causal scope, so the text K/V are τ-free and
        # seed the AR KV cache once (``MixtureOfTransformers.text_prefix``).
        # Text RoPE position: (frame 0, slot N+K+i). Padded tokens are masked
        # everywhere (the block masks become per-batch). The null condition
        # (dropout / lang_valid=False / language-free sample()) is the
        # ``lang_null`` pooled vector + a length-1 prefix holding the learned
        # ``lang_null_tok``.
        # "xattn": Wan cross-attention on the raw token states
        # (transition_type="wan" only; ``_lang_text_xattn``).
        # The wide z heads keep a τ-only AdaLN: they denoise over the trunk
        # output h, which already carries the language.
        lang_cond: str = "none",
        lang_dim: int = 0,
        # Train-time probability of replacing a sample's instruction with the
        # null condition (CFG-style unconditional branch); the same null
        # serves empty instructions (lang_valid=False) and sample() calls that
        # pass no language.
        lang_drop_prob: float = 0.0,
        # incontext / xattn: text length L. Must equal the loader's
        # ``data.lang_tokens`` (checked at forward).
        lang_max_tokens: int = 0,
        # incontext / xattn: how the L text slots beyond a sample's
        # instruction are treated.
        #   "masked" — padded slots are excluded from every attention (exact,
        #              length-invariant). Under incontext this needs a
        #              per-batch BlockMask whose predicate gathers
        #              ``l_mask[b, kv]``, which is slow on the FLASH (FA4)
        #              backend.
        #   "static" — every sample exposes all L slots. Under incontext unused
        #              slots hold the learned ``lang_pad_tok`` (the loader's
        #              zero-padding is overwritten) and the block mask is one
        #              cached static prefix mask (``kv < L``); under xattn they
        #              hold zero tokens. This is the Wan2.1/2.2 / SD3 convention
        #              (fixed-length text, padding attended). Not
        #              length-invariant: L is part of the function.
        lang_text_padding: str = "masked",
        # OpenWAM's proprio token: a Linear(lang_proprio_dim -> lang_dim)
        # whose output is appended to the xattn text context as one extra
        # token (mask True). 0 = no such token. xattn only.
        lang_proprio_dim: int = 0,
        # Per-source proprio mask: the mixture loader's ``lang_proprio_mask``
        # [B, lang_proprio_dim] (data.proprio_token=u80, True = live state dim)
        # enters the proprio token, which becomes
        # ``lang_proprio(p · m) + lang_proprio_mask_in(m)``, so a dead dim is
        # not the same input as a live dim at 0. Requires lang_proprio_dim > 0.
        # The mask is then required at forward() and sample() (no all-ones
        # default: the mask is per source). False = no extra parameter and the
        # mask key is ignored.
        lang_proprio_mask: bool = False,
        # Train-only colour jitter on the raw frames (OpenWAM's
        # VideoColorJitter): brightness / contrast / saturation factors
        # 1 + U(−s, s), no hue, one factor set per sample shared across the
        # clip's frames and cameras. Applied on the GPU in forward() right
        # before the encoder, only under self.training, so the loader workers
        # do no float pass over the frames. None | all-zero = off.
        # models/augment.py has the PIL-semantics op.
        color_jitter: Sequence[float] | None = None,
        # Train-only random crop-resize (models/augment.py): [lo, hi] = the
        # crop's side fraction s ~ U(lo, hi), aspect kept, one crop per
        # (sample, camera) shared by every window and far frame of that
        # camera, applied before color_jitter. None | [1, 1] = off (no RNG
        # drawn).
        random_crop_scale: Sequence[float] | None = None,
        # DINOv3 Gram anchoring (models/regularizers.py gram_anchor_loss):
        # weight of the per-image Gram MSE between the online encoder's
        # per-frame features and a frozen anchor encoder's (set_gram_anchor;
        # the trainer copies ξ into it every trainer.gram_anchor_every steps).
        # 0 = off.
        gram_anchor_weight: float = 0.0,
        # ----- skip head --------------------------------------------------- #
        # An auxiliary denoising head that predicts z_{t+k} for a random k,
        # conditioned on what is known about the gap (skip_cond_type). It gives
        # a direct long-horizon target next to the own-frame one.
        #   "none"     — not built: no state_dict keys, no RNG draws.
        #   "separate" — its own CrossAttnDecoderHead at skip_head_depth (the
        #                own-frame head stays unconditioned).
        #   "shared"   — the own-frame head serves both queries; its own-frame
        #                call then passes cond = k_embed(0) + a_embed(0) and
        #                ``skip_head_depth`` is ignored. This changes the
        #                own-frame predictor, unlike "separate".
        skip_head: str = "none",
        skip_k_max: int = 8,
        # k enters the conditioner as the continuous k / skip_k_norm, so an
        # unseen k is defined and far-goal offsets stay on the same scale as
        # the in-window ones.
        skip_k_norm: float = 32.0,
        lambda_skip: float = 1.0,
        skip_head_depth: int = 1,
        # Far-goal targets: per slot, with this probability the target is one
        # of the loader's extra frames after the window instead of an in-window
        # frame (k then exceeds T-1). > 0 requires the loader extras
        # (data.extra_goal_frames > 0, or data.skip_far_frames under
        # action_seq); forward raises if they are absent.
        far_goal_prob: float = 0.0,
        # The loader's action scaling (``data.action_scales``), needed to
        # UNSCALE the action rows before composing them. Non-persistent
        # buffer: the state_dict is unchanged.
        action_scales: tuple | list | None = None,
        # What the skip head knows about the gap:
        #   "composed"   — (navigation) the composed SE(2) endpoint displacement
        #                  of the action rows, through ``SkipCond``.
        #   "action_seq" — (manipulation) the clean action chunks over the gap,
        #                  tokenised one chunk per slot and padded to
        #                  ``(T−1) + skip_far_max`` slots with a learned PAD
        #                  token (``SkipActionCond``; the pad count is the
        #                  implicit skip length). Anchors read R's trunk hidden;
        #                  the target is one later latent (in-window, or a
        #                  loader far latent up to ``skip_far_max`` latent steps
        #                  past the window: ``data.skip_far_frames`` /
        #                  ``far_goal_prob``), encoded by ξ when an EMA target
        #                  is set. Train-only: sample(jump_k) refuses it. Works
        #                  under any block_layout / frames_per_block /
        #                  transition / camera count.
        #   "k_only"     — (forecasting, action-free) the composed head's slots
        #                  (anchors 0..T−2, k ~ U{1..skip_k_max}, slots past the
        #                  window masked, in-window targets only) with the
        #                  condition ``SkipKCond`` = k_embed(k / skip_k_norm)
        #                  alone. ``skip_head='separate'``, joint layout, C = 1,
        #                  no far goals, no EMA target. Train-only:
        #                  sample(jump_k) refuses it.
        skip_cond_type: str = "composed",
        # action_seq anchors: "all" = every frame 0..T−1; "block_last" = frame
        # 0 + the last frame of every frames_per_block chunk ({0, 2, 4} at
        # T=5, C=2). composed and k_only use anchors 0..T−2.
        skip_anchors: str = "all",
        # action_seq: J, the far reach in latent steps past the window's last
        # latent (= data.skip_far_max; the far action rows are K·J).
        skip_far_max: int = 8,
        # SkipActionCond width / depth (8 heads).
        skip_cond_width: int = 512,
        skip_cond_layers: int = 2,
        # The skip head's loss weighting. None = follow tau_weighting; "flow" =
        # the v-space flow loss regardless of tau_weighting, e.g. under
        # z_objective='regression', which forces tau_weighting='uniform_x'.
        skip_tau_weighting: str | None = None,
        # Activation checkpointing for the z head and the skip head,
        # independently of the transition stack: None (default) = follow
        # ``grad_checkpointing``; false = heads run without checkpointing while
        # the transition keeps it; true = force on.
        z_head_grad_checkpointing: bool | None = None,
        # ----- own-frame action condition ---------------------------------- #
        # Condition the own-frame (wide) head on its block's clean action row
        # a_{t-1} through a second, independent ``SkipCond`` (``own_cond``):
        # cond = k_embed(1 / skip_k_norm) + a_embed(a_{t-1}) for frames t >= 1,
        # and k_embed(0) + a_embed(0) for frame 0 (no incoming action). For
        # k = 1 the loader row already is the normalized displacement, so
        # nothing is composed. The trunk is untouched; only the head's AdaLN
        # vector gains this explicit action route. Two call sites use it:
        # velocity_replica (training, teacher forcing) and _velocity_step (AR
        # sampling). False = no new keys, no RNG draws.
        z_head_action_cond: bool = False,
    ):
        super().__init__()
        if transition_type not in ("mot", "flowwm", "wan"):
            raise ValueError(
                f"transition_type must be 'mot', 'flowwm' or 'wan', got "
                f"{transition_type!r}"
            )
        # Assigned first: the grad_checkpointing setter (called further down)
        # reads it.
        self.transition_type = str(transition_type)
        if prediction_type not in ("v", "x"):
            raise ValueError(
                f"prediction_type must be 'v' or 'x', got {prediction_type!r}"
            )
        if prediction_type_a not in (None, "v", "x"):
            raise ValueError(
                f"prediction_type_a must be None, 'v' or 'x', got {prediction_type_a!r}"
            )
        if size is not None:
            key = size.lower()
            if key not in TRANSITION_SIZE_PRESETS:
                raise ValueError(
                    f"size must be one of {sorted(TRANSITION_SIZE_PRESETS)} or None, "
                    f"got {size!r}"
                )
            preset = TRANSITION_SIZE_PRESETS[key]
            dim = preset["dim"]
            n_heads = preset["n_heads"]
            n_layers = preset["n_layers"]
            ffn_mult = preset["ffn_mult"]
        self.encoder = encoder
        self.cameras = tuple(cameras)
        self.num_frames = int(num_frames)
        self.action_chunk_size = int(action_chunk_size)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        if state_mode not in ("denoise", "clean"):
            raise ValueError(
                f"state_mode must be 'denoise' or 'clean', got {state_mode!r}"
            )
        if state_mode == "clean" and self.state_dim <= 0:
            raise ValueError("state_mode='clean' requires state_dim > 0")
        self.state_mode = state_mode
        self.require_action_mask = bool(require_action_mask)
        if action_loss_norm not in ("element", "sample"):
            raise ValueError(f"action_loss_norm must be element|sample, got {action_loss_norm!r}")
        if action_loss_norm == "sample" and int(state_dim) > 0:
            # State channels are appended to every row as always-supervised
            # cells; per-sample normalisation would fold them into each
            # sample's mean unmasked.
            raise ValueError("action_loss_norm='sample' requires state_dim=0 (no state_mask consumer yet)")
        self.action_loss_norm = action_loss_norm
        self.loss_a_groups: dict[str, tuple[int, int]] = {}
        for g, lohi in dict(loss_a_groups or {}).items():
            lo, hi = (int(v) for v in lohi)
            if not (0 <= lo < hi <= self.action_dim) or not str(g).isidentifier():
                raise ValueError(f"loss_a_groups[{g!r}] = {list(lohi)!r}: want a name and [lo, hi) with "
                                 f"0 <= lo < hi <= action_dim {self.action_dim}")
            self.loss_a_groups[str(g)] = (lo, hi)
        # True ⇒ state channels are conditioning (never noised, no loss).
        self._clean_state = self.state_dim > 0 and state_mode == "clean"
        self.prediction_type = prediction_type
        # The a stream's own parameterization; None follows the z stream.
        self.prediction_type_a = (
            prediction_type if prediction_type_a is None else prediction_type_a
        )
        self.x_pred_tau_min = float(x_pred_tau_min)
        if tau_weighting not in ("flow", "uniform_x", "equalized"):
            raise ValueError(
                f"tau_weighting must be 'flow', 'uniform_x' or 'equalized', "
                f"got {tau_weighting!r}"
            )
        if tau_weighting != "flow" and prediction_type != "x":
            raise ValueError(
                f"tau_weighting={tau_weighting!r} requires prediction_type='x' "
                "(the x-space loss recovers the head's clean-x prediction by "
                "inverting the x→v conversion)"
            )
        # "shifted_uniform" (OpenWAM's training draw): τ = shift_α(u),
        # u ~ U(0, 1) with α = tau_shift_alpha, on either stream.
        if tau_sampler not in ("uniform", "logit_normal", "shifted_logit_normal", "shifted_uniform"):
            raise ValueError(
                f"tau_sampler must be 'uniform', 'logit_normal', 'shifted_logit_normal' or "
                f"'shifted_uniform', got {tau_sampler!r}"
            )
        if tau_a_sampler not in ("uniform", "beta", "clean", "shifted_uniform"):
            raise ValueError(
                f"tau_a_sampler must be 'uniform', 'beta', 'clean' or 'shifted_uniform', got "
                f"{tau_a_sampler!r}"
            )
        # τ_a ≡ 0: actions are conditioning only. Set here because the guards
        # below read it; see the tau_a_sampler arg note.
        self.tau_a_clean = tau_a_sampler == "clean"
        if action_expert not in ("separate", "shared"):
            raise ValueError(
                f"action_expert must be 'separate' or 'shared', got "
                f"{action_expert!r}"
            )
        self.action_expert = str(action_expert)
        if block_layout not in ("joint", "z_then_a", "a_then_z"):
            raise ValueError(
                f"block_layout must be 'joint', 'z_then_a' or 'a_then_z', got "
                f"{block_layout!r}"
            )
        self.block_layout = str(block_layout)
        self.frames_per_block = int(frames_per_block)
        if self.frames_per_block < 1:
            raise ValueError(
                f"frames_per_block must be >= 1, got {frames_per_block!r}"
            )
        if self.frames_per_block > 1 and self.transition_type == "flowwm":
            raise ValueError(
                f"frames_per_block={self.frames_per_block} requires "
                "transition_type='mot' or 'wan' (the flowwm DDT has no block-causal layout)"
            )
        if self.frames_per_block > 1 and (int(num_frames) - 1) % self.frames_per_block != 0:
            logger.warning(
                "frames_per_block=%d does not divide num_frames-1=%d: the last "
                "chunk is partial (%d frame(s)); training and sampling both "
                "handle it, but the chunk is shorter than the others.",
                self.frames_per_block, int(num_frames) - 1,
                (int(num_frames) - 1) % self.frames_per_block,
            )
        if self.block_layout != "joint" and self.action_expert == "shared":
            raise ValueError(
                "action_expert='shared' requires block_layout='joint': the "
                "shared a token borrows its frame's τ_z AdaLN row, which under "
                "a decoupled layout describes a z token the action row does "
                "not (yet) see"
            )
        if self.block_layout != "joint" and self.transition_type == "flowwm":
            raise ValueError(
                f"block_layout={self.block_layout!r} requires transition_type="
                "'mot' or 'wan' (the flowwm DDT has no block-causal layout)"
            )
        if action_objective not in ("flow", "regression"):
            raise ValueError(
                f"action_objective must be 'flow' or 'regression', "
                f"got {action_objective!r}"
            )
        self.action_objective = str(action_objective)
        if self.action_objective == "regression" and (
            self.block_layout != "joint" or self.frames_per_block > 1
        ):
            raise ValueError(
                "action_objective='regression' requires block_layout='joint' "
                "and frames_per_block=1 (the blank@τ=1 own-block action row vs "
                "the sub-block / chunk sampler's τ=0 commit is unaudited)"
            )
        self.context_actions = bool(context_actions)
        if float(tau_shift_alpha) <= 0.0:
            raise ValueError(
                f"tau_shift_alpha must be > 0, got {tau_shift_alpha}"
            )
        if float(tau_a_beta_alpha) <= 0.0 or float(tau_a_beta_beta) <= 0.0:
            raise ValueError(
                "tau_a_beta_alpha/tau_a_beta_beta must be > 0, got "
                f"({tau_a_beta_alpha}, {tau_a_beta_beta})"
            )
        self.tau_weighting = tau_weighting
        self.tau_weight_sigma = float(tau_weight_sigma)
        self.tau_sampler = tau_sampler
        self.tau_logit_mean = float(tau_logit_mean)
        self.tau_logit_std = float(tau_logit_std)
        self.tau_shift_alpha = float(tau_shift_alpha)
        self.tau_a_sampler = tau_a_sampler
        self.tau_a_beta_alpha = float(tau_a_beta_alpha)
        self.tau_a_beta_beta = float(tau_a_beta_beta)
        self.tau_per_chunk = bool(tau_per_chunk)
        # Analytic E[w] under the active τ sampler — see _compute_w_norm.
        self.w_norm = self._compute_w_norm()
        if not 0.0 <= float(clean_context_prob) <= 1.0:
            raise ValueError(
                f"clean_context_prob must be in [0, 1], got {clean_context_prob}"
            )
        self.clean_context_prob = float(clean_context_prob)
        self.pin_z0_clean = bool(pin_z0_clean)
        if lang_cond == "wan":
            lang_cond = "xattn"  # alias
        if lang_cond not in ("none", "adaln", "incontext", "xattn"):
            raise ValueError(
                f"lang_cond must be 'none', 'adaln', 'incontext' or 'xattn', got {lang_cond!r}"
            )
        if lang_cond == "xattn" and self.transition_type != "wan":
            raise ValueError("lang_cond='xattn' (Wan cross-attention) requires transition_type='wan'")
        if self.transition_type == "wan":
            if lang_cond not in ("none", "xattn"):
                raise ValueError(
                    f"transition_type='wan' takes lang_cond 'none' or 'xattn' (cross-attention only), got {lang_cond!r}"
                )
            if int(t_emb_dim) != int(wan_freq_dim):
                raise ValueError(
                    f"transition_type='wan' requires t_emb_dim == wan_freq_dim ({wan_freq_dim}): "
                    f"the timestep module is Wan's sinusoid, got t_emb_dim={t_emb_dim}"
                )
            if action_expert != "separate":
                raise ValueError("transition_type='wan' supports action_expert='separate' only (OpenWAM's dual system)")
            if wan_residual_dtype not in ("compute", "fp32"):
                raise ValueError(f"wan_residual_dtype must be 'compute' or 'fp32', got {wan_residual_dtype!r}")
            if wan_init not in ("wan", "adaln_zero", "none"):
                raise ValueError(f"wan_init must be 'wan', 'adaln_zero' or 'none', got {wan_init!r}")
        if lang_cond != "none" and int(lang_dim) <= 0:
            raise ValueError(f"lang_cond={lang_cond!r} requires lang_dim > 0, got {lang_dim}")
        if lang_cond in ("incontext", "xattn") and int(lang_max_tokens) <= 0:
            raise ValueError(
                f"lang_cond={lang_cond!r} requires lang_max_tokens > 0 (= data.lang_tokens), "
                f"got {lang_max_tokens}"
            )
        if not 0.0 <= float(lang_drop_prob) < 1.0:
            raise ValueError(f"lang_drop_prob must be in [0, 1), got {lang_drop_prob}")
        if lang_text_padding not in ("masked", "static"):
            raise ValueError(
                f"lang_text_padding must be 'masked' or 'static', got {lang_text_padding!r}"
            )
        self.lang_cond = str(lang_cond)
        self.lang_text_padding = (
            str(lang_text_padding) if self.lang_cond in ("incontext", "xattn") else "masked"
        )
        self.lang_dim = int(lang_dim) if self.lang_cond != "none" else 0
        self.lang_drop_prob = float(lang_drop_prob)
        self.lang_max_tokens = int(lang_max_tokens) if self.lang_cond in ("incontext", "xattn") else 0
        # Wan text context length: L (the cache/loader length) unless
        # wan_text_len pads it further with zero tokens (Wan's text_len=512).
        self.wan_text_len = (
            max(int(wan_text_len), self.lang_max_tokens) if wan_text_len is not None else self.lang_max_tokens
        )
        self.wan_pretrained = wan_pretrained
        self.lang_proprio_dim = int(lang_proprio_dim)
        if color_jitter is not None:
            cj = tuple(float(v) for v in color_jitter)
            if len(cj) != 3 or min(cj) < 0.0:
                raise ValueError(
                    "color_jitter must be [brightness, contrast, saturation] "
                    f"with non-negative strengths, got {list(color_jitter)!r}"
                )
            color_jitter = cj if max(cj) > 0.0 else None
        self.color_jitter: tuple[float, float, float] | None = color_jitter
        if random_crop_scale is not None:
            rc = tuple(float(v) for v in random_crop_scale)
            if len(rc) != 2 or not (0.0 < rc[0] <= rc[1] <= 1.0):
                raise ValueError(
                    "random_crop_scale must be [lo, hi] side fractions with "
                    f"0 < lo <= hi <= 1, got {list(random_crop_scale)!r}"
                )
            random_crop_scale = None if rc == (1.0, 1.0) else rc
        self.random_crop_scale: tuple[float, float] | None = random_crop_scale
        self.gram_anchor_weight = float(gram_anchor_weight)
        if not (self.gram_anchor_weight >= 0.0):
            raise ValueError(f"gram_anchor_weight must be >= 0, got {gram_anchor_weight!r}")
        if self.lang_proprio_dim > 0 and self.lang_cond != "xattn":
            raise ValueError("lang_proprio_dim > 0 requires lang_cond='xattn' (the token rides the Wan text context)")
        self.lang_proprio = (
            nn.Linear(self.lang_proprio_dim, self.lang_dim) if self.lang_proprio_dim > 0 else None
        )
        self.lang_proprio_mask = bool(lang_proprio_mask)
        if self.lang_proprio_mask and self.lang_proprio_dim == 0:
            raise ValueError("lang_proprio_mask=true requires lang_proprio_dim > 0 (the mask rides the proprio token)")
        # Registered only under the flag (state_dict / init RNG stream of a
        # flag-off model unchanged); no bias — lang_proprio carries it.
        self.lang_proprio_mask_in = (
            nn.Linear(self.lang_proprio_dim, self.lang_dim, bias=False) if self.lang_proprio_mask else None
        )
        self.context_dropout_prob = float(context_dropout_prob)
        self.context_dropout_lengths = tuple(
            int(h) for h in context_dropout_lengths
        )
        if not 0.0 <= self.context_dropout_prob < 1.0:
            raise ValueError(
                f"context_dropout_prob must be in [0, 1), got "
                f"{self.context_dropout_prob}"
            )
        if self.context_dropout_prob > 0.0:
            if two_pass_impl != "replica":
                raise ValueError(
                    "context_dropout_prob > 0 requires two_pass_impl="
                    f"'replica' (the mask pool is a replica-mask variant), "
                    f"got {two_pass_impl!r}"
                )
            bad = [h for h in self.context_dropout_lengths
                   if not 1 <= h <= num_frames - 1]
            if not self.context_dropout_lengths or bad:
                raise ValueError(
                    f"context_dropout_lengths must be non-empty ints in "
                    f"[1, {num_frames - 1}], got "
                    f"{self.context_dropout_lengths}"
                )
            off_chunk = [h for h in self.context_dropout_lengths
                         if (h - 1) % self.frames_per_block != 0]
            if off_chunk:
                raise ValueError(
                    "context_dropout_lengths must be chunk boundaries "
                    f"(h = 1 + c*frames_per_block) under frames_per_block="
                    f"{self.frames_per_block}; got {off_chunk} (drop_h hides "
                    "whole blocks, and a frame count inside a chunk names no "
                    "block edge)"
                )
        self.two_pass_training = bool(two_pass_training)
        if two_pass_impl not in ("kv_cache", "fused", "replica"):
            raise ValueError(
                f"two_pass_impl must be 'kv_cache', 'fused' or 'replica', "
                f"got {two_pass_impl!r}"
            )
        self.two_pass_impl = two_pass_impl
        if context_mode not in ("diffusion_forcing", "teacher_forcing"):
            raise ValueError(
                f"context_mode must be 'diffusion_forcing' or 'teacher_forcing', "
                f"got {context_mode!r}"
            )
        if context_mode == "teacher_forcing":
            if two_pass_impl != "replica":
                raise ValueError(
                    "context_mode='teacher_forcing' requires two_pass_impl='replica' "
                    "— the fused/kv_cache masks let the noisy stream attend its "
                    "own-frame G row, which under teacher forcing holds the clean "
                    "answer. (two_pass_training=false keeps the replica [G || R] "
                    "layout — TF needs the two streams structurally — but leaves "
                    "R's z input un-detached: the single-pass gradient-topology "
                    "ablation.)"
                )
            if self.clean_context_prob > 0:
                raise ValueError(
                    "clean_context_prob > 0 is redundant under teacher_forcing "
                    "(G context is always clean) and would only mask frames out "
                    "of loss_z"
                )
        self.context_mode = context_mode
        if self.block_layout != "joint" and not (
            two_pass_impl == "replica" and context_mode == "teacher_forcing"
        ):
            logger.warning(
                "block_layout=%r hands the action row a CLEAN z_t only under "
                "two_pass_impl='replica' + context_mode='teacher_forcing'; "
                "under %s/%s the decoupled mask only removes "
                "the z_t <- a_{t-1} edge.",
                self.block_layout, two_pass_impl, context_mode,
            )
        if context_tau_sampler not in (None, "uniform"):
            raise ValueError(
                f"context_tau_sampler must be None or 'uniform', got "
                f"{context_tau_sampler!r}"
            )
        if context_tau_sampler is not None:
            if context_mode != "diffusion_forcing":
                raise ValueError(
                    "context_tau_sampler requires context_mode="
                    "'diffusion_forcing' (under teacher forcing G is pinned "
                    "clean at τ≡0 — there is no context noise to draw)"
                )
            if two_pass_impl != "replica" or not two_pass_training:
                raise ValueError(
                    "context_tau_sampler requires two_pass_impl='replica' and "
                    "two_pass_training=true — only the [G || R] layout has a "
                    "separate context stream to noise independently"
                )
            if z_objective != "flow":
                raise ValueError(
                    "context_tau_sampler requires z_objective='flow'"
                )
            if transition_type == "flowwm":
                raise ValueError(
                    "context_tau_sampler requires transition_type='mot' or 'wan'"
                )
            if self.clean_context_prob > 0:
                raise ValueError(
                    "context_tau_sampler is incompatible with "
                    "clean_context_prob > 0 (its random pivot pins act on "
                    "R's τ_z only and cannot be mirrored onto the G draw; "
                    "the decoupled G draw already puts mass at low τ). "
                    "pin_z0_clean is allowed: it pins frame 0 on both streams."
                )
        self.context_tau_sampler = context_tau_sampler
        if not (0.0 < float(context_tau_max) <= 1.0):
            raise ValueError(
                f"context_tau_max must be in (0, 1], got {context_tau_max!r}"
            )
        self.context_tau_max = float(context_tau_max)
        self.context_actions_clean = bool(context_actions_clean)
        if self.context_actions_clean and (
            context_mode != "diffusion_forcing"
            or two_pass_impl != "replica"
            or not two_pass_training
        ):
            raise ValueError(
                "context_actions_clean requires context_mode="
                "'diffusion_forcing' with two_pass_impl='replica' and "
                "two_pass_training=true (teacher forcing already feeds G "
                "clean actions; no other forward has a separate G stream)"
            )
        self.mask_z0_loss = bool(mask_z0_loss)
        if self.mask_z0_loss and pin_z0_clean:
            raise ValueError(
                "mask_z0_loss is redundant with pin_z0_clean (which already "
                "masks frame 0 out of loss_z) — set one"
            )
        self.mask_padded_latents = bool(mask_padded_latents)
        self.require_target_encoder = bool(require_target_encoder)
        if self.mask_padded_latents and task_hook:
            raise ValueError(
                "mask_padded_latents does not reach the task-hook terms "
                "(bshapes / waymo / recon read every window frame) — set "
                "task_hook=false"
            )
        if self.mask_padded_latents and skip_head != "none" and skip_cond_type == "composed":
            raise ValueError(
                "mask_padded_latents requires skip_cond_type='action_seq' when "
                "the skip head is on (the composed head draws its in-window "
                "targets from every window frame, ignoring frame_valid)"
            )
        # tau_per_chunk: the clean-context mix re-draws τ inside a chunk; the
        # decoupled context draw follows the chunk rule (_draw_context_tau).
        if self.tau_per_chunk and self.clean_context_prob > 0.0:
            raise ValueError(
                "tau_per_chunk requires clean_context_prob=0 (the clean-context "
                "mix re-draws τ inside a chunk)"
            )
        if z_objective not in ("flow", "regression"):
            raise ValueError(
                f"z_objective must be 'flow' or 'regression', got {z_objective!r}"
            )
        if z_objective == "regression":
            if prediction_type != "x" or tau_weighting != "uniform_x":
                raise ValueError(
                    "z_objective='regression' requires prediction_type='x' and "
                    "tau_weighting='uniform_x' — the blank-token input at τ≡1 "
                    "makes the x-space loss an exact MSE(x̂, z_clean) only under "
                    "that parameterization"
                )
            if context_mode != "teacher_forcing":
                raise ValueError(
                    "z_objective='regression' requires context_mode="
                    "'teacher_forcing' (loss_z must read an R stream conditioned "
                    "on a clean G context; the diffusion-forcing paths are "
                    "unaudited for a blank z input)"
                )
            if self.clean_context_prob > 0:
                raise ValueError(
                    "z_objective='regression' is incompatible with the clean-"
                    "context mix (its random pivot would pin regression "
                    "targets clean — every z token past frame 0 is a blank-"
                    "input regression target)"
                )
            # pin_z0_clean is allowed: R's z_0 row then reads the clean
            # z_tgt[:, 0] at τ=0 instead of the blank, and frame 0 stays out of
            # loss_z. Under replica + teacher forcing no other row reads R's
            # z_0; its one consumer is anchor 0 of the action_seq skip head,
            # which would otherwise see a blank with no earlier context.
        self.z_objective = z_objective
        # frames_per_block > 1 works here: training does not depend on the
        # block id (τ_z ≡ 1, blank input) and both sampler paths commit the
        # whole chunk in one forward.
        if z_objective == "regression" and self.block_layout != "joint":
            raise ValueError(
                "z_objective='regression' requires block_layout='joint' (the "
                "one-forward deterministic commit is wired for the joint "
                "block / chunk step only)"
            )
        self.use_fa4 = bool(use_fa4)
        set_use_fa4(self.use_fa4)
        self.lambda_z = float(lambda_z)
        self.lambda_a = float(lambda_a)
        # Action-free gate (see the action_dim arg note above).
        self.action_free = self.action_dim == 0
        if self.action_free:
            # K = 0: the three block-id rules coincide (no a tokens), so the
            # layout is inert; pin it so every guard reads one value.
            self.block_layout = "joint"
        if self.action_free:
            if self.action_chunk_size != 0:
                raise ValueError(
                    "action_dim=0 (action-free) requires action_chunk_size=0, "
                    f"got {self.action_chunk_size}"
                )
            if self.state_dim > 0:
                raise ValueError(
                    "action_dim=0 (action-free) is incompatible with "
                    "state_dim > 0 — state channels ride on action tokens"
                )
            if self.lambda_a != 0.0:
                raise ValueError(
                    "action_dim=0 (action-free) requires lambda_a=0.0 (no "
                    f"action loss exists), got {lambda_a}"
                )
        elif self.action_chunk_size <= 0:
            raise ValueError(
                "action_chunk_size must be >= 1 when action_dim > 0, "
                f"got {self.action_chunk_size}"
            )
        if self.action_objective == "regression":
            if self.action_free:
                raise ValueError(
                    "action_objective='regression' requires action_dim > 0"
                )
            if self.prediction_type_a != "x":
                raise ValueError(
                    "action_objective='regression' requires an x-pred ACTION head "
                    "(prediction_type='x' with prediction_type_a unset, or "
                    "prediction_type_a='x'): the blank@τ=1 velocity identity "
                    "v̂ = −â makes loss_a an exact MSE(â, a_clean) only then"
                )
            if self.state_dim > 0:
                raise ValueError(
                    "action_objective='regression' is incompatible with "
                    "state_dim > 0 (state channels ride on the action tokens)"
                )
        if self.tau_a_clean:
            # Each of these contradicts τ_a ≡ 0: regression pins τ_a ≡ 1;
            # action-free has no action tokens; a non-zero lambda_a would
            # weight a loss that is never computed; state channels are
            # supervised through loss_a; context_actions=false would blank the
            # tokens 'clean' exists to deliver.
            if self.action_objective == "regression":
                raise ValueError(
                    "tau_a_sampler='clean' (τ_a ≡ 0) contradicts "
                    "action_objective='regression' (τ_a ≡ 1)"
                )
            if self.action_free:
                raise ValueError(
                    "tau_a_sampler='clean' requires action_dim > 0 — the "
                    "action-free model has no action tokens"
                )
            if self.lambda_a != 0.0:
                raise ValueError(
                    "tau_a_sampler='clean' requires lambda_a=0.0 (no action "
                    f"is ever denoised, so no loss_a exists), got {lambda_a}"
                )
            if self.state_dim > 0:
                raise ValueError(
                    "tau_a_sampler='clean' is incompatible with state_dim > 0 "
                    "(the state channels ride on the action tokens and are "
                    "supervised through loss_a, which does not exist here)"
                )
            if not self.context_actions:
                raise ValueError(
                    "tau_a_sampler='clean' requires context_actions=true — "
                    "false blanks every τ_a=0 token, so no action value would "
                    "enter the model at all"
                )
        if self.action_expert == "shared":
            if self.action_free:
                raise ValueError(
                    "action_expert='shared' requires action_dim > 0 — the "
                    "action-free transition is already single-tower "
                    "(n_modalities=1)"
                )
            if not (self.tau_a_clean or self.action_objective == "regression"):
                logger.warning(
                    "action_expert='shared' with tau_a_sampler=%r: the shared "
                    "a tokens carry NO τ_a embedding (they take their frame's "
                    "AdaLN row), so a varying τ_a is invisible to the model "
                    "and the action denoising task is ill-posed. Use "
                    "tau_a_sampler='clean' (or action_objective='regression', "
                    "τ_a ≡ 1) unless this is a deliberate ablation.",
                    tau_a_sampler,
                )
        if not self.context_actions and (self.action_free or self.state_dim > 0):
            raise ValueError(
                "context_actions=false requires action_dim > 0 and state_dim=0 "
                "(it blanks the context action tokens; state channels ride on "
                "them)"
            )
        self.vicreg_weight = float(vicreg_weight)
        self.sigreg_weight = float(sigreg_weight)

        self.encoder_out_dim = int(encoder.out_dim)
        # Identity + patchify path: shrink the transition sequence by ds² per
        # camera. Noise is still added on the raw DINO output
        # (encoder.num_query_tokens tokens); the patchify+Linear lives in z_in
        # (post-noise) and the matching Linear+unpatchify lives in z_head, so
        # the loss and sample() stay in raw space. 'selfattn' carries the same
        # identity_downsample / patches_per_side / num_query_tokens contract as
        # 'identity' (models/encoder.py) and takes this branch too.
        identity_ds = (
            int(encoder.identity_downsample)
            if getattr(encoder, "resampler_type", None) in ("identity", "selfattn")
            else 1
        )
        n_cam = int(getattr(encoder, "num_cameras", 1))
        H, W = patch_grid_hw(encoder)
        if H != W:
            # A rectangular grid runs only on the paths that support it. The MoT z_in / z_head shims, the MLP head
            # and the task hooks (tokens_to_grid) assume a square grid.
            if self.transition_type != "wan":
                raise ValueError(f"a rectangular token grid ({H}, {W}) needs transition_type='wan', got "
                                 f"{self.transition_type!r}")
            if z_head_type not in ("linear", "xattn"):
                raise ValueError(f"a rectangular token grid ({H}, {W}) needs z_head_type 'xattn' or 'linear' (Wan's "
                                 f"unpatchify), got {z_head_type!r}")
            if task_hook:
                raise ValueError(f"a rectangular token grid ({H}, {W}) has no task hook: task_hook={task_hook!r} "
                                 "reads a square grid")
        enc_spec = getattr(encoder, "latent_spec", None)
        self.rope_cam_row_stride = None if rope_cam_row_stride is None else operator.index(rope_cam_row_stride)
        if self.rope_cam_row_stride is not None:
            stride = self.rope_cam_row_stride
            if self.transition_type != "wan":
                raise ValueError(f"rope_cam_row_stride={stride} needs transition_type='wan', got "
                                 f"{self.transition_type!r}: only Wan's RoPE has stacked camera rows to pin")
            if z_head_type not in ("linear", "xattn"):
                raise ValueError(f"rope_cam_row_stride={stride} needs z_head_type 'xattn' or 'linear', got "
                                 f"{z_head_type!r}")
            if enc_spec is not None:
                raise ValueError(f"rope_cam_row_stride={stride} is in raw encoder patches; this encoder carries its "
                                 "own latent spec")
            if n_cam < 2:
                raise ValueError(f"rope_cam_row_stride={stride} with {n_cam} camera: there is no stack to pin")
            if stride < H:
                raise ValueError(f"rope_cam_row_stride={stride} must be >= the per-camera rows {H}: the cameras "
                                 "would overlap in RoPE space")
            if stride % identity_ds != 0:
                raise ValueError(f"rope_cam_row_stride={stride} must be divisible by identity_downsample "
                                 f"{identity_ds}: the transition's lattice is the reduced one")
        if enc_spec is not None:
            # An encoder that carries its own latent spec (WanVaeEncoder):
            # the transition token count is the POST-patch count; the raw
            # [T, n_raw, C] tokens are what z_in / z_head see.
            self.num_z_per_frame = int(enc_spec.n_tokens)
        elif identity_ds > 1:
            self.num_z_per_frame = n_cam * (H // identity_ds) * (W // identity_ds)
        else:
            self.num_z_per_frame = int(encoder.num_query_tokens)
        # T-1 inter-frame steps; each step holds `chunk` action tokens unfolded
        # along the sequence axis (one token per sub-action, dim = action_dim).
        self.n_action_steps = self.num_frames - 1
        self.num_action_tokens = self.n_action_steps * self.action_chunk_size

        T, N, K = self.num_frames, self.num_z_per_frame, self.action_chunk_size
        # Block 0: N z. Block t≥1: N z + K a. → seq_len = T*N + (T-1)*K.
        self.seq_len = T * N + (T - 1) * K
        self.dim = int(dim)

        # ----- flowwm guards (not part of this release; see transition_type)
        self.flowwm_n_context = int(flowwm_n_context_frames)
        if self.transition_type == "flowwm":
            if not self.action_free:
                raise ValueError(
                    "transition_type='flowwm' requires the action-free model "
                    "(action_dim=0) — the DDT has no action tokens"
                )
            if self.z_objective != "flow":
                raise ValueError(
                    "transition_type='flowwm' requires z_objective='flow' "
                    "(the blank-token regression row is unaudited for the DDT)"
                )
            if getattr(encoder, "resampler_type", None) not in (
                "identity", "selfattn",
            ) or n_cam != 1:
                raise ValueError(
                    "transition_type='flowwm' requires the single-camera "
                    "identity/selfattn resampler (the DDT reads the raw "
                    "DINOv3 patch lattice)"
                )
            if int(encoder.num_query_tokens) != H * H:
                raise ValueError(
                    f"encoder token grid is not square: num_query_tokens="
                    f"{int(encoder.num_query_tokens)} != patches_per_side²="
                    f"{H * H}"
                )
            if z_head_type != "linear":
                raise ValueError(
                    "transition_type='flowwm' bypasses the z head entirely — "
                    f"z_head_type must stay 'linear' (got {z_head_type!r}) so "
                    "no orphan head params exist (DDP "
                    "find_unused_parameters=False)"
                )
            if self.clean_context_prob > 0 or self.pin_z0_clean:
                raise ValueError(
                    "transition_type='flowwm' has a FIXED clean-context "
                    "prefix (flowwm_n_context_frames) — the clean-context "
                    "mix / pin_z0_clean knobs do not apply"
                )
            if self.context_dropout_prob > 0:
                raise ValueError(
                    "transition_type='flowwm' does not implement the "
                    "replica-mask context dropout"
                )
            if self.lang_cond != "none":
                raise ValueError(
                    "transition_type='flowwm' has no AdaLN τ-embedding sites "
                    f"— lang_cond must stay 'none' (got {self.lang_cond!r})"
                )
            if not 1 <= self.flowwm_n_context <= self.num_frames - 1:
                raise ValueError(
                    f"flowwm_n_context_frames must be in [1, "
                    f"{self.num_frames - 1}], got {self.flowwm_n_context}"
                )

        # Per-modality input embedders. Under DDP find_unused_parameters=False
        # every constructed parameter must receive grad every step, so only
        # the selected transition's modules may exist.
        # Wan latent adapter (models/wan/latent.py): Wan's patch_embedding /
        # head.head + unpatchify over the DINO token grid (cameras stacked
        # vertically; patch (1, ds, ds) = the identity patchify pair).
        self.latent_spec = None
        if self.transition_type == "wan":
            from models.wan.latent import LatentSpec, WanPatchEmbed

            self.latent_spec = LatentSpec.from_encoder(encoder)
            if self.latent_spec.n_tokens != self.num_z_per_frame:
                raise ValueError(
                    f"Wan latent spec {self.latent_spec} yields {self.latent_spec.n_tokens} "
                    f"tokens/frame, DPCModel expects {self.num_z_per_frame}"
                )
        if self.transition_type == "flowwm":
            self.z_in = None
        elif self.transition_type == "wan":
            self.z_in = WanPatchEmbed(self.latent_spec, dim)
        elif identity_ds > 1:
            self.z_in = _IdentityPatchifyLinear(
                in_dim=self.encoder_out_dim,
                out_dim=dim,
                kernel=identity_ds,
                n_cameras=n_cam,
                patches_per_side=H,
            )
        else:
            self.z_in = nn.Linear(self.encoder_out_dim, dim)
        if z_head_type not in ("linear", "mlp_adaln", "xattn"):
            raise ValueError(
                f"z_head_type must be 'linear', 'mlp_adaln' or 'xattn', "
                f"got {z_head_type!r}"
            )
        self.z_head_type = str(z_head_type)
        if z_head_type != "linear":
            # Wide heads re-read the noisy z on the DINOv3 patch lattice, which
            # the identity and selfattn resamplers preserve (same constraint as
            # the task hook below).
            if getattr(encoder, "resampler_type", None) not in ("identity", "selfattn"):
                raise ValueError(
                    f"z_head_type={z_head_type!r} requires the identity or "
                    "selfattn resampler (the head reads the raw patch lattice)"
                )
        if self.transition_type == "flowwm":
            self.z_head = None
        elif z_head_type == "linear" and self.transition_type == "wan":
            from models.wan.latent import WanUnpatchify

            self.z_head = WanUnpatchify(self.latent_spec, dim)
        elif z_head_type == "linear":
            if identity_ds > 1:
                self.z_head = _IdentityLinearUnpatchify(
                    in_dim=dim,
                    out_dim=self.encoder_out_dim,
                    kernel=identity_ds,
                    n_cameras=n_cam,
                    patches_per_side=H,
                )
            else:
                self.z_head = nn.Linear(dim, self.encoder_out_dim)
        elif z_head_type == "mlp_adaln":
            from models.denoise_heads import MLPAdaLNHead

            self.z_head = MLPAdaLNHead(
                cond_embed=_IdentityLinearUnpatchify(
                    in_dim=dim,
                    out_dim=int(z_head_width),
                    kernel=max(identity_ds, 1),
                    n_cameras=n_cam,
                    patches_per_side=H,
                ),
                data_dim=self.encoder_out_dim,
                width=int(z_head_width),
                depth=int(z_head_depth) or 3,
            )
        else:  # "xattn"
            from models.denoise_heads import CrossAttnDecoderHead

            # Multi-camera: the head stacks the per-camera RoPE lattices
            # vertically (models/denoise_heads.py).
            self.z_head = CrossAttnDecoderHead(
                trunk_dim=dim,
                data_dim=self.encoder_out_dim,
                width=int(z_head_width),
                depth=int(z_head_depth) or 2,
                n_heads=int(z_head_heads),
                kernel=max(identity_ds, 1),
                patches_per_side=H,
                qk_norm=bool(qk_norm if z_head_qk_norm is None else z_head_qk_norm),
                n_cameras=n_cam,
                patch_w=W,
                cam_row_stride=self.rope_cam_row_stride,
            )
        # ----- skip head: knobs, guards, modules -------------------------- #
        # Assigned before ``self.grad_checkpointing = ...`` below: the setter
        # reads both of these.
        self.z_head_grad_checkpointing = (
            None if z_head_grad_checkpointing is None
            else bool(z_head_grad_checkpointing)
        )
        if skip_head not in ("none", "separate", "shared"):
            raise ValueError(
                f"skip_head must be 'none', 'separate' or 'shared', got "
                f"{skip_head!r}"
            )
        self.skip_head = str(skip_head)
        if skip_cond_type not in ("composed", "action_seq", "k_only"):
            raise ValueError(
                f"skip_cond_type must be 'composed', 'action_seq' or 'k_only', got "
                f"{skip_cond_type!r}"
            )
        self.skip_cond_type = str(skip_cond_type)
        self.skip_anchors = str(skip_anchors)
        self.skip_far_max = int(skip_far_max)
        self.skip_cond_width = int(skip_cond_width)
        self.skip_cond_layers = int(skip_cond_layers)
        if skip_tau_weighting not in (None, "flow"):
            raise ValueError(
                f"skip_tau_weighting must be null or 'flow', got {skip_tau_weighting!r}"
            )
        self.skip_tau_weighting = skip_tau_weighting
        if self.skip_head != "none" and self.skip_cond_type in ("composed", "k_only") and (
            self.block_layout != "joint" or self.frames_per_block > 1
        ):
            raise ValueError(
                "skip_head requires block_layout='joint' and frames_per_block=1 "
                "for now (jump sampling steps the single (z_H, a_{H-1}) block "
                "jointly; under z_then_a the own-block action does not exist "
                "before z_H, and under a chunked layout frame H is not a block)"
            )
        self.skip_k_max = int(skip_k_max)
        self.skip_k_norm = float(skip_k_norm)
        self.lambda_skip = float(lambda_skip)
        self.skip_head_depth = int(skip_head_depth)
        self.far_goal_prob = float(far_goal_prob)
        if (self.random_crop_scale is not None and self.skip_head != "none"
                and self.skip_cond_type != "action_seq" and self.far_goal_prob > 0.0):
            # The crop covers the window and the action_seq far frames, not the composed far-goal extra_video
            # (encoded full-frame): its skip targets would sit at another geometry.
            raise ValueError("random_crop_scale is not wired for the composed far-goal skip head "
                             "(extra_video is not cropped); use skip_cond_type='action_seq' or no crop")
        self.skip_cond = None
        self.skip_head_net = None
        self.z_head_action_cond = bool(z_head_action_cond)
        self.own_cond = None
        if self.z_head_action_cond and self.block_layout == "z_then_a":
            raise ValueError(
                "z_head_action_cond requires block_layout in {'joint', "
                "'a_then_z'}: under z_then_a the own-block action is a LATER "
                "block than z_t and cannot condition its head"
            )
        if self.z_head_action_cond:
            # Same structural rules as the skip head: the cond is the clean
            # action row of the block, read from the replica/TF forward and
            # the AR cache step only.
            if z_head_type != "xattn":
                raise ValueError(
                    "z_head_action_cond requires z_head_type='xattn' (the "
                    "cond enters the CrossAttnDecoderHead's AdaLN vector), "
                    f"got {z_head_type!r}"
                )
            if self.skip_head == "shared":
                raise ValueError(
                    "z_head_action_cond is incompatible with "
                    "skip_head='shared' (the shared head's own-frame call "
                    "already carries the (k=0, A=0) cond)"
                )
            if two_pass_impl != "replica" or context_mode != "teacher_forcing":
                raise ValueError(
                    "z_head_action_cond requires two_pass_impl='replica' and "
                    "context_mode='teacher_forcing' (only the replica/TF "
                    "forward and the AR cache step route the clean action "
                    "rows to the own-frame head)"
                )
            if not self.tau_a_clean:
                raise ValueError(
                    "z_head_action_cond requires tau_a_sampler='clean' (the "
                    "own-frame head is conditioned on the CLEAN action row "
                    "of its block)"
                )
            if self.action_chunk_size != 1 or self.action_dim != 3:
                raise ValueError(
                    "z_head_action_cond requires action_chunk_size=1 and "
                    "action_dim=3 (one (fwd, lat, dyaw) row per frame step), "
                    f"got chunk={self.action_chunk_size} dim={self.action_dim}"
                )
            if self.skip_k_norm <= 0:
                raise ValueError(
                    f"skip_k_norm must be > 0, got {self.skip_k_norm}"
                )
        if not 0.0 <= self.far_goal_prob <= 1.0:
            raise ValueError(
                f"far_goal_prob must be in [0, 1], got {far_goal_prob}"
            )
        if self.far_goal_prob > 0.0 and self.skip_head == "none":
            raise ValueError(
                "far_goal_prob > 0 requires skip_head != 'none' (the far "
                "targets are only ever consumed by the skip head)"
            )
        if self.skip_head != "none" and self.skip_cond_type == "composed":
            # Structural requirements: the head reads the R-stream trunk output
            # of a clean-context teacher-forcing replica forward, and composes
            # its condition from one clean action row per frame step.
            if z_head_type != "xattn":
                raise ValueError(
                    "skip_head requires z_head_type='xattn' (the skip head is "
                    f"a CrossAttnDecoderHead), got {z_head_type!r}"
                )
            if two_pass_impl != "replica" or context_mode != "teacher_forcing":
                raise ValueError(
                    "skip_head requires two_pass_impl='replica' and "
                    "context_mode='teacher_forcing' (the head reads the R "
                    "stream's per-frame trunk output against a clean context)"
                )
            if not self.tau_a_clean:
                raise ValueError(
                    "skip_head requires tau_a_sampler='clean' — the composed "
                    "displacement is built from the CLEAN action rows the "
                    "block conditions on"
                )
            if self.transition_type != "mot":
                raise ValueError(
                    "skip_head requires transition_type='mot'"
                )
            # z_objective='regression': the skip head is deterministic too. Its
            # query is the blank (zero) token at tau' = 1, loss_skip = exact
            # MSE(x_hat, z_{t+k}) under the forced uniform_x, and sample(jump_k)
            # commits x_hat in one head forward (see forward(): tau_prime /
            # eps_prime, and the jump branch of dpc_sampling.py).
            if self.context_dropout_prob > 0.0:
                raise ValueError(
                    "skip_head is incompatible with context_dropout_prob > 0 — "
                    "the anchor memory would be trained on dropped context that "
                    "the jump sampler (_prefill_clean_blocks) never drops"
                )
            if n_cam != 1:
                raise ValueError(
                    "skip_head requires num_cameras=1 (single RoPE lattice)"
                )
            if self.action_chunk_size != 1 or self.action_dim != 3:
                raise ValueError(
                    "skip_head requires action_chunk_size=1 and action_dim=3 "
                    "— compose_body_frame_actions reads exactly one "
                    "(fwd, lat, dyaw) row per frame step, got "
                    f"chunk={self.action_chunk_size} dim={self.action_dim}"
                )
            if not 1 <= self.skip_k_max <= self.num_frames - 1:
                raise ValueError(
                    f"skip_k_max must be in [1, {self.num_frames - 1}], got "
                    f"{self.skip_k_max}"
                )
            if self.skip_k_norm <= 0:
                raise ValueError(
                    f"skip_k_norm must be > 0, got {self.skip_k_norm}"
                )
            if action_scales is None or len(action_scales) != 3:
                raise ValueError(
                    "skip_head requires action_scales (3 floats, = "
                    "data.action_scales) to unscale the action rows before "
                    f"composition, got {action_scales!r}"
                )
            self.register_buffer(
                "action_scales",
                torch.tensor([float(v) for v in action_scales], dtype=torch.float32),
                persistent=False,  # config-derived: never in the state_dict
            )
            from models.denoise_heads import CrossAttnDecoderHead, SkipCond

            # Built under a forked CPU RNG so that turning the skip head on
            # does not shift the global stream that the modules constructed
            # after this block (a_in, timestep, the trunk) draw from: a model
            # with and without the skip head gets the same trunk init from the
            # same seed. This holds for the init
            # only: in training the skip block's own draws advance the global
            # stream. devices=[]: instantiate runs on CPU.
            with torch.random.fork_rng(devices=[]):
                self.skip_cond = SkipCond(width=int(z_head_width), action_dim=3)
                if self.skip_head == "separate":
                    self.skip_head_net = CrossAttnDecoderHead(
                        trunk_dim=dim,
                        data_dim=self.encoder_out_dim,
                        width=int(z_head_width),
                        depth=int(self.skip_head_depth),
                        n_heads=int(z_head_heads),
                        kernel=max(identity_ds, 1),
                        patches_per_side=H,
                        qk_norm=bool(
                            qk_norm if z_head_qk_norm is None else z_head_qk_norm
                        ),
                        patch_w=W,
                        cam_row_stride=self.rope_cam_row_stride,
                    )
                if self.z_head_action_cond:
                    # Continues the forked stream (so its init differs from
                    # skip_cond's) and leaves the global stream untouched.
                    self.own_cond = SkipCond(width=int(z_head_width), action_dim=3)
        elif self.skip_head != "none" and self.skip_cond_type == "k_only":
            # ----- k_only skip head (action-free) ------------------------- #
            # The composed head's slot geometry with the condition reduced to
            # k: anchor m = frame m (m = 0..T−2) reads R's trunk output of its
            # own block, the target is z_clean[m + k]. joint / C = 1 is checked
            # above.
            if self.skip_head != "separate":
                raise ValueError(
                    "skip_cond_type='k_only' requires skip_head='separate' "
                    "(the shared head's own-frame call carries the composed "
                    f"(k=0, A=0) cond), got {self.skip_head!r}"
                )
            if z_head_type != "xattn":
                raise ValueError(
                    "skip_head requires z_head_type='xattn' (the skip head is "
                    f"a CrossAttnDecoderHead), got {z_head_type!r}"
                )
            if two_pass_impl != "replica" or context_mode != "teacher_forcing":
                raise ValueError(
                    "skip_head requires two_pass_impl='replica' and "
                    "context_mode='teacher_forcing' (the head reads the R "
                    "stream's per-frame trunk output against a clean context)"
                )
            if self.context_dropout_prob > 0.0:
                raise ValueError(
                    "skip_head is incompatible with context_dropout_prob > 0 — "
                    "the anchor memory would be trained on dropped context"
                )
            if self.transition_type != "mot":
                raise ValueError(
                    "skip_cond_type='k_only' requires transition_type='mot' "
                    f"(the only transition it is verified on), got "
                    f"{self.transition_type!r}"
                )
            # z_objective='regression': the skip head is deterministic too, as
            # for the composed head. Its query is the blank (zero) token at
            # tau' = 1 (no tau' / eps' draw) and loss_skip = exact
            # MSE(x_hat, z_{m+k}) under the forced uniform_x
            # (_skip_k_only_loss). Anchor m reads R's blank z_m row (clean
            # context z_{<m}); anchor 0 has no context.
            if self.far_goal_prob > 0.0:
                raise ValueError(
                    "skip_cond_type='k_only' has in-window targets only "
                    f"(far_goal_prob must be 0, got {self.far_goal_prob})"
                )
            if not 1 <= self.skip_k_max <= self.num_frames - 1:
                raise ValueError(
                    f"skip_k_max must be in [1, {self.num_frames - 1}], got "
                    f"{self.skip_k_max}"
                )
            if self.skip_k_norm <= 0:
                raise ValueError(
                    f"skip_k_norm must be > 0, got {self.skip_k_norm}"
                )
            from models.denoise_heads import CrossAttnDecoderHead, SkipKCond

            # Same init rule as the composed block: a forked CPU RNG keeps the
            # trunk / timestep init equal to a skip_head=none model.
            with torch.random.fork_rng(devices=[]):
                self.skip_cond = SkipKCond(width=int(z_head_width))
                self.skip_head_net = CrossAttnDecoderHead(
                    trunk_dim=dim,
                    data_dim=self.encoder_out_dim,
                    width=int(z_head_width),
                    depth=int(self.skip_head_depth),
                    n_heads=int(z_head_heads),
                    kernel=max(identity_ds, 1),
                    patches_per_side=H,
                    qk_norm=bool(
                        qk_norm if z_head_qk_norm is None else z_head_qk_norm
                    ),
                    n_cameras=n_cam,
                    patch_w=W,
                    cam_row_stride=self.rope_cam_row_stride,
                )
        elif self.skip_head != "none":
            # ----- action_seq skip head (manipulation) -------------------- #
            # The anchor memory is R's trunk output of a clean-context
            # teacher-forcing replica forward, the head is a
            # CrossAttnDecoderHead, the condition is the clean action chunks of
            # the batch. Any transition / block_layout / frames_per_block /
            # camera count / τ_a sampler; no action_scales.
            # two_pass_training is not checked here: loss_skip reaches the
            # encoder only through G's K/V of earlier chunks under
            # two_pass_training=true (required whenever an EMA target is
            # attached). With two_pass_training=false R reads its own
            # undetached z_noisy, so loss_skip also reaches the encoder through
            # the anchor's own chunk.
            if self.skip_head != "separate":
                raise ValueError(
                    "skip_cond_type='action_seq' requires skip_head='separate' "
                    "(the shared head's own-frame call carries the composed "
                    f"(k=0, A=0) cond), got {self.skip_head!r}"
                )
            if z_head_type != "xattn":
                raise ValueError(
                    "skip_head requires z_head_type='xattn' (the skip head is "
                    f"a CrossAttnDecoderHead), got {z_head_type!r}"
                )
            if two_pass_impl != "replica" or context_mode != "teacher_forcing":
                raise ValueError(
                    "skip_head requires two_pass_impl='replica' and "
                    "context_mode='teacher_forcing' (the head reads the R "
                    "stream's per-frame trunk output against a clean context)"
                )
            # z_objective='regression' is allowed: this skip head is its own
            # flow-matching head (its τ' / ε' draws, its own noised target x');
            # only its anchor memory changes (R's blank z rows instead of noisy
            # ones). Pair it with pin_z0_clean (anchor 0 otherwise reads a
            # blank with no context) and skip_tau_weighting='flow' (regression
            # forces tau_weighting='uniform_x', which would move loss_skip to
            # x-space).
            if self.context_dropout_prob > 0.0:
                raise ValueError(
                    "skip_head is incompatible with context_dropout_prob > 0 — "
                    "the anchor's visible clean frames (ell) are fixed by the "
                    "replica mask, not by a dropped context"
                )
            if self.action_free:
                raise ValueError(
                    "skip_cond_type='action_seq' requires action tokens "
                    "(action_dim > 0): the condition IS the action sequence"
                )
            if self.skip_anchors not in ("all", "block_last"):
                raise ValueError(
                    f"skip_anchors must be 'all' or 'block_last', got "
                    f"{self.skip_anchors!r}"
                )
            if self.skip_far_max < 1:
                raise ValueError(f"skip_far_max must be >= 1, got {self.skip_far_max}")
            if self.skip_cond_width <= 0 or self.skip_cond_layers < 1:
                raise ValueError(
                    "skip_cond_width must be > 0 and skip_cond_layers >= 1, got "
                    f"{self.skip_cond_width} / {self.skip_cond_layers}"
                )
            T_, C_ = self.num_frames, self.frames_per_block
            # chunk(t) = 0 for t = 0 else (t−1)//C + 1 (the block-id rule);
            # ell(t) = 0 for t = 0 else C·((t−1)//C) — the last clean frame
            # R's rows of chunk(t) see (G blocks < chunk(t)).
            frame_chunk = [0] + [(t - 1) // C_ + 1 for t in range(1, T_)]
            if self.skip_anchors == "all":
                anchors = list(range(T_))
            else:
                anchors = [0] + [
                    t for t in range(1, T_) if t % C_ == 0 or t == T_ - 1
                ]
            ell = [0 if t == 0 else C_ * ((t - 1) // C_) for t in anchors]
            # Non-persistent (config-derived): the state_dict is unchanged.
            self.register_buffer(
                "skip_anchor_frames", torch.tensor(anchors, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "skip_anchor_ell", torch.tensor(ell, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "skip_anchor_chunk",
                torch.tensor([frame_chunk[t] for t in anchors], dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "skip_frame_chunk", torch.tensor(frame_chunk, dtype=torch.long),
                persistent=False,
            )
            from models.denoise_heads import CrossAttnDecoderHead, SkipActionCond

            # Same init rule as the composed block above: a forked CPU RNG
            # keeps the trunk / a_in / timestep init equal to a skip_head=none
            # model.
            with torch.random.fork_rng(devices=[]):
                self.skip_cond = SkipActionCond(
                    chunk_dim=self.action_chunk_size * self.action_dim,
                    n_slots=(T_ - 1) + self.skip_far_max,
                    width=self.skip_cond_width,
                    depth=self.skip_cond_layers,
                    n_heads=8,
                    out_dim=int(z_head_width),
                )
                self.skip_head_net = CrossAttnDecoderHead(
                    trunk_dim=dim,
                    data_dim=self.encoder_out_dim,
                    width=int(z_head_width),
                    depth=int(self.skip_head_depth),
                    n_heads=int(z_head_heads),
                    kernel=max(identity_ds, 1),
                    patches_per_side=H,
                    qk_norm=bool(
                        qk_norm if z_head_qk_norm is None else z_head_qk_norm
                    ),
                    n_cameras=n_cam,
                    patch_w=W,
                    cam_row_stride=self.rope_cam_row_stride,
                )
        if self.z_head_action_cond and self.own_cond is None:
            # skip_head='none': no skip block ran; build alone under fork_rng
            # for the same init reason.
            from models.denoise_heads import SkipCond

            with torch.random.fork_rng(devices=[]):
                self.own_cond = SkipCond(width=int(z_head_width), action_dim=3)

        # Action-token IO width: action_dim + state_dim (state channels are
        # part of the same flow-matching vector; see the state_dim arg note).
        self.a_io_dim = self.action_dim + self.state_dim
        if self.state_dim > 0:
            self.register_buffer("state_lo", torch.zeros(self.state_dim))
            self.register_buffer("state_hi", torch.zeros(self.state_dim))
            self._state_norm_ready = False
        # Action residual width: dim, except the Wan transition whose action
        # tower may be narrower (OpenWAM: 1024 vs 3072). The a rows are then
        # zero-padded to dim in the interleaved sequence (_a_embed pads,
        # _a_project slices); layout, masks and loss slices are unchanged.
        self.a_dim = int(dim)
        if self.transition_type == "wan" and wan_a_dim is not None:
            self.a_dim = int(wan_a_dim)
            if not 0 < self.a_dim <= int(dim):
                raise ValueError(f"wan_a_dim must be in (0, dim={dim}], got {wan_a_dim}")
        if self.action_free:
            # No action IO modules; _a_embed/_a_project produce the zero-width
            # tensors the shared paths expect.
            self.a_in = None
            self.a_head = None
        else:
            self.a_in = nn.Linear(self.a_io_dim, self.a_dim)
            # tau_a_sampler='clean': nothing reads an action prediction, so
            # the head is not built; without a gradient it would fail under
            # DDP find_unused_parameters=False. ``_a_project`` returns the
            # zero-width tensor and ``_a_velocity`` passes it through.
            self.a_head = None if self.tau_a_clean else nn.Linear(self.a_dim, self.a_io_dim)

        self.lang_norm = None
        self.lang_proj = None
        self.lang_null = None
        self.lang_tok_norm = None
        self.lang_tok_in = None
        self.lang_null_tok = None
        if self.transition_type == "flowwm":
            raise NotImplementedError("transition_type='flowwm' is not part of this release")
        elif self.transition_type == "wan":
            from models.wan import WanSinusoid, WanTransition

            # Wan's sinusoid of t = 1000·τ; time_embedding / time_projection
            # live in the transition (fp32). No language module on DPCModel:
            # the raw cache tokens go straight to the transition's
            # text_embedding (lang_cond="xattn"), a zero context under "none".
            self.timestep = WanSinusoid(int(wan_freq_dim))
            head_dim = int(wan_head_dim) if wan_head_dim is not None else dim // n_heads
            if head_dim * n_heads != dim and wan_head_dim is None:
                raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads}) or set wan_head_dim")
            self.transition = WanTransition(
                dim=dim,
                n_heads=n_heads,
                head_dim=head_dim,
                ffn_dim=int(wan_ffn_dim) if wan_ffn_dim is not None else dim * ffn_mult,
                n_layers=n_layers,
                text_dim=self.lang_dim if self.lang_cond == "xattn" else max(int(lang_dim), 1),
                n_z_per_frame=N,
                rope_grid=self.latent_spec.rope_grid,
                action_chunk=K,
                has_a=not self.action_free,
                a_dim=self.a_dim,
                a_ffn_dim=int(wan_a_ffn_dim) if wan_a_ffn_dim is not None else self.a_dim * ffn_mult,
                freq_dim=int(wan_freq_dim),
                eps=float(wan_eps),
                max_frames=max(T, 1024),
                rope_theta=float(wan_rope_theta),
                residual_dtype=str(wan_residual_dtype),
                init=str(wan_init),
                cam_rows=None if self.rope_cam_row_stride is None else H // identity_ds,
                cam_row_stride=None if self.rope_cam_row_stride is None else self.rope_cam_row_stride // identity_ds,
            )
        else:
            # Per-token timestep embedding for AdaLN-zero.
            self.timestep = TimestepEmbedder(t_emb_dim)
            # Language → the same t_emb_dim space, added to every τ embedding
            # (see lang_cond above). Registered only when on, so that strict
            # state_dict loads of models without language keep working.
            if self.lang_cond in ("adaln", "incontext"):
                self.lang_norm = nn.LayerNorm(self.lang_dim, elementwise_affine=False)
                self.lang_proj = nn.Sequential(
                    nn.Linear(self.lang_dim, t_emb_dim),
                    nn.SiLU(),
                    nn.Linear(t_emb_dim, t_emb_dim),
                )
                self.lang_null = nn.Parameter(torch.zeros(t_emb_dim))
            if self.lang_cond == "incontext":
                # Per-token path: encoder states → the transition width, fed
                # to the text tower. The null prefix token is a learned vector
                # with a small random init (an all-zero token would be
                # RMSNorm'd to zero and carry nothing).
                self.lang_tok_norm = nn.LayerNorm(self.lang_dim, elementwise_affine=False)
                self.lang_tok_in = nn.Linear(self.lang_dim, dim)
                self.lang_null_tok = nn.Parameter(torch.randn(dim) * 0.02)
                if self.lang_text_padding == "static":
                    # Learned pad token for the slots beyond a sample's
                    # instruction; registered only under "static".
                    self.lang_pad_tok = nn.Parameter(torch.randn(dim) * 0.02)
                # Text RoPE positions: frame 0, slots after the z/a slots.
                Lt = self.lang_max_tokens
                pos_l = torch.zeros(Lt, 2, dtype=torch.long)
                pos_l[:, 1] = torch.arange(Lt) + N + K
                self.register_buffer("pos_ids_lang", pos_l, persistent=False)

            # 2D axial RoPE replaces an additive positional embedding. Slot axis
            # holds N z-slots [0, N) followed by K action-slots [N, N+K) (and
            # the L text slots [N+K, N+K+L) under incontext).
            self.transition = MixtureOfTransformers(
                dim=dim,
                n_heads=n_heads,
                hidden_dim=dim * ffn_mult,
                n_layers=n_layers,
                # Action-free: a plain single-tower transformer without
                # a-expert weights.
                n_modalities=1 if self.action_free else 2,
                t_emb_dim=t_emb_dim,
                max_t=T,
                max_j=max(N + K + self.lang_max_tokens, 1),
                qk_norm=qk_norm,
                qk_norm_cast_back=qk_norm_cast_back,
                text=self.lang_cond == "incontext",
                # "shared" drops the a-expert set and routes the a slices
                # through the z modules (rejected above when action-free,
                # which is already single-tower).
                action_expert=self.action_expert,
            )
        self.grad_checkpointing = bool(grad_checkpointing)

        if self.vicreg_weight > 0:
            self.vicreg = VICReg(
                var_weight=vicreg_var_weight,
                cov_weight=vicreg_cov_weight,
                var_target=vicreg_var_target,
            )
        else:
            self.vicreg = None

        if self.sigreg_weight > 0:
            self.sigreg = SIGReg(
                num_slices=sigreg_num_slices,
                knots=sigreg_knots,
                t_max=sigreg_t_max,
            )
        else:
            self.sigreg = None

        # Co-trained task hook. The head is constructed only when the hook is
        # on, so hook-off checkpoints keep their state_dict unchanged.
        self.task_hook_weight = float(task_hook_weight)
        self.task_hook_gamma = float(task_hook_gamma)
        self.task_hook_weight_det = float(task_hook_weight_det)
        self.task_hook_weight_depth = float(task_hook_weight_depth)
        self.task_hook_weight_recon = float(task_hook_weight_recon)
        if task_hook_gate not in ("mean", "per_sample"):
            raise ValueError(
                f"task_hook_gate must be 'mean' | 'per_sample', got "
                f"{task_hook_gate!r}"
            )
        self.task_hook_gate = str(task_hook_gate)
        self.task_hook_gate_normalize = bool(task_hook_gate_normalize)
        self._hook_gate_norm = 1.0  # Z = E[(1−τ_z)^γ]; 1.0 in "mean" mode
        if self.task_hook_gate == "per_sample" and task_hook:
            if clean_context_prob > 0 or pin_z0_clean:
                raise ValueError(
                    "task_hook_gate='per_sample' with clean_context_prob>0 or "
                    "pin_z0_clean: the τ=0 pins are outside the sampler "
                    "marginal the analytic Z is computed over — the realized "
                    "dose would silently exceed the calibrated weight"
                )
            if z_objective != "regression" and self.task_hook_gamma > 0:
                # Z by 2^16-point midpoint quadrature over the τ_z sampler's
                # quantile map (exact for uniform).
                s = (torch.arange(65536, dtype=torch.float64) + 0.5) / 65536
                if tau_sampler in ("logit_normal", "shifted_logit_normal"):
                    tau_q = torch.sigmoid(
                        float(tau_logit_mean)
                        + float(tau_logit_std) * torch.special.ndtri(s)
                    )
                    if tau_sampler == "shifted_logit_normal":
                        tau_q = self._sd3_shift(tau_q, float(tau_shift_alpha))
                elif tau_sampler == "uniform":
                    tau_q = s
                elif tau_sampler == "shifted_uniform":
                    tau_q = self._sd3_shift(s, float(tau_shift_alpha))
                else:
                    raise ValueError(
                        "task_hook_gate='per_sample' has no Z quadrature for "
                        f"tau_sampler={tau_sampler!r}"
                    )
                self._hook_gate_norm = float(
                    (1.0 - tau_q).pow(self.task_hook_gamma).mean()
                )
                logger.info(
                    "task_hook_gate=per_sample: Z=E[(1-tau)^%g]=%.4e under "
                    "tau_sampler=%s (%s)",
                    self.task_hook_gamma, self._hook_gate_norm, tau_sampler,
                    "weights (1-tau)^gamma/Z, E[weight]=1"
                    if self.task_hook_gate_normalize
                    else "RAW weights (1-tau)^gamma, E[weight]=Z — dose w*Z",
                )
        if task_hook is True:  # back-compat: bool true = the bshapes hook
            task_hook = "bshapes"
        if not task_hook:
            self.task_hook_kind = None
        elif task_hook in ("bshapes", "waymo", "recon"):
            self.task_hook_kind = str(task_hook)
        else:
            raise ValueError(
                "task_hook must be false | 'bshapes' | 'waymo' | 'recon', "
                f"got {task_hook!r}"
            )
        if self.task_hook_kind is not None:
            if (
                getattr(encoder, "resampler_type", None) not in ("identity", "selfattn")
                or int(getattr(encoder, "num_cameras", 1)) != 1
            ):
                raise ValueError(
                    "task_hook requires the single-camera identity or "
                    "selfattn resampler (the task heads read the DINOv3 "
                    "patch lattice)"
                )
        # The hook always reads RAW-token-space x_pred ([B, T, N_raw, D]):
        # under identity_downsample > 1 the z_head unpatchifies back to raw
        # space, so the head geometry is ds-independent.
        if self.task_hook_kind == "bshapes":
            from models.heatmap_head import HeatmapLatentPredictor

            self.task_head = HeatmapLatentPredictor(
                input_dim=self.encoder_out_dim,
                hidden_dim=256,
                patch_size=int(encoder.patch_size),
                dropout=0.1,
            )
        elif self.task_hook_kind == "waymo":
            from models.waymo_heads import WaymoTaskHead

            self.task_head = WaymoTaskHead(input_dim=self.encoder_out_dim)
        elif self.task_hook_kind == "recon":
            from models.recon_head import LinearPatchDecoder

            # Linear per-token decoder onto the encoder input frame: the
            # target is encoder.preprocess(frames), so the head needs the
            # preprocess module and the patch geometry from the encoder.
            if not hasattr(encoder, "preprocess"):
                raise ValueError(
                    "task_hook='recon' needs an encoder with a .preprocess "
                    "module (the pixel target is the encoder's own input)"
                )
            self.task_head = LinearPatchDecoder(
                input_dim=self.encoder_out_dim,
                patch_size=int(encoder.patch_size),
            )
        else:
            self.task_head = None

        # Static sequence-layout tensors. Registered as non-persistent buffers so
        # they ride device transfers without being saved in checkpoints.
        layout = self._build_layout()
        z_idx, a_idx, block_ids, z_mask_static, a_mask_static, pos_ids = layout
        self.register_buffer("z_idx", z_idx, persistent=False)
        self.register_buffer("a_idx", a_idx, persistent=False)
        self.register_buffer("block_ids", block_ids, persistent=False)
        self.register_buffer("z_mask_static", z_mask_static, persistent=False)
        self.register_buffer("a_mask_static", a_mask_static, persistent=False)
        self.register_buffer("pos_ids", pos_ids, persistent=False)

        # action_expert="shared" AdaLN routing: the frame each action token
        # belongs to, in a_idx (compact) order, i.e. the row of ``t_emb_z``
        # that token's modulation comes from. Read off pos_ids[:, 0], which
        # equals the block id only under block_layout='joint'; empty when
        # action-free. ``_replica`` is its [G || R] twin, where t_emb_z is
        # cat([tau_z_G, tau_z_R]): R's action tokens must index T + t, not t,
        # or they would silently read G's rows.
        a_rows = pos_ids.index_select(0, a_idx)[:, 0].long()
        self.register_buffer("a_tau_rows", a_rows, persistent=False)
        self.register_buffer(
            "a_tau_rows_replica",
            torch.cat([a_rows, a_rows + self.num_frames]),
            persistent=False,
        )

        # Sub-block-local z/a indices for the AR-cache step
        # (``MoTBlock.forward_step``): the stepped tokens are laid out z-first
        # (n_f·N tokens) then a (n_a·K tokens), so the pair is
        # (arange(n_z), arange(n_z, n_z + n_a)), built once per (n_z, n_a,
        # device) in ``_step_local_idx``.
        N, K = self.num_z_per_frame, self.action_chunk_size
        self._step_idx_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

        # Fused single-pass two-pass layout. The sequence is [G || F]:
        #   G = the original interleaved (z_grad, a) tokens, [0, seq_len).
        #   F = appended z_frozen tokens, [seq_len, seq_len + T*N), in
        #       frame-major / slot-minor order (frame 0 slots 0..N-1, …).
        # ``z_idx_fused`` marks all z-modality positions (G's z AND all of F);
        # ``a_idx_fused`` is unchanged (G's a). Together they partition [0, S').
        # ``pos_ids_fused`` copies each F token's (frame, slot) from its G twin.
        # ``block_ids_fused`` assigns each F token its frame's z block id
        # (= the frame's chunk index under block_layout='joint').
        S = self.seq_len
        TN = T * N
        f_block_ids = torch.tensor(
            [self._block_of("z", t) for t in range(T)], dtype=torch.int32
        ).repeat_interleave(N)
        self.register_buffer(
            "z_idx_fused",
            torch.cat([z_idx, torch.arange(S, S + TN, dtype=torch.long)]),
            persistent=False,
        )
        self.register_buffer("a_idx_fused", a_idx.clone(), persistent=False)
        self.register_buffer(
            "pos_ids_fused",
            torch.cat([pos_ids, pos_ids.index_select(0, z_idx)], dim=0),
            persistent=False,
        )
        self.register_buffer(
            "block_ids_fused",
            torch.cat([block_ids, f_block_ids]),
            persistent=False,
        )

        # Replica two-pass layout (the paper method under teacher forcing). The
        # sequence is [G || R], total length 2S:
        #   G = the interleaved (z, a) sequence, [0, S). G attends only G,
        #       block-causally. It holds the clean context under teacher
        #       forcing, the noisy (z, a) under diffusion forcing.
        #   R = a full replica of the sequence, [S, 2S): per block i the tokens
        #       {z_i (detached input), a_{i-1}} (block 0 z-only). R block i
        #       attends G tokens of blocks ≤ i−1 (the grad-carrying conditioning
        #       path) plus its own R block; nothing attends into R. loss_z reads
        #       R's z outputs → ∂loss_z(frame i)/∂z_clean_i is exactly 0 (unlike
        #       fused/kv_cache, whose shared K/V include the own frame).
        # R twins share (frame, slot) pos_ids with their G counterparts.
        self.register_buffer(
            "z_idx_replica", torch.cat([z_idx, S + z_idx]), persistent=False,
        )
        self.register_buffer(
            "a_idx_replica", torch.cat([a_idx, S + a_idx]), persistent=False,
        )
        self.register_buffer(
            "pos_ids_replica", torch.cat([pos_ids, pos_ids], dim=0), persistent=False,
        )
        self.register_buffer(
            "block_ids_replica", torch.cat([block_ids, block_ids]), persistent=False,
        )

        self._block_mask_cache: dict[torch.device, object] = {}
        self._fused_block_mask_cache: dict[torch.device, object] = {}
        self._replica_block_mask_cache: dict[tuple, object] = {}  # (device, drop_h)
        # lang_text_padding="static": one static text-prefixed mask per
        # (builder, device[, drop_h]) — never rebuilt per batch.
        self._static_text_mask_cache: dict[tuple, object] = {}
        # EMA target encoder (trainer.target_encoder_decay), held in a plain
        # tuple so nn.Module.__setattr__ never registers it: the state_dict
        # keys, DDP's parameter set and .to()/.train() recursion do not change
        # and nothing is drawn from the RNG. Empty = no target (z_tgt is
        # z_clean). Set via set_target_encoder().
        self._target_enc: tuple = ()
        # Gram anchor (gram_anchor_weight > 0): the same tuple-holder rule as
        # ξ. Set via set_gram_anchor(); its weights are copied in place by the
        # trainer (refresh_gram_anchor), never reassigned.
        self._gram_anchor: tuple = ()

    # ----- activation checkpointing ----------------------------------------- #

    @property
    def grad_checkpointing(self) -> bool:
        return self.transition.grad_checkpointing

    @grad_checkpointing.setter
    def grad_checkpointing(self, value: bool) -> None:
        # The flag lives on the transition stack (the only module that
        # checkpoints); the property keeps ``model.grad_checkpointing = True``
        # working for callers that toggle it after construction.
        if (
            bool(value)
            and getattr(self, "transition_type", "mot") != "flowwm"
            and self.two_pass_training
            and self.two_pass_impl == "kv_cache"
        ):
            # forward_two_pass has no checkpoint branch (its prefill K/V must
            # persist across the decode pass), so reject instead of silently
            # doing nothing.
            raise ValueError(
                "grad_checkpointing is not wired for the kv_cache two-pass "
                "(reference impl) — use two_pass_impl='replica' or 'fused'"
            )
        self.transition.grad_checkpointing = bool(value)
        # Wide z-heads checkpoint their blocks under the same flag (their
        # per-raw-token activations are large). The thin linear head has
        # nothing to checkpoint. z_head_grad_checkpointing overrides the flag
        # for the heads only (None = follow the transition).
        if getattr(self, "z_head_type", "linear") != "linear":
            override = getattr(self, "z_head_grad_checkpointing", None)
            head_flag = bool(value) if override is None else bool(override)
            self.z_head.grad_checkpointing = head_flag
            if getattr(self, "skip_head_net", None) is not None:
                self.skip_head_net.grad_checkpointing = head_flag

    # ----- forward --------------------------------------------------------- #

    def _check_target_encoder(self) -> None:
        """``require_target_encoder``: a training forward needs ξ attached
        (``set_target_encoder``); eval / sampling never read it."""
        if self.training and self.require_target_encoder and not self._target_enc:
            raise ValueError(
                "require_target_encoder=true but no EMA target encoder is "
                "attached — set trainer.target_encoder_decay (train.py builds "
                "ξ and calls set_target_encoder); without it this config "
                "trains e2e on the online encoder, not the recipe"
            )

    def set_target_encoder(self, target: nn.Module | None) -> None:
        """Attach (``None``: detach) the EMA target encoder ξ = EMA(θ).

        With a target set, ``forward`` encodes the same (augmented) frames a
        second time under ``no_grad``, ``z_tgt = target(cam_frames)``, and
        ``z_tgt`` feeds everything on R's z stream: R's noised input
        (``z_noisy``, hence ``head_x`` / the wide heads / under ``joint`` the R
        action rows) and the loss_z target (``v_target_z`` / ``x_tgt``) plus
        ``xerr_tau_bin*``. The online ``z_clean`` keeps G's clean context (the
        only encoder-gradient route under replica + teacher forcing) and every
        z_clean meter (vicreg / sigreg, rep_spread, z_variance; the trainer's
        CKA reads the online backbone). Without a target, the target is the
        online latent with a stop-gradient. ``target_offset`` =
        rms(z_clean − z_tgt) / rms(z_tgt) is emitted in the loss dict whenever
        a target is set.

        The target is held in a tuple, not as a registered submodule, so
        ``state_dict()`` keys, strict loads and DDP's parameter set are
        unchanged; the trainer owns its update and checkpointing (utils.ema.
        build_target_encoder; train.py builds it before accelerator.prepare).
        """
        if target is None:
            self._target_enc = ()
            return
        if not (self.two_pass_training and self.two_pass_impl == "replica"):
            # With two_pass_training=false the undetached z_r = z_noisy is an
            # encoder-gradient route; built from a no-grad target it would
            # silently vanish. fused / kv_cache read z_noisy as the context.
            raise ValueError(
                "an EMA target encoder requires two_pass_training=true and "
                f"two_pass_impl='replica' (got two_pass_training="
                f"{self.two_pass_training}, two_pass_impl={self.two_pass_impl!r}): "
                "otherwise the stream the encoder gradient flows through is "
                "built from the no-grad target and the e2e route silently dies"
            )
        if getattr(self, "transition_type", "mot") == "flowwm":
            raise ValueError("an EMA target encoder is not wired for transition_type='flowwm'")
        if self.context_mode != "teacher_forcing" and self.context_tau_sampler != "uniform":
            # Tied diffusion forcing: G's z IS z_noisy (target-space, no grad).
            raise ValueError(
                "an EMA target encoder under context_mode='diffusion_forcing' "
                "needs context_tau_sampler='uniform' (G built from the online "
                "z_clean); the tied draw feeds G the target-space z_noisy and "
                "zeroes the encoder gradient"
            )
        if self.skip_head != "none" and self.skip_cond_type != "action_seq":
            # action_seq is supported: its targets (window and far latents) are
            # encoded by ξ through _encode_far / z_tgt.
            raise ValueError("an EMA target encoder is not wired for skip_head != 'none' "
                             "(the skip targets / anchor still read z_clean)")
        if getattr(self.encoder, "trainable_backbone", True) is False or not any(
            p.requires_grad for p in self.encoder.parameters()
        ):
            raise ValueError(
                "an EMA target encoder on a frozen encoder is pointless "
                "(EMA(θ) ≡ θ) — set model.encoder.trainable_backbone=true"
            )
        online = {p.data_ptr() for p in self.encoder.parameters()}
        for p in target.parameters():
            if p.data_ptr() in online:
                raise ValueError("the target encoder shares storage with the online "
                                 "encoder — pass a copy (utils.ema.build_target_encoder)")
            if p.requires_grad:
                raise ValueError("target encoder parameters must have requires_grad=False "
                                 "(utils.ema.build_target_encoder freezes them)")
        for name, m in target.named_modules():
            if "forward" in m.__dict__:
                # Backbone checkpointing (_wrap_blocks_with_checkpoint) sets
                # blk.forward to a closure over the original block's bound
                # forward; deepcopy copies functions by reference, so the copy
                # would silently compute with the online weights.
                raise ValueError(
                    f"target encoder module {name!r} carries an instance-level "
                    "forward (model.encoder.backbone_grad_checkpointing=true "
                    "wraps blk.forward with a closure bound to the ORIGINAL "
                    "block — a deepcopy would run the online weights); "
                    "not wired with backbone remat"
                )
        self._target_enc = (target,)

    def set_gram_anchor(self, anchor: nn.Module | None) -> None:
        """Attach (``None``: detach) the frozen Gram anchor encoder
        (``gram_anchor_weight > 0``): a ``DPCEncoder`` copy whose
        ``frame_features`` are the Gram loss's target. Held in a tuple like ξ
        (no state_dict key, no DDP parameter); the trainer builds it as a copy
        of ξ after auto-resume and re-copies ξ into it in place every
        ``trainer.gram_anchor_every`` steps (``refresh_gram_anchor``)."""
        if anchor is None:
            self._gram_anchor = ()
            return
        if self.gram_anchor_weight <= 0.0:
            raise ValueError("set_gram_anchor needs gram_anchor_weight > 0")
        if not getattr(self.encoder, "trainable_backbone", False):
            raise ValueError("Gram anchoring on a frozen encoder is pointless — set "
                             "model.encoder.trainable_backbone=true")
        online = {p.data_ptr() for p in self.encoder.parameters()}
        for p in anchor.parameters():
            if p.data_ptr() in online:
                raise ValueError("the Gram anchor shares storage with the online encoder — pass a copy")
            if p.requires_grad:
                raise ValueError("Gram anchor parameters must have requires_grad=False")
        if not hasattr(anchor, "frame_features"):
            raise ValueError(f"the Gram anchor must be a DPCEncoder (has no frame_features): {type(anchor).__name__}")
        self._gram_anchor = (anchor,)

    @torch.no_grad()
    def refresh_gram_anchor(self, source: nn.Module) -> None:
        """Copy ``source``'s parameters and buffers (ξ's module) into the Gram
        anchor in place, so a compiled graph that captured these tensors reads
        the new values without a recompile."""
        if not self._gram_anchor:
            raise RuntimeError("refresh_gram_anchor: no Gram anchor attached")
        dst = self._gram_anchor[0]
        dp, sp = list(dst.parameters()), list(source.parameters())
        db, sb = list(dst.buffers()), list(source.buffers())
        if len(dp) != len(sp) or len(db) != len(sb):
            raise RuntimeError(f"Gram anchor / source mismatch: {len(dp)}/{len(sp)} params, {len(db)}/{len(sb)} buffers")
        for d, s_ in zip(dp + db, sp + sb):
            if d.shape != s_.shape:
                raise RuntimeError(f"Gram anchor / source shape mismatch {tuple(d.shape)} vs {tuple(s_.shape)}")
            d.copy_(s_)

    def _far_frames(
        self, skip_video: dict[str, torch.Tensor], cam_names: tuple[str, ...]
    ) -> list[torch.Tensor]:
        """The loader's far clips ``{cam: [B, E, g, 3, H, W]}`` as one
        ``[B, E·g, 3, H, W]`` clip per camera (the encoder's input contract),
        cameras in ``self.cameras`` order. ``g`` must be the target encoder's
        temporal group: the pooled far latent e must be exactly the mean of
        its g raw frames, so a loader/encoder group mismatch is refused here."""
        g_enc = int(getattr(self.encoder, "temporal_group", 1) or 1)
        out = []
        for name in cam_names:
            x = skip_video[name]
            if x.dim() != 6:
                raise ValueError(
                    f"skip_video[{name!r}] must be [B, E, g, 3, H, W], got "
                    f"{tuple(x.shape)}"
                )
            if int(x.shape[2]) != g_enc:
                raise ValueError(
                    f"skip_video[{name!r}] holds g={int(x.shape[2])} raw frames per "
                    f"far latent but the encoder's temporal_group is {g_enc}: "
                    "data.skip_group must equal model.encoder.temporal_group"
                )
            out.append(x.reshape(x.shape[0], x.shape[1] * x.shape[2], *x.shape[3:]))
        return out

    def _encode_far(
        self, far_frames: list[torch.Tensor], ref: torch.Tensor
    ) -> torch.Tensor:
        """Encode the far clips ``[B, E·g, 3, H, W]`` (one per camera) to the
        far latents ``[B, E, N_raw, D]``, the action_seq skip targets.

        Encoder = ξ (``set_target_encoder``) when set, else the online
        encoder; ``no_grad`` either way (targets are always detached). The clip
        is prefixed with a dummy raw frame (a copy of its first frame) so that
        ``T_raw = 1 + E·g`` satisfies the causal-pool rule; latent 0 (the
        dummy) is dropped, and latent e (e ≥ 1) is the mean of far latent e's
        own g raw frames. This is the window rule for z_t (t ≥ 1), so far and
        window targets are in one space.
        The result takes ``ref``'s dtype (``z_tgt``)."""
        enc = self._target_enc[0] if self._target_enc else self.encoder
        clips = [torch.cat([x[:, :1], x], dim=1) for x in far_frames]
        with torch.no_grad():
            z = enc(clips)                                  # [B, 1 + E, N_raw, D]
        return z[:, 1:].detach().to(ref.dtype)

    def _draw_context_tau(
        self, B: int, T: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """τ_G for the decoupled replica G draw (``context_tau_sampler``):
        U(0, ``context_tau_max``), one value per frame, or one per
        ``frames_per_block`` chunk under ``tau_per_chunk`` (frame 0 its own
        slot, frame t ≥ 1 → chunk (t−1)//C + 1, the τ_z rule), expanded to
        ``[B, T]``. ``pin_z0_clean`` zeroes the frame-0 column after the draw
        (the RNG stream is untouched), so G's z_0 input is ``z_clean[:, 0]``
        exactly, like R's frame-0 pin: the observed frame is clean on both
        streams, as at sampling."""
        if self.tau_per_chunk:
            n_chunks = -(-(T - 1) // self.frames_per_block)
            tau = torch.rand(B, 1 + n_chunks, device=device, dtype=dtype)
            t_idx = torch.arange(T, device=device)
            frame_chunk = torch.where(
                t_idx == 0, torch.zeros_like(t_idx), (t_idx - 1) // self.frames_per_block + 1
            )
            tau = tau[:, frame_chunk]
        else:
            tau = torch.rand(B, T, device=device, dtype=dtype)
        if self.context_tau_max != 1.0:
            tau = tau * self.context_tau_max
        if self.pin_z0_clean:
            tau = tau.clone()
            tau[:, 0] = 0.0
        return tau

    def forward(
        self,
        video: dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
        # Loader-provided per-dim action loss mask, bool [B, L, action_dim]
        # (data.lerobot_mixture). None → every dim supervised.
        action_mask: torch.Tensor | None = None,
        # Task-hook labels. Explicit kwargs on purpose: ``**_`` swallows
        # unknown batch keys, so a missing label key would fail silently; the
        # hook instead raises when it is on and its labels are absent.
        # bshapes: int16 [B, T, 2] (x, y) centers. waymo: padded float32
        # [B, T, M, 5] boxes (512 space) + int64 [B, T] counts + float32
        # [B, T, 256, 256] depth (meters).
        square_center: torch.Tensor | None = None,
        circle_center: torch.Tensor | None = None,
        boxes: torch.Tensor | None = None,
        boxes_count: torch.Tensor | None = None,
        depth: torch.Tensor | None = None,
        # Optional loader-built dense CenterNet targets (data.det_targets_grid;
        # dict of [B, T, ...] tensors). Same values as the in-forward build; it
        # only saves main-process time.
        det_targets: dict[str, torch.Tensor] | None = None,
        # Language: loader-emitted pooled text embedding fp16 [B, lang_dim] +
        # validity [B] (data/lang_cache.py), required under "adaln" /
        # "incontext". "incontext" and "xattn" also require the per-token
        # states ``lang_tokens`` fp16 [B, lang_max_tokens, lang_dim] +
        # ``lang_mask``. Ignored under lang_cond="none".
        lang_pooled: torch.Tensor | None = None,
        lang_valid: torch.Tensor | None = None,
        lang_tokens: torch.Tensor | None = None,
        lang_mask: torch.Tensor | None = None,
        # OpenWAM proprio token (lang_proprio_dim > 0): fp32 [B, lang_proprio_dim]
        # from the loader (data.proprio_token); required when the module exists.
        lang_proprio: torch.Tensor | None = None,
        # Proprio mask (lang_proprio_mask=true): bool [B, lang_proprio_dim]
        # from the loader (data.proprio_token=u80); required under the flag,
        # ignored without it.
        lang_proprio_mask: torch.Tensor | None = None,
        # Far-goal skip targets of the composed head (data.extra_goal_frames >
        # 0). Explicit kwargs for the same reason as the task-hook labels:
        # far_goal_prob > 0 raises below when they are absent. extra_video:
        # uint8 [B, E, 3, S, S] (or a dict keyed by camera); extra_disp:
        # float32 [B, T, E, 3] unscaled body-frame displacement from each
        # window frame to each extra frame; extra_k: int64 [B, E] offset past
        # the window's last frame; extra_valid: bool [B, E].
        extra_video: dict[str, torch.Tensor] | torch.Tensor | None = None,
        extra_disp: torch.Tensor | None = None,
        extra_k: torch.Tensor | None = None,
        extra_valid: torch.Tensor | None = None,
        # action_seq skip targets (data.skip_far_frames > 0). skip_video:
        # {camera: uint8 [B, E, g, 3, H, W]}, per far latent its g raw frames;
        # skip_action: float32 [B, K·J, action_dim] far action rows (the
        # window's action columns, steps clipped to the episode);
        # skip_action_valid: bool [B, K·J] (informational; a valid far latent's
        # rows are all real); skip_j: int64 [B, E] far offset 1..J (0 invalid);
        # skip_valid: bool [B, E]; frame_valid: bool [B, T] window latent real
        # (tail_pad), also required by mask_padded_latents.
        skip_video: dict[str, torch.Tensor] | None = None,
        skip_action: torch.Tensor | None = None,
        skip_action_valid: torch.Tensor | None = None,
        skip_j: torch.Tensor | None = None,
        skip_valid: torch.Tensor | None = None,
        frame_valid: torch.Tensor | None = None,
        # Gram anchoring: the loader's camera-slot validity, bool [B, n_views]
        # (data.lerobot_mixture); required when gram_anchor_weight > 0 (a
        # missing slot's black frames are kept out of the Gram loss), ignored
        # otherwise.
        view_valid: torch.Tensor | None = None,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        if not video:
            raise ValueError("video dict is empty")
        ref = next(iter(video.values()))
        B = ref.shape[0]
        device = ref.device
        T = self.num_frames
        lang_c, text = self._lang_cond(
            lang_pooled, lang_valid, B, device, strict=True,
            lang_tokens=lang_tokens, lang_mask=lang_mask, lang_proprio=lang_proprio,
            lang_proprio_mask=lang_proprio_mask,
        )

        # ---- 1) encode video to latent tokens (encoder grad ON) -----------
        cam_names = self.cameras or tuple(video.keys())
        cam_frames = [video[name] for name in cam_names]
        # action_seq: the far latents' raw frames go through the same
        # augmentation factors as the window frames, but are encoded apart
        # (_encode_far), so the window's z_clean / z_tgt do not change.
        aseq = self.skip_head != "none" and self.skip_cond_type == "action_seq"
        far_frames: list[torch.Tensor] | None = None
        if aseq:
            if frame_valid is None:
                raise ValueError(
                    "skip_cond_type='action_seq' but frame_valid is absent from "
                    "the batch — set data.skip_far_frames >= 1 (the loudness "
                    "guard for the **_-swallowed-key trap)"
                )
            if self.far_goal_prob > 0.0 and (
                skip_video is None or skip_action is None
                or skip_j is None or skip_valid is None
            ):
                raise ValueError(
                    "far_goal_prob > 0 under skip_cond_type='action_seq' but "
                    "skip_video/skip_action/skip_j/skip_valid are absent from "
                    "the batch — set data.skip_far_frames >= 1"
                )
            if skip_video is not None:
                far_frames = self._far_frames(skip_video, cam_names)
        # mask_padded_latents: check before the encode. T is z's latent count
        # (the encoder output is checked against it below).
        if self.mask_padded_latents:
            if frame_valid is None:
                raise ValueError(
                    "mask_padded_latents=true but the batch has no `frame_valid` "
                    "(the tail-padding loader emits it; the **_-swallowed-key "
                    "guard)"
                )
            if tuple(frame_valid.shape) != (B, T):
                raise ValueError(
                    f"frame_valid must be [B, T_lat] = [{B}, {T}], got "
                    f"{tuple(frame_valid.shape)}"
                )
        self._check_target_encoder()
        if self.training and self.random_crop_scale is not None:
            # Train-only crop-resize: one crop per (sample, camera), shared by
            # the window and that camera's far frames (before the jitter:
            # geometric, then photometric); frames leave as float.
            cam_frames, far_frames = crop_resize_frames(cam_frames, self.random_crop_scale, far_frames)
        if self.training and self.color_jitter is not None:
            # Train-only augmentation (one factor set per sample, shared by
            # every frame and camera); frames leave as float in [0, 1].
            if far_frames is None:
                cam_frames = color_jitter_frames(cam_frames, self.color_jitter)
            else:
                # The same draw + op as color_jitter_frames, with the factors
                # reused on every far clip. The far clips are never
                # concatenated along T, so the window frames stay equal to a
                # run without the skip head (a per-shape reduction could move
                # their last bit).
                factors = color_jitter_factors(B, self.color_jitter, device)
                cam_frames = [apply_color_jitter(x, factors) for x in cam_frames]
                far_frames = [apply_color_jitter(x, factors) for x in far_frames]
        gram_on = self.training and self.gram_anchor_weight > 0.0
        if gram_on:
            # Gram anchoring: the per-camera per-raw-frame features z is pooled
            # from (with grad) are the Gram loss's student.
            z_clean, gram_student = self.encoder(cam_frames, return_frame_feats=True)
        else:
            z_clean = self.encoder(cam_frames)  # [B, T, N_raw, encoder_out_dim]
        # R-stream / loss_z-target source (set_target_encoder). With an EMA
        # target ξ: the same augmented frames through ξ under no_grad (no RNG
        # drawn). Without one: z_clean itself, undetached, because the
        # single-pass, fused, kv_cache and diffusion-forcing paths read z_noisy
        # with grad; the target sites below keep their explicit .detach().
        if self._target_enc:
            with torch.no_grad():
                z_tgt = self._target_enc[0](cam_frames)
            if z_tgt.shape != z_clean.shape or z_tgt.dtype != z_clean.dtype:
                raise RuntimeError(
                    f"target encoder output {tuple(z_tgt.shape)}/{z_tgt.dtype} != "
                    f"online {tuple(z_clean.shape)}/{z_clean.dtype}"
                )
        else:
            z_tgt = z_clean
        loss_gram: torch.Tensor | None = None
        if gram_on:
            if not self._gram_anchor:
                raise RuntimeError(
                    "gram_anchor_weight > 0 but no Gram anchor is attached (the "
                    "trainer builds it from ξ after auto-resume: set_gram_anchor)"
                )
            if view_valid is None or tuple(view_valid.shape) != (B, len(cam_frames)):
                raise ValueError(
                    f"gram_anchor_weight > 0 needs the batch's view_valid [B, n_cam] = "
                    f"[{B}, {len(cam_frames)}], got "
                    f"{None if view_valid is None else tuple(view_valid.shape)}"
                )
            with torch.no_grad():
                gram_target = self._gram_anchor[0].frame_features(cam_frames)
            T_raw = cam_frames[0].shape[1]
            gram_w = [view_valid[:, i].to(torch.float32).repeat_interleave(T_raw)
                      for i in range(len(cam_frames))]
            loss_gram = gram_anchor_loss(gram_student, gram_target, gram_w)
            gram_student = gram_target = None
        # action_seq far latents: a separate no-grad pass through the
        # target-space encoder (ξ when set, else the online encoder),
        # [B, E, N_raw, D], detached. None when the loader sent no far keys.
        z_far: torch.Tensor | None = None
        if far_frames is not None:
            z_far = self._encode_far(far_frames, z_tgt)
            # Drop the augmented float far clips: they are never read again and
            # would add to the trunk forward's peak memory.
            far_frames = None
        self._check_latent_frames(z_clean, cam_frames[0].shape[1])
        N_raw = int(self.encoder.num_query_tokens)
        if z_clean.shape[1] != T or z_clean.shape[2] != N_raw:
            raise ValueError(
                f"Encoder output {tuple(z_clean.shape)} does not match (B, T, N_raw, d) = "
                f"(*, {T}, {N_raw}, {self.encoder_out_dim})"
            )

        # ---- 2) action chunks aligned to video stride --------------------
        n_steps = self.n_action_steps
        K = self.action_chunk_size
        if self.action_free:
            # Zero-width placeholders keep every shared code path intact:
            # a_in/a_head map 0-width tokens, the layout holds no a slots, and
            # loss_a is skipped below. A provided ``action`` is ignored.
            a_clean = z_clean.new_zeros(B, n_steps, 0, 0)
        else:
            if action is None:
                raise ValueError("action is required (action_dim > 0)")
            needed = n_steps * K
            if action.shape[1] < needed:
                raise ValueError(
                    f"action sequence length {action.shape[1]} < required {needed} "
                    f"(n_action_steps={n_steps} × action_chunk_size={K})"
                )
            a_clean = (
                action[:, :needed].float().reshape(B, n_steps, K, self.action_dim)
            )
        if self.state_dim > 0:
            a_clean = torch.cat([a_clean, self._state_tokens(state, B)], dim=-1)
        a_mask: torch.Tensor | None = None
        if not self.action_free:
            if action_mask is None and self.require_action_mask:
                raise ValueError(
                    "require_action_mask=true but the batch has no `action_mask` "
                    "(data.lerobot_mixture emits it; the **_-swallowed-key guard)"
                )
            if action_mask is not None:
                if action_mask.shape[1] < needed or action_mask.shape[-1] != self.action_dim:
                    raise ValueError(
                        f"action_mask must be [B, >={needed}, {self.action_dim}], "
                        f"got {tuple(action_mask.shape)}"
                    )
                a_mask = action_mask[:, :needed].reshape(B, n_steps, K, self.action_dim).to(torch.bool)
                if self.state_dim > 0:
                    if self.mask_padded_latents:
                        # A padded action row (all-False in the loader's
                        # action_mask) takes its state channels out of loss_a
                        # with it: its state is an input only. A real row with
                        # no live action dim would lose them too.
                        st_mask = a_mask.any(dim=-1, keepdim=True).expand(
                            B, n_steps, K, self.state_dim
                        )
                    else:  # state channels are always supervised
                        st_mask = a_mask.new_ones(B, n_steps, K, self.state_dim)
                    a_mask = torch.cat([a_mask, st_mask], dim=-1)

        # ---- 3) flow-matching timesteps -----------------------------------
        # τ_z: per frame (broadcast across N z-tokens of that frame).
        # τ_a: independent per chunk-action token, from ``tau_a_sampler``.
        # τ_z and τ_a are independent draws, so every inference grid pairing is
        # in-distribution. tau_per_chunk: one draw per frames_per_block chunk
        # on each stream, expanded over the chunk's frames / action tokens.
        n_chunks = -(-(T - 1) // self.frames_per_block)
        shape_z = (B, 1 + n_chunks) if self.tau_per_chunk else (B, T)
        shape_a = (B, n_chunks) if self.tau_per_chunk else (B, n_steps, K)
        if self.z_objective == "regression":
            # Deterministic z-regression: every z token sits at τ ≡ 1, so AdaLN
            # sees one constant conditioning value at train and sample time.
            tau_z = torch.ones(B, T, device=device, dtype=z_clean.dtype)
        else:
            if self.tau_sampler in ("logit_normal", "shifted_logit_normal"):
                tau_z = torch.sigmoid(
                    self.tau_logit_mean
                    + self.tau_logit_std
                    * torch.randn(shape_z, device=device, dtype=z_clean.dtype)
                )
                if self.tau_sampler == "shifted_logit_normal":
                    tau_z = self._sd3_shift(tau_z, self.tau_shift_alpha)
            elif self.tau_sampler == "shifted_uniform":
                tau_z = self._sd3_shift(torch.rand(shape_z, device=device, dtype=z_clean.dtype), self.tau_shift_alpha)
            else:
                tau_z = torch.rand(shape_z, device=device, dtype=z_clean.dtype)
            if self.tau_per_chunk:
                # frame 0 -> slot 0, frame t >= 1 -> its chunk (t-1)//C + 1;
                # the gather materialises a fresh [B, T] tensor.
                t_idx = torch.arange(T, device=device)
                frame_chunk = torch.where(
                    t_idx == 0, torch.zeros_like(t_idx), (t_idx - 1) // self.frames_per_block + 1
                )
                tau_z = tau_z[:, frame_chunk]
        if self.action_objective == "regression":
            # Deterministic action regression: every action token sits at
            # τ_a ≡ 1 (blank input below) — the action-stream twin of
            # z_objective='regression'. tau_a_sampler is inert.
            tau_a = torch.ones(B, n_steps, K, device=device, dtype=a_clean.dtype)
        elif self.tau_a_clean:
            # τ_a ≡ 0: the a tokens are clean conditioning, exactly as
            # world_model sampling feeds them (own_tau_a=0). No action is
            # denoised, so there is no loss_a and no eps_a to draw.
            tau_a = torch.zeros(B, n_steps, K, device=device, dtype=a_clean.dtype)
        else:
            if self.tau_a_sampler == "beta":
                # Beta(α,β) on τ directly (τ=1 is noise). Concentrations live on
                # `device` so sampling stays GPU-side (no per-step host sync).
                tau_a = torch.distributions.Beta(
                    torch.full((), self.tau_a_beta_alpha, device=device),
                    torch.full((), self.tau_a_beta_beta, device=device),
                ).sample(shape_a).to(a_clean.dtype)
            elif self.tau_a_sampler == "shifted_uniform":
                tau_a = self._sd3_shift(
                    torch.rand(shape_a, device=device, dtype=a_clean.dtype), self.tau_shift_alpha
                )
            else:
                tau_a = torch.rand(shape_a, device=device, dtype=a_clean.dtype)
            if self.tau_per_chunk:
                # action step s (chunk a_s of frame s+1) -> chunk s//C; the
                # K tokens of a step share it. Materialised [B, n_steps, K].
                step_chunk = torch.arange(n_steps, device=device) // self.frames_per_block
                tau_a = tau_a[:, step_chunk][..., None].expand(B, n_steps, K).contiguous()

        # Clean-context mix: force an AR-style clean prefix on a fraction of
        # samples. Frames forced to τ=0 are conditioning, not targets, so they
        # are masked out of loss_z (their v-target is degenerate).
        loss_mask_z: torch.Tensor | None = None
        if self.clean_context_prob > 0 or self.pin_z0_clean or self.mask_z0_loss:
            keep = torch.ones(B, T, device=device, dtype=torch.bool)
            if self.clean_context_prob > 0:
                is_cc = (
                    torch.rand(B, device=device) < self.clean_context_prob
                )
                pivot = torch.randint(1, T, (B,), device=device)
                ctx = is_cc[:, None] & (
                    torch.arange(T, device=device)[None, :] < pivot[:, None]
                )
                tau_z = torch.where(ctx, torch.zeros_like(tau_z), tau_z)
                keep &= ~ctx
            if self.pin_z0_clean:
                tau_z = tau_z.clone()
                tau_z[:, 0] = 0.0
                keep[:, 0] = False
            if self.mask_z0_loss:
                # Loss mask only — frame 0 keeps its drawn τ on both streams.
                keep[:, 0] = False
            loss_mask_z = keep

        if self.z_objective == "regression":
            # Fixed blank token instead of gaussian-noised z. Zeros in raw
            # encoder space: z_in(0) = bias, so the blank embedding is learned
            # without an extra parameter. RoPE and the τ=1 AdaLN keep positions
            # distinguishable. No encoder gradient can enter through this z
            # input.
            z_noisy = torch.zeros_like(z_clean)
            if self.pin_z0_clean:
                # Pinned frame 0 (τ_z[:, 0] = 0 above): the flow rule's
                # (1 − 0)·z_tgt + 0·ε, i.e. the target-source clean z_0.
                z_noisy = torch.cat([z_tgt[:, :1], z_noisy[:, 1:]], dim=1)
        else:
            eps_z = torch.randn_like(z_clean)
            # R's noised input from the target source (z_clean without an EMA
            # target, ξ-space otherwise). G's context below keeps the online
            # z_clean.
            z_noisy = (1 - tau_z[..., None, None]) * z_tgt + tau_z[..., None, None] * eps_z
        # Decoupled context noising for the replica G stream
        # (context_tau_sampler='uniform'): its own τ_G ~ U(0, context_tau_max)
        # and ε_G per frame, built from the undetached z_clean (the encoder-grad
        # route through the context K/V). None ⇒ velocity_replica reuses
        # (z_noisy, tau_z) for G.
        z_ctx = tau_ctx = None
        if self.context_tau_sampler == "uniform":
            tau_ctx = self._draw_context_tau(B, T, device, z_clean.dtype)
            eps_ctx = torch.randn_like(z_clean)
            z_ctx = (
                (1 - tau_ctx[..., None, None]) * z_clean
                + tau_ctx[..., None, None] * eps_ctx
            )
        if self.tau_a_clean:
            # a_noisy == a_clean by construction (τ_a ≡ 0); no ε is drawn
            # because no v-target and no loss_a exist.
            eps_a = None
            a_noisy = a_clean
        elif self.action_objective == "regression":
            # Blank input + zero "noise": with prediction_type="x" the velocity
            # identity gives v̂ = (0 − â)/1 and v_target = 0 − a_clean, so
            # loss_a == MSE(â, a_clean) exactly (_a_ctx re-applies the blank at
            # every embedding site; this keeps to_velocity exact).
            eps_a = torch.zeros_like(a_clean)
            a_noisy = torch.zeros_like(a_clean)
        else:
            eps_a = torch.randn_like(a_clean)
            a_noisy = (1 - tau_a[..., None]) * a_clean + tau_a[..., None] * eps_a
        if self._clean_state:
            # state_mode="clean": the state channels are conditioning at every
            # τ_a, so the token's τ describes only its action channels.
            a_noisy[..., self.action_dim :] = a_clean[..., self.action_dim :]

        skip_z_out: torch.Tensor | None = None
        if self.transition_type == "flowwm":
            # Not part of this release (see transition_type). Fixed split at
            # H = flowwm_n_context_frames: undetached clean context frames,
            # detached noisy target frames, per-frame τ passed as is.
            Hc = self.flowwm_n_context
            pred_tgt = self.transition(
                z_noisy[:, Hc:].detach(), tau_z[:, Hc:], z_clean[:, :Hc]
            )
            v_hat_tgt = self.to_velocity(
                pred_tgt, z_noisy[:, Hc:], tau_z[:, Hc:, None, None]
            )
            # The architecture makes no prediction for the context frames:
            # zero placeholders keep [B, T, N, D] shape for the shared loss/
            # diagnostics code, and loss_mask_z masks them out of loss_z.
            pad = v_hat_tgt.new_zeros(B, Hc, *v_hat_tgt.shape[2:])
            v_hat_z = torch.cat([pad, v_hat_tgt], dim=1)
            v_hat_a = torch.zeros_like(a_noisy)  # action-free zero-width
            keep = torch.ones(B, T, device=device, dtype=torch.bool)
            keep[:, :Hc] = False
            loss_mask_z = keep  # clean-context knobs are rejected at init
        elif self.two_pass_training and self.two_pass_impl == "fused":
            v_hat_z, v_hat_a = self.velocity_fused(
                z_noisy, a_noisy, tau_z, tau_a, lang_c=lang_c, text=text
            )
        elif self.two_pass_impl == "replica" and (
            self.two_pass_training or self.context_mode == "teacher_forcing"
        ):
            # Teacher forcing routes here even with two_pass_training=false:
            # the clean context needs its own stream, and only the R-input
            # detach is dropped.
            # Context dropout: training steps only, one draw per step per rank.
            # Python RNG on purpose: the choice selects one of a few static
            # masks, so each mask compiles once.
            drop_h = 0
            if self.training and self.context_dropout_prob > 0.0:
                if random.random() < self.context_dropout_prob:
                    drop_h = random.choice(self.context_dropout_lengths)
            if self.skip_head != "none":
                # The skip head's anchor memory is the same R-stream trunk
                # output the own-frame head reads: one forward, two heads.
                v_hat_z, v_hat_a, skip_z_out = self.velocity_replica(
                    z_noisy, a_noisy, tau_z, tau_a, z_clean=z_clean,
                    a_clean=a_clean, drop_h=drop_h, z_ctx=z_ctx,
                    tau_ctx=tau_ctx, return_hidden=True,
                    lang_c=lang_c, text=text,
                )
            else:
                v_hat_z, v_hat_a = self.velocity_replica(
                    z_noisy, a_noisy, tau_z, tau_a, z_clean=z_clean,
                    a_clean=a_clean, drop_h=drop_h, z_ctx=z_ctx,
                    tau_ctx=tau_ctx, lang_c=lang_c, text=text,
                )
        else:
            v_hat_z, v_hat_a = self.velocity(
                z_noisy, a_noisy, tau_z, tau_a, two_pass=self.two_pass_training,
                lang_c=lang_c, text=text,
            )

        # tau_a_clean: no action velocity target exists (nothing is denoised).
        v_target_a = (
            None if eps_a is None else (eps_a - a_clean).to(v_hat_a.dtype)
        )

        # mask_padded_latents: padded latents leave loss_z. ANDed here, after
        # every branch that builds loss_mask_z, so one site covers the flow and
        # x-space reductions and the xerr_tau_bin* diagnostics below.
        fv: torch.Tensor | None = None
        if self.mask_padded_latents:
            fv = frame_valid.to(device=device, dtype=torch.bool)
            loss_mask_z = fv if loss_mask_z is None else loss_mask_z & fv

        if self.tau_weighting == "flow":
            # eps_z always exists here: z_objective='regression' (the no-eps_z
            # path) requires tau_weighting='uniform_x'.
            v_target_z = (eps_z - z_tgt.detach()).to(v_hat_z.dtype)
            if loss_mask_z is None:
                loss_z = F.mse_loss(v_hat_z, v_target_z)
            else:
                v_err = (v_hat_z - v_target_z).pow(2).mean(dim=(2, 3))  # [B, T]
                m = loss_mask_z.to(v_err.dtype)
                loss_z = (v_err * m).sum() / m.sum().clamp_min(1.0)
        else:
            # Direct x-space loss (prediction_type == "x", enforced in __init__).
            # The head's clean-x prediction is recovered exactly by inverting
            # to_velocity at any τ: x_pred = z_noisy.detach() − max(τ,τ_min)·v̂.
            # z_noisy enters only via its detached value, so the encoder's
            # z-loss gradient flows solely through v̂ (the context-only gradient
            # is unchanged). For τ<τ_min the v-space loss trains the overshoot
            # point x* = z − (τ_min−τ)(ε−z); this loss trains x* = z.
            tau_eff = tau_z[..., None, None].clamp_min(self.x_pred_tau_min)
            x_pred = z_noisy.detach().to(v_hat_z.dtype) - tau_eff * v_hat_z
            x_tgt = z_tgt.detach().to(v_hat_z.dtype)
            x_err = (x_pred - x_tgt).pow(2).mean(dim=(2, 3))  # [B, T]
            w = self._tau_weight(tau_z).to(x_err.dtype)       # [B, T]
            if loss_mask_z is None:
                loss_z = (w * x_err).mean() / self.w_norm
            else:
                m = loss_mask_z.to(x_err.dtype)
                loss_z = (w * x_err * m).sum() / (m.sum().clamp_min(1.0) * self.w_norm)

        def _masked_mse(pred, tgt, m):
            # m None → F.mse_loss; else the mean over the supervised
            # (mask=True) elements only.
            if m is None:
                return F.mse_loss(pred, tgt)
            mf = m.to(pred.dtype)
            return ((pred - tgt).pow(2) * mf).sum() / mf.sum().clamp_min(1.0)

        def _loss_a(pred, tgt, m):
            return masked_action_loss(pred, tgt, m, self.action_loss_norm)

        if self.tau_a_clean:
            # No action is denoised and no a_head exists, so there is no loss_a
            # term (lambda_a is pinned to 0 at init) and the loss_a_d*/a_*
            # diagnostics below are not defined.
            loss = self.lambda_z * loss_z
        else:
            if self.action_free:
                # No action tokens exist; a zero-element MSE is NaN (mean over
                # nothing), so the term is defined as 0.
                loss_a = loss_z.new_zeros(())
            elif self._clean_state:
                # Clean state channels have no v-target (they are never
                # noised) — loss_a covers the action channels only.
                ad = self.action_dim
                loss_a = _loss_a(
                    v_hat_a[..., :ad], v_target_a[..., :ad],
                    None if a_mask is None else a_mask[..., :ad],
                )
            else:
                loss_a = _loss_a(v_hat_a, v_target_a, a_mask)
            loss = self.lambda_z * loss_z + self.lambda_a * loss_a

        # ---- skip-head auxiliary loss -------------------------------------
        # Every RNG draw here happens after all of the existing ones except the
        # detached rep_spread randperm below, so skip_head='none' (which draws
        # nothing) keeps the τ/ε stream, while rep_spread_normalized uses a
        # shifted permutation.
        skip_logs: dict[str, torch.Tensor] = {}
        loss_skip: torch.Tensor | None = None
        if self.skip_head != "none" and skip_z_out is None:
            raise RuntimeError(
                "skip_head is on but no R-stream hidden was captured — "
                "the replica/teacher-forcing forward is required (this is "
                "enforced at init; a code path changed)"
            )
        if aseq:
            # action_seq: the raw batch action rows (not a_clean, which may
            # carry state channels) ++ the loader's far rows = one chunk per
            # slot, K == Δ (a chunk is one latent step in env steps). The
            # loader's window holds (T_lat − 1)·Δ rows and n_steps = T − 1, so
            # exactly n_steps·K rows means K == Δ. The skip_action check below
            # alone would pass a K ≠ Δ pair with K·J_model == Δ·J_data and
            # silently misalign every chunk.
            if action.shape[1] != n_steps * K:
                raise ValueError(
                    f"action has {action.shape[1]} rows but the action_seq "
                    f"head needs exactly n_steps·K = {n_steps}·{K} = "
                    f"{n_steps * K} (action_chunk_size K must equal the "
                    "latent step Δ = data.skip_group·stride: one chunk per "
                    "latent step)"
                )
            a_rows = action[:, : n_steps * K, : self.action_dim].float()
            n_far_rows = K * self.skip_far_max
            if skip_action is not None:
                if skip_action.shape[1] != n_far_rows:
                    raise ValueError(
                        f"skip_action has {skip_action.shape[1]} rows but the "
                        f"action_seq head needs K·skip_far_max = {K}·"
                        f"{self.skip_far_max} = {n_far_rows}: data.skip_far_max "
                        "must equal model.skip_far_max and action_chunk_size "
                        "must equal the latent step Δ = data.skip_group·stride"
                    )
                a_rows = torch.cat(
                    [a_rows, skip_action[:, :, : self.action_dim].float()], dim=1
                )
            else:
                a_rows = torch.cat(
                    [a_rows, a_rows.new_zeros(B, n_far_rows, self.action_dim)], dim=1
                )
            # mask_padded_latents does not change this head. frame_valid limits
            # the in-window targets to real latents (skip_action_seq_slots),
            # but an anchor is not gated: a padded anchor latent with a valid
            # far target keeps its slot and feeds loss_skip. This is on
            # purpose: the loader marks a far latent valid only when it lies
            # inside the episode, so the slot reads real frames and actions and
            # its target is the real future. Without a valid far target a
            # padded anchor has no target at all (padding is a tail).
            loss_skip, skip_logs = self._skip_action_seq_loss(
                skip_z_out, z_tgt, z_far, a_rows, skip_j, skip_valid, frame_valid,
            )
            loss = loss + self.lambda_skip * loss_skip
        elif self.skip_head != "none" and self.skip_cond_type == "k_only":
            # k_only (action-free): the composed slots without actions.
            loss_skip, skip_logs = self._skip_k_only_loss(skip_z_out, z_clean)
            loss = loss + self.lambda_skip * loss_skip
        elif self.skip_head != "none":
            M = T - 1
            # Action rows back in waypoint units (the loader divides by
            # action_scales; composition needs physical units).
            rows_unscaled = (
                a_clean[:, :, 0, : self.action_dim].float()
                * self.action_scales.to(torch.float32)
            )
            far_kwargs: dict[str, torch.Tensor] = {}
            if self.far_goal_prob > 0.0:
                if (
                    extra_video is None or extra_disp is None
                    or extra_k is None or extra_valid is None
                ):
                    raise ValueError(
                        "far_goal_prob > 0 but extra_video/extra_disp/"
                        "extra_k/extra_valid are absent from the batch — set "
                        "data.extra_goal_frames > 0 (the loudness guard for "
                        "the **_-swallowed-key trap)"
                    )
                ex = (
                    extra_video[cam_names[0]]
                    if isinstance(extra_video, dict)
                    else extra_video
                )
                # Targets are always detached, so the extra frames never need
                # an encoder gradient.
                with torch.no_grad():
                    z_extra = self.encoder([ex])          # [B, E, N_raw, D]
                ev = extra_valid.bool()
                n_valid = ev.sum(dim=1)                   # [B]
                coin = torch.rand(B, M, device=device) < self.far_goal_prob
                use_far = coin & (n_valid > 0)[:, None]
                # Uniform pick among the valid extras: draw a rank j in
                # [0, n_valid) and take the j-th True (cumsum trick: static
                # shapes, no boolean indexing).
                r = torch.rand(B, M, device=device)
                j = (r * n_valid.clamp_min(1)[:, None].to(r.dtype)).long()
                cum = ev.long().cumsum(dim=1) - 1         # [B, E]
                match = ev[:, None, :] & (cum[:, None, :] == j[..., None])
                e_sel = match.to(torch.uint8).argmax(dim=-1)
                far_kwargs = dict(
                    use_far=use_far, e_sel=e_sel, z_extra=z_extra,
                    extra_disp=extra_disp.to(torch.float32), extra_k=extra_k,
                )
            k_in = torch.randint(
                1, self.skip_k_max + 1, (B, M), device=device, dtype=torch.long
            )
            k_slot, target, A, valid, far = self._skip_slots(
                z_clean, rows_unscaled, k_in, **far_kwargs
            )
            if self.z_objective == "regression":
                # Deterministic skip query (blank @ tau' = 1, x' = 0): with
                # x-pred + uniform_x the loss below is exactly MSE(x_hat,
                # target). No RNG draw.
                tau_prime = torch.ones((B, M), device=device, dtype=z_clean.dtype)
                eps_prime = torch.zeros_like(target)
            else:
                tau_prime = self._draw_tau((B, M), device, z_clean.dtype)
                eps_prime = torch.randn_like(target)
            loss_skip, _, skip_logs = self._skip_head_loss(
                skip_z_out[:, :M], target, k_slot, A, valid, tau_prime,
                eps_prime,
                far=far if self.far_goal_prob > 0.0 else None,
                z_anchor=z_clean[:, :M].detach(),
            )
            loss = loss + self.lambda_skip * loss_skip

        # Co-trained task hook: task terms on the x-space endpoint estimate.
        # hs = 0 for "mot" and "wan", so these slices cover all frames.
        hs = self.flowwm_n_context if self.transition_type == "flowwm" else 0
        task_logs: dict[str, torch.Tensor] = {}
        if self.task_hook_kind == "bshapes":
            if square_center is None or circle_center is None:
                raise ValueError(
                    "task_hook=bshapes but square_center/circle_center are "
                    "absent from the batch — no loader of this release emits "
                    "them; pass them in the batch"
                )
            task_loss, task_logs = self._task_hook_loss(
                v_hat_z[:, hs:], z_noisy[:, hs:], tau_z[:, hs:],
                square_center[:, hs:], circle_center[:, hs:]
            )
            loss = loss + task_loss
        elif self.task_hook_kind == "waymo":
            if boxes is None or boxes_count is None or depth is None:
                raise ValueError(
                    "task_hook=waymo but boxes/boxes_count/depth are absent "
                    "from the batch — set data.emit_boxes=true AND "
                    "data.emit_depth=true (the loudness guard for the "
                    "**_-swallowed-key trap)"
                )
            task_loss, task_logs = self._task_hook_loss_waymo(
                v_hat_z[:, hs:], z_noisy[:, hs:], tau_z[:, hs:],
                boxes[:, hs:], boxes_count[:, hs:], depth[:, hs:],
                det_targets=(
                    {k: v[:, hs:] for k, v in det_targets.items()}
                    if det_targets is not None
                    else None
                ),
            )
            loss = loss + task_loss
        elif self.task_hook_kind == "recon":
            # The pixel target is the single-camera input frame itself, so no
            # extra batch key is needed.
            task_loss, task_logs = self._task_hook_loss_recon(
                v_hat_z[:, hs:], z_noisy[:, hs:], tau_z[:, hs:],
                cam_frames[0][:, hs:]
            )
            loss = loss + task_loss

        out_dict: dict[str, torch.Tensor] = {
            "loss_z": loss_z.detach(),
        }
        if fv is not None:
            # Share of window latents that are real; emitted only with the flag
            # on.
            out_dict["z_valid_frac"] = fv.float().mean()
        out_dict.update(task_logs)
        if loss_skip is not None:
            out_dict["loss_skip"] = loss_skip.detach()
            out_dict.update(skip_logs)
        if not self.action_free and not self.tau_a_clean:
            out_dict["loss_a"] = loss_a.detach()
            if self.loss_a_groups:
                with torch.no_grad():
                    for g, (lo, hi) in self.loss_a_groups.items():
                        out_dict[f"loss_a_{g}"] = _loss_a(
                            v_hat_a[..., lo:hi], v_target_a[..., lo:hi],
                            None if a_mask is None else a_mask[..., lo:hi],
                        ).detach()
            # Per-dim action diagnostics: the loss split per action channel plus
            # two in-batch floors in the same units: copy-last (a_t ← a_{t−1}
            # along the window's action sequence) and predict-the-batch-mean.
            # Exact comparators under action_objective='regression' (loss_a is
            # an x-space MSE); under 'flow' loss_a is a v-space MSE and the
            # floors are indicative only.
            with torch.no_grad():
                ad = self.action_dim
                err = (v_hat_a[..., :ad] - v_target_a[..., :ad]).float().pow(2)
                seq = a_clean[..., :ad].float().reshape(B, n_steps * K, ad)
                cl = (seq[:, 1:] - seq[:, :-1]).pow(2)
                var = seq.reshape(-1, ad).var(dim=0, unbiased=False)
                # x-space endpoint error â = a_noisy − max(τ_a, τ_min)·v̂_a
                # (exactly the head's x̂ under prediction_type='x'). Under
                # 'flow' loss_a is a 1/τ²-weighted v-space MSE; `a_xerr_d*` is
                # its x-space counterpart over all τ_a and `a_xerr_hi_d*`
                # restricts to τ_a ≥ 0.9, where the noisy token is almost pure
                # noise. Under 'regression' (τ_a ≡ 1) both equal loss_a_d*.
                tau_eff_a = tau_a[..., None].float().clamp_min(self.x_pred_tau_min)
                x_hat_a = a_noisy[..., :ad].float() - tau_eff_a * v_hat_a[..., :ad].float()
                xerr = (x_hat_a - a_clean[..., :ad].float()).pow(2)   # [B, n, K, ad]
                hi = (tau_a >= 0.9)[..., None].expand_as(xerr)
                n_hi = hi.sum(dim=(0, 1, 2)).clamp_min(1)
                xerr_hi = (xerr * hi).sum(dim=(0, 1, 2)) / n_hi
                if a_mask is not None:
                    # Per-dim means over supervised elements only; a fully
                    # masked dim reports 0 (its loss contribution is 0).
                    md = a_mask[..., :ad].to(err.dtype)
                    n_d = md.sum(dim=(0, 1, 2)).clamp_min(1)
                    err_d = (err * md).sum(dim=(0, 1, 2)) / n_d
                    xerr_d = (xerr * md).sum(dim=(0, 1, 2)) / n_d
                    xerr_hi = (xerr * hi * md).sum(dim=(0, 1, 2)) / (hi * md).sum(dim=(0, 1, 2)).clamp_min(1)
                    out_dict["a_mask_frac"] = md.mean()
                else:
                    err_d = err.mean(dim=(0, 1, 2))
                    xerr_d = xerr.mean(dim=(0, 1, 2))
                for i in range(ad):
                    out_dict[f"loss_a_d{i}"] = err_d[i]
                    out_dict[f"a_copylast_d{i}"] = cl[..., i].mean()
                    out_dict[f"a_var_d{i}"] = var[i]
                    out_dict[f"a_xerr_d{i}"] = xerr_d[i]
                    out_dict[f"a_xerr_hi_d{i}"] = xerr_hi[i]
        # State channels share loss_a; log the split. (Under state_mode="clean"
        # loss_a already is the action-only loss; loss_a_state is undefined.)
        if self.state_dim > 0:
            with torch.no_grad():
                ad = self.action_dim
                out_dict["loss_a_action"] = _masked_mse(
                    v_hat_a[..., :ad], v_target_a[..., :ad],
                    None if a_mask is None else a_mask[..., :ad],
                )
                if not self._clean_state:
                    # mask_padded_latents: over the state cells loss_a
                    # supervises (a padded row's are masked); else unmasked.
                    out_dict["loss_a_state"] = _masked_mse(
                        v_hat_a[..., ad:], v_target_a[..., ad:],
                        a_mask[..., ad:]
                        if self.mask_padded_latents and a_mask is not None
                        else None,
                    )

        # a/z coupling diagnostic: loss_a binned by the own-frame τ_z[t] of each
        # action chunk (chunk t-1 lives in frame t's block). Under
        # block_layout='joint' the R action row reads the noisy z_t', so the
        # action loss is expected to rise with τ_z[t]; under either decoupled
        # layout the row never reads a noisy z_t. Under frames_per_block > 1 +
        # joint the row reads the noisy z' of every frame in its chunk, so the
        # own-frame bin is a coarse proxy. Same edges as xerr_tau_bin below.
        # Branchless (no .any() host sync / graph break): an empty bin logs 0.
        # Under state_mode="clean" only the action channels have a v-target.
        if not (self.tau_a_clean or self.action_free):
            with torch.no_grad():
                ad_ = self.action_dim if self._clean_state else v_hat_a.shape[-1]
                err_tok = (v_hat_a[..., :ad_] - v_target_a[..., :ad_]).pow(2)  # [B, T-1, K, ad_]
                if a_mask is not None:
                    mf_ = a_mask[..., :ad_].to(err_tok.dtype)
                    err_row = (err_tok * mf_).sum(dim=(2, 3)) / mf_.sum(dim=(2, 3)).clamp_min(1.0)
                else:
                    err_row = err_tok.mean(dim=(2, 3))                      # [B, T-1]
                tau_row = tau_z[:, 1:].to(err_row.dtype)                    # frame t of chunk t-1
                a_bin_edges = (0.0, 0.1, 0.25, 0.5, 1.0)
                for bi in range(4):
                    lo, hi = a_bin_edges[bi], a_bin_edges[bi + 1]
                    sel_a = (tau_row >= lo) & ((tau_row < hi) if bi < 3 else (tau_row <= hi))
                    if fv is not None:
                        # mask_padded_latents: a chunk whose own frame z_t is
                        # padding leaves its bin. This also drops the all-masked
                        # padded rows (err_row 0, which would pull the bin
                        # toward 0). Only this diagnostic is affected; loss_a
                        # keeps every real action row.
                        sel_a = sel_a & fv[:, 1:]
                    w_a = sel_a.to(err_row.dtype)
                    out_dict[f"loss_a_tauz_bin{bi}"] = (
                        (err_row * w_a).sum() / w_a.sum().clamp_min(1.0)
                    )

        # Per-τ-bin x-space error diagnostics (detached). Bins over
        # {[0,.1), [.1,.25), [.25,.5), [.5,1]}; τ=0 conditioning rows
        # (clean-context mix) are excluded, and so are padded latents under
        # mask_padded_latents (both live in loss_mask_z). Empty bins are
        # skipped.
        with torch.no_grad():
            if self.prediction_type == "x":
                tau_diag = tau_z[..., None, None].clamp_min(self.x_pred_tau_min)
            else:
                tau_diag = tau_z[..., None, None]
            x_pred_diag = z_noisy - tau_diag * v_hat_z.to(z_noisy.dtype)
            xerr_diag = (x_pred_diag - z_tgt).pow(2).mean(dim=(2, 3))  # [B, T] (target space)
            bin_edges = (0.0, 0.1, 0.25, 0.5, 1.0)
            for bi in range(4):
                lo, hi = bin_edges[bi], bin_edges[bi + 1]
                sel = (tau_z >= lo) & ((tau_z < hi) if bi < 3 else (tau_z <= hi))
                if loss_mask_z is not None:
                    sel &= loss_mask_z
                if sel.any():
                    out_dict[f"xerr_tau_bin{bi}"] = xerr_diag[sel].mean()

        # mask_padded_latents leaves the clean-z terms below unmasked (VICReg,
        # SIGReg, rep_spread_normalized, z_variance, target_offset): they are
        # statistics of the encoder's output, not predictions, and a padded
        # latent still encodes real pixels.
        # Gram anchoring (computed right after the encode, above)
        if loss_gram is not None:
            loss = loss + self.gram_anchor_weight * loss_gram
            out_dict["loss_gram"] = loss_gram.detach()
        # VICReg geometry penalty on clean z
        if self.vicreg is not None:
            r = self.vicreg(z_clean)
            loss = loss + self.vicreg_weight * r["loss"]
            out_dict["vicreg"] = r["loss"].detach()
            out_dict["vicreg_var"] = r["var"]
            out_dict["vicreg_cov"] = r["cov"]

        # SIGReg (LeJEPA) isotropic-Gaussian penalty on clean z
        if self.sigreg is not None:
            r = self.sigreg(z_clean)
            loss = loss + self.sigreg_weight * r["loss"]
            out_dict["sigreg"] = r["stat"]

        # Representation-spread diagnostic on clean z: RMS distance between two
        # random reps / RMS(rep). ~0 => representation collapse; O(1) (√2≈1.41
        # for a zero-mean isotropic distribution) => healthy spread. It only
        # rules out collapse; it does not show that the representation is
        # semantically useful.
        with torch.no_grad():
            zc = z_clean.detach().flatten(0, 1)        # [B*T, N, D]
            m = zc.shape[0]
            if m > 1:
                perm = torch.randperm(m, device=zc.device)
                zc_norm = zc.pow(2).mean().sqrt().clamp_min(1e-9)
                out_dict["rep_spread_normalized"] = (
                    (zc - zc[perm]).pow(2).mean().sqrt() / zc_norm
                )
            # Second collapse signal: mean over feature dims of the per-dim
            # variance of clean z over every (clip, frame, token), i.e. the
            # VICReg variance statistic without the hinge. Not normalized, so a
            # dimensional collapse shows as a fall toward 0 within a run.
            out_dict["z_variance"] = zc.reshape(-1, zc.shape[-1]).float().var(0).mean()
            # EMA target: the train-time mismatch between θ and ξ. It matters at
            # serving, which prefills with the online encoder while R learned to
            # denoise toward ξ-space. Emitted only with a target set.
            if self._target_enc:
                zt = z_tgt.float()
                out_dict["target_offset"] = (
                    (z_clean.detach().float() - zt).pow(2).mean().sqrt()
                    / zt.pow(2).mean().sqrt().clamp_min(1e-12)
                )

        out_dict["loss"] = loss
        return out_dict
