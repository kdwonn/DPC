"""Observation encoder: frozen VFM backbone (DINOv2/DINOv3) + optional resampler.

Three resampler modes:

* ``qformer`` — learnable queries cross-attend to frozen patch features and
  compress each frame to ``num_query_tokens`` latent tokens at ``out_dim``.
* ``identity`` — raw patch tokens from the backbone are passed through, so each
  frame contributes ``num_cameras × (image_size/patch_size)²`` tokens at
  ``backbone_dim``. Flow-matching noise is added in this raw feature space; the
  transition transformer's ``z_in`` linear (or patchify+Linear when
  ``identity_downsample > 1``) handles projection to the backbone hidden dim
  post-noising (mirroring LDA-1B's ``obs_merger`` pattern).
* ``selfattn`` — ``identity``'s raw patch tokens, refined by a small trainable
  self-attention stack (``_SelfAttnResampler``). It gives the encoder a
  trainable part without touching the frozen DINOv3 weights. Every block's
  attention and MLP out-projections are zero-initialized, so at init the
  output equals the ``identity`` output. The shape contract
  (``patches_per_side``, ``num_query_tokens``, ``out_dim``,
  ``identity_downsample``) is the same as ``identity``. Params live under
  ``self.resampler`` (state-dict prefix ``encoder.resampler.``, not
  ``encoder.backbone.``), so ``utils/optim.py``'s ``build_param_groups`` puts
  them in the main param group at full lr; they also train when
  ``trainable_backbone=false``.

Multiple cameras per timestep are concatenated along the patch axis before the
resampler — queries (qformer), sequence (identity), or sequence (selfattn) see
all cameras jointly. ``selfattn``'s RoPE table is sized to one camera's
``patches_per_side × patches_per_side`` lattice and its (row, col) coordinates
are TILED across cameras, so tokens at the same position in different cameras
share RoPE coordinates.

By default only the resampler (qformer mode) receives gradient: the VFM is
wrapped in ``torch.no_grad()`` during forward and held in ``eval()`` mode.
``trainable_backbone=true`` (end-to-end training) removes BOTH grad blockers,
the ``requires_grad_(False)`` loop at load and the no-grad wrappers in the
forward (either one alone severs the graph), and keeps the backbone in
``eval()`` mode. The unfreeze happens at construction, BEFORE the optimizer
builds: ``utils/optim.py`` skips params that are frozen at build time.
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from models.mot import RotaryEmbedding, apply_rope
from utils.image_fit import exact_hw

logger = logging.getLogger("dpc.models.encoder")


def causal_temporal_pool(kv: torch.Tensor, B: int, T: int, group: int) -> tuple[torch.Tensor, int]:
    """Causal ``group``-frame mean pooling on a ``[B*T, ...]`` frame-major tensor.

    Raw frame 0 is kept as latent frame 0; raw frames ``1 + g·(i−1) .. g·i``
    become latent frame ``i`` by a plain mean (the rule of OpenWAM's
    ``encoder/dinov3.py:_causal_temporal_pool``). Requires
    ``T = 1 + g·(T_lat − 1)``; ``T = 1`` passes through. Returns
    ``([B*T_lat, ...], T_lat)``. Parameter-free.
    """
    T, group = int(T), int(group)
    if group < 1:
        raise ValueError(f"group must be >= 1, got {group}")
    if (T - 1) % group != 0:
        raise ValueError(
            f"causal temporal pooling needs T_raw = 1 + {group}·k raw frames, got T_raw={T} "
            f"(loader video delta_indices vs encoder.temporal_group)"
        )
    T_lat = 1 + (T - 1) // group
    if T_lat == T:
        return kv, T
    tail = kv.shape[1:]
    x = kv.reshape(B, T, *tail)
    head = x[:, :1]
    rest = x[:, 1:].reshape(B, T_lat - 1, group, *tail).mean(dim=2)
    out = torch.cat([head, rest], dim=1)
    return out.reshape(B * T_lat, *tail), T_lat

# ImageNet stats — applied before the backbone (both DINOv2 and DINOv3).
_DINO_MEAN = (0.485, 0.456, 0.406)
_DINO_STD = (0.229, 0.224, 0.225)

_DINOV2_VARIANTS = {
    "dinov2_vits14": (384, 14),
    "dinov2_vitb14": (768, 14),
    "dinov2_vitl14": (1024, 14),
    "dinov2_vitg14": (1536, 14),
}
_DINOV3_VARIANTS = {
    "dinov3_vits16": (384, 16),
    "dinov3_vits16plus": (384, 16),
    "dinov3_vitb16": (768, 16),
    "dinov3_vitl16": (1024, 16),
    "dinov3_vitl16plus": (1024, 16),
    "dinov3_vith16plus": (1280, 16),
    "dinov3_vit7b16": (4096, 16),
}


def _load_backbone(
    name: str, weights: str | None = None, freeze: bool = True
) -> tuple[nn.Module, int, int]:
    """Load a DINOv2/DINOv3 backbone via torch.hub (frozen unless ``freeze=False``).

    ``weights`` is forwarded to the DINOv3 hub factory and may be either a
    weight-set name (``"LVD1689M"`` / ``"SAT493M"``) or a local path / URL to a
    state-dict ``.pth``. It is ignored for DINOv2.
    """
    if name in _DINOV2_VARIANTS:
        if weights is not None:
            logger.warning("backbone_weights ignored for DINOv2 variant %r", name)
        model = torch.hub.load("facebookresearch/dinov2", name, verbose=False)
        dim, patch_size = _DINOV2_VARIANTS[name]
    elif name in _DINOV3_VARIANTS:
        hub_kwargs: dict[str, object] = {"verbose": False}
        if weights is not None:
            hub_kwargs["weights"] = weights
        # Ref pinned + validation skipped: torch.hub otherwise contacts github.com on EVERY load (default-branch
        # detection + fork check). With the ref explicit and skip_validation=True, a cached repo loads fully offline.
        model = torch.hub.load(
            "facebookresearch/dinov3:main", name, skip_validation=True, **hub_kwargs
        )
        dim, patch_size = _DINOV3_VARIANTS[name]
    else:
        valid = sorted(list(_DINOV2_VARIANTS) + list(_DINOV3_VARIANTS))
        raise ValueError(f"Unknown backbone variant {name!r}; valid: {valid}")
    model.eval()
    if freeze:
        for p in model.parameters():
            p.requires_grad_(False)
    return model, dim, patch_size


def _wrap_blocks_with_checkpoint(backbone: nn.Module) -> None:
    """Per-block activation checkpointing on the backbone's transformer stack.

    Non-reentrant checkpoint on every ``backbone.blocks`` entry, active only
    while grad is enabled (sampling / eval passes run the plain forward). It
    lowers the memory of end-to-end training.
    """
    from torch.utils.checkpoint import checkpoint

    if not hasattr(backbone, "blocks"):
        raise ValueError(
            "backbone_grad_checkpointing=true needs a backbone with a .blocks "
            f"ModuleList; {type(backbone).__name__} has none"
        )

    for blk in backbone.blocks:
        orig_forward = blk.forward

        def wrapped(*args, __fwd=orig_forward, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(__fwd, *args, use_reentrant=False, **kwargs)
            return __fwd(*args, **kwargs)

        blk.forward = wrapped


class _ResizeAndNormalize(nn.Module):
    """Resize-shortest-side + center-crop to ``image_size × image_size``, then normalize.

    Matches DINOv3 / ImageNet inference preprocessing (and HF's
    ``AutoImageProcessor`` default for DINOv3). Asymmetric squash is avoided
    because DROID's 1.78 aspect ratio exceeds the [0.75, 1.33] range DINOv3 saw
    via RandomResizedCrop during pretraining.

    ``image_size`` as ``[H, W]`` (utils/image_fit.py): the loader and serving already resized the whole frame to
    exactly (H, W) with their antialiased kernel, so this normalizes only and raises on any other input shape. It never
    falls back to a resize: the plain bilinear below would not match that kernel.
    """

    def __init__(self, image_size: int | tuple[int, int]):
        super().__init__()
        self.image_hw = exact_hw(image_size)                  # Python ints, never buffers: the state dict is unchanged
        self.image_size = None if self.image_hw else int(image_size)
        self.register_buffer("mean", torch.tensor(_DINO_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_DINO_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 3, H, W] uint8 or float
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        else:
            x = x.float()
        H, W = x.shape[-2:]
        if self.image_hw:
            if (H, W) != self.image_hw:
                raise ValueError(f"encoder image_size {list(self.image_hw)} takes frames of exactly that shape, got "
                                 f"{[int(H), int(W)]}: the loader and serving resize with resize_exact, the encoder "
                                 "never does")
            return (x - self.mean) / self.std
        s = self.image_size
        # Resize so the shorter side equals image_size, preserving aspect.
        if H <= W:
            new_H, new_W = s, int(round(W * s / H))
        else:
            new_H, new_W = int(round(H * s / W)), s
        x = F.interpolate(x, size=(new_H, new_W), mode="bilinear", align_corners=False)
        # Center crop to (s, s).
        top = (new_H - s) // 2
        left = (new_W - s) // 2
        x = x[:, :, top : top + s, left : left + s]
        return (x - self.mean) / self.std


class QFormerLayer(nn.Module):
    """One self+cross-attention block for the Q-Former connector."""

    def __init__(self, dim: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_q2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Linear(dim * ffn_mult, dim),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        h = self.norm_q(q)
        q = q + self.self_attn(h, h, h, need_weights=False)[0]
        q = q + self.cross_attn(self.norm_q2(q), self.norm_kv(kv), self.norm_kv(kv), need_weights=False)[0]
        q = q + self.ffn(self.norm_ffn(q))
        return q


class _SelfAttnBlock(nn.Module):
    """Pre-LN self-attention block for the ``selfattn`` resampler.

    Plain pre-LN transformer block operating directly on the frozen (pooled)
    DINOv3 tokens, without conditioning (no AdaLN, no cross-attention). 2D
    axial RoPE on q/k from ``models.mot`` (``RotaryEmbedding`` +
    ``apply_rope``); optional qk RMSNorm per head dim, as in ``MoTAttention``;
    SiLU MLP. The attention out-proj and the MLP's final Linear are both
    zero-initialized (weight and bias), so a stack of these blocks is an exact
    identity function until an optimizer step moves a weight.
    """

    def __init__(self, dim: int, n_heads: int, ffn_mult: int = 4, qk_norm: bool = True):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.SiLU(),
            nn.Linear(dim * ffn_mult, dim),
        )
        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None
        # Zero-init BOTH out-projections: the block is the identity at init.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        M, S, _ = x.shape
        return x.view(M, S, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        M, S, W = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q, k, v = self._heads(q), self._heads(k), self._heads(v)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, *rope)
        k = apply_rope(k, *rope)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out_proj(attn.transpose(1, 2).reshape(M, S, W))
        x = x + self.mlp(self.norm2(x))
        return x


class _SelfAttnResampler(nn.Module):
    """Container for the ``selfattn`` resampler stack: a stack of
    ``_SelfAttnBlock``s plus the RoPE table they share.

    Everything lives under this one ``nn.Module`` (assigned to
    ``DPCEncoder.resampler``), so every trainable param's qualified name is
    ``encoder.resampler.*`` — never ``encoder.backbone.*`` — which is what
    routes them into ``utils/optim.py``'s MAIN param group (full lr) instead
    of the backbone group. RoPE coordinates are the raw ``patches_per_side ×
    patches_per_side`` lattice, row-major (row, col) — the same convention as
    ``CrossAttnDecoderHead.q_pos`` in models/denoise_heads.py — tiled across
    cameras when ``num_cameras > 1`` (see the module docstring).
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        n_heads: int,
        num_cameras: int,
        patches_per_side: int,
        ffn_mult: int = 4,
        qk_norm: bool = True,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        head_dim = dim // n_heads
        H = int(patches_per_side)
        self.rope = RotaryEmbedding(head_dim, max_t=H, max_j=H)
        rr = torch.arange(H, dtype=torch.long)
        pos = torch.stack(
            [rr.repeat_interleave(H), rr.repeat(H)], dim=-1
        )  # [H*H, 2] row-major
        if num_cameras > 1:
            pos = pos.repeat(num_cameras, 1)
        self.register_buffer("pos", pos, persistent=False)
        self.blocks = nn.ModuleList(
            _SelfAttnBlock(dim, n_heads, ffn_mult, qk_norm) for _ in range(int(depth))
        )
        self.grad_checkpointing = bool(grad_checkpointing)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*T, num_cameras * H * H, dim] — the resampler's own H*H RoPE
        # table tiled across cameras (module docstring).
        rope = self.rope.build_cos_sin(self.pos)
        for blk in self.blocks:
            if self.grad_checkpointing and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(blk, x, rope, use_reentrant=False)
            else:
                x = blk(x, rope)
        return x


# Measured global z-RMS per backbone, the divisor behind
# ``standardize_backbone_norm_affine`` (scalar standardization: divide the
# backbone final-LN affine by this so z comes out at global RMS ~= 1 with
# DINO's per-channel scale ratios intact). Keyed by backbone_name ON PURPOSE:
# a constant measured for one encoder must never silently apply to another, so
# the encoder refuses to standardize a backbone with no row here. The value
# also depends on the data: measure the RMS of the encoder output in fp32 on
# the training distribution when adding a row. It holds for the single
# final-layer tap (feature_layers=None) only; __init__ refuses the flag when
# feature_layers is set.
_BACKBONE_Z_RMS = {
    # Waymo front-camera validation clips, image_size=512, fp32.
    "dinov3_vits16": 0.385803,
}


class DPCEncoder(nn.Module):
    """Frozen DINOv2/DINOv3 + optional Q-Former / identity / selfattn resampler.

    With ``resampler_type='qformer'`` (default), output is
    ``[B, T, num_query_tokens, out_dim]``. With ``resampler_type='identity'``,
    raw patch tokens are concatenated across cameras and the output is
    ``[B, T, num_cameras × patches_per_frame, backbone_dim]`` — flow-matching
    noise is then added in raw DINO feature space, and the transition
    transformer's input embedder handles projection. With
    ``resampler_type='selfattn'``, the shape contract is
    IDENTICAL to ``identity`` — a small trainable self-attention stack (see
    the module docstring) refines the same raw tokens in place before the
    identical reshape.

    ``image_size`` as ``[H, W]`` with H != W (identity
    resampler only): ``patch_grid`` is ``(H // patch, W // patch)``, row-major as
    the backbone emits it, and the output is ``[B, T, num_cameras × gh × gw,
    backbone_dim]``. ``patches_per_side`` and ``image_size`` then raise
    RuntimeError, not AttributeError, so a reader that was not ported fails even
    behind a ``getattr`` default; ``utils.image_fit.patch_grid_hw`` is the reader
    that handles both. The grid is Python ints: nothing here adds a tensor.
    """

    def __init__(
        self,
        backbone_name: str = "dinov2_vits14",
        backbone_weights: str | None = None,
        image_size: int = 224,
        num_cameras: int = 1,
        resampler_type: str = "qformer",
        # Q-Former-only knobs (ignored when resampler_type == "identity").
        num_query_tokens: int = 16,
        out_dim: int = 256,
        connector_layers: int = 2,
        connector_heads: int = 8,
        connector_ffn_mult: int = 4,
        # False cancels the final LayerNorm's learnable (γ, β) (RAE App. C.1):
        # z is pinned to zero mean / unit variance per token, so its scale
        # stays matched to the flow's N(0,1) noise.
        final_norm_affine: bool = True,
        # RAE's other LN knob, distinct from ``final_norm_affine`` (which is
        # the encoder's own post-resampler LN): re-initialize the *backbone's*
        # final LayerNorm affine (γ→1, β→0) after loading pretrained weights.
        # ``x_norm_patchtokens`` then comes out of a pure per-token
        # standardizer instead of riding the pretrained affine — RAE's
        # recipe so z is ~zero-mean/unit-std for the flow's N(0,1) noise.
        # With the (default) frozen backbone the reset values are permanent;
        # they only train under ``trainable_backbone=true``.
        reinit_backbone_norm_affine: bool = False,
        # Keep the backbone's final-LN affine FIXED for the whole run
        # (requires_grad=False on its weight/bias), even under
        # ``trainable_backbone=true`` — the rest of the backbone still trains.
        # Composed with ``reinit_backbone_norm_affine=true`` this makes z
        # leave a PURE per-token standardizer permanently; without the reinit
        # it pins the pretrained affine instead. Inert while the backbone is
        # frozen. Frozen params are excluded from the optimizer by
        # build_param_groups' requires_grad filter.
        freeze_backbone_norm_affine: bool = False,
        # Scalar standardization: divide the backbone final-LN affine (weight
        # AND bias) by the backbone's measured global z-RMS
        # (``_BACKBONE_Z_RMS``), so z leaves at global RMS ~= 1, matched to
        # the flow's N(0,1) noise, while every per-channel ratio is preserved.
        # Mutually exclusive with ``reinit_backbone_norm_affine`` (the reset
        # erases the affine this knob rescales). Refuses to run for a backbone
        # with no measured constant. Compose with
        # ``freeze_backbone_norm_affine=true`` for a permanently fixed
        # standardizer when the backbone trains.
        standardize_backbone_norm_affine: bool = False,
        # Identity-only knob: spatial downsample factor for the model's
        # patchify+Linear ``z_in`` (1 = plain Linear, no downsample). Must divide
        # image_size/patch_size.
        identity_downsample: int = 1,
        # Causal temporal pooling at the encoder output (the rule of OpenWAM's
        # encoder/dinov3.py:_causal_temporal_pool).
        # "none" = every raw frame is a latent frame;
        # "mean" = raw frame 0 stays, then each group of ``temporal_group``
        # consecutive raw frames -> ONE latent frame by a parameter-free mean
        # per lattice position. The raw window must satisfy
        # T_raw = 1 + g·(T_lat − 1); T_raw = 1 passes through (serving encodes
        # one observation at a time). Everything downstream (DPCModel.num_frames,
        # block ids, RoPE, the action chunk, sample()) sees T_lat.
        temporal_pool: str = "none",
        temporal_group: int = 4,
        # OpenWAM follows the pool with a per-token non-affine LayerNorm over
        # D (every frame, frame 0 included). None = on iff pooling is on.
        temporal_pool_norm: bool | None = None,
        # End-to-end training: unfreeze the backbone at construction. Params
        # keep requires_grad and the forward no-grad wrappers are skipped, so
        # encoder gradient reaches the DINO weights.
        trainable_backbone: bool = False,
        # Per-block activation checkpointing on the backbone (only with
        # trainable_backbone; a frozen backbone stores no activations for grad).
        backbone_grad_checkpointing: bool = False,
        # Multi-layer pooled tap (as in FlowWM). 1-indexed DINO block numbers.
        # None (default) = forward_features()['x_norm_patchtokens'], the final
        # layer only. [3, 6, 9, 12] = the mean of the listed blocks' outputs,
        # each through the backbone's final LayerNorm, CLS/registers dropped;
        # plain mean, no projection, no output rescale.
        feature_layers: list[int] | None = None,
        # selfattn-only knobs (ignored by qformer/identity). ``depth`` pre-norm
        # transformer blocks (self-attn + SiLU MLP) refine the patch tokens in
        # place, with 2D axial RoPE over the raw patches_per_side lattice and
        # optional qk RMSNorm. See the module docstring for the zero init and
        # the optimizer param group.
        selfattn_depth: int = 4,
        selfattn_heads: int = 6,
        selfattn_ffn_mult: int = 4,
        selfattn_qk_norm: bool = True,
        # Per-block activation checkpointing on the resampler stack (selfattn
        # only). Independent of backbone_grad_checkpointing.
        resampler_grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.trainable_backbone = bool(trainable_backbone)
        self.backbone, self.backbone_dim, self.patch_size = _load_backbone(
            backbone_name, backbone_weights, freeze=not self.trainable_backbone
        )
        if backbone_grad_checkpointing and self.trainable_backbone:
            _wrap_blocks_with_checkpoint(self.backbone)
        elif backbone_grad_checkpointing:
            logger.info(
                "backbone_grad_checkpointing=true ignored: backbone is frozen"
            )
        if feature_layers is not None:
            # Duck-typed: also accepts an OmegaConf ListConfig (Hydra passes
            # one from configs/model/dpc_waymo.yaml's feature_layers key).
            feature_layers = tuple(int(l) for l in feature_layers)
            n_blocks = len(self.backbone.blocks)
            if len(feature_layers) < 1:
                raise ValueError("feature_layers must be non-empty when set")
            if not all(1 <= l <= n_blocks for l in feature_layers):
                raise ValueError(
                    f"feature_layers {feature_layers} out of range "
                    f"[1, {n_blocks}] (1-indexed DINO block numbers, FlowWM "
                    f"convention) for backbone {backbone_name!r} with "
                    f"{n_blocks} blocks"
                )
            if list(feature_layers) != sorted(set(feature_layers)):
                raise ValueError(
                    f"feature_layers {feature_layers} must be strictly "
                    "increasing with no duplicates"
                )
        self.feature_layers = feature_layers
        if temporal_pool not in ("none", "mean"):
            raise ValueError(f"temporal_pool must be 'none' or 'mean', got {temporal_pool!r}")
        self.temporal_pool = str(temporal_pool)
        if self.temporal_pool == "none":
            self.temporal_group = 1
            if temporal_pool_norm:
                raise ValueError("temporal_pool_norm=true needs temporal_pool != 'none'")
            self.temporal_pool_norm = False
        else:
            self.temporal_group = int(temporal_group)
            if self.temporal_group < 2:
                raise ValueError(f"temporal_group must be >= 2 when pooling, got {temporal_group}")
            self.temporal_pool_norm = True if temporal_pool_norm is None else bool(temporal_pool_norm)
        if reinit_backbone_norm_affine and standardize_backbone_norm_affine:
            raise ValueError(
                "reinit_backbone_norm_affine and standardize_backbone_norm_"
                "affine are mutually exclusive: the reset erases the "
                "pretrained affine that standardization rescales"
            )
        if (
            reinit_backbone_norm_affine
            or freeze_backbone_norm_affine
            or standardize_backbone_norm_affine
        ):
            norm = getattr(self.backbone, "norm", None)
            if (
                norm is None
                or getattr(norm, "weight", None) is None
                or getattr(norm, "bias", None) is None
            ):
                raise ValueError(
                    "reinit/freeze/standardize_backbone_norm_affine=true but "
                    "the backbone has no final .norm with affine (weight, bias)"
                )
            if standardize_backbone_norm_affine:
                if self.feature_layers is not None:
                    raise ValueError(
                        "standardize_backbone_norm_affine=true but "
                        "feature_layers is set: _BACKBONE_Z_RMS is measured "
                        "on the single final-layer tap and does not apply "
                        "to a multi-layer mean"
                    )
                if backbone_name not in _BACKBONE_Z_RMS:
                    raise ValueError(
                        f"standardize_backbone_norm_affine=true but no "
                        f"measured z-RMS is registered for {backbone_name!r} "
                        f"(have: {sorted(_BACKBONE_Z_RMS)}). The constant is "
                        "backbone-specific — measure the RMS of the encoder "
                        "output on your data and add a row to "
                        "models/encoder.py:_BACKBONE_Z_RMS"
                    )
                s = float(_BACKBONE_Z_RMS[backbone_name])
                with torch.no_grad():
                    norm.weight.div_(s)
                    norm.bias.div_(s)
                logger.info(
                    "scaled backbone final-norm affine by 1/%.6f -> global "
                    "z-RMS ~= 1, channel ratios preserved "
                    "(standardize_backbone_norm_affine=true, %s)",
                    s,
                    backbone_name,
                )
            if reinit_backbone_norm_affine:
                with torch.no_grad():
                    norm.weight.fill_(1.0)
                    norm.bias.fill_(0.0)
                logger.info(
                    "re-initialized backbone final-norm affine to (1, 0) "
                    "(reinit_backbone_norm_affine=true)"
                )
            if freeze_backbone_norm_affine:
                norm.weight.requires_grad_(False)
                norm.bias.requires_grad_(False)
                logger.info(
                    "froze backbone final-norm affine for the whole run "
                    "(freeze_backbone_norm_affine=true)"
                )
        # [H, W]: exact resize upstream, normalization only here (utils/image_fit.py). A square keeps image_size and
        # patches_per_side as an int run has them, so nothing downstream changes.
        self.image_hw = exact_hw(image_size)
        if self.image_hw:
            H, W = self.image_hw
            if H % self.patch_size != 0 or W % self.patch_size != 0:
                raise ValueError(
                    f"image_size {[H, W]}: each axis must be a multiple of patch_size "
                    f"({self.patch_size}) for {backbone_name}"
                )
            if H != W and resampler_type != "identity":
                raise ValueError(
                    f"image_size {[H, W]}: a rectangle needs resampler_type='identity', got {resampler_type!r} "
                    "(a qformer has no lattice and the selfattn resampler's RoPE table is square)"
                )
            image_size = H
        elif image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be a multiple of patch_size "
                f"({self.patch_size}) for {backbone_name}"
            )
        self._image_side = int(image_size)   # read through the image_size property: raises on a rectangle
        self.num_cameras = int(num_cameras)
        self.resampler_type = str(resampler_type)
        self.preprocess = _ResizeAndNormalize(self.image_hw or image_size)
        h_px, w_px = self.image_hw or (self._image_side, self._image_side)

        if self.resampler_type == "qformer":
            self.num_query_tokens = int(num_query_tokens)
            self.out_dim = int(out_dim)
            self.kv_proj = nn.Linear(self.backbone_dim, self.out_dim)
            self.queries = nn.Parameter(
                torch.randn(self.num_query_tokens, self.out_dim) * 0.02
            )
            self.layers = nn.ModuleList(
                [
                    QFormerLayer(self.out_dim, connector_heads, connector_ffn_mult)
                    for _ in range(connector_layers)
                ]
            )
            self.final_norm = nn.LayerNorm(
                self.out_dim, elementwise_affine=bool(final_norm_affine)
            )
        elif self.resampler_type == "identity":
            self.patch_grid = (h_px // self.patch_size, w_px // self.patch_size)
            gh, gw = self.patch_grid
            self.identity_downsample = int(identity_downsample)
            if self.identity_downsample < 1:
                raise ValueError(
                    f"identity_downsample must be >= 1, got {self.identity_downsample}"
                )
            if gh % self.identity_downsample != 0 or gw % self.identity_downsample != 0:
                raise ValueError(
                    f"patches_per_side ({gh if gh == gw else self.patch_grid}) must be divisible by "
                    f"identity_downsample ({self.identity_downsample})"
                )
            patches_per_frame = gh * gw
            self.num_query_tokens = self.num_cameras * patches_per_frame
            self.out_dim = self.backbone_dim
        elif self.resampler_type == "selfattn":
            # Same shape contract as the identity branch above.
            self.patch_grid = (h_px // self.patch_size, w_px // self.patch_size)
            gh, gw = self.patch_grid
            self.identity_downsample = int(identity_downsample)
            if self.identity_downsample < 1:
                raise ValueError(
                    f"identity_downsample must be >= 1, got {self.identity_downsample}"
                )
            if gh % self.identity_downsample != 0 or gw % self.identity_downsample != 0:
                raise ValueError(
                    f"patches_per_side ({gh if gh == gw else self.patch_grid}) must be divisible by "
                    f"identity_downsample ({self.identity_downsample})"
                )
            patches_per_frame = gh * gw
            self.num_query_tokens = self.num_cameras * patches_per_frame
            self.out_dim = self.backbone_dim
            self.resampler = _SelfAttnResampler(
                dim=self.backbone_dim,
                depth=int(selfattn_depth),
                n_heads=int(selfattn_heads),
                num_cameras=self.num_cameras,
                patches_per_side=self.patches_per_side,
                ffn_mult=int(selfattn_ffn_mult),
                qk_norm=bool(selfattn_qk_norm),
                grad_checkpointing=bool(resampler_grad_checkpointing),
            )
        else:
            raise ValueError(
                f"unknown resampler_type {self.resampler_type!r}; "
                "valid: 'qformer', 'identity', 'selfattn'"
            )

    @property
    def patches_per_side(self) -> int:
        """The square token grid's side. No grid (qformer): AttributeError, so ``getattr(enc, "patches_per_side", d)``
        reads ``d``. A rectangle: RuntimeError, which that ``getattr`` does not swallow."""
        gh, gw = self.patch_grid
        if gh != gw:
            raise RuntimeError(
                f"patches_per_side on a {gh}x{gw} token grid: this reader assumes a square; port it to patch_grid "
                "(utils.image_fit.patch_grid_hw)"
            )
        return gh

    @property
    def image_size(self) -> int:
        """The square input's side in pixels. A rectangle raises, for the same reason as ``patches_per_side``."""
        if self.image_hw and self.image_hw[0] != self.image_hw[1]:
            raise RuntimeError(f"image_size on a {self.image_hw[0]}x{self.image_hw[1]} input: this reader assumes a "
                               "square; port it to image_hw")
        return self._image_side

    def _backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        """Run the VFM and return patch features [N, P, dim] (no CLS).

        Frozen (default): wrapped in no_grad.

        ``feature_layers is None`` (default): the single final-layer tap. Else
        the hub ``get_intermediate_layers`` path: the mean of the listed
        blocks' outputs, each through the backbone's one final LayerNorm (as in
        FlowWM). The hub path always runs ALL blocks regardless of
        ``max(feature_layers)``.
        """
        if self.feature_layers is None:
            if self.trainable_backbone:
                feats = self.backbone.forward_features(x)
            else:
                with torch.no_grad():
                    feats = self.backbone.forward_features(x)
            return feats["x_norm_patchtokens"]

        n = [l - 1 for l in self.feature_layers]
        if self.trainable_backbone:
            outs = self.backbone.get_intermediate_layers(x, n=n, norm=True)
        else:
            with torch.no_grad():
                outs = self.backbone.get_intermediate_layers(x, n=n, norm=True)
        return torch.stack(outs, dim=0).mean(dim=0)

    @torch.no_grad()
    def backbone_taps(self, x_preprocessed: torch.Tensor) -> list[torch.Tensor]:
        """Per-layer normed patch tokens for ``feature_layers``, pre-mean.

        Monitoring only — never called from ``forward()``/``_backbone_features``,
        so it never enters the compiled train step. Raises if
        ``feature_layers`` is None: the single-tap path has nothing to
        report per layer.
        """
        if self.feature_layers is None:
            raise ValueError(
                "backbone_taps() requires feature_layers to be set (got "
                "None); the single final-layer tap has no per-layer taps "
                "to report"
            )
        n = [l - 1 for l in self.feature_layers]
        outs = self.backbone.get_intermediate_layers(x_preprocessed, n=n, norm=True)
        return list(outs)

    @property
    def tap_name(self) -> str:
        """Identifies the encoder's feature tap; the head script stores/compares this."""
        if self.feature_layers is None:
            return "final_layer_x_norm_patchtokens"
        return "mean_ln_layers_" + "_".join(str(l) for l in self.feature_layers)

    def _check_cameras(self, frames_per_camera: list[torch.Tensor]) -> tuple[int, int]:
        if not frames_per_camera:
            raise ValueError("frames_per_camera must contain at least one camera")
        if len(frames_per_camera) != self.num_cameras:
            raise ValueError(
                f"expected {self.num_cameras} cameras, got {len(frames_per_camera)}"
            )
        B, T = frames_per_camera[0].shape[:2]
        for cam in frames_per_camera:
            if cam.shape[:2] != (B, T):
                raise ValueError(f"Inconsistent (B, T) across cameras: got {cam.shape[:2]} vs {(B, T)}")
        return B, T

    def _camera_features(self, frames_per_camera: list[torch.Tensor]) -> list[torch.Tensor]:
        """Per camera, the backbone's patch features of every raw frame,
        ``[B*T_raw, P, backbone_dim]`` (the tap mean under ``feature_layers``;
        before temporal pooling, concatenation and the resampler)."""
        kv_per_cam = []
        for cam in frames_per_camera:
            x = cam.flatten(0, 1)  # [B*T, 3, H, W]
            x = self.preprocess(x)
            if self.trainable_backbone:
                feats = self._backbone_features(x)  # [B*T, P, backbone_dim]
            else:
                with torch.no_grad():
                    feats = self._backbone_features(x)
            kv_per_cam.append(feats)
        return kv_per_cam

    def frame_features(self, frames_per_camera: list[torch.Tensor]) -> list[torch.Tensor]:
        """The per-camera, per-raw-frame patch features ``forward`` pools z
        from (``_camera_features``): one ``[B*T_raw, P, backbone_dim]`` per
        camera. Used by the Gram anchoring loss."""
        self._check_cameras(frames_per_camera)
        return self._camera_features(frames_per_camera)

    def forward(
        self, frames_per_camera: list[torch.Tensor], return_frame_feats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode multi-camera video frames to per-frame latent tokens.

        Args:
            frames_per_camera: list of length ``n_cameras``, each tensor shaped
                ``[B, T, 3, H, W]`` (uint8 or float).
            return_frame_feats: also return the per-camera, per-raw-frame
                patch features z is pooled from (``frame_features``; with grad
                under ``trainable_backbone``): the Gram loss's student.

        Returns:
            ``z`` of shape ``[B, T, num_query_tokens, out_dim]``, or
            ``(z, frame_feats)`` with ``return_frame_feats``.
        """
        B, T = self._check_cameras(frames_per_camera)

        # Pack all (camera, batch, time) into a single fold for one backbone call per camera.
        # Concatenate camera patch tokens along the patch axis so the resampler sees them jointly.
        kv_per_cam = self._camera_features(frames_per_camera)

        kv = torch.cat(kv_per_cam, dim=1)        # [B*T, n_cam*P, backbone_dim]
        z = self._pool_and_resample(kv, B, T)
        return (z, kv_per_cam) if return_frame_feats else z

    def _pool_and_resample(self, kv: torch.Tensor, B: int, T: int) -> torch.Tensor:
        """``forward``'s tail: temporal pooling (+ LN), then the resampler, on
        the camera-concatenated ``[B*T_raw, n_cam*P, backbone_dim]``."""

        if self.temporal_pool != "none":
            # [B*T_raw, n_cam*P, D] -> [B*T_lat, n_cam*P, D]; T becomes T_lat for
            # every consumer below (the resampler runs on the pooled frames).
            kv, T = causal_temporal_pool(kv, B, T, self.temporal_group)
            if self.temporal_pool_norm:
                kv = F.layer_norm(kv, (kv.shape[-1],))

        if self.resampler_type == "identity":
            return kv.view(B, T, self.num_query_tokens, self.out_dim)

        if self.resampler_type == "selfattn":
            kv = self.resampler(kv)                # [B*T, n_cam*P, backbone_dim], step-0 == identity
            return kv.view(B, T, self.num_query_tokens, self.out_dim)

        kv = self.kv_proj(kv)                     # [B*T, n_cam*P, out_dim]

        BT = kv.shape[0]
        q = self.queries.unsqueeze(0).expand(BT, -1, -1).contiguous()  # [B*T, N, out_dim]
        for layer in self.layers:
            q = layer(q, kv)
        q = self.final_norm(q)

        return q.view(B, T, self.num_query_tokens, self.out_dim)

    def latent_raw_indices(self, T_raw: int) -> list[int]:
        """Raw-frame index that stands for each latent frame: frame 0, then the
        LAST raw frame of every pooled group (the causal read point). Identity
        ``list(range(T_raw))`` without pooling."""
        g = self.temporal_group
        if g == 1:
            return list(range(int(T_raw)))
        if (int(T_raw) - 1) % g != 0:
            raise ValueError(f"T_raw={T_raw} is not 1 + {g}·k")
        return [0] + [g * i for i in range(1, 1 + (int(T_raw) - 1) // g)]

    def train(self, mode: bool = True):  # type: ignore[override]
        super().train(mode)
        # Backbone always stays in eval (frozen BN/dropout if any).
        self.backbone.eval()
        return self
