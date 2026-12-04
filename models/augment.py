"""Train-time image augmentation applied on the GPU inside ``DPCModel.forward``.

``color_jitter_frames`` is OpenWAM's ``VideoColorJitter`` (their
``dataloader/transforms/video.py``) in tensor form: brightness / contrast /
saturation factors ``1 + U(−s, s)``, ONE factor set per sample shared across
the clip's frames and cameras (OpenWAM jitters the composited multi-camera
canvas, so its cameras share the factors too), hue never applied (their
PIL-only path applies none either). PIL ``ImageEnhance`` semantics:

* Brightness: ``x · f_b`` (blend toward black).
* Contrast: blend toward a solid image of the FRAME's luma mean
  (``ImageEnhance.Contrast`` degenerates to ``image.convert("L")``'s mean).
* Color (saturation): blend toward the frame's luma image.

Each step is clamped to [0, 1] (PIL clips to 8 bit); the 8-bit rounding
between PIL steps is not reproduced. Luma is ITU-R 601-2 (PIL's ``L``).

The op runs on the GPU rather than in the loader to keep the dataloader
workers' CPU cost low.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

_LUMA = (0.299, 0.587, 0.114)


def _luma(x: torch.Tensor) -> torch.Tensor:
    """``[..., 3, H, W]`` float -> ``[..., 1, H, W]`` luma."""
    return (
        _LUMA[0] * x[..., 0:1, :, :]
        + _LUMA[1] * x[..., 1:2, :, :]
        + _LUMA[2] * x[..., 2:3, :, :]
    )


def color_jitter_factors(
    B: int, strengths: Sequence[float], device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """One ``[B, 3]`` factor set (brightness, contrast, saturation) per sample:
    ``1 + U(−s, s)`` per channel, one RNG draw."""
    s = torch.tensor([float(v) for v in strengths], device=device, dtype=dtype)
    u = torch.rand(B, 3, device=device, dtype=dtype)
    return 1.0 + (2.0 * u - 1.0) * s


def apply_color_jitter(x: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
    """Jitter ``x`` ``[B, T, 3, H, W]`` (uint8 or float in [0, 1]) with the
    per-sample ``factors`` ``[B, 3]``; returns float in [0, 1]."""
    if x.dtype == torch.uint8:
        x = x.to(factors.dtype) / 255.0
    else:
        x = x.to(factors.dtype)
    fb = factors[:, 0].view(-1, 1, 1, 1, 1)
    fc = factors[:, 1].view(-1, 1, 1, 1, 1)
    fs = factors[:, 2].view(-1, 1, 1, 1, 1)
    x = (x * fb).clamp(0.0, 1.0)
    mean = _luma(x).mean(dim=(-1, -2), keepdim=True)          # [B, T, 1, 1, 1]
    x = (mean + (x - mean) * fc).clamp(0.0, 1.0)
    gray = _luma(x)                                            # [B, T, 1, H, W]
    x = (gray + (x - gray) * fs).clamp(0.0, 1.0)
    return x


def color_jitter_frames(
    frames_per_camera: list[torch.Tensor], strengths: Sequence[float]
) -> list[torch.Tensor]:
    """Apply one per-sample factor set to every camera's ``[B, T, 3, H, W]``
    clip. Frames leave as float in [0, 1] (``DPCEncoder`` accepts both)."""
    ref = frames_per_camera[0]
    factors = color_jitter_factors(ref.shape[0], strengths, ref.device)
    return [apply_color_jitter(x, factors) for x in frames_per_camera]


# ----- random crop-resize (model.random_crop_scale) ------------------------ #
#
# One crop per (sample, camera), shared by every frame of that camera's clip
# (window AND far frames): a per-frame crop would inject fake camera motion
# into the frame-to-frame signal the world-model loss trains on. ``s`` is the
# crop's SIDE fraction (same convention as ``data.crop_scale``), the aspect is
# kept, and the centre is uniform over the positions that keep the crop inside
# the frame. The crop is resampled back to the input size with a bilinear
# ``grid_sample`` (align_corners=False, F.interpolate's convention); s = 1
# with a centred crop samples exactly at the input pixel centres (identity up
# to float rounding of the grid).


def crop_resize_params(
    B: int, n_cam: int, scale: Sequence[float], device: torch.device, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(s [B, n_cam], c [B, n_cam, 2])``: side fraction ``s ~ U(lo, hi)`` and
    the crop centre ``c`` in normalized [-1, 1] coordinates (x, y), each
    ``U(-(1 - s), 1 - s)`` so the crop stays inside the frame. Two RNG draws."""
    lo, hi = float(scale[0]), float(scale[1])
    s = lo + (hi - lo) * torch.rand(B, n_cam, device=device, dtype=dtype)
    u = torch.rand(B, n_cam, 2, device=device, dtype=dtype)
    c = (2.0 * u - 1.0) * (1.0 - s).unsqueeze(-1)
    return s, c


def apply_crop_resize(x: torch.Tensor, s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Crop-resize ``x`` ``[B, T, 3, H, W]`` (uint8 or float in [0, 1]) with
    the per-sample side fraction ``s`` ``[B]`` and centre ``c`` ``[B, 2]``
    (normalized (x, y)); every frame of sample b uses sample b's crop. Returns
    float in [0, 1] at the input size."""
    B, T, C, H, W = x.shape
    if x.dtype == torch.uint8:
        x = x.to(torch.float32) / 255.0
    else:
        x = x.to(torch.float32)
    s = s.to(torch.float32)
    c = c.to(torch.float32)
    zero = torch.zeros_like(s)
    # input coord = s * output coord + c (per axis): rows [s, 0, cx], [0, s, cy]
    theta = torch.stack(
        [torch.stack([s, zero, c[:, 0]], dim=-1), torch.stack([zero, s, c[:, 1]], dim=-1)], dim=1
    )                                                            # [B, 2, 3]
    theta = theta.unsqueeze(1).expand(B, T, 2, 3).reshape(B * T, 2, 3)
    # fp32 grid + sample even under the training forward's bf16 autocast: eager affine_grid runs a bmm, and in bf16 its
    # coordinates are visibly rounded; the compiled decomposition is fp32 either way
    with torch.autocast(device_type=x.device.type, enabled=False):
        grid = torch.nn.functional.affine_grid(theta, [B * T, C, H, W], align_corners=False)
        out = torch.nn.functional.grid_sample(
            x.reshape(B * T, C, H, W), grid, mode="bilinear", padding_mode="border", align_corners=False
        )
    return out.reshape(B, T, C, H, W).clamp(0.0, 1.0)


def crop_resize_frames(
    frames_per_camera: list[torch.Tensor],
    scale: Sequence[float],
    extra_per_camera: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """One crop per (sample, camera) applied to every camera's ``[B, T, 3, H,
    W]`` clip and, with the SAME crop, to that camera's ``extra_per_camera``
    clip (the far frames). Frames leave as float in [0, 1]."""
    ref = frames_per_camera[0]
    s, c = crop_resize_params(ref.shape[0], len(frames_per_camera), scale, ref.device)
    out = [apply_crop_resize(x, s[:, i], c[:, i]) for i, x in enumerate(frames_per_camera)]
    extra = None
    if extra_per_camera is not None:
        if len(extra_per_camera) != len(frames_per_camera):
            raise ValueError(
                f"{len(extra_per_camera)} far clips for {len(frames_per_camera)} cameras"
            )
        extra = [apply_crop_resize(x, s[:, i], c[:, i]) for i, x in enumerate(extra_per_camera)]
    return out, extra
