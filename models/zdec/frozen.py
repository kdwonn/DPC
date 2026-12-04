"""The decoder's two frozen modules: the pretrain's EMA target encoder ξ and the Wan2.2 VAE38.

ξ: the world model's z targets are ξ(frames) (``models/dpc.py``, ``z_tgt = self._target_enc[0](cam_frames)``), so the
decoder is conditioned in ξ-space. With ``trainer.use_ema=false`` a pretrain checkpoint's ``custom_checkpoint_0.pkl`` IS
ξ: an ``AveragedModel`` state dict (``module.*`` + ``n_averaged``) of a ``DPCEncoder``. ``load_xi_encoder`` rebuilds
the encoder from that run's ``.hydra/config.yaml`` (``model.encoder``) with the backbone frozen, strips ``module.``,
drops ``n_averaged`` and loads strictly.

VAE: ``ClipVAE`` wraps the vendored ``WanVideoVAE38`` (``models/wan/vae.py``). ``Wan2.2_VAE.pth`` (official release)
holds bare keys (``encoder.* / decoder.* / conv1.* / conv2.*``) = ``VideoVAE38_`` attribute names; they load under the
``model.`` prefix of the wrapper. Pixels go in as [−1, 1]; ``encode`` returns the
posterior mean normalized per channel ((mu − mean)/std, Wan's 48 constants), ``decode`` undoes it and clamps.
A 17-frame clip (T = 1 + 4k) → 5 latents: frame 0 alone, then chunks of 4 — the same partition as ξ's causal pool.
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger("dpc.models.zdec")


def _load_state(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 — our own checkpoint files; fall back to a full unpickle
        return torch.load(path, map_location="cpu", weights_only=False)


def load_xi_encoder(run_cfg: str | Path, xi_path: str | Path) -> nn.Module:
    """Frozen ``DPCEncoder`` with ξ weights. ``run_cfg``: the pretrain run's ``.hydra/config.yaml``; ``xi_path``: a
    checkpoint's ``custom_checkpoint_0.pkl`` (or a plain encoder state dict)."""
    import hydra
    from omegaconf import OmegaConf
    from utils.checkpoint import load_run_config

    cfg = load_run_config(str(run_cfg))
    enc_cfg = OmegaConf.to_container(cfg.model.encoder, resolve=False)
    enc_cfg["trainable_backbone"] = False          # frozen: no backbone activations kept for grad
    enc_cfg["backbone_grad_checkpointing"] = False
    encoder = hydra.utils.instantiate(OmegaConf.create(enc_cfg))
    state = _load_state(Path(xi_path))
    if any(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items() if k.startswith("module.")}
    state.pop("n_averaged", None)
    encoder.load_state_dict(state, strict=True)
    encoder.eval().requires_grad_(False)
    logger.info("[zdec] ξ encoder: %s (%d tensors) from %s", type(encoder).__name__, len(state), xi_path)
    return encoder


class ClipVAE(nn.Module):
    """Batched per-camera clip encode / decode on the VAE38 latent.

    ``encode(cams)``: ``cams`` = list of ``[B, T, 3, H, W]`` float in [0, 1] (one per camera) → ``[B, T_lat, n_cams·h·w,
    48]`` (camera-major, row-major — z's token order). ``decode(lat, n_cams)`` is the inverse up to the VAE's error,
    returning the same list form in [0, 1]. Runs under ``no_grad`` with autocast off, in ``dtype``.
    """

    def __init__(self, vae_path: str | Path | None, dtype: str = "bfloat16"):
        super().__init__()
        from models.wan.vae import WanVideoVAE38

        self.wrap = WanVideoVAE38()
        if vae_path is not None:
            sd = _load_state(Path(vae_path))
            if isinstance(sd, dict) and "model_state" in sd:
                sd = sd["model_state"]
            self.wrap.load_state_dict({"model." + k: v for k, v in sd.items()}, strict=True)
            logger.info("[zdec] VAE38: %d tensors from %s", len(sd), vae_path)
        self.dtype = getattr(torch, str(dtype))
        self.wrap.to(self.dtype).eval().requires_grad_(False)
        self.z_dim = int(self.wrap.z_dim)

    @property
    def scale(self) -> list[torch.Tensor]:
        return self.wrap.scale

    @torch.no_grad()
    def encode(self, cams: list[torch.Tensor]) -> torch.Tensor:
        B, T = cams[0].shape[:2]
        if (T - 1) % 4 != 0:
            raise ValueError(f"VAE38 needs T = 1 + 4k frames, got {T} (encode would drop the tail silently)")
        n = len(cams)
        x = torch.stack(cams, dim=1).flatten(0, 1)                         # [B·n, T, 3, H, W]
        x = (x.to(self.dtype) * 2.0 - 1.0).permute(0, 2, 1, 3, 4)          # [B·n, 3, T, H, W] in [-1, 1]
        dev = x.device.type
        with torch.autocast(device_type=dev, enabled=False):
            mu = self.wrap.model.encode(x, [s.to(x.device) for s in self.scale])   # [B·n, C, T_lat, h, w]
        C, Tl, h, w = mu.shape[1:]
        mu = mu.view(B, n, C, Tl, h, w).permute(0, 3, 1, 4, 5, 2)          # [B, T_lat, n, h, w, C]
        return mu.reshape(B, Tl, n * h * w, C).float()

    @torch.no_grad()
    def decode(self, lat: torch.Tensor, n_cams: int, grid: tuple[int, int]) -> list[torch.Tensor]:
        B, Tl, N, C = lat.shape
        h, w = int(grid[0]), int(grid[1])
        if N != n_cams * h * w:
            raise ValueError(f"{N} tokens != {n_cams} cams × {h}×{w}")
        x = lat.view(B, Tl, n_cams, h, w, C).permute(0, 2, 5, 1, 3, 4).reshape(B * n_cams, C, Tl, h, w)
        x = x.to(self.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            video = self.wrap.model.decode(x, [s.to(x.device) for s in self.scale]).clamp_(-1, 1)  # [B·n, 3, T, H, W]
        video = ((video.float() + 1.0) / 2.0).permute(0, 2, 1, 3, 4)       # [B·n, T, 3, H, W] in [0, 1]
        video = video.reshape(B, n_cams, *video.shape[1:])
        return [video[:, i] for i in range(n_cams)]
