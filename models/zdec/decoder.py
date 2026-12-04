"""``VideoDecoder`` — the Trainer-facing z → video decoder.

Training step (``forward``), all frozen parts under ``no_grad``:
  1. the loader's 17-frame, 3-camera clip (uint8 ``[B, 17, 3, 224, 224]`` per view) → optional crop-resize U(lo, hi),
     ONE crop per (sample, camera) shared by the ξ branch and the VAE branch;
  2. z = ξ(frames) ``[B, 5, 588, 768]`` (per-token LN'd) and x₀ = VAE38(frames) ``[B, 5, 588, 48]``, the same frame
     partition (frame 0 alone, then 4 → 1) and the same token order;
  3. diffusion forcing: τ_t ~ U(0, 1) per latent frame, shared by the cameras of that frame; x_τ = (1−τ)x₀ + τε,
     target v = ε − x₀ (rectified flow, τ = 1 is noise — the repo's convention);
  4. condition noise (for the world model's prediction error): σ_t per latent frame, 0 w.p. ``sigma_zero_prob`` else
     U(0, ``sigma_max``); z̃ = LN(z + σ_t ε'); σ_t is an input of the DiT (an inference knob). Whole-sample condition
     dropout to a learned null token w.p. ``cond_drop_prob`` (σ = 0 there);
  5. MSE on v̂, averaged over valid tokens: ``view_valid`` (missing cameras are zero frames) × ``frame_valid``
     (tail-padded latents).

Frozen modules live in a plain tuple (``self._frozen``), not as registered submodules, so the state_dict, the
optimizer, DDP and a model-EMA deepcopy only ever see the DiT and the null token. ``train.py`` attaches them after
the EMA is built (``build_frozen`` → ``attach_frozen`` on the model and on the EMA copy); tests attach stubs.
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.augment import crop_resize_frames

from .dit import ZDecDiT

logger = logging.getLogger("dpc.models.zdec")


def shift_time(t: torch.Tensor, shift: float) -> torch.Tensor:
    """SD3 / Wan time shift ``s·t / (1 + (s − 1)·t)`` (identity at s = 1)."""
    s = float(shift)
    return s * t / (1.0 + (s - 1.0) * t)


class VideoDecoder(nn.Module):
    def __init__(
        self,
        *,
        dit: dict,
        cameras: list[str],
        num_frames: int = 5,
        grid: tuple[int, int] = (14, 14),
        latent_channels: int = 48,
        z_channels: int = 768,
        encoder_run_cfg: str | None = None,
        xi_path: str | None = None,
        vae_path: str | None = None,
        vae_dtype: str = "bfloat16",
        cond_drop_prob: float = 0.1,
        sigma_max: float = 0.0,
        sigma_zero_prob: float = 0.2,
        random_crop_scale: tuple[float, float] | None = None,
        compile_dit: bool = False,
        compile_frozen: tuple[str, ...] | list[str] = (),
        cudnn_benchmark: bool = False,
        val_decode_clips: int = 4,
        val_decode_steps: int = 8,
    ):
        super().__init__()
        self.cameras = list(cameras)
        self.n_cams = len(self.cameras)
        self.num_frames = int(num_frames)
        self.grid = (int(grid[0]), int(grid[1]))
        self.n_raw = self.n_cams * self.grid[0] * self.grid[1]
        self.latent_channels, self.z_channels = int(latent_channels), int(z_channels)
        self.encoder_run_cfg, self.xi_path, self.vae_path = encoder_run_cfg, xi_path, vae_path
        self.vae_dtype = str(vae_dtype)
        self.cond_drop_prob = float(cond_drop_prob)
        self.sigma_max = float(sigma_max)
        self.sigma_zero_prob = float(sigma_zero_prob)
        if self.sigma_max < 0 or not 0.0 <= self.sigma_zero_prob <= 1.0 or not 0.0 <= self.cond_drop_prob < 1.0:
            raise ValueError("need sigma_max >= 0, sigma_zero_prob in [0, 1], cond_drop_prob in [0, 1)")
        self.random_crop_scale = None if random_crop_scale is None else (float(random_crop_scale[0]), float(random_crop_scale[1]))
        self.compile_dit = bool(compile_dit)
        self.compile_frozen = tuple(str(k) for k in compile_frozen)
        if not set(self.compile_frozen) <= {"vae", "xi"}:
            raise ValueError(f"compile_frozen must be a subset of [vae, xi], got {list(self.compile_frozen)}")
        self.cudnn_benchmark = bool(cudnn_benchmark)
        self.val_decode_clips, self.val_decode_steps = int(val_decode_clips), int(val_decode_steps)

        self.dit = ZDecDiT(
            **dict(dit), latent_channels=self.latent_channels, z_channels=self.z_channels,
            grid=self.grid, n_cams=self.n_cams,
        )
        # Learned null condition: one z-space vector at every token (RoPE still gives position). Per-element std 1,
        # the scale of LN'd z; a zero vector would sit off that manifold.
        self.null_z = nn.Parameter(torch.randn(self.z_channels))
        self._frozen: tuple = ()     # (encoder, vae) — never registered
        self._dit_call: tuple = ()   # (compiled dit,) when compile_dit

    # ------------------------------------------------------------------ #
    # frozen modules                                                      #
    # ------------------------------------------------------------------ #

    def build_frozen(self, device: torch.device | str) -> tuple[nn.Module, nn.Module]:
        """Build ξ and the VAE from the configured paths (does not attach).

        The frozen encode is the largest part of a training step, so it is sped up here, once, on the shared modules
        (the EMA copy attaches the same tuple). ``compile_frozen``: ``vae`` compiles the VAE38 encoder module (its
        chunk loop and feature caches stay eager), ``xi`` the ξ backbone feature call. ``cudnn_benchmark`` sets
        torch.backends.cudnn.benchmark for the process (the clip shapes are fixed, so the autotuning runs once per
        shape).
        """
        from .frozen import ClipVAE, load_xi_encoder

        for name in ("encoder_run_cfg", "xi_path", "vae_path"):
            p = getattr(self, name)
            if p is None or not Path(p).exists():
                raise FileNotFoundError(f"model.{name} = {p!r} does not exist")
        if self.cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
        enc = load_xi_encoder(self.encoder_run_cfg, self.xi_path).to(device)
        vae = ClipVAE(self.vae_path, dtype=self.vae_dtype).to(device)
        if "vae" in self.compile_frozen:
            vae.wrap.model.encoder = torch.compile(vae.wrap.model.encoder, dynamic=False)
        if "xi" in self.compile_frozen:
            # an instance attribute shadowing the bound method: forward() calls self._backbone_features(...)
            enc._backbone_features = torch.compile(enc._backbone_features, dynamic=False)
        return enc, vae

    def attach_frozen(self, frozen: tuple[nn.Module, nn.Module]) -> None:
        enc, vae = frozen
        if int(getattr(enc, "num_cameras", self.n_cams)) != self.n_cams:
            raise ValueError(f"encoder has {enc.num_cameras} cameras, decoder {self.n_cams}")
        self._frozen = (enc, vae)
        if self.compile_dit and not self._dit_call:
            self._dit_call = (torch.compile(self.dit),)

    @property
    def encoder(self) -> nn.Module:
        if not self._frozen:
            raise RuntimeError("frozen ξ / VAE not attached: call attach_frozen(build_frozen(device)) first")
        return self._frozen[0]

    @property
    def vae(self) -> nn.Module:
        if not self._frozen:
            raise RuntimeError("frozen ξ / VAE not attached: call attach_frozen(build_frozen(device)) first")
        return self._frozen[1]

    def _run_dit(self, x_t, z, tau, sigma):
        fn = self._dit_call[0] if (self._dit_call and self.training) else self.dit
        return fn(x_t, z, tau, sigma)

    # ------------------------------------------------------------------ #
    # encoding                                                            #
    # ------------------------------------------------------------------ #

    def _frames(self, video: dict, augment: bool) -> list[torch.Tensor]:
        cams = [video[name] for name in self.cameras]
        if augment and self.random_crop_scale is not None:
            cams, _ = crop_resize_frames(cams, self.random_crop_scale)       # float [0, 1], one crop per (b, cam)
        else:
            cams = [c.float() / 255.0 if c.dtype == torch.uint8 else c.float() for c in cams]
        return cams

    @torch.no_grad()
    def encode(self, cams: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """``(z [B, T, N, 768] fp32, x0 [B, T, N, 48] fp32)`` of float [0, 1] frames."""
        z = self.encoder(cams).float()
        x0 = self.vae.encode(cams)
        if z.shape[:3] != x0.shape[:3]:
            raise RuntimeError(f"z {tuple(z.shape)} and VAE latent {tuple(x0.shape)} disagree on [B, T, N]")
        return z, x0

    def token_valid(self, B: int, T: int, view_valid, frame_valid, device) -> torch.Tensor:
        """``[B, T, N]`` float mask: camera valid × latent frame valid."""
        per_cam = self.grid[0] * self.grid[1]
        m = torch.ones(B, T, self.n_raw, device=device)
        if view_valid is not None:
            m = m * view_valid.to(device).float().repeat_interleave(per_cam, dim=1)[:, None, :]
        if frame_valid is not None:
            m = m * frame_valid.to(device).float()[:, :, None]
        return m

    def condition(self, z: torch.Tensor, sigma: torch.Tensor, drop: torch.Tensor | None = None, noise: bool = True) -> torch.Tensor:
        """z̃ = LN(z + σ_t ε) (σ per latent frame), the null token where ``drop`` [B] is set. ``noise=False`` keeps
        z (only re-LN'd) — the label-only inference mode."""
        if noise:
            z = z + sigma[:, :, None, None].to(z.dtype) * torch.randn_like(z)
        z = F.layer_norm(z.float(), (z.shape[-1],))
        if drop is not None and bool(drop.any()):
            z = torch.where(drop[:, None, None, None], self.null_z.float().expand_as(z), z)
        return z

    # ------------------------------------------------------------------ #
    # training                                                            #
    # ------------------------------------------------------------------ #

    def forward(self, video: dict, view_valid: torch.Tensor | None = None, frame_valid: torch.Tensor | None = None,
                **_: object) -> dict[str, torch.Tensor]:
        cams = self._frames(video, augment=self.training)
        z, x0 = self.encode(cams)
        B, T, N, C = x0.shape
        if T != self.num_frames:
            raise ValueError(f"expected {self.num_frames} latent frames, got {T} (loader window vs model.num_frames)")
        dev = x0.device
        tau = torch.rand(B, T, device=dev)
        eps = torch.randn_like(x0)
        x_t = (1.0 - tau[:, :, None, None]) * x0 + tau[:, :, None, None] * eps
        sigma = self.sigma_max * torch.rand(B, T, device=dev)
        sigma = torch.where(torch.rand(B, T, device=dev) < self.sigma_zero_prob, torch.zeros_like(sigma), sigma)
        drop = torch.rand(B, device=dev) < self.cond_drop_prob if self.training else None
        if drop is not None:
            sigma = torch.where(drop[:, None], torch.zeros_like(sigma), sigma)
        z_c = self.condition(z, sigma, drop)
        v_hat = self._run_dit(x_t, z_c, tau, sigma)
        err = (v_hat.float() - (eps - x0)).pow(2).mean(dim=-1)               # [B, T, N]
        w = self.token_valid(B, T, view_valid, frame_valid, dev)
        denom = w.sum().clamp_min(1.0)
        loss = (err * w).sum() / denom
        # null_z reaches the graph only in steps where some sample dropped its condition; the zero-weight term keeps
        # it in every step's graph so DDP (find_unused_parameters off) sees a gradient for every parameter.
        loss = loss + 0.0 * self.null_z.sum()
        out = {"loss": loss}
        with torch.no_grad():
            w0, wr = w[:, :1], w[:, 1:]
            out["loss_lat0"] = (err[:, :1] * w0).sum() / w0.sum().clamp_min(1.0)
            out["loss_lat1_4"] = (err[:, 1:] * wr).sum() / wr.sum().clamp_min(1.0)
            tok = (err * w).sum(dim=-1) / w.sum(dim=-1).clamp_min(1.0)        # [B, T] per-frame loss
            hi = (tau >= 0.5).float() * (w.sum(dim=-1) > 0).float()
            lo = (tau < 0.5).float() * (w.sum(dim=-1) > 0).float()
            out["loss_tau_lo"] = (tok * lo).sum() / lo.sum().clamp_min(1.0)
            out["loss_tau_hi"] = (tok * hi).sum() / hi.sum().clamp_min(1.0)
            out["valid_frac"] = w.mean()
            out["x0_rms"] = x0.pow(2).mean().sqrt()
        return out

    # ------------------------------------------------------------------ #
    # sampling                                                            #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def sample(
        self,
        z: torch.Tensor,
        *,
        steps: int = 8,
        shift: float = 1.0,
        cfg_scale: float = 1.0,
        sigma: float | torch.Tensor = 0.0,
        sigma_noise: bool = False,
        ctx_latent: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Euler rectified-flow sampling of the VAE latent ``[B, T, N, 48]`` given z ``[B, T, N, 768]``.

        All latents start at τ = 1 and step together on the (shifted) grid. ``ctx_latent`` ``[B, N, 48]``: latent 0
        is held clean at τ = 0 (the observed frame) and re-imposed after every step — the frame-0 context mode; else
        z-only. ``sigma`` (scalar or ``[B, T]``) is the condition-noise label; ``sigma_noise`` also adds that noise
        to z (label + noise) instead of label only. ``cfg_scale`` ≠ 1 mixes in the null-condition velocity."""
        B, T, N, _ = z.shape
        dev = z.device
        sig = sigma if torch.is_tensor(sigma) else torch.full((B, T), float(sigma), device=dev)
        sig = sig.to(dev).float().expand(B, T)
        z_c = self.condition(z.float(), sig, noise=sigma_noise)
        z_null = self.null_z.float().expand_as(z_c) if cfg_scale != 1.0 else None
        x = torch.randn(B, T, N, self.latent_channels, device=dev, generator=generator)
        if ctx_latent is not None:
            x[:, 0] = ctx_latent.to(x.dtype)
        grid = shift_time(torch.linspace(1.0, 0.0, int(steps) + 1, device=dev), shift)
        for i in range(int(steps)):
            t, t_next = float(grid[i]), float(grid[i + 1])
            tau = torch.full((B, T), t, device=dev)
            if ctx_latent is not None:
                tau[:, 0] = 0.0
            v = self.dit(x, z_c, tau, sig).float()
            if z_null is not None:
                v_u = self.dit(x, z_null, tau, torch.zeros_like(sig)).float()
                v = v_u + cfg_scale * (v - v_u)
            x = x + (t_next - t) * v
            if ctx_latent is not None:
                x[:, 0] = ctx_latent.to(x.dtype)
        return x

    @torch.no_grad()
    def decode_latent(self, lat: torch.Tensor) -> list[torch.Tensor]:
        """VAE latent ``[B, T, N, 48]`` → per-camera ``[B, 1 + 4(T−1), 3, H, W]`` in [0, 1]."""
        return self.vae.decode(lat, self.n_cams, self.grid)

    # ------------------------------------------------------------------ #
    # validation decode (Trainer hook)                                    #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def val_decode(self, batch: dict, *, global_step: int, out_dir: str | None = None) -> dict[str, float]:
        """Decode the first ``val_decode_clips`` clips of a val batch from oracle z, z-only and with the real frame 0;
        report PSNR against the frames and against the VAE round trip (the ceiling), and the cycle error
        rms(LN ξ(decoded) − z) / rms(z) on valid cameras. ``out_dir`` set: also write a filmstrip PNG."""
        was_training = self.training
        self.eval()
        try:
            n = min(self.val_decode_clips, batch["video"][self.cameras[0]].shape[0])
            video = {k: v[:n] for k, v in batch["video"].items()}
            view_valid = batch.get("view_valid")
            view_valid = None if view_valid is None else view_valid[:n]
            cams = self._frames(video, augment=False)
            dev = cams[0].device
            ac = torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
            with ac:
                z, x0 = self.encode(cams)
                g = torch.Generator(device=dev).manual_seed(1234 + int(global_step) % 997)
                lat_z = self.sample(z, steps=self.val_decode_steps, generator=g)
                lat_c = self.sample(z, steps=self.val_decode_steps, ctx_latent=x0[:, 0], generator=g)
            gt = cams
            recon = self.decode_latent(x0)
            dec_z = self.decode_latent(lat_z)
            dec_c = self.decode_latent(lat_c)
            vv = torch.ones(n, self.n_cams, device=dev) if view_valid is None else view_valid.to(dev).float()

            def psnr(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
                mse = torch.stack([(x - y).pow(2).flatten(1).mean(1) for x, y in zip(a, b)], 1)   # [n, cams]
                p = -10.0 * torch.log10(mse.clamp_min(1e-10))
                return float((p * vv).sum() / vv.sum().clamp_min(1.0))

            def cycle(dec: list[torch.Tensor]) -> float:
                with ac:
                    z2 = self.encoder(dec).float()
                z2 = F.layer_norm(z2, (z2.shape[-1],))
                w = vv.repeat_interleave(self.grid[0] * self.grid[1], dim=1)[:, None, :, None]
                return float(((z2 - z).pow(2) * w).sum().sqrt() / ((z.pow(2) * w).sum().sqrt()).clamp_min(1e-8))

            out = {
                "dec_psnr_vae_ceiling": psnr(recon, gt),
                "dec_psnr_zonly": psnr(dec_z, gt),
                "dec_psnr_frame0": psnr(dec_c, gt),
                "dec_psnr_zonly_vs_vae": psnr(dec_z, recon),
                "dec_cycle_zonly": cycle(dec_z),
                "dec_cycle_frame0": cycle(dec_c),
                "dec_cycle_vae": cycle(recon),
            }
            if out_dir is not None:
                self._write_filmstrip(gt, recon, dec_z, dec_c, Path(out_dir) / f"decode_step{int(global_step):07d}.png")
            return out
        finally:
            self.train(was_training)

    def _write_filmstrip(self, gt, recon, dec_z, dec_c, path: Path) -> None:
        """Rows per clip and camera: ground truth / VAE round trip / decode z-only / decode with frame 0; columns:
        raw frames 0, 4, 8, 12, 16 (the latent read points)."""
        import numpy as np
        from PIL import Image

        T_raw = gt[0].shape[1]
        cols = list(range(0, T_raw, 4))
        rows = []
        for b in range(gt[0].shape[0]):
            for c in range(self.n_cams):
                for src in (gt, recon, dec_z, dec_c):
                    rows.append(torch.cat([src[c][b, t] for t in cols], dim=-1))           # [3, H, W·len]
        img = torch.cat(rows, dim=-2).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((img * 255.0 + 0.5).astype(np.uint8)).save(path)

    def extra_repr(self) -> str:
        return (f"cameras={self.cameras}, num_frames={self.num_frames}, sigma_max={self.sigma_max}, "
                f"cond_drop_prob={self.cond_drop_prob}, crop={self.random_crop_scale}")

