"""DPCModel: auxiliary training losses.

Mixin half of :class:`models.dpc.DPCModel`:

- the skip head with the composed-displacement condition (``_skip_slots`` /
  ``_skip_head_loss``, ``compose_body_frame_actions``), with action chunks
  (``skip_cond_type='action_seq'``: ``skip_action_seq_slots`` /
  ``_skip_action_seq_loss``) and with the offset alone
  (``skip_cond_type='k_only'``: ``_skip_k_only_loss``);
- the co-trained task hooks (bshapes / waymo / recon, with the (1−τ_z)^γ gate).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _wrap_angle(delta: torch.Tensor) -> torch.Tensor:
    """Wrap into [-pi, pi): the torch twin of ``data.nav._angle_difference``
    (delta = pi maps to -pi), so the composed yaw matches the loader's
    convention exactly."""
    two_pi = 2.0 * math.pi
    return delta - two_pi * torch.floor((delta + math.pi) / two_pi)


def compose_body_frame_actions(
    rows: torch.Tensor, t: torch.Tensor, k: torch.Tensor
) -> torch.Tensor:
    """Compose per-step body-frame SE(2) rows into an endpoint displacement.

    The composed skip head's action condition: the pose of frame ``t+k``
    relative to frame ``t``, built from the action rows already in the batch.
    It stays consistent under hflip (the rows are already mirrored and
    composition commutes with the mirror).

    Args:
        rows: ``[B, T-1, 3]`` unscaled per-step rows ``(fwd, lat, dyaw)`` in
            waypoint units / radians, i.e. ``data.nav.body_frame_actions``
            output, so row ``j`` is the step from frame ``j`` to ``j+1``.
            (The loader divides by ``action_scales``; the caller must
            multiply that back in.)
        t: ``[B, M]`` anchor frame index (long).
        k: ``[B, M]`` skip length (long). Indices are clamped into
            ``[0, T-1]``; the caller masks invalid slots.

    Returns:
        ``[B, M, 3]`` = ``(x, y, yaw)`` of frame ``t+k`` in the body frame of
        frame ``t``: ``(R(-psi_t)(p_{t+k} - p_t), wrap(psi_{t+k} - psi_t))``
        where ``psi_j = sum_{i<j} dyaw_i`` and
        ``p_j = sum_{i<j} R(psi_i)(fwd_i, lat_i)``.

    ``k = 1`` returns the raw row up to floating-point re-association, and the
    result equals the direct relative pose built from the trajectory's
    ``position``/``yaw`` (``R(-yaw_t)(pos_{t+k} - pos_t)/spacing``,
    ``wrap(yaw_{t+k} - yaw_t)``), the loader's ``extra_disp`` convention.
    Prefix cumsums and gathers only: static shapes, compile-safe.
    """
    if rows.dim() != 3 or rows.shape[-1] != 3:
        raise ValueError(f"rows must be [B, T-1, 3], got {tuple(rows.shape)}")
    if t.shape != k.shape:
        raise ValueError(f"t {tuple(t.shape)} and k {tuple(k.shape)} must match")
    B, n_steps, _ = rows.shape
    T = n_steps + 1
    r = rows.float()
    zeros1 = r.new_zeros(B, 1)
    # psi_j = heading of frame j relative to frame 0 (cumulative dyaw).
    psi = torch.cat([zeros1, torch.cumsum(r[..., 2], dim=1)], dim=1)   # [B, T]
    c, sn = torch.cos(psi[:, :n_steps]), torch.sin(psi[:, :n_steps])
    step = torch.stack(
        [c * r[..., 0] - sn * r[..., 1], sn * r[..., 0] + c * r[..., 1]], dim=-1
    )                                                                  # [B, T-1, 2]
    p = torch.cat(
        [r.new_zeros(B, 1, 2), torch.cumsum(step, dim=1)], dim=1
    )                                                                  # [B, T, 2]
    ti = t.long().clamp(0, T - 1)
    gi = (t + k).long().clamp(0, T - 1)
    psi_t = psi.gather(1, ti)
    psi_g = psi.gather(1, gi)
    p_t = p.gather(1, ti.unsqueeze(-1).expand(-1, -1, 2))
    p_g = p.gather(1, gi.unsqueeze(-1).expand(-1, -1, 2))
    d = p_g - p_t
    ct, st = torch.cos(psi_t), torch.sin(psi_t)
    ax = ct * d[..., 0] + st * d[..., 1]
    ay = -st * d[..., 0] + ct * d[..., 1]
    return torch.stack([ax, ay, _wrap_angle(psi_g - psi_t)], dim=-1).to(rows.dtype)


def _pick_uniform(mask: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Uniform pick among the True entries of ``mask`` ``[..., n]`` driven by
    the uniform draw ``r`` ``[...]``: rank ``j = floor(r · n_true)`` and the
    j-th True entry via a cumsum (static shapes, no boolean indexing). An
    all-False row returns index 0 (the caller masks it)."""
    n = mask.sum(dim=-1)
    j = (r * n.clamp_min(1).to(r.dtype)).long()
    j = torch.minimum(j.clamp_min(0), (n - 1).clamp_min(0))
    cum = mask.long().cumsum(dim=-1) - 1
    match = mask & (cum == j[..., None])
    return match.to(torch.uint8).argmax(dim=-1)


def skip_action_seq_slots(
    z_tgt: torch.Tensor,
    z_far: torch.Tensor | None,
    a_rows: torch.Tensor,
    skip_j: torch.Tensor,
    skip_valid: torch.Tensor,
    frame_valid: torch.Tensor,
    anchors: torch.Tensor,
    ell: torch.Tensor,
    anchor_chunk: torch.Tensor,
    frame_chunk: torch.Tensor,
    coin: torch.Tensor,
    r_in: torch.Tensor,
    r_far: torch.Tensor,
    *,
    chunk_size: int,
    n_slots: int,
) -> dict[str, torch.Tensor]:
    """Assemble the per-anchor skip slots of the ``action_seq`` head.

    Pure gather/where math: no module call, no RNG (every draw arrives as an
    argument), static shapes, every gather index clamped into range. An
    invalid slot is masked, never guarded by a data-dependent Python branch
    (compile-safe).

    Geometry (T latent frames, C frames per chunk, E far latents, J = far
    reach): anchor ``m`` is latent frame ``anchors[m]`` whose R row has seen
    the clean frames ``<= ell[m]`` (``ell(t) = C·((t−1)//C)``, 0 at t = 0: the
    last clean G frame the replica mask exposes to R's rows of chunk
    ``chunk(t) = (t−1)//C + 1``). Its target is a latent ``g`` in a later
    chunk: in-window (``g < T``, real per ``frame_valid``) or one of the
    loader's far latents (``g = T−1+j``, ``j = skip_j[b, e]``, valid per
    ``skip_valid``). ``use_far = has_far & (coin | ~has_in)``: the far branch
    is taken on the coin, and always when no in-window target exists (the last
    chunk's anchors). ``k = g − ell`` chunks of clean actions lie over the gap:
    the conditioner sees slots ``i = 0..n_slots−1`` holding action chunk
    ``ell + i`` (clamped), real iff ``i < k``; the PAD count is the implicit
    skip length.

    Args:
        z_tgt: ``[B, T, N, D]`` window latents (target space: ξ when an EMA
            target is set, else the online z_clean).
        z_far: ``[B, E, N, D]`` far latents from the same encoder, or None
            (the far branch is then disabled and ``skip_valid`` is ignored).
        a_rows: ``[B, n_slots·K, A]`` clean action rows: the window's
            ``(T−1)·K`` rows followed by the loader's ``Δ·J`` far rows; chunk
            ``c`` = rows ``K·c .. K·c+K−1`` (requires K == Δ, the chunk being
            one latent step in env steps).
        skip_j: ``[B, E]`` long, far offset ``j ∈ 1..J`` (0 when invalid).
        skip_valid: ``[B, E]`` bool.
        frame_valid: ``[B, T]`` bool, window latent ``t`` real.
        anchors / ell / anchor_chunk: ``[M]`` long buffers.
        frame_chunk: ``[T]`` long buffer, ``chunk(t)``.
        coin / r_in / r_far: ``[B, M]`` — ``coin`` bool (far coin already
            compared against ``far_goal_prob``), ``r_*`` uniform in [0, 1).
        chunk_size: K. n_slots: ``(T−1) + J``.

    Returns a dict:
        ``target`` ``[B, M, N, D]`` DETACHED; ``chunks`` ``[B, M, S, K·A]``;
        ``real`` ``[B, M, S]`` bool; ``chunk_idx`` ``[B, M, S]`` long;
        ``k`` ``[B, M]`` long in ``[1, n_slots]`` (1 on invalid slots);
        ``g`` ``[B, M]`` long target latent index (``T−1+j`` on far slots);
        ``g_in`` / ``e_far`` ``[B, M]`` the picked in-window frame / far entry;
        ``valid`` / ``use_far`` ``[B, M]`` bool.
    """
    B, T, N, D = z_tgt.shape
    M = int(anchors.numel())
    E = int(skip_j.shape[1])
    S = int(n_slots)
    K = int(chunk_size)
    device = z_tgt.device
    if a_rows.shape[1] != S * K:
        raise ValueError(
            f"a_rows must hold n_slots·K = {S}·{K} = {S * K} rows, got "
            f"{tuple(a_rows.shape)}"
        )
    # Candidates: in-window frames of a LATER chunk that are real; far
    # entries that are valid (none when no far latents were encoded).
    cand_in = (
        frame_chunk[None, None, :] > anchor_chunk[None, :, None]
    ) & frame_valid.bool()[:, None, :]                                   # [B, M, T]
    if z_far is None:
        cand_far = torch.zeros(B, M, E, device=device, dtype=torch.bool)
    else:
        cand_far = skip_valid.bool()[:, None, :].expand(B, M, E)         # [B, M, E]
    has_in = cand_in.any(dim=-1)
    has_far = cand_far.any(dim=-1)
    g_in = _pick_uniform(cand_in, r_in).clamp(0, T - 1)                  # [B, M]
    e_far = _pick_uniform(cand_far, r_far).clamp(0, E - 1)               # [B, M]
    use_far = has_far & (coin.bool() | ~has_in)
    valid = has_in | has_far
    j_far = skip_j.long().gather(1, e_far)                               # [B, M]
    g = torch.where(use_far, (T - 1) + j_far, g_in)
    ell_b = ell.long()[None, :].expand(B, M)
    k = (g - ell_b).clamp(1, S)
    k = torch.where(valid, k, torch.ones_like(k))
    # Targets (detached): advanced indexing with a batch arange.
    bidx = torch.arange(B, device=device)[:, None].expand(B, M)
    target = z_tgt.detach()[bidx, g_in]                                  # [B, M, N, D]
    if z_far is not None:
        tgt_far = z_far.detach()[bidx, e_far]
        target = torch.where(use_far[:, :, None, None], tgt_far, target)
    # Tokens: chunk ell + i in slot i, real iff i < k.
    chunks = a_rows.reshape(B, S, K * a_rows.shape[-1])                  # [B, S, K·A]
    i = torch.arange(S, device=device)
    chunk_idx = (ell_b[:, :, None] + i[None, None, :]).clamp(max=S - 1)  # [B, M, S]
    real = i[None, None, :] < k[:, :, None]                              # [B, M, S]
    chunks_sel = chunks[bidx[:, :, None].expand(B, M, S), chunk_idx]     # [B, M, S, K·A]
    return {
        "target": target, "chunks": chunks_sel, "real": real,
        "chunk_idx": chunk_idx, "k": k, "g": g, "g_in": g_in, "e_far": e_far,
        "valid": valid, "use_far": use_far,
    }


class _DPCAuxLossesMixin:
    # ----- skip head -------------------------------------------------------- #

    def _skip_head_module(self) -> nn.Module:
        """The module that answers a skip query: the dedicated head under
        ``skip_head='separate'``, the own-frame head under ``'shared'``."""
        if self.skip_head == "separate":
            return self.skip_head_net
        if self.skip_head == "shared":
            return self.z_head
        raise RuntimeError("skip_head='none' has no skip head")

    def _skip_slots(
        self,
        z_clean: torch.Tensor,
        rows_unscaled: torch.Tensor,
        k_in: torch.Tensor,
        *,
        use_far: torch.Tensor | None = None,
        e_sel: torch.Tensor | None = None,
        z_extra: torch.Tensor | None = None,
        extra_disp: torch.Tensor | None = None,
        extra_k: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assemble the per-anchor skip targets. Pure gather/where math: no
        module call, no RNG (every draw arrives as an argument), static
        shapes.

        Anchors are all of frames ``[0, T-2]`` (M = T-1 slots) so the head
        runs at a fixed shape; slots whose ``t + k`` leaves the window are
        masked out of the loss instead of being resampled.

        Args:
            z_clean: ``[B, T, N, D]`` encoder output.
            rows_unscaled: ``[B, T-1, 3]`` action rows in waypoint units.
            k_in: ``[B, M]`` in-window skip draws (>= 1).
            use_far/e_sel/z_extra/extra_disp/extra_k: the far-goal path.
                ``use_far`` ``[B, M]`` bool selects it per slot, ``e_sel``
                ``[B, M]`` picks which extra frame, ``z_extra`` ``[B, E, N,
                D]`` are the encoded extra frames, ``extra_disp`` ``[B, T, E,
                3]`` their unscaled body-frame displacement from each window
                frame, ``extra_k`` ``[B, E]`` their offset past the window's
                last frame.

        Returns ``(k, target, A, valid, far)``: ``[B, M]`` long, ``[B, M, N,
        D]`` DETACHED, ``[B, M, 3]``, ``[B, M]`` bool, ``[B, M]`` bool.
        """
        B, T, N, D = z_clean.shape
        M = T - 1
        device = z_clean.device
        t = torch.arange(M, device=device, dtype=torch.long).unsqueeze(0).expand(B, M)
        k = k_in.long()
        valid = (t + k) <= (T - 1)
        idx = (t + k).clamp(max=T - 1)
        zc = z_clean.detach()
        target = zc.gather(1, idx[:, :, None, None].expand(B, M, N, D))
        A = compose_body_frame_actions(rows_unscaled, t, k)
        far = torch.zeros_like(valid)
        if use_far is not None:
            e = e_sel.long()
            tgt_far = z_extra.detach().gather(
                1, e[:, :, None, None].expand(B, M, N, D)
            )
            # extra_disp is per window frame; anchor m is frame m.
            A_far = extra_disp[:, :M].gather(
                2, e[:, :, None, None].expand(B, M, 1, 3)
            ).squeeze(2)
            k_far = (T - 1 - t) + extra_k.gather(1, e)
            far = use_far
            k = torch.where(far, k_far, k)
            valid = valid | far
            target = torch.where(far[:, :, None, None], tgt_far, target)
            A = torch.where(far[:, :, None], A_far.to(A.dtype), A)
        return k, target, A, valid, far

    def _skip_head_loss(
        self,
        h_anchor: torch.Tensor,
        target: torch.Tensor,
        k: torch.Tensor,
        A: torch.Tensor,
        valid: torch.Tensor,
        tau_prime: torch.Tensor,
        eps_prime: torch.Tensor,
        *,
        far: torch.Tensor | None = None,
        z_anchor: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
        k_bins: tuple[tuple[str, int, int], ...] = (
            ("k1_2", 1, 2), ("k3_5", 3, 5), ("k6_8", 6, 8)
        ),
        bins_over_all: bool = False,
        far_logs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """The skip head's masked flow-matching loss.

        ``h_anchor`` ``[B, M, N_pack, dim]`` = the R-stream trunk output at the
        anchors (the same tensor the own-frame head reads). ``target``
        ``[B, M, N_raw, D]`` must already be detached; ``x'`` is detached here.
        So under ``two_pass_training=true`` the loss sends no gradient to the
        target latent or to the anchor's own clean latent: it reaches the
        encoder only through the G-stream K/V of the blocks before the anchor.
        With ``two_pass_training=false`` R reads its own undetached
        ``z_noisy``, so loss_skip also reaches the encoder through the anchor's
        own frame.

        Returns ``(loss_skip, err [B, M] undetached, logs)``. The per-slot
        ``err`` lets a caller backward a single slot.

        Log reductions are all "per-element mean over (N, D), then masked
        mean over slots". The k bins cover in-window slots only; far slots are
        reported by ``loss_skip_far``/``skip_far_frac``. Branchless on
        purpose: every reduction is a masked sum, so an empty bin logs 0.0
        instead of breaking the compiled graph.

        Keyword options for the other condition types: ``cond`` given = the
        caller's ``[B, M, width]`` AdaLN condition is used as is and the
        composed ``SkipCond`` / ``A_norm`` path is skipped (``A`` may be None);
        ``k_bins`` = the ``(name, lo, hi)`` bin spec; ``bins_over_all`` = bin
        over all valid slots instead of the in-window ones; ``far_logs`` = also
        emit ``skip_xerr_far`` / ``skip_copy_far`` (the x-space error and the
        copy-anchor error on the far slots).
        """
        head = self._skip_head_module()
        if cond is None:
            kf = k.to(target.dtype)
            A_norm = A.to(target.dtype) / (
                kf[..., None].clamp_min(1.0) * self.action_scales.to(target.dtype)
            )
            cond = self.skip_cond(kf / self.skip_k_norm, A_norm)
        tau_b = tau_prime[..., None, None]
        x_prime = ((1.0 - tau_b) * target + tau_b * eps_prime).detach()
        pred = head(h_anchor, x_prime, tau_prime, cond)
        v_hat = self.to_velocity(pred, x_prime, tau_b)
        m = valid.to(v_hat.dtype)
        denom = m.sum().clamp_min(1.0)
        if (self.skip_tau_weighting or self.tau_weighting) == "flow":
            v_tgt = (eps_prime - target).to(v_hat.dtype)
            err = (v_hat - v_tgt).pow(2).mean(dim=(2, 3))          # [B, M]
            loss_skip = (err * m).sum() / denom
        else:
            # x-space mirror of the loss_z branch (same weighting + w_norm).
            tau_eff = tau_b.clamp_min(self.x_pred_tau_min)
            x_pred = x_prime.to(v_hat.dtype) - tau_eff * v_hat
            err = (x_pred - target.to(v_hat.dtype)).pow(2).mean(dim=(2, 3))
            w = self._tau_weight(tau_prime).to(err.dtype)
            loss_skip = (w * err * m).sum() / (denom * self.w_norm)
        logs: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            e = err.detach().float()
            mf = m.float()
            tau_eff = (
                tau_b.clamp_min(self.x_pred_tau_min)
                if self.prediction_type == "x"
                else tau_b
            ).float()
            x_pred = x_prime.float() - tau_eff * v_hat.detach().float()
            xerr = (x_pred - target.float()).pow(2).mean(dim=(2, 3))
            logs["skip_xerr"] = (xerr * mf).sum() / denom
            logs["skip_valid_frac"] = mf.mean()
            copy = None
            if z_anchor is not None:
                copy = (target.float() - z_anchor.float()).pow(2).mean(dim=(2, 3))
                logs["skip_copy_mse"] = (copy * mf).sum() / denom
            far_f = (
                torch.zeros_like(mf) if far is None else far.to(mf.dtype)
            )
            inwin = mf * (1.0 - far_f)
            bin_base = mf if bins_over_all else inwin
            for name, lo, hi in k_bins:
                sel = bin_base * ((k >= lo) & (k <= hi)).to(mf.dtype)
                logs[f"loss_skip_{name}"] = (e * sel).sum() / sel.sum().clamp_min(1.0)
            if far is not None:
                fm = mf * far_f
                fdenom = fm.sum().clamp_min(1.0)
                logs["loss_skip_far"] = (e * fm).sum() / fdenom
                logs["skip_far_frac"] = fm.mean()
                if far_logs:
                    logs["skip_xerr_far"] = (xerr * fm).sum() / fdenom
                    if copy is not None:
                        logs["skip_copy_far"] = (copy * fm).sum() / fdenom
        return loss_skip, err, logs

    def _skip_action_seq_loss(
        self,
        h: torch.Tensor,
        z_tgt: torch.Tensor,
        z_far: torch.Tensor | None,
        a_rows: torch.Tensor,
        skip_j: torch.Tensor | None,
        skip_valid: torch.Tensor | None,
        frame_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The ``action_seq`` skip loss: anchors → slots → conditioner →
        ``_skip_head_loss``. Every RNG draw happens here, after the τ/ε draws
        of the forward, in the fixed order coin, r_in, r_far, τ', ε'.

        ``h`` ``[B, T, N_pack, dim]`` is the R-stream trunk output
        (``velocity_replica(return_hidden=True)``), ``z_tgt`` ``[B, T, N, D]``
        the target-space window latents, ``z_far`` ``[B, E, N, D]`` the far
        latents (``_encode_far``; None = far branch off), ``a_rows``
        ``[B, n_slots·K, A]`` the clean window + far action rows (see
        ``skip_action_seq_slots``). ``skip_j`` / ``skip_valid`` None (far keys
        absent) = no far candidates.

        Returns ``(loss_skip, logs)``. Beyond ``_skip_head_loss``'s keys
        (bins ``k1_4`` / ``k5_8`` / ``k9_12`` over all valid slots, ``far`` =
        the far slots, ``z_anchor`` = the anchor's last clean frame ``z_ell``)
        it logs ``skip_far_avail`` (share of samples with ≥ 1 valid far
        latent), ``skip_far_n`` (mean valid far latents per sample),
        ``loss_skip_inwin`` (the in-window slots' loss), ``skip_xerr_far`` and
        ``skip_copy_far``. All branchless masked reductions, 0-dim.
        """
        B, T, N, D = z_tgt.shape
        device = z_tgt.device
        anchors = self.skip_anchor_frames
        ell = self.skip_anchor_ell
        M = int(anchors.numel())
        n_slots = (T - 1) + self.skip_far_max
        if skip_j is None or skip_valid is None or z_far is None:
            E = 1 if skip_j is None else int(skip_j.shape[1])
            skip_j = torch.zeros(B, E, device=device, dtype=torch.long)
            skip_valid = torch.zeros(B, E, device=device, dtype=torch.bool)
            z_far = None
        h_anc = h.index_select(1, anchors)                       # [B, M, N_pack, dim]
        z_ell = z_tgt.detach().index_select(1, ell)              # [B, M, N, D]
        # Draws, in this order, after every existing draw of the forward.
        coin = torch.rand(B, M, device=device) < self.far_goal_prob
        r_in = torch.rand(B, M, device=device)
        r_far = torch.rand(B, M, device=device)
        slots = skip_action_seq_slots(
            z_tgt, z_far, a_rows, skip_j, skip_valid, frame_valid,
            anchors, ell, self.skip_anchor_chunk, self.skip_frame_chunk,
            coin, r_in, r_far,
            chunk_size=self.action_chunk_size, n_slots=n_slots,
        )
        target = slots["target"]
        tau_prime = self._draw_tau((B, M), device, z_tgt.dtype)
        eps_prime = torch.randn_like(target)
        cond = self.skip_cond(slots["chunks"], slots["real"])    # [B, M, width]
        valid, use_far = slots["valid"], slots["use_far"]
        loss_skip, err, logs = self._skip_head_loss(
            h_anc, target, slots["k"], None, valid, tau_prime, eps_prime,
            far=use_far, z_anchor=z_ell, cond=cond,
            k_bins=(("k1_4", 1, 4), ("k5_8", 5, 8), ("k9_12", 9, 12)),
            bins_over_all=True, far_logs=True,
        )
        with torch.no_grad():
            sv = skip_valid.bool()
            logs["skip_far_avail"] = sv.any(dim=-1).float().mean()
            logs["skip_far_n"] = sv.float().sum(dim=-1).mean()
            inwin = (valid & ~use_far).float()
            logs["loss_skip_inwin"] = (
                (err.detach().float() * inwin).sum() / inwin.sum().clamp_min(1.0)
            )
        return loss_skip, logs

    def _skip_k_only_loss(
        self, h: torch.Tensor, z_clean: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The ``k_only`` skip loss (action-free model).

        The composed head's slots (in-window branch) with no action condition:
        anchor ``m`` = frame ``m`` for ``m = 0..T−2``, ``k ~ U{1..skip_k_max}``
        per slot, target ``z_clean[m + k]`` detached, slots with
        ``m + k > T − 1`` masked out of the loss (static shapes),
        ``cond = SkipKCond(k / skip_k_norm)``. Draws in the order k, τ', ε',
        after the τ/ε draws of the forward. Under ``z_objective='regression'``
        only k is drawn: τ' ≡ 1, ε' ≡ 0 (the blank query), so ``loss_skip`` is
        the masked mean of the exact MSE(x̂, target).

        ``h`` ``[B, T, N_pack, dim]`` is the R-stream trunk output
        (``velocity_replica(return_hidden=True)``), ``z_clean`` ``[B, T, N,
        D]`` the encoder output. Returns ``(loss_skip, logs)`` with
        ``_skip_head_loss``'s keys; the k bins split ``1..skip_k_max`` into
        four (``k1_3 / k4_6 / k7_9 / k10_12`` at ``skip_k_max = 12``).
        """
        B, T, N, D = z_clean.shape
        M = T - 1
        device = z_clean.device
        k = torch.randint(
            1, self.skip_k_max + 1, (B, M), device=device, dtype=torch.long
        )
        t = torch.arange(M, device=device, dtype=torch.long).unsqueeze(0).expand(B, M)
        valid = (t + k) <= (T - 1)
        idx = (t + k).clamp(max=T - 1)
        zc = z_clean.detach()
        target = zc.gather(1, idx[:, :, None, None].expand(B, M, N, D))
        if self.z_objective == "regression":
            # Deterministic skip query (blank @ tau' = 1, x' = 0): with x-pred
            # + uniform_x the loss is exactly MSE(x_hat, target). Only k is
            # drawn.
            tau_prime = torch.ones((B, M), device=device, dtype=z_clean.dtype)
            eps_prime = torch.zeros_like(target)
        else:
            tau_prime = self._draw_tau((B, M), device, z_clean.dtype)
            eps_prime = torch.randn_like(target)
        cond = self.skip_cond(k.to(target.dtype) / self.skip_k_norm)
        K = self.skip_k_max
        q = max(1, math.ceil(K / 4))
        k_bins = tuple(
            (f"k{lo}_{min(lo + q - 1, K)}", lo, min(lo + q - 1, K))
            for lo in range(1, K + 1, q)
        )
        loss_skip, _, logs = self._skip_head_loss(
            h[:, :M], target, k, None, valid, tau_prime, eps_prime,
            z_anchor=zc[:, :M], cond=cond, k_bins=k_bins,
        )
        return loss_skip, logs

    # ----- co-trained task hook -------------------------------------------- #

    def _hook_gate_weights(self, tau_z: torch.Tensor) -> torch.Tensor | None:
        """Per-frame hook-gate weights ``[B·T]`` in 'per_sample' mode, else None.

        ``(1−τ_i)^γ / Z`` with ``Z = E[(1−τ)^γ]`` under the training τ_z
        sampler (``self._hook_gate_norm``, quadrature at init), so
        ``E[weight] = 1``. Regression rows (τ ≡ 1 by construction) return
        all-ones: gate ≡ 1 in both modes.
        """
        if self.task_hook_gate != "per_sample":
            return None
        flat = tau_z.reshape(-1)
        if self.z_objective == "regression":
            return torch.ones_like(flat, dtype=torch.float32)
        g = (1.0 - flat.float()).pow(self.task_hook_gamma)
        if not self.task_hook_gate_normalize:
            return g  # raw form: E[weight] = Z
        return g / self._hook_gate_norm

    @staticmethod
    def _hook_gate_logs(gate_w: torch.Tensor) -> dict[str, torch.Tensor]:
        """Realized-weight and effective-sample-size logs for per_sample gating.

        ``task_gate_wsum`` = mean(weight) (E = 1 when normalized; heavy-tailed
        at large γ). ``task_gate_ess`` = (Σw)²/(n·Σw²) ∈ (0, 1]: the fraction
        of frames effectively carrying the hook gradient this step.
        """
        n = gate_w.numel()
        wsum = gate_w.sum()
        ess = (wsum * wsum / (n * gate_w.pow(2).sum().clamp_min(1e-30))).detach()
        return {"task_gate_wsum": (wsum / n).detach(), "task_gate_ess": ess}

    def _task_hook_loss(
        self,
        v_hat_z: torch.Tensor,
        z_noisy: torch.Tensor,
        tau_z: torch.Tensor,
        square_center: torch.Tensor,
        circle_center: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """CE of the co-trained heads on the x-space endpoint estimate.

        ``x_pred = z_noisy.detach() − clamp(τ)·v̂``. Under ``uniform_x`` it
        recovers the loss branch's own x̂ exactly; under ``flow`` (v-space
        loss) the hook computes it here. Either way the task gradient reaches
        the trunk only through v̂ and carries an extra τ factor. z_noisy is
        detached, so no encoder input-path route opens.

        The CE covers all T frames, since every block is a denoising target.
        Gate and weight multiply the batch-mean CE as scalars.
        """
        B, T = tau_z.shape
        N_raw = int(self.encoder.num_query_tokens)  # raw space, ds-independent
        H = int(self.encoder.patches_per_side)
        img = int(self.encoder.image_size)
        patch = int(self.encoder.patch_size)
        if square_center.shape[:2] != (B, T) or circle_center.shape[:2] != (B, T):
            raise ValueError(
                f"centers must be [B={B}, T={T}, 2], got "
                f"{tuple(square_center.shape)} / {tuple(circle_center.shape)}"
            )

        from models.heatmap_head import centers_to_class_targets, tokens_to_grid

        tau_eff = tau_z[..., None, None].clamp_min(self.x_pred_tau_min)
        # fp32 endpoint estimate; the head itself runs under the ambient
        # autocast, CE in fp32.
        x_pred = z_noisy.detach().float() - tau_eff.float() * v_hat_z.float()
        grid = tokens_to_grid(x_pred.reshape(B * T, N_raw, -1), H)
        logits = self.task_head(grid)

        targets = {}
        for shape_name, centers in (
            ("square", square_center),
            ("circle", circle_center),
        ):
            pix, pat = centers_to_class_targets(
                centers.reshape(B * T, 2), image_size=img, patch_size=patch
            )
            targets[shape_name] = (pix, pat)

        gate_w = self._hook_gate_weights(tau_z)  # [B·T] per_sample, else None
        logs: dict[str, torch.Tensor] = {}
        ce_total = None
        for shape_name in ("square", "circle"):
            pix_tgt, pat_tgt = targets[shape_name]
            ce_pix_pf = F.cross_entropy(
                logits[f"{shape_name}_pixel"].flatten(start_dim=1), pix_tgt,
                reduction="none",
            )
            ce_pat_pf = F.cross_entropy(
                logits[f"{shape_name}_patch"].flatten(start_dim=1), pat_tgt,
                reduction="none",
            )
            logs[f"task_ce_pixel_{shape_name}"] = ce_pix_pf.mean().detach()
            logs[f"task_ce_patch_{shape_name}"] = ce_pat_pf.mean().detach()
            contrib = ce_pix_pf + ce_pat_pf  # [B·T]
            ce_total = contrib if ce_total is None else ce_total + contrib

        logs["task_ce_total"] = ce_total.mean().detach()
        if gate_w is None:
            if self.z_objective == "regression":
                # τ ≡ 1 would make (1−τ)^γ ≡ 0, so the gate is 1 here.
                gate = torch.ones((), device=ce_total.device, dtype=ce_total.dtype)
            else:
                gate = (1.0 - tau_z.float()).pow(self.task_hook_gamma).mean()
            logs["task_gate"] = gate.detach()
            task_loss = self.task_hook_weight * gate * ce_total.mean()
        else:
            logs["task_gate"] = (
                (1.0 - tau_z.float()).pow(self.task_hook_gamma).mean().detach()
                if self.z_objective != "regression"
                else torch.ones((), device=ce_total.device)
            )
            logs.update(self._hook_gate_logs(gate_w))
            task_loss = self.task_hook_weight * (gate_w * ce_total).mean()
        return task_loss, logs

    def _task_hook_loss_waymo(
        self,
        v_hat_z: torch.Tensor,
        z_noisy: torch.Tensor,
        tau_z: torch.Tensor,
        boxes: torch.Tensor,
        boxes_count: torch.Tensor,
        depth: torch.Tensor,
        det_targets: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """CenterNet + SILog on the x-space endpoint estimate.

        Same ``x_pred`` formula, fp32 computation and gate branch as the
        bshapes hook; the loss is
        ``gate · (w_det · centernet + w_depth · silog)``. Box targets come
        from ``det_targets`` or are built here from the padded 512-space box
        rows; the depth maps are [B, T, 256, 256] meters.
        """
        B, T = tau_z.shape
        N_raw = int(self.encoder.num_query_tokens)
        H = int(self.encoder.patches_per_side)
        if boxes.shape[:2] != (B, T) or boxes_count.shape[:2] != (B, T):
            raise ValueError(
                f"boxes must be [B={B}, T={T}, M, 5] with counts [B, T], got "
                f"{tuple(boxes.shape)} / {tuple(boxes_count.shape)}"
            )
        if depth.shape[:2] != (B, T):
            raise ValueError(
                f"depth must be [B={B}, T={T}, h, w], got {tuple(depth.shape)}"
            )

        from models.heatmap_head import tokens_to_grid
        from models.waymo_heads import (
            LABEL_IMAGE_SIZE,
            build_centernet_targets,
            centernet_loss,
            silog_loss,
        )

        tau_eff = tau_z[..., None, None].clamp_min(self.x_pred_tau_min)
        x_pred = z_noisy.detach().float() - tau_eff.float() * v_hat_z.float()
        grid = tokens_to_grid(x_pred.reshape(B * T, N_raw, -1), H)
        out = self.task_head(grid)

        # Targets live on the head's output grid (the neck may upsample past
        # the patch lattice). Preferred source: the loader-built per-clip
        # targets (data.det_targets_grid, same values, built in the DataLoader
        # workers). The in-forward build is the fallback for configs without
        # that flag.
        head_grid = int(out["det"]["heatmap"].shape[-1])
        if det_targets is not None:
            if int(det_targets["heatmap"].shape[-1]) != head_grid:
                raise ValueError(
                    f"loader det_targets grid {det_targets['heatmap'].shape[-1]} "
                    f"!= head output grid {head_grid} — set data.det_targets_grid="
                    f"{head_grid} (= patches_per_side {H} x 2^up_steps; the "
                    f"grid follows model.encoder.image_size)"
                )
            tgt = {
                k: v.reshape(B * T, *v.shape[2:]) for k, v in det_targets.items()
            }
        else:
            # Boxes are the packaged 512-px rows (boxes_512) whatever the
            # encoder input size is: use the label frame, never
            # encoder.image_size.
            tgt = build_centernet_targets(
                boxes.reshape(B * T, *boxes.shape[2:]).float(),
                boxes_count.reshape(B * T),
                grid=head_grid,
                image_size=LABEL_IMAGE_SIZE,
            )
        gate_w = self._hook_gate_weights(tau_z)  # [B·T] per_sample, else None
        det_loss, det_logs = centernet_loss(out["det"], tgt, frame_weights=gate_w)
        if gate_w is None:
            depth_loss = silog_loss(
                out["depth"], depth.reshape(B * T, *depth.shape[2:])
            )
            depth_unw = None
        else:
            from models.waymo_heads import silog_loss_per_frame

            silog_pf = silog_loss_per_frame(
                out["depth"], depth.reshape(B * T, *depth.shape[2:])
            )
            depth_loss = (gate_w * silog_pf).mean()
            depth_unw = silog_pf.mean().detach()

        logs = {f"task_{k}": v for k, v in det_logs.items()}
        logs["task_det_total"] = det_loss.detach()
        logs["task_depth_total"] = depth_loss.detach()
        if depth_unw is not None:
            # Depth loss before the gate (the weighted task_depth_total reads
            # mostly the near-clean frames here).
            logs["task_depth_total_unw"] = depth_unw
        if gate_w is None:
            if self.z_objective == "regression":
                gate = torch.ones((), device=det_loss.device, dtype=det_loss.dtype)
            else:
                gate = (1.0 - tau_z.float()).pow(self.task_hook_gamma).mean()
            logs["task_gate"] = gate.detach()
            task_loss = gate * (
                self.task_hook_weight_det * det_loss
                + self.task_hook_weight_depth * depth_loss
            )
        else:
            # per_sample: the per-frame weights already sit inside det_loss /
            # depth_loss, so there is no outer gate scalar. task_gate logs the
            # batch-mean gate.
            logs["task_gate"] = (
                (1.0 - tau_z.float()).pow(self.task_hook_gamma).mean().detach()
                if self.z_objective != "regression"
                else torch.ones((), device=det_loss.device)
            )
            logs.update(self._hook_gate_logs(gate_w))
            task_loss = (
                self.task_hook_weight_det * det_loss
                + self.task_hook_weight_depth * depth_loss
            )
        return task_loss, logs

    def _task_hook_loss_recon(
        self,
        v_hat_z: torch.Tensor,
        z_noisy: torch.Tensor,
        tau_z: torch.Tensor,
        frames: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Pixel MSE of a linear patch decoder on the x-space endpoint estimate.

        Same ``x_pred`` formula, fp32 computation and gate branch as the
        other hooks; the loss is ``gate · w_recon · MSE(decode(x_pred),
        encoder.preprocess(frames))``. The decoder is one Linear per token
        (``models.recon_head.LinearPatchDecoder``), the target is the frame
        exactly as the backbone sees it ([B·T, 3, image_size, image_size]).
        The task gradient reaches the trunk only through v̂ (z_noisy detached).

        Two reference errors are logged in the same units: ``task_recon_var``
        (the target's variance = predict-the-mean) and
        ``task_recon_patchmean`` (MSE of the per-patch mean color).
        """
        B, T = tau_z.shape
        N_raw = int(self.encoder.num_query_tokens)
        H = int(self.encoder.patches_per_side)
        if frames.shape[:2] != (B, T):
            raise ValueError(
                f"frames must be [B={B}, T={T}, 3, h, w], got {tuple(frames.shape)}"
            )

        from models.heatmap_head import tokens_to_grid

        tau_eff = tau_z[..., None, None].clamp_min(self.x_pred_tau_min)
        x_pred = z_noisy.detach().float() - tau_eff.float() * v_hat_z.float()
        grid = tokens_to_grid(x_pred.reshape(B * T, N_raw, -1), H)
        recon = self.task_head(grid).float()                    # [B·T, 3, s, s]
        with torch.no_grad():
            target = self.encoder.preprocess(frames.flatten(0, 1)).float()
        if recon.shape != target.shape:
            raise ValueError(
                f"recon {tuple(recon.shape)} != target {tuple(target.shape)} "
                "(decoder patch geometry vs encoder.preprocess output)"
            )
        gate_w = self._hook_gate_weights(tau_z)  # [B·T] per_sample, else None
        if gate_w is None:
            mse = F.mse_loss(recon, target)
            if self.z_objective == "regression":
                gate = torch.ones((), device=mse.device, dtype=mse.dtype)
            else:
                gate = (1.0 - tau_z.float()).pow(self.task_hook_gamma).mean()
        else:
            mse_pf = (recon - target).pow(2).mean(dim=(1, 2, 3))  # [B·T]
            mse = (gate_w * mse_pf).mean()
            gate = None
            mse_unw = mse_pf.mean().detach()

        logs: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            p = int(self.task_head.patch_size)
            s = target.shape[-1]
            pm = target.reshape(B * T, 3, s // p, p, s // p, p).mean(
                dim=(3, 5), keepdim=True
            )
            pm = pm.expand(-1, -1, -1, p, -1, p).reshape(B * T, 3, s, s)
            logs["task_recon_mse"] = mse.detach()
            if gate_w is not None:
                logs["task_recon_mse_unw"] = mse_unw
            logs["task_recon_var"] = target.var(unbiased=False)
            logs["task_recon_patchmean"] = F.mse_loss(pm, target)
        if gate_w is None:
            logs["task_gate"] = gate.detach()
            task_loss = self.task_hook_weight_recon * gate * mse
        else:
            # per_sample: the weights are already inside mse.
            logs["task_gate"] = (
                (1.0 - tau_z.float()).pow(self.task_hook_gamma).mean().detach()
                if self.z_objective != "regression"
                else torch.ones((), device=mse.device)
            )
            logs.update(self._hook_gate_logs(gate_w))
            task_loss = self.task_hook_weight_recon * mse
        return task_loss, logs
