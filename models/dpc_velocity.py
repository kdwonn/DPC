"""DPCModel: the training-time velocity forwards and their primitives.

Mixin half of :class:`models.dpc.DPCModel`. Holds the action-token IO
(``_a_embed`` / ``_a_project`` / ``_a_velocity``), the τ embedders, the z-head
application (thin / wide, own-frame conditioning), the prediction
parameterization (``to_velocity`` / ``_unclamp_v``), τ sampling and
reweighting, the state tokens (``set_state_norm`` / ``_state_tokens``), and
the forwards ``velocity`` (kv_cache two-pass or single pass),
``velocity_fused`` ([G || F]) and ``velocity_replica`` ([G || R], the paper
method under teacher forcing).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.mot import TextCond


class _DPCVelocityMixin:
    def _a_ctx(
        self, a: torch.Tensor, tau_a: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Action-token input (values, τ) after the ``action_objective`` /
        ``context_actions`` rules; the identity under the default flow
        objective (and for the zero-width action-free tensors).

        ``regression``: every action token with τ_a > 0 (the denoised token:
        the R stream's own-block row in training, the current block at
        sampling, where ``sample()`` puts τ_a=1) becomes a blank (zeros) at
        τ ≡ 1. Tokens at τ_a = 0 are context (clean, τ=0); with
        ``context_actions=False`` they are blanked to τ=1 as well, so no
        action value enters anywhere.

        ``flow`` + ``context_actions=False``: the context tokens (τ_a = 0: the
        teacher-forcing G stream's clean rows in training, the committed blocks
        and the own block at world_model sampling, where ``own_tau_a`` is 0)
        are blanked to zeros @ τ=1; denoised tokens (τ_a > 0) keep their noisy
        value and τ. ``flow`` + ``context_actions=True`` is the identity.

        Applied at every embedding site (velocity / velocity_fused /
        velocity_replica / _velocity_step), so training and sampling follow
        one rule.
        """
        if a.shape[-1] == 0:
            return a, tau_a
        if self.action_objective == "regression":
            if self.context_actions:
                blank = tau_a > 0
                a_in = torch.where(blank[..., None], torch.zeros_like(a), a)
                tau_in = torch.where(blank, torch.ones_like(tau_a), tau_a)
                return a_in, tau_in
            return torch.zeros_like(a), torch.ones_like(tau_a)
        if self.context_actions:
            return a, tau_a
        ctx = tau_a == 0
        a_in = torch.where(ctx[..., None], torch.zeros_like(a), a)
        tau_in = torch.where(ctx, torch.ones_like(tau_a), tau_a)
        return a_in, tau_in

    def _a_embed(self, a: torch.Tensor) -> torch.Tensor:
        """Action-token input embedding.

        Action-free: no ``a_in`` exists; return the zero-width ``[.., 0, dim]``
        tensor the interleave/transition paths expect.
        """
        if self.a_in is None:
            return a.new_zeros(*a.shape[:-1], self.dim)
        emb = self.a_in(a)
        if self.a_dim < self.dim:
            emb = F.pad(emb, (0, self.dim - self.a_dim))
        return emb

    def _a_project(self, h: torch.Tensor) -> torch.Tensor:
        """Action-head output projection; zero-width when action-free or when
        no head exists (tau_a_sampler='clean')."""
        if self.a_head is None:
            return h.new_zeros(*h.shape[:-1], 0)
        if self.a_dim < self.dim:
            h = h[..., : self.a_dim]
        return self.a_head(h)

    def _a_velocity(
        self, pred_a: torch.Tensor, a_noisy: torch.Tensor, tau_a_b: torch.Tensor
    ) -> torch.Tensor:
        """Action velocity from the head output. ``tau_a_b`` must already be
        broadcastable to ``a_noisy``.

        Under ``tau_a_sampler='clean'`` there is no head and no action
        prediction: the zero-width ``pred_a`` is returned as-is rather than
        broadcast against the full-width clean actions (which would raise).
        Nothing downstream reads it: loss_a does not exist and sample()
        refuses the action-denoising modes.
        """
        if self.tau_a_clean:
            return pred_a
        return self.to_velocity(
            pred_a, a_noisy, tau_a_b, prediction_type=self.prediction_type_a
        )

    def _t_emb_a(
        self,
        t_emb_z: torch.Tensor,
        tau_a_flat: torch.Tensor,
        rows: torch.Tensor,
        lang_c: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compact per-action-token τ embedding for the AdaLN heads.

        ``separate``: the a expert's own embedding of τ_a. ``shared``: the a
        token has no τ of its own; it takes its frame's row of ``t_emb_z``
        (``rows`` = that frame index per a token, in a_idx order).
        ``ModalityAdaLN`` then applies ``proj_z``, and since proj_z is linear,
        gather-then-project == project-then-gather.
        """
        if self.action_expert == "shared":
            # t_emb_z already carries the per-sample language vector (it is
            # broadcast over the groups), so the gather inherits it.
            return t_emb_z.index_select(1, rows)
        return self._t_emb(tau_a_flat, lang_c).to(t_emb_z.dtype)

    # ----- prediction parameterization ------------------------------------ #

    def _apply_z_head(
        self,
        h: torch.Tensor,
        x_t: torch.Tensor,
        tau_z: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Route the z output head. ``h`` is the transition output on z rows
        ([..., N_pack, dim]); the wide heads additionally re-read the noisy
        observation ``x_t`` ([..., N_raw, encoder_out_dim]) and the per-frame
        τ. ``x_t`` must be detached wherever the two-pass split detaches the z
        input (Q/R stream): the head's direct noisy route must not open an
        encoder-gradient bypass, as for ``to_velocity``.

        ``cond`` (``z_head_action_cond``): the own-frame action condition from
        ``_own_frame_action_cond``; required when the knob is on (only
        velocity_replica and _velocity_step build it; any other caller raises
        instead of silently running the head unconditioned), ignored
        otherwise.
        """
        if self.z_head_type == "linear":
            return self.z_head(h)
        if self.skip_head == "shared":
            # The shared head serves two queries; the own-frame one is marked
            # by cond = k_embed(0) + a_embed(0) ("the anchor IS the target",
            # no displacement). Broadcast [1, W] over the caller's leading
            # dims (per-frame in the replica/fused/single-pass forwards, per
            # batch row in the AR cache step).
            return self.z_head(h, x_t, tau_z, self._own_frame_cond(h))
        if self.z_head_action_cond:
            if cond is None:
                raise RuntimeError(
                    "z_head_action_cond is on but this call site passed no "
                    "own-frame cond — only velocity_replica (TF) and "
                    "_velocity_step route the clean action rows to the head"
                )
            return self.z_head(h, x_t, tau_z, cond)
        return self.z_head(h, x_t, tau_z)

    def _own_frame_action_cond(
        self, rows: torch.Tensor | None, ref: torch.Tensor
    ) -> torch.Tensor:
        """``cond`` for the own-frame head under ``z_head_action_cond``.

        ``rows`` are the clean loader action rows (already divided by
        ``action_scales``; for k = 1 that is exactly the skip head's
        ``A_norm``), and ``ref`` supplies device/dtype for the constants:
          - ``[B, T-1, 3]`` (velocity_replica; row t-1 leads into frame t)
            -> ``[B, T, W]``: frame 0 gets (k=0, A=0), frame t >= 1 gets
            (k=1, a_{t-1});
          - ``[B, 3]`` = a_{b-1} of the AR cache step at block b >= 1
            -> ``[B, W]`` at (k=1, a_{b-1});
          - ``None`` = the AR cache step at block 0 -> ``[1, W]`` at
            (k=0, A=0), broadcast over the batch.
        k enters as the continuous ``k / skip_k_norm`` like the skip head's.
        """
        inv = 1.0 / self.skip_k_norm
        if rows is None:
            k = ref.new_zeros(1)
            a = ref.new_zeros(1, 3)
            return self.own_cond(k, a)
        rows = rows.to(ref.dtype)
        if rows.dim() == 2:
            k = rows.new_full((rows.shape[0],), inv)
            return self.own_cond(k, rows)
        if rows.dim() != 3:
            raise ValueError(
                f"rows must be [B, T-1, 3], [B, 3] or None, got {tuple(rows.shape)}"
            )
        B, M, _ = rows.shape
        a = torch.cat([rows.new_zeros(B, 1, 3), rows], dim=1)          # [B, T, 3]
        k = torch.cat(
            [rows.new_zeros(1), rows.new_full((M,), inv)], dim=0
        )[None, :].expand(B, M + 1)                                        # [B, T]
        return self.own_cond(k, a)

    def _own_frame_cond(self, ref: torch.Tensor) -> torch.Tensor:
        """``cond`` for the own-frame query under ``skip_head='shared'``:
        ``k = 0``, ``A = 0``. Shape ``[1, width]`` — broadcasts against the
        head's ``time_embed(tau)`` at any leading shape."""
        k = ref.new_zeros(1)
        a = ref.new_zeros(1, 3)
        return self.skip_cond(k, a)

    def _draw_tau(
        self, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Draw from the logit-normal family (``tau_sampler``), else U(0, 1).

        Used for the skip head's independent ``tau_prime`` draw.
        """
        if self.tau_sampler in ("logit_normal", "shifted_logit_normal"):
            tau = torch.sigmoid(
                self.tau_logit_mean
                + self.tau_logit_std
                * torch.randn(shape, device=device, dtype=dtype)
            )
            if self.tau_sampler == "shifted_logit_normal":
                tau = self._sd3_shift(tau, self.tau_shift_alpha)
            return tau
        return torch.rand(shape, device=device, dtype=dtype)

    def to_velocity(
        self,
        pred: torch.Tensor,
        x_noisy: torch.Tensor,
        tau: torch.Tensor,
        prediction_type: str | None = None,
    ) -> torch.Tensor:
        """Convert a head's raw output to flow-matching velocity.

        ``prediction_type`` None = the z stream's ``self.prediction_type``;
        the a stream passes ``self.prediction_type_a``.

        ``"v"``: head already outputs velocity → identity.
        ``"x"``: head outputs predicted clean x → use the flow-matching identity
        ``v = (x_noisy − x_pred) / τ``. τ is clamped from below by
        ``x_pred_tau_min`` to keep the conversion finite at small noise levels.
        ``tau`` must already be broadcastable to ``x_noisy``'s shape.

        ``x_noisy`` is detached here: it depends on the encoder through z_clean,
        and letting it flow into the loss would be a direct skip from the
        encoder into the objective that bypasses the transformer. With the
        detach the encoder's z-loss gradient flows only through ``pred``, as in
        the ``"v"`` path. The loss value does not change.
        """
        ptype = self.prediction_type if prediction_type is None else prediction_type
        if ptype == "v":
            return pred
        if ptype == "x":
            return (x_noisy.detach() - pred) / tau.clamp_min(self.x_pred_tau_min)
        raise NotImplementedError(f"prediction_type={ptype!r} not supported")

    def _unclamp_v(
        self, v: torch.Tensor, tau: float, prediction_type: str | None = None
    ) -> torch.Tensor:
        """Undo ``to_velocity``'s τ clamp for sampling. Exact: the head's
        x-prediction is recovered from the clamped conversion
        (``x_pred = z_noisy − max(τ, τ_min)·v̂``) and re-divided by the true τ,
        which is well-defined for every Euler grid point τ > 0. Without this,
        grid points with τ < τ_min integrate with an inconsistent step size
        and the sampler undershoots when num_steps is large. No-op for v-pred
        and for τ ≥ x_pred_tau_min. The τ=0 commit step discards its velocity
        output and must not be routed through this (division by zero).
        ``prediction_type`` None = the z stream's; the a-side Euler sites pass
        ``self.prediction_type_a``.
        """
        ptype = self.prediction_type if prediction_type is None else prediction_type
        if ptype != "x" or tau >= self.x_pred_tau_min:
            return v
        return v * (self.x_pred_tau_min / tau)

    # ----- τ-reweighting helpers ------------------------------------------- #

    @staticmethod
    def _sd3_shift(t, alpha):
        """SD3 timestep shift ``shift_α(t) = α·t / (1 + (α−1)·t)`` (Esser 2024).

        Monotone [0,1]→[0,1] with fixed points 0 and 1; α > 1 moves interior
        points toward 1 (noise, in this codebase's τ convention). Works on
        tensors and python floats alike. α = 1 is the identity.
        """
        return alpha * t / (1.0 + (alpha - 1.0) * t)

    def _tau_weight(self, tau: torch.Tensor) -> torch.Tensor:
        """Per-τ x-space loss weight w(τ) for ``tau_weighting != "flow"``."""
        if self.tau_weighting == "uniform_x":
            return torch.ones_like(tau)
        if self.tau_weighting == "equalized":
            s2 = self.tau_weight_sigma**2
            return 1.0 / (s2 * (1.0 - tau) ** 2 + tau**2)
        raise ValueError(f"no x-space weight for tau_weighting={self.tau_weighting!r}")

    def _compute_w_norm(self) -> float:
        """Analytic E[w(τ)] under the active τ sampler.

        Dividing the weighted x-space loss by this keeps the loss scale (and
        thus effective lr and the λ_z : λ_a : sigreg_weight balance) the same
        across ``tau_weighting`` modes. It is not the batch mean of w, which
        would be biased and add variance.

        uniform_x: w ≡ 1 ⇒ E[w] = 1 under any sampler.
        equalized + uniform τ: ∫₀¹ dτ / (σ²(1−τ)² + τ²) = π / (2σ)
          (complete the square; arctan(x) + arctan(1/x) = π/2).
        equalized + (shifted_)logit_normal: no closed form; deterministic
          trapezoidal quadrature over x ~ N(mean, std²), τ = sigmoid(x) (then
          the SD3 shift for the shifted variant), computed once here.
        """
        if self.tau_weighting in ("flow", "uniform_x"):
            return 1.0
        s = self.tau_weight_sigma
        if self.tau_sampler == "uniform":
            return math.pi / (2.0 * s)
        m, sd = self.tau_logit_mean, self.tau_logit_std
        xs = torch.linspace(m - 10.0 * sd, m + 10.0 * sd, 20001, dtype=torch.float64)
        taus = torch.sigmoid(xs)
        if self.tau_sampler == "shifted_logit_normal":
            taus = self._sd3_shift(taus, self.tau_shift_alpha)
        w = 1.0 / (s**2 * (1.0 - taus) ** 2 + taus**2)
        pdf = torch.exp(-0.5 * ((xs - m) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))
        return float(torch.trapezoid(w * pdf, xs))

    def _t_emb(self, tau: torch.Tensor, lang_c: torch.Tensor | None) -> torch.Tensor:
        """Compact τ embedding ``[B, G, t_emb_dim]`` (+ the per-sample language
        vector broadcast over the G groups/tokens when conditioning is on)."""
        e = self.timestep(tau)
        if lang_c is not None:
            e = e + lang_c.to(e.dtype)[:, None, :]
        return e

    # ----- velocity primitive --------------------------------------------- #

    def velocity(
        self,
        z_noisy: torch.Tensor,
        a_noisy: torch.Tensor,
        tau_z: torch.Tensor,
        tau_a: torch.Tensor,
        *,
        two_pass: bool,
        lang_c: torch.Tensor | None = None,
        text: TextCond | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-modality velocity heads given noisy (z, a) and per-token τ.

        ``two_pass=True`` runs the kv_cache two-pass split (encoder-grad path
        on KV; detached z on Q). ``two_pass=False`` runs a single forward with
        no detach, also used at inference / sampling where there is no
        gradient to route.
        """
        B = z_noisy.shape[0]
        device = z_noisy.device
        T, N = self.num_frames, self.num_z_per_frame
        n_steps = self.n_action_steps
        K = self.action_chunk_size

        a_in, tau_a_in = self._a_ctx(a_noisy, tau_a)
        a_emb = self._a_embed(a_in)
        # Compact τ embeddings: one row per frame for z (a frame's N z tokens
        # share their τ — the blocks broadcast the AdaLN params per group
        # instead of projecting N identical rows), one row per action token.
        tau_a_flat = tau_a_in.reshape(B, -1)  # [B, (T-1)*K]

        block_mask = self._get_block_mask(device, self._self_attn_text_mask(text))

        if two_pass:
            z_emb_kv = self.z_in(z_noisy)
            z_emb_q = self.z_in(z_noisy.detach())
            x_kv = self._interleave_tokens(z_emb_kv, a_emb)
            x_q = self._interleave_tokens(z_emb_q, a_emb)
            t_emb_z = self._t_emb(tau_z, lang_c).to(x_kv.dtype)
            t_emb_a = self._t_emb_a(t_emb_z, tau_a_flat, self.a_tau_rows, lang_c)
            out = self.transition.forward_two_pass(
                x_kv=x_kv,
                x_q=x_q,
                z_idx=self.z_idx,
                a_idx=self.a_idx,
                block_mask=block_mask,
                t_emb_z=t_emb_z,
                t_emb_a=t_emb_a,
                z_group=N,
                pos_ids=self.pos_ids,
                text=self._text_for(text, x_kv.dtype),
            )
        else:
            x = self._interleave_tokens(self.z_in(z_noisy), a_emb)
            t_emb_z = self._t_emb(tau_z, lang_c).to(x.dtype)
            t_emb_a = self._t_emb_a(t_emb_z, tau_a_flat, self.a_tau_rows, lang_c)
            out = self.transition.forward_single_pass(
                x=x,
                z_idx=self.z_idx,
                a_idx=self.a_idx,
                block_mask=block_mask,
                t_emb_z=t_emb_z,
                t_emb_a=t_emb_a,
                z_group=N,
                pos_ids=self.pos_ids,
                text=self._text_for(text, x.dtype),
            )

        z_out = out.index_select(1, self.z_idx).reshape(B, T, N, self.dim)
        a_out = out.index_select(1, self.a_idx).reshape(B, n_steps, K, self.dim)
        # Wide heads re-read the noisy z; detached iff this is the two-pass
        # training split (matching the Q stream's z_in input above).
        pred_z = self._apply_z_head(
            z_out, z_noisy.detach() if two_pass else z_noisy, tau_z
        )
        pred_a = self._a_project(a_out)
        v_hat_z = self.to_velocity(pred_z, z_noisy, tau_z[..., None, None])
        v_hat_a = self._a_velocity(pred_a, a_noisy, tau_a[..., None])
        return v_hat_z, v_hat_a

    def velocity_fused(
        self,
        z_noisy: torch.Tensor,
        a_noisy: torch.Tensor,
        tau_z: torch.Tensor,
        tau_a: torch.Tensor,
        *,
        lang_c: torch.Tensor | None = None,
        text: TextCond | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-forward equivalent of ``velocity(..., two_pass=True)``.

        Builds one sequence ``[G || F]`` and runs a single masked forward:
          - G = original interleaved (z_grad, a). z_grad carries encoder grad and
            provides the K/V everyone reads; the a tokens here carry ``loss_a``
            (an action token's representation is identical in the prefill and
            decode streams, so the kv_cache path's decode-a output equals this).
          - F = appended z_frozen (= ``z_in(z_noisy.detach())``). Each attends to
            G block-causally (its own-frame z_grad + earlier z_grad + actions) and
            carries ``loss_z``; nothing attends into F.

        Mathematically identical to the kv_cache two-pass (see
        ``MixtureOfTransformers.forward_two_pass``): G reproduces the prefill
        stream, F reproduces the detached-z decode stream.
        """
        B = z_noisy.shape[0]
        device = z_noisy.device
        T, N = self.num_frames, self.num_z_per_frame
        n_steps = self.n_action_steps
        K = self.action_chunk_size
        S = self.seq_len

        # G tokens: grad z + live a, interleaved as usual.
        z_emb_g = self.z_in(z_noisy)
        a_in, tau_a_in = self._a_ctx(a_noisy, tau_a)
        a_emb = self._a_embed(a_in)
        x_g = self._interleave_tokens(z_emb_g, a_emb)  # [B, S, dim]

        # F tokens: detached z, in frame-major/slot-minor order = z_emb_frozen
        # flattened over (T, N). z_emb shares the z_in weights with G (same as the
        # kv_cache path, where prefill and decode both apply z_in).
        z_emb_f = self.z_in(z_noisy.detach()).reshape(B, T * N, self.dim)
        x = torch.cat([x_g, z_emb_f], dim=1)  # [B, S + T*N, dim]

        # Compact τ for AdaLN: z groups are G's T frames then F's T frames
        # (each F token's τ is copied from its z twin, so the frame τ vector
        # simply repeats); a rows keep per-token τ.
        # Under "shared" the a rows are G's only, so they index G's frame rows
        # (< T) — the same buffer the single-pass layout uses.
        t_emb_z = self._t_emb(torch.cat([tau_z, tau_z], dim=1), lang_c).to(x.dtype)
        t_emb_a = self._t_emb_a(
            t_emb_z, tau_a_in.reshape(B, -1), self.a_tau_rows, lang_c
        )

        block_mask = self._get_fused_block_mask(device, self._self_attn_text_mask(text))
        # K/V come from G only (the first T*N z rows of z_idx_fused are G's
        # z_grad, in z_idx order; a is shared). Q spans the full [G || F].
        out = self.transition.forward_two_pass_fused(
            x=x,
            n_z_kv=T * N,
            z_idx_q=self.z_idx_fused,
            a_idx_q=self.a_idx_fused,
            z_idx_kv=self.z_idx,
            a_idx_kv=self.a_idx,
            block_mask=block_mask,
            t_emb_z=t_emb_z,
            t_emb_a=t_emb_a,
            z_group=N,
            pos_ids_q=self.pos_ids_fused,
            pos_ids_kv=self.pos_ids,
            text=self._text_for(text, x.dtype),
        )

        # z loss from the F region; a loss from the in-place a tokens in G.
        z_out = out[:, S:].reshape(B, T, N, self.dim)
        a_out = out.index_select(1, self.a_idx).reshape(B, n_steps, K, self.dim)
        # Wide heads: detached noisy input, matching F's z_in(z_noisy.detach()).
        pred_z = self._apply_z_head(z_out, z_noisy.detach(), tau_z)
        pred_a = self._a_project(a_out)
        v_hat_z = self.to_velocity(pred_z, z_noisy, tau_z[..., None, None])
        v_hat_a = self._a_velocity(pred_a, a_noisy, tau_a[..., None])
        return v_hat_z, v_hat_a

    def velocity_replica(
        self,
        z_noisy: torch.Tensor,
        a_noisy: torch.Tensor,
        tau_z: torch.Tensor,
        tau_a: torch.Tensor,
        *,
        z_clean: torch.Tensor | None = None,
        a_clean: torch.Tensor | None = None,
        drop_h: int = 0,
        lang_c: torch.Tensor | None = None,
        text: TextCond | None = None,
        z_ctx: torch.Tensor | None = None,
        tau_ctx: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """The replica two-pass forward over ``[G || R]``.

        Under ``context_mode="teacher_forcing"`` this is the paper method:

          - G = interleave(z_in(z_clean), a_in(a_clean)) at τ ≡ 0, the stream
            the AR sampler prefills. It supplies the conditioning K/V.
          - R = interleave(z_in(z_noisy.detach()), a_in(a_noisy)): block i
            attends G blocks ≤ i−1 (grad path) plus its own R block, and
            carries loss_z and loss_a.

        ``∂loss_z(frame i)/∂z_clean_i`` is exactly 0: z_i receives gradient
        only as context for later blocks. (The fused and kv_cache variants keep
        an own-frame route through their shared K/V.) loss_a reads R's action
        rows because G's clean actions carry no denoising task, and noisy
        actions in G would contaminate the context of every later block. R
        block i's output equals a single-pass forward whose frames ≠ i (and
        chunks ≠ i−1) are clean at τ=0, see
        ``scripts/verify_fused_two_pass.py``.

        Because K/V come from both streams, this is a plain
        ``forward_single_pass`` over 2S tokens with a custom block mask, so the
        transition needs no change.

        Under ``context_mode="diffusion_forcing"`` G holds the noisy (z, a) at
        their drawn τ (grad-carrying z) and loss_a reads G's action rows.
        ``z_ctx`` / ``tau_ctx`` (diffusion_forcing only; ``context_tau_sampler``)
        replace G's z input and per-frame τ with an independently drawn context
        noising, while R keeps ``(z_noisy, tau_z)``. Both None ⇒ G uses R's
        draw.

        ``two_pass_training=False`` (teacher forcing only) drops the R-stream
        detach: the forward value is unchanged, but loss_z's encoder gradient
        also flows through R's own-frame noisy input.

        ``return_hidden=True`` additionally returns the R stream's per-frame
        trunk output ``z_out [B, T, N, dim]`` (the tensor ``_apply_z_head``
        reads), which the skip head takes as its anchor memory. The returned
        tuple is then 3-long instead of 2.
        """
        B = z_noisy.shape[0]
        device = z_noisy.device
        T, N = self.num_frames, self.num_z_per_frame
        n_steps = self.n_action_steps
        K = self.action_chunk_size
        S = self.seq_len

        teacher_forcing = self.context_mode == "teacher_forcing"
        if teacher_forcing:
            if z_ctx is not None or tau_ctx is not None:
                raise ValueError(
                    "z_ctx/tau_ctx are diffusion_forcing-only (G is clean at "
                    "τ≡0 under teacher forcing)"
                )
            if z_clean is None or a_clean is None:
                raise ValueError(
                    "context_mode='teacher_forcing' requires z_clean and a_clean"
                )
            # G = clean latents at τ≡0; the encoder gradient flows through the
            # clean context K/V only. Context action tokens: clean a_clean at
            # τ=0, or blank@1 under context_actions=false (_a_ctx).
            a_ctx, tau_a_ctx = self._a_ctx(a_clean, torch.zeros_like(tau_a))
            x_g = self._interleave_tokens(self.z_in(z_clean), self._a_embed(a_ctx))
            # R's z input is detached under two-pass training, which blocks
            # collapse through the input path. two_pass_training=false keeps
            # the same forward values but lets the encoder gradient flow
            # through R's own-frame noisy input. The replica mask hides G block
            # i from R block i either way, so there is no clean-answer copy
            # path.
            z_r = z_noisy.detach() if self.two_pass_training else z_noisy
            # Wide heads mirror R's z-input detach state exactly.
            head_x = z_r
            a_r, tau_a_r = self._a_ctx(a_noisy, tau_a)
            x_r = self._interleave_tokens(self.z_in(z_r), self._a_embed(a_r))
            x = torch.cat([x_g, x_r], dim=1)                # [B, 2S, dim]
            # Compact τ: G's frames/chunks all sit at τ≡0 (context action rows
            # follow _a_ctx), R's at the drawn τ.
            tau_a_flat = tau_a_r.reshape(B, -1)             # [B, (T-1)*K]
            tau_z_full = torch.cat([torch.zeros_like(tau_z), tau_z], dim=1)
            tau_a_full = torch.cat(
                [tau_a_ctx.reshape(B, -1), tau_a_flat], dim=1
            )
        else:
            if (z_ctx is None) != (tau_ctx is None):
                raise ValueError("z_ctx and tau_ctx must be given together")
            a_in, tau_a_in = self._a_ctx(a_noisy, tau_a)
            a_emb = self._a_embed(a_in)
            if self.context_actions_clean:
                # G's action rows clean at τ_a ≡ 0, as under teacher forcing
                # and in the AR prefill; only the z context carries noise.
                # loss_a then reads R's rows.
                if a_clean is None:
                    raise ValueError(
                        "context_actions_clean requires a_clean"
                    )
                a_g, tau_a_g = self._a_ctx(a_clean, torch.zeros_like(tau_a))
                a_emb_g = self._a_embed(a_g)
            else:
                a_g, tau_a_g, a_emb_g = a_in, tau_a_in, a_emb
            # G's z: the tied draw or the decoupled context noising
            # (context_tau_sampler), undetached either way (the encoder-grad
            # route through the context K/V).
            z_g = z_noisy if z_ctx is None else z_ctx
            x_g = self._interleave_tokens(self.z_in(z_g), a_emb_g)            # [B, S, dim]
            head_x = z_noisy.detach()  # wide heads match R's detached z input
            x_r = self._interleave_tokens(self.z_in(head_x), a_emb)  # [B, S, dim]
            x = torch.cat([x_g, x_r], dim=1)                                   # [B, 2S, dim]
            # Compact τ: G rows at the context τ (== R's τ_z when tied, so
            # both halves repeat; τ_G under context_tau_sampler), R at τ_z.
            tau_a_flat = tau_a_in.reshape(B, -1)
            tau_g = tau_z if tau_ctx is None else tau_ctx
            tau_z_full = torch.cat([tau_g, tau_z], dim=1)
            tau_a_full = torch.cat([tau_a_g.reshape(B, -1), tau_a_flat], dim=1)
        t_emb_z = self._t_emb(tau_z_full, lang_c).to(x.dtype)
        # Under "shared": G's a tokens read G's frame rows (t), R's read R's
        # (T + t) — t_emb_z is cat([tau_z_G, tau_z_R]).
        t_emb_a = self._t_emb_a(
            t_emb_z, tau_a_full, self.a_tau_rows_replica, lang_c
        )

        block_mask = self._get_replica_block_mask(
            device, drop_h=drop_h, l_mask=self._self_attn_text_mask(text)
        )
        out = self.transition.forward_single_pass(
            x=x,
            z_idx=self.z_idx_replica,
            a_idx=self.a_idx_replica,
            block_mask=block_mask,
            t_emb_z=t_emb_z,
            t_emb_a=t_emb_a,
            z_group=N,
            pos_ids=self.pos_ids_replica,
            text=self._text_for(text, x.dtype),
        )

        # loss_z ← R's z rows (R has G's exact layout, offset by S).
        # loss_a ← G's a rows under diffusion forcing; ← R's a rows under
        # teacher forcing and under context_actions_clean, where G's a rows are
        # clean context without a denoising task.
        z_out = out[:, S:].index_select(1, self.z_idx).reshape(B, T, N, self.dim)
        a_from_r = teacher_forcing or self.context_actions_clean
        a_half = out[:, S:] if a_from_r else out[:, :S]
        a_out = a_half.index_select(1, self.a_idx).reshape(B, n_steps, K, self.dim)
        own_cond = None
        if self.z_head_action_cond:
            # Teacher forcing only (init rule): the clean rows the block's
            # action token carries; a_clean[:, t-1] leads into frame t.
            own_cond = self._own_frame_action_cond(
                a_clean[:, :, 0, : self.action_dim], head_x
            )
        pred_z = self._apply_z_head(z_out, head_x, tau_z, own_cond)
        pred_a = self._a_project(a_out)
        v_hat_z = self.to_velocity(pred_z, z_noisy, tau_z[..., None, None])
        v_hat_a = self._a_velocity(pred_a, a_noisy, tau_a[..., None])
        if return_hidden:
            return v_hat_z, v_hat_a, z_out
        return v_hat_z, v_hat_a

    # ----- state channels --------------------------------------------------- #

    def set_state_norm(self, lo, hi) -> None:
        """Fill the state min/max buffers (train.py calls this before training)."""
        if self.state_dim <= 0:
            raise RuntimeError("set_state_norm requires state_dim > 0")
        lo = torch.as_tensor(lo, dtype=torch.float32).reshape(-1)
        hi = torch.as_tensor(hi, dtype=torch.float32).reshape(-1)
        if lo.numel() != self.state_dim or hi.numel() != self.state_dim:
            raise ValueError(
                f"state stats must have {self.state_dim} dims, "
                f"got {lo.numel()}/{hi.numel()}"
            )
        self.state_lo.copy_(lo.to(self.state_lo.device))
        self.state_hi.copy_(hi.to(self.state_hi.device))
        self._state_norm_ready = True

    def _state_tokens(self, state: torch.Tensor | None, B: int) -> torch.Tensor:
        """Raw per-frame state -> normalized per-action-token state channels.

        ``state`` is ``[B, >= n_action_steps, state_dim]``, frame-aligned.
        Chunk ``t`` (the K actions between frames ``t`` and ``t+1``) gets frame
        ``t``'s state, the one observable at inference, replicated across its K
        tokens. min/max → [-1, 1], clamped; constant dims (hi == lo) map to -1
        via the clamp.
        """
        if state is None:
            raise ValueError("state_dim > 0 requires a `state` tensor")
        if not getattr(self, "_state_norm_ready", False):
            # After load_state_dict the buffers already carry trained values;
            # detect that once. All-zeros lo == hi means "never set".
            if bool((self.state_hi != self.state_lo).any().item()):
                self._state_norm_ready = True
            else:
                raise RuntimeError(
                    "state_lo/state_hi buffers are unset — call set_state_norm() "
                    "(train.py fills them from compute_state_stats) before "
                    "training/sampling with state_dim > 0"
                )
        n_steps, K = self.n_action_steps, self.action_chunk_size
        if state.shape[1] < n_steps or state.shape[-1] != self.state_dim:
            raise ValueError(
                f"state must be [B, >={n_steps}, {self.state_dim}], "
                f"got {tuple(state.shape)}"
            )
        s = state[:, :n_steps].float()
        span = (self.state_hi - self.state_lo).clamp_min(1e-6)
        s = ((s - self.state_lo) / span * 2.0 - 1.0).clamp_(-1.0, 1.0)
        return s[:, :, None, :].expand(B, n_steps, K, self.state_dim)
