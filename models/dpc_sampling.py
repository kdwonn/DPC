"""DPCModel: autoregressive sampling: the KV-cached block stepper and ``sample()``.

Mixin half of :class:`models.dpc.DPCModel`. ``_velocity_step`` advances one
frame / sub-block / chunk against the per-layer KV cache, ``_prefill_clean_blocks``
seeds that cache from clean context, ``_euler_grids`` builds the z / a τ grids
(defaults follow the training samplers), and ``sample`` runs the open-loop /
idm / world-model rollouts on top (context prefixes, guidance, jump_k).
"""
from __future__ import annotations

import logging
import math

import torch

from models.dpc_aux_losses import compose_body_frame_actions

logger = logging.getLogger("dpc.models.dpc")


def _cfg_cat(t):
    """Language CFG: one batch-first input repeated for the unconditioned half (None stays None)."""
    return None if t is None else torch.cat([t, t])


class _DPCSamplingMixin:
    # ----- KV-cached block stepper ---------------------------------------- #

    def _velocity_step(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        b: int,
        tau_z_b: torch.Tensor | None,
        tau_a_b: torch.Tensor | None,
        kv_cache_past: list[tuple[torch.Tensor, torch.Tensor]] | None,
        *,
        update_cache: bool,
        lang_c: torch.Tensor | None = None,
        text_valid: torch.Tensor | None = None,
        return_hidden: bool = False,
        skip_z_head: bool = False,
        part: str = "joint",
        n_frames: int = 1,
    ) -> tuple:
        """Forward only the stepped sub-block against the cached prefix and
        return its per-modality velocities. With ``update_cache=True`` also
        returns the new full per-layer cache (past || stepped tokens) for the
        caller to commit; otherwise the third return value is ``None``.
        ``text_valid`` [B, L] (incontext): the cache begins with the text
        prefix (``MixtureOfTransformers.text_prefix``); only its valid
        entries are attended.

        ``return_hidden=True`` appends the block's trunk output on its z rows
        (before the head) as a 4th element: the sampling-time twin of
        ``velocity_replica(return_hidden=True)``'s ``z_out[:, b]``, which the
        skip head reads as its anchor memory (jump sampling).

        ``skip_z_head=True`` (jump sampling only, with ``return_hidden``)
        skips the own-frame z-head forward and returns ``None`` for ``v_z_b``,
        for callers that want the hidden only. The hidden is unaffected (it is
        computed before the head).

        ``part`` (block_layout): ``"joint"`` steps the whole (z, a_{·-1})
        block; ``"z"`` / ``"a"`` step one sub-block of a decoupled layout,
        z-only (``tau_a_b`` unused) or a-only (``tau_z_b`` unused, ``v_z_b``
        None). The sub-block attends the cache + itself, exactly the R row's
        scope under teacher forcing for that layout.

        ``n_frames`` (frames_per_block): the consecutive frames
        ``[b, b + n_frames)`` stepped together: a chunk, or the part of one
        clipped by the context prefix / ``num_blocks``. The stepped tokens
        are laid out z-first (frames in order, N tokens each) then a
        (chunks a_{b-1} .. a_{b+n_frames-2}, K tokens each); ``forward_step``
        attends them bidirectionally against the cache, which is the chunk
        block's mask scope. ``tau_z_b`` is ``[B]`` or ``[B, n_frames]``,
        ``tau_a_b`` ``[B, K]`` or ``[B, n_frames, K]``. Return shapes: the
        per-frame ones (``[B, N, D]`` / ``[B, K, ad]``) when ``n_frames ==
        1``, and ``[B, n_frames, N, D]`` / ``[B, n_frames, K, ad]`` otherwise.
        Frame 0 (chunk 0) is always stepped alone.
        """
        N, K = self.num_z_per_frame, self.action_chunk_size
        B = z.shape[0]
        n_f = int(n_frames)
        b0, b1 = int(b), int(b) + n_f
        if n_f < 1 or b1 > self.num_frames or (b0 == 0 and n_f != 1):
            raise ValueError(
                f"_velocity_step: bad frame range [{b0}, {b1}) for T="
                f"{self.num_frames} (frame 0 is stepped alone)"
            )
        has_z = part != "a"
        has_a = part != "z" and b0 > 0
        multi = n_f > 1

        z_b: torch.Tensor | None = None
        x_parts: list[torch.Tensor] = []
        pos_parts: list[torch.Tensor] = []
        if has_z:
            assert tau_z_b is not None, "tau_z_b required for a z-carrying sub-block"
            # [B, n_f] internally; the head/velocity below read the per-frame
            # [B] shape when n_f == 1.
            tau_z_b = tau_z_b.reshape(B, n_f)
            z_b = z[:, b0:b1] if multi else z[:, b0]
            x_parts.append(self.z_in(z_b).reshape(B, n_f * N, self.dim))
            pos_parts.append(self.pos_ids.index_select(0, self.z_idx[b0 * N : b1 * N]))
        a_bm1: torch.Tensor | None = None
        if has_a:
            assert tau_a_b is not None, "tau_a_b required for b >= 1"
            tau_a_b = tau_a_b.reshape(B, n_f, K) if multi else tau_a_b.reshape(B, K)
            a_bm1 = a[:, b0 - 1 : b1 - 1] if multi else a[:, b0 - 1]
            a_in, tau_a_in = self._a_ctx(a_bm1, tau_a_b)
            x_parts.append(self._a_embed(a_in).reshape(B, n_f * K, self.dim))
            pos_parts.append(
                self.pos_ids.index_select(0, self.a_idx[(b0 - 1) * K : (b1 - 1) * K])
            )
            tau_a_flat = tau_a_in.reshape(B, n_f * K)
        else:
            tau_a_flat = z.new_zeros(B, 0)
        x_new = x_parts[0] if len(x_parts) == 1 else torch.cat(x_parts, dim=1)
        pos_ids_b = pos_parts[0] if len(pos_parts) == 1 else torch.cat(pos_parts, dim=0)

        # Sub-block-local z/a indices: z-first, then a.
        n_z = n_f * N if has_z else 0
        n_a = n_f * K if has_a else 0
        z_idx_b, a_idx_b = self._step_local_idx(n_z, n_a, z.device)
        # Compact τ: the stepped z tokens share tau_z_b per frame (one group
        # of N per frame); an a-only sub-block has zero z groups.
        t_emb_z = self._t_emb(
            tau_z_b if has_z else z.new_zeros(B, 0), lang_c
        ).to(x_new.dtype)
        if self.action_expert == "shared":
            # Each a token takes its own frame's z row (block 0 has no action
            # tokens). Joint layout only: decoupled + shared is rejected at
            # init; the per-frame row rule matches ``a_tau_rows`` in training.
            E = t_emb_z.shape[-1]
            if not has_a:
                t_emb_a = t_emb_z.new_zeros(B, 0, E)
            elif not multi:
                t_emb_a = t_emb_z.expand(B, K, E)
            else:
                t_emb_a = t_emb_z[:, :, None, :].expand(B, n_f, K, E).reshape(B, n_f * K, E)
        else:
            t_emb_a = self._t_emb(tau_a_flat, lang_c).to(x_new.dtype)

        h_new, new_kv_full = self.transition.forward_step(
            x_new=x_new,
            z_idx_new=z_idx_b,
            a_idx_new=a_idx_b,
            t_emb_z_new=t_emb_z,
            t_emb_a_new=t_emb_a,
            z_group=N,
            pos_ids_new=pos_ids_b,
            kv_cache_past=kv_cache_past,
            text_valid=text_valid,
        )

        h_z = h_new[:, :n_z]
        if multi and has_z:
            h_z = h_z.reshape(B, n_f, N, self.dim)
        v_z_b: torch.Tensor | None = None
        if skip_z_head:
            assert return_hidden, "skip_z_head=True only makes sense with return_hidden=True"
        elif has_z:
            assert z_b is not None
            tau_z_h = tau_z_b if multi else tau_z_b.reshape(B)
            own_cond = None
            if self.z_head_action_cond:
                # The block's committed/clean action row (τ_a = own_tau_a = 0
                # at every world_model call site; tau_a_clean is an init rule
                # of the knob, so _a_ctx never blanks it). Read from ``a``
                # directly: under a_then_z the row was committed by the
                # preceding a sub-step and is not part of this sub-block.
                # Multi-frame: one (k=1, a_{t-1}) row per stepped frame.
                if multi:
                    own_cond = torch.stack(
                        [
                            self._own_frame_action_cond(
                                a[:, t - 1][:, 0, : self.action_dim], z_b
                            )
                            for t in range(b0, b1)
                        ],
                        dim=1,
                    )
                else:
                    own_cond = self._own_frame_action_cond(
                        None if b0 == 0 else a[:, b0 - 1][:, 0, : self.action_dim], z_b
                    )
            pred_z = self._apply_z_head(h_z, z_b, tau_z_h, own_cond)
            v_z_b = self.to_velocity(pred_z, z_b, tau_z_h[..., None, None])
        v_a_b: torch.Tensor | None = None
        if has_a:
            assert a_bm1 is not None and tau_a_b is not None
            h_a = h_new[:, n_z : n_z + n_a]
            if multi:
                h_a = h_a.reshape(B, n_f, K, self.dim)
            pred_a = self._a_project(h_a)
            v_a_b = self._a_velocity(pred_a, a_bm1, tau_a_b[..., None])

        cache = new_kv_full if update_cache else None
        if return_hidden:
            return v_z_b, v_a_b, cache, h_z
        return v_z_b, v_a_b, cache

    def _prefill_clean_blocks(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        kv_cache_past: list[tuple[torch.Tensor, torch.Tensor]] | None,
        *,
        b_start: int,
        b_end: int,
        lang_c: torch.Tensor | None = None,
        text_valid: torch.Tensor | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """Run τ=0 forward over frames [b_start, b_end) to seed the cache.

        Used at the start of AR sampling to insert observed/clean blocks
        (e.g. block 0, which holds the encoder-output ``z_0``) into the cache
        before the denoising loop begins (``kv_cache_past`` = the text prefix
        K/V under incontext, else None). The unit is the chunk
        (``frames_per_block``; the frame at C = 1), clipped to the range;
        under a decoupled ``block_layout`` each chunk is committed one
        sub-block at a time, in layout order.
        """
        B = z.shape[0]
        K = self.action_chunk_size
        for c, f0, f1 in self._chunks_in(b_start, b_end):
            n_f = f1 - f0
            for part in self._sub_parts(c):
                tau_z_b = None if part == "a" else z.new_zeros(B, n_f)
                tau_a_b = a.new_zeros(B, n_f, K) if (part != "z" and f0 > 0) else None
                _, _, kv_cache_past = self._velocity_step(
                    z, a, f0, tau_z_b, tau_a_b, kv_cache_past, update_cache=True,
                    lang_c=lang_c, text_valid=text_valid, part=part, n_frames=n_f,
                )
        return kv_cache_past

    # ----- sampling -------------------------------------------------------- #

    @torch.no_grad()
    def _euler_grids(
        self,
        num_steps: int,
        *,
        tau_grid: str | None = None,
        tau_grid_a: str | None = None,
        tau_shift_alpha_a: float | None = None,
        denoise_schedule: str = "sync",
        denoise_lead: str = "z",
        denoise_alpha: float = 1.0,
        denoise_offset: float = 0.0,
    ) -> tuple[list[float], list[float], list[float]]:
        """The per-modality Euler grids of ``sample()``: ``(taus_z, taus_a,
        da_k)``, i.e. ``num_steps + 1`` τ values from 1 down to the τ = 0 commit
        per stream and the ``num_steps`` action step widths. Pure config →
        floats (no RNG); ``sample()`` forwards its grid knobs here unchanged."""
        delta = 1.0 / num_steps
        # Per-modality Euler grids over the master fraction s_k = 1 − k·delta.
        # By default actions integrate on the uniform grid, and z follows its
        # training marginal's quantile spacing when
        # tau_sampler="shifted_logit_normal":
        # τ_z,k = shift_α(sigmoid(m + σ·Φ⁻¹(s_k))), which concentrates z steps
        # at high noise. Endpoints are pinned exactly (τ=1 start, τ=0 commit).
        # Training draws τ_z ⊥ τ_a, so a mixed (shifted-z, uniform-a) grid
        # pairing is in-distribution. Each z step integrates its own width
        # taus_z[k] − taus_z[k+1].
        taus_a = [1.0 - k * delta for k in range(num_steps)] + [0.0]
        # z Euler grid. The named grids are inference-only alternatives; the
        # actions stay on the uniform grid unless tau_grid_a / tau_a_sampler
        # say otherwise, and z_objective="regression" never reads taus_z:
        #   "quantile"        — the quantile grid of the training marginal.
        #   "shifted_uniform" — τ_k = shift_α(1 − k·δ), the SD3 inference
        #                       convention (it visits lower τ than the
        #                       quantile grid).
        #   "uniform"         — τ_k = 1 − k·δ (no warp).
        if tau_grid not in (None, "quantile", "shifted_uniform", "uniform"):
            raise ValueError(
                "tau_grid must be None | 'quantile' | 'shifted_uniform' | "
                f"'uniform', got {tau_grid!r}"
            )
        # tau_grid=None follows the training sampler: the quantile grid for
        # "shifted_logit_normal", the shifted-uniform grid for
        # "shifted_uniform", else uniform. Likewise tau_grid_a=None follows
        # tau_a_sampler.
        eff_grid = tau_grid
        if eff_grid is None:
            if self.tau_sampler == "shifted_logit_normal":
                eff_grid = "quantile"
            elif self.tau_sampler == "shifted_uniform":
                eff_grid = "shifted_uniform"
            else:
                eff_grid = "uniform"
        if tau_grid_a is None and self.tau_a_sampler == "shifted_uniform":
            tau_grid_a = "shifted_uniform"
        if eff_grid == "quantile" and self.tau_sampler == "shifted_logit_normal":
            s_mid = torch.tensor(
                [1.0 - k * delta for k in range(1, num_steps)], dtype=torch.float64
            )
            q_mid = self._sd3_shift(
                torch.sigmoid(
                    self.tau_logit_mean
                    + self.tau_logit_std * torch.special.ndtri(s_mid)
                ),
                self.tau_shift_alpha,
            )
            taus_z = [1.0] + [float(q) for q in q_mid] + [0.0]
        elif eff_grid == "shifted_uniform":
            taus_z = (
                [1.0]
                + [
                    float(self._sd3_shift(
                        torch.tensor(1.0 - k * delta, dtype=torch.float64),
                        self.tau_shift_alpha,
                    ))
                    for k in range(1, num_steps)
                ]
                + [0.0]
            )
        else:
            # "uniform", or "quantile" under a uniform training sampler
            # (where the quantile map IS the identity).
            taus_z = taus_a
        # OpenWAM schedule knobs, only touched when non-default.
        if tau_grid_a not in (None, "uniform", "shifted_uniform"):
            raise ValueError(f"tau_grid_a must be None | 'uniform' | 'shifted_uniform', got {tau_grid_a!r}")
        if denoise_schedule not in ("sync", "async"):
            raise ValueError(f"denoise_schedule must be 'sync' or 'async', got {denoise_schedule!r}")
        shift_a = float(self.tau_shift_alpha if tau_shift_alpha_a is None else tau_shift_alpha_a)
        if tau_grid_a == "shifted_uniform":
            from models.wan.schedule import sync_grid

            taus_a = sync_grid(num_steps, shift_a)
        # Action Euler step width: the constant ``delta`` on the uniform action
        # grid. Under a shifted / async action grid the step is the grid's own
        # width taus_a[k] − taus_a[k+1], as OpenWAM's ``flow_step``
        # (x + v·(σ_next − σ)).
        uniform_a = tau_grid_a in (None, "uniform") and denoise_schedule == "sync"
        if denoise_schedule == "async":
            from models.wan.schedule import async_grids

            if eff_grid == "quantile" and self.tau_sampler == "shifted_logit_normal":
                raise ValueError(
                    "denoise_schedule='async' needs a shifted-uniform or uniform z grid "
                    "(tau_grid='shifted_uniform' | 'uniform'), not the quantile grid"
                )
            shift_z = float(self.tau_shift_alpha) if eff_grid == "shifted_uniform" else 1.0
            taus_z, taus_a = async_grids(
                num_steps, lead=denoise_lead, alpha=float(denoise_alpha), offset=float(denoise_offset),
                shift_z=shift_z, shift_a=shift_a if tau_grid_a == "shifted_uniform" else 1.0,
            )
        da_k = [delta] * num_steps if uniform_a else [taus_a[k] - taus_a[k + 1] for k in range(num_steps)]
        return taus_z, taus_a, da_k

    # no_grad must sit directly on sample(); without it every call builds an
    # autograd graph.
    @torch.no_grad()
    def sample(
        self,
        video: dict[str, torch.Tensor] | None,
        action: torch.Tensor | None = None,
        *,
        mode: str,
        num_steps: int = 16,
        autoregressive: bool = True,
        kv_cache: bool = True,
        num_blocks: int | None = None,
        n_context_blocks: int = 1,
        z_clean: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
        tau_grid: str | None = None,
        guidance_scale: float | None = None,
        guidance_mode: str = "history",
        lang_pooled: torch.Tensor | None = None,
        lang_valid: torch.Tensor | None = None,
        lang_tokens: torch.Tensor | None = None,
        lang_mask: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        jump_k: int | None = None,
        tau_grid_a: str | None = None,
        tau_shift_alpha_a: float | None = None,
        denoise_schedule: str = "sync",
        denoise_lead: str = "z",
        denoise_alpha: float = 1.0,
        denoise_offset: float = 0.0,
        lang_proprio: torch.Tensor | None = None,
        a_noise: torch.Tensor | None = None,
        lang_proprio_mask: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        lang_guidance_scale: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Flow-matching Euler sampling in one of three modes.

        Modes (all pin the context prefix of length H = ``n_context_blocks``):
          - ``open_loop``:    z_{H..T-1} denoised from noise; a denoised.
          - ``idm``:          z fully clean (frozen); a denoised from noise.
          - ``world_model``:  z_{H..T-1} denoised from noise; a frozen at clean.

        ``tau_a_sampler='clean'`` and the action-free model serve
        ``world_model`` only, because neither ever denoises an action.

        Blocks ``[0, H)`` are observed context and are never denoised: their
        frames are pinned at ``z_clean[:, :H]`` and, for ``H > 1``, the executed
        inter-frame chunks at ``a_clean[:, :H-1]`` (both at τ=0), matching the
        teacher-forcing training layout of clean past frames + clean past
        actions. ``H=1`` (default) conditions on z₀ only. With
        ``autoregressive=True`` (default), denoising follows the model's
        block-causal layout: block 0 holds ``z_0`` alone and block ``b≥1``
        holds ``(z_b, a_{b-1})``. Each block runs its own ``num_steps`` Euler
        integration with earlier blocks pinned at clean (τ=0); future blocks
        are inert under the causal mask. With ``autoregressive=False``, blocks
        H..T-1 are denoised concurrently (the context prefix still pinned).

        ``block_layout`` changes the unit of the AR loop from the frame block
        to its sub-blocks, denoised and committed in layout order. z_then_a:
        z_b (``num_steps``) → commit → a_{b−1} (``num_steps``) → commit;
        a_then_z: a_{b−1} → commit → z_b → commit. A sub-block the mode does
        not denoise (idm's z, world_model's a) is committed clean without
        Euler steps. Each sub-step attends exactly the committed context its
        R row trained against under teacher forcing. ``guidance_scale`` and
        ``jump_k`` are joint-layout only. ``autoregressive=False`` ignores the
        sub-block order (a joint-τ diagnostic under every layout).

        ``frames_per_block`` = C > 1 makes the chunk the unit of the AR loop:
        frames 1+(c−1)C .. cC are denoised together (their N·C z tokens, and
        their C action chunks, bidirectional within the stepped sub-block), in
        the same per-sub-block layout order. ``n_context_blocks`` and
        ``num_blocks`` stay frame counts; a value off a chunk boundary yields a
        partial chunk (warned once).

        ``kv_cache=True`` (default) uses the incremental ``forward_step`` path
        in the AR branch: K/V from clean prefix blocks are cached and only
        block ``b``'s tokens are processed each Euler step. ``kv_cache=False``
        falls back to a full-sequence forward each step, kept for numerical
        verification (see ``scripts/verify_kv_cache.py``).

        ``num_blocks`` (AR only) stops the block loop after that many denoised
        blocks: blocks H..H+num_blocks-1 are sampled, later blocks keep their
        initial state (noise), so callers must slice ``z_pred[:, :H+num_blocks]``
        / ``a_pred[:, H-1:H-1+num_blocks]``. Valid because the block-causal
        mask makes block b independent of blocks > b (receding-horizon use).

        ``z_clean`` (``[B, T, N, encoder_out_dim]``) bypasses the encoder with
        pre-computed frame features, so serving callers can cache per-frame
        features across replans. Only slots that are read matter (``[:, :H]``
        in open_loop mode; all T in idm/world_model, where clean frames are
        targets). When given, ``video`` is ignored and may be ``None``.

        ``state`` (``[B, >= T-1, state_dim]``, raw units, frame-aligned) is
        required iff ``state_dim > 0``: chunk ``t`` gets frame ``t``'s state as
        extra action-token channels. Under ``state_mode="denoise"`` these are
        jointly denoised: in open_loop only the context chunks' states (frames
        ``[0, H-1)``) are read as clean pins, and the entries at slots
        ``>= H-1`` are shape-only. Under ``state_mode="clean"`` every chunk's
        state channels are pinned from this tensor and never integrated: slot
        ``H-1`` (the current frame's state) is a live conditioning input, and
        slots ``>= H`` are read only at ``num_blocks > 1``.

        ``z_objective="regression"`` changes only the z half of the loop: the
        to-be-predicted z slots hold the training-time blank token (zeros) at
        τ_z = 1 while the action Euler-integrates as usual, and each block's z
        is then committed in one deterministic forward (``num_steps`` still
        governs the action). ``idm`` is unchanged (but its clean own-block z
        input is never seen by the R stream in regression training).

        Language inputs (missing language → the null condition):
          ``lang_pooled`` / ``lang_valid`` — the loader's pooled instruction
            embedding (adaln / incontext), applied at every AdaLN site of every
            forward below, in both branches of history guidance.
          ``lang_tokens`` / ``lang_mask`` — the text tokens (incontext /
            xattn). On the KV-cache path their per-layer K/V are computed once
            (``text_prefix``) and seed both caches of history guidance: the
            unconditioned branch keeps the instruction and drops only the
            visual history.
          ``lang_proprio`` ``[B, lang_proprio_dim]`` — the normalized proprio
            vector that becomes the extra xattn text token.
          ``lang_proprio_mask`` ``[B, lang_proprio_dim]`` bool — its per-source
            live-dim mask, required under ``lang_proprio_mask=true`` (no
            all-ones default), ignored otherwise.

        ``lang_guidance_scale`` (language classifier-free guidance, w): the B
        conditioned rows and B unconditioned twins run as one batch of 2B
        through every forward of the rollout, so each half keeps its own KV
        cache (under xattn the instruction enters every layer's K/V; a shared
        cache would carry the condition into the unconditioned half). The twin
        of a row is the row with ``lang_valid`` False, i.e. the input that
        ``lang_drop_prob`` trains (xattn: all-zero text tokens, the proprio
        token kept; adaln: the learned null embedding; incontext: the null
        prefix). Each integrated velocity is combined
        ``v = v_u + w·(v_c − v_u)`` (in fp32) and applied to both halves, which
        share the same initial draws and commits. w = 1 follows the conditioned
        velocity (up to fp re-association), w = 0 is the unconditioned model.
        Needs the instruction (``lang_tokens`` / ``lang_mask``, or
        ``lang_pooled`` under adaln, all three under incontext) and a
        checkpoint trained with ``lang_drop_prob`` > 0 (warned once otherwise;
        refused in train mode). Not with ``guidance_scale`` or ``jump_k``.
        ``None`` (default) is off. Doubles the cost of every forward after the
        encoder.

        ``guidance_scale`` (history guidance, w): per Euler step the block's
        velocity is computed twice: cond (normal cache: observed context +
        committed blocks) and uncond (a separate cache that never saw the
        observed context prefix; committed blocks are re-prefilled into it in
        their reduced attention scope, so no deep-layer K/V can leak context).
        The two are combined as ``v = v_u + w·(v_c − v_u)``. Temporal position
        is relative RoPE only, so for action-free blocks the uncond branch
        equals the model run on a shorter sequence that starts at the first
        rollout block. ``guidance_mode="full"`` drops the committed blocks from
        the uncond scope as well. ``None`` (default) skips the second branch.
        Doubles the z forward passes. Requires mode='world_model',
        z_objective='flow', autoregressive kv_cache sampling.

        ``action_mask`` (OpenWAM's inactive-dim pinning): bool ``[action_dim]``
        or ``[B, action_dim]``, True = a live action dim of that sample's
        embodiment. Training noises every dim but leaves the masked ones out of
        loss_a, so their predicted velocity is unconstrained; integrating it
        feeds off-distribution values back into the next step. With a mask,
        every masked dim of a generated action row is reset after each action
        Euler update to its forward-process value
        ``(1 − τ_next)·a_clean + τ_next·ε0`` (ε0 = the row's init draw), i.e.
        what training fed the model at that τ, and exactly the clean value at
        the τ = 0 commit. The mask is per dim on purpose: the loader's
        ``[B, L, D]`` mask also marks padded tail rows, which must not be
        pinned (reduce it with ``.any(dim=1)``). Context rows, state channels
        and world_model are untouched. ``None`` (default) pins nothing.

        ``noise``: the z-init noise tensor, ``z_clean``-shaped, used in place
        of ``randn_like(z_clean)`` for the denoised z rows (ignored for the
        pinned context rows and under the regression objective, whose z-init is
        zeros). A caller that expands one ``[1, T, N, D]`` draw over the batch
        gets identical noise across rows (common random numbers for CEM
        scoring). ``a_noise`` is the twin for the action stream:
        ``[B, (T-1)*K, action_dim]`` or ``[B, T-1, K, action_dim]``, used for
        the open_loop / idm draws.

        Schedule knobs:
          ``tau_grid`` — None (follow ``tau_sampler``) | "quantile" |
            "shifted_uniform" | "uniform": the z grid, see ``_euler_grids``.
          ``tau_grid_a`` — None (follow ``tau_a_sampler``: shifted-uniform when
            trained so, else uniform) | "uniform" | "shifted_uniform": the
            action grid takes the SD3/Wan shift ``tau_shift_alpha_a`` (None =
            ``tau_shift_alpha``; Wan/OpenWAM: 5).
          ``denoise_schedule`` — "sync" (both streams step in lockstep on
            their own grids) | "async": the ``denoise_lead`` stream ("z" | "a")
            denoises earlier along the α-shift curve ``denoise_alpha`` ≥ 1, the
            other is delayed by ``denoise_offset`` ∈ [0, 1); each then follows
            its own shifted grid (models/wan/schedule.py). α = 1, offset = 0
            equals "sync".

        ``jump_k`` (composed skip head) replaces the AR rollout with one
        skip-head query: prefill blocks ``[0, H)`` as usual, run a single
        trunk pass for block H at ``τ_z = 1`` (own frame = the initial noise
        draw; the block still carries the candidate's first action
        ``a_{H-1}``), then Euler-integrate the skip head on the same ``taus_z``
        grid to produce frame ``H + jump_k`` directly, conditioned on
        ``jump_k`` and on the composed displacement of the clean action rows
        ``[H, H + jump_k)``. Only frame ``H + jump_k`` is written: every other
        predicted frame is left at its initial noise, so callers must read that
        frame alone. Under ``z_objective="regression"`` the own frame and the
        skip query are the blank token at τ = 1 and the skip head commits x̂ in
        one forward (``num_steps`` unused). ``a_pred`` is the clean action.
        world_model mode on the autoregressive kv_cache path only, with
        ``lang_cond='none'``.

        Returns ``{z_pred, z_clean, a_pred, a_clean}`` (+ ``s_pred, s_clean``
        when ``state_dim > 0``; ``a_pred``/``a_clean`` are then already sliced
        to the true action dims).
        """
        if mode not in ("open_loop", "idm", "world_model"):
            raise ValueError(f"Unknown sample mode: {mode!r}")
        if jump_k is not None and getattr(self, "skip_cond_type", "composed") == "k_only":
            raise ValueError(
                "jump_k is not supported under skip_cond_type='k_only' (the "
                "skip head is a train-only auxiliary head: its "
                "marginal k-ahead target has no jump sampling protocol)"
            )
        if jump_k is not None and getattr(self, "skip_cond_type", "composed") == "action_seq":
            # Checked before the layout, whose error would otherwise hide the
            # real reason when frames_per_block > 1.
            raise ValueError(
                "jump_k is not supported under skip_cond_type='action_seq' "
                "(this skip head is a train-only auxiliary head: no jump "
                "sampling protocol is defined for padded action-chunk tokens)"
            )
        if self.block_layout != "joint" or self.frames_per_block > 1:
            if guidance_scale is not None:
                raise ValueError(
                    "guidance_scale requires block_layout='joint' and "
                    "frames_per_block=1 (history guidance is wired for the "
                    "per-frame joint block step only)"
                )
            if jump_k is not None:
                raise ValueError(
                    "jump_k requires block_layout='joint' and frames_per_block=1 "
                    "(the jump steps the single (z_H, a_{H-1}) block jointly)"
                )
        if self.action_objective == "regression" and mode != "world_model":
            raise NotImplementedError(
                "action_objective='regression' supports mode='world_model' only "
                "(the one-step action head has no Euler integration)"
            )
        if self.action_free and mode != "world_model":
            raise ValueError(
                "action-free model (action_dim=0) supports mode='world_model' "
                f"only, got {mode!r}"
            )
        if self.tau_a_clean and mode in ("idm", "open_loop"):
            raise ValueError(
                f"tau_a_sampler='clean' supports mode='world_model' only, got "
                f"{mode!r}: the action tokens were never denoised in training "
                "and no a_head exists, so there is nothing to integrate"
            )
        if z_clean is None and not video:
            raise ValueError("video dict is empty and no z_clean given")
        H = n_context_blocks
        if not 1 <= H <= self.num_frames - 1:
            raise ValueError(
                f"n_context_blocks must be in [1, {self.num_frames - 1}], "
                f"got {H}"
            )
        if guidance_mode not in ("history", "full"):
            raise ValueError(
                f"guidance_mode must be 'history' or 'full', got "
                f"{guidance_mode!r}"
            )
        if guidance_scale is not None:
            if mode != "world_model":
                raise ValueError(
                    "guidance_scale requires mode='world_model' (the uncond "
                    f"branch drops only the GT z context), got {mode!r}"
                )
            if self.z_objective == "regression":
                raise ValueError(
                    "guidance_scale requires z_objective='flow' — the "
                    "regression row has no Euler integration to guide"
                )
            if not (autoregressive and kv_cache):
                raise ValueError(
                    "guidance_scale requires autoregressive=True and "
                    "kv_cache=True (dual-cache history guidance is only "
                    "wired on the incremental path)"
                )
        cfg = lang_guidance_scale is not None
        if cfg:
            if self.lang_cond == "none":
                raise ValueError("lang_guidance_scale needs a language-conditioned model (lang_cond != 'none')")
            if guidance_scale is not None or jump_k is not None or self.transition_type == "flowwm":
                raise ValueError(
                    "lang_guidance_scale cannot be combined with guidance_scale (history guidance), "
                    "jump_k or transition_type='flowwm'"
                )
            # xattn reads the tokens only; adaln the pooled vector; incontext both (_lang_cond nulls an
            # incontext row whose lang_pooled is missing, tokens or not).
            need = {"xattn": ("lang_tokens", "lang_mask"), "adaln": ("lang_pooled",),
                    "incontext": ("lang_pooled", "lang_tokens", "lang_mask")}[self.lang_cond]
            given = {"lang_pooled": lang_pooled, "lang_tokens": lang_tokens, "lang_mask": lang_mask}
            if any(given[k] is None for k in need):
                raise ValueError(
                    f"lang_guidance_scale needs the instruction ({' / '.join(need)} under lang_cond="
                    f"{self.lang_cond!r}): without it both halves are the null condition"
                )
            if not math.isfinite(float(lang_guidance_scale)):
                raise ValueError(f"lang_guidance_scale must be finite, got {lang_guidance_scale!r}")
            if self.training and self.lang_drop_prob > 0.0:
                raise ValueError(
                    "lang_guidance_scale in train mode: the lang_drop_prob draw would null conditioned rows "
                    "(call .eval() first)"
                )
            if self.lang_drop_prob == 0.0 and not getattr(self, "_lang_cfg_untrained_warned", False):
                self._lang_cfg_untrained_warned = True
                logger.warning(
                    "sample(lang_guidance_scale=%s) on a model built with lang_drop_prob=0: unless the "
                    "checkpoint was trained with language dropout, its unconditioned (null-text) input was "
                    "never trained", lang_guidance_scale,
                )
        if jump_k is not None:
            if self.skip_head == "none":
                raise ValueError(
                    "jump_k requires a skip head (model.skip_head != 'none')"
                )
            if self.lang_cond != "none":
                raise ValueError(
                    "jump_k requires lang_cond='none'; language-conditioned "
                    f"jump sampling is not supported (got {self.lang_cond!r})"
                )
            if mode != "world_model":
                raise ValueError(
                    f"jump_k requires mode='world_model', got {mode!r}"
                )
            if not (autoregressive and kv_cache):
                raise ValueError(
                    "jump_k requires autoregressive=True and kv_cache=True "
                    "(the jump is wired on the incremental path only)"
                )
            if self.transition_type != "mot":
                raise ValueError("jump_k requires transition_type='mot'")
            if guidance_scale is not None or num_blocks is not None:
                raise ValueError(
                    "jump_k is incompatible with guidance_scale / num_blocks "
                    "(a single jump has no per-block loop to guide or stop)"
                )
            if not 1 <= jump_k <= self.num_frames - 1 - H:
                raise ValueError(
                    f"jump_k must be in [1, {self.num_frames - 1 - H}] with "
                    f"n_context_blocks={H} (H + jump_k <= T-1), got {jump_k}"
                )
            if jump_k > self.skip_k_max:
                # An error, not a warning: the head was never trained at this k.
                raise ValueError(
                    f"jump_k={jump_k} > skip_k_max={self.skip_k_max}: the skip "
                    "head was never trained at this k (in-window law draws "
                    "k in [1, skip_k_max])"
                )
        if num_blocks is not None:
            if not autoregressive:
                raise ValueError("num_blocks requires autoregressive=True")
            if not 1 <= num_blocks <= self.num_frames - H:
                raise ValueError(
                    f"num_blocks must be in [1, {self.num_frames - H}] with "
                    f"n_context_blocks={H}, got {num_blocks}"
                )
        C = self.frames_per_block
        if C > 1 and autoregressive:
            # Chunk boundaries are the frames 1 + c·C. A context prefix or an
            # early stop inside a chunk yields a partial chunk: well-defined
            # (the mask restricted to the present tokens), but its z rows then
            # attend clean same-chunk frames that training showed as noisy
            # ones. Warn once each.
            if (H - 1) % C != 0 and not getattr(self, "_chunk_ctx_warned", False):
                self._chunk_ctx_warned = True
                logger.warning(
                    "sample(): n_context_blocks=%d is not a chunk boundary under "
                    "frames_per_block=%d (boundaries are 1 + c*C): the first "
                    "generated chunk is partial (frames %d..%d denoised beside "
                    "their clean same-chunk context frames).",
                    H, C, H, self._chunk_span(self._chunk_of(H))[1] - 1,
                )
            if num_blocks is not None and not getattr(self, "_chunk_nb_warned", False):
                # The stop frame H + num_blocks must sit on a chunk edge, the
                # same test as the uncached path's refusal below; the model's
                # own short last chunk (stop == T) is a complete block.
                b_end_ = H + num_blocks
                c_end_ = self._chunk_span(self._chunk_of(b_end_ - 1))[1]
                if b_end_ != c_end_:
                    self._chunk_nb_warned = True
                    logger.warning(
                        "sample(): n_context_blocks + num_blocks = %d is not a chunk "
                        "boundary under frames_per_block=%d: the last generated chunk "
                        "is partial (its chunk runs to frame %d; num_blocks=%d would "
                        "complete it).", b_end_, C, c_end_ - 1, c_end_ - H,
                    )

        T = self.num_frames
        n_steps = self.n_action_steps
        K = self.action_chunk_size
        N = self.num_z_per_frame

        if z_clean is None:
            cam_names = self.cameras or tuple(video.keys())
            cam_frames = [video[name] for name in cam_names]
            z_clean = self.encoder(cam_frames)  # [B, T, N, encoder_out_dim]
            self._check_latent_frames(z_clean, cam_frames[0].shape[1])
        B = z_clean.shape[0]
        device = z_clean.device
        B0 = B   # the caller's rows; under language CFG rows [B0, 2·B0) are their unconditioned twins
        if cfg:
            lv = (torch.ones(B0, dtype=torch.bool, device=device) if lang_valid is None
                  else torch.as_tensor(lang_valid, device=device).to(torch.bool).reshape(B0))
            lang_valid = torch.cat([lv, torch.zeros_like(lv)])
            z_clean, action, state, noise, a_noise = map(_cfg_cat, (z_clean, action, state, noise, a_noise))
            lang_pooled, lang_tokens, lang_mask, lang_proprio, lang_proprio_mask = map(
                _cfg_cat, (lang_pooled, lang_tokens, lang_mask, lang_proprio, lang_proprio_mask)
            )
            if action_mask is not None and torch.as_tensor(action_mask).dim() == 2:
                action_mask = _cfg_cat(torch.as_tensor(action_mask, device=device))
            B = z_clean.shape[0]
            has_text = lv if lang_mask is None else lv & torch.as_tensor(lang_mask[:B0], device=device).any(1)
            if not bool(has_text.any()) and not getattr(self, "_lang_cfg_null_warned", False):
                self._lang_cfg_null_warned = True
                logger.warning(
                    "sample(lang_guidance_scale=%s): no row carries an instruction (lang_valid / lang_mask "
                    "all empty), so both halves are the null condition and the guidance does nothing",
                    lang_guidance_scale,
                )
        lang_c, text = self._lang_cond(
            lang_pooled, lang_valid, B, device, strict=False,
            lang_tokens=lang_tokens, lang_mask=lang_mask, lang_proprio=lang_proprio,
            lang_proprio_mask=lang_proprio_mask,
        )
        # incontext / xattn: text K/V once for the whole rollout (τ-free), the
        # seed of every KV cache below; under incontext the valid mask is the
        # one per-sample structure of the otherwise open step attention.
        text_valid = self._self_attn_text_mask(text)
        text_kv = (
            None if text is None
            else self.transition.text_prefix(self._text_for(text, z_clean.dtype))
        )

        if self.action_free:
            # Zero-width placeholder; a provided ``action`` is ignored.
            a_clean = z_clean.new_zeros(B, n_steps, 0, 0)
        else:
            if action is None:
                raise ValueError("action is required (action_dim > 0)")
            needed = n_steps * K
            if action.shape[1] < needed:
                raise ValueError(
                    f"action sequence length {action.shape[1]} < required {needed}"
                )
            a_clean = (
                action[:, :needed].float().reshape(B, n_steps, K, self.action_dim)
            )
        if self.state_dim > 0:
            a_clean = torch.cat([a_clean, self._state_tokens(state, B)], dim=-1)

        # z_objective='regression': to-be-predicted z slots hold the training-
        # time blank token (zeros) instead of gaussian noise; they are never
        # Euler-integrated: each block's z is committed in one deterministic
        # forward at τ_z = 1 (see the det_z branches below).
        det_z = self.z_objective == "regression"
        # τ_a of a not-yet-committed (own-block) action token while the action
        # stream is frozen (world_model): 0 (clean conditioning), or 1 under
        # action_objective='regression', where the R stream's own-block action
        # row trained as blank@τ=1 and _a_ctx blanks exactly the τ_a>0 tokens.
        own_tau_a = 1.0 if self.action_objective == "regression" else 0.0
        if noise is not None and tuple(noise.shape) != tuple(z_clean.shape):
            raise ValueError(
                f"noise must be z_clean-shaped {tuple(z_clean.shape)}, got {tuple(noise.shape)}"
            )

        def _randn(t: torch.Tensor) -> torch.Tensor:
            if not cfg:
                return torch.randn_like(t)
            r = torch.randn_like(t[:B0])     # language CFG: one draw per row, shared by its twin
            return torch.cat([r, r])

        def _guide(v: torch.Tensor | None) -> torch.Tensor | None:
            # Language CFG: v = v_u + w·(v_c − v_u), applied to both halves (linear in v ≡ linear in x̂, and
            # _unclamp_v is a scalar multiply, so combining before it is exact). In fp32: under bf16 autocast the
            # heads return bf16, and w > 1 would amplify the combine's own rounding. Identity when off.
            if not cfg or v is None:
                return v
            v_c, v_u = v[:B0].float(), v[B0:].float()
            v = v_u + float(lang_guidance_scale) * (v_c - v_u)
            return torch.cat([v, v])

        def _z_init() -> torch.Tensor:
            if det_z:
                return torch.zeros_like(z_clean)
            if noise is not None:
                return noise.to(device=z_clean.device, dtype=z_clean.dtype).clone()
            return _randn(z_clean)

        def _a_init() -> torch.Tensor:
            if a_noise is None:
                return _randn(a_clean)
            an = a_noise.to(device=a_clean.device, dtype=a_clean.dtype).reshape(B, n_steps, K, -1)
            if an.shape[-1] == self.action_dim and self.state_dim > 0:
                an = torch.cat([an, _randn(a_clean[..., self.action_dim:])], dim=-1)
            if tuple(an.shape) != tuple(a_clean.shape):
                raise ValueError(f"a_noise must reshape to {tuple(a_clean.shape)}, got {tuple(a_noise.shape)}")
            return an.clone()

        if mode == "open_loop":
            z = _z_init()
            a = _a_init()
            denoise_z, denoise_a = True, True
        elif mode == "idm":
            z = z_clean.clone()
            a = _a_init()
            denoise_z, denoise_a = False, True
        else:  # world_model
            z = _z_init()
            a = a_clean.clone()
            denoise_z, denoise_a = True, False
        # Blocks [0, H) are observed context in every mode: frames pinned
        # clean, and for H > 1 the executed inter-frame chunks too.
        z[:, :H] = z_clean[:, :H]
        if H > 1:
            a[:, : H - 1] = a_clean[:, : H - 1]
        ad = self.action_dim
        if self._clean_state:
            # state_mode="clean": state channels are observed conditioning in
            # every chunk: pinned from the provided state tensor, never
            # integrated. Chunk H-1 reads the current frame's state; chunks
            # ≥ H read the caller's entries (only used at num_blocks > 1).
            a[..., ad:] = a_clean[..., ad:]

        # action_mask: the init draw of the masked action dims, kept so each
        # update can reset them onto their forward-process path.
        a_pin: tuple[torch.Tensor, torch.Tensor] | None = None
        if action_mask is not None and denoise_a:
            live = torch.as_tensor(action_mask, device=device).to(torch.bool)
            if live.dim() == 1:
                live = live.expand(B, -1)
            if tuple(live.shape) != (B, ad):
                raise ValueError(
                    f"action_mask must be [{ad}] or [B={B}, {ad}] (per-dim; reduce the "
                    f"loader's [B, L, D] mask with .any(dim=1)), got {tuple(action_mask.shape)}"
                )
            a_pin = (~live[:, None, None, :], a[..., :ad].clone())

        def _pin_masked(t0: int, t1: int, tau: float) -> None:
            if a_pin is None:
                return
            inactive, eps0 = a_pin
            path = (1.0 - tau) * a_clean[:, t0:t1, :, :ad] + tau * eps0[:, t0:t1]
            a[:, t0:t1, :, :ad] = torch.where(inactive, path, a[:, t0:t1, :, :ad])

        taus_z, taus_a, da_k = self._euler_grids(
            num_steps, tau_grid=tau_grid, tau_grid_a=tau_grid_a, tau_shift_alpha_a=tau_shift_alpha_a,
            denoise_schedule=denoise_schedule, denoise_lead=denoise_lead,
            denoise_alpha=denoise_alpha, denoise_offset=denoise_offset,
        )
        b_end = T if num_blocks is None else H + num_blocks

        if jump_k is not None:
            # ---- skip-head jump ----------------------------------------
            kv_cache_past = self._prefill_clean_blocks(
                z, a, None, b_start=0, b_end=H
            )
            # One trunk pass for the anchor block at τ_z = 1 (own frame =
            # noise, clean context in the cache, own action row = a_{H-1}).
            # h_H is the block's trunk output before the own-frame head, the
            # R-stream z_out[:, H] the skip head was trained on.
            _, _, _, h_H = self._velocity_step(
                z, a, H, z.new_ones(B), a.new_full((B, K), own_tau_a),
                kv_cache_past, update_cache=False, return_hidden=True,
                skip_z_head=True,  # own-frame head output is never read here
            )
            rows_unscaled = (
                a_clean[:, :, 0, : self.action_dim].float()
                * self.action_scales.to(torch.float32)
            )
            t_j = torch.full((B, 1), H, device=device, dtype=torch.long)
            k_j = torch.full((B, 1), int(jump_k), device=device, dtype=torch.long)
            A = compose_body_frame_actions(rows_unscaled, t_j, k_j)
            kf = k_j.to(z.dtype)
            A_norm = A.to(z.dtype) / (
                kf[..., None] * self.action_scales.to(z.dtype)
            )
            cond = self.skip_cond(kf / self.skip_k_norm, A_norm)   # [B, 1, W]
            head = self._skip_head_module()
            x = z[:, H + jump_k].unsqueeze(1)      # [B, 1, N, D] initial noise
            h_m = h_H.unsqueeze(1)
            if det_z:
                # Regression skip head: x is the blank (_z_init zeros); one
                # head forward at τ = 1, committed by a single Δ=1 step
                # (exact at τ=1: x − v̂ = x̂), as in training's x-space loss.
                tau_t = x.new_ones((B, 1))
                pred = head(h_m, x, tau_t, cond)
                x = x - self.to_velocity(pred, x, tau_t[..., None, None])
            for kk in range(0 if det_z else num_steps):
                tau_zk = taus_z[kk]
                dz = taus_z[kk] - taus_z[kk + 1]
                tau_t = x.new_full((B, 1), tau_zk)
                pred = head(h_m, x, tau_t, cond)
                v = self.to_velocity(pred, x, tau_t[..., None, None])
                x = x - dz * self._unclamp_v(v, tau_zk)
            z[:, H + jump_k] = x.squeeze(1)
        elif self.transition_type == "flowwm":
            # Not part of this release (see transition_type). Joint denoising
            # of all T−H target frames; autoregressive/kv_cache are ignored.
            Hf = self.flowwm_n_context
            if guidance_scale is not None:
                raise NotImplementedError(
                    "guidance_scale is wired on the AR kv_cache path only — "
                    "not supported under transition_type='flowwm' (joint "
                    "denoising, no per-block cache to split)"
                )
            if num_blocks is not None:
                raise NotImplementedError(
                    "num_blocks (per-block AR early stop) requires the "
                    "autoregressive kv_cache sampler, which "
                    "transition_type='flowwm' cannot serve (the DDT "
                    "denoises all target frames jointly against the fixed "
                    f"{Hf}-frame clean context)"
                )
            if H > Hf:
                raise ValueError(
                    f"n_context_blocks={H} > flowwm_n_context_frames={Hf}: "
                    "the DDT context embedders are fixed at "
                    f"{Hf} context frames"
                )
            if H < Hf:
                # The architecture cannot condition on fewer than Hf frames:
                # raise the prefix to Hf and pin the extra frames clean.
                if not getattr(self, "_flowwm_ctx_warned", False):
                    self._flowwm_ctx_warned = True
                    logger.warning(
                        "sample(): n_context_blocks=%d < flowwm_n_context_"
                        "frames=%d — coercing to %d (frames [%d, %d) are "
                        "pinned clean, not predicted). The DDT context "
                        "length is a fixed architectural property.",
                        H, Hf, Hf, H, Hf,
                    )
                z[:, :Hf] = z_clean[:, :Hf]
                H = Hf
            if denoise_z:
                for k in range(num_steps):
                    tau_zk = taus_z[k]
                    dz = taus_z[k] - taus_z[k + 1]
                    tau_tgt = z.new_full((B, T - Hf), tau_zk)
                    pred = self.transition(z[:, Hf:], tau_tgt, z_clean[:, :Hf])
                    v_z = self.to_velocity(
                        pred, z[:, Hf:], tau_tgt[..., None, None]
                    )
                    z[:, Hf:] = z[:, Hf:] - dz * self._unclamp_v(v_z, tau_zk)
        elif not autoregressive:
            # det_z: z rows are held at (blank, τ=1) as conditioning while the
            # action integrates; z is committed once at the end. With a frozen
            # a (world_model) the Euler loop has nothing left to integrate.
            n_euler = 0 if (det_z and not denoise_a) else num_steps
            for k in range(n_euler):
                tau_zk, tau_ak = taus_z[k], taus_a[k]
                dz = taus_z[k] - taus_z[k + 1]
                tau_z = torch.full(
                    (B, T),
                    (1.0 if det_z else tau_zk) if denoise_z else 0.0,
                    device=device,
                    dtype=z.dtype,
                )
                tau_z[:, :H] = 0.0  # context prefix frozen at clean
                tau_a = torch.full(
                    (B, n_steps, K),
                    tau_ak if denoise_a else own_tau_a,
                    device=device,
                    dtype=a.dtype,
                )
                tau_a[:, : H - 1] = 0.0
                v_z, v_a = self.velocity(z, a, tau_z, tau_a, two_pass=False, lang_c=lang_c, text=text)
                v_z, v_a = _guide(v_z), _guide(v_a)
                if denoise_z and not det_z:
                    z[:, H:] = z[:, H:] - dz * self._unclamp_v(v_z[:, H:], tau_zk)
                if denoise_a:
                    a[:, H - 1 :] = a[:, H - 1 :] - da_k[k] * self._unclamp_v(
                        v_a[:, H - 1 :], tau_ak, self.prediction_type_a
                    )
                    _pin_masked(H - 1, n_steps, taus_a[k + 1])
                    if self._clean_state:  # state channels stay pinned
                        a[..., ad:] = a_clean[..., ad:]
            if det_z and denoise_z:
                # Deterministic joint commit: one forward with blank z @ τ=1
                # against the committed actions (τ_a = 0); x̂ is recovered by a
                # single Δ=1 Euler step (exact at τ=1: z − v̂ = x̂). Frames
                # beyond H attend each other's blank z here, unlike training;
                # this concurrent branch is a diagnostic.
                tau_z = torch.full((B, T), 1.0, device=device, dtype=z.dtype)
                tau_z[:, :H] = 0.0
                tau_a = torch.full(
                    (B, n_steps, K), own_tau_a, device=device, dtype=a.dtype
                )
                tau_a[:, : H - 1] = 0.0
                v_z, _ = self.velocity(z, a, tau_z, tau_a, two_pass=False, lang_c=lang_c, text=text)
                z[:, H:] = z[:, H:] - _guide(v_z)[:, H:]
        elif not kv_cache:
            # Reference (uncached) AR path: full-sequence forward each Euler
            # step. Each chunk (``_chunks_in``; the frame at C = 1) is denoised
            # sub-block by sub-block in layout order (``_sub_parts``; "joint"
            # = the single (z, a) step over the chunk's frames). Under a
            # decoupled layout the sub-block not being stepped is either
            # already committed (τ=0, its current value) or a later block that
            # the mask makes inert.
            # A chunk cut by ``num_blocks`` cannot be expressed here: the
            # un-generated rest of the chunk is in the same block
            # (bidirectional), so its noise rows would be attended at τ=0. The
            # cached path has no such tokens; this path refuses.
            if num_blocks is not None and b_end < T:
                c_end = self._chunk_span(self._chunk_of(b_end - 1))[1]
                if b_end != c_end:
                    raise ValueError(
                        f"kv_cache=False cannot stop inside a chunk: n_context_"
                        f"blocks + num_blocks = {b_end} is not a chunk boundary "
                        f"under frames_per_block={self.frames_per_block} (the "
                        f"chunk runs to frame {c_end - 1}); use kv_cache=True "
                        f"or num_blocks={c_end - H}"
                    )
            for c, f0, f1 in self._chunks_in(H, b_end):
                for part in self._sub_parts(c):
                    part_z = part != "a"
                    part_a = part != "z" and f0 > 0
                    dn_z = part_z and denoise_z
                    dn_a = part_a and denoise_a
                    if part == "joint":
                        n_euler = 0 if (det_z and not denoise_a) else num_steps
                    else:
                        n_euler = num_steps if (dn_z or dn_a) else 0
                    for k in range(n_euler):
                        tau_zk, tau_ak = taus_z[k], taus_a[k]
                        dz = taus_z[k] - taus_z[k + 1]
                        tau_z = torch.zeros(B, T, device=device, dtype=z.dtype)
                        if dn_z:
                            tau_z[:, f0:f1] = 1.0 if det_z else tau_zk
                        tau_a = torch.zeros(
                            B, n_steps, K, device=device, dtype=a.dtype
                        )
                        if part_a:
                            tau_a[:, f0 - 1 : f1 - 1] = tau_ak if denoise_a else own_tau_a
                        v_z, v_a = self.velocity(z, a, tau_z, tau_a, two_pass=False, lang_c=lang_c, text=text)
                        v_z, v_a = _guide(v_z), _guide(v_a)
                        if dn_z and not det_z:
                            z[:, f0:f1] = z[:, f0:f1] - dz * self._unclamp_v(v_z[:, f0:f1], tau_zk)
                        if dn_a:
                            a[:, f0 - 1 : f1 - 1] = a[:, f0 - 1 : f1 - 1] - da_k[k] * self._unclamp_v(
                                v_a[:, f0 - 1 : f1 - 1], tau_ak, self.prediction_type_a
                            )
                            _pin_masked(f0 - 1, f1 - 1, taus_a[k + 1])
                            if self._clean_state:  # state channels stay pinned
                                a[:, f0 - 1 : f1 - 1, :, ad:] = a_clean[:, f0 - 1 : f1 - 1, :, ad:]
                    if det_z and dn_z:
                        # Deterministic per-chunk commit (joint layout only):
                        # blank z @ τ=1 against the committed own-block action
                        # (τ_a = 0); z − v̂ = x̂ at τ=1.
                        tau_z = torch.zeros(B, T, device=device, dtype=z.dtype)
                        tau_z[:, f0:f1] = 1.0
                        tau_a = torch.zeros(B, n_steps, K, device=device, dtype=a.dtype)
                        tau_a[:, f0 - 1 : f1 - 1] = own_tau_a
                        v_z, _ = self.velocity(z, a, tau_z, tau_a, two_pass=False, lang_c=lang_c, text=text)
                        z[:, f0:f1] = z[:, f0:f1] - _guide(v_z)[:, f0:f1]
        else:
            # KV-cached AR path: prefill the clean context prefix (the chunks
            # entirely inside frames [0, H)), then for each chunk
            # (``_chunks_in``; the frame at C = 1) run num_steps Euler steps
            # with the cache, then commit the chunk's clean state at τ=0. Under
            # a decoupled block_layout the chunk is stepped one sub-block at a
            # time in layout order (``_sub_parts``), each committed before the
            # next starts; "joint" is the single (z, a) step.
            # A context prefix ending inside a chunk (H not on a boundary): the
            # straddling chunk's context tokens are not prefilled. They enter
            # the cache at their own part's turn, as clean (τ=0) members of
            # that sub-block, so the mask order is kept (under z_then_a the
            # chunk's z rows never see its clean context action a_{H-2}; under
            # a_then_z its action rows never see z_{H-1}). Only the frames >= H
            # of the sub-block are integrated; the whole sub-block is
            # committed. On a boundary (n_ctx = 0 below) this is the plain
            # prefill + generate loop.
            c_first = self._chunk_of(H)
            cs_first = self._chunk_span(c_first)[0]      # == H on a chunk boundary
            kv_cache_past = self._prefill_clean_blocks(
                z, a, text_kv, b_start=0, b_end=cs_first, lang_c=lang_c, text_valid=text_valid,
            )
            # History guidance: a second cache that never receives the observed
            # context prefix. Committed blocks are prefilled into it separately
            # (their uncond attention scope); copying cond K/V entries would
            # leak context through the deep layers.
            # guidance_mode: "history" keeps committed blocks in the uncond
            # scope, so the contrast is the observed context beyond the
            # rollout. "full" = textbook CFG: the uncond branch is a single
            # noise block with no past at all, so the contrast is the entire
            # conditioning signal, and no uncond cache is kept. "full" also
            # amplifies drift in the committed rollout, so tune w per mode.
            guided = guidance_scale is not None
            guided_full = guided and guidance_mode == "full"
            # incontext: the uncond scope keeps the instruction (text prefix
            # only, no visual blocks).
            kv_uncond: list | None = text_kv
            chunks = self._chunks_in(cs_first, b_end)
            for ci, (c, f0, f1) in enumerate(chunks):
                n_f = f1 - f0
                g0 = max(f0, H)          # first GENERATED frame of the chunk
                n_ctx = g0 - f0          # clean context frames inside it (0 on a boundary)
                parts = self._sub_parts(c)
                for pi, part in enumerate(parts):
                    part_z = part != "a"
                    part_a = part != "z" and f0 > 0
                    dn_z = part_z and denoise_z and g0 < f1
                    dn_a = part_a and denoise_a and g0 < f1
                    if part == "joint":
                        n_euler = 0 if (det_z and not denoise_a) else num_steps
                    else:
                        n_euler = num_steps if (dn_z or dn_a) else 0
                    for k in range(n_euler):
                        tau_zk, tau_ak = taus_z[k], taus_a[k]
                        dz = taus_z[k] - taus_z[k + 1]
                        tau_z_b = tau_a_b = None
                        if part_z:
                            tau_z_b = z.new_zeros(B, n_f)
                            tau_z_b[:, n_ctx:] = (1.0 if det_z else tau_zk) if denoise_z else 0.0
                        if part_a:
                            tau_a_b = a.new_zeros(B, n_f, K)
                            tau_a_b[:, n_ctx:] = tau_ak if denoise_a else own_tau_a
                        v_z_b, v_a_b, _ = self._velocity_step(
                            z, a, f0, tau_z_b, tau_a_b, kv_cache_past,
                            update_cache=False, lang_c=lang_c, text_valid=text_valid,
                            part=part, n_frames=n_f,
                        )
                        v_z_b, v_a_b = _guide(v_z_b), _guide(v_a_b)
                        if guided:
                            v_z_u, _, _ = self._velocity_step(
                                z, a, f0, tau_z_b, tau_a_b, kv_uncond,
                                update_cache=False, lang_c=lang_c, text_valid=text_valid,
                                part=part, n_frames=n_f,
                            )
                            # Linear in v ≡ linear in x̂ (v = (z − x̂)/τ), and
                            # _unclamp_v is a scalar multiply, so combining
                            # before it is exact.
                            v_z_b = v_z_u + guidance_scale * (v_z_b - v_z_u)
                        if dn_z and not det_z:
                            # Raw-lattice velocity ([B, n_f, N_raw, D] from the
                            # z head), not the transition token count N: the two
                            # coincide only at identity_downsample=1.
                            v_zg = v_z_b.reshape(B, n_f, *z.shape[2:])[:, n_ctx:]
                            z[:, g0:f1] = z[:, g0:f1] - dz * self._unclamp_v(v_zg, tau_zk)
                        if dn_a:
                            assert v_a_b is not None
                            v_ag = v_a_b.reshape(B, n_f, K, -1)[:, n_ctx:]
                            a[:, g0 - 1 : f1 - 1] = a[:, g0 - 1 : f1 - 1] - da_k[k] * self._unclamp_v(
                                v_ag, tau_ak, self.prediction_type_a
                            )
                            _pin_masked(g0 - 1, f1 - 1, taus_a[k + 1])
                            if self._clean_state:  # state channels stay pinned
                                a[:, g0 - 1 : f1 - 1, :, ad:] = a_clean[:, g0 - 1 : f1 - 1, :, ad:]
                    if det_z and dn_z:
                        # Deterministic per-chunk commit (joint layout only):
                        # one forward with blank z @ τ=1 against the committed
                        # own-block action (τ_a = 0); z − v̂ = x̂ exactly at
                        # τ=1. During the action loop above z stayed blank, the
                        # conditioning the R stream's action rows saw in
                        # training.
                        tau_z_d = z.new_zeros(B, n_f)
                        tau_z_d[:, n_ctx:] = 1.0
                        tau_a_d = a.new_zeros(B, n_f, K)
                        tau_a_d[:, n_ctx:] = own_tau_a
                        v_z_b, _, _ = self._velocity_step(
                            z, a, f0, tau_z_d, tau_a_d,
                            kv_cache_past, update_cache=False, lang_c=lang_c, text_valid=text_valid,
                            n_frames=n_f,
                        )
                        z[:, g0:f1] = z[:, g0:f1] - _guide(v_z_b).reshape(B, n_f, *z.shape[2:])[:, n_ctx:]

                    # Commit the sub-block at τ=0 (post-Euler clean state). On
                    # an early-stopped run the last sub-block of the last chunk
                    # skips its commit, which would only extend the cache for a
                    # chunk that won't run; an earlier sub-block of that chunk
                    # must still be committed (the next sub-block reads it).
                    # num_blocks=None keeps the full commit pattern
                    # (scripts/verify_kv_cache.py counts the calls).
                    last_part = pi == len(parts) - 1
                    last_chunk = ci == len(chunks) - 1
                    if num_blocks is None or not last_chunk or not last_part:
                        tau_z_b0 = z.new_zeros(B, n_f) if part_z else None
                        tau_a_b0 = a.new_zeros(B, n_f, K) if part_a else None
                        _, _, kv_cache_past = self._velocity_step(
                            z, a, f0, tau_z_b0, tau_a_b0, kv_cache_past,
                            update_cache=True, lang_c=lang_c, text_valid=text_valid,
                            part=part, n_frames=n_f,
                        )
                        if guided and not guided_full:
                            # history mode only: the guided commit, re-prefilled
                            # in the uncond scope. Full mode never extends
                            # kv_uncond.
                            _, _, kv_uncond = self._velocity_step(
                                z, a, f0, tau_z_b0, tau_a_b0, kv_uncond,
                                update_cache=True, lang_c=lang_c, text_valid=text_valid,
                                part=part, n_frames=n_f,
                            )

        if cfg:   # both halves hold the same state: return the caller's rows
            z, a, z_clean, a_clean = z[:B0], a[:B0], z_clean[:B0], a_clean[:B0]
        out = {
            "z_pred": z,
            "z_clean": z_clean,
            "a_pred": a,
            "a_clean": a_clean,
        }
        if self.state_dim > 0:
            ad = self.action_dim
            out.update(
                a_pred=a[..., :ad], a_clean=a_clean[..., :ad],
                s_pred=a[..., ad:], s_clean=a_clean[..., ad:],
            )
        return out
