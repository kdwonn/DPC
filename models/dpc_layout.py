"""DPCModel: sequence layout, block ids and the flex-attention block masks.

Mixin half of :class:`models.dpc.DPCModel`. Owns the interleaved (z, a)
layout (``_build_layout``), every ``create_block_mask`` call (the text-prefix
masks and the builders for the single-pass layout, fused and replica), the
block- and chunk-index helpers behind ``block_layout`` / ``frames_per_block``
and the sampler-side sub-block rules.

The mixins declare no attributes of their own: every attribute they read or
lazily cache (mask caches, warn-once flags) is created in ``DPCModel.__init__``
or read through ``getattr`` with a default.
"""
from __future__ import annotations

import torch
from torch.nn.attention.flex_attention import create_block_mask

from models.block_layout import block_of, chunk_of


class _DPCLayoutMixin:
    # ----- layout helpers -------------------------------------------------- #

    def _build_layout(self):
        T, N, K, S = (
            self.num_frames,
            self.num_z_per_frame,
            self.action_chunk_size,
            self.seq_len,
        )
        block_ids = torch.zeros(S, dtype=torch.int32)
        # pos_ids[s] = (frame_idx, intra_frame_slot) for 2D axial RoPE.
        # z slots use 0..N-1; action slots use N..N+K-1.
        pos_ids = torch.zeros(S, 2, dtype=torch.long)
        z_idx: list[int] = []
        a_idx: list[int] = []
        offset = 0
        for t in range(T):
            size = N if t == 0 else N + K
            # Block ids follow ``block_layout`` (``_block_of``); the physical
            # order below is the same for every layout.
            block_ids[offset : offset + N] = self._block_of("z", t)
            if t > 0:
                block_ids[offset + N : offset + size] = self._block_of("a", t)
            for i in range(N):
                pos_ids[offset + i, 0] = t
                pos_ids[offset + i, 1] = i
                z_idx.append(offset + i)
            if t > 0:
                for k in range(K):
                    pos_ids[offset + N + k, 0] = t
                    pos_ids[offset + N + k, 1] = N + k
                    a_idx.append(offset + N + k)
            offset += size
        z_mask = torch.zeros(S, dtype=torch.bool)
        a_mask = torch.zeros(S, dtype=torch.bool)
        z_mask[z_idx] = True
        a_mask[a_idx] = True
        return (
            torch.tensor(z_idx, dtype=torch.long),
            torch.tensor(a_idx, dtype=torch.long),
            block_ids,
            z_mask,
            a_mask,
            pos_ids,
        )

    # ----- block masks (text prefix + per-impl builders) ---------------- #

    def lattice_line(self) -> str | None:
        """The startup line for a Wan latent: per-camera grid x cameras, the transition's z lattice, tokens per frame,
        sequence length and the effective row strides, read off the built modules. train.py logs it and DPCPolicy
        prints it. No tensor carries the grid or the stride, so a checkpoint loads under a config that lost them: the
        two logs' lines must match. None off the Wan latent."""
        spec = self.latent_spec
        if spec is None:
            return None
        t = self.transition
        stride = t.cam_row_stride if t.cam_row_stride is not None else t.rows // spec.n_cams
        head = getattr(self.z_head, "cam_row_stride", "none")
        return (f"[lattice] grid ({spec.grid[0]},{spec.grid[1]}) x{spec.n_cams}, z lattice ({t.rows},{t.cols}), "
                f"N={self.num_z_per_frame}, S={self.seq_len}, row stride {stride} / head {head}")

    @staticmethod
    def _text_block_mask(
        l_mask: torch.Tensor, main_mod, *, q_len: int, kv_main: int, device: torch.device,
    ):
        """Per-batch BlockMask for a key axis that starts with the L text
        tokens (lang_cond="incontext"): text keys are attended iff valid for
        that sample (``l_mask`` [B, L]); the remaining ``kv_main`` keys
        follow the block-structure ``main_mod(b, h, q, kv_main_idx)``. Built
        once per forward and shared across layers (B-indexed, so it cannot
        be cached by device)."""
        L = int(l_mask.shape[1])

        def mask_mod(b, h, q, kv):
            is_text = kv < L
            text_ok = l_mask[b, torch.clamp(kv, max=L - 1)]
            main_ok = main_mod(b, h, q, torch.clamp(kv - L, min=0))
            return (is_text & text_ok) | ((~is_text) & main_ok)

        # Same FA4 tile constraint as the static masks (Q tile mult. of 256,
        # KV tile 128).
        return create_block_mask(
            mask_mod, B=int(l_mask.shape[0]), H=None, Q_LEN=q_len, KV_LEN=L + kv_main,
            # _compile=True can emit a deprecation warning, which is a dynamo
            # graph break inside the compiled training step. Eager callers
            # keep the compiled build, which is much faster per build.
            device=device, BLOCK_SIZE=(256, 128),
            _compile=not torch.compiler.is_compiling(),
        )

    def _static_text_block_mask(
        self, key: tuple, main_mod, *, q_len: int, kv_main: int, device: torch.device,
    ):
        """lang_text_padding="static": BlockMask for a key axis that starts
        with the L text tokens, all of them attendable by every query
        (``kv < L``, a constant interval without a captured per-batch tensor),
        followed by the ``kv_main`` block-structured keys. B=None and cached
        per ``key`` like the text-free masks. Same result as the "masked" mask
        when every slot is valid."""
        if key not in self._static_text_mask_cache:
            L = self.lang_max_tokens

            def mask_mod(b, h, q, kv):
                is_text = kv < L
                main_ok = main_mod(b, h, q, torch.clamp(kv - L, min=0))
                return is_text | ((~is_text) & main_ok)

            self._static_text_mask_cache[key] = create_block_mask(
                mask_mod, B=None, H=None, Q_LEN=q_len, KV_LEN=L + kv_main,
                device=device, BLOCK_SIZE=(256, 128),
            )
        return self._static_text_mask_cache[key]

    def _text_mask(self, key: tuple, l_mask: torch.Tensor, main_mod, *, q_len: int,
                   kv_main: int, device: torch.device):
        """Dispatch on ``lang_text_padding``: the per-batch exact mask or the
        cached static prefix mask (``l_mask`` is all-True there by
        construction: ``_lang_text`` fills the padding with ``lang_pad_tok``)."""
        if self.lang_text_padding == "static":
            return self._static_text_block_mask(
                key, main_mod, q_len=q_len, kv_main=kv_main, device=device
            )
        return self._text_block_mask(l_mask, main_mod, q_len=q_len, kv_main=kv_main, device=device)

    def _get_block_mask(self, device: torch.device, l_mask: torch.Tensor | None = None):
        block_ids = self.block_ids.to(device)
        S = self.seq_len

        def mask_mod(b, h, q, kv):
            return block_ids[q] >= block_ids[kv]

        if l_mask is not None:
            # Text prefix on the key axis: S × (L + S) (per batch under "masked").
            return self._text_mask(("single", device), l_mask, mask_mod,
                                   q_len=S, kv_main=S, device=device)
        if device not in self._block_mask_cache:
            # BLOCK_SIZE=(Q_tile, KV_tile): FA4's kernel requires Q tile =
            # multiple of 256 and KV tile = 128; the default (128, 128) would
            # crash. The mask values themselves are unchanged.
            self._block_mask_cache[device] = create_block_mask(
                mask_mod, B=None, H=None, Q_LEN=S, KV_LEN=S, device=device,
                BLOCK_SIZE=(256, 128),
            )
        return self._block_mask_cache[device]

    def _get_fused_block_mask(self, device: torch.device, l_mask: torch.Tensor | None = None):
        """Asymmetric block mask for the fused [G || F] single-pass forward.

        Queries span the full sequence (S' = seq_len + T*N); keys/values span
        only G (length seq_len). A query attends key ``kv`` iff ``block(q) >=
        block(kv)``. This yields G→G and F→G block-causal; F never appears on the
        key axis (so nothing attends into it and no K/V are spent on it). This is
        the kv_cache two-pass routing realized in one pass — G reproduces the
        prefill stream, F the detached-z decode stream. Every query keeps a
        non-empty key set (a G token attends to itself; an F token attends to its
        own-frame z_grad), so no softmax row is empty.
        """
        block_ids = self.block_ids_fused.to(device)  # [:S] == block_ids
        S = self.seq_len
        S_full = int(self.block_ids_fused.shape[0])

        def mask_mod(b, h, q, kv):
            return block_ids[q] >= block_ids[kv]

        if l_mask is not None:
            return self._text_mask(("fused", device), l_mask, mask_mod,
                                   q_len=S_full, kv_main=S, device=device)
        if device not in self._fused_block_mask_cache:
            # Same FA4 tile constraint as _get_block_mask (Q tile mult. of 256,
            # KV tile 128); lengths are padded internally.
            self._fused_block_mask_cache[device] = create_block_mask(
                mask_mod, B=None, H=None, Q_LEN=S_full, KV_LEN=S,
                device=device, BLOCK_SIZE=(256, 128),
            )
        return self._fused_block_mask_cache[device]

    def _get_replica_block_mask(
        self, device: torch.device, drop_h: int = 0, l_mask: torch.Tensor | None = None,
    ):
        """Block mask for the replica two-pass [G || R] forward.

        Q_LEN = KV_LEN = 2S. Three legs:
          - G→G block-causal (bq ≥ bkv): nothing in G attends into R.
          - R→G strictly earlier blocks (bq > bkv): the grad-carrying
            conditioning path. R block i never sees G's block i, so it cannot
            copy its own clean answer and no own-frame key can carry encoder
            gradient into loss_z(frame i).
          - R→R own block only (bq == bkv): self-attention within the replica
            block.
        No empty softmax rows: every G row attends its own block; R block 0
        attends its own N replica tokens.

        ``drop_h`` (context dropout): hide G blocks < drop_h from every query
        of blocks >= drop_h, in both streams. The G-side term is needed:
        masking only R→G would leak prefix content into R through G's deep
        layers (G block j >= h attends the prefix at layer l−1, R attends G
        block j). The term never touches R keys (they are reachable only via
        bq == bkv, which cannot straddle h). Blocks >= h thereby compute a
        shorter sequence (exact under relative RoPE); blocks < h keep their
        normal short-prefix rows. drop_h=0 hides nothing. One static BlockMask
        per (device, drop_h), never rebuilt.
        """
        key = (device, int(drop_h))
        block_ids2 = self.block_ids_replica.to(device)
        S = self.seq_len
        S2 = int(block_ids2.shape[0])
        dh = self._drop_block_threshold(int(drop_h))

        def mask_mod(b, h, q, kv):
            q_r = q >= S
            kv_r = kv >= S
            bq = block_ids2[q]
            bkv = block_ids2[kv]
            g_to_g = (~q_r) & (~kv_r) & (bq >= bkv)
            r_to_g = q_r & (~kv_r) & (bq > bkv)
            r_to_r = q_r & kv_r & (bq == bkv)
            dropped = (bkv < dh) & (bq >= dh)
            return (g_to_g | r_to_g | r_to_r) & ~dropped

        if l_mask is not None:
            # Text prefix: 2S × (L + 2S); context dropout never hides text.
            return self._text_mask(("replica", device, int(drop_h)), l_mask, mask_mod,
                                   q_len=S2, kv_main=S2, device=device)
        if key not in self._replica_block_mask_cache:
            # Same FA4 tile constraint as _get_block_mask (Q tile mult. of 256,
            # KV tile 128).
            self._replica_block_mask_cache[key] = create_block_mask(
                mask_mod, B=None, H=None, Q_LEN=S2, KV_LEN=S2,
                device=device, BLOCK_SIZE=(256, 128),
            )
        return self._replica_block_mask_cache[key]

    def _interleave_tokens(
        self, z_tok: torch.Tensor, a_tok: torch.Tensor
    ) -> torch.Tensor:
        """Build the [B, S, dim] sequence from z [B,T,N,d] and a [B,T-1,K,d]."""
        T = z_tok.shape[1]
        parts: list[torch.Tensor] = [z_tok[:, 0]]  # block 0
        for t in range(1, T):
            parts.append(torch.cat([z_tok[:, t], a_tok[:, t - 1]], dim=1))
        return torch.cat(parts, dim=1)

    def _block_offset(self, b: int) -> int:
        """Start index of block ``b`` in the interleaved [B, S, ...] sequence."""
        if b == 0:
            return 0
        return self.num_z_per_frame * b + self.action_chunk_size * (b - 1)

    def _block_size(self, b: int) -> int:
        """Number of tokens in block ``b`` — N for block 0, N+K otherwise."""
        if b == 0:
            return self.num_z_per_frame
        return self.num_z_per_frame + self.action_chunk_size

    # ----- block layout (a/z decoupling, chunked blocks) ------------------ #

    def _chunk_of(self, t: int) -> int:
        """Chunk index of frame ``t`` (and of chunk a_{t-1}): 0 for z_0, else
        ``(t-1)//C + 1`` with C = ``frames_per_block``. C = 1 → the frame.
        The rule lives in ``models.block_layout``."""
        return chunk_of(t, self.frames_per_block)

    def _chunk_span(self, c: int) -> tuple[int, int]:
        """Frame range ``[start, end)`` of chunk ``c``: (0, 1) for chunk 0,
        else frames 1+(c-1)C .. cC clipped to T (a partial last chunk when
        (T-1) % C != 0)."""
        if c == 0:
            return 0, 1
        start = 1 + (c - 1) * self.frames_per_block
        return start, min(start + self.frames_per_block, self.num_frames)

    @property
    def num_chunks(self) -> int:
        """Number of chunks (= blocks under joint) covering frames [0, T)."""
        return self._chunk_of(self.num_frames - 1) + 1

    def _chunks_in(self, f_start: int, f_end: int) -> list[tuple[int, int, int]]:
        """``(chunk, first_frame, end_frame)`` for every chunk intersecting the
        frame range ``[f_start, f_end)``, clipped to it, in order. A range
        edge inside a chunk yields a partial chunk (the sampler's context
        prefix H or ``num_blocks`` need not sit on a chunk boundary)."""
        out: list[tuple[int, int, int]] = []
        if f_start >= f_end:
            return out
        for c in range(self._chunk_of(f_start), self._chunk_of(f_end - 1) + 1):
            cs, ce = self._chunk_span(c)
            out.append((c, max(cs, f_start), min(ce, f_end)))
        return out

    def _block_of(self, kind: str, t: int) -> int:
        """Block id of frame ``t``'s z tokens (``kind="z"``) or of chunk
        a_{t-1} (``kind="a"``, t >= 1) under ``block_layout``, on the frame's
        chunk c = ``_chunk_of(t)`` (c = t at C = 1): joint → c; z_then_a →
        z: 2c-1, a: 2c; a_then_z → a: 2c-1, z: 2c. z_0 is block 0 in every
        layout. The rule lives in ``models.block_layout.block_of``."""
        return block_of(self.block_layout, kind, t, self.frames_per_block)

    def _sub_parts(self, c: int) -> tuple[str, ...]:
        """The sampler's sub-blocks of chunk ``c`` in denoise/commit order.
        ``("joint",)`` is the single (z, a) step over the chunk's frames
        (chunk 0 is z-only either way); the decoupled layouts step the
        chunk's z frames and its action chunks separately."""
        if c == 0 or self.block_layout == "joint":
            return ("joint",)
        return ("z", "a") if self.block_layout == "z_then_a" else ("a", "z")

    def _drop_block_threshold(self, h: int) -> int:
        """Context dropout (``drop_h`` is a frame count, a chunk boundary):
        the block id below which G blocks are hidden from blocks >= it. With
        c = ``_chunk_of(h)``: joint → c; decoupled → 2c-1, which hides frames
        < h and a_{<=h-2} and keeps a_{h-1}."""
        if h <= 0:
            return h
        c = self._chunk_of(h)
        if self.block_layout == "joint":
            return c
        return 2 * c - 1

    def _step_local_idx(
        self, n_z: int, n_a: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sub-block-local (z_idx, a_idx) for ``forward_step``: the stepped
        tokens are z-first (``n_z``) then a (``n_a``). Cached per shape."""
        key = (int(n_z), int(n_a), device)
        hit = self._step_idx_cache.get(key)
        if hit is None:
            hit = (
                torch.arange(n_z, dtype=torch.long, device=device),
                torch.arange(n_z, n_z + n_a, dtype=torch.long, device=device),
            )
            self._step_idx_cache[key] = hit
        return hit

    def _check_latent_frames(self, z_clean: torch.Tensor, T_raw: int) -> None:
        """The encoder must emit exactly ``num_frames`` latent frames. With
        ``encoder.temporal_pool`` the loader window is longer than the latent
        window, so a count mismatch is refused here with the rule spelled out."""
        T_lat = int(z_clean.shape[1])
        if T_lat != self.num_frames:
            g = int(getattr(self.encoder, "temporal_group", 1) or 1)
            raise ValueError(
                f"encoder emitted {T_lat} latent frames from {T_raw} raw frames but model.num_frames="
                f"{self.num_frames}; the loader window must satisfy T_raw = 1 + temporal_group·(num_frames − 1) "
                f"(encoder temporal_pool={getattr(self.encoder, 'temporal_pool', 'none')!r}, temporal_group={g}) "
                f"— check data.modality_configs.video.delta_indices against model.num_frames"
            )
