"""DPCModel: language conditioning: the pooled AdaLN route, the in-context text
prefix and Wan cross-attention text (the text-prefixed block masks live in
``models/dpc_layout.py``).

Mixin half of :class:`models.dpc.DPCModel`.
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from models.mot import TextCond
from models.wan.text import WanText

logger = logging.getLogger("dpc.models.dpc")


class _DPCLangMixin:
    # ----- language conditioning ------------------------------------------ #

    def _lang_cond(
        self,
        lang_pooled: torch.Tensor | None,
        lang_valid: torch.Tensor | None,
        B: int,
        device: torch.device,
        *,
        strict: bool,
        lang_tokens: torch.Tensor | None = None,
        lang_mask: torch.Tensor | None = None,
        lang_proprio: torch.Tensor | None = None,
        lang_proprio_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, TextCond | None]:
        """``([B, t_emb_dim] language vector for the AdaLN sites, text input)``:
        ``(None, None)`` when ``lang_cond="none"``, text None under "adaln".
        Invalid rows (empty instruction), train-time dropout draws and, with
        ``strict=False``, a missing input all take the null condition
        (``lang_null`` vector; under incontext also the length-1
        ``lang_null_tok`` prefix), with one keep-draw per sample shared by the
        pooled and token paths. ``strict=True`` (training forward) raises on a
        missing input: ``forward(**batch)`` swallows unknown keys, so a loader
        that never emitted the embedding would otherwise train unconditioned
        without any error."""
        if self.lang_cond == "none":
            return None, None
        if self.lang_cond == "xattn":
            return None, self._lang_text_xattn(
                lang_tokens, lang_mask, lang_valid, B, device, strict=strict, lang_proprio=lang_proprio,
                lang_proprio_mask=lang_proprio_mask,
            )
        assert self.lang_proj is not None and self.lang_null is not None
        incontext = self.lang_cond == "incontext"
        if lang_pooled is None:
            if strict:
                raise ValueError(
                    f"lang_cond={self.lang_cond!r} but the batch has no `lang_pooled` "
                    "(set data.lang_encoder so data.lerobot_mixture emits it)"
                )
            c = self.lang_null.to(device)[None].expand(B, -1)
            keep = torch.zeros(B, dtype=torch.bool, device=device)
            text = self._lang_text(None, None, keep, c, B, device) if incontext else None
            return c, text
        if lang_pooled.shape != (B, self.lang_dim):
            raise ValueError(
                f"lang_pooled must be [{B}, {self.lang_dim}], got {tuple(lang_pooled.shape)}"
            )
        c = self.lang_proj(self.lang_norm(lang_pooled.to(device=device, dtype=torch.float32)))
        if lang_valid is None:
            keep = torch.ones(B, dtype=torch.bool, device=device)
        else:
            keep = lang_valid.to(device=device, dtype=torch.bool).reshape(B)
        if incontext:
            if lang_tokens is None or lang_mask is None:
                if strict:
                    raise ValueError(
                        "lang_cond='incontext' but the batch has no `lang_tokens` / "
                        "`lang_mask` (set data.lang_tokens = model.lang_max_tokens = "
                        f"{self.lang_max_tokens})"
                    )
                lang_tokens = lang_mask = None
                keep = torch.zeros_like(keep)
            else:
                Lt = self.lang_max_tokens
                if lang_tokens.shape != (B, Lt, self.lang_dim) or lang_mask.shape != (B, Lt):
                    raise ValueError(
                        f"lang_tokens must be [{B}, {Lt}, {self.lang_dim}] and lang_mask "
                        f"[{B}, {Lt}] (lang_max_tokens = data.lang_tokens), got "
                        f"{tuple(lang_tokens.shape)} / {tuple(lang_mask.shape)}"
                    )
                # A row without a single valid token is the null condition.
                keep = keep & lang_mask.to(device=device, dtype=torch.bool).any(dim=1)
        if self.training and self.lang_drop_prob > 0.0:
            keep = keep & (torch.rand(B, device=device) >= self.lang_drop_prob)
        c = torch.where(keep[:, None], c, self.lang_null.to(c.dtype)[None])
        text = self._lang_text(lang_tokens, lang_mask, keep, c, B, device) if incontext else None
        return c, text

    def _lang_text(
        self,
        lang_tokens: torch.Tensor | None,
        lang_mask: torch.Tensor | None,
        keep: torch.Tensor,
        c: torch.Tensor,
        B: int,
        device: torch.device,
    ) -> TextCond:
        """Text-tower input (lang_cond="incontext"): projected tokens
        [B, L, dim], the τ-free conditioning row ``timestep(0) + c`` and the
        valid mask; rows with ``keep=False`` get the null prefix (one learned
        token, rest padding). ``torch.where`` over the full tensors keeps
        every parameter on the autograd path each step (DDP).

        ``lang_text_padding="static"``: every slot the loader left invalid
        (and slots 1.. of the null prefix) is overwritten with the learned
        ``lang_pad_tok`` and the returned mask is all-True: the text tower
        and every z/a query attend all L slots, so the block mask can be the
        cached static prefix mask (``_static_text_block_mask``)."""
        assert self.lang_tok_in is not None and self.lang_null_tok is not None
        Lt, dim = self.lang_max_tokens, self.dim
        static = self.lang_text_padding == "static"
        if lang_tokens is None or lang_mask is None:
            x_l = torch.zeros(B, Lt, dim, device=device, dtype=torch.float32)
            m = torch.zeros(B, Lt, device=device, dtype=torch.bool)
        else:
            x_l = self.lang_tok_in(
                self.lang_tok_norm(lang_tokens.to(device=device, dtype=torch.float32))
            )
            m = lang_mask.to(device=device, dtype=torch.bool)
        if static:
            pad = self.lang_pad_tok.to(x_l.dtype)
            x_l = torch.where(m[:, :, None], x_l, pad[None, None, :])
            rest = pad[None].expand(Lt - 1, dim)
        else:
            rest = x_l.new_zeros(Lt - 1, dim)
        null_seq = torch.cat(
            [self.lang_null_tok.to(x_l.dtype)[None], rest], dim=0
        )[None].expand(B, Lt, dim)
        null_mask = torch.zeros(Lt, dtype=torch.bool, device=device)
        null_mask[0] = True
        x_l = torch.where(keep[:, None, None], x_l, null_seq)
        m = torch.where(keep[:, None], m, null_mask[None])
        if static:
            m = torch.ones(B, Lt, dtype=torch.bool, device=device)
        t_emb_l = self.timestep(torch.zeros(B, 1, device=device)) + c[:, None, :].to(
            self.timestep.mlp[0].weight.dtype
        )
        return TextCond(x_l=x_l, t_emb_l=t_emb_l, l_mask=m, pos_ids_l=self.pos_ids_lang)

    def _lang_text_xattn(
        self,
        lang_tokens: torch.Tensor | None,
        lang_mask: torch.Tensor | None,
        lang_valid: torch.Tensor | None,
        B: int,
        device: torch.device,
        *,
        strict: bool,
        lang_proprio: torch.Tensor | None = None,
        lang_proprio_mask: torch.Tensor | None = None,
    ) -> WanText:
        """Wan cross-attention text (lang_cond="xattn"): the raw cache tokens
        ``[B, L', lang_dim]`` (L' = wan_text_len ≥ L, zero-padded, as Wan's
        ``text_len``) and the key mask. The null condition (invalid row,
        ``lang_drop_prob`` draw, a missing input with strict=False) is all-zero
        tokens: Wan pads its context with zeros. Under
        ``lang_text_padding="static"`` every slot is attended (mask None,
        upstream Wan); under "masked" the padded / null slots are masked out
        of the cross-attention (OpenWAM's ``context_mask``), keeping slot 0
        so no softmax row is empty.

        ``lang_proprio_mask=true``: the proprio token also reads the loader's
        per-source live-dim mask ``lang_proprio_mask`` [B, lang_proprio_dim],
        ``lang_proprio(p · m) + lang_proprio_mask_in(m)``, so a dead dim
        (m = 0) and a live dim at 0 are different inputs. The mask is required
        whenever the token is built (forward and sample(), like
        ``lang_proprio`` itself): an all-ones default would tell the model that
        every dead dim is a live zero. Without the flag a passed mask is
        ignored (the mixture loader emits it next to ``lang_proprio``)."""
        L, Lw, D = self.lang_max_tokens, self.wan_text_len, self.lang_dim
        if lang_tokens is None or lang_mask is None:
            if strict:
                raise ValueError(
                    "lang_cond='xattn' but the batch has no `lang_tokens` / `lang_mask` "
                    f"(set data.lang_tokens = model.lang_max_tokens = {L} and data.lang_encoder)"
                )
            if not getattr(self, "_null_text_warned", False):
                self._null_text_warned = True
                logger.warning(
                    "[wan] sample() called without lang_tokens on a lang_cond='xattn' "
                    "model: running on the NULL (all-zero) instruction"
                )
            tokens = torch.zeros(B, L, D, device=device, dtype=torch.float32)
            m = torch.zeros(B, L, device=device, dtype=torch.bool)
            keep = torch.zeros(B, device=device, dtype=torch.bool)
        else:
            if lang_tokens.shape != (B, L, D) or lang_mask.shape != (B, L):
                raise ValueError(
                    f"lang_tokens must be [{B}, {L}, {D}] and lang_mask [{B}, {L}] "
                    f"(lang_max_tokens = data.lang_tokens), got {tuple(lang_tokens.shape)} / "
                    f"{tuple(lang_mask.shape)}"
                )
            tokens = lang_tokens.to(device=device, dtype=torch.float32)
            m = lang_mask.to(device=device, dtype=torch.bool)
            keep = m.any(dim=1)
            if lang_valid is not None:
                keep = keep & lang_valid.to(device=device, dtype=torch.bool).reshape(B)
        if self.training and self.lang_drop_prob > 0.0:
            keep = keep & (torch.rand(B, device=device) >= self.lang_drop_prob)
        # Zero every slot the loader left invalid and every dropped row
        # (padded content never reaches the model); torch.where over the full
        # tensor keeps the graph the same whether or not a row is dropped.
        tokens = torch.where((keep[:, None] & m)[:, :, None], tokens, torch.zeros_like(tokens))
        if Lw > L:
            tokens = F.pad(tokens, (0, 0, 0, Lw - L))
            m = F.pad(m, (0, Lw - L), value=False)
        if self.lang_text_padding != "static":
            m = torch.where(keep[:, None], m, torch.zeros_like(m))
            m[:, 0] = m[:, 0] | ~keep  # null rows attend slot 0 (a zero token)
        if self.lang_proprio is not None:
            # OpenWAM ``_append_proprio_context_token``: one extra token after
            # the (padded) text, always attended, independent of ``keep``.
            if lang_proprio is None:
                raise ValueError(
                    f"lang_proprio_dim={self.lang_proprio_dim} but no `lang_proprio` [B, {self.lang_proprio_dim}] "
                    "was passed (the proprio token is part of the trained text context)"
                )
            if tuple(lang_proprio.shape) != (B, self.lang_proprio_dim):
                raise ValueError(f"lang_proprio must be [{B}, {self.lang_proprio_dim}], got {tuple(lang_proprio.shape)}")
            if self.lang_proprio_mask_in is None:
                with torch.autocast(device_type=device.type, enabled=False):
                    ptok = self.lang_proprio(lang_proprio.to(device=device, dtype=self.lang_proprio.weight.dtype))
            else:
                if lang_proprio_mask is None:
                    raise ValueError(
                        f"lang_proprio_mask=true but no `lang_proprio_mask` [B, {self.lang_proprio_dim}] was "
                        "passed (data.proprio_token=u80 emits it; the mask is part of the trained proprio token)"
                    )
                if tuple(lang_proprio_mask.shape) != (B, self.lang_proprio_dim):
                    raise ValueError(
                        f"lang_proprio_mask must be [{B}, {self.lang_proprio_dim}], got {tuple(lang_proprio_mask.shape)}"
                    )
                pm = lang_proprio_mask.to(device=device, dtype=torch.bool)
                wdt = self.lang_proprio.weight.dtype
                with torch.autocast(device_type=device.type, enabled=False):
                    # A dead dim's value never reaches the token (the loader
                    # writes 0 there already); the mask channel says it is dead.
                    p = torch.where(pm, lang_proprio.to(device=device, dtype=wdt), 0.0)
                    ptok = self.lang_proprio(p) + self.lang_proprio_mask_in(pm.to(wdt))
            tokens = torch.cat([tokens, ptok.to(tokens.dtype)[:, None]], dim=1)
            m = torch.cat([m, torch.ones(B, 1, device=device, dtype=torch.bool)], dim=1)
        elif lang_proprio is not None:
            raise ValueError("`lang_proprio` given but the model has lang_proprio_dim=0")
        if self.lang_text_padding == "static":
            return WanText(tokens=tokens, mask=None)
        return WanText(tokens=tokens, mask=m)

    @staticmethod
    def _self_attn_text_mask(text) -> torch.Tensor | None:
        """The text validity mask the self-attention BlockMask builders take
        (incontext's key-axis prefix); None for the Wan cross-attention text
        (not on the self-attention key axis) and when there is no text."""
        if text is None or isinstance(text, WanText):
            return None
        return text.l_mask

    @staticmethod
    def _text_for(text, dtype: torch.dtype):
        """Cast the text-tower activations to the residual stream dtype (the
        τ embedding gets the same cast at every call site)."""
        if text is None:
            return None
        if isinstance(text, WanText):
            return text._replace(tokens=text.tokens.to(dtype))
        return text._replace(x_l=text.x_l.to(dtype), t_emb_l=text.t_emb_l.to(dtype))
