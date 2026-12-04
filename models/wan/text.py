"""Text-conditioning container for the Wan transition (``lang_cond="xattn"``).

``tokens`` are the RAW cache states ``[B, L, text_dim]`` (fp16 from the
loader, cast to the compute dtype by ``DPCModel._text_for``); the
transition's own ``text_embedding`` / ``action.text_embedding`` project them
(Wan's convention — nothing text-related lives on DPCModel). ``mask`` is
``None`` under ``lang_text_padding="static"`` (attend all L slots; the null
condition and padding are ZERO tokens, Wan's ``text_len`` padding) and the
``[B, L]`` bool validity mask under ``"masked"`` (OpenWAM's ``context_mask``,
True = attend; every row keeps at least one True).
"""
from __future__ import annotations

from typing import NamedTuple

import torch


class WanText(NamedTuple):
    tokens: torch.Tensor
    mask: torch.Tensor | None
