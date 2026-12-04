"""``image_size`` in ``data`` and ``model.encoder``: an int or ``[H, W]``.

An int is shortest side + center crop. ``[H, W]`` is an exact resize of the whole stored frame, never a
crop: the loader resizes (``data.lerobot_mixture.resize_exact``) and the encoder only normalizes, raising on any other
input shape. There is no separate fit key. The two config keys have no interpolation between them, and a data int with
a list encoder would pass every shape check while training on the old crop, so ``check_image_fit`` refuses it before
anything is built. Stdlib only: serving and the tests import this without the loader's dependencies.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Any


def exact_hw(image_size: Any) -> tuple[int, int] | None:
    """``(H, W)`` as Python ints for a 2-sequence (list, tuple, OmegaConf ListConfig), else None (a scalar, read by the
    int path where it always was; None for an unset key). A sequence of another length or of non-ints raises."""
    if isinstance(image_size, (str, bytes)) or not isinstance(image_size, Sequence):
        return None
    if len(image_size) != 2:
        raise ValueError(f"image_size must be an int or [H, W], got {list(image_size)!r}")
    if any(isinstance(v, bool) for v in image_size):
        raise ValueError(f"image_size [H, W] must hold two ints, got {list(image_size)!r}")
    try:
        h, w = (operator.index(v) for v in image_size)
    except TypeError as e:
        raise ValueError(f"image_size [H, W] must hold two ints, got {list(image_size)!r}") from e
    if h <= 0 or w <= 0:
        raise ValueError(f"image_size [H, W] must be positive, got {[h, w]}")
    return h, w


def check_image_fit(data_size: Any, encoder_size: Any) -> tuple[int, int] | None:
    """Refuse ``data.image_size`` and ``model.encoder.image_size`` that disagree when at least one is a list. Returns
    the common ``(H, W)``, or None when neither is a list (two ints are independent)."""
    data_hw, encoder_hw = exact_hw(data_size), exact_hw(encoder_size)
    if data_hw is None and encoder_hw is None:
        return None
    if data_hw != encoder_hw:
        raise ValueError(f"data.image_size {_show(data_size)} and model.encoder.image_size {_show(encoder_size)} must "
                         "be the same [H, W]: a list means an exact resize in the loader and normalization only in the "
                         "encoder, and a mix would crop in one place and not in the other")
    return data_hw


def patch_grid_hw(encoder: Any) -> tuple[int, int]:
    """Per-camera token grid ``(H, W)`` of an encoder, as Python ints: its ``patch_grid`` (``DPCEncoder``'s), else
    ``(patches_per_side, patches_per_side)`` for an encoder or a stub that carries only that, else ``(0, 0)`` (no
    spatial grid: a qformer, or no encoder at all). The one reader for code that handles a rectangle; everything else
    keeps reading ``patches_per_side``, which raises RuntimeError on a rectangle."""
    grid = getattr(encoder, "patch_grid", None)
    if grid is not None:
        return int(grid[0]), int(grid[1])
    side = int(getattr(encoder, "patches_per_side", 0) or 0)
    return side, side


def _show(image_size: Any) -> str:
    hw = exact_hw(image_size)
    return repr(image_size) if hw is None else repr(list(hw))
