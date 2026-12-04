"""Block-id rule of the interleaved (z, a) sequence, used by ``DPCModel``
(``_chunk_of`` / ``_block_of``). Pure Python, no torch.

Physical order is z_0 | z_1 a_0 | z_2 a_1 | …; frame t >= 1 and its action
chunk a_{t-1} belong to chunk c = (t-1)//C + 1 with C = ``frames_per_block``;
z_0 is chunk 0. ``block_layout`` then sets the block id on the chunk:
joint -> c; z_then_a -> z: 2c-1, a: 2c; a_then_z -> a: 2c-1, z: 2c.
z_0 is block 0 in every layout; C = 1 is the per-frame layout.
"""
from __future__ import annotations

LAYOUTS = ("joint", "z_then_a", "a_then_z")


def chunk_of(t: int, frames_per_block: int = 1) -> int:
    """Chunk index of frame ``t`` (and of chunk a_{t-1}): 0 for z_0, else
    ``(t-1)//C + 1``. C = 1 -> the frame itself."""
    if t == 0:
        return 0
    return (t - 1) // frames_per_block + 1


def block_of(layout: str, kind: str, t: int, frames_per_block: int = 1) -> int:
    """Block id of frame ``t``'s z tokens (``kind="z"``) or of chunk a_{t-1}
    (``kind="a"``, t >= 1) under ``layout`` on the frame's chunk."""
    if layout not in LAYOUTS:
        raise ValueError(f"block_layout must be one of {LAYOUTS}, got {layout!r}")
    if kind not in ("z", "a"):
        raise ValueError(f"kind must be 'z' or 'a', got {kind!r}")
    c = chunk_of(t, frames_per_block)
    if c == 0 or layout == "joint":
        return c
    if layout == "z_then_a":
        return 2 * c - 1 if kind == "z" else 2 * c
    return 2 * c if kind == "z" else 2 * c - 1  # a_then_z
