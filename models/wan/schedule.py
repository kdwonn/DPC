# Port of OpenWAM (https://github.com/OpenWAM-Official/OpenWAM, Apache-2.0, commit d8dd33d),
# openwam/deploy/denoise_schedule.py. Modified: returns plain Euler grids in DPC's convention. See NOTICE.md.
"""OpenWAM's joint denoising schedules as τ grids for ``DPCModel.sample``.

Port of ``openwam/deploy/denoise_schedule.py`` (``schedule_sync``,
``schedule_variance_shift``, ``_alpha_shift``). Both return per-modality
Euler grids in dpc's convention: ``num_steps + 1`` floats from τ = 1 down
to the τ = 0 commit, each step integrating ``taus[k] − taus[k+1]``.

* ``sync_grid(num_steps, shift)`` — Wan's shifted grid
  ``σ ← s·σ / (1 + (s−1)σ)`` over ``linspace(1, 0, n+1)[:-1]`` (identical to
  dpc's ``tau_grid="shifted_uniform"``; ``shift=1`` is the uniform grid).
* ``async_grids(num_steps, lead, alpha, offset, shift_z, shift_a)`` —
  Latent-Forcing lead/lag: the lead stream takes cleanness ``f_α(u) ≥ u``,
  the lag stream ``u`` delayed by ``offset``; each stream then rides its own
  shifted grid. ``alpha=1, offset=0`` reproduces ``sync`` bit-for-bit.
"""
from __future__ import annotations

import torch


def alpha_shift(u, shift: float):
    """``f_s(u) = s·u / (1 + (s−1)·u)`` — SD3 / Wan timestep shift."""
    return shift * u / (1.0 + (shift - 1.0) * u)


def sync_grid(num_steps: int, shift: float = 1.0) -> list[float]:
    s = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float32)[:-1]
    return [float(v) for v in alpha_shift(s, float(shift))] + [0.0]


def async_grids(
    num_steps: int,
    lead: str = "z",
    alpha: float = 1.0,
    offset: float = 0.0,
    shift_z: float = 1.0,
    shift_a: float = 1.0,
) -> tuple[list[float], list[float]]:
    if lead not in ("z", "a"):
        raise ValueError(f"lead must be 'z' or 'a', got {lead!r}")
    if alpha < 1.0:
        raise ValueError(f"alpha must be >= 1, got {alpha}")
    if not 0.0 <= offset < 1.0:
        raise ValueError(f"offset must satisfy 0 <= offset < 1, got {offset}")
    s = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float32)[:-1]
    lead_sigma = alpha_shift(s, 1.0 / float(alpha))
    lag_sigma = torch.clamp(s / (1.0 - offset), max=1.0) if offset > 0.0 else s
    z_sigma, a_sigma = (lead_sigma, lag_sigma) if lead == "z" else (lag_sigma, lead_sigma)
    taus_z = [float(v) for v in alpha_shift(z_sigma, float(shift_z))] + [0.0]
    taus_a = [float(v) for v in alpha_shift(a_sigma, float(shift_a))] + [0.0]
    return taus_z, taus_a
