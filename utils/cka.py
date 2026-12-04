"""Linear CKA drift monitor.

Used by the Trainer's ``cka_monitor`` option: CKA between the training
backbone's features and the pretrained features on a fixed probe batch.
It is 1.0 while the backbone is frozen; a low CKA means the features moved
far from the pretrained ones.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Linear CKA between two feature matrices [n, d] (same rows)."""
    x = x.float()
    y = y.float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    hsic = (y.T @ x).pow(2).sum()
    denom = (
        (x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()
    ).clamp_min(1e-12)
    return hsic / denom
