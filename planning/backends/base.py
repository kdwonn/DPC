"""World-model backend contract used by the CEM planner."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch


class WorldModelBackend(ABC):
    """Rolls candidate action sequences forward through a world model and scores them.

    `deltas` is EXACTLY NWM's CEM `deltas` tensor (see
    `planning/cem.py:CEMPlanner`, ported from CompACT `planning_eval.py`'s
    `generate_actions`): per-candidate xy deltas are constant over the 8
    planning steps and are in the min-max-normalized `[-1, 1]` space of
    `action_stats` (`min=[-2.5,-4] max=[5,4]`, waypoint units before
    normalization); `dyaw` is in radians, un-normalized, and is
    `diff(atan2(dy, dx))` over the fixed-initial-frame candidate positions
    (so `dyaw[0]` is the heading implied by the first step and `dyaw[1:]` are
    0 before the CEM's `+ mu[:, 2] * pi` yaw-bias term is applied). Backends
    receive this tensor as-is: the dpc backend un-normalizes xy, converts to
    body frame via `planning.cem.nwm_candidates_to_body_frame`, and divides
    by `action_scales` before its own `sample()` call. A backend owns its own
    device placement, dtype/autocast policy, and any batch chunking it needs
    internally.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for logging/output filenames, e.g. "dpc"."""

    @abstractmethod
    def encode_goal(self, goal: torch.Tensor) -> Any:
        """Precompute whatever the backend needs from the goal frame(s) once per rollout.

        Args:
            goal: uint8 `[B, 1, 3, H, W]` (or `[B, 3, H, W]`), RGB, `0..255`.

        Returns:
            Backend-defined encoding passed through unchanged to `rollout_cost`
            as `goal_enc` (e.g. an encoded latent, a reconstructed image, or a
            tuple of both).
        """

    @abstractmethod
    def rollout_cost(
        self,
        obs: torch.Tensor,
        ctx_action: torch.Tensor | None,
        deltas: torch.Tensor,
        goal_enc: Any,
    ) -> torch.Tensor:
        """Roll out `deltas` candidates from `obs` and score each against `goal_enc`.

        Args:
            obs: uint8 `[B, 4, 3, H, W]`, RGB, `0..255` — the fixed context frames.
            ctx_action: body-frame per-step actions between the context frames,
                `[B, 3, 3]` scaled by `action_scales`, or `None` for backends
                that only condition on the observed frames.
            deltas: `[B, N, 8, 3]` candidate action sequences, see the class
                docstring for the parameterization. `N` = candidates x repeats
                (`CEMPlanner`'s `num_samples` or `topk * num_repeat_eval`).
            goal_enc: whatever `encode_goal` returned for this rollout's goal.

        Returns:
            float32 `[B, N]` cost per candidate, lower is better, on CPU.
        """

    def close(self) -> None:  # noqa: B027 (intentional concrete no-op default)
        """Release backend resources (GPU memory, background workers). No-op by default."""
