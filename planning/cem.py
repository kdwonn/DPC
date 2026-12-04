# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Ported from NWM (https://github.com/facebookresearch/nwm, CC BY-NC 4.0), through the CompACT code that builds on it.
# Modified: split into a planner class and a world-model backend contract; body-frame action conversion, `sigma_floor`
# and the soft elite rule added. See NOTICE.md.
"""NWM CEM planner: the control flow of `planning_eval.py` (`init_mu_sigma`,
`generate_actions`) and the `misc.py` primitives (`normalize_data`,
`unnormalize_data`, `calculate_delta_yaw`, `get_action_torch`). File and line
references below point at the CompACT versions of these two files.

Kept upstream quirks (intentional, not bugs to "fix"):
- one 3-vector candidate `(dx, dy, yaw_bias)`; `(dx, dy)` is held constant
  over the whole `len_traj_pred`-step horizon.
- `dyaw` is *not* the candidate's yaw bias directly — it's
  `diff(atan2(dy, dx))` over the (unnormalized) constant-velocity xy, so
  `dyaw[0]` = heading implied by the first step and `dyaw[1:] == 0`.
- `deltas[:, -1, -1] += sample[:, -1] * pi` adds the yaw bias only to the
  *last* step.
- `mu`/`sigma` are refit on the elites' *last-step* row only
  (`deltas[topk][:, -1]`), even though `deltas` has ``len_traj_pred`` rows.
- the final rollout re-derives `deltas` from `mu` via the exact same
  `deltas_from_samples` formula. `calculate_delta_yaw` puts the candidate's
  only nonzero `diff(atan2(dy, dx))` term on step **0** (steps 1..H-1 are 0,
  constant xy), while `+= sample[:, -1] * pi` lands on the *last* step
  (index H-1) — disjoint for `len_traj_pred > 1`. So the elites' last-step
  row is just `(ndx, ndy, s * pi)`, `mu[:, -1] = mean(s_elite) * pi`, and the
  final rollout's own `+= mu[:, -1] * pi` makes the executed last-step yaw
  `mean(s_elite) * pi**2` — a plain `pi**2` factor, not inherited atan2
  geometry. Kept for parity with upstream.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from planning.backends.base import WorldModelBackend

# ---------------------------------------------------------------------------
# Constants (NWM's planning config).
# ---------------------------------------------------------------------------

NWM_ACTION_STATS: dict[str, torch.Tensor] = {
    "min": torch.tensor([-2.5, -4.0]),
    "max": torch.tensor([5.0, 4.0]),
}

NWM_PLAN_HYPERPARAMS: dict[str, dict[str, list[float]]] = {
    "recon": {"mu": [-0.1, 0.0, 0.0], "var_scale": [0.02, 0.1, 0.1]},
    "scand": {"mu": [-0.25, 0.0, 0.0], "var_scale": [0.04, 0.1, 0.1]},
    "sacson": {"mu": [-0.33, 0.0, 0.0], "var_scale": [0.03, 0.1, 0.1]},
    "tartan_drive": {"mu": [0.5, 0.0, 0.0], "var_scale": [0.07, 0.1, 0.1]},
}

# ---------------------------------------------------------------------------
# `misc.py` primitives, ported verbatim (torch).
# ---------------------------------------------------------------------------


def normalize_data(data: torch.Tensor, stats: dict[str, torch.Tensor]) -> torch.Tensor:
    """`misc.py:199-204`, verbatim (no `.to()` — caller keeps stats co-located)."""
    ndata = (data - stats["min"]) / (stats["max"] - stats["min"])
    return ndata * 2 - 1


def unnormalize_data(ndata: torch.Tensor, stats: dict[str, torch.Tensor]) -> torch.Tensor:
    """`misc.py:207-212`, verbatim (`.to(ndata)` on stats — the asymmetry with
    `normalize_data` re: device/dtype casting is upstream's, kept as-is)."""
    ndata = (ndata + 1) / 2
    return ndata * (stats["max"].to(ndata) - stats["min"].to(ndata)) + stats["min"].to(ndata)


def calculate_delta_yaw(unnorm_actions: torch.Tensor) -> torch.Tensor:
    """`misc.py:273-283`, verbatim. `unnorm_actions` `[N, H, 2]` unnormalized
    (waypoint-unit) xy -> `[N, H, 1]`: `diff(atan2(y, x))` with a leading zero."""
    x = unnorm_actions[..., 0]
    y = unnorm_actions[..., 1]
    yaw = torch.atan2(y, x).unsqueeze(-1)
    delta_yaw = torch.cat(
        (torch.zeros(yaw.shape[0], 1, yaw.shape[2]).to(yaw.device), yaw), dim=1
    )
    return delta_yaw[:, 1:, :] - delta_yaw[:, :-1, :]


def get_action_torch(diffusion_output: torch.Tensor, action_stats: dict[str, torch.Tensor]) -> torch.Tensor:
    """`misc.py:35-40`, verbatim. `diffusion_output` `[N, H, 2]` normalized xy
    -> `[N, H, 2]` cumsum of unnormalized (waypoint-unit) xy."""
    ndeltas = diffusion_output.reshape(diffusion_output.shape[0], -1, 2)
    ndeltas = unnormalize_data(ndeltas, action_stats)
    return torch.cumsum(ndeltas, dim=1).to(ndeltas)


# ---------------------------------------------------------------------------
# CEM candidate geometry.
# ---------------------------------------------------------------------------


def deltas_from_samples(
    sample: torch.Tensor, len_traj_pred: int, action_stats: dict[str, torch.Tensor]
) -> torch.Tensor:
    """One CEM candidate 3-vector -> the `len_traj_pred`-step `deltas` tensor.

    Ported from `planning_eval.py:383-388` (candidate sampling) and
    `:483-490` (final rollout) — the two call sites share this exact formula
    (the final rollout calls it with `mu` in place of a fresh `sample`).

    `sample`: `[N, 3]` = `(dx, dy, yaw_bias)`, `(dx, dy)` normalized
    (`action_stats` min-max `[-1, 1]` space), `yaw_bias` unnormalized
    (multiplies `pi`). Returns `deltas` `[N, len_traj_pred, 3]`: `(dx, dy)`
    held constant (still normalized) over the horizon, last dim =
    `diff(atan2(unnorm_dy, unnorm_dx))` with `sample[:, -1] * pi` added to
    the *last* step only (upstream quirk, see the module docstring).
    """
    single_delta = sample[:, :2]
    deltas = single_delta.unsqueeze(1).repeat(1, len_traj_pred, 1)  # [N, H, 2] normalized
    unnorm_deltas = unnormalize_data(deltas, action_stats)
    delta_yaw = calculate_delta_yaw(unnorm_deltas)  # [N, H, 1]
    deltas = torch.cat((deltas, delta_yaw.to(deltas.device)), dim=-1)  # [N, H, 3]
    deltas[:, -1, -1] += sample[:, -1] * math.pi
    return deltas


def nwm_candidates_to_body_frame(deltas: torch.Tensor) -> torch.Tensor:
    """NWM fixed-initial-frame `deltas` `[..., H, 3]` -> body-frame steps `[..., H, 3]`
    (UNNORMALIZED waypoint-unit xy + dyaw in).

    `deltas[..., :2]` is xy in waypoint units (the caller applies
    `unnormalize_data` to the CEM's `[-1, 1]` samples first — `DPCBackend`
    does), `deltas[..., 2]` is `dyaw` (rad); both in the fixed frame of step
    0: `p_k = cumsum(xy)_k` (`p_0 = 0`), `psi_k = cumsum(dyaw)_k` (`psi_0 =
    0`), `a_k = (R(-psi_{k-1}) @ (p_k - p_{k-1}), dyaw_k)` with `p_k -
    p_{k-1} = xy_k` by definition (used directly, exact). Rank-agnostic over
    leading batch dims (`[N, H, 3]` and `[B, N, H, 3]` alike): every
    reduction runs on the horizon axis, never on a leading axis.

    Output is in waypoint units (undivided by `metric_waypoint_spacing`) —
    matching `data.nav.body_frame_actions` before its own `/ action_scales`;
    the caller divides by `action_scales`. NWM's `action_stats`
    bounds are themselves already calibrated in waypoint units
    (`misc._compute_actions` divides by `metric_waypoint_spacing` *before*
    the min-max normalization the CEM samples in), so there is no metric
    spacing left to apply here.
    """
    if deltas.ndim < 2 or deltas.shape[-1] != 3:
        raise ValueError(f"deltas must be [..., H, 3], got {tuple(deltas.shape)}")
    xy = deltas[..., :2]  # [..., H, 2] = p_k - p_{k-1}
    dyaw = deltas[..., 2]  # [..., H]

    psi = torch.cumsum(dyaw, dim=-1)  # psi_1..psi_H
    psi0 = torch.zeros_like(psi[..., :1])
    psi_prev = torch.cat([psi0, psi], dim=-1)[..., :-1]  # psi_{k-1}, k=1..H -> [..., H]

    c, s = torch.cos(psi_prev), torch.sin(psi_prev)
    # R(-psi_prev) @ xy, R(th) = [[cos,-sin],[sin,cos]] -> R(-th) = [[cos,sin],[-sin,cos]]
    a_x = c * xy[..., 0] + s * xy[..., 1]
    a_y = -s * xy[..., 0] + c * xy[..., 1]
    return torch.stack([a_x, a_y, dyaw], dim=-1)


def _slice_batch(x: Any, i: int) -> Any:
    """Slice a (possibly nested tuple/list of) batched tensor(s) to `x[i:i+1]`.

    `goal_enc` is opaque (`Any`, backend-defined — see `base.py`): a backend
    encodes the whole goal batch once and may return one `[B, ...]` tensor or
    a tuple of them. The CEM's outer loop is per-trajectory, so each
    `rollout_cost` call needs `goal_enc` sliced to that one trajectory the
    same way `obs`/`ctx_action` are.
    """
    if torch.is_tensor(x):
        return x[i : i + 1]
    if isinstance(x, (tuple, list)):
        return type(x)(_slice_batch(v, i) for v in x)
    return x


class CEMPlanner:
    """MPC via CEM over the NWM action parameterization, ported control-flow
    verbatim from `planning_eval.py`'s `WM_Planning_Evaluator.generate_actions`.
    One `WorldModelBackend` (`backends/base.py`) scores candidates;
    the planner itself is backend-agnostic.
    """

    def __init__(
        self,
        backend: WorldModelBackend,
        num_samples: int = 80,
        topk: int = 5,
        opt_steps: int = 1,
        num_repeat_eval: int = 3,
        rollout_stride: int = 1,
        mu: list[float] | tuple[float, float, float] = (-0.1, 0.0, 0.0),
        var_scale: list[float] | tuple[float, float, float] = (0.02, 0.1, 0.1),
        action_stats: dict[str, torch.Tensor] = NWM_ACTION_STATS,
        len_traj_pred: int = 8,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
        sigma_floor: float | None = None,
        elite_rule: str = "topk",
        soft_lam: float = 0.3,
    ):
        """`sigma_floor` (not in upstream): after each refit,
        `sigma = max(sigma, sigma_floor * init var_scale)` per dim, so a
        second/third `opt_steps` iteration cannot collapse onto 5 elites'
        spread. `None` (default) = upstream refit, verbatim."""
        self.backend = backend
        self.num_samples = int(num_samples)
        self.topk = int(topk)
        self.opt_steps = int(opt_steps)
        self.num_repeat_eval = int(num_repeat_eval)
        if int(rollout_stride) != 1:
            # base.py's `rollout_cost` contract has no `rollout_stride` arg:
            # upstream's stride pre-step is a no-op at stride 1, the only
            # value supported here.
            raise ValueError(
                f"rollout_stride={rollout_stride!r}: only 1 is supported "
                "(rollout_cost's contract has no stride argument; backends "
                "implement stride=1 only)."
            )
        self.rollout_stride = int(rollout_stride)
        self.len_traj_pred = int(len_traj_pred)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        if generator is not None and generator.device.type != "cpu":
            # `_sample` draws on CPU (upstream parity) — a CUDA generator would
            # raise inside torch.randn with a far less readable message.
            raise ValueError(
                f"generator must live on CPU (got {generator.device}); candidates are "
                "drawn on CPU and moved to `device`, matching planning_eval.py:378-382"
            )
        self.generator = generator

        self.action_stats = {
            k: torch.as_tensor(v, dtype=torch.float32, device=self.device)
            for k, v in action_stats.items()
        }
        self._init_mu = torch.as_tensor(mu, dtype=torch.float32, device=self.device)
        self._init_var_scale = torch.as_tensor(var_scale, dtype=torch.float32, device=self.device)
        self.sigma_floor = None if sigma_floor is None else float(sigma_floor)
        # "topk" = upstream refit (mean/std of the K elites' last-step rows);
        # "soft" (not in upstream) = MPPI-style weights over ALL
        # candidates, w ∝ exp(-(loss - min) / (soft_lam · std(loss))), mu =
        # Σ w·row, sigma = weighted std (K then only labels `record`).
        if elite_rule not in ("topk", "soft"):
            raise ValueError(f"elite_rule must be 'topk' or 'soft', got {elite_rule!r}")
        self.elite_rule = elite_rule
        self.soft_lam = float(soft_lam)

        self.record: dict[str, list] = {"elite_cost": [], "best_cost": []}

    def init_mu_sigma(self, n_evals: int) -> tuple[torch.Tensor, torch.Tensor]:
        """`planning_eval.py:334-342`, specialized: one dataset's `(mu, var_scale)`
        (chosen by the caller, `NWM_PLAN_HYPERPARAMS[dataset_name]`) broadcast
        to `n_evals` trajectories, rather than a dataset-name lookup per call."""
        mu = self._init_mu.unsqueeze(0).repeat(n_evals, 1).clone()
        sigma = self._init_var_scale.unsqueeze(0).repeat(n_evals, 1).clone()
        return mu, sigma

    def _sample(self, sigma_traj: torch.Tensor, mu_traj: torch.Tensor) -> torch.Tensor:
        """`planning_eval.py:378-382`, verbatim: `torch.randn(N, 3)` on CPU
        (consuming `self.generator` if given, else the global CPU stream —
        the same stream upstream's seeded runs consume), then `.to(device)`.
        One draw per (opt_step, trajectory), in that order."""
        noise = torch.randn(self.num_samples, 3, generator=self.generator).to(self.device)
        return noise * sigma_traj + mu_traj

    def _rollout_and_score(
        self,
        traj: int,
        deltas: torch.Tensor,
        obs: torch.Tensor,
        ctx_action: torch.Tensor | None,
        goal_enc: Any,
    ) -> torch.Tensor:
        """`planning_eval.py:399-456`'s `num_repeat_eval` branch, verbatim.
        Returns per-candidate loss `[num_samples]`, averaged over repeats."""
        n = self.num_samples
        rep = self.num_repeat_eval
        obs_traj = obs[traj : traj + 1]
        ctx_traj = None if ctx_action is None else ctx_action[traj : traj + 1]
        goal_enc_traj = _slice_batch(goal_enc, traj)

        if rep * n > 120:
            cur_losses = []
            for _ in range(rep):
                cost = self.backend.rollout_cost(obs_traj, ctx_traj, deltas.unsqueeze(0), goal_enc_traj)
                cur_losses.append(cost[0])
            loss = torch.stack(cur_losses, dim=0).mean(dim=0)
        else:
            # `repeat_along_first_dim` = einops tile ("b ... -> (repeat b) ..."),
            # NOT repeat_interleave — `.repeat(rep, 1, 1)` tiles identically,
            # which is what makes `.view(rep, -1).mean(0)` below correct.
            expanded_deltas = deltas.repeat(rep, 1, 1)
            cost = self.backend.rollout_cost(obs_traj, ctx_traj, expanded_deltas.unsqueeze(0), goal_enc_traj)
            loss = cost[0].view(rep, n).mean(dim=0)
        return loss

    def plan(
        self,
        obs: torch.Tensor,
        goal: torch.Tensor,
        ctx_action: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`generate_actions`, verbatim control flow (`planning_eval.py:344-536`).

        Args:
            obs: uint8 `[B, 4, 3, S, S]`.
            goal: uint8 `[B, 1, 3, S, S]`.
            ctx_action: float32 `[B, 3, 3]` body-frame context actions, or
                `None` (backends that don't condition on it ignore it).

        Returns:
            `(pred_actions [B, len_traj_pred, 2]` waypoint units, `pred_yaw [B])`.
        """
        n_evals = obs.shape[0]
        mu, sigma = self.init_mu_sigma(n_evals)
        goal_enc = self.backend.encode_goal(goal)

        self.record = {"elite_cost": [None] * n_evals, "best_cost": [None] * n_evals}

        for _ in range(self.opt_steps):
            for traj in range(n_evals):
                sample = self._sample(sigma[traj], mu[traj])
                deltas = deltas_from_samples(sample, self.len_traj_pred, self.action_stats)

                loss = self._rollout_and_score(traj, deltas, obs, ctx_action, goal_enc)

                sorted_idx = torch.argsort(loss)
                topk_idx = sorted_idx[: self.topk]
                topk_action = deltas[topk_idx][:, -1]

                self.record["elite_cost"][traj] = loss[topk_idx].detach().to("cpu")
                self.record["best_cost"][traj] = loss[topk_idx[0]].item()

                if self.elite_rule == "topk":
                    mu[traj] = topk_action.mean(dim=0)
                    sigma[traj] = topk_action.std(dim=0)
                else:
                    rows = deltas[:, -1]  # [N, 3] on self.device; loss is the backend's CPU tensor
                    scale = self.soft_lam * float(loss.std().item()) + 1e-12
                    w = torch.softmax(-(loss - loss.min()) / scale, dim=0).to(rows.device, rows.dtype)
                    m = (w[:, None] * rows).sum(dim=0)
                    var = (w[:, None] * (rows - m) ** 2).sum(dim=0)
                    mu[traj] = m
                    sigma[traj] = var.clamp_min(0).sqrt()
                if self.sigma_floor is not None:
                    sigma[traj] = torch.maximum(sigma[traj], self.sigma_floor * self._init_var_scale)

        # Final rollout: re-derive deltas from the refit mu (planning_eval.py
        # :483-490) — same formula, `deltas_from_samples` reused verbatim.
        final_deltas = deltas_from_samples(mu, self.len_traj_pred, self.action_stats)
        pred_actions = get_action_torch(final_deltas[:, :, :2], self.action_stats)
        pred_yaw = final_deltas[:, :, -1].sum(dim=1)
        return pred_actions, pred_yaw
