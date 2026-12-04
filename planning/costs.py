"""Latent goal-cost registry for the DPC planning backend.

Every cost maps `(z_pred [R, N_tok, D], z_goal [R, N_tok, D] or [N_tok, D])`
float32 -> `[R]` float32 (lower = closer to the goal). `stats` is a dict of
statistics of the same checkpoint's encoder latents on TRAIN frames (never on
the planning index). The default `l2` needs none:

    pos_mean    [N_tok, D]  per-position token mean
    diff_std    [D]         per-dim std of horizon-pair differences z_{t+H} - z_t
    pca_mean    [D]         mean of position-removed tokens
    pca_basis   [D, D]      columns = principal directions, eigenvalue-descending
    pca_eigvals [D]         matching eigenvalues (variances)
    probe_W     [D, D_f]    least-squares map e2e z -> frozen-space z (optional)
    probe_b     [D_f]

`l2_center` equals `l2` up to rounding: a per-position mean cancels in the
difference.

Population-level costs (`rank_mix`) combine two per-row costs by their ranks
over the rows of ONE call, so they are only meaningful when a call holds a
whole CEM population (chunk >= candidates x repeats of the call).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

CostFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

POPULATION_COSTS = {"rank_mix"}


def _expand_goal(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    if z_goal.ndim == 2:
        return z_goal.unsqueeze(0).expand(z_pred.shape[0], -1, -1)
    return z_goal


def _need(stats: dict[str, Any] | None, *keys: str) -> dict[str, torch.Tensor]:
    if stats is None:
        raise ValueError(f"this cost needs stats with {keys}; pass --cost-stats")
    missing = [k for k in keys if k not in stats]
    if missing:
        raise ValueError(f"cost stats missing {missing} (have {sorted(stats)})")
    return stats


def _to(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return t.to(device=like.device, dtype=torch.float32)


# --------------------------------------------------------------------------
# Per-row costs.
# --------------------------------------------------------------------------


def l2(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    """Mean squared latent difference over (tokens, dims)."""
    return ((z_pred - _expand_goal(z_pred, z_goal)) ** 2).mean(dim=(1, 2))


def make_l2_center(stats: dict[str, Any] | None) -> CostFn:
    st = _need(stats, "pos_mean")

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        mu = _to(st["pos_mean"], z_pred)
        return ((z_pred - mu) - (_expand_goal(z_pred, z_goal) - mu)).pow(2).mean(dim=(1, 2))

    return fn


def make_l2_std(stats: dict[str, Any] | None, eps: float = 1e-6) -> CostFn:
    """Diagonal Mahalanobis: each dim scaled by the std of horizon-pair
    differences (what the cost measures)."""
    st = _need(stats, "diff_std")

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        inv = 1.0 / (_to(st["diff_std"], z_pred) + eps)
        d = (z_pred - _expand_goal(z_pred, z_goal)) * inv
        return (d * d).mean(dim=(1, 2))

    return fn


def make_pca_white(
    stats: dict[str, Any] | None, keep: int | None = None, drop: int = 0, eps: float = 1e-8
) -> CostFn:
    """Project the difference onto principal directions `drop .. drop+keep`
    of the position-removed token distribution, whiten by eigenvalue, mean
    square. `keep=None` keeps every remaining direction. `drop=k` removes
    the k highest-variance directions from the cost."""
    st = _need(stats, "pca_basis", "pca_eigvals")
    D = st["pca_basis"].shape[0]
    if drop < 0 or drop >= D:
        raise ValueError(f"drop must be in [0, {D}), got {drop}")
    hi = D if keep is None else min(D, drop + int(keep))
    if hi <= drop:
        raise ValueError(f"keep={keep} leaves no directions after drop={drop}")

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        basis = _to(st["pca_basis"], z_pred)[:, drop:hi]  # [D, m]
        scale = torch.rsqrt(_to(st["pca_eigvals"], z_pred)[drop:hi] + eps)  # [m]
        d = z_pred - _expand_goal(z_pred, z_goal)  # [R, N_tok, D]
        proj = (d @ basis) * scale  # [R, N_tok, m]
        return (proj * proj).mean(dim=(1, 2))

    return fn


def make_cos_pooled(stats: dict[str, Any] | None, eps: float = 1e-8) -> CostFn:
    """1 - cosine between mean-pooled position-removed tokens."""
    st = _need(stats, "pos_mean")

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        mu = _to(st["pos_mean"], z_pred)
        p = (z_pred - mu).mean(dim=1)  # [R, D]
        g = (_expand_goal(z_pred, z_goal) - mu).mean(dim=1)
        return 1.0 - torch.nn.functional.cosine_similarity(p, g, dim=-1, eps=eps)

    return fn


def make_cos_tokens(stats: dict[str, Any] | None, eps: float = 1e-8) -> CostFn:
    """Mean over tokens of (1 - cosine) after per-position mean removal."""
    st = _need(stats, "pos_mean")

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        mu = _to(st["pos_mean"], z_pred)
        p = z_pred - mu
        g = _expand_goal(z_pred, z_goal) - mu
        return (1.0 - torch.nn.functional.cosine_similarity(p, g, dim=-1, eps=eps)).mean(dim=1)

    return fn


def make_probe_frozen(stats: dict[str, Any] | None) -> CostFn:
    """`l2` in a frozen-encoder space reached through the least-squares map
    `z @ W + b` (fit per token on train frames, shared across positions)."""
    st = _need(stats, "probe_W", "probe_b")

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        W, b = _to(st["probe_W"], z_pred), _to(st["probe_b"], z_pred)
        p = z_pred @ W + b
        g = _expand_goal(z_pred, z_goal) @ W + b
        return ((p - g) ** 2).mean(dim=(1, 2))

    return fn


def make_l1() -> CostFn:
    """Mean absolute difference over (tokens, dims)."""

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        return (z_pred - _expand_goal(z_pred, z_goal)).abs().mean(dim=(1, 2))

    return fn


def make_l2_trim(q: float = 0.8) -> CostFn:
    """Trimmed per-token L2: mean over the `q` fraction of tokens with the
    SMALLEST squared error (drops the outlier tokens — dynamic objects,
    unpredictable regions — that dominate a plain mean)."""
    if not 0.0 < q <= 1.0:
        raise ValueError(f"q must be in (0, 1], got {q}")

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        per_tok = ((z_pred - _expand_goal(z_pred, z_goal)) ** 2).mean(dim=2)  # [R, N_tok]
        k = max(1, int(round(q * per_tok.shape[1])))
        return torch.topk(per_tok, k, dim=1, largest=False).values.mean(dim=1)

    return fn


def make_l2_median() -> CostFn:
    """Median over tokens of the per-token mean squared error."""

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        per_tok = ((z_pred - _expand_goal(z_pred, z_goal)) ** 2).mean(dim=2)
        return per_tok.median(dim=1).values

    return fn


def _ctx_last(stats: dict[str, Any], like: torch.Tensor) -> torch.Tensor:
    """The last context frame's latent `[N_tok, D]`, supplied per tuple by the
    caller under `stats["_z_ctx_last"]`. `DPCBackend` does not set it."""
    z = stats.get("_z_ctx_last")
    if z is None:
        raise ValueError("delta costs need stats['_z_ctx_last'] (the last context latent)")
    return _to(z, like)


def make_cos_delta_pooled(stats: dict[str, Any] | None, eps: float = 1e-8) -> CostFn:
    """Progress direction: 1 - cos between the mean-pooled predicted CHANGE
    (z_pred - z_ctx_last) and the goal change (z_goal - z_ctx_last). Unlike
    L2 (where the context term cancels) this is a different cost."""
    st = _need(stats, "pos_mean")

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        c = _ctx_last(st, z_pred)
        p = (z_pred - c).mean(dim=1)
        g = (_expand_goal(z_pred, z_goal) - c).mean(dim=1)
        return 1.0 - torch.nn.functional.cosine_similarity(p, g, dim=-1, eps=eps)

    return fn


def make_cos_delta_tokens(stats: dict[str, Any] | None, eps: float = 1e-8) -> CostFn:
    """Per-token progress direction, averaged over tokens."""
    st = _need(stats, "pos_mean")

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        c = _ctx_last(st, z_pred)
        p = z_pred - c
        g = _expand_goal(z_pred, z_goal) - c
        return (1.0 - torch.nn.functional.cosine_similarity(p, g, dim=-1, eps=eps)).mean(dim=1)

    return fn


# --------------------------------------------------------------------------
# Learned latent metric: a linear model over hand-computable features of the
# difference d = z_pred - z_goal, fit on TRAIN-split candidates to predict a
# candidate's true ATE. Features, in this fixed order:
#   [0:D]   mean over tokens of d^2, per dim        (a learned diagonal
#                                                    Mahalanobis; l2 and
#                                                    l2_std are members)
#   [D]     1 - cos(pooled pos-removed pred, pooled pos-removed goal)
#   [D+1]   mean over tokens of (1 - per-token cos), pos-removed
# cost = b + sum_i w_i (f_i - mu_i) / sd_i  (lower = better). Affine in the
# features, so the per-repeat mean of the cost equals the cost of the
# per-repeat mean features, and the soft elite rule (shift/scale
# invariant) sees the same ranking regardless of the fit's scale.
# --------------------------------------------------------------------------


def learned_features(z_pred: torch.Tensor, z_goal: torch.Tensor, pos_mean: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """`[R, N_tok, D]`, goal `[N_tok, D]` or `[R, N_tok, D]`, `pos_mean [N_tok, D]`
    -> features `[R, D + 2]` (see the block comment above)."""
    g = _expand_goal(z_pred, z_goal)
    d = z_pred - g
    f_sq = (d * d).mean(dim=1)  # [R, D]
    mu = _to(pos_mean, z_pred)
    p, q = z_pred - mu, g - mu
    f_cp = 1.0 - torch.nn.functional.cosine_similarity(p.mean(dim=1), q.mean(dim=1), dim=-1, eps=eps)
    f_ct = (1.0 - torch.nn.functional.cosine_similarity(p, q, dim=-1, eps=eps)).mean(dim=1)
    return torch.cat([f_sq, f_cp[:, None], f_ct[:, None]], dim=1)


def make_learned(stats: dict[str, Any] | None, path: str | None = None) -> CostFn:
    """`path`: a .pt with the fitted weights, keys
    w [D+2], mu [D+2], sd [D+2], b (float). Needs stats['pos_mean']."""
    st = _need(stats, "pos_mean")
    if path is None:
        raise ValueError("learned cost needs path=<weights.pt>")
    wt = torch.load(Path(path), map_location="cpu", weights_only=False)
    w, mu, sd, b = wt["w"].float(), wt["mu"].float(), wt["sd"].float(), float(wt.get("b", 0.0))

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        f = learned_features(z_pred, z_goal, st["pos_mean"])
        return b + ((f - _to(mu, f)) / _to(sd, f)) @ _to(w, f)

    return fn


# --------------------------------------------------------------------------
# Population-level costs.
# --------------------------------------------------------------------------


def _ranks(x: torch.Tensor) -> torch.Tensor:
    """0-based ranks of `x` (ascending), ties broken by index (stable argsort
    of a stable argsort — the default sort is not stable)."""
    return torch.argsort(torch.argsort(x, dim=0, stable=True), dim=0, stable=True).to(torch.float32)


def make_rank_mix(a: CostFn, b: CostFn, w: float = 0.5) -> CostFn:
    """`w * rank(a) + (1 - w) * rank(b)` over the rows of one call."""

    def fn(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        ra = _ranks(a(z_pred, z_goal))
        rb = _ranks(b(z_pred, z_goal))
        return w * ra + (1.0 - w) * rb

    return fn


# --------------------------------------------------------------------------
# Registry.
# --------------------------------------------------------------------------

COST_NAMES = (
    "l2",
    "l2_center",
    "l2_std",
    "pca_white",
    "cos_pooled",
    "cos_tokens",
    "probe_frozen",
    "rank_mix",
    "l1",
    "l2_trim",
    "l2_median",
    "cos_delta_pooled",
    "cos_delta_tokens",
    "learned",
)


def load_cost_stats(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    st = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(st, dict):
        raise ValueError(f"{path}: expected a dict of tensors")
    return st


def make_cost(name: str, stats: dict[str, Any] | None = None, **kw: Any) -> CostFn:
    """Build a cost by registry name. `kw` are the cost's own keyword
    arguments (`pca_white`: keep, drop; `rank_mix`: a, b (names), w).
    `l2` takes no stats and no kwargs."""
    if name == "l2":
        if kw:
            raise ValueError(f"l2 takes no kwargs, got {kw}")
        return l2
    if name == "l2_center":
        if kw:
            raise ValueError(f"l2_center takes no kwargs, got {kw}")
        return make_l2_center(stats)
    if name == "l2_std":
        return make_l2_std(stats, **kw)
    if name == "pca_white":
        return make_pca_white(stats, **kw)
    if name == "cos_pooled":
        return make_cos_pooled(stats, **kw)
    if name == "cos_tokens":
        return make_cos_tokens(stats, **kw)
    if name == "probe_frozen":
        if kw:
            raise ValueError(f"probe_frozen takes no kwargs, got {kw}")
        return make_probe_frozen(stats)
    if name == "learned":
        return make_learned(stats, **kw)
    if name == "cos_delta_pooled":
        return make_cos_delta_pooled(stats, **kw)
    if name == "cos_delta_tokens":
        return make_cos_delta_tokens(stats, **kw)
    if name == "l1":
        if kw:
            raise ValueError(f"l1 takes no kwargs, got {kw}")
        return make_l1()
    if name == "l2_trim":
        return make_l2_trim(**kw)
    if name == "l2_median":
        if kw:
            raise ValueError(f"l2_median takes no kwargs, got {kw}")
        return make_l2_median()
    if name == "rank_mix":
        a = kw.pop("a", "l2")
        b = kw.pop("b", "cos_pooled")
        w = float(kw.pop("w", 0.5))
        if kw:
            raise ValueError(f"rank_mix unknown kwargs {kw}")
        return make_rank_mix(make_cost(a, stats), make_cost(b, stats), w=w)
    raise ValueError(f"unknown cost {name!r}; known: {COST_NAMES}")


def parse_cost_kwargs(items: list[str] | None) -> dict[str, Any]:
    """`["keep=64", "drop=1", "a=l2"]` -> `{"keep": 64, "drop": 1, "a": "l2"}`
    (ints/floats parsed, `none` -> None, everything else a string)."""
    out: dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"cost kwarg must be key=value, got {it!r}")
        k, v = it.split("=", 1)
        vl = v.strip().lower()
        if vl == "none":
            out[k] = None
            continue
        try:
            out[k] = int(v)
            continue
        except ValueError:
            pass
        try:
            out[k] = float(v)
            continue
        except ValueError:
            pass
        out[k] = v
    return out
