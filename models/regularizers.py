"""Geometry regularizers on encoder outputs.

Two interchangeable anti-collapse penalties, both computed on the *clean*
encoder output (before noising) flattened across (batch, time, token) to ``[N, d]``:

* **VICReg** (variance + covariance). The invariance term is omitted because DPC
  has no two-view augmentation pipeline; only the variance hinge and off-diagonal
  covariance terms fight collapse. Each feature dimension is encouraged to keep
  variance over the joint distribution and to decorrelate from the others.

* **SIGReg** (Sketched Isotropic Gaussian Regularization; LeJEPA, Balestriero &
  LeCun 2025, arXiv:2511.08544). A sliced nonparametric Gaussianity test: project
  the embeddings onto many random unit directions and, on each 1-D marginal,
  push the empirical characteristic function toward the standard-normal CF
  (Epps–Pulley statistic). This drives the whole embedding distribution toward an
  isotropic standard Gaussian N(0, I) — a strict superset of VICReg (it also
  enforces zero mean, unit scale and Gaussian tails along *every* direction, not
  just the canonical axes), which the LeJEPA theory ties to minimal downstream
  prediction risk.

Both return a ``dict`` with a differentiable ``"loss"`` plus detached diagnostics,
and both are wired into :class:`models.dpc.DPCModel` behind independent weights
(``vicreg_weight`` / ``sigreg_weight``) — normally enable exactly one.
"""
from __future__ import annotations

import torch
from torch import nn


class VICReg(nn.Module):
    """Variance hinge + off-diagonal covariance penalty.

    Args:
        var_weight: weight on the variance-hinge term.
        cov_weight: weight on the covariance term.
        var_target: minimum standard deviation per feature (γ in the paper).
        eps: stability for sqrt.
    """

    def __init__(
        self,
        var_weight: float = 1.0,
        cov_weight: float = 0.04,
        var_target: float = 1.0,
        eps: float = 1e-4,
    ):
        super().__init__()
        self.var_weight = float(var_weight)
        self.cov_weight = float(cov_weight)
        self.var_target = float(var_target)
        self.eps = float(eps)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        # Flatten everything but the feature dim.
        x = z.reshape(-1, z.shape[-1]).float()
        n, d = x.shape
        if n < 2:
            zero = x.new_zeros(())
            return {"loss": zero, "var": zero, "cov": zero}

        x = x - x.mean(dim=0, keepdim=True)
        std = torch.sqrt(x.var(dim=0, unbiased=False) + self.eps)
        var_loss = torch.relu(self.var_target - std).mean()

        cov = (x.T @ x) / (n - 1)
        off_diag = cov - torch.diag(torch.diagonal(cov))
        cov_loss = (off_diag.pow(2).sum()) / d

        loss = self.var_weight * var_loss + self.cov_weight * cov_loss
        return {"loss": loss, "var": var_loss.detach(), "cov": cov_loss.detach()}


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization (LeJEPA; Balestriero & LeCun 2025).

    Drives the embedding distribution toward an isotropic standard Gaussian
    ``N(0, I_d)`` with a *sliced* nonparametric Gaussianity test. Each forward:

      1. **Sketch** — draw ``num_slices`` random unit directions ``A ∈ ℝ^{d×K}`` and
         project the flattened embeddings onto them, ``proj = x @ A`` → ``K`` 1-D
         marginals. A linear projection of an isotropic Gaussian onto a unit vector
         is exactly ``N(0, 1)``, so testing each marginal against ``N(0, 1)`` tests
         the joint for ``N(0, I)`` (mean, unit scale, decorrelation, isotropy).
      2. **Test** — on each slice measure the squared deviation of the empirical
         characteristic function (ECF) from the standard-normal CF
         ``φ(t) = exp(-t²/2)``, integrated over ``t`` against the Gaussian window
         ``w(t) = exp(-t²/2)`` (the Epps–Pulley statistic). CF symmetry lets the
         integral run on ``[0, t_max]`` and be doubled — half the quadrature points
         for the same accuracy (the LeJEPA "improved quadrature for free" trick).
      3. **Aggregate** — average the per-slice statistic over slices.

    The ``× N`` sample-count factor makes the statistic O(1) in expectation
    regardless of batch size (under H0 the per-``(slice, t)`` ECF error is O(1/N)),
    so the loss magnitude — and thus the right ``sigreg_weight`` — is batch-size
    stable. Fresh random directions are drawn every step so the test sweeps new
    directions over training. Computed in fp32 for ECF stability under bf16/fp16
    autocast.

    DDP note: directions and the ECF are per-rank/local (no cross-rank collective);
    each rank tests its own slices on its own batch and DDP averages the gradients —
    a valid (higher-variance) estimator that matches LeJEPA's minimal example. If a
    rank's batch is tiny, raise the global batch or ``num_slices`` rather than syncing.

    Args:
        num_slices: number of random 1-D projections ``K`` drawn each forward.
        knots: quadrature points on ``[0, t_max]`` for the ECF integral (LeJEPA
            default 17).
        t_max: upper limit of the folded CF integration grid (beyond ~3 the window
            ``exp(-t²/2)`` is negligible).
    """

    def __init__(self, num_slices: int = 256, knots: int = 17, t_max: float = 3.0):
        super().__init__()
        self.num_slices = int(num_slices)
        knots = int(knots)
        t_max = float(t_max)
        if knots < 2:
            raise ValueError(f"knots must be >= 2, got {knots}")
        t = torch.linspace(0.0, t_max, knots, dtype=torch.float32)
        dt = t_max / (knots - 1)
        # Trapezoidal quadrature weights, doubled to fold the symmetric (-t_max, 0)
        # half-line; the two endpoints keep the single (un-doubled) trapezoid weight.
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        window = torch.exp(-t.square() / 2.0)  # standard-normal CF (real part) = w(t)
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", window, persistent=False)  # target CF φ(t)
        self.register_buffer("weights", weights * window, persistent=False)  # w(t)·Δt

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        # Flatten everything but the feature dim → [N, d] iid samples.
        x = z.reshape(-1, z.shape[-1]).float()
        n, d = x.shape
        if n < 2:
            zero = x.new_zeros(())
            return {"loss": zero, "stat": zero}

        # Sketch: K random unit directions in feature space (fresh each step).
        A = torch.randn(d, self.num_slices, device=x.device, dtype=x.dtype)
        A = A / A.norm(p=2, dim=0, keepdim=True)
        proj = x @ A  # [N, K] 1-D marginals

        # Epps–Pulley: |ECF(t) − φ(t)|² = (mean_n cos(t·xₙ) − e^{−t²/2})²
        #                                + (mean_n sin(t·xₙ))², integrated over t.
        x_t = proj.unsqueeze(-1) * self.t  # [N, K, knots]
        err = (x_t.cos().mean(0) - self.phi).square() + x_t.sin().mean(0).square()
        stat = (err @ self.weights) * n  # [K]  (× N → batch-size-stable)
        loss = stat.mean()
        return {"loss": loss, "stat": loss.detach()}


def gram_anchor_loss(
    student: list[torch.Tensor],
    anchor: list[torch.Tensor],
    image_weight: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """DINOv3 Gram anchoring loss (re-implements ``dinov3/loss/gram_loss.py`` with
    ``apply_norm=True``, ``img_level=True``, no negative removal).

    ``student`` / ``anchor``: one ``[M, P, D]`` tensor per camera (M images =
    B x T_raw frames, P patches). Per image: G = F̂ F̂ᵀ with F̂ the L2-normalized
    patch features (fp32), and the image's loss is the mean over its P x P
    entries of (G_student − G_anchor)², DINOv3's ``MSELoss`` on that image.
    ``image_weight``: one ``[M]`` 0/1 weight per camera (missing camera slots
    0). Returns the weighted mean over images (all cameras pooled), i.e.
    DINOv3's mean over every entry of every kept image; 0 when no image is
    kept. The anchor side is detached here whatever the caller passed."""
    if len(student) != len(anchor):
        raise ValueError(f"{len(student)} student cameras vs {len(anchor)} anchor cameras")
    # fp32 Gram matrices even inside the training forward's bf16 autocast: bf16 rounding of the cosine entries is about
    # the size of the drift signal right after an anchor refresh.
    with torch.autocast(device_type=student[0].device.type, enabled=False):
        return _gram_anchor_loss_fp32(student, anchor, image_weight)


def _gram_anchor_loss_fp32(
    student: list[torch.Tensor],
    anchor: list[torch.Tensor],
    image_weight: list[torch.Tensor] | None,
) -> torch.Tensor:
    num = None
    den = None
    for i, (fs, fa) in enumerate(zip(student, anchor)):
        if fs.shape != fa.shape or fs.dim() != 3:
            raise ValueError(f"camera {i}: student {tuple(fs.shape)} vs anchor {tuple(fa.shape)} (want equal [M, P, D])")
        fs = nn.functional.normalize(fs.float(), dim=-1)
        fa = nn.functional.normalize(fa.detach().float(), dim=-1)
        g_s = torch.matmul(fs, fs.transpose(-1, -2))
        g_a = torch.matmul(fa, fa.transpose(-1, -2))
        per_img = (g_s - g_a).pow(2).mean(dim=(-1, -2))          # [M]
        w = torch.ones_like(per_img) if image_weight is None else image_weight[i].to(per_img.dtype)
        if w.shape != per_img.shape:
            raise ValueError(f"camera {i}: image_weight {tuple(w.shape)} vs {tuple(per_img.shape)} images")
        n_i, d_i = (per_img * w).sum(), w.sum()
        num = n_i if num is None else num + n_i
        den = d_i if den is None else den + d_i
    return num / den.clamp_min(1.0)
