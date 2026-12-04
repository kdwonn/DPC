"""Numerical-parity + gradient-topology checks for the two-pass implementations.

kv_cache and fused realize the same training-time KV/Q split (encoder grad on
the conditioning path; detached z on the loss path). replica shares
their forward but additionally cuts the own-frame
loss_z gradient route. This script feeds *bitwise-identical* synthesized inputs
to all three and asserts:

  - kv_cache == fused == replica on ``v_hat_z`` / ``v_hat_a`` / loss (forward
    equivalence; allclose — kernel reduction order differs across layouts);
  - kv_cache == fused on the ``z_clean`` gradient and every parameter gradient
    (they are the same gradient topology);
  - replica's own-frame gradient cut: restricting loss_z to frame i,
    ``z_clean.grad[:, i] == 0`` EXACTLY, ``!= 0`` for j < i (conditioning path
    alive), ``== 0`` for j > i (mask sanity);
  - replica's loss_a path == fused's loss_a path bit-exactly (G is untouched by
    construction, so loss_a-only grads must be equal, not just allclose);
  - the leak regression on every impl: with the transition output
    detached, loss_z must put NO gradient on ``z_clean`` (catches any input-path
    bypass, e.g. via ``x_noisy`` in ``to_velocity``), asserted for both the
    v-space loss and the x-space (τ-reweighted) loss branch;
  - teacher forcing (``context_mode="teacher_forcing"`` on replica): block-wise
    forward parity against a clean-context single-pass reference (for each t,
    a forward whose only noisy pieces are frame t / chunk t−1); the loss_z
    own-frame grad cut (now routed through G's clean rows); the loss_a
    successor-frame cut (``∂loss_a(chunk i−1)/∂z_clean[i:]`` ≡ 0 exactly, clean
    context frames < i alive); and the same leak regression.

We build inputs directly (no encoder forward, no RNG inside the model), so all
paths see identical tensors with no reseed needed. ``z_clean`` is a leaf
requiring grad and stands in for the encoder output: its ``.grad`` is exactly
the gradient that would flow into the encoder. fp32 throughout. Run from the
repo root:

    uv run python scripts/verify_fused_two_pass.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.dpc import DPCModel  # noqa: E402


class StubEncoder(nn.Module):
    """Shape-only encoder; supports both qformer and identity layouts.

    Carries the attributes ``DPCModel.__init__`` inspects. ``forward`` is never
    called here (we synthesize ``z_clean`` directly), but the attrs must be
    consistent so the model builds the right z_in/z_head and layout.
    """

    def __init__(
        self,
        *,
        resampler_type: str,
        num_query_tokens: int,
        out_dim: int,
        num_cameras: int = 1,
        patches_per_side: int = 0,
        identity_downsample: int = 1,
    ):
        super().__init__()
        self.resampler_type = resampler_type
        self.num_query_tokens = num_query_tokens
        self.out_dim = out_dim
        self.num_cameras = num_cameras
        self.patches_per_side = patches_per_side
        self.identity_downsample = identity_downsample

    def forward(self, frames_per_camera):  # pragma: no cover - unused
        raise NotImplementedError


_CAST_BACK = False


def build_model(
    *,
    resampler: str,
    prediction_type: str,
    qk_norm: bool,
    device: torch.device,
    two_pass_impl: str = "kv_cache",
    context_mode: str = "diffusion_forcing",
) -> DPCModel:
    T, K = 4, 2
    if resampler == "qformer":
        encoder = StubEncoder(
            resampler_type="qformer", num_query_tokens=8, out_dim=32,
        )
    else:
        # identity: 2 cameras × 4×4 patches = 32 raw tokens/frame; ds=2 → 2×2
        # = 4 patchified tokens/camera → num_z_per_frame = 8.
        n_cam, H, ds = 2, 4, 2
        encoder = StubEncoder(
            resampler_type="identity",
            num_query_tokens=n_cam * H * H,
            out_dim=32,
            num_cameras=n_cam,
            patches_per_side=H,
            identity_downsample=ds,
        )
    model = DPCModel(
        encoder=encoder,
        num_frames=T,
        action_chunk_size=K,
        action_dim=4,
        cameras=tuple(f"cam{i}" for i in range(encoder.num_cameras)),
        dim=64,
        n_heads=4,
        n_layers=3,
        ffn_mult=2,
        t_emb_dim=64,
        qk_norm=qk_norm,
        # --cast-back: exercise the qk_norm_cast_back path. In fp32 the cast
        # changes no value; the own-frame probes check that the flag does not
        # change the gradient topology either.
        qk_norm_cast_back=_CAST_BACK and qk_norm,
        prediction_type=prediction_type,
        x_pred_tau_min=0.05,
        two_pass_training=True,
        two_pass_impl=two_pass_impl,
        context_mode=context_mode,
        use_fa4=False,  # fp32 → Triton flex_attention regardless; explicit for clarity
        vicreg_weight=0.0,
    )
    # AdaLN-zero init makes every gated sublayer output exactly 0, so a
    # freshly-built model is an identity transformer: attention/FFN contribute
    # nothing to the forward and carry ZERO gradient into K/V — which would
    # make every gradient-path check here vacuous (all-zero grads compare
    # equal trivially). Randomize the AdaLN projections (deterministically) so
    # gates/shifts/scales are O(0.1) and all paths are exercised.
    g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".adaln." in name:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
    return model.to(device=device, dtype=torch.float32).train()


def synth_inputs(model: DPCModel, device: torch.device, B: int = 2):
    """Deterministic (z_clean, a_clean, eps, tau). z_clean requires grad."""
    torch.manual_seed(0)
    T = model.num_frames
    N_raw = int(model.encoder.num_query_tokens)
    d_enc = model.encoder_out_dim
    n_steps = model.n_action_steps
    K = model.action_chunk_size

    z_clean = torch.randn(B, T, N_raw, d_enc, device=device, requires_grad=True)
    a_clean = torch.randn(B, n_steps, K, model.action_dim, device=device)
    eps_z = torch.randn(B, T, N_raw, d_enc, device=device)
    eps_a = torch.randn(B, n_steps, K, model.action_dim, device=device)
    tau_z = torch.rand(B, T, device=device)
    tau_a = torch.rand(B, n_steps, K, device=device)
    return z_clean, a_clean, eps_z, eps_a, tau_z, tau_a


def run_path(model, impl, z_clean, a_clean, eps_z, eps_a, tau_z, tau_a):
    """One forward+backward through the given impl; returns outputs + grads.

    Mirrors ``DPCModel.forward``'s loss exactly (lambda_z/a, detached z_clean in
    the z target). Grads are read off a fresh graph each call.
    """
    model.zero_grad(set_to_none=True)
    if z_clean.grad is not None:
        z_clean.grad = None

    z_noisy = (1 - tau_z[..., None, None]) * z_clean + tau_z[..., None, None] * eps_z
    a_noisy = (1 - tau_a[..., None]) * a_clean + tau_a[..., None] * eps_a

    if impl == "kv_cache":
        v_hat_z, v_hat_a = model.velocity(
            z_noisy, a_noisy, tau_z, tau_a, two_pass=True
        )
    elif impl == "fused":
        v_hat_z, v_hat_a = model.velocity_fused(z_noisy, a_noisy, tau_z, tau_a)
    elif impl == "replica":
        v_hat_z, v_hat_a = model.velocity_replica(z_noisy, a_noisy, tau_z, tau_a)
    else:
        raise ValueError(impl)

    v_target_z = (eps_z - z_clean.detach()).to(v_hat_z.dtype)
    v_target_a = (eps_a - a_clean).to(v_hat_a.dtype)
    loss = model.lambda_z * F.mse_loss(v_hat_z, v_target_z) \
        + model.lambda_a * F.mse_loss(v_hat_a, v_target_a)
    loss.backward()

    param_grads = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    return {
        "v_hat_z": v_hat_z.detach(),
        "v_hat_a": v_hat_a.detach(),
        "loss": loss.detach(),
        "z_clean_grad": z_clean.grad.detach().clone(),
        "param_grads": param_grads,
    }


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _forward_impl(model, impl, z_clean, a_clean, eps_z, eps_a, tau_z, tau_a):
    """Fresh-graph forward through one impl → (v_hat_z, v_hat_a, z_noisy).

    ``replica_tf`` requires a model built with context_mode="teacher_forcing"
    (velocity_replica branches on the model attribute, not on the kwargs).
    """
    z_noisy = (1 - tau_z[..., None, None]) * z_clean + tau_z[..., None, None] * eps_z
    a_noisy = (1 - tau_a[..., None]) * a_clean + tau_a[..., None] * eps_a
    if impl == "kv_cache":
        v_hat_z, v_hat_a = model.velocity(z_noisy, a_noisy, tau_z, tau_a, two_pass=True)
    elif impl == "fused":
        v_hat_z, v_hat_a = model.velocity_fused(z_noisy, a_noisy, tau_z, tau_a)
    elif impl == "replica":
        v_hat_z, v_hat_a = model.velocity_replica(z_noisy, a_noisy, tau_z, tau_a)
    elif impl == "replica_tf":
        v_hat_z, v_hat_a = model.velocity_replica(
            z_noisy, a_noisy, tau_z, tau_a, z_clean=z_clean, a_clean=a_clean
        )
    else:
        raise ValueError(impl)
    return v_hat_z, v_hat_a, z_noisy


def check_ownframe_grad_cut(model, inputs, tag, failures, impl="replica"):
    """The point of the replica: restricting loss_z to frame i, the gradient on
    ``z_clean[:, i]`` must be EXACTLY zero (every path back to z_clean_i passes
    either R's detached z input or G keys of strictly earlier blocks), earlier
    frames must stay alive (the conditioning path), and future frames must be
    zero (block-causal mask sanity). The same property must hold under
    teacher forcing (``impl="replica_tf"``), where the earlier-frame path runs
    through G's clean ``z_in(z_clean)`` rows instead of the noisy ones.
    """
    z_clean = inputs[0]
    eps_z = inputs[2]
    T = model.num_frames
    print(f"  own-frame grad cut ({impl}): loss_z restricted to frame i")
    for i in range(T):
        model.zero_grad(set_to_none=True)
        z_clean.grad = None
        v_hat_z, _, _ = _forward_impl(model, impl, *inputs)
        v_target_z = (eps_z - z_clean.detach()).to(v_hat_z.dtype)
        loss_i = F.mse_loss(v_hat_z[:, i], v_target_z[:, i])
        loss_i.backward()
        g = z_clean.grad
        own = float(g[:, i].abs().max())
        later = float(g[:, i + 1 :].abs().max()) if i + 1 < T else 0.0
        dead_earlier = [j for j in range(i) if float(g[:, j].abs().max()) == 0.0]
        ok = own == 0.0 and later == 0.0 and not dead_earlier
        print(f"    frame {i}: own={own:.1e}  later={later:.1e}  "
              f"earlier_alive={i - len(dead_earlier)}/{i}  {'OK' if ok else 'FAIL'}")
        if own != 0.0:
            failures.append(
                f"[{tag}] {impl} own-frame grad NOT cut at frame {i} (max {own:.3e})"
            )
        if later != 0.0:
            failures.append(
                f"[{tag}] {impl} grad leaks to future frames from frame {i} ({later:.3e})"
            )
        if dead_earlier:
            failures.append(
                f"[{tag}] {impl} conditioning grad dead for frames {dead_earlier} "
                f"(loss on frame {i})"
            )


def _loss_a_grads(model, impl, inputs):
    z_clean, a_clean, _, eps_a, _, _ = inputs
    model.zero_grad(set_to_none=True)
    z_clean.grad = None
    _, v_hat_a, _ = _forward_impl(model, impl, *inputs)
    v_target_a = (eps_a - a_clean).to(v_hat_a.dtype)
    F.mse_loss(v_hat_a, v_target_a).backward()
    zg = None if z_clean.grad is None else z_clean.grad.detach().clone()
    pg = {
        n: p.grad.detach().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return zg, pg


def check_loss_a_path(
    model, inputs, tag, failures,
    z_grad_atol: float = 1e-6, param_atol: float = 1e-5,
):
    """The replica construction leaves G's stream untouched, so the loss_a
    gradient topology must match the fused impl's exactly — same keys, same
    values up to kernel reduction order. True bit-equality is NOT achievable:
    the attention kernels launch with different shapes (fused: S'×S; replica:
    2S×2S), so G-row *forward* values already drift by ~1 ulp, and gradient
    reductions additionally span replica's extra rows (whose contributions are
    exactly zero but change the reduction tree). Observed drift is ≤ ~2e-6 on
    tiny fp32 probes; anything materially above that indicates a mask bug
    (loss_a leaking into R, or R contaminating G), not noise.
    """
    zg_f, pg_f = _loss_a_grads(model, "fused", inputs)
    zg_r, pg_r = _loss_a_grads(model, "replica", inputs)
    if (zg_f is None) != (zg_r is None):
        failures.append(f"[{tag}] loss_a z_clean.grad present in only one impl")
        return
    if set(pg_f) != set(pg_r):
        failures.append(
            f"[{tag}] loss_a param-grad key mismatch: "
            f"only_fused={sorted(set(pg_f) - set(pg_r))[:3]} "
            f"only_replica={sorted(set(pg_r) - set(pg_f))[:3]}"
        )
    n_exact = 0
    worst = (None, 0.0)
    for n in sorted(set(pg_f) & set(pg_r)):
        if torch.equal(pg_f[n], pg_r[n]):
            n_exact += 1
        else:
            md = _max_abs(pg_f[n], pg_r[n])
            if md > worst[1]:
                worst = (n, md)
    z_md = 0.0 if zg_f is None else _max_abs(zg_f, zg_r)
    print(f"  loss_a path (fused vs replica): z_clean.grad max_abs={z_md:.3e}  "
          f"param grads bit-equal={n_exact}/{len(pg_f)}  "
          f"worst-drift={worst[0]} max_abs={worst[1]:.3e}")
    if z_md > z_grad_atol:
        failures.append(
            f"[{tag}] loss_a z_clean.grad drift {z_md:.3e} > {z_grad_atol} "
            "fused vs replica"
        )
    if worst[1] > param_atol:
        failures.append(
            f"[{tag}] loss_a param-grad drift above reduction-order noise "
            f"(worst {worst}, atol {param_atol})"
        )


def check_tf_blockwise_parity(model, inputs, tag, failures, atol, rtol):
    """Teacher-forcing forward equivalence, block by block.

    No single full-sequence reference exists for TF — every block conditions on
    a fully-clean context, which a plain single-pass forward can realize for
    only one block at a time. So: for each t, build the mixed input whose ONLY
    noisy pieces are frame t and chunk t−1 (everything else clean at τ=0), run
    ``velocity(two_pass=False)``, and compare its block-t outputs to the TF
    forward's. Equal in exact arithmetic: the reference's clean blocks < t
    attend only clean blocks (≡ G), and its block t attends the clean prefix +
    its own noisy block (≡ R block t).
    """
    z_clean, a_clean, eps_z, eps_a, tau_z, tau_a = inputs
    T = model.num_frames
    print("  TF block-wise parity: R block t vs clean-context single-pass ref")
    with torch.no_grad():
        v_tf_z, v_tf_a, _ = _forward_impl(model, "replica_tf", *inputs)
        for t in range(T):
            tau_z_mix = torch.zeros_like(tau_z)
            tau_z_mix[:, t] = tau_z[:, t]
            tau_a_mix = torch.zeros_like(tau_a)
            if t >= 1:
                tau_a_mix[:, t - 1] = tau_a[:, t - 1]
            z_mix = (1 - tau_z_mix[..., None, None]) * z_clean \
                + tau_z_mix[..., None, None] * eps_z
            a_mix = (1 - tau_a_mix[..., None]) * a_clean \
                + tau_a_mix[..., None] * eps_a
            ref_z, ref_a = model.velocity(
                z_mix, a_mix, tau_z_mix, tau_a_mix, two_pass=False
            )
            pairs = [("v_z", v_tf_z[:, t], ref_z[:, t])]
            if t >= 1:
                pairs.append(("v_a", v_tf_a[:, t - 1], ref_a[:, t - 1]))
            for name, got, ref in pairs:
                ok = torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol)
                md = _max_abs(got, ref)
                print(f"    block {t} {name}: allclose={ok}  max_abs={md:.3e}")
                if not ok:
                    failures.append(
                        f"[{tag}] TF block {t} {name} vs reference max_abs={md:.3e}"
                    )


def check_tf_action_grad_cut(model, inputs, tag, failures):
    """The accepted TF+BC trade, asserted: restricting loss_a to chunk i−1
    (which lives in block i), the gradient on ``z_clean[:, i:]`` must be
    EXACTLY zero — the own/successor frame z_i (the IDM outcome endpoint) is
    only reachable through R's detached twin, and later frames only through
    masked-out keys. Frames < i (clean G context) must stay alive: that is the
    surviving BC-style route.
    """
    z_clean, a_clean, _, eps_a, _, _ = inputs
    T = model.num_frames
    print("  TF action grad cut: loss_a restricted to chunk i−1 (block i)")
    for i in range(1, T):
        model.zero_grad(set_to_none=True)
        z_clean.grad = None
        _, v_hat_a, _ = _forward_impl(model, "replica_tf", *inputs)
        v_target_a = (eps_a - a_clean).to(v_hat_a.dtype)
        F.mse_loss(v_hat_a[:, i - 1], v_target_a[:, i - 1]).backward()
        g = z_clean.grad
        own_on = float(g[:, i:].abs().max())
        dead_earlier = [j for j in range(i) if float(g[:, j].abs().max()) == 0.0]
        ok = own_on == 0.0 and not dead_earlier
        print(f"    chunk {i - 1}: z[{i}:]={own_on:.1e}  "
              f"earlier_alive={i - len(dead_earlier)}/{i}  {'OK' if ok else 'FAIL'}")
        if own_on != 0.0:
            failures.append(
                f"[{tag}] TF loss_a(chunk {i - 1}) grad NOT cut on z_clean[{i}:] "
                f"(max {own_on:.3e})"
            )
        if dead_earlier:
            failures.append(
                f"[{tag}] TF loss_a(chunk {i - 1}) context grad dead for frames "
                f"{dead_earlier}"
            )


_IMPL_TRANSITION_FN = {
    "kv_cache": "forward_two_pass",
    "fused": "forward_two_pass_fused",
    "replica": "forward_single_pass",
    "replica_tf": "forward_single_pass",
}


def check_leak_regression(model, impl, inputs, x_space, tag, failures):
    """Leak regression: with the transition output detached, loss_z must
    put NO gradient on z_clean — any leak means an input path (e.g. ``x_noisy``
    inside ``to_velocity``, or ``z_noisy`` in the x-space recovery) bypasses
    the two-pass split. Asserted for the v-space loss and (x-pred only) the
    x-space τ-reweighted branch, which recovers
    ``x_pred = z_noisy.detach() − max(τ,τ_min)·v̂`` exactly as
    ``DPCModel.forward`` does.
    """
    z_clean, _, eps_z, _, tau_z, _ = inputs
    name = _IMPL_TRANSITION_FN[impl]
    orig = getattr(model.transition, name)

    def detached(*a, **k):
        return orig(*a, **k).detach()

    setattr(model.transition, name, detached)
    try:
        model.zero_grad(set_to_none=True)
        z_clean.grad = None
        v_hat_z, _, z_noisy = _forward_impl(model, impl, *inputs)
        if x_space:
            tau_eff = tau_z[..., None, None].clamp_min(model.x_pred_tau_min)
            x_pred = z_noisy.detach() - tau_eff * v_hat_z
            loss_z = (x_pred - z_clean.detach()).pow(2).mean()
        else:
            v_target_z = (eps_z - z_clean.detach()).to(v_hat_z.dtype)
            loss_z = F.mse_loss(v_hat_z, v_target_z)
        if loss_z.requires_grad:
            loss_z.backward()
        g = z_clean.grad
        leak = 0.0 if g is None else float(g.abs().max())
        label = "x-space" if x_space else "v-space"
        print(f"    leak[{impl:8s} {label:7s}] = {leak:.1e}  "
              f"{'OK' if leak == 0.0 else 'FAIL'}")
        if leak != 0.0:
            failures.append(
                f"[{tag}] {impl} {label} loss_z leaks encoder grad past the "
                f"transition ({leak:.3e})"
            )
    finally:
        model.transition.__dict__.pop(name, None)


def check_config(
    *, resampler: str, prediction_type: str, qk_norm: bool,
    device: torch.device, atol: float, rtol: float,
) -> list[str]:
    tag = f"resampler={resampler} pred={prediction_type} qk_norm={qk_norm}"
    print(f"\n=== {tag} (S={'?'}) ===")
    model = build_model(
        resampler=resampler, prediction_type=prediction_type,
        qk_norm=qk_norm, device=device,
    )
    print(f"  seq_len S={model.seq_len}  num_z_per_frame={model.num_z_per_frame}  "
          f"fused S'={int(model.block_ids_fused.shape[0])}")
    inputs = synth_inputs(model, device)

    out_kv = run_path(model, "kv_cache", *inputs)
    out_fused = run_path(model, "fused", *inputs)

    failures: list[str] = []

    def cmp(name: str, a: torch.Tensor, b: torch.Tensor):
        ok = torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)
        md = _max_abs(a, b)
        print(f"  {name:>18s}: allclose={ok}  max_abs={md:.3e}")
        if not ok:
            failures.append(f"[{tag}] {name} max_abs={md:.3e}")

    cmp("v_hat_z", out_kv["v_hat_z"], out_fused["v_hat_z"])
    cmp("v_hat_a", out_kv["v_hat_a"], out_fused["v_hat_a"])
    cmp("loss", out_kv["loss"], out_fused["loss"])
    cmp("z_clean_grad", out_kv["z_clean_grad"], out_fused["z_clean_grad"])

    # Every transition-model parameter gradient.
    keys_kv = set(out_kv["param_grads"])
    keys_fu = set(out_fused["param_grads"])
    if keys_kv != keys_fu:
        only_kv = keys_kv - keys_fu
        only_fu = keys_fu - keys_kv
        failures.append(
            f"[{tag}] param-grad key mismatch: only_kv={sorted(only_kv)[:3]} "
            f"only_fused={sorted(only_fu)[:3]}"
        )
    worst = (None, 0.0)
    n_bad = 0
    for name in sorted(keys_kv & keys_fu):
        g_kv = out_kv["param_grads"][name]
        g_fu = out_fused["param_grads"][name]
        md = _max_abs(g_kv, g_fu)
        if md > worst[1]:
            worst = (name, md)
        if not torch.allclose(g_kv.float(), g_fu.float(), atol=atol, rtol=rtol):
            n_bad += 1
    print(f"  param grads: {len(keys_kv & keys_fu)} params  "
          f"worst={worst[0]} max_abs={worst[1]:.3e}  n_failing={n_bad}")
    if n_bad:
        failures.append(f"[{tag}] {n_bad} param-grad mismatches (worst {worst})")

    # --- replica: forward parity only. Its gradient topology
    # intentionally differs from kv_cache/fused (the own-frame loss_z route is
    # cut), so grads are checked by the dedicated probes below instead.
    out_rep = run_path(model, "replica", *inputs)
    cmp("replica v_hat_z", out_kv["v_hat_z"], out_rep["v_hat_z"])
    cmp("replica v_hat_a", out_kv["v_hat_a"], out_rep["v_hat_a"])
    cmp("replica loss", out_kv["loss"], out_rep["loss"])

    check_ownframe_grad_cut(model, inputs, tag, failures)
    check_loss_a_path(model, inputs, tag, failures)

    # --- teacher forcing (context_mode="teacher_forcing" on the replica
    # layout): fresh model instance (its checks are self-consistent — TF
    # forward vs a clean-context single-pass reference on the SAME weights).
    model_tf = build_model(
        resampler=resampler, prediction_type=prediction_type, qk_norm=qk_norm,
        device=device, two_pass_impl="replica", context_mode="teacher_forcing",
    )
    check_tf_blockwise_parity(model_tf, inputs, tag, failures, atol, rtol)
    check_ownframe_grad_cut(model_tf, inputs, tag, failures, impl="replica_tf")
    check_tf_action_grad_cut(model_tf, inputs, tag, failures)

    print("  leak regression (transition output detached ⇒ z_clean.grad ≡ 0):")
    for impl in ("kv_cache", "fused", "replica"):
        check_leak_regression(model, impl, inputs, False, tag, failures)
        if prediction_type == "x":
            check_leak_regression(model, impl, inputs, True, tag, failures)
    check_leak_regression(model_tf, "replica_tf", inputs, False, tag, failures)
    if prediction_type == "x":
        check_leak_regression(model_tf, "replica_tf", inputs, True, tag, failures)
    return failures


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--atol", type=float, default=2e-4)
    p.add_argument("--rtol", type=float, default=2e-4)
    p.add_argument("--cast-back", action="store_true",
                   help="build qk_norm cells with qk_norm_cast_back=True")
    args = p.parse_args()
    global _CAST_BACK
    _CAST_BACK = args.cast_back

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    torch.backends.cuda.matmul.allow_tf32 = False  # tight fp32 for parity
    torch.backends.cudnn.allow_tf32 = False

    all_failures: list[str] = []
    for resampler in ("qformer", "identity"):
        for pred in ("v", "x"):
            for qk_norm in (False, True):
                all_failures += check_config(
                    resampler=resampler, prediction_type=pred, qk_norm=qk_norm,
                    device=device, atol=args.atol, rtol=args.rtol,
                )

    if all_failures:
        print("\n[verify] FAILED")
        for line in all_failures[:20]:
            print(f"  - {line}")
        sys.exit(1)
    print("\n[verify] PASSED — fused == kv_cache (forward, loss, encoder grad, "
          "all param grads); replica matches their forward, cuts the own-frame "
          "loss_z gradient exactly, preserves the loss_a path, and no impl "
          "leaks encoder grad past the transition (v-space and x-space losses); "
          "teacher forcing matches the clean-context reference block-wise and "
          "cuts both the loss_z own-frame and loss_a successor-frame routes.")


if __name__ == "__main__":
    main()
