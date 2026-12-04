"""Numerical + speed parity check between KV-cached and full-recompute AR sampling.

Builds tiny DPCModels with a stubbed encoder (no DINO download) over the config
matrix ``block_layout ∈ {joint, z_then_a, a_then_z} × prediction_type ∈ {v, x} × qk_norm
∈ {False, True}`` (``--block_layout`` narrows it; ``--frames_per_block C --num_frames T``
checks the chunked layouts), runs
``model.sample(...)`` under both ``kv_cache=True`` and ``kv_cache=False`` for
all three modes, asserts ``allclose`` on outputs, and prints wall-clock speedup.

Also asserts the x-pred sampler invariant: for
``num_steps ∈ {16, 20, 32, 64}`` the final Euler step (where δ = τ) must emit
``z = x_pred`` exactly — this fails when ``to_velocity``'s τ clamp is not undone
in the sampler (grid points τ < x_pred_tau_min integrate with an inconsistent
step size and undershoot, silently corrupting any step-count sweep with
num_steps > 1/τ_min). Run from the repo root:

    uv run python scripts/verify_kv_cache.py                # parity + invariant + small speed
    uv run python scripts/verify_kv_cache.py --full-bench   # adds identity-scale speed
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch import nn

# Repo-root import (this script lives in scripts/, model code in models/).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.dpc import DPCModel  # noqa: E402


class StubEncoder(nn.Module):
    """Returns a fixed random [B, T, N, out_dim] tensor — no DINO needed.

    The latent is sampled once at construction and stored as a buffer; the
    forward pass consumes no RNG and is deterministic across calls. (Important:
    if forward consumed RNG, reseeding before each ``model.sample`` call would
    no longer give bitwise-identical initial noise to the cached / uncached
    paths.)
    """

    def __init__(self, T: int, N: int, out_dim: int):
        super().__init__()
        self.T = T
        self.num_query_tokens = N
        self.out_dim = out_dim
        self.register_buffer("_z", torch.randn(1, T, N, out_dim))

    def forward(self, frames_per_camera: list[torch.Tensor]) -> torch.Tensor:
        B = frames_per_camera[0].shape[0]
        return self._z.expand(B, -1, -1, -1).contiguous()


def build_model(
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    prediction_type: str = "v",
    qk_norm: bool = False,
    block_layout: str = "joint",
    frames_per_block: int = 1,
    num_frames: int = 4,
) -> DPCModel:
    T, N, K = num_frames, 8, 2
    torch.manual_seed(0)  # same encoder latent + params per (pred, qk_norm) config
    encoder = StubEncoder(T=T, N=N, out_dim=64)
    model = DPCModel(
        encoder=encoder,
        num_frames=T,
        action_chunk_size=K,
        action_dim=4,
        cameras=("cam",),
        dim=64,
        n_heads=4,
        n_layers=2,
        ffn_mult=2,
        t_emb_dim=64,
        prediction_type=prediction_type,
        x_pred_tau_min=0.05,  # matches the training configs; num_steps ≥ 20 hits the clamp band
        qk_norm=qk_norm,
        # block_layout: the decoupled layouts step z and a as separate
        # sub-blocks; pair them with replica + teacher forcing,
        # otherwise the model warns.
        block_layout=block_layout,
        # frames_per_block: C-frame chunks step together; the AR unit
        # is the chunk (partial last chunk when (T-1) % C != 0).
        frames_per_block=frames_per_block,
        **(
            dict(two_pass_impl="replica", context_mode="teacher_forcing")
            if block_layout != "joint" else {}
        ),
    )
    model = model.to(device=device, dtype=dtype).eval()
    if block_layout != "joint" or frames_per_block > 1:
        # AdaLN-zero makes a fresh transition an exact identity, under which
        # the sub-block order is invisible; re-init the zero params so the
        # decoupled parity runs test something.
        g = torch.Generator().manual_seed(123)
        with torch.no_grad():
            for prm in model.parameters():
                if prm.numel() and float(prm.abs().max()) == 0.0:
                    prm.copy_(torch.randn(prm.shape, generator=g).to(prm) * 0.02)
    return model


def make_inputs(B: int, T: int, K: int, action_dim: int, device: torch.device):
    # Encoder ignores the actual pixels (stub). Keep the dict shape valid.
    video = {"cam": torch.zeros(B, T, 3, 224, 224, device=device)}
    n_steps = T - 1
    action = torch.randn(B, n_steps * K, action_dim, device=device)
    return video, action


def parity_check(
    model: DPCModel, video, action, num_steps: int = 8,
    *, atol: float = 1e-6, rtol: float = 1e-6,
):
    """For each mode, assert kv_cache=True matches kv_cache=False (allclose).

    Determinism: ``sample`` consumes RNG only at the top (a small number of
    ``randn_like`` calls in the mode dispatch); reseeding before each call
    yields bitwise-identical noise inputs across the two paths.

    Tolerances are tight (≈ fp32 accumulation noise floor) because the two
    paths differ only in attention kernel (``flex_attention`` vs SDPA) and
    in the order in which K/V are concatenated — there is no algorithmic
    divergence to absorb. A regression here means the cached path is wrong,
    not that fp accumulation drifted.
    """
    modes = ("open_loop", "idm", "world_model")
    for mode in modes:
        torch.manual_seed(0)
        out_no = model.sample(
            video, action, mode=mode, num_steps=num_steps,
            autoregressive=True, kv_cache=False,
        )
        torch.manual_seed(0)
        out_yes = model.sample(
            video, action, mode=mode, num_steps=num_steps,
            autoregressive=True, kv_cache=True,
        )
        for key in ("z_pred", "a_pred"):
            ok = torch.allclose(out_no[key], out_yes[key], atol=atol, rtol=rtol)
            max_abs = (out_no[key] - out_yes[key]).abs().max().item()
            print(f"  {mode:12s} {key}: allclose={ok}  max_abs_diff={max_abs:.3e}")
            assert ok, (
                f"{mode} {key} mismatch (max_abs={max_abs:.3e}, "
                f"atol={atol}, rtol={rtol})"
            )


def sampler_invariant(
    model: DPCModel, video, action, *, atol: float = 1e-6,
):
    """x-pred invariant: the final Euler step (δ = τ) must emit ``z = x_pred``.

    ``x_pred`` is captured via a forward hook on ``z_head`` (whose raw output IS
    the head's clean-x prediction in x-pred mode). Checked on the non-AR path
    (one ``velocity`` call per Euler step → last capture is the last step's
    full [B, T, N, D] prediction) and on the KV-cached AR path (one ``z_head``
    call per z-carrying ``_velocity_step`` → per-CHUNK call indexing (the
    frame at frames_per_block=1): 1 prefill call, then per chunk ``num_steps``
    Euler calls + 1 τ=0 commit call, whose output is discarded and must not
    affect z; the a-only sub-steps of a decoupled layout call no z head). Only meaningful for prediction_type='x';
    num_steps ≥ 20 puts final grid points inside the τ < x_pred_tau_min clamp
    band, where a missing unclamp makes the update undershoot by O(0.1) RMS.
    """
    assert model.prediction_type == "x"
    T = model.num_frames

    captured: list[torch.Tensor] = []
    handle = model.z_head.register_forward_hook(
        lambda mod, inp, out: captured.append(out.detach().clone())
    )
    try:
        for num_steps in (16, 20, 32, 64):
            # --- non-AR path: blocks 1..T-1 share the τ grid -------------
            captured.clear()
            torch.manual_seed(0)
            out = model.sample(
                video, action, mode="world_model", num_steps=num_steps,
                autoregressive=False,
            )
            assert len(captured) == num_steps
            x_last = captured[-1]  # [B, T, N, D] at the final Euler step
            diff = (out["z_pred"][:, 1:] - x_last[:, 1:]).abs().max().item()
            print(f"  non-AR       num_steps={num_steps:2d}: "
                  f"|z_final - x_pred| = {diff:.3e}")
            assert diff < atol, (
                f"non-AR sampler invariant violated at num_steps={num_steps}: "
                f"max_abs={diff:.3e} (τ-clamp not undone in the update?)"
            )

            # --- KV-cached AR path: per-block Euler loops -----------------
            captured.clear()
            torch.manual_seed(0)
            out = model.sample(
                video, action, mode="world_model", num_steps=num_steps,
                autoregressive=True, kv_cache=True,
            )
            # calls: 1 (chunk-0 prefill) + per chunk c≥1: num_steps + 1 commit
            n_chunks = model.num_chunks
            assert len(captured) == 1 + (n_chunks - 1) * (num_steps + 1), (
                len(captured), n_chunks, num_steps
            )
            worst = 0.0
            for c in range(1, n_chunks):
                f0, f1 = model._chunk_span(c)
                last_euler = 1 + (c - 1) * (num_steps + 1) + num_steps - 1
                cap = captured[last_euler].reshape_as(out["z_pred"][:, f0:f1])
                diff = (out["z_pred"][:, f0:f1] - cap).abs().max().item()
                worst = max(worst, diff)
            print(f"  AR/kv_cache  num_steps={num_steps:2d}: "
                  f"|z_final - x_pred| = {worst:.3e}  (worst chunk)")
            assert worst < atol, (
                f"AR sampler invariant violated at num_steps={num_steps}: "
                f"max_abs={worst:.3e}"
            )
    finally:
        handle.remove()


def time_path(model: DPCModel, video, action, *, kv_cache: bool, mode: str,
              num_steps: int, repeats: int) -> float:
    device = next(model.parameters()).device
    # Warmup.
    torch.manual_seed(0)
    _ = model.sample(
        video, action, mode=mode, num_steps=num_steps,
        autoregressive=True, kv_cache=kv_cache,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        torch.manual_seed(0)
        _ = model.sample(
            video, action, mode=mode, num_steps=num_steps,
            autoregressive=True, kv_cache=kv_cache,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats


def full_bench(device: torch.device, repeats: int = 3):
    """Identity-resampler-scale speed comparison.

    The default (Q-Former) resampler emits ~16 tokens/frame so total seq_len is
    small and the per-step Python overhead dominates wall-clock — KV caching
    only matters once attention is the bottleneck. Identity resampling emits
    ``num_cameras × (image_size/patch_size)²`` tokens per frame; for
    ``dinov3_vits16`` at 224 px that is 196/cam, so a 3-cam setup pushes
    seq_len to ~5,900 — squarely in the L²-bound regime where caching wins.
    """
    T, K = 10, 3
    n_steps = T - 1

    def run(N: int, dim: int, n_layers: int, B: int, num_steps: int = 16):
        print(
            f"  N={N:3d} dim={dim} n_layers={n_layers} B={B:2d} "
            f"S={T*N + n_steps*K:5d}",
            end="  ",
            flush=True,
        )
        torch.manual_seed(0)
        encoder = StubEncoder(T=T, N=N, out_dim=384)  # dinov3_vits16 backbone dim
        model = DPCModel(
            encoder=encoder, num_frames=T, action_chunk_size=K, action_dim=8,
            cameras=("cam",), dim=dim, n_heads=8, n_layers=n_layers,
            ffn_mult=4, t_emb_dim=256,
        ).to(device).eval()
        video = {"cam": torch.zeros(B, T, 3, 224, 224, device=device)}
        action = torch.randn(B, n_steps * K, 8, device=device)

        t_no = time_path(
            model, video, action, kv_cache=False, mode="open_loop",
            num_steps=num_steps, repeats=repeats,
        )
        t_yes = time_path(
            model, video, action, kv_cache=True, mode="open_loop",
            num_steps=num_steps, repeats=repeats,
        )
        print(
            f"uncached={t_no*1e3:8.1f}ms  cached={t_yes*1e3:8.1f}ms  "
            f"speedup={t_no/t_yes:.2f}x"
        )

    run(N=196, dim=512, n_layers=8, B=1)
    run(N=196, dim=512, n_layers=8, B=4)
    run(N=588, dim=512, n_layers=8, B=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full-bench", action="store_true",
        help="After parity, also run the identity-resampler-scale speed test.",
    )
    parser.add_argument(
        "--block_layout", default="all",
        choices=("all", "joint", "z_then_a", "a_then_z"),
        help="model.block_layout to check; 'all' runs the three.",
    )
    parser.add_argument(
        "--frames_per_block", type=int, default=1,
        help="model.frames_per_block: frames per chunk block (1 = per-frame).",
    )
    parser.add_argument(
        "--num_frames", type=int, default=4,
        help="window length T of the stub model (default 4; use 7 with --frames_per_block 3).",
    )
    args = parser.parse_args()
    layouts = (
        ("joint", "z_then_a", "a_then_z") if args.block_layout == "all"
        else (args.block_layout,)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # Config matrix mirrors verify_fused_two_pass.py: cached-vs-uncached parity
    # must hold for both prediction parameterizations and with/without qk_norm.
    model = None
    for layout in layouts:
        for pred in ("v", "x"):
            for qk_norm in (False, True):
                model = build_model(
                    device, prediction_type=pred, qk_norm=qk_norm, block_layout=layout,
                    frames_per_block=args.frames_per_block, num_frames=args.num_frames,
                )
                B = 2
                torch.manual_seed(1)
                video, action = make_inputs(
                    B, T=model.num_frames, K=model.action_chunk_size,
                    action_dim=model.action_dim, device=device,
                )
                print(f"\n[parity] layout={layout} C={args.frames_per_block} T={args.num_frames} "
                      f"pred={pred} qk_norm={qk_norm}: "
                      "asserting kv_cache=True == kv_cache=False per mode")
                parity_check(model, video, action, num_steps=8)
                print("  all modes PASSED")

                if pred == "x":
                    print(f"\n[sampler invariant] layout={layout} pred=x qk_norm={qk_norm}: "
                          "final Euler step must emit z = x_pred "
                          f"(x_pred_tau_min={model.x_pred_tau_min})")
                    sampler_invariant(model, video, action)
                    print("  all step counts PASSED")

    # Speed section reuses the last (x-pred, qk_norm) model — timing is
    # config-insensitive at this scale.
    B = 2
    torch.manual_seed(1)
    video, action = make_inputs(
        B, T=model.num_frames, K=model.action_chunk_size,
        action_dim=model.action_dim, device=device,
    )
    print("\n[speed/small] num_steps=16, repeats=5  "
          "(small model — Python overhead dominates, see --full-bench)")
    for mode in ("open_loop", "idm", "world_model"):
        t_no = time_path(
            model, video, action, kv_cache=False, mode=mode,
            num_steps=16, repeats=5,
        )
        t_yes = time_path(
            model, video, action, kv_cache=True, mode=mode,
            num_steps=16, repeats=5,
        )
        speedup = t_no / t_yes if t_yes > 0 else float("inf")
        print(
            f"  {mode:12s}  uncached={t_no*1e3:7.2f}ms  "
            f"cached={t_yes*1e3:7.2f}ms  speedup={speedup:.2f}x"
        )

    if args.full_bench:
        print("\n[speed/full] identity-resampler-scale (T=10, dim=512, n_layers=8)")
        full_bench(device)


if __name__ == "__main__":
    main()
