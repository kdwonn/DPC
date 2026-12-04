"""Per-step diagnostics for multi-node throughput work.

Two default-off trainer flags (configs/trainer/default.yaml) use this module:

- ``trainer.phase_timers``: :class:`PhaseTimer` records CUDA events on the compute
  stream around forward / backward / optimizer of every optimizer step plus the
  matching host timestamps, and summarises them (means over the log window) on
  EVERY rank — the per-rank log files (log_rank{i}.txt) then show whether one rank
  computes slower (a straggler) or all ranks wait (communication).
- ``trainer.profile_steps``: a torch.profiler window on a few ranks, summarised in
  by :func:`profile_summary` on each profiled rank (kernel table + a timeline split of GPU time into
  NCCL kernels vs compute, their overlap and idle), with the chrome trace written next
  to the run for offline inspection.

Neither touches values, RNG or data order.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import torch


class PhaseTimer:
    """Forward / backward / optimizer timing of each optimizer step.

    GPU phases come from events on the current (compute) stream, so ``bwd`` includes
    the tail where DDP's finalize makes the compute stream wait for still-running
    bucket all-reduces (exposed communication), and ``gap`` is the GPU idle time
    between the end of one step and the start of the next (host-side work: loader,
    Python, logging). Host phases are wall time of the Python calls (kernel enqueue,
    plus any host<->device syncs inside them).
    """

    def __init__(self) -> None:
        self._steps: list[tuple[list, list[float], float, Any]] = []
        self._prev_end = None

    def start(self, data_wait_s: float) -> None:
        self._ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        self._host = [time.perf_counter()]
        self._data_wait = data_wait_s
        self._ev[0].record()

    def mark(self) -> None:
        """Call after the forward and after the backward."""
        self._ev[len(self._host)].record()
        self._host.append(time.perf_counter())

    def stop(self) -> None:
        self._ev[3].record()
        self._host.append(time.perf_counter())
        self._steps.append((self._ev, self._host, self._data_wait, self._prev_end))
        self._prev_end = self._ev[3]

    def summary(self, n_opt: int | None = None) -> str | None:
        """Per-optimizer-step means over the window since the last summary (synchronizes the
        device). Recording is per loop iteration (= per micro-step); ``n_opt`` (optimizer
        steps in the window) normalizes so that under gradient accumulation each value is
        the sum over an optimizer step's micro-steps and ``wall`` matches 1 / steps_per_sec."""
        if not self._steps:
            return None
        torch.cuda.synchronize()
        n_micro = len(self._steps)
        n = max(1, int(n_opt)) if n_opt else n_micro
        gpu = [0.0, 0.0, 0.0]
        host = [0.0, 0.0, 0.0]
        gap, n_gap, data, step_wall = 0.0, 0, 0.0, 0.0
        for ev, h, dw, prev in self._steps:
            for i in range(3):
                gpu[i] += ev[i].elapsed_time(ev[i + 1]) / 1e3
                host[i] += h[i + 1] - h[i]
            if prev is not None:
                gap += prev.elapsed_time(ev[0]) / 1e3
                n_gap += 1
            data += dw
        first, last = self._steps[0], self._steps[-1]
        step_wall = (last[1][3] - first[1][0]) / n
        self._steps = []
        gap_per_step = gap / max(1, n_gap) * n_micro / n  # mean gap x micro-steps per optimizer step
        return (
            f"gpu fwd={gpu[0] / n:.3f} bwd={gpu[1] / n:.3f} opt={gpu[2] / n:.3f} "
            f"gap={gap_per_step:.3f} | host fwd={host[0] / n:.3f} bwd={host[1] / n:.3f} "
            f"opt={host[2] / n:.3f} data={data / n:.3f} wall={step_wall:.3f} s/step "
            f"(n_opt={n} n_micro={n_micro})"
        )


def make_profiler() -> torch.profiler.profile:
    from torch.profiler import ProfilerActivity, profile

    return profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        with_stack=False,
        profile_memory=False,
    )


def _union_us(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, float("-inf")
    for s, e in sorted(intervals):
        if e <= end:
            continue
        total += e - max(s, end)
        end = e
    return total


def profile_summary(prof: torch.profiler.profile, n_steps: int, trace_path: str | None = None) -> str:
    """Kernel table + timeline split of a finished profiler window, per step.

    NCCL kernels spin while waiting for peers, so NCCL time includes waiting for a
    slower rank: read it together with the per-rank phase timers (the straggler is
    the rank with the LONGER compute and SHORTER NCCL time).
    """
    # Device KERNELS only: kineto also emits gpu_user_annotation ranges (record_function
    # spans such as DistributedDataParallel.forward, nccl:all_reduce) on the device
    # timeline; counting them would book a stream blocked at a barrier as "compute" and
    # list every collective twice.
    dev = [
        e for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA and not getattr(e, "is_user_annotation", False)
    ]
    lines = []
    if dev:
        iv_all, iv_nccl, iv_copy, iv_comp = [], [], [], []
        per_nccl: dict[str, list[float]] = defaultdict(list)
        for e in dev:
            iv = (float(e.time_range.start), float(e.time_range.end))
            iv_all.append(iv)
            name = e.name
            if "nccl" in name.lower():
                iv_nccl.append(iv)
                per_nccl[name.split("(")[0]].append(iv[1] - iv[0])
            elif name.startswith(("Memcpy", "Memset")):
                iv_copy.append(iv)
            else:
                iv_comp.append(iv)
        span = max(e for _, e in iv_all) - min(s for s, _ in iv_all)
        u_all, u_nccl, u_comp, u_copy = (_union_us(x) for x in (iv_all, iv_nccl, iv_comp, iv_copy))
        overlap = u_nccl + u_comp - _union_us(iv_nccl + iv_comp)
        k = 1e3 * max(1, n_steps)  # us -> ms per step
        lines.append(
            f"timeline per step (ms): span={span / k:.1f} busy={u_all / k:.1f} "
            f"compute={u_comp / k:.1f} nccl={u_nccl / k:.1f} nccl&compute-overlap={overlap / k:.1f} "
            f"copy={u_copy / k:.1f} idle={(span - u_all) / k:.1f}"
        )
        top = sorted(per_nccl.items(), key=lambda kv: -sum(kv[1]))[:8]
        for name, durs in top:
            lines.append(
                f"  nccl {name[:90]}: n={len(durs) / max(1, n_steps):.0f}/step "
                f"total={sum(durs) / k:.1f} ms/step mean={sum(durs) / len(durs):.0f} us"
            )
    else:
        lines.append("no device events captured")
    try:
        lines.append(
            prof.key_averages().table(sort_by="self_device_time_total", row_limit=20, max_name_column_width=70)
        )
    except Exception as e:  # table formatting is best-effort
        lines.append(f"(key_averages table failed: {e!r})")
    if trace_path:
        try:
            prof.export_chrome_trace(trace_path)
            lines.append(f"chrome trace -> {trace_path}")
        except Exception as e:
            lines.append(f"(chrome trace export failed: {e!r})")
    return "\n".join(lines)
