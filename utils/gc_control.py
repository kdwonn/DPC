"""Managed CPython garbage collection for the training loop.

CPython's automatic cyclic GC fires whenever a generation's allocation counter crosses its threshold. A gen-2
collection walks every tracked object of the process: in a dpc rank that is millions of them (the mixture dataset's
index structures, torch.compile / dynamo artifacts), long enough to stretch one forward. Each rank reaches its
threshold at its own moment, so under DDP every step waits for whichever rank happens to be collecting. Three
default-off trainer flags (configs/trainer/default.yaml) use this module:

- ``trainer.gc_freq`` N > 0: automatic GC off for the loop. :meth:`GCController.start` (right before the loop) runs a
  full collection, freezes every survivor (``gc.freeze``: the permanent generation, never scanned again) and disables
  automatic GC. :meth:`GCController.step` collects at fixed optimizer steps, the same on every rank (``global_step``
  is shared), so the pause lands in the same step everywhere: gens 0 + 1 every N steps (TorchTitan's scheme, default
  50 there). The FIRST scheduled collection after ``start`` is a full one followed by another freeze, since
  torch.compile builds its graphs in the first forward, after the pre-loop freeze. :meth:`GCController.after_eval`
  (right after ``validate``) collects the eval's garbage; the first time it also freezes, which keeps the eval-mode
  recompile's graphs out of later scans.
- ``trainer.gc_full_every`` M > 0 (needs N > 0): a full collection instead at every step that is a multiple of M.
- ``trainer.gc_stats``: a ``gc.callbacks`` hook timing every collection; :meth:`GCController.window` returns the log
  window's counts and pauses. Collections the controller did not start (automatic GC, a library's ``gc.collect``) are
  counted separately as ``auto``. Alone (N = 0) it only observes the automatic GC and changes nothing.

With every flag at its default the controller is inert: no ``gc`` call, no callback, no fork hook.

Forked children: DataLoader workers fork from the rank process and would inherit the disabled GC (non-persistent val
workers fork at every ``validate``, i.e. after ``start``). An ``os.register_at_fork`` hook re-enables GC in every child
forked while the controller is managing, and drops the stats callback there: workers keep the automatic GC they had
before this module existed (the "gc.enable() early in child processes" half of the ``gc.freeze`` recipe).

Neither touches values, RNG or data order. No torch dependency.
"""

from __future__ import annotations

import gc
import os
import time
from typing import Any

# The controller that is currently managing this process (between start() and close()), read by the fork hook in
# the child. os.register_at_fork has no unregister, so the hook is registered once and checks this instead.
_MANAGING: GCController | None = None
_FORK_HOOK_REGISTERED = False


def _after_fork_in_child() -> None:
    global _MANAGING
    ctl = _MANAGING
    if ctl is None:
        return
    _MANAGING = None
    gc.enable()
    if ctl._callback_registered:
        try:
            gc.callbacks.remove(ctl._on_gc)
        except ValueError:
            pass


def _ensure_fork_hook() -> None:
    global _FORK_HOOK_REGISTERED
    if not _FORK_HOOK_REGISTERED and hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_after_fork_in_child)
        _FORK_HOOK_REGISTERED = True


class GCController:
    """Scheduled, rank-synchronous garbage collection for the training loop (see the module docstring).

    Call order in ``Trainer.fit``: :meth:`start` once before the loop, :meth:`step` after every optimizer step,
    :meth:`after_eval` after every ``validate``, :meth:`window` at every log step, :meth:`close` after the loop.
    ``start`` / ``step`` / ``after_eval`` return a log line on the events worth one (``None`` otherwise); the
    Trainer logs it.
    """

    def __init__(self, gc_freq: int = 0, gc_full_every: int = 0, gc_stats: bool = False) -> None:
        for name, v in (("gc_freq", gc_freq), ("gc_full_every", gc_full_every)):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{name} must be an int, got {v!r}")
            if v < 0:
                raise ValueError(f"{name} must be >= 0 (0 = off), got {v}")
        if not isinstance(gc_stats, bool):
            raise ValueError(f"gc_stats must be a bool, got {gc_stats!r}")
        if gc_full_every > 0 and gc_freq == 0:
            raise ValueError(
                f"gc_full_every={gc_full_every} needs gc_freq > 0: with gc_freq 0 the automatic GC stays on and "
                "nothing schedules collections"
            )
        self.gc_freq = gc_freq
        self.gc_full_every = gc_full_every
        self.gc_stats = gc_stats
        self.managed = gc_freq > 0
        self._started = False
        self._closed = False
        self._refreeze_pending = False   # the first scheduled collection after start(): full + freeze
        self._eval_refreeze_pending = True   # the first after_eval(): collect + freeze
        self._callback_registered = False
        # Callback state: plain scalars and one preallocated list, updated in place (no container is allocated
        # inside a collection).
        self._mine = False
        self._t0 = 0.0
        self._n = [0, 0, 0]
        self._auto = 0
        self._sum_s = 0.0
        self._max_s = 0.0
        self._max_gen = -1

    @property
    def active(self) -> bool:
        return self.managed or self.gc_stats

    # ----- loop hooks ------------------------------------------------------ #

    def start(self) -> str | None:
        """Before the loop: full collect, freeze, automatic GC off (managed); register the stats hook (gc_stats)."""
        global _MANAGING
        if not self.active or self._started:
            return None
        self._started = True
        parts = []
        if self.managed:
            t = time.perf_counter()
            self._collect(2)
            gc.freeze()
            gc.disable()
            self._refreeze_pending = True
            _MANAGING = self
            _ensure_fork_hook()
            sched = f"gen-1 collect every {self.gc_freq} steps"
            sched += f", full every {self.gc_full_every}" if self.gc_full_every else ", full only at the refreezes"
            parts.append(
                f"managed: automatic GC off, {sched}; first scheduled collection and first eval: full + freeze; "
                f"pre-loop full collect {1e3 * (time.perf_counter() - t):.0f} ms, freeze count "
                f"{gc.get_freeze_count()}"
            )
        else:
            parts.append("stats only: automatic GC unchanged")
        if self.gc_stats:
            # registered after the pre-loop collect: windows hold in-loop collections only
            gc.callbacks.append(self._on_gc)
            self._callback_registered = True
            parts.append("stats on ([gc] line every log step, every rank)")
        return "[gc] " + "; ".join(parts)

    def step(self, global_step: int) -> str | None:
        """After optimizer step ``global_step`` (shared by every rank): the scheduled collection, if any."""
        if not (self.managed and self._started) or self._closed:
            return None
        full = self.gc_full_every > 0 and global_step % self.gc_full_every == 0
        if not full and global_step % self.gc_freq != 0:
            return None
        if self._refreeze_pending:
            # first scheduled collection after start(): full + freeze (the compiled graphs become permanent)
            self._refreeze_pending = False
            return self._collect_and_freeze(f"step={global_step} first scheduled collection")
        self._collect(2 if full else 1)
        return None

    def after_eval(self) -> str | None:
        """Right after ``validate``: collect the eval's garbage; the first time, freeze what survives."""
        if not (self.managed and self._started) or self._closed:
            return None
        if self._eval_refreeze_pending:
            self._eval_refreeze_pending = False
            return self._collect_and_freeze("first eval")
        self._collect(2)
        return None

    def close(self) -> None:
        """After the loop: automatic GC back on, stats hook removed. Frozen objects stay frozen."""
        global _MANAGING
        if self._closed or not self._started:
            self._closed = True
            return
        self._closed = True
        if self.managed:
            gc.enable()
            if _MANAGING is self:
                _MANAGING = None
        if self._callback_registered:
            try:
                gc.callbacks.remove(self._on_gc)
            except ValueError:
                pass
            self._callback_registered = False

    # ----- stats ----------------------------------------------------------- #

    def window(self) -> dict[str, Any] | None:
        """The log window's collections (and reset): ``n0`` / ``n1`` / ``n2`` per generation (all collections),
        ``auto`` (those the controller did not start), ``sum_ms`` / ``max_ms`` pause and ``max_gen`` (-1: none)."""
        if not self._callback_registered:
            return None
        out = {
            "n0": self._n[0], "n1": self._n[1], "n2": self._n[2], "auto": self._auto,
            "sum_ms": 1e3 * self._sum_s, "max_ms": 1e3 * self._max_s, "max_gen": self._max_gen,
        }
        self._n[0] = self._n[1] = self._n[2] = 0
        self._auto = 0
        self._sum_s = 0.0
        self._max_s = 0.0
        self._max_gen = -1
        return out

    def _on_gc(self, phase: str, info: dict) -> None:
        # Runs inside every collection: in-place updates only, never log from here.
        if phase == "start":
            self._t0 = time.perf_counter()
            return
        dt = time.perf_counter() - self._t0
        g = info["generation"]
        self._n[g] += 1
        if not self._mine:
            self._auto += 1
        self._sum_s += dt
        if dt > self._max_s:
            self._max_s = dt
            self._max_gen = g

    # ----- internals ------------------------------------------------------- #

    def _collect(self, generation: int) -> None:
        self._mine = True
        try:
            gc.collect(generation)
        finally:
            self._mine = False

    def _collect_and_freeze(self, what: str) -> str:
        before = gc.get_freeze_count()
        t = time.perf_counter()
        self._collect(2)
        gc.freeze()
        return (
            f"[gc] {what}: full collect + freeze {1e3 * (time.perf_counter() - t):.0f} ms, freeze count "
            f"{before} -> {gc.get_freeze_count()}"
        )
