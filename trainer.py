"""Step-based Trainer.

Owns the training loop. The accelerator, model, dataloaders, optimizer, and
scheduler must be passed in already-`prepare()`'d (this is `train.py`'s job).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from torch.optim.swa_utils import AveragedModel

from utils import checkpoint as ckpt_utils
from utils.ema import build_ema
from utils.gc_control import GCController
from utils.param_summary import print_param_table
from utils.step_profile import PhaseTimer, make_profiler, profile_summary


class Trainer:
    def __init__(
        self,
        accelerator: Accelerator,
        cfg: DictConfig,
        model: torch.nn.Module,
        train_loader,
        val_loader,
        optimizer: torch.optim.Optimizer,
        scheduler,
        logger,
        ema: AveragedModel | None = None,
        target_encoder: AveragedModel | None = None,
    ):
        self.accelerator = accelerator
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.logger = logger

        tcfg = cfg.trainer
        if tcfg.fast_dev_run:
            steps = int(tcfg.fast_dev_run_steps)
            self.max_steps = steps
            self.eval_every = steps
            self.save_every = math.inf
            self.log_every = 1
            self.log_grad_norm_every = math.inf
            self.resume = False
            self.eval_loss_num_batches = steps
            self.eval_num_batches = 1
            self.eval_num_steps = 2
            self.eval_modes_stride = 1  # always run modes in smoke test
            self.logger.warning(
                f"FAST DEV RUN: {steps} train + {steps} val iters then exit "
                "(no checkpoint, no resume)."
            )
        else:
            self.max_steps = int(tcfg.max_steps)
            self.eval_every = int(tcfg.eval_every)
            self.save_every = int(tcfg.save_every)
            self.log_every = int(tcfg.log_every)
            self.log_grad_norm_every = int(tcfg.log_grad_norm_every)
            self.resume = bool(tcfg.resume)
            self.eval_loss_num_batches = int(tcfg.eval_loss_num_batches)
            self.eval_num_batches = int(tcfg.eval_num_batches)
            self.eval_num_steps = int(tcfg.eval_num_steps)
            self.eval_modes_stride = max(1, int(tcfg.eval_modes_stride))

        self.eval_modes = list(tcfg.eval_modes) if tcfg.eval_modes else []
        # Pooled-negative eval metrics: number of coordinates of the flattened
        # (N·D) latent axis kept per batch for cross-batch pooled statistics;
        # 0 disables pooling.
        self.eval_pool_coords = int(tcfg.get("eval_pool_coords", 0) or 0)
        # Context blocks pinned clean during the evaluate_modes sample() pass.
        self.eval_n_context_blocks = int(tcfg.get("eval_n_context_blocks", 1) or 1)
        # bf16 autocast around the evaluate_modes sample() pass (false = fp32).
        self.eval_sample_bf16 = bool(tcfg.get("eval_sample_bf16", False))
        # Extra sample() kwargs for the evaluate_modes pass: grid and schedule
        # knobs (tau_grid, tau_grid_a, tau_shift_alpha_a, denoise_*). Empty =
        # the model's own defaults, which follow the training samplers.
        esk = tcfg.get("eval_sample_kwargs", None)
        self.eval_sample_kwargs = dict(OmegaConf.to_container(esk, resolve=True)) if esk else {}
        # Pass the batch's per-dim action mask to sample(), so masked action
        # dims follow their forward-process path instead of being sampled.
        self.eval_pin_masked_actions = bool(tcfg.get("eval_pin_masked_actions", True))

        self.max_grad_norm = float(tcfg.max_grad_norm) if tcfg.max_grad_norm else None
        self.use_ema = bool(tcfg.use_ema)
        self.ema_decay = float(tcfg.ema_decay)
        # EMA target encoder: None = off; see configs/trainer/default.yaml.
        ted = tcfg.get("target_encoder_decay", None)
        self.target_encoder_decay = None if ted is None else float(ted)
        self.single_sample_overfit = bool(tcfg.get("single_sample_overfit", False))
        # Gram anchoring (model.gram_anchor_weight > 0): the anchor is a copy
        # of the target encoder ξ made after auto-resume and re-copied every
        # gram_anchor_every optimizer steps, at most gram_anchor_max_updates
        # times (null = unlimited). See fit().
        self.gram_anchor_every = int(tcfg.get("gram_anchor_every", 10000))
        gmu = tcfg.get("gram_anchor_max_updates", None)
        self.gram_anchor_max_updates = None if gmu is None else int(gmu)
        self._gram_updates = 0
        self._gram_on = False  # set by _setup_gram_anchor (fit)
        # train/backbone_grad_norm (encoder.backbone params, read after
        # backward and BEFORE clipping) on log steps; default off.
        self.log_backbone_grad_norm = bool(tcfg.get("log_backbone_grad_norm", False))
        self._backbone_grad_norm: float | None = None
        self.output_dir = "."  # Hydra has chdir'd into the run dir already
        # Monitors, both default off. grad_assertions: check in the first
        # optimizer steps that the backbone gradient exists when the backbone
        # is trained and is absent when it is frozen; read BEFORE zero_grad
        # (train/grad_norm reads after set_to_none and is always 0.0).
        # cka_monitor: linear CKA of current-vs-initial backbone features on a
        # fixed probe batch, logged every validate().
        self.grad_assertions = bool(tcfg.get("grad_assertions", False))
        self.cka_monitor = bool(tcfg.get("cka_monitor", False))
        # Multi-node diagnostics (all default off, see
        # configs/trainer/default.yaml). phase_timers: per-rank forward /
        # backward / optimizer timing in every rank's log file. profile_steps
        # [a, b]: torch.profiler over optimizer steps a+1..b on profile_ranks
        # (null = local rank 0 of each node), summarised in the rank's log.
        # debug_skip_grad_sync: no DDP all-reduce at all (a no-op comm hook
        # registered in train.py), a throughput probe only, because ranks then
        # train diverging models.
        self.phase_timers = bool(tcfg.get("phase_timers", False))
        ps = tcfg.get("profile_steps", None)
        self.profile_steps = (int(ps[0]), int(ps[1])) if ps else None
        pr = tcfg.get("profile_ranks", None)
        self.profile_this_rank = self.profile_steps is not None and (
            accelerator.local_process_index == 0 if pr is None else accelerator.process_index in set(pr)
        )
        self.debug_skip_grad_sync = bool(tcfg.get("debug_skip_grad_sync", False))
        if self.debug_skip_grad_sync:
            self.logger.warning(
                "debug_skip_grad_sync=true: NO gradient all-reduce — ranks train diverging "
                "models (throughput probe only)."
            )
        # Managed GC (all default off = the interpreter's automatic GC).
        # Automatic gen-2 collections start at a different moment on each rank,
        # and under DDP every step waits for the rank that is collecting.
        # gc_freq N: automatic GC off in the loop, collections at fixed steps
        # (the same step on every rank); gc_full_every M: a full collection
        # every M steps; gc_stats: per-rank [gc] line + train/gc_* every log
        # window. The controller gets the raw config values and rejects a wrong
        # type, so a typo cannot turn into a different setting.
        self.gc_ctl = GCController(
            gc_freq=tcfg.get("gc_freq", 0),
            gc_full_every=tcfg.get("gc_full_every", 0),
            gc_stats=tcfg.get("gc_stats", False),
        )
        # Startup batch visuals: one PNG per loader in the run dir showing what
        # this run trains/validates on. Main-process only, never fatal.
        self.save_batch_visual = bool(tcfg.get("save_batch_visual", True))
        # During-run val visuals: at every evaluate_modes pass, render one
        # world_model sample of the first val batch (clip _val_visual_clip).
        # Identity-resampler models get val_visuals/pca_groups_step*.png (PC
        # 1-3 / 4-6 / 7-9 of z_clean vs the generated z_pred per camera on one
        # pooled basis) and the position-removed version of that panel,
        # val_visuals/pca_groups_posremoved_step*.png. Single-camera models also
        # get val_visuals/step*.png (video + PCA on the frame-0 basis). All are
        # pushed to W&B as images when enabled.
        self.save_val_visual = bool(tcfg.get("save_val_visual", True))
        # Val-visual clip set (default 1 = the rotating clip alone): n > 1 =
        # every recurring val visual also renders clips 0 .. min(n, B) - 1 of
        # the same captured batch under val_visuals/step{N}/, on disk only.
        # Raw config value: an int >= 1.
        self.val_visual_clips = tcfg.get("val_visual_clips", 1)
        if (isinstance(self.val_visual_clips, bool) or not isinstance(self.val_visual_clips, int)
                or self.val_visual_clips < 1):
            raise ValueError(f"trainer.val_visual_clips must be an int >= 1, got {self.val_visual_clips!r}")
        # Step-0 eval (default off): one validate(0) on every rank before the
        # first train step of a start from step 0. It gives the untrained
        # baseline of every val/* metric and the val-visual anchor set (every
        # clip of the captured batch under val_visuals/anchor/). Never on a
        # resume from a checkpoint and never under fast_dev_run.
        self.eval_at_start = bool(tcfg.get("eval_at_start", False)) and not tcfg.fast_dev_run
        # 0 = step-1 connectivity check pending; 1 = nonzero-norm poll
        # running (e2e only); 2 = done.
        self._grad_assert_phase = 0
        self._grad_assert_polls = 0
        self._task_grad_norm: float | None = None
        self._cka_ref: torch.Tensor | None = None
        self._cka_probe: Any = None
        # "jump" eval mode: log the skip notice at most once per run when the
        # model has no skip head, instead of at every evaluate_modes() call.
        self._jump_skip_logged = False
        # Per-tap RMS/CKA monitor alongside the backbone-level signal above.
        # Populated by _setup_cka only when the encoder has feature_layers set;
        # otherwise it stays empty and the eval-time block below is a no-op.
        self._tap_layers: tuple[int, ...] = ()
        self._tap_ref: list[torch.Tensor] | None = None

        # Preferred path: train.py builds the EMA from the pristine model
        # BEFORE accelerator.prepare and passes it in. A deepcopy taken after
        # prepare (the fallback below) has exact parameter values but produces
        # corrupt forwards under bf16, so the fallback is only for callers that
        # construct Trainer directly with mixed_precision=no.
        self.ema: AveragedModel | None = ema if self.use_ema else None
        if self.use_ema and self.ema is None:
            unwrapped = self.accelerator.unwrap_model(self.model)
            self.ema = build_ema(unwrapped, decay=self.ema_decay, device=self.accelerator.device)
        if self.ema is not None:
            # Include EMA in `accelerator.save_state` / `load_state` so it
            # survives checkpoint/resume cycles.
            self.accelerator.register_for_checkpointing(self.ema)

        # EMA target encoder ξ: same build / update / save rules as the model
        # EMA above. train.py builds it from the pristine encoder before prepare
        # and passes it in; the post-prepare fallback is only for callers that
        # construct Trainer directly. Registered for checkpointing AFTER the
        # model EMA, so with use_ema=true the model EMA stays
        # custom_checkpoint_0.pkl (serving --ema); with use_ema=false ξ IS
        # custom_checkpoint_0.pkl and --ema must not be used on that run.
        if target_encoder is not None and self.target_encoder_decay is None:
            raise ValueError("a target_encoder was passed but trainer.target_encoder_decay is null")
        self.target_encoder: AveragedModel | None = None
        if self.target_encoder_decay is not None:
            self.target_encoder = target_encoder
            if self.target_encoder is None:
                from utils.ema import build_target_encoder

                self.target_encoder = build_target_encoder(
                    self.accelerator.unwrap_model(self.model).encoder,
                    decay=self.target_encoder_decay,
                    device=self.accelerator.device,
                )
            # Idempotent when train.py already attached the same object.
            self.accelerator.unwrap_model(self.model).set_target_encoder(self.target_encoder)
            self.accelerator.register_for_checkpointing(self.target_encoder)

    def fit(self) -> None:
        if self.single_sample_overfit:
            self._setup_single_sample_overfit()
        self._print_param_table()

        start_step = 0
        if self.resume:
            start_step = ckpt_utils.auto_resume(self.accelerator, self.output_dir, logger=self.logger)
        self._setup_gram_anchor(start_step)
        if self.cka_monitor:
            self._setup_cka(start_step)
        if self.save_batch_visual:
            self._save_batch_visuals()

        self.logger.info(f"Starting training: step {start_step} -> {self.max_steps}")
        self.model.train()
        if self.eval_at_start and start_step == 0 and self.val_loader is not None:
            # every rank (validate gathers); before the managed GC's start(),
            # whose collect + freeze then covers the eval path too
            self.logger.info("[eval_at_start] step-0 eval: untrained baseline + val-visual anchor set")
            self.validate(0)
        # Managed GC: full collect + freeze + automatic GC off, here (after the
        # startup passes over the loaders and the step-0 eval, before the first
        # window's clock).
        msg = self.gc_ctl.start()
        if msg:
            self.logger.info(msg)

        train_iter = self._infinite(self.train_loader)
        # On-device accumulator: a per-micro-step `loss.item()` would force a
        # full host sync every step. Accumulate on device and sync once per log
        # window.
        running_loss = torch.zeros((), device=self.accelerator.device)
        running_metrics: dict[str, torch.Tensor] = {}
        running_micro = 0
        sync_count = 0
        t0 = time.time()
        # Wall time spent waiting on the loader (next(train_iter)) within the
        # log window, logged as train/data_wait_frac: ~0 when the loader keeps
        # up, and it grows toward 1 when the loader is the bottleneck.
        data_wait = 0.0
        global_step = start_step
        timer = PhaseTimer() if self.phase_timers else None
        prof = None

        while global_step < self.max_steps:
            if self.profile_this_rank and prof is None and global_step == self.profile_steps[0]:
                prof = make_profiler()
                prof.__enter__()
            t_wait = time.perf_counter()
            batch = next(train_iter)
            step_wait = time.perf_counter() - t_wait
            data_wait += step_wait
            if timer is not None:
                timer.start(step_wait)
            with self.accelerator.accumulate(self.model):
                loss, metrics = self._compute_loss(batch, return_metrics=True)
                if timer is not None:
                    timer.mark()
                self.accelerator.backward(loss)
                if timer is not None:
                    timer.mark()

                if (
                    self.log_backbone_grad_norm
                    and self.accelerator.sync_gradients
                    and (global_step + 1) % self.log_every == 0
                ):
                    self._stash_backbone_grad_norm()
                if self.max_grad_norm is not None and self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                # Grad reads must happen HERE, before zero_grad(set_to_none).
                if self.accelerator.sync_gradients:
                    if self._grad_assert_phase < 2:
                        self._assert_first_step_grads()
                    self._stash_task_grad_norm()

                self.optimizer.step()
                # step_scheduler_with_optimizer=False (train.py) makes this a
                # raw step, so gate it: once per OPTIMIZER step, not per
                # accumulation micro-step.
                if self.accelerator.sync_gradients:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
            if timer is not None:
                timer.stop()

            running_loss += loss.detach().float()
            for k, v in metrics.items():
                running_metrics[k] = running_metrics.get(k, 0.0) + v.detach().float()
            running_micro += 1

            if self.accelerator.sync_gradients:
                if self.ema is not None:
                    self.ema.update_parameters(self.accelerator.unwrap_model(self.model))
                if self.target_encoder is not None:
                    self.target_encoder.update_parameters(
                        self.accelerator.unwrap_model(self.model).encoder
                    )

                global_step += 1
                sync_count += 1
                if (
                    self._gram_on
                    and global_step % self.gram_anchor_every == 0
                    and (self.gram_anchor_max_updates is None or self._gram_updates < self.gram_anchor_max_updates)
                ):
                    # after this step's ξ update, before its eval / save: a
                    # resume from checkpoint-<this step> re-copies the same ξ
                    self.accelerator.unwrap_model(self.model).refresh_gram_anchor(self.target_encoder.module)
                    self._gram_updates += 1
                    self.logger.info(
                        f"[gram] step={global_step} anchor <- ξ (update {self._gram_updates}"
                        f"{'' if self.gram_anchor_max_updates is None else f' of {self.gram_anchor_max_updates}'})"
                    )
                # the scheduled collection: every rank at the same global_step
                msg = self.gc_ctl.step(global_step)
                if msg:
                    self.logger.info(msg)
                if prof is not None and global_step >= self.profile_steps[1]:
                    prof.__exit__(None, None, None)
                    a, b = self.profile_steps
                    os.makedirs(os.path.join(self.output_dir, "profile"), exist_ok=True)
                    trace = os.path.join(
                        self.output_dir, "profile", f"rank{self.accelerator.process_index}_steps{a + 1}-{b}.json.gz"
                    )
                    self.logger.info(
                        f"[profile] rank={self.accelerator.process_index} steps {a + 1}..{b}\n"
                        + profile_summary(prof, b - a, trace)
                    )
                    prof = None

                if global_step % self.log_every == 0:
                    avg_loss = (running_loss / max(1, running_micro)).item()
                    elapsed = time.time() - t0
                    sps = sync_count / max(elapsed, 1e-9)
                    lr = self.scheduler.get_last_lr()[0]
                    metric_avgs = {
                        k: (v / max(1, running_micro)).item()
                        for k, v in running_metrics.items()
                    }
                    extra = "".join(f" {k}={val:.4f}" for k, val in metric_avgs.items())
                    wait_frac = data_wait / max(elapsed, 1e-9)
                    self.logger.info(
                        f"step={global_step:>7d} loss={avg_loss:.4f}{extra} "
                        f"lr={lr:.2e} steps/s={sps:.2f} data_wait={wait_frac:.2f}"
                    )
                    if timer is not None:
                        phases = timer.summary(n_opt=sync_count)
                        if phases:
                            # every rank: non-main ranks log to log_rank{i}.txt only
                            self.logger.info(
                                f"[phase] rank={self.accelerator.process_index} step={global_step} {phases}"
                            )
                    gcw = self.gc_ctl.window()
                    if gcw is not None:
                        # every rank, like [phase]: n0/n1/n2 = collections per
                        # generation, auto = not started by the controller
                        self.logger.info(
                            f"[gc] rank={self.accelerator.process_index} step={global_step} "
                            f"n0={gcw['n0']} n1={gcw['n1']} n2={gcw['n2']} auto={gcw['auto']} "
                            f"sum_ms={gcw['sum_ms']:.1f} max_ms={gcw['max_ms']:.1f} max_gen={gcw['max_gen']}"
                        )
                    log_payload = {
                        "train/loss": avg_loss,
                        "train/lr": lr,
                        "train/steps_per_sec": sps,
                        "train/data_wait_frac": wait_frac,
                        **{f"train/{k}": val for k, val in metric_avgs.items()},
                    }
                    if self._backbone_grad_norm is not None:
                        log_payload["train/backbone_grad_norm"] = self._backbone_grad_norm
                        self._backbone_grad_norm = None
                    if self._task_grad_norm is not None:
                        # Task-head gradient norm, read before zero_grad.
                        log_payload["train/task_head_grad_norm"] = self._task_grad_norm
                    if gcw is not None and self.accelerator.is_main_process:
                        log_payload["train/gc_pause_sum_ms"] = gcw["sum_ms"]
                        log_payload["train/gc_pause_max_ms"] = gcw["max_ms"]
                        log_payload["train/gc_collections"] = gcw["n0"] + gcw["n1"] + gcw["n2"]
                    self.accelerator.log(log_payload, step=global_step)
                    running_loss = torch.zeros((), device=self.accelerator.device)
                    running_metrics = {}
                    running_micro = 0
                    sync_count = 0
                    data_wait = 0.0
                    t0 = time.time()

                if (
                    self.log_grad_norm_every != math.inf
                    and global_step % self.log_grad_norm_every == 0
                    and self.accelerator.is_main_process
                ):
                    self._log_grad_norm(global_step)

                if global_step % self.eval_every == 0 and self.val_loader is not None:
                    self.validate(global_step)
                    # the eval's garbage (recompile, CKA, val workers); the
                    # first time also freezes what survives
                    msg = self.gc_ctl.after_eval()
                    if msg:
                        self.logger.info(msg)

                if global_step % self.save_every == 0:
                    ckpt_utils.save_checkpoint(
                        self.accelerator, self.output_dir, global_step, logger=self.logger
                    )
                    self.accelerator.wait_for_everyone()

        self.logger.info("Training complete.")
        self.gc_ctl.close()
        self.accelerator.end_training()

    @torch.no_grad()
    def validate(self, global_step: int) -> None:
        self.model.eval()

        # Primary validation always runs on the raw model: with a decay close
        # to 1 the EMA is still mostly random init for a long time. The EMA gets
        # a shadow loss pass on the same batches instead, logged under
        # ``val_ema/``.
        if self.ema is not None:
            self.ema.eval()

        max_batches = self.eval_loss_num_batches
        device = self.accelerator.device

        # The val loader is an IterableDataset sharded per-(rank, worker), so
        # ranks can produce different batch counts. Accumulate sum/count
        # locally and do a single gather at the end — the end-of-loop gather
        # is itself a sync point, so uneven loop tails are fine. Forward in
        # eval+no_grad doesn't trigger any DDP collectives, so there is no
        # per-step collective that could desync.
        local_sum = torch.zeros((), device=device)
        local_count = torch.zeros((), device=device, dtype=torch.int64)
        metric_sums: dict[str, torch.Tensor] = {}
        ema_sums: dict[str, torch.Tensor] = {}
        n_local = 0
        # Per-source val loss (mixture loaders): the loader groups val batches
        # so each carries ONE dataset_index; bucket the batch loss by it and
        # gather fixed-size [n_sources] sums at the end (one collective).
        src_names = list(getattr(getattr(self.val_loader, "dataset", None), "names", []) or [])
        src_sum = torch.zeros(len(src_names), device=device)
        src_cnt = torch.zeros(len(src_names), device=device)
        first_batch = None
        for i, batch in enumerate(self.val_loader):
            if i >= max_batches:
                break
            if i == 0:
                first_batch = batch
            loss, metrics = self._compute_loss(
                batch, model=self.model, return_metrics=True
            )
            local_sum += loss.detach().float()
            local_count += 1
            n_local += 1
            if src_names and isinstance(batch, dict) and "dataset_index" in batch:
                di = batch["dataset_index"]
                if int(di.min()) == int(di.max()) and 0 <= int(di[0]) < len(src_names):
                    src_sum[int(di[0])] += loss.detach().float()
                    src_cnt[int(di[0])] += 1
            for k, v in metrics.items():
                metric_sums[k] = metric_sums.get(k, 0.0) + v.detach().float()
            if self.ema is not None:
                ema_loss, ema_metrics = self._compute_loss(
                    batch, model=self.ema, return_metrics=True
                )
                ema_sums["loss"] = ema_sums.get("loss", 0.0) + ema_loss.detach().float()
                for k, v in ema_metrics.items():
                    ema_sums[k] = ema_sums.get(k, 0.0) + v.detach().float()

        global_sum = self.accelerator.gather(local_sum.unsqueeze(0)).sum()
        global_count = self.accelerator.gather(local_count.unsqueeze(0)).sum()
        n = int(global_count.item())
        avg = float((global_sum / global_count.clamp_min(1)).item())

        # Per-component diagnostics (loss_z/loss_a/sigreg/...) are reported as the
        # main-process local mean — a cheap health signal — whereas val/loss above
        # is the gathered global mean. Keeping them ungathered avoids a per-key
        # collective that would desync on ranks whose val shard yielded a
        # different batch count (the loader is sharded per (rank, worker)).
        payload: dict[str, float] = {"val/loss": avg}
        if src_names:
            g_sum = self.accelerator.gather(src_sum.unsqueeze(0)).sum(0)
            g_cnt = self.accelerator.gather(src_cnt.unsqueeze(0)).sum(0)
            src_parts = []
            for j, name in enumerate(src_names):
                if g_cnt[j] > 0:
                    v = float((g_sum[j] / g_cnt[j]).item())
                    payload[f"val_src/{name}"] = v
                    src_parts.append(f"{name}={v:.3f}")
            if src_parts:
                self.logger.info(f"[val-src] step={global_step} " + " ".join(src_parts))
        extra_parts: list[str] = []
        for k in sorted(metric_sums):
            val_k = float((metric_sums[k] / max(1, n_local)).item())
            payload[f"val/{k}"] = val_k
            extra_parts.append(f"{k}={val_k:.4f}")
        extra = (" " + " ".join(extra_parts)) if extra_parts else ""
        self.logger.info(f"[val] step={global_step} loss={avg:.4f}{extra} ({n} batches)")
        if ema_sums:
            ema_parts = []
            for k in sorted(ema_sums):
                val_k = float((ema_sums[k] / max(1, n_local)).item())
                payload[f"val_ema/{k}"] = val_k
                ema_parts.append(f"{k}={val_k:.4f}")
            self.logger.info(f"[val-ema] step={global_step} {' '.join(ema_parts)}")
        if self.cka_monitor and self._cka_ref is not None:
            from utils.cka import linear_cka

            cka = float(linear_cka(self._cka_features(), self._cka_ref).item())
            payload["val/backbone_cka"] = cka
            self.logger.info(f"[cka] step={global_step} backbone_cka={cka:.4f}")
            if self._tap_ref is not None:
                tap_feats = self._tap_features()
                tap_parts = []
                pooled_sum = None
                for layer, feat, ref in zip(self._tap_layers, tap_feats, self._tap_ref):
                    tap_rms = float(feat.pow(2).mean().sqrt().item())
                    tap_cka = float(linear_cka(feat, ref).item())
                    payload[f"val/tap_rms_l{layer}"] = tap_rms
                    payload[f"val/tap_cka_l{layer}"] = tap_cka
                    tap_parts.append(f"l{layer}_rms={tap_rms:.4f} l{layer}_cka={tap_cka:.4f}")
                    pooled_sum = feat if pooled_sum is None else pooled_sum + feat
                pooled_mean = pooled_sum / len(tap_feats)
                payload["val/tap_rms_mean"] = float(pooled_mean.pow(2).mean().sqrt().item())
                self.logger.info(f"[cka] step={global_step} " + " ".join(tap_parts))
        self.accelerator.log(payload, step=global_step)

        # Mode evaluator is much heavier than the loss pass (eval_num_steps
        # Euler integrations per batch). In fast_dev_run we always run it so
        # the smoke test exercises the path; otherwise gate on the stride.
        if self.eval_modes:
            modes_period = self.eval_every * self.eval_modes_stride
            if self.cfg.trainer.fast_dev_run or global_step % modes_period == 0:
                self.evaluate_modes(global_step, self.model)

        # Decoder rounds (models/zdec VideoDecoder.val_decode): sample + VAE-decode a few clips of each rank's first
        # val batch; PSNR / cycle error averaged over ranks, the filmstrip written by rank 0.
        if first_batch is not None and callable(getattr(self.accelerator.unwrap_model(self.model), "val_decode", None)):
            self._val_decode(first_batch, global_step)

        self.model.train()

    def _val_decode(self, batch: Any, global_step: int) -> None:
        import os

        unwrapped = self.accelerator.unwrap_model(self.model)
        out_dir = os.path.join(self.output_dir, "val_decode") if self.accelerator.is_main_process else None
        metrics = unwrapped.val_decode(batch, global_step=global_step, out_dir=out_dir)
        keys = sorted(metrics)
        vals = torch.tensor([metrics[k] for k in keys], device=self.accelerator.device, dtype=torch.float32)
        vals = self.accelerator.gather(vals.unsqueeze(0)).mean(0)
        payload = {f"val/{k}": float(v) for k, v in zip(keys, vals.tolist())}
        self.accelerator.log(payload, step=global_step)
        self.logger.info(f"[val-decode] step={global_step} " + " ".join(f"{k}={payload['val/' + k]:.4f}" for k in keys))

    @torch.no_grad()
    def evaluate_modes(
        self, global_step: int, eval_model: torch.nn.Module
    ) -> None:
        """Sample-based validation: IDM, world-model, and/or open-loop modes.

        Each mode runs the flow-matching Euler sampler with one or both
        modalities frozen at clean ground truth, then reports per-modality
        distance metrics. Run only on the first ``eval_num_batches`` of the
        val loader to keep cost bounded.

        With ``eval_pool_coords > 0`` a fixed random coordinate subsample of
        every batch's latents is kept (fp16 on CPU) and pooled statistics are
        computed once after the loop: contrastive ratios with negatives drawn
        across ALL eval batches (per-batch negatives are near-duplicates that
        compress ratios toward 1 and make them batch-size dependent), a
        per-frame-horizon ratio profile, oracle reference rows, and the
        oracle-relative gate ``gate_vs_copy_prev``. Distributed: pools are
        per-rank and the logged value is the gather().mean() of per-rank pooled
        ratios, not a global pool.

        ``"jump"`` is not a sampler mode of its own: it calls
        ``sample(mode="world_model", n_context_blocks=H, jump_k=T-1-H)``
        (H = ``eval_n_context_blocks``, T = the window length), a single
        skip-head jump straight to the last frame instead of the
        autoregressive rollout. It reports ONLY last-frame metrics
        (``z_rms_last`` and its baselines), never the full ``_mode_metrics``
        set, the pooled/contrastive machinery, or the visual capture. Skipped
        (logged once) when the model has no skip head (``skip_head == "none"``
        or absent). The same last-frame metrics are also computed for
        ``"world_model"`` whenever that mode runs, so the two rollouts of one
        checkpoint can be compared at every val pass.
        checkpoint are paired at every val pass regardless of whether
        ``"jump"`` itself ran.
        """
        unwrapped = self.accelerator.unwrap_model(eval_model)
        if isinstance(unwrapped, AveragedModel):
            # AveragedModel only forwards forward(); custom methods like
            # .sample live on .module, which holds the EMA weights.
            unwrapped = unwrapped.module
        skip_head = getattr(unwrapped, "skip_head", "none")
        # The action_seq and k_only heads are train-only auxiliary heads
        # (sample(jump_k) refuses them): treated like no skip head here.
        skip_cond_type = getattr(unwrapped, "skip_cond_type", "composed")
        run_jump = (
            "jump" in self.eval_modes and skip_head != "none"
            and skip_cond_type not in ("action_seq", "k_only")
        )
        if "jump" in self.eval_modes and not run_jump and not self._jump_skip_logged:
            self.logger.info(
                f"[val] eval_modes includes 'jump' but model.skip_head={skip_head!r} "
                f"/ model.skip_cond_type={skip_cond_type!r} — skipping jump mode."
            )
            self._jump_skip_logged = True

        sums: dict[str, dict[str, torch.Tensor]] = {m: {} for m in self.eval_modes}
        counts: dict[str, int] = {m: 0 for m in self.eval_modes}
        vis_capture: tuple | None = None

        pool_on = self.eval_pool_coords > 0
        coords: torch.Tensor | None = None
        pool_clean: list[torch.Tensor] = []  # z_clean[:, 1:]  → [B, T-1, C]
        pool_prev: list[torch.Tensor] = []   # z_clean[:, :-1] → [B, T-1, C]
        pool_pred: list[torch.Tensor] = []   # world_model z_pred[:, 1:]

        for i, batch in enumerate(self.val_loader):
            if i >= self.eval_num_batches:
                break
            # Once-per-batch z_clean capture for the pooled machinery. It is a
            # latch, NOT "mode == eval_modes[0]": the "jump" branch below
            # `continue`s before the pooled block, so keying on the first
            # listed mode would leave every pooled/oracle/gate row empty
            # under eval_modes=[jump, ...].
            pooled_this_batch = False
            # Per-DIM live mask [B, D] for sample(action_mask=...): the
            # loader's [B, L, D] mask also marks padded tail rows, which the
            # sampler must not pin — a dim is live if any row supervises it.
            eval_dim_mask = None
            if self.eval_pin_masked_actions and batch.get("action_mask") is not None:
                eval_dim_mask = batch["action_mask"].any(dim=1)
            for mode in self.eval_modes:
                if mode == "jump":
                    if not run_jump:
                        continue  # logged once above; counts[mode] stays 0
                    # T-1-H: the largest jump that still lands on the last
                    # window frame with n_context_blocks=H context blocks.
                    T = unwrapped.num_frames  # latent frames (== raw frames unless the encoder pools)
                    H = self.eval_n_context_blocks
                    with torch.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=self.eval_sample_bf16
                    ):
                        out = unwrapped.sample(
                            video=batch["video"],
                            action=batch.get("action"),
                            state=batch.get("state"),
                            mode="world_model",
                            num_steps=self.eval_num_steps,
                            n_context_blocks=H,
                            jump_k=T - 1 - H,
                            **self.eval_sample_kwargs,
                        )
                    metrics = self._last_frame_metrics(out, H)
                    for k, v in metrics.items():
                        sums[mode][k] = sums[mode].get(k, torch.zeros_like(v)) + v
                    counts[mode] += 1
                    # No _mode_metrics, no pooled/contrastive machinery, no
                    # visual capture for jump — it is a last-frame-only probe.
                    continue

                # eval_sample_bf16: run the mode-sampler under bf16 autocast,
                # like training, the val loss pass and the benchmarks.
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=self.eval_sample_bf16
                ):
                    out = unwrapped.sample(
                        video=batch["video"],
                        action=batch.get("action"),
                        state=batch.get("state"),
                        mode=mode,
                        num_steps=self.eval_num_steps,
                        n_context_blocks=self.eval_n_context_blocks,
                        # Language-conditioned models (lang_cond=adaln)
                        # must see the instruction here too, or the val
                        # modes would score the null-embedding model.
                        lang_pooled=batch.get("lang_pooled"),
                        lang_valid=batch.get("lang_valid"),
                        lang_tokens=batch.get("lang_tokens"),
                        lang_mask=batch.get("lang_mask"),
                        # Proprio token (lang_proprio_dim > 0): sample()
                        # raises without it; its live-dim mask likewise under
                        # model.lang_proprio_mask (ignored otherwise).
                        lang_proprio=batch.get("lang_proprio"),
                        lang_proprio_mask=batch.get("lang_proprio_mask"),
                        action_mask=eval_dim_mask if mode != "world_model" else None,
                        **self.eval_sample_kwargs,
                    )
                metrics = self._mode_metrics(
                    out, mode, action_mask=batch.get("action_mask")
                )
                if mode == "world_model":
                    # Paired against the "jump" mode above at every val,
                    # whether or not "jump" itself ran this pass.
                    metrics.update(
                        self._last_frame_metrics(out, self.eval_n_context_blocks)
                    )
                for k, v in metrics.items():
                    sums[mode][k] = sums[mode].get(k, torch.zeros_like(v)) + v
                counts[mode] += 1

                if (
                    vis_capture is None
                    and mode == "world_model"
                    and self.save_val_visual
                    and self.accelerator.is_main_process
                ):
                    vis_capture = (batch, out)

                if pool_on and out["z_clean"].shape[1] > 1:
                    if coords is None:
                        # Fixed seed ⇒ same coordinate subset for every batch,
                        # eval pass, and run — pooled curves are comparable
                        # across steps and runs. RMS over a fixed random coord
                        # subset is an unbiased estimator of the full RMS.
                        nd = out["z_clean"].shape[2] * out["z_clean"].shape[3]
                        g = torch.Generator().manual_seed(0)
                        coords = torch.randperm(nd, generator=g)[
                            : self.eval_pool_coords
                        ].to(out["z_clean"].device)
                    if not pooled_this_batch:
                        # z_clean is identical across modes (same batch, same
                        # deterministic encoder) — store once per batch.
                        pooled_this_batch = True
                        pool_clean.append(
                            self._coord_subsample(out["z_clean"][:, 1:], coords)
                        )
                        pool_prev.append(
                            self._coord_subsample(out["z_clean"][:, :-1], coords)
                        )
                    if mode == "world_model":
                        pool_pred.append(
                            self._coord_subsample(out["z_pred"][:, 1:], coords)
                        )

        if vis_capture is not None:
            self._save_val_visual(vis_capture[0], vis_capture[1], global_step, unwrapped)

        pooled: dict[str, torch.Tensor] = {}
        if pool_on and pool_clean:
            pooled = self._pooled_metrics(
                torch.cat(pool_clean).float(),
                torch.cat(pool_prev).float(),
                torch.cat(pool_pred).float() if pool_pred else None,
            )
        # Pooled/oracle rows live in the world_model namespace when that mode
        # ran (the gate is a world_model readout), else under the first mode.
        # "jump" never reaches the pooled block, so it can never be the home.
        pooled_home = (
            "world_model"
            if "world_model" in self.eval_modes
            else next((m for m in self.eval_modes if m != "jump"), None)
        )

        device = self.accelerator.device
        for mode in self.eval_modes:
            n = counts[mode]
            if n == 0:
                continue
            log_payload: dict[str, float] = {}
            for key, total in sums[mode].items():
                gathered = self.accelerator.gather(total / n).mean()
                log_payload[f"val/{mode}/{key}"] = float(gathered.item())
            if mode == pooled_home:
                for key, val_t in pooled.items():
                    gathered = self.accelerator.gather(val_t.to(device)).mean()
                    log_payload[f"val/{mode}/{key}"] = float(gathered.item())
            msg = " ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in log_payload.items())
            self.logger.info(f"[val/{mode}] step={global_step} {msg} ({n} batches)")
            self.accelerator.log(log_payload, step=global_step)

    @staticmethod
    def _coord_subsample(x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """[B, T', N, D] → [B, T', C] fp16 CPU: flatten (N·D), keep fixed coords."""
        return x.flatten(2).index_select(2, coords).half().cpu()

    @staticmethod
    def _fixed_perm(m: int, seed: int) -> torch.Tensor:
        """Deterministic non-identity permutation of ``m`` elements."""
        g = torch.Generator().manual_seed(seed)
        p = torch.randperm(m, generator=g)
        while m > 1 and torch.equal(p, torch.arange(m)):
            p = torch.randperm(m, generator=g)
        return p

    @staticmethod
    def _pooled_metrics(
        clean: torch.Tensor,
        prev: torch.Tensor,
        pred: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Pooled-negative statistics over the whole eval pass.

        ``clean``/``prev``: [M, T-1, C] fp32 CPU (M = episodes pooled across
        batches); ``pred``: same shape (world_model samples) or None. Returns
        0-dim CPU tensors:
          - ``contrastive_ratio_pooled``: trainer semantics, negatives drawn
            from the whole pool via a fixed permutation;
          - ``contrastive_ratio_t{t}``: per-frame-horizon profile with pooled
            within-frame negatives;
          - ``oracle_copy_prev_ratio_pooled`` / ``oracle_episode_mean_ratio_pooled``:
            the oracle references on the same pool;
          - ``var_within_episode_frac_pooled``: within-episode variance share;
          - ``gate_vs_copy_prev``:
            contrastive_ratio_pooled / oracle_copy_prev_ratio_pooled, read as
            "approaching 1.0 from above = the sampler matches the copy-prev
            oracle in the run's own representation space".
        """

        def rms(t: torch.Tensor) -> torch.Tensor:
            return t.pow(2).mean().sqrt()

        m_ep, t_m1, _ = clean.shape
        flat_c = clean.reshape(m_ep * t_m1, -1)
        perm = Trainer._fixed_perm(m_ep * t_m1, seed=0)
        out: dict[str, torch.Tensor] = {}

        flat_p = prev.reshape(m_ep * t_m1, -1)
        out["oracle_copy_prev_ratio_pooled"] = rms(flat_p - flat_c) / rms(
            flat_p - flat_c[perm]
        ).clamp_min(1e-9)
        epm = clean.mean(dim=1, keepdim=True).expand_as(clean).reshape(m_ep * t_m1, -1)
        out["oracle_episode_mean_ratio_pooled"] = rms(epm - flat_c) / rms(
            epm - flat_c[perm]
        ).clamp_min(1e-9)
        within = clean.var(dim=1, unbiased=False).mean()
        total = flat_c.var(dim=0, unbiased=False).mean().clamp_min(1e-12)
        out["var_within_episode_frac_pooled"] = within / total

        if pred is not None:
            flat_pr = pred.reshape(m_ep * t_m1, -1)
            out["contrastive_ratio_pooled"] = rms(flat_pr - flat_c) / rms(
                flat_pr - flat_c[perm]
            ).clamp_min(1e-9)
            for t in range(t_m1):
                pt = Trainer._fixed_perm(m_ep, seed=1000 + t)
                out[f"contrastive_ratio_t{t + 1}"] = rms(
                    pred[:, t] - clean[:, t]
                ) / rms(pred[:, t] - clean[pt, t]).clamp_min(1e-9)
            out["gate_vs_copy_prev"] = out["contrastive_ratio_pooled"] / out[
                "oracle_copy_prev_ratio_pooled"
            ].clamp_min(1e-9)
        return out

    @staticmethod
    def _mode_metrics(
        out: dict[str, torch.Tensor],
        mode: str,
        action_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_pred, z_clean = out["z_pred"], out["z_clean"]
        a_pred, a_clean = out["a_pred"], out["a_clean"]
        z_rms = (z_pred - z_clean).pow(2).mean().sqrt()
        z_norm = z_clean.pow(2).mean().sqrt().clamp_min(1e-9)
        metrics: dict[str, torch.Tensor] = {
            "z_rms": z_rms,
            "z_rms_normalized": z_rms / z_norm,
        }
        # Zero-width for action-free models (action_dim=0): an empty-tensor
        # mean is NaN, so all action metrics are skipped.
        if a_clean.numel() > 0:
            metrics["action_l1"] = F.l1_loss(a_pred, a_clean)
            metrics["action_rmse"] = F.mse_loss(a_pred, a_clean).sqrt()
        # State channels: sample() already slices a_pred/a_clean to the true
        # action dims and returns the jointly-denoised state separately.
        if "s_pred" in out:
            metrics["state_rmse"] = F.mse_loss(out["s_pred"], out["s_clean"]).sqrt()
        # --- trivial baselines (data-only references) ---
        # Zero-action baseline: action_rmse if the model predicted all-zeros. The
        # learned idm/world_model action_rmse must clearly beat this to show z
        # carries action-relevant info.
        if a_clean.numel() > 0:
            metrics["action_rmse_zero_baseline"] = a_clean.pow(2).mean().sqrt()
        # Masked ("live") action reads. Under a unified action space the sampler
        # never zeroes the unsupervised dims, so the unmasked action_rmse above
        # does not reflect policy quality. With the batch's ``action_mask``
        # [B, L, D] (the same mask ``_masked_mse`` applies to loss_a) the metrics
        # are recomputed over the supervised elements only. A batch without a
        # mask logs nothing new.
        if action_mask is not None and a_clean.numel() > 0:
            B, n_steps, K, D = a_clean.shape
            needed = n_steps * K
            if action_mask.shape[0] != B or action_mask.shape[1] < needed or action_mask.shape[-1] != D:
                raise ValueError(
                    f"action_mask must be [B={B}, >={needed}, {D}], got {tuple(action_mask.shape)}"
                )
            m = action_mask[:, :needed].reshape(B, n_steps, K, D).to(device=a_clean.device, dtype=a_clean.dtype)
            n_live = m.sum().clamp_min(1.0)
            metrics["action_l1_live"] = ((a_pred - a_clean).abs() * m).sum() / n_live
            metrics["action_rmse_live"] = (((a_pred - a_clean).pow(2) * m).sum() / n_live).sqrt()
            metrics["action_rmse_zero_baseline_live"] = ((a_clean.pow(2) * m).sum() / n_live).sqrt()
            metrics["a_live_frac"] = m.mean()
        # Copy-z0-forward baseline: z_rms if every frame were predicted as a copy
        # of the (pinned, always-observed) first frame z_0. The world_model z_rms
        # must beat this to prove the model predicts *dynamics*, not a static frame.
        if z_clean.shape[1] > 1:
            z0_copy = z_clean[:, :1].expand_as(z_clean)
            metrics["z_rms_copy0_baseline"] = (z0_copy - z_clean).pow(2).mean().sqrt()
        # --- representation-level collapse diagnostics (generator-INDEPENDENT) ---
        # Use ONLY z_clean (encoder/qformer output), not z_pred, so they separate
        # *representation* collapse from *generator* (sampler) failure. If
        # world_model/contrastive_ratio ≈ 1 (sampled z ≈ mean) but the reps are
        # distinguishable → the generator is undertrained; if the reps themselves
        # are indistinguishable → that is representation collapse.
        if z_clean.shape[1] > 1:
            zc = z_clean[:, 1:].flatten(0, 1)            # [M, N, D], M = B*(T-1)
            M = zc.shape[0]
            if M > 1:
                rperm = torch.randperm(M, device=z_clean.device)
                while torch.equal(rperm, torch.arange(M, device=rperm.device)):
                    rperm = torch.randperm(M, device=z_clean.device)
                zc_norm = zc.pow(2).mean().sqrt().clamp_min(1e-9)
                # (1) TRUSTED, generator-free collapse gate on the representation:
                # typical distance between two DIFFERENT reps / rep RMS. ~0 ⇒
                # collapse; O(1) (√2≈1.41 for zero-mean isotropic) ⇒ healthy spread.
                metrics["rep_spread_normalized"] = (
                    (zc - zc[rperm]).pow(2).mean().sqrt() / zc_norm
                )
                # (2) "Real baseline" contrastive ratio via the copy-z0 predictor
                # (non-generative, representation-only): is z0 closer to its own
                # sequence's later frames than to a random frame? <1 ⇒ reps carry
                # structure a trivial predictor exploits (so the generator at ≈1 is
                # *worse than trivial* ⇒ undertrained). ≈1 can be collapse OR
                # single-task self-similarity — interpret alongside (1).
                z0 = z_clean[:, :1].expand_as(z_clean)[:, 1:].flatten(0, 1)
                c0_matched = (z0 - zc).pow(2).mean().sqrt()
                c0_shuffled = (z0 - zc[rperm]).pow(2).mean().sqrt().clamp_min(1e-9)
                metrics["rep_contrastive_ratio_copy0"] = c0_matched / c0_shuffled
                # (3) copy-PREVIOUS-frame ORACLE ratio (per-batch negatives):
                # the predictor is the ground-truth previous frame. The pooled
                # variant is logged from evaluate_modes.
                zprev = z_clean[:, :-1].flatten(0, 1)
                p_matched = (zprev - zc).pow(2).mean().sqrt()
                p_shuffled = (zprev - zc[rperm]).pow(2).mean().sqrt().clamp_min(1e-9)
                metrics["oracle_copy_prev_ratio"] = p_matched / p_shuffled
                # (4) per-episode-mean ORACLE ratio (knows which episode,
                # predicts that episode's own frame mean, tiled over t).
                epm = (
                    z_clean[:, 1:].mean(dim=1, keepdim=True)
                    .expand_as(z_clean[:, 1:])
                    .flatten(0, 1)
                )
                e_matched = (epm - zc).pow(2).mean().sqrt()
                e_shuffled = (epm - zc[rperm]).pow(2).mean().sqrt().clamp_min(1e-9)
                metrics["oracle_episode_mean_ratio"] = e_matched / e_shuffled
                # (5) variance split: mean-over-coords within-episode variance
                # (over t) ÷ mean-over-coords total variance. ≈0 ⇒ the space
                # barely moves within an episode; O(1) ⇒ real temporal
                # structure to predict.
                ep = z_clean[:, 1:].float()
                within = ep.var(dim=1, unbiased=False).mean()
                total = (
                    ep.flatten(0, 1).var(dim=0, unbiased=False).mean().clamp_min(1e-12)
                )
                metrics["var_within_episode_frac"] = within / total
        if mode == "world_model" and z_pred.shape[1] > 1:
            # Block 0 is pinned (z_pred[:, 0] = z_clean[:, 0]); exclude from the
            # contrast so a shuffled match against the pinned block doesn't bias
            # z_rms_shuffled upward. Shuffle jointly across (B, T-1) so the
            # diagnostic works even at batch_size=1.
            z_p = z_pred[:, 1:].flatten(0, 1)   # [B*(T-1), N, D]
            z_c = z_clean[:, 1:].flatten(0, 1)
            BT = z_p.shape[0]
            if BT > 1:
                perm = torch.randperm(BT, device=z_pred.device)
                while torch.equal(perm, torch.arange(BT, device=perm.device)):
                    perm = torch.randperm(BT, device=z_pred.device)
                z_rms_unpinned = (z_p - z_c).pow(2).mean().sqrt()
                z_rms_shuffled = (z_p - z_c[perm]).pow(2).mean().sqrt()
                metrics["z_rms_shuffled"] = z_rms_shuffled
                metrics["contrastive_ratio"] = z_rms_unpinned / z_rms_shuffled.clamp_min(1e-9)
        return metrics

    @staticmethod
    def _last_frame_metrics(
        out: dict[str, torch.Tensor], n_context_blocks: int
    ) -> dict[str, torch.Tensor]:
        """Last-window-frame-only readout: compares the skip head's single
        jump sample (mode ``"jump"``) with the autoregressive
        ``"world_model"`` rollout at the one frame both predict, ``T-1``.
        Reads only ``out["z_pred"]``/``out["z_clean"]``, so it works for
        either sampler's output dict.

        ``z_rms_last_copy0_baseline`` / ``_copyctx_baseline`` are the copy-
        the-first-frame / copy-the-last-context-frame trivial predictors of
        frame ``T-1``; the learned prediction must beat both, and beating
        copyctx is the harder bar (copyctx is the nearest clean frame in
        time to the target).
        """
        z_pred, z_clean = out["z_pred"], out["z_clean"]
        H = int(n_context_blocks)
        z_pred_last = z_pred[:, -1]
        z_clean_last = z_clean[:, -1]
        z_rms_last = (z_pred_last - z_clean_last).pow(2).mean().sqrt()
        z_norm_last = z_clean_last.pow(2).mean().sqrt().clamp_min(1e-9)
        return {
            "z_rms_last": z_rms_last,
            "z_rms_last_normalized": z_rms_last / z_norm_last,
            "z_rms_last_copy0_baseline": (
                (z_clean[:, 0] - z_clean_last).pow(2).mean().sqrt()
            ),
            "z_rms_last_copyctx_baseline": (
                (z_clean[:, H - 1] - z_clean_last).pow(2).mean().sqrt()
            ),
        }

    def _compute_loss(
        self,
        batch: Any,
        model: torch.nn.Module | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Default loss extraction. Override for custom forward signatures.

        - If `batch` is a tensor or list/tuple of tensors, calls `model(*batch)`
          (or `model(batch)` for a single tensor).
        - If it's a dict, calls `model(**batch)`.
        - Expects model to return either a tensor (treated as the loss) or a
          dict containing key "loss".
        - Pass `model=` to evaluate against a non-default module (e.g., the
          AveragedModel during validation).
        - With `return_metrics=True`, returns `(loss, metrics)` where `metrics`
          is the model's other scalar output keys (e.g. ``loss_z``/``loss_a``/
          ``sigreg``), so the per-component diagnostics can be logged instead of
          silently dropped. `metrics` is `{}` for a bare-tensor output.
        """
        m = model if model is not None else self.model
        if isinstance(batch, dict):
            out = m(**batch)
        elif isinstance(batch, (list, tuple)):
            out = m(*batch)
        else:
            out = m(batch)

        if isinstance(out, torch.Tensor):
            return (out, {}) if return_metrics else out
        if isinstance(out, dict) and "loss" in out:
            if return_metrics:
                metrics = {k: v for k, v in out.items() if k != "loss"}
                return out["loss"], metrics
            return out["loss"]
        raise TypeError(
            f"Model output must be a Tensor or a dict with 'loss' key; got {type(out).__name__}"
        )

    # ----- monitors --------------------------------------------------------- #

    def _assert_first_step_grads(self) -> None:
        """Two-phase check of the backbone gradient.

        AdaLN-zero makes every gated branch output exactly zero at init, so
        the clean-context K/V route carries a connected but zero gradient at
        the very first backward. Hence:

        - step 1 (phase 0): e2e → backbone ``.grad`` tensors must EXIST
          (a severed no-grad site leaves them None); frozen → all None.
        - phase 1 (e2e only): poll until the norm is nonzero. The gates open
          once an optimizer update moves the AdaLN projections. The first
          update is a no-op whenever the warmup schedule has λ(0)=0
          (utils/optim.py: ``step/warmup_steps``), so nonzero arrives at step
          3, not 2. Fail if still zero at step 10.

        With the regularizers off every other encoder route is detached, so
        the surviving gradient IS the clean-context route. Must run BEFORE
        zero_grad(set_to_none=True).
        """
        if not self.grad_assertions:
            self._grad_assert_phase = 2
            return
        unwrapped = self.accelerator.unwrap_model(self.model)
        backbone = getattr(getattr(unwrapped, "encoder", None), "backbone", None)
        if backbone is None:
            self._grad_assert_phase = 2
            return
        params = list(backbone.parameters())
        trainable = any(p.requires_grad for p in params)
        grads = [p.grad for p in params if p.grad is not None]
        norm_sq = sum(float(g.detach().norm() ** 2) for g in grads)

        if self._grad_assert_phase == 0:
            if trainable:
                if getattr(unwrapped, "sigreg", None) is not None or getattr(
                    unwrapped, "vicreg", None
                ) is not None:
                    self.logger.warning(
                        "[grad-assert] regularizers are ON — a backbone grad "
                        "no longer isolates the clean-context route"
                    )
                assert grads, (
                    "e2e column but no backbone param carries a grad tensor "
                    "at step 1 — the graph is severed (check the two no-grad "
                    "sites in models/encoder.py and the unfreeze)"
                )
                self.logger.info(
                    f"[grad-assert] step-1 e2e OK: {len(grads)}/{len(params)} "
                    f"backbone grads present (norm {norm_sq ** 0.5:.3e}; zero "
                    "is expected under AdaLN-zero)"
                )
                self._grad_assert_phase = 1
            else:
                assert not grads, (
                    f"frozen column but {len(grads)} backbone params carry grads"
                )
                self.logger.info("[grad-assert] frozen OK: no backbone grads")
                self._grad_assert_phase = 2
        else:  # phase 1 — e2e nonzero poll
            self._grad_assert_polls += 1
            if grads and norm_sq > 0.0:
                self.logger.info(
                    f"[grad-assert] e2e OK after {self._grad_assert_polls + 1} "
                    f"steps: backbone grad norm {norm_sq ** 0.5:.3e} via the "
                    "clean-context route"
                )
                self._grad_assert_phase = 2
            else:
                assert self._grad_assert_polls < 9, (
                    "e2e column but the backbone gradient is still zero after "
                    "10 optimizer steps — the AdaLN gates should long have "
                    "opened; the context route looks dead"
                )

    def _stash_task_grad_norm(self) -> None:
        """Task-head grad norm, read before zero_grad; logged at log_every.

        One fused `_foreach_norm` + a single host sync instead of one
        `float(...)` sync per head parameter. The value is log-only and never
        enters the training graph.
        """
        unwrapped = self.accelerator.unwrap_model(self.model)
        head = getattr(unwrapped, "task_head", None)
        if head is None:
            return
        grads = [p.grad.detach() for p in head.parameters() if p.grad is not None]
        if not grads:
            self._task_grad_norm = 0.0
            return
        self._task_grad_norm = float(torch.stack(torch._foreach_norm(grads)).norm())

    def _stash_backbone_grad_norm(self) -> None:
        """Norm of the encoder backbone's gradient (after backward, before
        clipping; DDP-synced), for train/backbone_grad_norm."""
        unwrapped = self.accelerator.unwrap_model(self.model)
        bb = getattr(getattr(unwrapped, "encoder", None), "backbone", None)
        if bb is None:
            return
        grads = [p.grad.detach() for p in bb.parameters() if p.grad is not None]
        self._backbone_grad_norm = (
            float(torch.stack(torch._foreach_norm(grads)).norm()) if grads else 0.0
        )

    def _setup_gram_anchor(self, start_step: int) -> None:
        """Gram anchoring: build the anchor as a frozen copy of ξ (after
        auto-resume, so a resume copies the LOADED ξ) and attach it to the
        model. A fresh start's anchor is ξ at step 0 = the pristine encoder.
        The refresh fires on step % gram_anchor_every == 0 after that step's ξ
        update and before its save, so a checkpoint at a multiple of the
        period holds exactly the ξ the anchor was last copied from: hence
        save_every must be a multiple of the period, and a resume past
        gram_anchor_max_updates (whose anchor stopped moving) is refused."""
        import copy

        unwrapped = self.accelerator.unwrap_model(self.model)
        self._gram_on = float(getattr(unwrapped, "gram_anchor_weight", 0.0)) > 0.0
        if not self._gram_on:
            return
        if self.target_encoder is None:
            raise ValueError("model.gram_anchor_weight > 0 needs the EMA target encoder ξ "
                             "(trainer.target_encoder_decay): the anchor is a copy of ξ")
        if self.gram_anchor_every < 1:
            raise ValueError(f"trainer.gram_anchor_every must be >= 1, got {self.gram_anchor_every}")
        if self.save_every != math.inf and int(self.save_every) % self.gram_anchor_every != 0:
            raise ValueError(
                f"trainer.save_every {self.save_every} is not a multiple of trainer.gram_anchor_every "
                f"{self.gram_anchor_every}: a resume would rebuild the anchor from a ξ it was never copied from"
            )
        if start_step % self.gram_anchor_every != 0:
            raise ValueError(f"resume step {start_step} is not a multiple of trainer.gram_anchor_every "
                             f"{self.gram_anchor_every}: the anchor cannot be rebuilt")
        n_done = start_step // self.gram_anchor_every
        if self.gram_anchor_max_updates is not None and n_done > self.gram_anchor_max_updates:
            raise ValueError(
                f"resume step {start_step} is past the anchor's last update "
                f"({self.gram_anchor_max_updates} x {self.gram_anchor_every}); the anchor is not "
                "checkpointed, so it cannot be rebuilt"
            )
        self._gram_updates = n_done
        anchor = copy.deepcopy(self.target_encoder.module)
        for p in anchor.parameters():
            p.requires_grad_(False)
        anchor.eval()
        unwrapped.set_gram_anchor(anchor)
        self.logger.info(
            f"[gram] anchor = copy of ξ at step {start_step} (weight {unwrapped.gram_anchor_weight}, "
            f"every {self.gram_anchor_every} steps, max updates "
            f"{'unlimited' if self.gram_anchor_max_updates is None else self.gram_anchor_max_updates}, "
            f"{n_done} done before this start)"
        )

    def _setup_cka(self, start_step: int = 0) -> None:
        """Fix the CKA probe: first val batch + initial-backbone features.

        The reference is written to ``cka_probe_ref.pt`` in the run dir at
        step 0 and RELOADED on resume, so the baseline stays the pretrained
        backbone even after checkpoint restarts. A resumed run that lost the
        file would rebase the monitor to the already-drifted backbone, so
        that case warns loudly.

        When the encoder has ``feature_layers`` set, this also captures a
        per-tap pristine reference (list of one tensor per layer) in
        ``tap_probe_ref.pt`` as ``{"layers": tuple, "ref": list}``, same
        persist/reload/warn contract; a reloaded file whose ``layers`` differ
        from the run's ``feature_layers`` is treated as stale (warn +
        recapture). No-op when ``feature_layers`` is None.
        """
        import os

        unwrapped = self.accelerator.unwrap_model(self.model)
        encoder = getattr(unwrapped, "encoder", None)
        if encoder is None or self.val_loader is None:
            self.logger.warning("[cka] no encoder/val_loader; monitor disabled")
            self.cka_monitor = False
            return
        batch = next(iter(self.val_loader))
        cams = getattr(unwrapped, "cameras", None) or tuple(batch["video"].keys())
        self._cka_probe = [
            batch["video"][c].to(self.accelerator.device) for c in cams
        ]
        ref_path = os.path.join(self.output_dir, "cka_probe_ref.pt")
        if os.path.exists(ref_path):
            self._cka_ref = torch.load(ref_path, map_location="cpu", weights_only=True)
            self.logger.info(f"[cka] reference reloaded from {ref_path}")
        else:
            if start_step > 0:
                self.logger.warning(
                    f"[cka] resumed at step {start_step} but {ref_path} is missing "
                    "— recapturing from the CURRENT (already-trained) backbone; "
                    "val/backbone_cka is REBASED from here and not comparable to "
                    "the pretrained-baseline convention"
                )
            feats = self._cka_features()
            self._cka_ref = feats
            if self.accelerator.is_main_process:
                # Atomic publish: other ranks race this write with their own
                # exists()+load above and could read a half-written file. A
                # rename is atomic, so readers see no file or a complete one.
                torch.save(feats, ref_path + ".tmp")
                os.replace(ref_path + ".tmp", ref_path)
            self.logger.info(
                f"[cka] reference captured: {tuple(feats.shape)} → {ref_path}"
            )

        self._tap_layers = tuple(getattr(encoder, "feature_layers", None) or ())
        if not self._tap_layers:
            return
        tap_ref_path = os.path.join(self.output_dir, "tap_probe_ref.pt")
        if os.path.exists(tap_ref_path):
            # The file carries the layer tuple it was captured for: a resume
            # that changed feature_layers would otherwise compare current taps
            # with a stale reference and read plausible-but-wrong per-layer
            # CKA. Refuse the stale file and recapture instead.
            saved = torch.load(tap_ref_path, map_location="cpu", weights_only=True)
            saved_layers = (
                tuple(int(l) for l in saved["layers"])
                if isinstance(saved, dict) and "layers" in saved else None
            )
            if saved_layers == self._tap_layers:
                self._tap_ref = list(saved["ref"])
                self.logger.info(f"[cka] tap reference reloaded from {tap_ref_path}")
                return
            self.logger.warning(
                f"[cka] {tap_ref_path} was captured for feature_layers="
                f"{list(saved_layers) if saved_layers else '?'} but this run has "
                f"{list(self._tap_layers)} — stale; recapturing and overwriting"
            )
        if start_step > 0:
            self.logger.warning(
                f"[cka] resumed at step {start_step} but {tap_ref_path} is "
                "missing or stale — recapturing per-tap reference from the "
                "CURRENT (already-trained) backbone; val/tap_cka_l* is REBASED "
                "from here and not comparable to the pretrained-baseline convention"
            )
        tap_feats = self._tap_features()
        self._tap_ref = tap_feats
        if self.accelerator.is_main_process:
            torch.save({"layers": self._tap_layers, "ref": tap_feats},
                       tap_ref_path + ".tmp")
            os.replace(tap_ref_path + ".tmp", tap_ref_path)  # atomic, see above
        self.logger.info(
            f"[cka] tap reference captured: {[tuple(t.shape) for t in tap_feats]} "
            f"→ {tap_ref_path}"
        )

    @torch.no_grad()
    def _cka_features(self, max_rows: int = 8192) -> torch.Tensor:
        """Encoder features on the fixed probe batch → [n, d] fp32 CPU.

        Rows are a FIXED-SEED subsample across the whole probe batch, because a
        head slice would keep only the first clip. The fixed seed keeps the
        same rows every eval and every run, so the same-rows precondition of
        linear CKA vs the saved reference holds.
        """
        unwrapped = self.accelerator.unwrap_model(self.model)
        was_training = unwrapped.encoder.training
        unwrapped.encoder.eval()
        z = unwrapped.encoder(self._cka_probe)  # [B, T, N, D]
        if was_training:
            unwrapped.encoder.train()
        rows = z.reshape(-1, z.shape[-1])
        if rows.shape[0] > max_rows:
            g = torch.Generator().manual_seed(0)
            idx = torch.randperm(rows.shape[0], generator=g)[:max_rows]
            rows = rows.index_select(0, idx.to(rows.device))
        return rows.float().cpu()

    @torch.no_grad()
    def _tap_features(self, max_rows: int = 8192) -> list[torch.Tensor]:
        """Per-tap encoder features on the fixed CKA probe batch → list of [n, d] fp32 CPU.

        Mirrors ``_cka_features``'s probe/subsample contract but taps the
        backbone BEFORE the layer mean and resampler: for each camera in
        ``self._cka_probe`` (already fixed + device-resident by
        ``_setup_cka``) runs ``encoder.preprocess`` then
        ``encoder.backbone_taps``, the same per-camera preprocess step
        ``encoder.forward()`` feeds the backbone, then concatenates cameras
        along the patch axis (``dim=1``) like ``forward()``. One FIXED-SEED row
        subsample (same scheme as ``_cka_features``) is computed once and
        reused across all layers.

        Requires ``encoder.feature_layers`` to be set; the caller only
        invokes this when ``self._tap_layers`` is non-empty.
        """
        unwrapped = self.accelerator.unwrap_model(self.model)
        encoder = unwrapped.encoder
        was_training = encoder.training
        encoder.eval()
        taps_per_cam = [
            encoder.backbone_taps(encoder.preprocess(cam.flatten(0, 1)))
            for cam in self._cka_probe
        ]
        if was_training:
            encoder.train()
        n_layers = len(taps_per_cam[0])
        taps = [
            torch.cat([taps_per_cam[c][li] for c in range(len(taps_per_cam))], dim=1)
            for li in range(n_layers)
        ]  # each [B*T, n_cam*P, D]
        idx = None
        total_rows = taps[0].shape[0] * taps[0].shape[1]
        if total_rows > max_rows:
            g = torch.Generator().manual_seed(0)
            idx = torch.randperm(total_rows, generator=g)[:max_rows]
        out: list[torch.Tensor] = []
        for tap in taps:
            rows = tap.reshape(-1, tap.shape[-1])
            if idx is not None:
                rows = rows.index_select(0, idx.to(rows.device))
            out.append(rows.float().cpu())
        return out

    @staticmethod
    def _val_visual_clip(global_step: int, period: int, batch_size: int) -> int:
        """The clip of the captured val batch a recurring val visual renders.

        k = (global_step // period) % B with ``period`` = the mode-eval period, ``eval_every *
        eval_modes_stride`` (visuals render only on the mode-eval steps ``validate`` gates): one clip further
        per rendered eval, wrapping at B. Dividing by ``eval_every`` alone could skip clips when the stride
        shares a factor with B. Computed from ``global_step``, not a counter, so a resumed run continues the
        sequence. Only the rendered clip rotates: the captured batch (rank 0's first ``world_model`` val
        batch) stays the same, and the position mean is still taken over all of it.
        """
        return (int(global_step) // max(1, int(period))) % max(1, int(batch_size))

    def _clip_source(self, batch: dict, k: int) -> tuple[str | None, int | None]:
        """(val source name, episode index) of clip ``k`` of a val batch, each None when the batch lacks it.

        The source is the val loader's ``names[dataset_index[k]]``, the mapping ``validate()`` uses for
        ``val_src/<name>``. ``group_index`` indexes the dataset's ``groups`` list, not ``names``
        (data/lerobot_mixture.py batch contract).
        """
        src = ep = None
        names = list(getattr(getattr(self.val_loader, "dataset", None), "names", []) or [])
        di = batch.get("dataset_index")
        if names and di is not None:
            i = int(torch.as_tensor(di).reshape(-1)[k])
            if 0 <= i < len(names):
                src = str(names[i])
        e = batch.get("episode_index")
        if e is not None:
            ep = int(torch.as_tensor(e).reshape(-1)[k])
        return src, ep

    @staticmethod
    def _clip_label(k: int, n: int, src: str | None, ep: int | None, width: int = 0) -> str:
        """``clip 3 of 16 src=<val source> ep=<episode>``, for log lines and panel headers (never file names)."""
        return f"clip {k:0{width}d} of {n}" + (f" src={src}" if src else "") + (f" ep={ep}" if ep is not None else "")

    # The [visual] log lines. The position-removed line has a fixed form, "[visual] val PCA position-removed
    # (pos-mean X% of token var) <clip label> → ...step<N>.png", so a log parser can read one pos-mean value per eval.
    # The step-0 anchor lines and the clip-set lines (trainer.val_visual_clips > 1) must never start with that prefix.

    @staticmethod
    def _pca_log_line(label: str, path: str) -> str:
        return f"[visual] val PCA component groups, {label} → {path}"

    @staticmethod
    def _posrm_log_line(pos_frac: float, label: str, path: str) -> str:
        return f"[visual] val PCA position-removed (pos-mean {100 * pos_frac:.1f}% of token var) {label} → {path}"

    @staticmethod
    def _anchor_log_line(label: str, paths: list[str]) -> str:
        return f"[visual] step-0 anchor {label} → " + " + ".join(paths)

    @staticmethod
    def _anchor_summary_line(n: int, pos_frac: float | None, out_dir: str) -> str:
        share = (f"; position-mean share {100 * pos_frac:.1f}% of token var over the batch, an untrained "
                 "reading, not the collapse meter") if pos_frac is not None else ""
        return f"[visual] step-0 anchor set: {n} clips of the captured val batch{share} → {out_dir}"

    @staticmethod
    def _clip_set_log_line(step: int, label: str, paths: list[str]) -> str:
        return f"[visual] step-{step} clip set {label} → " + " + ".join(paths)

    @staticmethod
    def _clip_set_summary_line(step: int, n_ok: int, n: int, out_dir: str) -> str:
        return f"[visual] step-{step} clip set: {n_ok} of {n} clips of the captured val batch rendered → {out_dir}"

    @torch.no_grad()
    def _save_val_visual(
        self, batch: dict, out: dict, global_step: int, unwrapped
    ) -> None:
        """Render the val panels from the captured batch (rank 0's first ``world_model`` val batch).

        Recurring evals render ONE clip, k = ``_val_visual_clip(global_step, eval_every * eval_modes_stride, B)``:
        ``val_visuals/pca_groups_step{N}.png`` (PC groups of z_clean vs z_pred, any identity model), its
        position-removed version ``pca_groups_posremoved_step{N}.png`` and, for a single-camera model,
        ``step{N}.png`` (video / PCA(z_clean) / PCA(z_pred) on the frame-0 basis, plus object centers when the
        batch and the co-trained head have them). The clip, its val source and episode are in the log line and
        the PC-group panel headers, never in a file name. Step 0 (``trainer.eval_at_start``) renders the anchor set
        instead: EVERY clip, ``val_visuals/anchor/pca_groups[_posremoved]_clip{k:02d}_step0000000.png`` (and
        ``clip{k:02d}_step0000000.png`` single-camera), on disk only, logged under ``[visual] step-0 anchor``.
        ``trainer.val_visual_clips`` n > 1 adds, at every recurring eval, the clip set: clips 0 .. min(n, B) - 1
        to ``val_visuals/step{N}/pca_groups[_posremoved]_clip{k:02d}.png`` (and ``clip{k:02d}.png`` single-camera), on
        disk only, logged under ``[visual] step-N clip set``; the rotating clip's files, lines and W&B images are
        unchanged. The position mean is always taken over the whole captured batch, once. Never fatal, per clip.
        """
        import os

        try:
            from models.heatmap_head import (
                HeatmapLatentPredictor,
                decode_logits_to_xy,
                tokens_to_grid,
            )
            from utils.image_fit import patch_grid_hw
            from utils.visualize import position_mean, render_pca_group_panels, render_val_panels
        except ImportError as e:
            # A missing module must be visible: without these imports no PCA panel is written.
            self.logger.warning(f"[visual] val PCA panels skipped, an import failed: {e!r}")
            return

        try:

            encoder = getattr(unwrapped, "encoder", None)
            grid_hw = patch_grid_hw(encoder)   # (rows, cols) per camera: a rectangle renders like a square
            if not grid_hw[0]:
                return  # PCA panels need the identity-resampler spatial token grid
            n_cam = int(getattr(encoder, "num_cameras", 1))
            cams = list(unwrapped.cameras or tuple(batch["video"].keys()))
            cam = cams[0]
            # A temporally pooled encoder sees T_raw > num_frames raw frames;
            # show the raw frame each latent frame stands for.
            T_raw = int(batch["video"][cam].shape[1])
            raw_idx = (encoder.latent_raw_indices(T_raw)
                       if hasattr(encoder, "latent_raw_indices") else list(range(T_raw)))
            B = int(batch["video"][cam].shape[0])
            anchor = global_step == 0
            out_dir = os.path.join(self.output_dir, "val_visuals", *(("anchor",) if anchor else ()))
            os.makedirs(out_dir, exist_ok=True)

            # The PC-group panels again on POSITION-REMOVED tokens. The
            # per-(camera, grid-slot) mean token of the WHOLE captured val
            # batch is subtracted from z_clean and z_pred before the basis is
            # fit, so the positional component does not take the top PCs and
            # the content structure shows. The header carries the clip × frame
            # and episode counts the number must be read against. Its own try:
            # a failure here must not cost the plain panels.
            pos = None
            try:
                z_batch = out["z_clean"]  # [B, T, C·N, D]
                pos_mean, pos_frac = position_mean(z_batch)
                ep_all = batch.get("episode_index")
                # How many episodes the pos-mean was estimated over: with few,
                # it absorbs their static scene on top of the lattice DC.
                n_ep = int(torch.as_tensor(ep_all).unique().numel()) if ep_all is not None else None
                pos_label = (
                    f"z_clean − pos_mean [POS-REMOVED: pos-mean {100 * pos_frac:.1f}% "
                    f"of var, {z_batch.shape[0]}×{z_batch.shape[1]} clips×frames"
                    + (f", {n_ep} ep" if n_ep is not None else "") + "]"
                )
                pos = (pos_mean, pos_frac, pos_label)
            except Exception as e:  # noqa: BLE001 — never fatal, the plain panels stand
                self.logger.warning(f"[visual] position-removed panel failed: {e!r}")

            set_dir = os.path.join(out_dir, f"step{global_step:07d}")  # the clip set's (val_visual_clips > 1)

            def render(k: int, clip_set: bool = False) -> dict[str, object]:
                """Clip k's panels: written to disk, logged (recurring: per panel; anchor / clip set: one line) and
                returned for W&B."""
                src, ep = self._clip_source(batch, k)
                per_clip = anchor or clip_set
                label = self._clip_label(k, B, src, ep, width=2 if per_clip else 0)
                if anchor:
                    pca_path = os.path.join(out_dir, f"pca_groups_clip{k:02d}_step{global_step:07d}.png")
                    posrm_path = os.path.join(out_dir, f"pca_groups_posremoved_clip{k:02d}_step{global_step:07d}.png")
                    legacy_path = os.path.join(out_dir, f"clip{k:02d}_step{global_step:07d}.png")
                elif clip_set:  # the step is the directory's: no file name here ends in step<N>.png
                    pca_path = os.path.join(set_dir, f"pca_groups_clip{k:02d}.png")
                    posrm_path = os.path.join(set_dir, f"pca_groups_posremoved_clip{k:02d}.png")
                    legacy_path = os.path.join(set_dir, f"clip{k:02d}.png")
                else:  # the recurring names
                    pca_path = os.path.join(out_dir, f"pca_groups_step{global_step:07d}.png")
                    posrm_path = os.path.join(out_dir, f"pca_groups_posremoved_step{global_step:07d}.png")
                    legacy_path = os.path.join(out_dir, f"step{global_step:07d}.png")
                video = batch["video"][cam][k][raw_idx].cpu()  # [T, 3, H, W]
                z_clean = out["z_clean"][k].float()  # [T, C·N, D]
                z_pred = out["z_pred"][k].float()
                # PCA component-group panels (PC 1-3 / 4-6 / 7-9 of z_clean vs
                # the generated z_pred, one pooled basis per clip, per camera),
                # any camera count. z_clean (encoder output) and z_pred (head
                # output, unpatchified) both live on the RAW patch lattice
                # whatever identity_downsample says.
                vids = {c: batch["video"][c][k][raw_idx].cpu() for c in cams}
                kw = dict(cameras=cams, grid=grid_hw, patch_px=int(encoder.patch_size),
                          n_context=self.eval_n_context_blocks, step=global_step, title=label)
                shown: dict[str, object] = {}
                written: list[str] = []
                pca_img = render_pca_group_panels(vids, z_clean, z_pred, **kw)
                pca_img.save(pca_path)
                shown["val/pca_groups"] = pca_img
                written.append(pca_path)
                if not per_clip:
                    self.logger.info(self._pca_log_line(label, pca_path))
                if pos is not None:
                    try:
                        pm = pos[0].to(z_clean.dtype)
                        posrm_img = render_pca_group_panels(
                            vids, z_clean - pm, z_pred - pm, basis_label=pos[2], **kw
                        )
                        posrm_img.save(posrm_path)
                        shown["val/pca_groups_posremoved"] = posrm_img
                        written.append(posrm_path)
                        if not per_clip:
                            self.logger.info(self._posrm_log_line(pos[1], label, posrm_path))
                    except Exception as e:  # noqa: BLE001 — never fatal, the panel above stands
                        self.logger.warning(f"[visual] position-removed panel failed: {e!r}")
                if n_cam == 1:  # the legacy frame-0-basis panel is single-camera only
                    try:
                        pred_sq = pred_cir = None
                        head = getattr(unwrapped, "task_head", None)
                        # Only a head that predicts object centers is decoded;
                        # every other head keeps the generic PCA panels.
                        if head is not None and isinstance(head, HeatmapLatentPredictor):
                            grid = tokens_to_grid(z_pred, int(encoder.patches_per_side))  # [T, D, H, W]
                            logits = head(grid)
                            pred_sq = decode_logits_to_xy(logits["square_pixel"]).cpu()
                            pred_cir = decode_logits_to_xy(logits["circle_pixel"]).cpu()
                        sq_gt = batch.get("square_center")
                        cir_gt = batch.get("circle_center")
                        img = render_val_panels(
                            video,
                            z_clean,
                            z_pred,
                            patches_per_side=grid_hw,
                            patch_size=int(encoder.patch_size),
                            square_center=sq_gt[k].cpu() if sq_gt is not None else None,
                            circle_center=cir_gt[k].cpu() if cir_gt is not None else None,
                            pred_square_xy=pred_sq,
                            pred_circle_xy=pred_cir,
                            n_context=self.eval_n_context_blocks,
                            step=global_step,
                        )
                        img.save(legacy_path)
                        shown["val/visual"] = img
                        written.append(legacy_path)
                        if not per_clip:
                            self.logger.info(f"[visual] val world_model sample, {label} → {legacy_path}")
                    except Exception as e:  # noqa: BLE001 — never fatal, the panels above stand
                        self.logger.warning(f"[visual] val world_model sample panel failed: {e!r}")
                if anchor:
                    self.logger.info(self._anchor_log_line(label, written))
                elif clip_set:
                    self.logger.info(self._clip_set_log_line(global_step, label, written))
                return shown

            def render_each(n: int, clip_set: bool = False) -> int:
                """Clips 0 .. n-1 (the anchor set / the clip set): disk only, one try per clip; returns how many
                rendered."""
                n_ok = 0
                for k in range(n):
                    try:
                        render(k, clip_set)
                        n_ok += 1
                    except Exception as e:  # noqa: BLE001 — never fatal, the other clips still render
                        what = f"step-{global_step} clip set clip" if clip_set else "step-0 anchor clip"
                        self.logger.warning(f"[visual] {what} {k} failed: {e!r}")
                return n_ok

            if not anchor:
                period = self.eval_every * self.eval_modes_stride  # the mode-eval period: one clip per render
                try:
                    self._log_val_images(render(self._val_visual_clip(global_step, period, B)), global_step)
                except Exception as e:  # noqa: BLE001 — never fatal (the outer line); the clip set still renders
                    self.logger.warning(f"[visual] val visual failed: {e!r}")
                n_set = min(self.val_visual_clips, B)
                if n_set > 1:  # the clip set: disk only, after the rotating clip (its W&B images and meter line)
                    os.makedirs(set_dir, exist_ok=True)
                    n_ok = render_each(n_set, clip_set=True)
                    self.logger.info(self._clip_set_summary_line(global_step, n_ok, n_set, set_dir))
                return
            render_each(B)  # the anchor set
            self.logger.info(self._anchor_summary_line(B, None if pos is None else pos[1], out_dir))
        except Exception as e:  # noqa: BLE001 — never fatal
            self.logger.warning(f"[visual] val visual failed: {e!r}")

    def _log_val_images(self, images: dict, global_step: int) -> None:
        """Push rendered val panels to W&B (``wandb.Image``) when a wandb
        tracker is attached; no-op otherwise (tensorboard/none, fast_dev_run).
        Main-process only (the caller already is). Never fatal."""
        if not images:
            return
        try:
            trackers = getattr(self.accelerator, "trackers", []) or []
            if not any(getattr(t, "name", "") == "wandb" for t in trackers):
                return
            import wandb

            self.accelerator.log(
                {k: wandb.Image(v) for k, v in images.items()}, step=global_step
            )
        except Exception as e:  # noqa: BLE001 — never fatal
            self.logger.warning(f"[visual] wandb image log failed: {e!r}")

    def _save_batch_visuals(self) -> None:
        """Render one startup PNG per loader (batch_visual_{train,val}.png).

        A data-loading check that ships with every run dir: sampled frames per
        clip, center-label overlays when the batch carries them. The
        context/target split is a sample-time notion, so it is not drawn.
        Failures only warn.
        """
        import os

        from utils.visualize import save_batch_visual

        for name, loader in (("train", self.train_loader), ("val", self.val_loader)):
            if loader is None:
                continue
            try:
                # EVERY rank must fetch: iterating a prepare()'d loader
                # broadcasts RNG state across the process group, so a
                # main-only fetch desyncs the collective sequence and
                # deadlocks DDP at step 0. Render main-only.
                batch = next(iter(loader))
                if not self.accelerator.is_main_process:
                    continue
                path = save_batch_visual(
                    batch, os.path.join(self.output_dir, f"batch_visual_{name}.png")
                )
                if path is not None:
                    self.logger.info(f"[visual] {name} batch → {path}")
            except Exception as e:  # noqa: BLE001 — never fatal
                self.logger.warning(f"[visual] {name} batch visual failed: {e}")

    def _setup_single_sample_overfit(self) -> None:
        """Capture one batch and replay it forever for both train and val.

        The batch comes from the already-`prepare()`d train loader, so it is
        device-moved by accelerate before we cache it. Replacing the loader
        attributes with a 1-element list lets the existing train/val/eval
        code paths reuse the batch with no further changes: ``_infinite``
        cycles the list forever for training; the val/eval-modes loops just
        iterate once.
        """
        self.logger.warning(
            "SINGLE-SAMPLE OVERFIT: training and validation will replay one "
            "fixed batch. Use this only as a sanity check; loss should drive "
            "toward 0."
        )
        batch = next(iter(self.train_loader))
        self.train_loader = [batch]
        self.val_loader = [batch]

    def _print_param_table(self) -> None:
        unwrapped = self.accelerator.unwrap_model(self.model)
        shape = self.cfg.trainer.get("param_summary_input_shape", None)
        depth = int(self.cfg.trainer.param_summary_depth)
        example = None
        if shape is None:
            try:
                example = next(iter(self.train_loader))
            except StopIteration:
                example = None
        if not self.accelerator.is_main_process:
            return
        print_param_table(
            unwrapped,
            example_input=example,
            input_shape=tuple(shape) if shape is not None else None,
            depth=depth,
            logger=self.logger,
        )

    def _log_grad_norm(self, global_step: int) -> None:
        unwrapped = self.accelerator.unwrap_model(self.model)
        total_sq = 0.0
        for p in unwrapped.parameters():
            if p.grad is not None:
                total_sq += float(p.grad.detach().data.norm(2).item() ** 2)
        self.accelerator.log({"train/grad_norm": total_sq ** 0.5}, step=global_step)

    @staticmethod
    def _infinite(loader):
        while True:
            for batch in loader:
                yield batch
