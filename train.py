"""Training entry point.

Run from the repo root:
    python train.py                               # uses configs/config.yaml
    python train.py trainer.fast_dev_run=true     # 2-iter smoke test
    python train.py trainer.wandb_enabled=false   # no wandb
    bash scripts/train.sh                         # multi-GPU via accelerate
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import hydra
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.data_loader import IterableDatasetShard
from accelerate.utils import DDPCommunicationHookType, DistributedDataParallelKwargs, InitProcessGroupKwargs
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

from trainer import Trainer
from utils.logging import setup_logger
from utils.optim import build_param_groups, build_scheduler
from utils.seeding import set_seed


def _passthrough_iterable_shard(loader) -> bool:
    """Make accelerate's ``IterableDatasetShard`` around ``loader``'s dataset a pass-through.

    ``accelerator.prepare`` wraps every torch IterableDataset in ``IterableDatasetShard``
    when num_processes > 1 and dispatch_batches=False. Our IterableDatasets already split
    their stream per (rank, worker) (``_filtered_schedule`` in data/lerobot_robocasa.py and
    data/lerobot_droid.py), so the wrapper re-shards it: every worker builds
    ``batch_size x world`` samples per batch, keeps ``batch_size`` of them and buffers two
    such chunks, which can make the loaders slower than the model.
    ``batch_size = num_processes = 1, process_index = 0`` turns
    ``IterableDatasetShard.__iter__`` into a pass-through (real batch 1, slice [0, 1)).
    Must run before the loader's first ``iter()``: workers copy it at fork.
    """
    ds = getattr(loader, "dataset", None)
    if not isinstance(ds, IterableDatasetShard):
        return False
    ds.batch_size, ds.num_processes, ds.process_index = 1, 1, 0
    return True


def _ddp_kwargs(cfg: DictConfig) -> list[DistributedDataParallelKwargs]:
    """``trainer.ddp.*`` -> [DistributedDataParallelKwargs], or [] when every knob is
    null, so a run that never sets them gets the accelerate / torch defaults."""
    d = OmegaConf.select(cfg, "trainer.ddp") or {}
    kw = {
        k: d[k]
        for k in ("broadcast_buffers", "bucket_cap_mb", "gradient_as_bucket_view", "static_graph")
        if d.get(k) is not None
    }
    if d.get("comm_hook"):
        if cfg.trainer.get("debug_skip_grad_sync", False) and str(d["comm_hook"]).lower() != "no":
            # DDP accepts one comm hook; the debug knob registers its own no-op hook.
            raise ValueError(
                f"trainer.debug_skip_grad_sync=true (a no-op comm hook) and trainer.ddp.comm_hook="
                f"{d['comm_hook']!r} both register a DDP comm hook — unset one of them"
            )
        kw["comm_hook"] = DDPCommunicationHookType(str(d["comm_hook"]).lower())
    return [DistributedDataParallelKwargs(**kw)] if kw else []

# One custom resolver for convenience: ${divide:a,b} -> a // b.
OmegaConf.register_new_resolver("divide", lambda x, y: x // y, replace=True)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # Hydra has chdir'd into the run directory.
    run_dir = os.getcwd()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    log_with = "wandb" if cfg.trainer.wandb_enabled and not cfg.trainer.fast_dev_run else None
    # `dispatch_batches=False` keeps every rank iterating its own loader.
    # Required for our IterableDataset path (data/lerobot_droid.py → ShardedLeRobotDroidDataset),
    # which already partitions shards per (rank, worker) internally; the default `True` would
    # also fail anyway because batches contain non-tensor `language: list[str]` fields that
    # accelerate's broadcast can't `concatenate`.
    accelerator = Accelerator(
        mixed_precision=cfg.trainer.mixed_precision,
        gradient_accumulation_steps=cfg.trainer.gradient_accumulation_steps,
        log_with=log_with,
        project_dir=os.path.join(run_dir, "logs"),
        # non_blocking: async H2D for the pinned loader batches. Copy scheduling
        # only: values, RNG stream and data order are untouched; a no-op for
        # loaders without pin_memory.
        dataloader_config=DataLoaderConfiguration(
            dispatch_batches=False, non_blocking=True
        ),
        # Our DDP convention keeps the GLOBAL batch at the recipe value
        # (per-device batch_size is divided by hand), so the LR schedule must
        # advance once per optimizer step. The default (True) steps a
        # prepare()'d scheduler num_processes× per step, because it assumes DDP
        # multiplies the global batch. The scheduler stays in prepare() for
        # checkpoint/resume; the Trainer gates .step() on sync_gradients so
        # gradient accumulation still advances it once per real step.
        step_scheduler_with_optimizer=False,
        # NCCL's default 10-min collective timeout is shorter than a cold
        # first `torch.compile` under DDP: ranks finish compiling at different
        # times and the fast ones sit in the step-0 allreduce until the
        # watchdog kills the job. Inert for single-process runs.
        # DPC_PG_TIMEOUT_S allows a shorter watchdog when diagnosing a hang.
        kwargs_handlers=[
            InitProcessGroupKwargs(
                timeout=timedelta(seconds=int(os.environ.get("DPC_PG_TIMEOUT_S", 7200)))
            ),
            *_ddp_kwargs(cfg),
        ],
    )

    log_file = os.path.join(run_dir, f"log_rank{accelerator.process_index}.txt")
    logger = setup_logger(
        name="dpc",
        level="INFO",
        output_file=log_file,
        is_main_process=accelerator.is_main_process,
    )

    if accelerator.is_main_process:
        logger.info(f"Run dir: {run_dir}")
        logger.info("Config:\n" + OmegaConf.to_yaml(cfg, resolve=True))

    set_seed(cfg.seed, device_specific=True)

    if log_with == "wandb":
        # Display name: trainer.wandb_name, else run_name (which also names the run dir). The run id stays
        # WANDB_RUN_ID / random.
        accelerator.init_trackers(
            project_name=cfg.trainer.wandb_project,
            config=OmegaConf.to_container(cfg, resolve=True),
            init_kwargs={
                "wandb": {
                    "name": cfg.trainer.get("wandb_name") or cfg.trainer.run_name,
                    "tags": list(cfg.trainer.wandb_tags),
                }
            },
        )

    # model.require_target_encoder: refuse a launch without trainer.target_encoder_decay
    # here, before the loaders build, instead of training silently without the EMA target
    # encoder (below, at the target_encoder block).
    from utils.ema import check_target_encoder_cfg

    check_target_encoder_cfg(cfg)

    # image_size as [H, W] means an exact resize in the loader and normalization only in the encoder. The two keys have
    # no interpolation, and a data int with a list encoder would train on the center crop with no error.
    from utils.image_fit import check_image_fit

    check_image_fit(OmegaConf.select(cfg, "data.image_size"), OmegaConf.select(cfg, "model.encoder.image_size"))

    # Build dataset/model from Hydra _target_s.
    train_loader, val_loader = hydra.utils.instantiate(cfg.data)
    model: torch.nn.Module = hydra.utils.instantiate(cfg.model)
    lattice = getattr(model, "lattice_line", lambda: None)()
    if lattice:
        logger.info(lattice)

    # Weight-only init from a finished run (fine-tunes: base weights + fresh
    # optimizer/scheduler/step). Applied to the pristine model BEFORE
    # prepare/EMA, so the EMA also starts from the base. If this run later
    # resumes from its own checkpoint-*, auto_resume overwrites these tensors.
    if cfg.trainer.get("init_from", None):
        from utils.checkpoint import load_model_weights

        # hydra.job.chdir=true: cwd is the NEW run dir, so a repo-relative
        # path like outputs/<base_run> must resolve against the launch cwd.
        init_path = Path(cfg.trainer.init_from)
        if not init_path.is_absolute():
            init_path = Path(hydra.utils.get_original_cwd()) / init_path
        load_model_weights(model, init_path, logger=logger)
        # Slots the base never trained (masked there) that this run makes live start at zero
        # (utils.checkpoint.zero_slot_weights); init_from only, so an auto-resume keeps the trained values.
        zero_slots = cfg.trainer.get("init_zero_slots", None)
        if zero_slots:
            from utils.checkpoint import zero_slot_weights

            zero_slot_weights(model, list(zero_slots), logger=logger)

    # Wan transition: pretrained Wan2.2-TI2V-5B / OpenWAM weights into the
    # transition (strict prefix-rule load, reported), BEFORE prepare/EMA like
    # init_from. Lives here, not in DPCModel.__init__, so serving and tests
    # that re-instantiate the config never trigger this large read.
    wan_pretrained = OmegaConf.select(cfg, "model.wan_pretrained")
    if wan_pretrained:
        from models.wan.load import apply_wan_pretrained

        spec = OmegaConf.to_container(wan_pretrained, resolve=True)
        src = Path(str(spec["source"]))
        if not src.is_absolute():
            src = Path(hydra.utils.get_original_cwd()) / src
        spec["source"] = str(src)
        apply_wan_pretrained(accelerator.unwrap_model(model), spec, logger=logger)

    # Proprioception: fill the model's state-normalization buffers from the
    # dataset before training. They then travel inside every checkpoint, so
    # serving/benchmark pass raw state with no stats-file dependency. Rank 0
    # computes (one pass over the filtered episodes, cached as a meta/ sidecar);
    # the other ranks read the cache.
    if getattr(accelerator.unwrap_model(model), "state_dim", 0) > 0:
        import importlib

        # Loaders that normalize state themselves (data.lerobot_mixture) expose
        # ``compute_state_stats_from_cfg(cfg.data)``; otherwise the RoboCasa
        # min/max sidecar path.
        data_mod = importlib.import_module(str(cfg.data._target_).rsplit(".", 1)[0])
        from_cfg = getattr(data_mod, "compute_state_stats_from_cfg", None)
        with accelerator.main_process_first():
            if from_cfg is not None:
                stats = from_cfg(cfg.data)
                source = f"{data_mod.__name__}.compute_state_stats_from_cfg"
            else:
                from data.lerobot_robocasa import compute_state_stats

                stats = compute_state_stats(
                    cfg.data.dataset_path,
                    task_filter=OmegaConf.select(cfg, "data.task_filter"),
                )
                source = f"{cfg.data.dataset_path} (task_filter={OmegaConf.select(cfg, 'data.task_filter')})"
        accelerator.unwrap_model(model).set_state_norm(stats["min"], stats["max"])
        logger.info("[state] set_state_norm from %s", source)

    # Optimizer: build param groups manually, then pass them as `params=` to
    # the Hydra-instantiated optimizer class. We strip our custom fields
    # (`zero_wd_on_bias_and_norm`, `backbone_lr_scale`) from the cfg so they
    # don't get forwarded. backbone_lr_scale puts the unfrozen encoder backbone
    # into its own last group at scale × lr, wd 0; build_param_groups raises on
    # a scale/unfreeze mismatch.
    backbone_lr_scale = cfg.optimizer.get("backbone_lr_scale", None)
    param_groups = build_param_groups(
        model,
        weight_decay=float(cfg.optimizer.weight_decay),
        zero_wd_on_bias_and_norm=bool(cfg.optimizer.get("zero_wd_on_bias_and_norm", True)),
        backbone_lr=(
            float(cfg.optimizer.lr) * float(backbone_lr_scale)
            if backbone_lr_scale is not None
            else None
        ),
    )
    _custom_opt_keys = {"zero_wd_on_bias_and_norm", "backbone_lr_scale"}
    opt_cfg = OmegaConf.create(
        {k: v for k, v in cfg.optimizer.items() if k not in _custom_opt_keys}
    )
    optimizer = hydra.utils.instantiate(opt_cfg, params=param_groups, _convert_="object")

    scheduler = build_scheduler(optimizer, cfg.scheduler)

    # EMA must be deepcopied from the PRISTINE model, before accelerator.prepare
    # monkey-patches forward (mixed-precision autocast wrapper). A copy taken
    # after prepare produces corrupt forwards under bf16 (finite garbage or NaN
    # losses) even though its parameter values are exact.
    ema = None
    if cfg.trainer.use_ema:
        from utils.ema import build_ema

        ema = build_ema(
            model, decay=float(cfg.trainer.ema_decay), device=accelerator.device
        )

    # EMA target encoder (trainer.target_encoder_decay): same rule, a
    # copy of the PRISTINE model.encoder, before prepare. Built AFTER the model
    # EMA on purpose: the model-EMA deepcopy must not carry a (then never
    # updated) copy of the target inside DPCModel's holder. Attached to the
    # raw model here, after build_param_groups (it is not a registered
    # submodule, so neither the optimizer, DDP nor the state_dict ever see it);
    # the Trainer updates + checkpoints it.
    target_encoder = None
    if cfg.trainer.get("target_encoder_decay", None) is not None:
        from utils.ema import build_target_encoder

        target_encoder = build_target_encoder(
            accelerator.unwrap_model(model).encoder,
            decay=float(cfg.trainer.target_encoder_decay),
            device=accelerator.device,
        )
        accelerator.unwrap_model(model).set_target_encoder(target_encoder)
        if accelerator.is_main_process:
            logger.info(
                "[target_encoder] EMA target encoder ON: decay=%s, %d params (frozen); "
                "R's z stream + loss_z target read xi, G's context reads the online encoder",
                cfg.trainer.target_encoder_decay,
                sum(p.numel() for p in target_encoder.module.parameters()),
            )

    # Frozen modules a model keeps OUTSIDE its state_dict (models/zdec VideoDecoder: the frozen ξ encoder + the VAE),
    # built here: after the model EMA (whose deepcopy must not carry them) and before prepare; the EMA copy gets the
    # same objects, so its shadow val pass reads the same frozen ξ / VAE without a second copy in memory.
    if hasattr(accelerator.unwrap_model(model), "build_frozen"):
        frozen = accelerator.unwrap_model(model).build_frozen(accelerator.device)
        accelerator.unwrap_model(model).attach_frozen(frozen)
        if ema is not None:
            ema.module.attach_frozen(frozen)
        if accelerator.is_main_process:
            logger.info("[frozen] attached %s (%d params, not trained, not checkpointed)",
                        " + ".join(type(m).__name__ for m in frozen), sum(p.numel() for m in frozen for p in m.parameters()))

    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )
    # accelerate re-shards IterableDatasets that already shard per (rank, worker); see
    # _passthrough_iterable_shard and configs/trainer/default.yaml accelerate_train_shard.
    if accelerator.num_processes > 1 and isinstance(getattr(train_loader, "dataset", None), IterableDatasetShard):
        if cfg.trainer.get("accelerate_train_shard", True):
            logger.warning(
                "[data] train loader re-sharded by accelerate's IterableDatasetShard: every loader "
                "worker builds %dx the samples its rank trains on (effective per-shard-visit sampling "
                "= data.shard_sampling_rate / %d). trainer.accelerate_train_shard=false removes it.",
                accelerator.num_processes, accelerator.num_processes,
            )
        elif _passthrough_iterable_shard(train_loader):
            logger.info(
                "[data] trainer.accelerate_train_shard=false: accelerate's IterableDatasetShard on the "
                "train loader is a pass-through; the dataset's own (rank, worker) sharding feeds each rank."
            )
    if cfg.trainer.get("debug_skip_grad_sync", False) and isinstance(
        model, torch.nn.parallel.DistributedDataParallel
    ):
        # Throughput probe only (configs/trainer/default.yaml): a no-op comm hook
        # removes the gradient all-reduce. accelerator.no_sync is NOT honoured by
        # torch.compile(DDP), which still runs every bucket all-reduce.
        def _no_allreduce(state, bucket):
            fut = torch.futures.Future()
            fut.set_result(bucket.buffer())
            return fut

        model.register_comm_hook(None, _no_allreduce)

    # Whole-model torch.compile. Skipped under fast_dev_run so the 1-3 min
    # Inductor warmup doesn't slow down smoke tests. Applied AFTER
    # accelerator.prepare per HF recommendation so the DDP wrapper is in
    # place first.
    if cfg.trainer.get("compile", False) and not cfg.trainer.fast_dev_run:
        mode = cfg.trainer.get("compile_mode", "default")
        # Keep eager ATen RNG ops inside compiled graphs. Inductor's own RNG
        # lowering (fallback_random=False, the torch default) draws DIFFERENT
        # τ/ε values for the same seed state, which changes the training
        # trajectory. With the fallback, compiled runs consume the same RNG
        # stream as eager.
        import torch._inductor.config as inductor_config

        inductor_config.fallback_random = True
        # Context dropout switches among a few static BlockMask variants
        # mid-run. Their internal index tensors differ in shape, so the first
        # dropped step reorders dynamo's LRU graph cache between a checkpointed
        # forward and its recompute; the recompute then picks a DIFFERENT
        # compiled graph and dies with CheckpointError (pytorch#166926). The
        # error message suggests disabling LRU cache reordering.
        if float(OmegaConf.select(cfg, "model.context_dropout_prob") or 0) > 0:
            torch._C._dynamo.eval_frame._set_lru_cache(False)
            # These two settings are not sufficient on torch 2.13: context
            # dropout does NOT compose with torch.compile + activation
            # checkpointing there. Use trainer.compile=false for such runs.
            torch._dynamo.config.automatic_dynamic_shapes = False
            if accelerator.is_main_process:
                logger.warning(
                    "[compile] context_dropout + compile is KNOWN-BROKEN on "
                    "torch 2.13 (CheckpointError at the first dropped step; "
                    "pytorch#166926 — mitigations wired but insufficient). "
                    "Use trainer.compile=false for dropout arms.")
        if accelerator.is_main_process:
            logger.info(f"Compiling model with torch.compile(mode={mode!r})")
        model = torch.compile(model, mode=mode, fullgraph=False)

    trainer = Trainer(
        accelerator=accelerator,
        cfg=cfg,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        logger=logger,
        ema=ema,
        target_encoder=target_encoder,
    )
    trainer.fit()


if __name__ == "__main__":
    load_dotenv()
    main()
