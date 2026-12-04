"""Optimizer + LR scheduler helpers."""

import math

import torch
from omegaconf import DictConfig
from torch.optim.lr_scheduler import LambdaLR


def _is_no_decay(name: str, param: torch.nn.Parameter) -> bool:
    if param.ndim < 2:
        return True
    lname = name.lower()
    return any(k in lname for k in ("bias", "norm", "ln", "embedding", "embed", "gamma"))


def build_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
    zero_wd_on_bias_and_norm: bool,
    backbone_lr: float | None = None,
    backbone_prefix: str = "encoder.backbone.",
):
    """Two-group setup: parameters that should skip weight decay (biases,
    normalization, embeddings) get wd=0; the rest get wd=`weight_decay`.

    If `zero_wd_on_bias_and_norm` is False, the base setup is a single group.

    ``backbone_lr`` (end-to-end training): trainable params under
    ``backbone_prefix`` go into their own group with that absolute lr and
    wd=0, appended LAST — never group 0, because ``build_scheduler`` reads
    ``base_lr`` from ``param_groups[0]``. Trainable backbone params with
    ``backbone_lr=None`` are a loud error: they would otherwise silently train
    at the main lr.
    """
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    backbone = [(n, p) for n, p in named if n.startswith(backbone_prefix)]
    if backbone and backbone_lr is None:
        raise ValueError(
            f"{len(backbone)} trainable params under {backbone_prefix!r} but "
            "no backbone lr configured — set optimizer.backbone_lr_scale "
            "(e2e recipe: 0.1) or freeze the backbone"
        )
    if backbone_lr is not None and not backbone:
        raise ValueError(
            "optimizer.backbone_lr_scale is set but no trainable params match "
            f"{backbone_prefix!r} — set encoder.trainable_backbone=true or "
            "drop the scale"
        )
    main = [(n, p) for n, p in named if not n.startswith(backbone_prefix)]

    if not zero_wd_on_bias_and_norm:
        groups = [{"params": [p for _, p in main], "weight_decay": weight_decay}]
    else:
        decay, no_decay = [], []
        for name, param in main:
            (no_decay if _is_no_decay(name, param) else decay).append(param)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
    if backbone:
        groups.append(
            {
                "params": [p for _, p in backbone],
                "lr": float(backbone_lr),
                "weight_decay": 0.0,
            }
        )
    return groups


def _cosine_with_warmup(warmup_steps: int, num_training_steps: int, base_lr: float, end_lr: float):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, num_training_steps - warmup_steps))
        progress = min(1.0, progress)
        ratio = 0.5 * (1.0 + math.cos(math.pi * progress))
        return (end_lr + (base_lr - end_lr) * ratio) / base_lr

    return lr_lambda


def _linear_with_warmup(warmup_steps: int, num_training_steps: int, base_lr: float, end_lr: float):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, num_training_steps - warmup_steps))
        progress = min(1.0, progress)
        return (end_lr + (base_lr - end_lr) * (1.0 - progress)) / base_lr

    return lr_lambda


def _constant_with_warmup(warmup_steps: int, *_):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return 1.0

    return lr_lambda


def _wsd_with_warmup(
    warmup_steps: int,
    num_training_steps: int,
    base_lr: float,
    end_lr: float,
    decay_start: int | None = None,
    decay_steps: int = 0,
    decay_shape: str = "1-sqrt",
):
    """Warmup-stable-decay: linear warmup, flat at peak, then a cooldown.

    ``decay_start`` is an ABSOLUTE step (None = stay at peak: the stable run).
    The schedule is rebuilt from the config on every resume and only
    ``last_epoch`` is restored, so a cooldown branch is a resume of a
    stable-phase checkpoint with ``decay_start`` set, and a stable run is
    extended by relaunching with a later ``decay_start``. ``num_training_steps``
    is unused (kept so every scheduler shares one signature).
    """
    if decay_shape not in ("1-sqrt", "linear"):
        raise ValueError(f"decay_shape must be '1-sqrt' or 'linear', got {decay_shape!r}")
    if decay_start is not None:
        if decay_start < warmup_steps:
            raise ValueError(f"decay_start {decay_start} < warmup_steps {warmup_steps}")
        if decay_steps <= 0:
            raise ValueError(f"decay_steps must be > 0 when decay_start is set, got {decay_steps}")

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        if decay_start is None or step < decay_start:
            return 1.0
        progress = min(1.0, float(step - decay_start) / float(decay_steps))
        ratio = 1.0 - math.sqrt(progress) if decay_shape == "1-sqrt" else 1.0 - progress
        return (end_lr + (base_lr - end_lr) * ratio) / base_lr

    return lr_lambda


SCHEDULERS = {
    "cosine": _cosine_with_warmup,
    "linear": _linear_with_warmup,
    "constant": _constant_with_warmup,
    "wsd": _wsd_with_warmup,
}


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: DictConfig) -> LambdaLR:
    name = cfg.name
    if name not in SCHEDULERS:
        raise ValueError(f"Unknown scheduler '{name}'. Available: {list(SCHEDULERS)}")
    base_lr = optimizer.param_groups[0]["lr"]
    extra = {}
    if name == "wsd":
        ds = cfg.get("decay_start", None)
        extra = dict(
            decay_start=None if ds is None else int(ds),
            decay_steps=int(cfg.get("decay_steps", 0) or 0),
            decay_shape=str(cfg.get("decay_shape", "1-sqrt")),
        )
    fn = SCHEDULERS[name](
        warmup_steps=int(cfg.warmup_steps),
        num_training_steps=int(cfg.num_training_steps),
        base_lr=float(base_lr),
        end_lr=float(cfg.end_lr),
        **extra,
    )
    return LambdaLR(optimizer, fn)
