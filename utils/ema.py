"""EMA via torch.optim.swa_utils.AveragedModel.

Usage in the trainer:

    ema = build_ema(unwrapped_model, decay=0.9999, device=accelerator.device)
    accelerator.register_for_checkpointing(ema)  # save/load with state

    # after each optimizer step:
    ema.update_parameters(unwrapped_model)

    # at eval time, run forward on the EMA model directly:
    out = ema(*batch)

The returned object is `torch.optim.swa_utils.AveragedModel` — itself an
`nn.Module` whose parameters are the EMA of the source model. The exponential
averaging is wired via `get_ema_multi_avg_fn(decay)`, which is the canonical
torch helper for EMA (vs. the default uniform-average behavior of SWA).

Non-float buffers (the int64 layout indices ``z_idx`` / ``pos_ids`` / the
encoder's ``pos``, bool masks) are COPIED from the source model on every
update, never averaged: torch's helper runs
``p_ema.copy_(p_ema * decay + p_model * (1 - decay))`` on them, which computes
in float32 and truncates on the copy back, so an index v can come back as
v - 1 and keep stepping down. Float parameters and buffers go through the
unchanged helper, bit for bit.
"""

import torch
from torch.nn import Module
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


def ema_multi_avg_fn(decay: float):
    """``get_ema_multi_avg_fn(decay)`` for float / complex groups; a non-float group is copied from the model.
    ``AveragedModel.update_parameters`` groups tensors by (device, dtype), so every call sees one dtype."""
    lerp = get_ema_multi_avg_fn(decay)

    @torch.no_grad()
    def ema_update(ema_param_list, current_param_list, n_averaged):
        if torch.is_floating_point(ema_param_list[0]) or torch.is_complex(ema_param_list[0]):
            lerp(ema_param_list, current_param_list, n_averaged)
        else:
            for p_ema, p_model in zip(ema_param_list, current_param_list):
                p_ema.copy_(p_model)

    return ema_update


def build_ema(model: Module, decay: float = 0.9999, device=None) -> AveragedModel:
    return AveragedModel(
        model,
        multi_avg_fn=ema_multi_avg_fn(decay),
        device=device,
        use_buffers=True,
    )


def build_target_encoder(encoder: Module, decay: float, device=None) -> AveragedModel:
    """EMA target encoder ξ = EMA(θ) for ``trainer.target_encoder_decay``.

    The same ``AveragedModel`` + ``get_ema_multi_avg_fn`` as the model EMA,
    built from the online encoder module (``model.encoder``) — like the model
    EMA it must be built from the PRISTINE model before ``accelerator.prepare``
    (train.py). Differences: every parameter is frozen (``requires_grad=False``
    — the target never receives a gradient; ``DPCModel.set_target_encoder``
    refuses a trainable one) and the copy is put in eval mode once (it is not a
    registered submodule, so the trainer's ``model.train()`` / ``eval()`` never
    reach it; the DPCEncoder backbone is eval-only anyway).

    Update after every optimizer step with
    ``target.update_parameters(unwrapped_model.encoder)``. NB AveragedModel's
    first update (``n_averaged == 0``) is a straight COPY; the decay applies
    from the second update on.
    """
    target = build_ema(encoder, decay=decay, device=device)
    for p in target.parameters():
        p.requires_grad_(False)
    target.eval()
    return target


def check_target_encoder_cfg(cfg) -> None:
    """Refuse a config whose model needs the EMA target encoder (``model.require_target_encoder``, e.g.
    ``model=dpc_wam``) while ``trainer.target_encoder_decay`` is unset. train.py calls it before the
    loaders build; ``DPCModel`` refuses a training forward without the target as the backstop."""
    if cfg.model.get("require_target_encoder", False) and cfg.trainer.get("target_encoder_decay", None) is None:
        raise ValueError(
            "model.require_target_encoder=true but trainer.target_encoder_decay is null: this model config "
            "assumes the EMA target encoder (the RoboCasa recipe ran 0.999). Set "
            "trainer.target_encoder_decay=<decay>; without it train.py would skip the target silently."
        )
