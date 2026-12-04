import glob
import json
import os
from pathlib import Path

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf

# Class paths stored in run configs written before the method was renamed to DPC.
_TARGET_ALIASES = {
    "models.jeda.JedaModel": "models.dpc.DPCModel",
    "models.encoder.JedaEncoder": "models.encoder.DPCEncoder",
}


def load_run_config(path: str | os.PathLike) -> DictConfig:
    """Load a run's ``.hydra/config.yaml`` for instantiation on this machine.

    * Class paths of older runs are mapped to the current names (``_TARGET_ALIASES``).
    * ``encoder.backbone_weights`` is the DINOv3 file that initialised the encoder. The checkpoint overwrites its
      values, but the file is still read to build the backbone. If the stored path does not exist here, the file
      of the same name under ``$DINOV3_DIR`` is used.
    * ``DPC_USE_FA4=0`` (or 1) in the environment replaces ``model.use_fa4``, for a machine where FlashAttention-4 does
      not work.

    The config is never resolved as a whole: ``trainer.run_name`` uses the Hydra-only ``${now:}`` resolver.
    """
    cfg = OmegaConf.load(str(path))
    _remap(cfg)
    fa4 = os.environ.get("DPC_USE_FA4")
    if fa4 and "model" in cfg and "use_fa4" in cfg.model:
        cfg.model.use_fa4 = fa4.lower() not in ("0", "false", "no")
    return cfg


def _remap(node) -> None:
    if isinstance(node, DictConfig):
        if node._is_none() or node._is_missing() or node._is_interpolation():
            return
        target = node._get_node("_target_")
        if target is not None and target._value() in _TARGET_ALIASES:
            node["_target_"] = _TARGET_ALIASES[target._value()]
        weights = node._get_node("backbone_weights")
        value = weights._value() if weights is not None and not weights._is_interpolation() else None
        root = os.environ.get("DINOV3_DIR")
        if isinstance(value, str) and root and not Path(value).exists():
            node["backbone_weights"] = str(Path(root) / Path(value).name)
        for key in node:
            _remap(node._get_node(key))
    elif isinstance(node, ListConfig):
        if node._is_none() or node._is_missing() or node._is_interpolation():
            return
        for i in range(len(node)):
            _remap(node._get_node(i))


def save_checkpoint(accelerator, output_dir: str | os.PathLike, step: int, logger=None) -> Path:
    """Save full training state via accelerator.save_state.

    Layout:
        ${output_dir}/checkpoint-${step}/
            pytorch_model.bin, optimizer.bin, scheduler.bin, ...
            metadata.json  -> {"step": step}
    """
    save_path = Path(output_dir) / f"checkpoint-{step}"
    accelerator.save_state(save_path)
    if accelerator.is_main_process:
        (save_path / "metadata.json").write_text(json.dumps({"step": step}))
        if logger is not None:
            logger.info(f"Saved checkpoint to {save_path}")
    return save_path


def find_latest_checkpoint(output_dir: str | os.PathLike) -> Path | None:
    candidates = glob.glob(os.path.join(str(output_dir), "checkpoint-*"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: int(p.rsplit("-", 1)[-1]))
    return Path(candidates[-1])


def load_model_weights(
    model,
    checkpoint_path: str | os.PathLike,
    logger=None,
    allow_missing_prefixes: tuple[str, ...] = ("task_head.",),
) -> Path:
    """Weight-only init from an ``accelerator.save_state`` checkpoint.

    Starts a NEW run whose model weights come from a converged base run, while
    the optimizer, scheduler, RNG, and step counter start fresh. This is not a
    resume — ``auto_resume`` restores full training state into the same run;
    this loads tensors into a differently-configured run (e.g. new lr
    schedule, hook switched on).

    ``checkpoint_path`` may be a run dir (its latest ``checkpoint-*`` is
    used) or a specific ``checkpoint-*`` dir. Strictness: unexpected keys
    (checkpoint has tensors the model lacks) are always an error; missing
    keys are allowed only under ``allow_missing_prefixes`` — by default the
    task heads, which a fine-tune can build fresh on top of a base without
    them.
    """
    path = Path(checkpoint_path)
    if not path.name.startswith("checkpoint-"):
        latest = find_latest_checkpoint(path)
        if latest is None:
            raise FileNotFoundError(f"no checkpoint-* under {path}")
        path = latest
    weights = next(
        (path / n for n in ("model.safetensors", "pytorch_model.bin") if (path / n).exists()),
        None,
    )
    if weights is None:
        raise FileNotFoundError(f"no model weights file in {path}")
    if weights.suffix == ".safetensors":
        from safetensors.torch import load_file

        sd = load_file(str(weights))
    else:
        sd = torch.load(weights, map_location="cpu", weights_only=True)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(
            f"init_from checkpoint has {len(unexpected)} keys the model "
            f"lacks (config mismatch?): {sorted(unexpected)[:8]} ...")
    bad_missing = [k for k in missing
                   if not any(k.startswith(p) for p in allow_missing_prefixes)]
    if bad_missing:
        raise RuntimeError(
            f"init_from leaves {len(bad_missing)} model keys uninitialized "
            f"outside {allow_missing_prefixes}: {sorted(bad_missing)[:8]} ...")
    if logger is not None:
        logger.info(
            f"[init_from] loaded {len(sd)} tensors from {weights}; "
            f"{len(missing)} keys start fresh"
            + (f" (all under {allow_missing_prefixes})" if missing else ""))
    return path


@torch.no_grad()
def zero_slot_weights(model, slots, logger=None) -> dict[str, int]:
    """Zero the weights that read / write the u80 action / proprio slots ``slots`` (e.g. the DROID joint slots),
    for a base that never trained them (masked slots: weight decay only).

    Zeroed when present: the ``lang_proprio`` and ``lang_proprio_mask_in`` input columns (the proprio token reads
    exactly what it read in the base), the ``a_head`` output rows and bias (the slots' velocity starts at 0, so
    their loss sends no gradient into the trunk before the rows grow) and the action_seq skip conditioner's
    ``skip_cond.in_proj`` input columns of every chunk row (column k·action_dim + slot). ``a_in`` is left: it was
    trained on the noise those slots carried. The inputs of every zeroed column are non-zero once the slots are
    live, so each still gets a gradient. Call it after ``load_model_weights`` on the init_from path only (an
    auto-resume then restores the trained values). Returns {tensor: zeroed entries}."""
    ad = int(model.action_dim)
    slots = sorted({int(s) for s in slots})
    if not slots or slots[0] < 0 or slots[-1] >= ad:
        raise ValueError(f"init zero slots {slots} outside [0, {ad})")
    done: dict[str, int] = {}

    def cols(w: torch.Tensor, idx: list[int], name: str) -> None:
        w[:, idx] = 0.0
        done[name] = w.shape[0] * len(idx)

    lp = getattr(model, "lang_proprio", None)
    if lp is not None:
        if lp.weight.shape[1] != ad:
            raise ValueError(f"lang_proprio reads {lp.weight.shape[1]} dims, not the {ad} action slots")
        cols(lp.weight, slots, "lang_proprio.weight")
    lm = getattr(model, "lang_proprio_mask_in", None)
    if lm is not None:
        cols(lm.weight, slots, "lang_proprio_mask_in.weight")
    head = getattr(model, "a_head", None)
    if head is not None:
        head.weight[slots, :] = 0.0
        done["a_head.weight"] = len(slots) * head.weight.shape[1]
        if head.bias is not None:
            head.bias[slots] = 0.0
            done["a_head.bias"] = len(slots)
    sc = getattr(model, "skip_cond", None)
    proj = getattr(sc, "in_proj", None)
    if proj is not None and getattr(sc, "chunk_dim", None) == int(model.action_chunk_size) * ad:
        cols(proj.weight, [k * ad + s for k in range(int(model.action_chunk_size)) for s in slots],
             "skip_cond.in_proj.weight")
    if logger is not None:
        logger.info(f"[init_from] zeroed slots {slots[0]}-{slots[-1]} ({len(slots)}): {done}")
    return done


def auto_resume(accelerator, output_dir: str | os.PathLike, logger=None, strict: bool = True) -> int:
    """Glob ${output_dir}/checkpoint-* and load the latest. Returns the step
    to resume from (0 if no checkpoint found).
    """
    accelerator.wait_for_everyone()
    latest = find_latest_checkpoint(output_dir)
    if latest is None:
        if logger is not None:
            logger.info("No checkpoint found; training from scratch.")
        return 0

    if logger is not None:
        logger.info(f"Resuming from {latest}")
    accelerator.load_state(str(latest), strict=strict)
    metadata_path = latest / "metadata.json"
    if metadata_path.exists():
        step = int(json.loads(metadata_path.read_text())["step"])
    else:
        step = int(latest.name.rsplit("-", 1)[-1])
    if logger is not None:
        logger.info(f"Resumed at step {step}")
    return step
