"""Pretrained-weight loading for the Wan transition (strict, reported).

Two sources, one prefix rule each:

* ``kind="wan"`` — a Wan2.2-TI2V-5B directory (``config.json`` +
  ``diffusion_pytorch_model*.safetensors`` + index): ``X -> transition.X``.
* ``kind="openwam"`` — an OpenWAM checkpoint (``checkpoint_step_N.safetensors``
  + ``config.yaml``): ``video_backbone.dit.X -> transition.X`` and
  ``action_backbone.Y -> transition.action.Y``; ``proprio_encoder.*``,
  ``video_backbone.vae.*``, ``video_backbone.text_encoder.*`` are dropped.
* ``kind="openwam"`` + ``full=true`` — the WHOLE model:
  ``load_pretrained_openwam_full`` maps the adapters, ``proprio_encoder`` and
  the VAE onto their DPCModel twins too (``FULL_MAP_OPENWAM``); only the text
  encoder is dropped. It needs an encoder module that holds the Wan VAE as
  ``encoder.vae``; this release does not ship one.

The load is STRICT on the transition: every transition parameter must be
covered, except the groups the design re-initialises by construction
(``RE_INIT_PATTERNS``: the DINO patch embed / head projection live on
DPCModel, not here; OpenWAM's ``action_encoder`` / ``action_decoder`` are
dpc's ``a_in`` / ``a_head``). Any other missing key, any shape mismatch and
any unexpected transition-prefixed key raise. ``PretrainReport`` records the
counts and the exact keys per group.

Tensors are read lazily with ``safetensors.safe_open`` — the OpenWAM file
also carries the frozen umT5-XXL and VAE; only the mapped keys are
materialised.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

# checkpoint-side keys that have NO transition twin by design
RE_INIT_PATTERNS = {
    "wan": [r"^patch_embedding\.", r"^head\.head\."],
    "openwam": [
        r"^video_backbone\.dit\.patch_embedding\.",
        r"^video_backbone\.dit\.head\.head\.",
        r"^action_backbone\.action_encoder\.",
        r"^action_backbone\.action_decoder\.",
    ],
}
DROP_PATTERNS = {
    "wan": [],
    "openwam": [r"^proprio_encoder\.", r"^video_backbone\.vae\.", r"^video_backbone\.text_encoder\.", r"^vlm_backbone\."],
}


@dataclass
class PretrainReport:
    kind: str
    source: str
    loaded: list[str] = field(default_factory=list)          # transition keys loaded
    reinit_ckpt: list[str] = field(default_factory=list)     # ckpt keys skipped by design
    dropped_ckpt: list[str] = field(default_factory=list)    # ckpt keys outside the transition
    missing: list[str] = field(default_factory=list)         # transition keys not in ckpt (error when strict)
    unexpected: list[str] = field(default_factory=list)      # mapped ckpt keys the transition lacks (error when strict)
    shape_mismatch: list[str] = field(default_factory=list)  # (error)
    n_params_loaded: int = 0

    def groups(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for k in self.loaded:
            g = re.sub(r"\.\d+\.", ".N.", k)
            g = g.rsplit(".", 1)[0] if g.endswith((".weight", ".bias")) else g
            out[g] = out.get(g, 0) + 1
        return out

    def format(self) -> str:
        lines = [
            f"[wan_pretrained] kind={self.kind} source={self.source}",
            f"  loaded {len(self.loaded)} tensors / {self.n_params_loaded/1e6:.1f} M params",
            f"  re-initialised by design (ckpt keys without a twin): {len(self.reinit_ckpt)} "
            f"-> {sorted(set(re.sub(r'.N.', '.N.', re.sub(r'\.\d+\.', '.N.', k)) for k in self.reinit_ckpt))}",
            f"  dropped (outside the transition): {len(self.dropped_ckpt)}",
        ]
        if self.missing:
            lines.append(f"  MISSING in ckpt ({len(self.missing)}): {self.missing[:8]}{' ...' if len(self.missing) > 8 else ''}")
        if self.unexpected:
            lines.append(f"  UNEXPECTED ({len(self.unexpected)}): {self.unexpected[:8]}{' ...' if len(self.unexpected) > 8 else ''}")
        if self.shape_mismatch:
            lines.append(f"  SHAPE MISMATCH ({len(self.shape_mismatch)}): {self.shape_mismatch[:8]}")
        return "\n".join(lines)


def _shards(path: Path, kind: str) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    if kind == "wan":
        idx = path / "diffusion_pytorch_model.safetensors.index.json"
        if idx.exists():
            files = sorted(set(json.loads(idx.read_text())["weight_map"].values()))
            return [path / f for f in files]
        return sorted(path.glob("diffusion_pytorch_model*.safetensors"))
    files = sorted(path.glob("checkpoint_step_*.safetensors"))
    if not files:
        files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors under {path}")
    return files[-1:]  # the latest step


def map_key(kind: str, key: str) -> str | None:
    """Checkpoint key -> transition-relative key, or None when dropped."""
    if kind == "wan":
        return key
    if key.startswith("video_backbone.dit."):
        return key[len("video_backbone.dit."):]
    if key.startswith("action_backbone."):
        return "action." + key[len("action_backbone."):]
    return None


def _iter_ckpt_tensors(source: str | Path, kind: str, device):
    """Walk every tensor of the checkpoint's shards: yields ``(handle, key)``
    with the shard's ``safe_open`` handle still open (so the caller can
    ``get_slice`` / ``get_tensor`` on it)."""
    for shard in _shards(Path(source), kind):
        with safe_open(str(shard), framework="pt", device=str(device)) as f:
            for ck in f.keys():
                yield f, ck


def _copy_tensor(rep: PretrainReport, target: dict, f, ck: str, tk: str, *, dry_run: bool):
    """Shape-check ``ck`` against ``target[tk]``. On a match record it in
    ``rep`` (``loaded`` / ``n_params_loaded``) and ``copy_`` it (unless
    ``dry_run``) and return ``None``; otherwise return the
    ``(ckpt_shape, model_shape)`` pair for the caller's mismatch bucket."""
    shape = tuple(f.get_slice(ck).get_shape())
    if shape != tuple(target[tk].shape):
        return shape, tuple(target[tk].shape)
    rep.loaded.append(tk)
    rep.n_params_loaded += int(torch.tensor(shape).prod().item()) if shape else 1
    if not dry_run:
        target[tk].copy_(f.get_tensor(ck).to(target[tk].dtype))
    return None


def load_pretrained_transition(
    transition: nn.Module,
    source: str | Path,
    kind: str,
    *,
    strict: bool = True,
    device: torch.device | str = "cpu",
    dry_run: bool = False,
) -> PretrainReport:
    """Load the mapped tensors into ``transition`` (in place, ``copy_``);
    returns the report. ``dry_run=True`` checks keys/shapes without reading
    tensor data (used by the tests and by ``--cfg``-style preflights)."""
    if kind not in ("wan", "openwam"):
        raise ValueError(f"kind must be 'wan' or 'openwam', got {kind!r}")
    rep = PretrainReport(kind=kind, source=str(source))
    target = transition.state_dict()
    has_action = any(k.startswith("action.") for k in target)
    reinit_re = [re.compile(p) for p in RE_INIT_PATTERNS[kind]]
    drop_re = [re.compile(p) for p in DROP_PATTERNS[kind]]
    with torch.no_grad():
        for f, ck in _iter_ckpt_tensors(source, kind, device):
            if any(r.match(ck) for r in drop_re):
                rep.dropped_ckpt.append(ck)
                continue
            if any(r.match(ck) for r in reinit_re):
                rep.reinit_ckpt.append(ck)
                continue
            tk = map_key(kind, ck)
            if tk is None:
                rep.dropped_ckpt.append(ck)
                continue
            if tk.startswith("action.") and not has_action:
                rep.dropped_ckpt.append(ck)  # action-free dpc: no action tower built
                continue
            if tk not in target:
                rep.unexpected.append(ck)
                continue
            mismatch = _copy_tensor(rep, target, f, ck, tk, dry_run=dry_run)
            if mismatch is not None:
                rep.shape_mismatch.append(f"{ck}: ckpt {mismatch[0]} vs model {mismatch[1]}")
    seen = set(rep.loaded)
    rep.missing = sorted(k for k in target if k not in seen)
    if strict and (rep.missing or rep.unexpected or rep.shape_mismatch):
        raise RuntimeError("strict Wan/OpenWAM load failed:\n" + rep.format())
    return rep


# Full-model map for an OpenWAM checkpoint loaded AS IS into DPCModel: the
# adapters the transition-only load re-initialises land on their DPCModel
# twins, the proprio token encoder on ``lang_proprio`` and the VAE on the
# encoder.
FULL_MAP_OPENWAM = [
    (r"^video_backbone\.dit\.patch_embedding\.", "z_in.patch_embedding."),
    (r"^video_backbone\.dit\.head\.head\.", "z_head.head."),
    (r"^video_backbone\.dit\.", "transition."),
    (r"^action_backbone\.action_encoder\.", "a_in."),
    (r"^action_backbone\.action_decoder\.", "a_head."),
    (r"^action_backbone\.", "transition.action."),
    (r"^proprio_encoder\.", "lang_proprio."),
    (r"^video_backbone\.vae\.", "encoder.vae."),
]
FULL_DROP_OPENWAM = [r"^video_backbone\.text_encoder\.", r"^vlm_backbone\."]


def map_key_full(key: str) -> str | None:
    for pat, dst in FULL_MAP_OPENWAM:
        if re.match(pat, key):
            return re.sub(pat, dst, key, count=1)
    return None


def load_pretrained_openwam_full(
    model: nn.Module,
    source: str | Path,
    *,
    strict: bool = True,
    device: torch.device | str = "cpu",
    dry_run: bool = False,
) -> PretrainReport:
    """Load EVERY OpenWAM tensor into its DPCModel twin (``FULL_MAP_OPENWAM``);
    only the frozen text encoder / VLM are dropped. Strict = every model
    parameter covered, nothing unexpected, no shape mismatch. Requires an
    OpenWAM-shaped DPCModel (an encoder holding the Wan VAE, which this
    release does not ship, action_dim 80, ``lang_proprio_dim`` 80, linear z
    head, ``prediction_type=v``)."""
    rep = PretrainReport(kind="openwam_full", source=str(source))
    target = model.state_dict()
    drop_re = [re.compile(p) for p in FULL_DROP_OPENWAM]
    with torch.no_grad():
        for f, ck in _iter_ckpt_tensors(source, "openwam", device):
            if any(r.match(ck) for r in drop_re):
                rep.dropped_ckpt.append(ck)
                continue
            tk = map_key_full(ck)
            if tk is None or tk not in target:
                rep.unexpected.append(ck)
                continue
            mismatch = _copy_tensor(rep, target, f, ck, tk, dry_run=dry_run)
            if mismatch is not None:
                rep.shape_mismatch.append(f"{ck}: ckpt {mismatch[0]} vs model {mismatch[1]}")
    seen = set(rep.loaded)
    rep.missing = sorted(k for k in target if k not in seen)
    if strict and (rep.missing or rep.unexpected or rep.shape_mismatch):
        raise RuntimeError("strict OpenWAM full load failed:\n" + rep.format())
    return rep


# DPCModel twins of OpenWAM's non-transition modules that a transition-only
# ``kind="openwam"`` load can ALSO fill when the model carries them at the same
# shape: the 80-D action encoder / decoder and the proprio token. The DINO
# adapter (``z_in`` / ``z_head``) and the VAE have no twin there and stay
# re-initialised.
EXTRAS_OPENWAM = [
    (r"^action_backbone\.action_encoder\.", "a_in."),
    (r"^action_backbone\.action_decoder\.", "a_head."),
    (r"^proprio_encoder\.", "lang_proprio."),
]


def load_pretrained_openwam_extras(
    model: nn.Module, source: str | Path, *, device: torch.device | str = "cpu", dry_run: bool = False,
) -> PretrainReport:
    """Fill ``a_in`` / ``a_head`` / ``lang_proprio`` from an OpenWAM checkpoint
    where the model has them at the checkpoint's shape; every other extra key
    is reported (``reinit_ckpt`` = twin exists but the shape differs, i.e. the
    12-D action head; ``dropped_ckpt`` = no twin). Never strict: which extras
    apply is a property of the model config, not an error."""
    rep = PretrainReport(kind="openwam_extras", source=str(source))
    target = model.state_dict()
    pats = [(re.compile(p), dst) for p, dst in EXTRAS_OPENWAM]
    with torch.no_grad():
        for f, ck in _iter_ckpt_tensors(source, "openwam", device):
            for pat, dst in pats:
                if pat.match(ck):
                    break
            else:
                continue
            tk = pat.sub(dst, ck, count=1)
            if tk not in target:
                rep.dropped_ckpt.append(ck)
                continue
            if _copy_tensor(rep, target, f, ck, tk, dry_run=dry_run) is not None:
                rep.reinit_ckpt.append(ck)
    return rep


def apply_wan_pretrained(model: nn.Module, spec, logger=None) -> PretrainReport | None:
    """``model.wan_pretrained`` hook (train.py): ``spec`` is a mapping with
    ``source`` (dir or file), ``kind`` (wan | openwam) and optional
    ``strict`` (default True). Loads into ``model.transition``."""
    if not spec:
        return None
    src = spec["source"] if isinstance(spec, dict) else spec.source
    kind = spec["kind"] if isinstance(spec, dict) else spec.kind
    strict = bool(spec.get("strict", True)) if isinstance(spec, dict) else bool(getattr(spec, "strict", True))
    transition = getattr(model, "transition", None)
    if transition is None or type(transition).__name__ != "WanTransition":
        raise ValueError("model.wan_pretrained requires transition_type='wan'")
    full = bool(spec.get("full", False)) if isinstance(spec, dict) else bool(getattr(spec, "full", False))
    if full:
        if kind != "openwam":
            raise ValueError("wan_pretrained.full=true is only defined for kind='openwam'")
        rep = load_pretrained_openwam_full(model, src, strict=strict)
    else:
        rep = load_pretrained_transition(transition, src, kind, strict=strict)
        if kind == "openwam":
            extras = load_pretrained_openwam_extras(model, src)
            if logger is not None:
                logger.info("[wan_pretrained] extras: loaded %s (%.1f M params); shape-mismatch (re-init) %s; no twin %s",
                            sorted({k.rsplit(".", 1)[0] for k in extras.loaded}), extras.n_params_loaded / 1e6,
                            sorted({k.rsplit(".", 1)[0] for k in extras.reinit_ckpt}),
                            sorted({k.rsplit(".", 1)[0] for k in extras.dropped_ckpt}))
            rep.loaded += extras.loaded
            rep.n_params_loaded += extras.n_params_loaded
    if logger is not None:
        logger.info(rep.format())
        logger.info("[wan_pretrained] groups: %s", rep.groups())
    return rep
