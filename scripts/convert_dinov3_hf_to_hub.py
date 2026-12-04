"""Convert a HuggingFace DINOv3 checkpoint into the original torch.hub format.

Why this exists: ``models/encoder.py`` loads the backbone through
``torch.hub.load("facebookresearch/dinov3:main", name, weights=<path>)``, and
that factory wants the ORIGINAL Meta ``.pth`` state_dict. Meta distributes
those only behind signed dinov3.llamameta.net URLs; the HF mirror
``facebook/dinov3-vits16-pretrain-lvd1689m`` is gated-but-obtainable and ships
only ``model.safetensors`` in *transformers* layout. This script bridges the
two, so a licensed HF download is enough to run this repo.

It inverts ``ORIGINAL_TO_CONVERTED_KEY_MAPPING`` from transformers'
``convert_dinov3_vit_to_hf.py``: rather than renaming HF keys forward (lossy —
several original names collapse onto one HF name), it enumerates the keys of a
freshly constructed hub model, maps each one FORWARD to its HF name, and pulls
that tensor. Anything unmatched is reported, and ``load_state_dict`` runs with
``strict=True``, so a silent partial conversion cannot happen.

Two structural differences matter:

1. **Fused QKV.** The original blocks carry a single ``attn.qkv`` while HF
   splits into ``q_proj``/``k_proj``/``v_proj``; those are re-concatenated in
   q, k, v order (the inverse of the reference's ``split_qkv``). DINOv3 uses
   *no k bias*, so HF ships ``q_proj.bias`` and ``v_proj.bias`` but no
   ``k_proj.bias`` — the fused bias gets zeros in the k third.

2. **Buffers HF does not ship.** ``attn.qkv.bias_mask`` (the mask that
   implements "no k bias" on a fused Linear) and ``rope_embed.periods`` exist
   only in the original layout. Both are deterministic functions of the
   architecture, and ``init_weights()`` computes them — so this script seeds
   the output from a freshly *initialised* hub state_dict and overwrites only
   the tensors HF actually provides. This is load-bearing, not tidiness:
   ``LinearKMaskedBias`` registers ``bias_mask`` filled with **NaN**, so a
   converter that left it unset would produce a checkpoint whose every
   forward is NaN. The hub factory's ``pretrained=True`` path does
   ``load_state_dict(..., strict=True)`` and never calls ``init_weights()``,
   so the ``.pth`` has to carry them.

Verification (``--verify``, on by default) is the real acceptance test: run the
transformers model and the hub model on the same input and compare patch
tokens. A key mapping that is subtly wrong (swapped q/k, a transposed weight,
an off-by-one layer index) survives ``strict=True`` but fails this.

Usage:
    uv run python scripts/convert_dinov3_hf_to_hub.py \
        --repo facebook/dinov3-vits16-pretrain-lvd1689m \
        --hub-entry dinov3_vits16 \
        --out $DINOV3_DIR/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

# Verbatim from transformers/models/dinov3_vit/convert_dinov3_vit_to_hf.py.
# Order matters: these are applied as successive regex substitutions.
# fmt: off
ORIGINAL_TO_CONVERTED_KEY_MAPPING = {
    r"cls_token":                   r"embeddings.cls_token",
    r"mask_token":                  r"embeddings.mask_token",
    r"storage_tokens":              r"embeddings.register_tokens",
    r"patch_embed.proj":            r"embeddings.patch_embeddings",
    r"periods":                     r"inv_freq",
    r"rope_embed":                  r"rope_embeddings",
    r"blocks.(\d+).attn.proj":      r"layer.\1.attention.o_proj",
    r"blocks.(\d+).attn.":          r"layer.\1.attention.",
    r"blocks.(\d+).ls(\d+).gamma":  r"layer.\1.layer_scale\2.lambda1",
    r"blocks.(\d+).mlp.fc1":        r"layer.\1.mlp.up_proj",
    r"blocks.(\d+).mlp.fc2":        r"layer.\1.mlp.down_proj",
    r"blocks.(\d+).mlp":            r"layer.\1.mlp",
    r"blocks.(\d+).norm":           r"layer.\1.norm",
    r"w1":                          r"gate_proj",
    r"w2":                          r"up_proj",
    r"w3":                          r"down_proj",
}
# fmt: on


def original_to_hf(key: str) -> str:
    """Map one ORIGINAL (hub) parameter name to its transformers name."""
    for pattern, replacement in ORIGINAL_TO_CONVERTED_KEY_MAPPING.items():
        key = re.sub(pattern, replacement, key)
    return key


def build_hub_model(hub_entry: str, hub_dir: str | None):
    """Construct the architecture with RANDOM weights (pretrained=False)."""
    source, repo = ("local", hub_dir) if hub_dir else ("github", "facebookresearch/dinov3:main")
    return torch.hub.load(
        repo, hub_entry, source=source, pretrained=False, skip_validation=True, verbose=False
    )


def convert(hf_state: dict[str, torch.Tensor], init_state: dict[str, torch.Tensor]):
    """Overlay HF tensors onto a freshly initialised hub state_dict.

    Seeding from ``init_state`` (not an empty dict) is what keeps the
    HF-absent buffers — ``bias_mask``, ``periods`` — at their correct
    computed values instead of NaN / garbage.
    """
    out = dict(init_state)
    unfilled: list[str] = []
    for key, target in init_state.items():
        if key.endswith(("attn.qkv.weight", "attn.qkv.bias")):
            # Re-fuse in q, k, v order (inverse of the reference converter's
            # torch.chunk(qkv, 3, dim=0)). k has no bias in DINOv3: the third
            # slot is zeros and `bias_mask` masks it out anyway.
            suffix = key.rsplit(".", 1)[1]
            parts, ok = [], True
            for proj in ("q_proj", "k_proj", "v_proj"):
                hf_key = original_to_hf(key.replace(f"qkv.{suffix}", f"{proj}.{suffix}"))
                if hf_key in hf_state:
                    parts.append(hf_state[hf_key])
                elif proj == "k_proj" and suffix == "bias":
                    parts.append(torch.zeros_like(parts[0]))
                else:
                    ok = False
                    break
            if ok:
                out[key] = torch.cat(parts, dim=0)
            else:
                unfilled.append(key)
            continue

        hf_key = original_to_hf(key)
        if hf_key in hf_state:
            src = hf_state[hf_key]
            # e.g. mask_token: HF [1, 1, D] vs hub [1, D]. Reshape only when
            # the element count matches, so a genuine mismatch still shouts.
            if src.shape != target.shape:
                if src.numel() != target.numel():
                    raise ValueError(
                        f"{key}: hub wants {tuple(target.shape)} but HF "
                        f"{hf_key} is {tuple(src.shape)} — not reshapable"
                    )
                src = src.reshape(target.shape)
            out[key] = src
        else:
            unfilled.append(key)
    return out, unfilled


# Buffers the HF checkpoint legitimately does not carry: both are recomputed
# by init_weights(). Anything ELSE left unfilled means the mapping is broken.
EXPECTED_UNFILLED = ("attn.qkv.bias_mask", "rope_embed.periods")


def verify(repo: str, hub_model, device: str, tol: float) -> bool:
    """Same input through transformers and the hub model; compare patch tokens."""
    from transformers import AutoModel

    hf_model = AutoModel.from_pretrained(repo, dtype=torch.float32).to(device).eval()
    hub_model = hub_model.to(device).eval()

    torch.manual_seed(0)
    # Any multiple of the patch size works.
    pixel_values = torch.randn(2, 3, 256, 256, device=device)

    with torch.no_grad():
        hf_out = hf_model(pixel_values=pixel_values).last_hidden_state
        hub_out = hub_model.forward_features(pixel_values)["x_norm_patchtokens"]

    # HF returns [CLS] + register tokens + patches; the hub tap is patches only.
    n_prefix = hf_out.shape[1] - hub_out.shape[1]
    if n_prefix < 0:
        print(f"FAIL: shape mismatch hf={tuple(hf_out.shape)} hub={tuple(hub_out.shape)}")
        return False
    hf_patches = hf_out[:, n_prefix:, :]

    max_abs = (hf_patches - hub_out).abs().max().item()
    scale = hf_patches.abs().max().item()
    print(f"[verify] prefix tokens dropped: {n_prefix} (1 CLS + registers)")
    print(f"[verify] patch tokens {tuple(hub_out.shape)}  max|Δ| = {max_abs:.3e}"
          f"  (activation scale {scale:.3f})")

    # A wrong mapping does not land near zero: a q/k swap or a dropped
    # layer-scale moves these by O(activation scale), i.e. ~1e0, not ~1e-5.
    ok = max_abs <= tol
    print(f"[verify] {'PASS' if ok else 'FAIL'} (tol {tol:.1e})")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default="facebook/dinov3-vits16-pretrain-lvd1689m")
    ap.add_argument("--hub-entry", default="dinov3_vits16")
    ap.add_argument("--out", required=True, help="destination .pth")
    ap.add_argument("--hub-dir", default=None,
                    help="local clone of facebookresearch/dinov3 (avoids a "
                         "github fetch); default: torch.hub's github path")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    print(f"[hf] downloading {args.repo}:model.safetensors")
    hf_state = load_file(hf_hub_download(args.repo, "model.safetensors"))
    print(f"[hf] {len(hf_state)} tensors")

    # pretrained=False makes the factory run init_weights(), which is what
    # computes bias_mask (else NaN) and the RoPE periods.
    print(f"[hub] building {args.hub_entry} (init_weights, no pretrained load)")
    model = build_hub_model(args.hub_entry, args.hub_dir)
    init_state = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"[hub] {len(init_state)} parameters/buffers")

    converted, unfilled = convert(hf_state, init_state)
    unexpected = [k for k in unfilled if not k.endswith(EXPECTED_UNFILLED)]
    print(f"[convert] filled {len(init_state) - len(unfilled)}/{len(init_state)} "
          f"from HF; {len(unfilled)} kept at computed init")
    if unexpected:
        print(f"FAIL: {len(unexpected)} keys have no HF source and are not "
              f"recomputable buffers:")
        for k in unexpected[:20]:
            print(f"    {k}  ->  {original_to_hf(k)}")
        sys.exit(1)
    for k in unfilled:
        if not torch.isfinite(converted[k]).all():
            print(f"FAIL: {k} kept at init but is not finite")
            sys.exit(1)

    model.load_state_dict(converted, strict=True)

    if not args.no_verify:
        if not verify(args.repo, model, args.device, args.tol):
            print("REFUSING to write a checkpoint that failed verification")
            sys.exit(1)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, out)
    print(f"[write] {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
