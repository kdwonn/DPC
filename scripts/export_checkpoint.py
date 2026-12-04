"""Turn a training run into a release bundle.

A bundle keeps the run layout that every loader in this repo reads::

    <out>/.hydra/config.yaml              the run config, without machine paths
    <out>/checkpoint-<step>/              model.safetensors, metadata.json
                                          and, with --aux, custom_checkpoint_0.pkl
    <out>/stats/{u80,keep}/               action statistics, with --stats
    <out>/detection_head.pt               Waymo detection head, with --head

``custom_checkpoint_0.pkl`` is needed for the 660K pretrained model (its slow target encoder conditions the pixel
decoder) and for the decoder (its EMA weights).

Example:
    python scripts/export_checkpoint.py --run-dir outputs/robocasa --step 200000 --out $CKPT_DIR/wam_robocasa \\
        --stats $OXE_STATS
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from omegaconf import DictConfig, ListConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.checkpoint import load_run_config  # noqa: E402

# Config keys whose value is a machine path, and what replaces it.
REPLACE = {
    "agibot_dex_root": "${data.oxe_root}/agibot_dex_lerobot/tasks",
    "vae_path": "${oc.env:WAN_VAE}",
    "encoder_run_cfg": "${oc.env:CKPT_DIR}/wam_660k/.hydra/config.yaml",
    "xi_path": "${oc.env:CKPT_DIR}/wam_660k/checkpoint-660000/custom_checkpoint_0.pkl",
    "openwam_stats": "${oc.env:OPENWAM_CKPT,null}",
    "oxe_root": "${oc.env:OXE_ROOT,null}",
    "stats_dir": "${oc.env:OXE_STATS,null}",
    "lang_cache_dir": "${oc.env:LANG_CACHE_DIR,null}",
    "robotwin_root": "${oc.env:ROBOTWIN_ROOT,null}",
    "robocasa_root": "${oc.env:ROBOCASA_ROOT,null}",
    "robocoin_root": "${oc.env:ROBOCOIN_ROOT,null}",
    "val_dataset_path": "${oc.env:WAYMO_ROOT}/val",
    "data_folder": "${oc.env:NAV_ROOT}/recon",
}
# Run bookkeeping that means nothing outside the machine that trained the model.
DROP = ("output_dir", "init_from", "run_name", "wandb_name", "wandb_tags", "wandb_entity", "wandb_project", "notes")
# The timm-converted ViT-S file holds the same tensors as the official one, under its own file name.
DINOV3_NAMES = {"dinov3_vits16_pretrain_lvd1689m-timmconv.pth": "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"}
ABSOLUTE = re.compile(r"(^|[\s\"',=:\[])(~/|/[A-Za-z0-9_.-]+/)")


def _replacement(key: str, raw: str, index: int | None) -> str | None:
    if key == "backbone_weights":
        name = Path(raw).name
        return "${oc.env:DINOV3_DIR}/" + DINOV3_NAMES.get(name, name)
    if key == "dataset_path":
        return "${oc.env:WAYMO_ROOT}/shard%02d" % index if index is not None else "${oc.env:WAYMO_ROOT}"
    return REPLACE.get(key)


def _strip_env_defaults(raw: str) -> str:
    """Drop the default of every ``${oc.env:NAME,default}`` whose default is an absolute path."""
    out, i = "", 0
    while (j := raw.find("${oc.env:", i)) >= 0:
        depth, k = 0, j
        while True:                                  # find the brace that closes this interpolation
            if raw.startswith("${", k):
                depth, k = depth + 1, k + 2
                continue
            if raw[k] == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        name, _, default = raw[j + len("${oc.env:"):k].partition(",")
        keep = "," + default if default and not default.startswith("/") else ""
        out += raw[i:j] + "${oc.env:" + name + keep + "}"
        i = k + 1
    return out + raw[i:]


def scrub(node, key: str = "") -> None:
    """Replace machine paths and drop run bookkeeping, in place."""
    if not isinstance(node, (DictConfig, ListConfig)) or node._is_none() or node._is_missing() or node._is_interpolation():
        return
    items = list(node.keys()) if isinstance(node, DictConfig) else range(len(node))
    for k in items:
        is_list = isinstance(node, ListConfig)
        name = key if is_list else str(k)
        if not is_list and k in DROP:
            node[k] = None
            continue
        child = node._get_node(k)
        if isinstance(child, (DictConfig, ListConfig)):
            scrub(child, name)
            continue
        raw = child._value()
        if not isinstance(raw, str):
            continue
        if name in REPLACE or name in ("backbone_weights", "dataset_path"):
            # an interpolation may hide a private default or a private folder name, so it is replaced as a whole
            if ABSOLUTE.search(raw) or "${" in raw:
                node[k] = _replacement(name, raw, k if is_list else None)
        elif "${oc.env:" in raw:
            node[k] = _strip_env_defaults(raw)


def check_no_machine_paths(path: Path) -> None:
    """Stop the export if any absolute path is left in a text file."""
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if ABSOLUTE.search(line):
            raise SystemExit(f"{path}:{n}: an absolute path is left, add its key to REPLACE: {line.strip()[:120]}")


def _digest(header: bytes, body: bytes) -> str:
    """Same definition as ``data.u80_space.keep_digest``."""
    h = hashlib.sha256(header)
    h.update(b"\0")
    h.update(body)
    return h.hexdigest()


# Provenance fields of the statistics files: the machine, the script and the folder they were written by.
_PROVENANCE = ("git_sha", "script", "script_md5", "stats_dir", "keep_dir", "out_dir", "robocoin_root", "source_stats",
               "dir", "already_excluded", "what")


def _clean_header(d) -> None:
    if isinstance(d, dict):
        for k in list(d):
            if k in _PROVENANCE and isinstance(d[k], str):
                d[k] = ""
            else:
                _clean_header(d[k])
    elif isinstance(d, list):
        for v in d:
            _clean_header(v)


def scrub_stats(stats: Path) -> None:
    """Shorten absolute paths in the copied statistics to their last component.

    The statistics record the digest of the keep-range files they were computed from, and the loader compares it.
    Editing a keep file changes its digest, so every recorded digest is replaced by the new one.
    """
    path_value = re.compile(r'"(?:/[^"/\s]+)+/([^"/\s]+)/?"')

    def clean(p: Path) -> None:
        d = json.loads(p.read_text())
        _clean_header(d)
        p.write_text(path_value.sub(r'"\1"', json.dumps(d, indent=1)))

    keep, old_new = stats / "keep", {}
    if (keep / "_header.json").is_file():
        header = keep / "_header.json"
        specs = [p for p in sorted(keep.glob("*.json")) if p.name != "_header.json"]
        before = header.read_bytes()
        bodies = {p: p.read_bytes() for p in specs}
        clean(header)
        for p in specs:
            clean(p)
        after = header.read_bytes()
        for p in specs:
            old_new[_digest(before, bodies[p])] = _digest(after, p.read_bytes())
        old_new[hashlib.sha256(before).hexdigest()] = hashlib.sha256(after).hexdigest()
    for p in sorted((stats / "u80").rglob("*.json")):
        clean(p)
        text = p.read_text()
        for old, new in old_new.items():
            text = text.replace(old, new)
        p.write_text(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="Hydra run dir with .hydra/config.yaml")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--aux", action="store_true", help="also copy custom_checkpoint_0.pkl")
    ap.add_argument("--stats", type=Path, default=None, help="statistics dir whose u80/ and keep/ folders to copy")
    ap.add_argument("--head", type=Path, default=None, help="Waymo detection head (.pt) trained on this run's encoder")
    ap.add_argument("--link", action="store_true", help="hard-link the weights instead of copying them")
    a = ap.parse_args()

    src = a.run_dir / f"checkpoint-{a.step}"
    dst = a.out / f"checkpoint-{a.step}"
    if dst.exists():
        raise SystemExit(f"{dst} exists already")
    cfg = load_run_config(a.run_dir / ".hydra" / "config.yaml")
    scrub(cfg)
    if a.stats is not None:
        cfg.data.stats_dir = "${oc.env:CKPT_DIR}/" + a.out.name + "/stats"
    dst.mkdir(parents=True)
    (a.out / ".hydra").mkdir(exist_ok=True)
    OmegaConf.save(cfg, a.out / ".hydra" / "config.yaml", resolve=False)
    check_no_machine_paths(a.out / ".hydra" / "config.yaml")

    files = ["model.safetensors"] + (["custom_checkpoint_0.pkl"] if a.aux else [])
    for f in files:
        if a.link:
            (dst / f).hardlink_to((src / f).resolve())
        else:
            shutil.copy2(src / f, dst / f)
    (dst / "metadata.json").write_text(json.dumps({"step": a.step}))
    if a.stats is not None:
        for sub in ("u80", "keep"):
            if (a.stats / sub).is_dir():
                shutil.copytree(a.stats / sub, a.out / "stats" / sub)
        scrub_stats(a.out / "stats")
        for p in sorted((a.out / "stats").rglob("*.json")):
            check_no_machine_paths(p)
    if a.head is not None:
        import torch

        head = torch.load(a.head, map_location="cpu", weights_only=False)
        # The benchmark accepts a head whose encoder_source names the run directory and whose step matches.
        head["encoder_source"], head["encoder_step"] = a.out.name, a.step
        for k in ("data_roots", "eval_data_root"):
            if isinstance(head.get("protocol"), dict) and k in head["protocol"]:
                head["protocol"][k] = None
        torch.save(head, a.out / "detection_head.pt")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
