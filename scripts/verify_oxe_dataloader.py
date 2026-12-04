#!/usr/bin/env python3
"""End-to-end check of the map-style mixture loader (data/lerobot_mixture.py).

Per source (built once for the whole group):
  * episodes / valid steps under the window, build time;
  * two samples through the real per-index path: shapes/dtypes of
        video[primary|wrist] uint8 [T, 3, S, S]   state f32 [T, 7]
        action f32 [L, A]   action_mask bool [L, A]   view_valid   dataset_index
  * normalized action range vs the stats file (fraction outside [-1, 1]),
    gripper close-fraction, empty-language count, per-sample ms;
  * a PNG grid (primary | wrist, first/last frame) for a BGR / orientation eyeball.
Then the mixture: N batches through ``build_loaders`` with workers, checking
the collated shapes, the dataset_index histogram against the weights, the
single-source batch fraction (should be ~0) and samples/s; and one val pass
(single-source batches, deterministic).

    OXE_ROOT=... ROBOCASA_ROOT=... uv run python scripts/verify_oxe_dataloader.py \\
        --action-space eef_delta7 --datasets gam_all --out-dir outputs/oxe_verify
    ... --action-space joint_pos --datasets joint_capable

``--data-config oxe_u80`` (any configs/data/<name>.yaml, + ``--override k=v``)
composes the Hydra data config and verifies exactly what training builds: its
window, views, action space, clip, strict flag and proprio token; expected
shapes come from it. Under u80 it also checks that masked slots are exactly 0,
that the mask equals the source's encoder mask, the clip bound, ``state_mask``
and ``lang_proprio``; a dropped source is a FAIL when ``strict_sources`` is on.
Under ``data.tail_pad`` the mask is the encoder mask on the window's real action
rows (base + d_j < min(run end, L − action_tail_invalid)) and all-False on the
padded ones, and ``frame_valid`` must mark exactly the latents whose last raw
frame lies inside the run; an unpadded sample is checked as before.

Final line: ``RESULT: ... -> PASS | FAIL``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.lerobot_mixture import DEFAULT_DELTAS, build_loaders, build_sources  # noqa: E402
from data.oxe_specs import ACTION_DIM, GRIPPER_DIM  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def compose_data_cfg(name: str, overrides: list[str]) -> dict:
    """configs/data/<name>.yaml through Hydra (defaults + interpolations resolved)."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        cfg = compose(config_name="config", overrides=[f"data={name}", *overrides])
    d = OmegaConf.to_container(cfg.data, resolve=True)
    d.pop("_target_", None)
    return d


def expectations(args) -> dict:
    """Expected per-sample shapes: from the composed config, else the legacy defaults."""
    d = getattr(args, "data_cfg", None) or {}
    deltas = {m: list(c["delta_indices"]) for m, c in d.get("modality_configs", {}).items()} or DEFAULT_DELTAS
    space = d.get("action_space", args.action_space)
    return {
        "space": space, "A": ACTION_DIM[space], "T": len(deltas["video"]), "L": len(deltas["action"]),
        "Ts": len(deltas["state"]), "S_state": 80 if space == "u80" else 7,
        "views": list(d.get("views", ["primary", "wrist"])),
        "clip": d.get("clip"), "proprio_token": d.get("proprio_token", "none"),
        "strict": bool(d.get("strict_sources", False)),
    }

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("verify_oxe")


def _grid(sample: dict, path: Path) -> None:
    from PIL import Image

    tiles = []
    for v in ("primary", "wrist"):
        clip = sample["video"][v]                      # [T, 3, S, S]
        for t in (0, clip.shape[0] - 1):
            tiles.append(clip[t].permute(1, 2, 0).numpy())
    h, w = tiles[0].shape[:2]
    canvas = np.zeros((2 * h, 2 * w, 3), np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, 2)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
    Image.fromarray(canvas).save(path)


def check_source(src, summary: dict, args, out_dir: Path) -> dict:
    ex = expectations(args)
    A, T, L, S = ex["A"], ex["T"], ex["L"], args.image_size
    rep = {k: v for k, v in summary.items() if k != "cameras"}
    rep["cameras"] = list(summary["cameras"])
    rng = np.random.default_rng(0)
    samples, picks, ms = [], [], []
    for _ in range(args.samples_per_dataset):
        ep_pos, base = src.pick(rng)
        t = time.perf_counter()
        samples.append(src.sample(ep_pos, base, rng))
        ms.append((time.perf_counter() - t) * 1e3)
        picks.append((ep_pos, base))
    rep["sample_ms"] = [round(m, 1) for m in ms]
    problems = []
    for (ep_pos, base), smp in zip(picks, samples, strict=True):
        for v in ex["views"]:
            x = smp["video"][v]
            if x.dtype != torch.uint8 or tuple(x.shape) != (T, 3, S, S):
                problems.append(f"video[{v}] {x.dtype} {tuple(x.shape)}")
        T_state = ex["Ts"] if ex["space"] == "u80" else T
        if tuple(smp["state"].shape) != (T_state, ex["S_state"]) or smp["state"].dtype != torch.float32:
            problems.append(f"state {tuple(smp['state'].shape)} {smp['state'].dtype}")
        if ex["space"] == "u80":
            problems.extend(_u80_problems(src, smp, ex, ep_pos, base))
        if tuple(smp["action"].shape) != (L, A) or smp["action"].dtype != torch.float32:
            problems.append(f"action {tuple(smp['action'].shape)} {smp['action'].dtype}")
        if tuple(smp["action_mask"].shape) != (L, A) or smp["action_mask"].dtype != torch.bool:
            problems.append(f"action_mask {tuple(smp['action_mask'].shape)} {smp['action_mask'].dtype}")
        if not torch.isfinite(smp["action"]).all() or not torch.isfinite(smp["state"]).all():
            problems.append("non-finite action/state")
        if ex["space"] != "u80" and len(smp["language"]) != 1:
            problems.append(f"language len {len(smp['language'])}")
        if smp["video"]["primary"].float().std() < 1.0:
            problems.append("primary view is (near) constant")
    a = torch.stack([s_["action"] for s_ in samples]).numpy().reshape(-1, A)
    m = samples[0]["action_mask"][0].numpy()
    g = 9 if ex["space"] == "u80" else GRIPPER_DIM[args.action_space]
    live = m.copy()
    live[g] = False
    rep.update({
        "status": "OK" if not problems else "FAIL",
        "problems": problems,
        "action_abs_max": float(np.abs(a).max()),
        "frac_outside_unit_live": float((np.abs(a[:, live]) > 1).mean()) if live.any() else None,
        "gripper_close_frac": float((a[:, g] > 0).mean()) if m[g] else None,
        "mask": m.tolist() if ex["space"] != "u80" else np.flatnonzero(m).tolist(),
        "view_valid": samples[0]["view_valid"].tolist(),
        "language": samples[0]["language"][0][:80],
        "empty_language": int(sum(1 for s_ in samples if not s_["language"][0].strip())),
        "primary_mean_rgb": samples[0]["video"]["primary"].float().mean(dim=(0, 2, 3)).round().tolist(),
    })
    try:
        _grid(samples[0], out_dir / f"{src.name}.png")
    except Exception as e:  # noqa: BLE001
        rep["png_error"] = str(e)
    return rep


def _real_action_rows(src, ep_pos: int, base: int) -> np.ndarray:
    """``[L]`` bool: the window's action rows inside the loss. ``data.tail_pad``: row j (delta d_j) is real iff
    ``base + d_j < min(run end, L − action_tail_invalid)`` (``Source.sample``); padded rows are all-False in
    ``action_mask``. Without tail padding every row of a valid window is real."""
    d = np.asarray(src.deltas["action"], np.int64)
    if not getattr(src, "tail_pad", False):
        return np.ones(len(d), bool)
    L = int(src.cache.length[src.cache.pos(int(src.episodes[ep_pos]))])
    k = int(getattr(src.cache, "action_tail_invalid", 0) or 0)
    return base + d < min(src.run_end(ep_pos, base), L - k)


def _u80_problems(src, smp: dict, ex: dict, ep_pos: int, base: int) -> list[str]:
    """u80 sample contract: masks equal the source encoder's (on the real action rows, all-False on the
    ``data.tail_pad`` padded ones: ``_real_action_rows``), masked slots exactly 0, clip bound; under tail
    padding ``frame_valid`` = latent t's last raw frame ``base + vd[g·t]`` inside the run."""
    out = []
    enc = src.encoder
    a, m = smp["action"].numpy(), smp["action_mask"].numpy()
    real = _real_action_rows(src, ep_pos, base)
    if not (m == (enc.action_mask80[None] & real[:, None])).all():
        out.append("action_mask != encoder.action_mask80" if real.all() else
                   f"action_mask != encoder.action_mask80 on the {int(real.sum())} real rows and all-False on "
                   f"the {int((~real).sum())} padded ones (tail_pad)")
    if getattr(src, "tail_pad", False):
        fv = smp.get("frame_valid")
        want = base + np.asarray(src.latent_last, np.int64) <= src.run_end(ep_pos, base) - 1
        if fv is None or fv.numpy().tolist() != want.tolist():
            out.append(f"frame_valid {None if fv is None else fv.tolist()} != the run-end rule {want.tolist()}")
    if (a[:, ~enc.action_mask80] != 0).any():
        out.append("non-zero action in a masked slot")
    bound = max(float(ex["clip"] or np.inf), 1.0) + 1e-5
    if np.abs(a).max() > bound:
        out.append(f"|action| {np.abs(a).max():.3f} > clip {bound:.3f}")
    sm = smp.get("state_mask")
    if sm is None or not (sm.numpy() == enc.state_mask80).all():
        out.append("state_mask missing or != encoder.state_mask80")
    elif (smp["state"].numpy()[:, ~enc.state_mask80] != 0).any():
        out.append("non-zero state in a masked slot")
    if ex["proprio_token"] == "u80":
        lp = smp.get("lang_proprio")
        if lp is None or tuple(lp.shape) != (80,) or not torch.isfinite(lp).all():
            out.append("lang_proprio missing / not [80]")
    elif "lang_proprio" in smp:
        out.append("lang_proprio emitted with proprio_token=none")
    if len(smp["language"]) != len(src.deltas.get("language", [0])):
        out.append(f"language len {len(smp['language'])}")
    return out


def cross_check_backends(src, n_windows: int = 5) -> dict:
    """torchcodec vs pyav on the SAME (episode, base, camera): full-resolution
    frames must be bit-identical (``get_frames_at`` on the container index vs
    the timestamp seek). Catches fps / from_ts / index drift per source."""
    from data.lerobot_mixture import _CPU_DECODERS, decode_clip

    rng = np.random.default_rng(1)
    idx_v = np.asarray(DEFAULT_DELTAS["video"], dtype=np.int64)
    worst, n = 0.0, 0
    for _ in range(n_windows):
        ep_pos, base = src.pick(rng)
        ep = int(src.episodes[ep_pos])
        length = int(src.cache.length[src.cache.pos(ep)])
        idx = np.clip(base + idx_v, 0, length - 1)
        for slot, key in src.cams.items():
            path, first = src._video_path(ep, key)
            v = src.records[ep]["videos"][key]
            a = decode_clip(*src._container(path), v["from_ts"] + idx.astype(np.float64) / src.fps, None)
            b = _CPU_DECODERS.get(None, path, None).get_frames_at(indices=(first + idx).tolist()).data
            b = b.permute(0, 2, 3, 1).numpy()
            if a.shape != b.shape:
                return {"status": "FAIL", "problem": f"shape {a.shape} vs {b.shape} ({slot})"}
            worst = max(worst, float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()))
            n += 1
    return {"status": "OK" if worst == 0.0 else "FAIL", "windows": n, "mean_abs_diff_max": worst}


def check_mixture(args, out_dir: Path) -> dict:
    t0 = time.time()
    ex = expectations(args)
    kw = dict(source_kwargs(args), num_workers=args.num_workers, persistent_workers=False, pin_memory=False,
              epoch_size=max(args.batches * args.batch_size * 4, 10_000),
              val_samples_per_source=args.batch_size, emit_timing=True)
    if getattr(args, "data_cfg", None):
        kw["val_order"] = args.data_cfg.get("val_order", "grouped")
    train_loader, val_loader = build_loaders(batch_size=args.batch_size, **kw)
    names = train_loader.dataset.names
    weights = np.asarray(train_loader.dataset.weights)
    t_build = time.time() - t0
    counts = np.zeros(len(names), np.int64)
    A = ex["A"]
    problems = []
    single = 0
    ms = []
    t1 = time.time()
    n_seen = 0
    for i, batch in enumerate(train_loader):
        if i >= args.batches:
            break
        if i == 5:
            t1, n_seen = time.time(), 0
        B = batch["action"].shape[0]
        T_state = ex["Ts"] if ex["space"] == "u80" else ex["T"]
        exp = {"video.primary": (B, ex["T"], 3, args.image_size, args.image_size),
               "state": (B, T_state, ex["S_state"]), "action": (B, ex["L"], A), "action_mask": (B, ex["L"], A),
               "view_valid": (B, len(ex["views"]))}
        got = {"video.primary": tuple(batch["video"]["primary"].shape), "state": tuple(batch["state"].shape),
               "action": tuple(batch["action"].shape), "action_mask": tuple(batch["action_mask"].shape),
               "view_valid": tuple(batch["view_valid"].shape)}
        for k in exp:
            if exp[k] != got[k]:
                problems.append(f"batch {i}: {k} {got[k]} != {exp[k]}")
        di = batch["dataset_index"].numpy()
        np.add.at(counts, di, 1)
        single += int(di.min() == di.max())
        ms.extend(batch["load_ms"].tolist())
        n_seen += B
    n = int(counts.sum())
    secs = time.time() - t1
    share = counts / max(n, 1)
    # val: one pass, single-source batches, deterministic across two passes
    val_ok = True
    v1 = [(int(b["dataset_index"][0]), b["episode_index"].tolist(), b["base_index"].tolist()) for b in val_loader]
    v2 = [(int(b["dataset_index"][0]), b["episode_index"].tolist(), b["base_index"].tolist()) for b in val_loader]
    if v1 != v2:
        problems.append("val pass is not deterministic")
        val_ok = False
    val_single = all(int(b["dataset_index"].min()) == int(b["dataset_index"].max()) for b in val_loader)
    if not val_single:
        problems.append("val batches are not single-source")
    return {
        "build_seconds": round(t_build, 1), "batches": int(min(args.batches, i + 1)), "samples": n,
        "samples_per_second": round(n_seen / max(secs, 1e-6), 1), "problems": problems,
        "sample_ms_p50": round(float(np.median(ms)), 1), "sample_ms_p90": round(float(np.percentile(ms, 90)), 1),
        "single_source_batch_frac": round(single / max(1, min(args.batches, i + 1)), 4),
        "val_batches": len(v1), "val_deterministic": val_ok, "val_single_source": val_single,
        "share": {nm: [round(float(w), 4), round(float(s), 4), int(c)] for nm, w, s, c in zip(names, weights, share, counts, strict=True)},
        "max_abs_share_error": float(np.abs(share - weights).max()),
        "status": "OK" if not problems and n > 0 else "FAIL",
    }


def source_kwargs(args) -> dict:
    """build_sources kwargs: the composed data config (filtered to the signature) or the CLI flags."""
    if getattr(args, "data_cfg", None):
        allowed = set(inspect.signature(build_sources).parameters)
        kw = {k: v for k, v in args.data_cfg.items() if k in allowed}
        kw.update(image_size=args.image_size)
        if args.max_episodes is not None:
            kw["max_episodes_per_dataset"] = args.max_episodes
        return kw
    return dict(oxe_root=args.oxe_root, robocasa_root=args.robocasa_root, robocoin_root=args.robocoin_root,
                agibot_root=args.agibot_root, agibot_dex_root=args.agibot_dex_root, action_space=args.action_space,
                datasets=args.datasets, image_size=args.image_size, max_episodes_per_dataset=args.max_episodes,
                normalization=args.normalization, filters=args.filters)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oxe-root", default=os.environ.get("OXE_ROOT"), help="default $OXE_ROOT")
    ap.add_argument("--robocasa-root", default=None,
                    help="default $ROBOCASA_ROOT, else <oxe-root>/robocasa_lerobot_av1 (as configs/data/oxe_gam.yaml)")
    ap.add_argument("--robocoin-root", default=os.environ.get("ROBOCOIN_ROOT"),
                    help="RoboCOIN v3 repos, default $ROBOCOIN_ROOT, else <oxe-root>/robocoin/v3")
    ap.add_argument("--agibot-root", default=None, help="AgiBot griffin tasks (default: build_sources' <oxe-root> default)")
    ap.add_argument("--agibot-dex-root", default=None, help="AgiBot dex tasks (default: build_sources' <oxe-root> default)")
    ap.add_argument("--action-space", default="eef_delta7", choices=list(ACTION_DIM))
    ap.add_argument("--datasets", default="gam_all")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/oxe_verify"))
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--samples-per-dataset", type=int, default=2)
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--normalization", default="q01_q99")
    ap.add_argument("--no-filters", dest="filters", action="store_false")
    ap.add_argument("--skip-mixture", action="store_true")
    ap.add_argument("--cross-check-backends", action="store_true",
                    help="torchcodec vs pyav frame identity per mp4 source (full-res, 5 windows)")
    ap.add_argument("--data-config", default=None,
                    help="compose configs/data/<name>.yaml and verify exactly that build (e.g. oxe_u80)")
    ap.add_argument("--override", action="append", default=[], help="Hydra override, e.g. data.datasets=[bridge]")
    args = ap.parse_args()
    if not args.oxe_root and not args.data_config:
        ap.error("set --oxe-root or $OXE_ROOT")
    if args.robocoin_root is None and args.oxe_root:
        args.robocoin_root = f"{args.oxe_root.rstrip('/')}/robocoin/v3"
    if args.robocasa_root is None and args.oxe_root:
        args.robocasa_root = os.environ.get("ROBOCASA_ROOT") or f"{args.oxe_root.rstrip('/')}/robocasa_lerobot_av1"
    args.data_cfg = compose_data_cfg(args.data_config, args.override) if args.data_config else None
    if args.data_cfg:
        args.action_space = args.data_cfg["action_space"]
    out_dir = args.out_dir / (args.data_config or args.action_space)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train_src, _val_src, _ws, _names, summaries = build_sources(**source_kwargs(args))
    log.info("build_sources: %d sources in %.1fs", len(train_src), time.time() - t0)
    by_name = {s["name"]: s for s in summaries}
    reports = []
    for src in train_src:
        try:
            rep = check_source(src, by_name[src.name], args, out_dir)
        except Exception as e:  # noqa: BLE001
            log.exception("%s failed", src.name)
            rep = {"name": src.name, "status": "ERROR", "error": f"{type(e).__name__}: {e}"}
        if args.cross_check_backends and getattr(src, "kind", "") == "lerobot_v3":
            try:
                rep["backends"] = cross_check_backends(src)
            except Exception as e:  # noqa: BLE001
                rep["backends"] = {"status": "ERROR", "error": f"{type(e).__name__}: {e}"}
            if rep["backends"]["status"] != "OK" and rep["status"] == "OK":
                rep["status"] = "FAIL"
                rep.setdefault("problems", []).append(f"backend cross-check: {rep['backends']}")
        reports.append(rep)
        log.info("%-28s %s  %s", src.name, rep["status"],
                 {k: rep[k] for k in ("usable_train_episodes", "train_valid_steps", "sample_ms",
                                      "frac_outside_unit_live", "gripper_close_frac", "view_valid", "backends") if k in rep})
    for s in summaries:
        if s["name"] not in by_name or s["name"] not in {r.get("name") for r in reports}:
            reports.append({"name": s["name"], "status": "NO_USABLE_STEPS", **{k: v for k, v in s.items() if k != "cameras"}})
    mix = None
    if not args.skip_mixture:
        try:
            mix = check_mixture(args, out_dir)
            log.info("mixture: %s", {k: v for k, v in mix.items() if k != "share"})
            for nm, (w, s, c) in mix["share"].items():
                log.info("  %-28s weight=%.4f share=%.4f n=%d", nm, w, s, c)
        except Exception as e:  # noqa: BLE001
            log.exception("mixture failed")
            mix = {"status": "ERROR", "error": f"{type(e).__name__}: {e}"}
    (out_dir / "report.json").write_text(json.dumps({"datasets": reports, "mixture": mix}, indent=1))
    ok_ds = sum(r["status"] == "OK" for r in reports)
    tolerated = ("OK",) if expectations(args)["strict"] else ("OK", "NO_USABLE_STEPS")
    bad = [r["name"] for r in reports if r["status"] not in tolerated]
    verdict = "PASS" if not bad and (mix is None or mix.get("status") == "OK") else "FAIL"
    log.info("RESULT: %d/%d datasets OK, bad=%s, mixture=%s -> %s",
             ok_ds, len(reports), bad, None if mix is None else mix.get("status"), verdict)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
