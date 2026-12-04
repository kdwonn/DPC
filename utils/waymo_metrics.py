"""Waymo benchmark metric logic: ranked COCO mAP + ranked depth.

Pure functions over CPU data — no GPU, no dist, no trainer coupling. The
benchmark script (``scripts/waymo_benchmark.py``) is the only consumer.

Detection follows the FuturePerception semantics of FlowWM
(https://github.com/facebookresearch/Flow-World-Models,
``evaluators/evaluator.py``): one ``RankedCOCOeval`` pass over all N futures,
per-clip AP ranking, then best/median/worst re-accumulation; oracle/copy-last
go through plain ``COCOeval``. FlowWM ships no depth code: ``ranked_depth``
mirrors the same per-clip select-then-average shape, with ``lower_is_better``
because depth scores are errors.

The COCO ranking and the depth ranking may pick different futures per
clip. That is intended: per-metric ranking, stated in results.json.
"""
from __future__ import annotations

import contextlib
import io
import time
from collections import defaultdict

import numpy as np
import torch

from utils.ranked_cocoeval import RankedCOCOeval


def _stage(msg: str, verbose: bool) -> None:
    """Timestamped stage line for the long eval phases, printed when the
    caller passes verbose=True."""
    if verbose:
        print(f"[eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@contextlib.contextmanager
def _maybe_quiet(verbose: bool):
    """Swallow pycocotools chatter unless verbose (then let it flow —
    RankedCOCOeval's own progress prints become the in-stage ticker)."""
    if verbose:
        yield
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            yield

_STAT_KEYS = (
    ("AP", 0), ("AP_50", 1), ("AP_75", 2), ("AP_small", 3), ("AP_medium", 4),
    ("AP_large", 5), ("AR_1", 6), ("AR_10", 7), ("AR_100", 8),
)


def build_clip_to_imgs(coco_gt, image_ids) -> dict:
    """clip_id → [image_id] from the GT's per-image ``clip_id`` field
    (the converter writes it under ``--add_waymo_info``)."""
    video_to_imgs = defaultdict(list)
    for img_id in image_ids:
        clip_id = coco_gt.imgs[img_id]["clip_id"]
        if clip_id is None:
            raise ValueError(f"image {img_id} has no clip_id in the GT JSON")
        video_to_imgs[clip_id].append(img_id)
    return dict(video_to_imgs)


def evaluate_ranked_coco(coco_gt, predictions: list[dict], image_ids: list[int],
                         verbose: bool = False) -> dict:
    """N-futures detections (each with ``prediction_id``) → FlowWM's 27
    Best/Median/Worst stats, ×100. ``image_ids`` = the target frames to
    score (predictions outside them are dropped).

    Selection caveat: the per-clip ranking statistic pools all categories
    and area ranges (see the ``utils.ranked_cocoeval`` module docstring),
    so ``Best_AP_large`` is "AP_large of the future that won the pooled
    ranking", not the per-clip max of AP_large."""
    image_ids = sorted(set(image_ids))
    # Set membership: same result as a list scan, but a list `in` over
    # (dets x images) takes far too long on the full validation set.
    id_set = set(image_ids)
    predictions = [p for p in predictions if p["image_id"] in id_set]
    if not predictions:
        return {}
    t = time.time()
    _stage(f"ranked 1/4 loadRes: indexing {len(predictions):,} dets over "
           f"{len(image_ids):,} frames ...", verbose)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(predictions)
    _stage(f"ranked 1/4 loadRes done ({time.time() - t:.0f}s)", verbose)
    coco_eval = RankedCOCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = image_ids
    t = time.time()
    _stage("ranked 2/4 matching: IoU + greedy match per "
           "(image, category, future) ...", verbose)
    with _maybe_quiet(verbose):
        coco_eval.evaluate()
    _stage(f"ranked 2/4 matching done ({time.time() - t:.0f}s)", verbose)
    video_to_imgs = build_clip_to_imgs(coco_gt, image_ids)
    t = time.time()
    _stage(f"ranked 3/4 per-video ranking: {len(video_to_imgs):,} clips x "
           f"{len(coco_eval.prediction_ids)} futures ...", verbose)
    with _maybe_quiet(verbose):
        video_rankings = coco_eval.accumulate_per_video(video_to_imgs)
    _stage(f"ranked 3/4 ranking done ({time.time() - t:.0f}s)", verbose)
    metrics = {}
    for ranking_type in ("worst", "median", "best"):
        t = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            coco_eval.accumulate_ranked(
                video_rankings, video_to_imgs, ranking_type=ranking_type
            )
            coco_eval.summarize()
        _stage(f"ranked 4/4 accumulate {ranking_type} done "
               f"({time.time() - t:.0f}s)", verbose)
        prefix = ranking_type.capitalize()
        for key, idx in _STAT_KEYS:
            metrics[f"{prefix}_{key}"] = coco_eval.stats[idx] * 100
    return metrics


def evaluate_plain_coco(
    coco_gt, predictions: list[dict], image_ids: list[int], prefix: str,
    verbose: bool = False,
) -> dict:
    """Single-future detections (oracle, copy-last, det row) → plain COCO
    stats ×100 under ``prefix`` (all 9 stats kept)."""
    from pycocotools.cocoeval import COCOeval

    image_ids = sorted(set(image_ids))
    # Set membership: same result as a list scan, but a list `in` over
    # (dets x images) takes far too long on the full validation set.
    id_set = set(image_ids)
    predictions = [p for p in predictions if p["image_id"] in id_set]
    if not predictions:
        return {}
    t = time.time()
    _stage(f"{prefix} 1/3 loadRes: indexing {len(predictions):,} dets over "
           f"{len(image_ids):,} frames ...", verbose)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(predictions)
    _stage(f"{prefix} 1/3 loadRes done ({time.time() - t:.0f}s)", verbose)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = image_ids
    t = time.time()
    _stage(f"{prefix} 2/3 matching + accumulate ...", verbose)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    _stage(f"{prefix} 2/3 done ({time.time() - t:.0f}s)", verbose)
    out = {f"{prefix}_{key}": coco_eval.stats[idx] * 100 for key, idx in _STAT_KEYS}
    t = time.time()
    out.update(box_iou_stats(coco_eval, prefix))
    _stage(f"{prefix} 3/3 mIoU extras done ({time.time() - t:.0f}s)", verbose)
    return out


def _xywh_iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter)


def box_iou_stats(coco_eval, prefix: str) -> dict:
    """Box-IoU companions to AP, read off an EVALUATED ``COCOeval`` (after
    ``evaluate()``; area='all', maxDet=100, per-category matching):

    ``{prefix}_mIoU_tp50``  mean IoU over the TP pairs COCO matched at the
        0.50 threshold — localization tightness of the hits, decoupled from
        recall/ranking (score-greedy matching, so the survivors are biased
        toward the confident dets; read with ``n_tp50``).
    ``{prefix}_mIoU_tp50_cls``  the same, averaged over categories with
        ≥1 TP (class-mean).
    ``{prefix}_mIoU_gt``  GT coverage: for every non-crowd GT box the max
        IoU against any same-class det (top-100 by score) in its image,
        0 for a missed GT; mean over GTs — comparable across models with very
        different recall.
    Counts ``{prefix}_n_tp50`` / ``{prefix}_n_gt`` ride along. All IoUs
    ×100 like the AP keys. IoUs are recomputed from the matched ids'
    boxes (no dependence on COCOeval's internal row/column permutations);
    every TP IoU is asserted ≥ 0.5 (true by construction of the match).
    """
    p = coco_eval.params
    area_all = p.areaRng[0]
    gt_anns = coco_eval.cocoGt.anns
    dt_anns = coco_eval.cocoDt.anns
    tp_ious: dict[int, list[float]] = defaultdict(list)
    for e in coco_eval.evalImgs:
        if e is None or e["aRng"] != area_all:
            continue
        dtm = e["dtMatches"]
        if dtm.size == 0:
            continue
        dti = e["dtIgnore"][0]
        for d_idx, g_id in enumerate(dtm[0]):
            if g_id <= 0 or dti[d_idx]:
                continue
            iou = _xywh_iou(dt_anns[int(e["dtIds"][d_idx])]["bbox"],
                            gt_anns[int(g_id)]["bbox"])
            assert iou >= 0.5 - 1e-6, (iou, e["image_id"], e["category_id"])
            tp_ious[int(e["category_id"])].append(iou)
    # GT coverage from the stored (unpermuted) IoU matrices: rows =
    # score-sorted dets (≤ maxDets[-1]), cols = coco_eval._gts order.
    cov: list[float] = []
    for img_id in p.imgIds:
        for cat_id in p.catIds:
            gts = coco_eval._gts.get((img_id, cat_id), [])
            if not gts:
                continue
            ious = coco_eval.ious.get((img_id, cat_id), [])
            ious = np.asarray(ious)
            for g_idx, g in enumerate(gts):
                if g.get("iscrowd", 0) or g.get("ignore", 0):
                    continue
                cov.append(float(ious[:, g_idx].max()) if ious.size else 0.0)
    all_tp = [v for vs in tp_ious.values() for v in vs]
    out = {
        f"{prefix}_n_tp50": len(all_tp),
        f"{prefix}_n_gt": len(cov),
        f"{prefix}_mIoU_gt": float(np.mean(cov)) * 100 if cov else 0.0,
    }
    if all_tp:
        out[f"{prefix}_mIoU_tp50"] = float(np.mean(all_tp)) * 100
        out[f"{prefix}_mIoU_tp50_cls"] = float(
            np.mean([np.mean(v) for v in tp_ious.values()])) * 100
        for c, v in sorted(tp_ious.items()):
            out[f"{prefix}_mIoU_tp50_cat{c}"] = float(np.mean(v)) * 100
            out[f"{prefix}_n_tp50_cat{c}"] = len(v)
    return out


def decoded_to_coco(
    decoded: list[dict],
    image_ids,
    orig_hw,
    image_size: int = 512,
    prediction_id: int | None = None,
) -> list[dict]:
    """``decode_centernet`` outputs (512 space) → COCO dicts in ORIGINAL
    coordinates — the second of the two coordinate-boundary crossings.

    decoded: one dict per frame ({boxes [K,4] xywh, scores, classes});
    image_ids: [T] ints; orig_hw: [T, 2] (h, w) per frame.
    """
    out = []
    for t, d in enumerate(decoded):
        oh, ow = int(orig_hw[t][0]), int(orig_hw[t][1])
        sx, sy = ow / image_size, oh / image_size
        # One device→host copy per field per frame. Indexing the GPU tensors
        # per detection would force several GPU syncs per box; tolist() of the
        # same tensors gives the same values.
        boxes = d["boxes"].cpu().tolist()
        scores = d["scores"].cpu().tolist()
        classes = d["classes"].cpu().tolist()
        for i in range(len(boxes)):
            x1, y1, w, h = boxes[i]
            rec = {
                "image_id": int(image_ids[t]),
                "category_id": int(classes[i]),
                "bbox": [x1 * sx, y1 * sy, w * sx, h * sy],
                "score": float(scores[i]),
            }
            if prediction_id is not None:
                rec["prediction_id"] = int(prediction_id)
            out.append(rec)
    return out


# --------------------------------------------------------------------------
# Depth
# --------------------------------------------------------------------------


DEPTH_METRIC_KEYS = ("abs_rel", "rmse", "delta_1", "delta_2", "delta_3")


def depth_metrics(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    min_depth: float = 0.1,
    max_depth: float = 80.0,
) -> dict[str, float]:
    """Metric depth (meters, same shape) → the standard Eigen set on the
    valid-GT mask: AbsRel, RMSE (meters), and threshold accuracies
    δ_i = fraction of pixels with max(d/d*, d*/d) < 1.25^i, i ∈ {1,2,3}.
    Returns NaNs when nothing is valid.

    Predictions are clamped to [min_depth, max_depth] before scoring — the
    standard Eigen protocol (Monodepth2/DAv2 eval). The clamp also keeps a
    diverged head (pred = exp(logit) can reach exp(40) ≈ 2e17) from
    overflowing squared-fp32 RMSE to inf, which would poison the
    AbsRel-based best-of-N ranking for that clip."""
    pred = pred_depth.float()
    gt = gt_depth.float()
    valid = (gt > min_depth) & (gt < max_depth)
    if int(valid.sum()) == 0:
        return {k: float("nan") for k in DEPTH_METRIC_KEYS}
    p, g = pred[valid].clamp(min=min_depth, max=max_depth), gt[valid]
    abs_rel = ((p - g).abs() / g).mean()
    rmse = ((p - g) ** 2).mean().sqrt()
    delta = torch.maximum(p / g, g / p)
    out = {"abs_rel": float(abs_rel), "rmse": float(rmse)}
    for i in (1, 2, 3):
        out[f"delta_{i}"] = float((delta < 1.25 ** i).float().mean())
    return out


def mean_depth_metrics(metric_dicts: list[dict]) -> dict[str, float]:
    """NaN-mean each Eigen metric over a list of depth_metrics() dicts."""
    return {
        k: float(np.nanmean([m[k] for m in metric_dicts]))
        for k in DEPTH_METRIC_KEYS
    }


def ranked_depth(
    per_clip_metrics: dict, select_key: str = "abs_rel"
) -> dict[str, float]:
    """{clip_id: {prediction_id: depth_metrics dict}} → per-clip
    best/median/worst selection, then NaN-mean of EVERY Eigen metric over
    the selected futures.

    ONE selection rule: futures are ranked per clip by ``select_key``
    (AbsRel, an error → ascending; NaN ranks worst; median = ascending
    index len//2, FlowWM's AP-ranking convention). The other metrics are
    reported for the SELECTED future, so 'best_rmse' means "RMSE of the
    AbsRel-best future", not an independently optimized RMSE.
    """
    picks: dict[str, list[dict]] = {"best": [], "median": [], "worst": []}
    for scores in per_clip_metrics.values():
        if not scores:
            continue
        items = sorted(
            scores.items(),
            key=lambda kv: (np.isnan(kv[1][select_key]), kv[1][select_key]),
        )
        picks["best"].append(items[0][1])
        picks["median"].append(items[len(items) // 2][1])
        picks["worst"].append(items[-1][1])
    if not picks["best"]:
        return {}
    out = {}
    for rank, dicts in picks.items():
        for k, v in mean_depth_metrics(dicts).items():
            out[f"{rank}_{k}"] = v
    return out
