# ------------------------------------------------------------------------
# Plain-DETR
# Copyright (c) 2023 Xi'an Jiaotong University & Microsoft Research Asia.
# Licensed under The MIT License [see LICENSE for details]
# ------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------

"""
Modules to compute the matching cost and solve the corresponding LSAP.
"""
from concurrent.futures import ThreadPoolExecutor

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from .box_ops import box_cxcywh_to_xyxy, bbox2delta  # dpc-port: was util.box_ops

# dpc-port: scipy's linear_sum_assignment releases the GIL, so the
# per-image solves parallelize.
_LSAP_POOL = ThreadPoolExecutor(max_workers=8)


def _batched_generalized_box_iou(boxes1, boxes2):
    """``generalized_box_iou`` for [B, Q, 4] x [B, M, 4] -> [B, Q, M].

    dpc-port: per-pair formula and op order are identical to
    box_ops.generalized_box_iou, evaluated over broadcast [B, Q, 1] x
    [B, 1, M] instead of a flattened 2D cross product. The 2D version's
    validity asserts are dropped here: they device-sync every matcher call,
    and padded rows (all-zero boxes) are degenerate on purpose; their
    columns are sliced off before LSAP and never affect a match.
    """
    b1 = boxes1[:, :, None]   # [B, Q, 1, 4]
    b2 = boxes2[:, None]      # [B, 1, M, 4]
    area1 = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    area2 = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    lt = torch.max(b1[..., :2], b2[..., :2])
    rb = torch.min(b1[..., 2:], b2[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1 + area2 - inter
    iou = inter / union
    lt_e = torch.min(b1[..., :2], b2[..., :2])
    rb_e = torch.max(b1[..., 2:], b2[..., 2:])
    wh_e = (rb_e - lt_e).clamp(min=0)
    area = wh_e[..., 0] * wh_e[..., 1]
    return iou - (area - union) / area


class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(
        self, cost_class: float = 1, cost_bbox: float = 1, cost_giou: float = 1, cost_bbox_type: str = "l1",
    ):
        """Creates the matcher

        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_bbox: This is the relative weight of the L1 error of the bounding box coordinates in the matching cost
            cost_giou: This is the relative weight of the giou loss of the bounding box in the matching cost
            cost_bbox_type: This decides how to calculate box loss.
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.cost_bbox_type = cost_bbox_type
        assert (
            cost_class != 0 or cost_bbox != 0 or cost_giou != 0
        ), "all costs cant be 0"

    def forward(self, outputs, targets):
        """ Performs the matching

        Params:
            outputs: This is a dict that contains at least these entries:
                 "pred_logits": Tensor of dim [batch_size, num_queries, num_classes] with the classification logits
                 "pred_boxes": Tensor of dim [batch_size, num_queries, 4] with the predicted box coordinates

            targets: This is a list of targets (len(targets) = batch_size), where each target is a dict containing:
                 "labels": Tensor of dim [num_target_boxes] (where num_target_boxes is the number of ground-truth
                           objects in the target) containing the class labels
                 "boxes": Tensor of dim [num_target_boxes, 4] containing the target box coordinates

        Returns:
            A list of size batch_size, containing tuples of (index_i, index_j) where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected targets (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_boxes)
        """
        # dpc-port: upstream computes the costs for all cross-image pairs and
        # keeps the block diagonal. This form pads targets to the per-call max
        # GT count M and computes only the [B, Q, M] costs. Per-pair math and
        # op order are unchanged (focal terms, cdist p=1 on reparam deltas,
        # giou); padded columns are sliced off before LSAP and never affect a
        # match.
        with torch.no_grad():
            bs, num_queries = outputs["pred_logits"].shape[:2]
            alpha = 0.25
            gamma = 2.0
            sizes = [len(v["boxes"]) for v in targets]
            M = max(sizes) if sizes else 0
            device = outputs["pred_logits"].device
            if M == 0:
                e = torch.empty(0, dtype=torch.int64)
                return [(e, e)] * bs
            tgt_bbox = torch.zeros(bs, M, 4, device=device)
            tgt_ids = torch.zeros(bs, M, dtype=torch.long, device=device)
            for i, v in enumerate(targets):
                if sizes[i]:
                    tgt_bbox[i, : sizes[i]] = v["boxes"]
                    tgt_ids[i, : sizes[i]] = v["labels"]

            # Compute the classification cost.
            out_prob = outputs["pred_logits"].sigmoid()      # [B, Q, C]
            neg_cost_class = (
                (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
            )
            pos_cost_class = (
                alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
            )
            idx = tgt_ids[:, None, :].expand(bs, num_queries, M)
            cost_class = (
                pos_cost_class.gather(2, idx) - neg_cost_class.gather(2, idx)
            )                                                # [B, Q, M]

            # Compute the L1 cost between boxes
            if self.cost_bbox_type == "l1":
                cost_bbox = torch.cdist(outputs["pred_boxes"], tgt_bbox, p=1)
            elif self.cost_bbox_type == "reparam":
                # Per-(query, gt) deltas via broadcast [B,Q,1,4] x [B,1,M,4];
                # pairwise=False — the broadcasting IS the pairing here.
                tgt_delta = bbox2delta(
                    outputs["pred_boxes_old"][:, :, None],
                    tgt_bbox[:, None],
                    pairwise=False,
                )                                            # [B, Q, M, 4]
                cost_bbox = torch.cdist(
                    outputs["pred_deltas"][:, :, None], tgt_delta, p=1
                ).squeeze(2)                                 # [B, Q, M]
            else:
                raise NotImplementedError

            # Compute the giou cost betwen boxes
            cost_giou = -_batched_generalized_box_iou(
                box_cxcywh_to_xyxy(outputs["pred_boxes"]),
                box_cxcywh_to_xyxy(tgt_bbox),
            )

            # Final cost matrix; ONE D2H copy, per-image views on the host.
            C = (
                self.cost_bbox * cost_bbox
                + self.cost_class * cost_class
                + self.cost_giou * cost_giou
            ).cpu().numpy()                                  # [B, Q, M]
            lsap_futures = [
                _LSAP_POOL.submit(linear_sum_assignment, C[i, :, : sizes[i]])
                for i in range(bs)
            ]
            return [
                (
                    torch.as_tensor(i_idx, dtype=torch.int64),
                    torch.as_tensor(j_idx, dtype=torch.int64),
                )
                for i_idx, j_idx in (f.result() for f in lsap_futures)
            ]


def build_matcher(args):
    return HungarianMatcher(
        cost_class=args.set_cost_class,
        cost_bbox=args.set_cost_bbox,
        cost_giou=args.set_cost_giou,
        cost_bbox_type='l1' if (not args.reparam) else 'reparam',
    )
