# dpc-port: ViTDet simple feature pyramid (arXiv 2203.16527), adapted from
# detectron2 (https://github.com/facebookresearch/detectron2),
# detectron2/modeling/backbone/vit.py::SimpleFeaturePyramid at commit
# a2f4a877. See NOTICE.md. Differences from the detectron2 original, all
# mechanical:
#   - operates on ONE already-extracted NCHW map (no Backbone wrapper,
#     no top_block, no square_pad) and returns a high-res-first list;
#   - detectron2's channel-first LayerNorm == the vendored LayerNorm2D
#     (both normalize dim=1 per position with affine), so the existing
#     class is reused instead of vendoring batch_norm.py;
#   - detectron2's Conv2d(norm=..., activation=None) wrapper is expanded
#     inline as Conv2d(bias=False) + LayerNorm2D — conv → norm, NO
#     activation on the 1x1/3x3 tails (the only GELU in the module is
#     inside the scale-4.0 stem, exactly as upstream).

import math

import torch.nn as nn

from .layer_utils import LayerNorm2D


class SimpleFeaturePyramid(nn.Module):
    """Parallel conv/deconv stems on a single stride-``in_stride`` map.

    scale_factors are relative to the INPUT map (high-res first). The
    default (4.0, 2.0, 1.0, 0.5) turns a stride-16 32x32 map into levels
    at strides [4, 8, 16, 32] (128/64/32/16 px grids at 512 input) — the
    ViTDet ratio set.

    Per scale (dim = input channels, out = out_channels):
      4.0: deconv(dim->dim/2, k2s2) + LN + GELU + deconv(dim/2->dim/4, k2s2)
      2.0: deconv(dim->dim/2, k2s2)
      1.0: passthrough
      0.5: maxpool(k2s2)
    then every level gets 1x1(->out, no bias)+LN and 3x3(->out, no bias)+LN.
    """

    def __init__(self, dim: int, out_channels: int,
                 scale_factors=(4.0, 2.0, 1.0, 0.5)):
        super().__init__()
        self.scale_factors = tuple(scale_factors)
        self.stages = nn.ModuleList()
        for scale in self.scale_factors:
            out_dim = dim
            if scale == 4.0:
                layers = [
                    nn.ConvTranspose2d(dim, dim // 2, kernel_size=2, stride=2),
                    LayerNorm2D(dim // 2),
                    nn.GELU(),
                    nn.ConvTranspose2d(dim // 2, dim // 4, kernel_size=2, stride=2),
                ]
                out_dim = dim // 4
            elif scale == 2.0:
                layers = [nn.ConvTranspose2d(dim, dim // 2, kernel_size=2, stride=2)]
                out_dim = dim // 2
            elif scale == 1.0:
                layers = []
            elif scale == 0.5:
                layers = [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                raise NotImplementedError(f"scale_factor={scale} is not supported yet.")
            layers.extend([
                nn.Conv2d(out_dim, out_channels, kernel_size=1, bias=False),
                LayerNorm2D(out_channels),
                nn.Conv2d(out_channels, out_channels, kernel_size=3,
                          padding=1, bias=False),
                LayerNorm2D(out_channels),
            ])
            self.stages.append(nn.Sequential(*layers))

    def strides(self, in_stride: int) -> list[int]:
        """Pyramid strides for a given input-map stride, high-res first."""
        return [int(in_stride / s) for s in self.scale_factors]

    def forward(self, x):
        """NCHW map -> list of NCHW levels, high-res first."""
        return [stage(x) for stage in self.stages]


def assert_strides_are_log2_contiguous(strides):
    """Mirror of detectron2's guard: each stride doubles the previous."""
    for i, stride in enumerate(strides[1:], 1):
        assert stride == 2 * strides[i - 1], (
            f"Strides {strides[i - 1]} {stride} are not log2 contiguous"
        )
    assert all(s == int(2 ** round(math.log2(s))) for s in strides)
