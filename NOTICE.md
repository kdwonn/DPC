# Third-party code

The code of this repository is released under CC BY-NC 4.0. Some files are copied or adapted from other projects.
Those parts keep their upstream license. This file lists them. "License not verified" means that the license text was
not checked when this file was written: read it in the upstream repository before you reuse that part.

## FlowWM

- Upstream: https://github.com/facebookresearch/Flow-World-Models
- License: CC BY-NC 4.0, Copyright (c) 2025 Francois Porcher, FAIR (Fundamental AI Research), Meta
- Files:
  - `utils/ranked_cocoeval.py`: ported from `evaluators/ranked_cocoeval.py`. Progress prints were added and the
    per-video accumulation groups its inputs once. The math is unchanged. The class extends `COCOeval` of pycocotools
    (https://github.com/ppwwyyxx/cocoapi, FreeBSD license according to the package metadata).
  - `models/heatmap_head.py`: the heatmap heads are ported from `models/models.py`.
  - `utils/waymo_metrics.py`: follows the detection evaluation of `evaluators/evaluator.py`. Rewritten.
  - `utils/visualize.py`: the color mapping of `pca_rgb_frames` follows `utils/utils_visualisation.py`. Rewritten.

## NWM (Navigation World Models)

- Upstream: https://github.com/facebookresearch/nwm
- License: CC BY-NC 4.0, Copyright (c) Meta Platforms, Inc. and affiliates
- Files:
  - `planning/cem.py`: the CEM planner of `planning_eval.py` and helpers of `misc.py`, refactored into a planner class.
    The soft elite rule, the sigma floor and the body-frame action conversion were added.
  - `planning/metrics.py`: the metrics of `planning_eval.py`, re-implemented in closed form without `evo`.
  - `data/nav.py`: geometry helpers and preprocessing of `misc.py` and `datasets.py`. The datasets were rewritten.
  - `data/nav_splits/recon/`: copied unchanged from `data_splits/recon/`.
- The port was made through CompACT, a codebase that builds on NWM. Line numbers in the comments refer to CompACT.
  License of the CompACT changes: not verified.

## OpenWAM, DiffSynth-Studio and Wan 2.2

- Upstream: https://github.com/OpenWAM-Official/OpenWAM, Apache-2.0. Its Wan code derives from DiffSynth-Studio
  (https://github.com/modelscope/DiffSynth-Studio, Apache-2.0 according to OpenWAM) and Wan 2.2
  (https://github.com/Wan-Video/Wan2.2, license not verified).
- Files:
  - `models/wan/vae.py`: copied from OpenWAM commit a8992b6. Only a header was added.
  - `models/wan/block.py`, `layers.py`, `rope.py`, `schedule.py`, `transition.py`: adapted from OpenWAM commit d8dd33d
    for the DPC transition. Parameter names match the released Wan checkpoints. The header of each file says what
    changed.
  - `models/wan/latent.py`, `models/wan/load.py`: our code around the Wan patch layers and checkpoint formats.
  - `models/zdec/dit.py`: uses the layers of `models/wan/`.
  - `models/augment.py`: the color jitter follows the behavior of OpenWAM. Rewritten.
  - `data/openwam_space.py`: the conversion functions are copied from `benchmarks/utils/action_conversion.py`
    (commit a8992b6).
  - `scripts/data_prep/robocoin/aggregate.py`: the head and wrist camera priority lists are copied from OpenWAM's
    RoboCOIN reader (`robocoin.py`) and extended with a few RoboCOIN head keys.

## any4lerobot

- Upstream: https://github.com/Tavish9/any4lerobot, MIT.
- `scripts/data_prep/agibot/convert_dex.py`: the per-frame rules of `agibot_utils.load_local_dataset` (dtype, short and
  empty action arrays, the end-effector index fallback) and its dexterous-hand schema are followed. Rewritten.

## Plain-DETR head: DINOv3, Plain-DETR, Deformable DETR, DETR, detectron2

Comments with `dpc-port` or `dev` mark the changes to the code in `models/plain_detr/`.

- DINOv3: https://github.com/facebookresearch/dinov3, DINOv3 License Agreement, Copyright (c) Meta Platforms, Inc. and
  affiliates. Files: `box_ops.py`, `config.py`, `detr.py`, `global_rpe_decomp_decoder.py`, `layer_utils.py`, `misc.py`,
  `position_encoding.py`, `transformer.py`, `transformer_encoder.py`.
- Plain-DETR: https://github.com/impiga/Plain-DETR, MIT, Copyright (c) 2023 Xi'an Jiaotong University & Microsoft
  Research Asia. Files: `criterion.py`, `matcher.py`, and the base of the DINOv3 files whose header names it.
- Deformable DETR: https://github.com/fundamentalvision/Deformable-DETR, Apache-2.0, Copyright (c) 2020 SenseTime. Base
  of the files whose header names it.
- DETR: https://github.com/facebookresearch/detr, Copyright (c) Facebook, Inc. and its affiliates. License not verified.
  Base of the files whose header names it.
- detectron2: https://github.com/facebookresearch/detectron2, license not verified. File: `simple_fpn.py`, adapted from
  `detectron2/modeling/backbone/vit.py` (`SimpleFeaturePyramid`) at commit a2f4a877. The header lists the changes.

The licenses of Plain-DETR and Deformable DETR are stated here as the file headers give them.

## DINOv3 and DINOv2 backbones

- The encoders start from the DINOv3 weights of https://github.com/facebookresearch/dinov3 (DINOv3 License Agreement).
  The code is loaded through `torch.hub` and is not part of this repository. Checkpoints whose encoder was trained from
  these weights, and the files listed above, are subject to the DINOv3 License Agreement.
- `models/regularizers.py`: `gram_anchor_loss` re-implements the Gram loss of DINOv3.
- `models/encoder.py` can also load DINOv2 (https://github.com/facebookresearch/dinov2, Apache-2.0) through `torch.hub`.
- `scripts/convert_dinov3_hf_to_hub.py`: the key mapping is copied from Hugging Face transformers
  (https://github.com/huggingface/transformers, Apache-2.0 according to the package metadata).

## Geometric-Action-Model (GAM)

- Upstream: https://github.com/cvlab-kaist/Geometric-Action-Model
- License: MIT, Copyright (c) 2026 Jisang Han, Seonghu Jeon, Jaewoo Jung, Rene Zurbrugg, Honggyu An, Tifanny Portela,
  Marco Hutter, Marc Pollefeys, Seungryong Kim, and Sunghwan Hong
- Files:
  - `data/oxe_specs.py`: dataset registry, ported from `src/robot/data/pretraining.py`.
  - `data/action_space.py`: numpy version of the GAM transforms, with the same names.
  - `scripts/compute_droid_nonidle_ranges.py`: port of `scripts/pretraining/compute_droid_nonidle_ranges.py`.

## MAR

- Upstream: https://github.com/LTH14/mar, license not verified.
- `models/denoise_heads.py`: the residual MLP head follows the design of `diffloss.py`.
