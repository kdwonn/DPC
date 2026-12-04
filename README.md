<h1 align="center">Denoising Predictive Coding (DPC)</h1>

<p align="center"><b>End-to-End Generative World Models</b></p>

<p align="center">
  <a href="https://kdwonn.github.io/">Dongwon Kim</a><sup>1</sup> &nbsp;
  <a href="https://yehogwon.github.io/">Yeho Gwon</a><sup>2</sup> &nbsp;
  <a href="https://gawon1224.github.io/">Gawon Seo</a><sup>2</sup> &nbsp;
  <a href="https://yingwangg.github.io/">Ying Wang</a><sup>3</sup> &nbsp;
  <a href="https://gaoyuezhou.github.io/">Gaoyue Zhou</a><sup>3</sup> &nbsp;
  <a href="https://jeanyson.github.io/">Jeany Son</a><sup>2</sup> &nbsp;
  <a href="https://suhakwak.github.io/">Suha Kwak</a><sup>2</sup>
</p>

<p align="center"><sup>1</sup>KAIST &nbsp; <sup>2</sup>POSTECH &nbsp; <sup>3</sup>NYU</p>

<p align="center">
  <a href="https://kdwonn.github.io/dpc/"><b>Project page</b></a> &nbsp;|&nbsp;
  <a href="https://kdwonn.github.io/dpc/assets/paper/DPC.pdf"><b>Paper (PDF)</b></a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/kdwon/DPC"><b>Checkpoints</b></a> &nbsp;|&nbsp;
  arXiv (soon)
</p>

Code and training recipes for **Denoising Predictive Coding: End-to-End Generative World Models**.

<p align="center"><img src="assets/overview.png" width="100%" alt="Overview of DPC"></p>

**Overview of DPC.** (a) One forward pass runs the MoT denoiser over a clean context stream and a noisy stream of the
same clip. The noisy stream holds detached, noised latents and actions, so the gradient of the denoising loss returns
to the encoder E<sub>θ</sub> only through the clean blocks that a noisy block reads. (b) The block mask: a noisy block
attends to itself and to all earlier clean blocks, never to its own clean copy.

## Abstract

World models predict how an environment evolves from past observations and actions, a basis for policy learning and
planning. Real-world observations are partial and bury high-level structure in perceptual detail, calling for a
stochastic world model whose representation is learned end to end with the dynamics. However, existing stochastic world
models predict in pixels or in reconstruction-oriented VAE features fixed before the dynamics are learned. To address
this, we propose Denoising Predictive Coding (DPC), which turns a video generative model into a Joint-Embedding
Predictive Architecture (JEPA): its high-level representation is learned end to end by predictive coding with the
denoising loss itself, the error in denoising future latents from past ones. On real-world driving and navigation, DPC
improves over a frozen representation and deterministic prediction. DPC-WAM, our World-Action Model trained from scratch
on 4,500 hours of robot data, is comparable to recent vision-language-action and world-action models with far fewer
parameters.

## Setup

### Installation

Python 3.12 and [uv](https://docs.astral.sh/uv/). The lock file holds two torch stacks that exclude each other:

```bash
uv sync                                          # group ada: torch 2.7 (CUDA 12.6), robosuite, robocasa
uv sync --no-default-groups --group b200         # group b200: torch 2.13, torchcodec, for Blackwell GPUs (no simulators)
```

- `ada` is for evaluation in simulation and for GPUs older than Blackwell. `b200` is what pretraining and the fine-tunes
  used.
- With `b200`, pass `UV_RUN_ARGS="--no-default-groups --group b200"` to the launchers, or set `PYTHON` to the
  environment's python.
- Run everything from the repository root. `python` below means the environment's python (`uv run python`).

The model configs use FlashAttention-4 (`model.use_fa4=true`). On GPUs or drivers where it does not work, add
`model.use_fa4=false` for training and set `DPC_USE_FA4=0` in the environment for evaluation: it replaces the value that
the run config stores. The WAM evaluation launchers already pass `--model-override use_fa4=false`.
It is the same attention through PyTorch's FlexAttention, only slower.

### Paths and external weights

```bash
cp .env.example .env      # fill in, absolute paths only
set -a; source .env; set +a
```

| Variable | Holds | Needed for |
|---|---|---|
| `DINOV3_DIR` | `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` (Waymo, RECON), `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` (WAM) | everything |
| `CKPT_DIR` | the released checkpoints, one folder each ([Checkpoints](#checkpoints)) | evaluation, fine-tuning, decoder |
| `OUTPUT_DIR` | run outputs (default `outputs/`) | optional |
| `WAYMO_ROOT` | `shard00` … `shard15` and `val` | Waymo |
| `NAV_ROOT` | `recon/` in the NWM layout | RECON |
| `OXE_ROOT`, `OXE_STATS` | robot datasets, action statistics | WAM training |
| `LANG_CACHE_DIR` | umT5-XXL text embeddings | WAM training and evaluation |
| `OPENWAM_CKPT` | the `OpenWAM-Alpha-Sim-RoboCasa365` folder (only its normalization statistics are read) | pretraining, RoboCasa |
| `ROBOTWIN_ROOT` | converted RoboTwin data | RoboTwin training |
| `WAN_VAE` | `Wan2.2_VAE.pth` of Wan2.2-TI2V-5B | pixel decoder |

- **DINOv3.** Request the weights from [Meta](https://github.com/facebookresearch/dinov3). If you only have the
  Hugging Face copy, `scripts/convert_dinov3_hf_to_hub.py` converts it to the `.pth` format. The backbone code comes
  from `torch.hub` (`facebookresearch/dinov3`), so the first run needs network access.
- **umT5-XXL.** `google/umt5-xxl` encodes the instructions. The evaluation servers encode an instruction live when it is
  not in the cache; the encoder takes about 23 GB in fp32.

### Checkpoints

The checkpoints are on Hugging Face at [kdwon/DPC](https://huggingface.co/kdwon/DPC), one folder each. Download them
into `$CKPT_DIR`:

```bash
hf download kdwon/DPC --local-dir $CKPT_DIR                              # all of them (37 GB)
hf download kdwon/DPC --local-dir $CKPT_DIR --include "wam_robocasa/*"   # one of them
```


| Folder | Model | Size | Step |
|---|---|---|---|
| `waymo` | forecasting, 353M, with its Plain-DETR head `detection_head.pt` | 1.4 GB | 36,000 |
| `recon` | planning, 479M | 1.8 GB | 72,000 |
| `wam_660k` | pretrained DPC-WAM, 1.5B, with the slow target encoder | 6.0 GB | 660,000 |
| `wam_robocasa` | fine-tuned on RoboCasa-365 | 5.7 GB | 200,000 |
| `wam_robotwin_clean` | fine-tuned on the clean RoboTwin data | 5.7 GB | 10,000 |
| `wam_robotwin_full` | fine-tuned on the full RoboTwin data | 5.7 GB | 125,000 |
| `wam_robolab` | fine-tuned on DROID | 5.7 GB | 200,000 |
| `decoder` | pixel decoder of `wam_660k`, 0.65B, with EMA weights | 4.9 GB | 200,000 |

Each folder has the same shape:

```
<name>/.hydra/config.yaml                      the full config of the run
<name>/checkpoint-<step>/model.safetensors     the weights
<name>/checkpoint-<step>/custom_checkpoint_0.pkl   only wam_660k (slow target encoder) and decoder (EMA)
<name>/stats/                                  only the fine-tunes: action statistics of the action decoder
```

Keep the folder names. The decoder looks for `$CKPT_DIR/wam_660k`, and a Waymo head records the name of its run.

Load a model in Python:

```python
from pathlib import Path
import os
import torch
from hydra.utils import instantiate
from safetensors.torch import load_file
from utils.checkpoint import load_run_config

run = Path(os.environ["CKPT_DIR"]) / "wam_660k"
cfg = load_run_config(run / ".hydra/config.yaml")
cfg.model.use_fa4 = False                       # unless FlashAttention-4 works on your GPU
model = instantiate(cfg.model)
model.load_state_dict(load_file(run / "checkpoint-660000/model.safetensors"), strict=True)
model.eval().cuda()
```

`scripts/export_checkpoint.py` writes this layout from a training run.

## World models

### Waymo forecasting

**Data.** The raw Waymo Open Dataset v1.x perception tfrecords become 16 training shards and one validation tree: five
cameras at 512×512, boxes and Depth-Anything-V2 depth. The converter is the public one of FlowWM.

```bash
git clone https://github.com/facebookresearch/Flow-World-Models
WAYMO_RAW=<tfrecords> FLOWWM=$PWD/Flow-World-Models WAYMO_ROOT=<export root> STAGES=all bash scripts/export_waymo_x5.sh
```

**Train** (36,000 steps, global batch 32; 4 GPUs × 8, or 2 × 16 for `det`):

```bash
bash scripts/launch/waymo.sh                  # DPC = e2e sto
bash scripts/launch/waymo.sh frozen sto       # the other cells: [e2e|frozen] [sto|det]
```

**Evaluate** (4 context frames, 12 forecast frames, 10 Euler steps, 16 samples):

```bash
HEAD=$CKPT_DIR/waymo/detection_head.pt bash scripts/launch/eval_waymo.sh             # the released model
bash scripts/launch/eval_waymo.sh <run_dir> e2e sto                                   # your own run
```

Without `HEAD`, the script first trains a Plain-DETR head for 10 epochs on the encoder of the run. An end-to-end model
needs a head of its own encoder; the frozen models share one.

| | AP_L(16) | AP_L(Oracle) |
|---|---|---|
| frozen, deterministic | 15.48 | 56.91 |
| end to end, deterministic | 17.17 | 57.02 |
| frozen, stochastic | 18.15 | 56.91 |
| **end to end, stochastic (DPC)** | **19.87** | **57.98** |

A deterministic model commits to one future, so its score is the key `coco.Det_AP_large`. A stochastic model is scored
on the best of 16 (`coco.Best_AP_large`).

### RECON planning

**Data.** Preprocess RECON with the public [NWM](https://github.com/facebookresearch/nwm) instructions into
`$NAV_ROOT/recon`. The splits are in `data/nav_splits/recon`, copied from NWM.

```bash
bash scripts/launch/recon.sh                  # e2e sto = DPC; 72,000 steps, 1 GPU, batch 64
bash scripts/launch/eval_recon.sh             # $CKPT_DIR/recon, or pass a run directory
```

The evaluation is the CEM protocol of NWM on 100 planning tuples: 80 samples, top 5, 3 repeats, 16 Euler steps. The skip
head predicts the last planned frame in one jump.

| | ATE | RPE |
|---|---|---|
| frozen, deterministic | 1.255 | 0.352 |
| end to end, deterministic | 1.211 | 0.347 |
| frozen, stochastic | 1.257 | 0.351 |
| **end to end, stochastic (DPC)** | **1.164** | **0.340** |

**The numbers depend on the GPU.** The paper measured them on a B200. The released checkpoint gives 1.164 / 0.340 there
(1.167 / 0.341 in a second run) and **1.218 / 0.349 on an RTX 6000 Ada**, with the same seed and command. This repository
gives exactly the same 100 plans as the research code on the RTX 6000 Ada. CEM ranks candidates whose costs are close,
so small numerical differences change some plans. Compare models on the same GPU type.

## DPC-WAM

### Pretraining

DPC-WAM has 1.5B parameters (width 1152, 18 heads, 28 layers, DINOv3 ViT-B/16 trained at 0.1× learning rate). It is
trained from scratch on 4,500 hours of multi-robot data: AgiBot World, RoboCOIN, RoboCasa-365, DROID, Open X-Embodiment
and MimicGen. `data/specs/mixture_1009.json` and `data/oxe_specs.py` list the sources and their shares.

```bash
# 3 nodes x 8 GPUs, batch 16 per GPU (384 global); on every node:
NUM_MACHINES=3 MACHINE_RANK=<0|1|2> MAIN_PROCESS_IP=<node 0> PORT=29500 bash scripts/launch/wam_pretrain.sh <stage>
```

| Stage | Steps | Target encoder decay | Learning rate |
|---|---|---|---|
| 1 | 0 – 70K | 0.999 | 10K warmup, then 1e-4 |
| 2 | 70K – 300K | 0.9999 | 1e-4 |
| 3 | 300K – 600K | 0.99999 | 1e-4 |
| 4 | 600K – 660K | 0.99999 | 1−√ decay to 1e-6 |

The stages run in order. Each resumes the full state of the previous one, and the nodes must share `OUTPUT_DIR`.

**Data preparation.** `scripts/data_prep/build_pretrain_stats.sh` builds the action statistics, the keep ranges and the
language caches, one step at a time (`droid_idle pass1 keep u80 lang check`). [`data/README.md`](data/README.md)
describes the whole mixture: where to download each dataset, the converters in `scripts/data_prep/{robocoin,agibot}/`,
the relabeling and filtering rules, and how close a rebuild gets to our build. To reproduce the benchmark numbers,
start from the released `wam_660k`.

### RoboCasa-365

```bash
# data: the RoboCasa-365 LeRobot release, re-encoded for random access, then statistics and language cache
python scripts/reencode_lerobot_videos.py --help
DATASETS="robocasa365_atomic robocasa365_composite" bash scripts/data_prep/build_pretrain_stats.sh all

bash scripts/launch/wam_robocasa.sh                       # 200,000 steps, 8 GPUs, batch 16 per GPU
GPUS="0 1 2 3" bash scripts/launch/eval_robocasa.sh       # $CKPT_DIR/wam_robocasa, or pass a run directory
```

The evaluation runs the 50 target tasks with 50 episodes each (scene seeds 0–49, split `pretrain`, the official horizon
of each task), 32 actions per plan and 10 Euler steps. It runs in two passes (seeds 0–29 and 30–49) that
`eval/robocasa/pool.py` pools. An interrupted run continues when you start it again.

| Total | Atomic | Composite-Seen | Composite-Unseen |
|---|---|---|---|
| 47.6 | 82.8 | 45.4 | 10.4 |

The atomic numbers of seeds 0–29 were measured with a language cache that held every instruction (`LANG_MODE=cache`);
the launcher default encodes missing instructions live.

### RoboTwin 2.0

```bash
export DATA=<dir>                                                        # zips, HDF5 and converted repos
VARIANT=aloha-agilex_clean_50 bash scripts/data_prep/robotwin/fetch_convert.sh
VARIANT=aloha-agilex_randomized_500 bash scripts/data_prep/robotwin/fetch_convert.sh     # only for the full set
UMT5_DIR=<umT5-XXL dir> bash scripts/data_prep/robotwin/prepare_data.sh clean all  # or: full all
export ROBOTWIN_ROOT=$DATA/lerobot_u80 OXE_STATS=$DATA/stats LANG_CACHE_DIR=$DATA/lang

bash scripts/launch/wam_robotwin.sh clean     # 10,000 steps, 2 nodes x 8 GPUs, batch 16 per GPU
bash scripts/launch/wam_robotwin.sh full      # 125,000 steps
```

Evaluation needs a [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) checkout with its own python:

```bash
export ROBOTWIN_DIR=<checkout> ROBOTWIN_PYTHON=<its python>
GPUS="0 1 2 3" bash scripts/launch/eval_robotwin.sh clean
GPUS="0 1 2 3" bash scripts/launch/eval_robotwin.sh full
```

50 tasks, clean and randomized scenes, 100 episodes each, unseen instructions, 32 actions per plan, 10 Euler steps.

| Training set | Clean scenes | Randomized scenes |
|---|---|---|
| clean (50 demos per task) | 88.3 (C→C) | 46.3 (C→R) |
| full (+ 500 randomized demos per task) | 92.9 (Full-C) | 92.0 (Full-R) |

### RoboLab

The policy is fine-tuned on DROID and evaluated on RoboLab-120 **v0.3.2**, default instructions, 10 episodes per task.

```bash
DATASETS=droid bash scripts/data_prep/build_pretrain_stats.sh all        # DROID statistics and language cache
bash scripts/launch/wam_robolab.sh                                       # 200,000 steps, 8 GPUs, batch 16 per GPU

bash eval/robolab/setup_robolab.sh <dir>                                 # RoboLab v0.3.2 with its own environment
export ROBOLAB_DIR=<dir> OMNI_KIT_ACCEPT_EULA=YES                        # accepts the Isaac Sim licence
GPUS="0 1 2 3" bash scripts/launch/eval_robolab.sh
```

32 actions per plan, **5** Euler steps and no video-codec emulation (`--codec ""`).

| Total | Easy | Moderate | Complex |
|---|---|---|---|
| 24.7 | 22.8 | 29.7 | 20.0 |

`eval/robolab/run_round.sh` is the round runner of the released number. It adds balanced lanes, a guard against
simulator hangs and a pre-built instruction cache. RoboTwin has `eval/robotwin/eval.sh` in the same role.

### Pixel decoder

A 0.65B diffusion transformer maps latents of the 660K model to latents of the Wan2.2 VAE, which decodes them to
pixels. The paper uses it to show predicted futures; no table depends on it.

```bash
bash scripts/launch/decoder.sh       # 200,000 steps, 8 GPUs, batch 16 x 2 accumulation steps per GPU (256 global)
```

Decode latents with the released EMA weights:

```python
run = Path(os.environ["CKPT_DIR"]) / "decoder"
cfg = load_run_config(run / ".hydra/config.yaml")
cfg.model.compile_dit, cfg.model.compile_frozen = False, []
dec = instantiate(cfg.model)
ema = torch.load(run / "checkpoint-200000/custom_checkpoint_0.pkl", map_location="cpu", weights_only=True)
dec.load_state_dict({k.removeprefix("module."): v for k, v in ema.items() if k != "n_averaged"}, strict=True)
dec.eval().cuda()
dec.attach_frozen(dec.build_frozen("cuda"))     # slow target encoder of wam_660k and the Wan2.2 VAE

# cams: one float [B, 17, 3, H, W] tensor in [0, 1] per camera of cfg.model.cameras (H, W of the training clips)
with torch.autocast("cuda", torch.bfloat16):
    z, _ = dec.encode(cams)                     # or the z that DPCModel.sample() predicts
    frames = dec.decode_latent(dec.sample(z, steps=8))
```

## License

The code is released under **CC BY-NC 4.0** ([LICENSE](LICENSE)). Parts copied or adapted from other projects keep their
own licenses; [NOTICE.md](NOTICE.md) lists them. The encoders are fine-tuned from DINOv3, so the DINOv3 License also
applies to the checkpoints.
