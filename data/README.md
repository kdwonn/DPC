# Pretraining data of DPC-WAM

This page explains how to rebuild the pretraining mixture of DPC-WAM from public data. It covers where each dataset
comes from, how it is converted, relabeled and filtered, and which commands write the files that training reads. You
need it only to pretrain or fine-tune. Every released checkpoint carries its own action statistics, so evaluation needs
none of it.

## The mixture

The mixture is the dataset group `pretrain_1011` of `data/oxe_specs.py` (907 specs, one per dataset, task or repo).
The configuration is `configs/data/mixture_u80.yaml`. Counts are after filtering.

| Source | Specs | Episodes | Hours | Download | Paper |
|---|---|---|---|---|---|
| AgiBot World, gripper tasks | 174 | 151,862 (both AgiBot rows) | 1,971 | [griffinlabs/AgiBot-World-Beta-no-torso-movement](https://huggingface.co/datasets/griffinlabs/AgiBot-World-Beta-no-torso-movement) | [AgiBot World Colosseo](https://arxiv.org/abs/2503.06669) |
| AgiBot World, dexterous-hand tasks | 19 | (above) | (above) | [agibot-world/AgiBotWorld-Beta](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta) (raw) | (above) |
| RoboCOIN | 698 | 149,664 | 959 | [RoboCOIN organization](https://huggingface.co/RoboCOIN) | [RoboCOIN](https://arxiv.org/abs/2511.17441) |
| RoboCasa-365, human pretraining splits | 2 | 32,040 | 398 | [pretrain-composite](https://huggingface.co/datasets/ember-lab-berkeley/robocasa365-pretrain-composite), [pretrain-atomic](https://huggingface.co/datasets/ember-lab-berkeley/robocasa365-pretrain-atomic) | [RoboCasa365](https://arxiv.org/abs/2603.04356) |
| DROID | 1 | 74,546 | 329 | [lerobot/droid_1.0.1](https://huggingface.co/datasets/lerobot/droid_1.0.1) | [DROID](https://arxiv.org/abs/2403.12945) |
| Open X-Embodiment | 12 | 192,049 | 704 | the 12 repos below | [Open X-Embodiment](https://arxiv.org/abs/2310.08864) |
| MimicGen, core | 1 | 26,000 | 117 | [amandlek/mimicgen_datasets](https://huggingface.co/datasets/amandlek/mimicgen_datasets), folder `core/` | [MimicGen](https://arxiv.org/abs/2310.17596) |
| **Total** | **907** | **626,161** | **4,478** | | |

The 12 Open X-Embodiment datasets, all LeRobot v3.0 on Hugging Face:

| Dataset | Repo |
|---|---|
| Fractal | [BrunoM42/fractal20220817_data_lerobot](https://huggingface.co/datasets/BrunoM42/fractal20220817_data_lerobot) |
| Bridge | [BrunoM42/bridge_orig_lerobot](https://huggingface.co/datasets/BrunoM42/bridge_orig_lerobot) |
| BC-Z | [tailong-wu/bc_z_lerobot_v30](https://huggingface.co/datasets/tailong-wu/bc_z_lerobot_v30) |
| FurnitureBench | [tailong-wu/furniture_bench_dataset_lerobot_v30](https://huggingface.co/datasets/tailong-wu/furniture_bench_dataset_lerobot_v30) |
| Stanford Hydra | [lerobot/stanford_hydra_dataset](https://huggingface.co/datasets/lerobot/stanford_hydra_dataset) |
| FMB | [lerobot/fmb](https://huggingface.co/datasets/lerobot/fmb) |
| Austin Sailor | [lerobot/austin_sailor_dataset](https://huggingface.co/datasets/lerobot/austin_sailor_dataset) |
| Berkeley Autolab UR5 | [lerobot/berkeley_autolab_ur5](https://huggingface.co/datasets/lerobot/berkeley_autolab_ur5) |
| Taco Play | [lerobot/taco_play](https://huggingface.co/datasets/lerobot/taco_play) |
| NYU Franka Play | [lerobot/nyu_franka_play_dataset](https://huggingface.co/datasets/lerobot/nyu_franka_play_dataset) |
| Jaco Play | [lerobot/jaco_play](https://huggingface.co/datasets/lerobot/jaco_play) |
| Kuka | [lerobot/stanford_kuka_multimodal_dataset](https://huggingface.co/datasets/lerobot/stanford_kuka_multimodal_dataset) |

The single-arm part follows the mixture of [GAM](https://arxiv.org/abs/2606.17046)
([code](https://github.com/cvlab-kaist/Geometric-Action-Model)). The other 10 Open X-Embodiment datasets of GAM and the
RoboCasa-365 MimicGen split are not in the mixture.

Each training window is drawn with equal probability among all valid window starts of all sources
(`weights: windows`), so a source contributes in proportion to its kept frames. Validation uses 2 % of the episodes.

## How exact the rebuild is

Every step from the public data to the training files is in this repository. We reran each converter on a sample of
its source and compared the result with our original output:

- `convert_dex.py` on 3 episodes of task 475: every data column identical (24 columns per episode).
- `convert_robocoin.py` on 3 public repos: identical census entries, except timings. The converted data rows were not
  compared.
- `episode_tasks.py` on the same 3 repos: the same rewrites (50, 30 and 0 episodes).
- `griffin_check.py` on gripper tasks 604 and 739 (739 moves its base) and dexterous-hand task 475: the same
  base-motion flags, odometry flags and dirty-episode blacklist entries. The decode checks ran on task 604 only, which
  has no failures, so the decode-failure part of the blacklists is not compared.
- `scripts/build_mixture_specs.py` on our original census and AgiBot files: the committed registry, all 891 entries
  identical, also with the 3 new census entries swapped in.

Some parts can still differ from our build:

- **RoboCOIN repos.** The organization held 810 repos when we downloaded it (October 2026) and holds more now.
  `data/specs/mixture_1009.json` names the 698 repos that the mixture uses. A repo updated since then converts to a
  different dataset.
- **RoboCOIN website assets.** The exclude list and the instruction texts can change. The registry already holds every
  decision we took from them, so this matters only if you regenerate the registry.
- **AgiBot blacklists.** Most entries come from the mirror's dirty-episode lists and from repeated episode indices, which
  are fixed. The rest are episodes that failed to decode, which depends on the machine and the decoder version.

## Step 1: download

Put everything under one root, `OXE_ROOT`. Use `hf download` from `huggingface_hub` and accept the terms of the gated
repos (AgiBot World Beta, part of RoboCOIN) on the Hugging Face website first.

Run every Python script of steps 1, 2 and 5 in the `b200` environment, for example
`uv run --no-default-groups --group b200 python scripts/data_prep/agibot/griffin_check.py ...`. The checks decode video
with the training loader, which needs the newer torchcodec of that group.

```bash
dl() { hf download "$1" --repo-type dataset --local-dir "$2" "${@:3}"; }

# Open X-Embodiment and DROID: one folder per repo id
for r in BrunoM42/fractal20220817_data_lerobot BrunoM42/bridge_orig_lerobot tailong-wu/bc_z_lerobot_v30 \
  tailong-wu/furniture_bench_dataset_lerobot_v30 lerobot/stanford_hydra_dataset lerobot/fmb \
  lerobot/austin_sailor_dataset lerobot/berkeley_autolab_ur5 lerobot/taco_play lerobot/nyu_franka_play_dataset \
  lerobot/jaco_play lerobot/stanford_kuka_multimodal_dataset lerobot/droid_1.0.1; do dl $r $OXE_ROOT/$r; done

# MimicGen core (26 HDF5 files)
dl amandlek/mimicgen_datasets $OXE_ROOT/mimicgen --include "core/*"

# RoboCasa-365, re-encoded in step 2
dl ember-lab-berkeley/robocasa365-pretrain-composite $RC_SRC/robocasa365/pretrain-composite
dl ember-lab-berkeley/robocasa365-pretrain-atomic $RC_SRC/robocasa365/pretrain-atomic

# AgiBot World, gripper tasks (the revision we used)
dl griffinlabs/AgiBot-World-Beta-no-torso-movement $OXE_ROOT/griffinlabs/AgiBot-World-Beta-no-torso-movement \
  --revision 84a1334cbf81d28a025453f38350d2388f4571b5

# AgiBot World, raw dexterous-hand tasks: task info, head video and proprioception, converted in step 2
INC=(--include "proprio_stats/*")
for t in 475 536 549 554 577 578 595 608 620 622 660 679 705 710 727 730 731 749 753; do
  INC+=(--include "task_info/task_$t.json" --include "observations/$t/*")
done
dl agibot-world/AgiBotWorld-Beta $AGIBOT_RAW "${INC[@]}"

# RoboCOIN (LeRobot v2.1) and the website's index files, converted in step 2
HF_TOKEN=<token> python -I scripts/data_prep/robocoin/download_robocoin.py --root $ROBOCOIN_RAW
bash scripts/data_prep/robocoin/fetch_pageassets.sh $ROBOCOIN_RAW/pageassets
```

The AgiBot World Beta archives are tar files: 1.37 TB of observations for the 19 tasks (every camera; only the head
video is used) and 265 GB of proprioception for all tasks. An observation archive holds `<episode>/videos/*.mp4` and a
proprioception archive `<task>/<episode>/proprio_stats.h5`, so extract each archive in the folder it was downloaded to:

```bash
for f in $AGIBOT_RAW/observations/*/*.tar $AGIBOT_RAW/proprio_stats/*.tar; do tar xf "$f" -C "$(dirname "$f")"; done
```

The episodes then lie at `observations/<task>/<episode>/videos/head_color.mp4` and
`proprio_stats/<task>/<episode>/proprio_stats.h5`.
`download_robocoin.py` spends one Hugging Face request per file and pauses at the rate limit (the organization is
800,000+ files). `--only <repo> ...` restricts it to some repos.

## Step 2: convert

**RoboCasa-365.** The release ships H.264 video with 200 frames between keyframes, so a random window decodes up to
200 frames. Re-encode it to AV1 with a keyframe every 2 frames (56 GB become 219 GB):

```bash
python scripts/reencode_lerobot_videos.py --src-root $RC_SRC --dst-root $OXE_ROOT/robocasa_lerobot_av1 \
  --datasets robocasa365/pretrain-composite robocasa365/pretrain-atomic \
  --cams observation.images.robot0_agentview_left observation.images.robot0_eye_in_hand \
  --gop 2 --crf 30 --preset 10 --jobs 3 --threads 4 --verify-psnr 4
```

**RoboCOIN** (`scripts/data_prep/robocoin/`). Each repo becomes its own LeRobot v3.0 dataset, and the conversion writes
the census `robocoin_manifest.json` that the registry is built from:

```bash
python scripts/data_prep/robocoin/convert_robocoin.py --src $ROBOCOIN_RAW/RoboCOIN --dst $OXE_ROOT/robocoin/v3 \
  --pageassets $ROBOCOIN_RAW/pageassets --out <log dir> --workers 24
python scripts/data_prep/robocoin/episode_tasks.py --root $OXE_ROOT/robocoin/v3 --out <log dir> --apply
```

- The videos are hard-linked, not copied, so the source and the destination must be on the same filesystem.
- The data files are rewritten to v3.0. Each episode is checked against its video frame counts and is skipped if they
  disagree.
- A task slug (for example `Galbot_G1_hang_clothes_2`, in 39 Galbot G1 repos) is replaced by the instruction sentence
  of the repo's `info.yaml` or of the RoboCOIN website.
- `episode_tasks.py` then sets each episode's task to the episode's own text from `episodes.jsonl` where it differs from
  the task table (186 repos, 28,242 episodes in our build). An episode keeps the task-table text when it has more than
  one text or its own text is a slug. Without `--apply` it only reports.
- The census records, per repo, the platform, end effector, cameras, columns and an action-vs-state probe of about 12
  episodes (does the recorded action equal the current state, the next state, or neither).

**AgiBot World** (`scripts/data_prep/agibot/`). Convert the 19 raw dexterous-hand tasks into LeRobot v3.0 in the layout
of the gripper tasks, then write the blacklists and the base-motion files:

```bash
G=$OXE_ROOT/griffinlabs/AgiBot-World-Beta-no-torso-movement/tasks
python scripts/data_prep/agibot/convert_dex.py --src $AGIBOT_RAW --dst $OXE_ROOT/agibot_dex_lerobot \
  --ref-schema $G/task_327/data/chunk-000/file-000.parquet
python scripts/data_prep/agibot/griffin_check.py --griffin $G --dex $OXE_ROOT/agibot_dex_lerobot/tasks \
  --out <report dir> --meta-out $OXE_ROOT/agibot_meta/griffin --workers 16
```

- `convert_dex.py` keeps the head camera only (the dexterous-hand wrist cameras are fisheye). The hand state and action
  are `[12]` (6 joints per hand). An episode is written only if it has task info, proprioception and a head video
  whose frame count equals the proprioception rows.
- `griffin_check.py` writes `blacklist/task_<id>.json` per gripper task: the mirror's dirty episodes, the episodes whose
  index appears more than once, and the episodes that fail a video check or a decode on the training loader's own path.
  It also writes `base_motion.json` (which base dimensions move in each task) and `odometry_alive.json` (episodes whose
  odometry does not follow the base command). It decodes video with the training loader.

**Registry (optional).** `data/specs/mixture_1009.json` is committed, so you can skip this. To regenerate it from your
census and AgiBot files, or to compare them with ours:

```bash
python scripts/build_mixture_specs.py --manifest <log dir>/robocoin_manifest.json --griffin-root $G \
  --dex-root $OXE_ROOT/agibot_dex_lerobot/tasks --b3 $OXE_ROOT/agibot_meta/griffin --check
```

`--check` prints the counts and writes nothing; `--out <file>` writes a registry.

## Step 3: relabeling

The relabeling is in the code and in the registry. Nothing in this step has to be run by hand.

**One action space.** `data/u80_space.py` maps every source into one 80-D space for actions and proprioception: arm A
in slots 0–9, hand A in 10–33, arm B in 34–43, hand B in 44–67 and the mobile base from 68. An arm action is
`[Δxyz, rot6d, gripper aperture]` in the robot base frame. The aperture is −1 for closed and +1 for open in every
source. At sample time, the arm actions of a window become relative to its first row (`action_frame: chunk`).

**Single-arm sources** (Open X-Embodiment, DROID, MimicGen). The actions use the audited transforms of [GAM](https://github.com/cvlab-kaist/Geometric-Action-Model)
(`data/action_space.py`) with fixes measured against each source's own proprioception. For example, the UR5 tool-frame
translation is rotated into the base frame and its rotation is masked. The proprioception is rebuilt from the raw
state columns, because several sources store joint angles, split quaternions or mixed gripper polarities under
end-effector labels. Dimensions that a dataset cannot support are masked.

**RoboCasa-365.** The raw 12-D action and 16-D state go through the conversion of [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) (`data/openwam_space.py`)
unchanged, base and torso included.

**Two-arm sources** (RoboCOIN, AgiBot World). One registry entry per repo or task (`data/specs/mixture_1009.json`,
generated by `scripts/build_mixture_specs.py`):

- The arm action is the **realized** next-pose change `(p[t+1] − p[t], log(R[t+1] R[t]ᵀ))`, not the recorded command.
  The last row of an episode is never a target.
- The gripper or hand action is the recorded command. Where the RoboCOIN census found that the recorded command is
  the current state, the action is the next state instead.
- Gripper polarity is open-high unless the repo is listed in `GRIP_POLARITY_OVERRIDES`.
- Cameras: primary = head, wrist = left wrist, aux = right wrist. `CAMERA_SWAP` repos have the two wrist keys
  exchanged and `CAMERA_MAP` repos an explicit mapping. Repos whose cameras change from one episode to the next are
  dropped.
- Dexterous hands are read by joint name.
- AgiBot: the base command goes in action 68 / 70, and the odometry speed and turn rate in state 77 / 79. Only the
  base dimensions that move in a task are live. In an episode whose odometry is dead, state 77 / 79 is 0.
- Step texts: RoboCOIN subtask annotations and AgiBot `action_config` segments are stored per row. Pretraining uses
  the episode text (`language_rows: episode`).

**Language.** No text encoder runs during training. Every instruction is encoded once with frozen [umT5-XXL](https://huggingface.co/google/umt5-xxl) (at most
128 tokens) by `scripts/precompute_lang_embeddings.py`.

## Step 4: filtering

**Datasets left out** (`header.dropped` and `header.quarantined` of the registry):

| Reason | Repos |
|---|---|
| Excluded by the RoboCOIN website | 50 |
| More values per row than feature names (Unitree G1 dex7) | 35 |
| Pose failed a plausibility check: arms swapped, another frame, another Euler convention | 21 |
| No end-effector pose | 2 |
| Cameras change from one episode to the next | 2 |
| Empty | 1 |

**Episodes left out:**

- AgiBot gripper tasks: the per-task blacklist. It is the union of the dirty episodes that the mirror lists, the
  episodes whose index appears more than once and the episodes that failed to decode.
- Episodes whose video ends before the data (`data/specs/video_audit_1010.json`, 12 episodes).
- Episodes whose camera keys do not follow their repo's mapping (`data/specs/camera_audit_1010.json`, 42 episodes,
  checked by hand).
- Episodes with a repeated index or a non-finite arm pose (`compute_oxe_action_stats.py` leaves them out of the cache
  and the statistics).
- RoboCOIN episodes annotated as abnormal from start to end. An abnormal stretch at the start of an episode is cut.

**Idle frames** (`scripts/data_prep/keep_ranges.py`, every source but DROID):

- A row moves if any of these holds:
  - an arm's end-effector speed is at least 2 cm/s or its rotation rate at least 5 deg/s;
  - the gripper aperture changes by at least 5 % of its range per second;
  - a hand joint changes by at least 5 % of its range per second;
  - for AgiBot, the base command is non-zero or the odometry moves at least 2 cm/s or 5 deg/s.

  Every rate is averaged over a centred window of about 0.5 s.
- A stretch of at least 1 s in which no row moves is cut, wherever it is in the episode.
- An episode that loses more than 70 % of its frames is dropped.
- AgiBot: the rows from the first to the last labelled step are kept. Outside that span, only the rows where the base
  moves are kept.

**DROID** uses the idle filter of [π0.5](https://arxiv.org/abs/2504.16054) instead, through the port of GAM's script (`scripts/compute_droid_nonidle_ranges.py`).
It also drops the episodes without an instruction or a success label.

## Step 5: statistics, keep ranges and language

```bash
OXE_ROOT=<data root> OXE_STATS=<new dir> LANG_CACHE_DIR=<dir> UMT5_DIR=<umT5-XXL encoder dir> \
  OPENWAM_CKPT=<OpenWAM-Alpha-Sim-RoboCasa365 dir> bash scripts/data_prep/build_pretrain_stats.sh all 0,1,2,3
```

`all` runs these steps in order; each can also run alone:

| Step | Writes | What it does |
|---|---|---|
| `droid_idle` | `$OXE_ROOT/_stats` | DROID non-idle ranges and blacklist |
| `pass1` | `$OXE_ROOT/_stats` | the canonical row caches and statistics over all rows |
| `keep` | `$OXE_STATS/keep` | the keep ranges of step 4, one file per spec; stops when an AgiBot blacklist is missing |
| `u80` | `$OXE_STATS/u80` | per-spec, group and chunk statistics over the kept rows only |
| `lang` | `$LANG_CACHE_DIR` | umT5-XXL states of every text (GPU) |
| `check` | `outputs/oxe_verify` | builds the loader of `mixture_u80` and checks real samples |

The released statistics came from these programs with these flags, but in several separate runs. The script as a
whole has not been run on the full mixture.

## Step 6: train

Set `OXE_ROOT`, `OXE_STATS` and `LANG_CACHE_DIR` to the directories above and follow "Pretraining" in the top-level
README.

## Files in this folder

| File | Content |
|---|---|
| `oxe_specs.py` | every spec, the dataset groups (`pretrain_1011`) and the weights |
| `specs/mixture_1009.json` | the RoboCOIN and AgiBot registry: per-repo spec, adapter and the reason for every repo left out |
| `specs/camera_audit_1010.json`, `specs/video_audit_1010.json` | episodes left out by hand review and by the video-length check |
| `specs/robotwin_*.json` | RoboTwin specs (fine-tuning only) |
| `u80_space.py`, `action_space.py`, `openwam_space.py` | the action and proprioception conversions |
| `lerobot_mixture.py` | the mixture loader |
| `lang_cache.py` | the language cache reader |
| `lerobot_robocasa.py`, `lerobot_droid.py` | single-dataset loaders |
| `waymo.py`, `nav.py`, `nav_splits/` | Waymo and RECON |

## References

| Work | Paper | Code or data |
|---|---|---|
| GAM, Geometric Action Model | [arXiv 2606.17046](https://arxiv.org/abs/2606.17046) | [cvlab-kaist/Geometric-Action-Model](https://github.com/cvlab-kaist/Geometric-Action-Model) |
| OpenWAM | [arXiv 2609.07398](https://arxiv.org/abs/2609.07398) | [OpenWAM-Official/OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) |
| π0.5 | [arXiv 2504.16054](https://arxiv.org/abs/2504.16054) | |
| AgiBot World Colosseo | [arXiv 2503.06669](https://arxiv.org/abs/2503.06669) | [agibot-world/AgiBotWorld-Beta](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta) |
| RoboCOIN | [arXiv 2511.17441](https://arxiv.org/abs/2511.17441) | [huggingface.co/RoboCOIN](https://huggingface.co/RoboCOIN) |
| RoboCasa365 | [arXiv 2603.04356](https://arxiv.org/abs/2603.04356) | [ember-lab-berkeley](https://huggingface.co/ember-lab-berkeley) |
| DROID | [arXiv 2403.12945](https://arxiv.org/abs/2403.12945) | [lerobot/droid_1.0.1](https://huggingface.co/datasets/lerobot/droid_1.0.1) |
| Open X-Embodiment | [arXiv 2310.08864](https://arxiv.org/abs/2310.08864) | |
| MimicGen | [arXiv 2310.17596](https://arxiv.org/abs/2310.17596) | [amandlek/mimicgen_datasets](https://huggingface.co/datasets/amandlek/mimicgen_datasets) |
