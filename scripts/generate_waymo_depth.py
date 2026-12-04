"""Depth Anything V2 pseudo-labels for the converted Waymo clips.

Runs DAv2 Metric-Outdoor (Large, apache-2.0, max_depth 80 m) on the
CONVERTED 512×512 clips — not on re-decoded originals — so the labels
align pixelwise with what the world model sees. The non-uniform resize to
512×512 distorts the metric scale, so AbsRel on these labels must not be
compared with published depth numbers.

Output per clip: ``{split}_depth/{clip_id}.pt`` fp16 ``[16, 256, 256]``
meters (~2.1 MB). Resumable: existing outputs are skipped.

Shard over 8 GPUs with a bash loop, one process per GPU:

    for i in $(seq 0 7); do
      uv run python scripts/generate_waymo_depth.py \
        --data-root $WAYMO_ROOT/shard00 --split training \
        --shard $i --num-shards 8 --gpu $i &
    done; wait

Smoke first: ``--smoke <clip_id.pt path>`` renders an RGB/depth
side-by-side PNG and exits.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
OUT_SIZE = 256


def load_model(model_id: str, device: torch.device):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    # The processor is loaded only to read its preprocessing constants; the
    # preprocessing itself runs on the GPU in clip_depth, because the per-frame
    # PIL resize leaves the GPU idle. For a square 512 input, keep_aspect_ratio
    # + ensure_multiple_of=14 is a plain 518×518 bicubic resize. torch and PIL
    # bicubic differ slightly, but every split uses this same pipeline.
    processor = AutoImageProcessor.from_pretrained(model_id)
    size = (int(processor.size["height"]), int(processor.size["width"]))
    mean = torch.tensor(processor.image_mean).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std).view(1, 3, 1, 1)
    model = AutoModelForDepthEstimation.from_pretrained(
        model_id, torch_dtype=torch.bfloat16
    )
    model.to(device).eval()
    pre = {"size": size, "mean": mean.to(device), "std": std.to(device)}
    return pre, model


@torch.no_grad()
def clip_depth(
    video: torch.Tensor, pre, model, device, frames_batch: int
) -> torch.Tensor:
    """uint8 [T, 3, H, W] → fp16 [T, OUT_SIZE, OUT_SIZE] meters.

    All preprocessing on the GPU (resize 512→518 bicubic, /255, normalize).
    """
    T = video.shape[0]
    outs = []
    for i in range(0, T, frames_batch):
        x = video[i : i + frames_batch].to(device, non_blocking=True).float()
        x = x / 255.0
        x = F.interpolate(x, size=pre["size"], mode="bicubic",
                          align_corners=False)
        x = (x - pre["mean"]) / pre["std"]
        pred = model(pixel_values=x.to(torch.bfloat16)).predicted_depth
        pred = F.interpolate(
            pred.unsqueeze(1).float(),
            size=(OUT_SIZE, OUT_SIZE),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        outs.append(pred.cpu())
    return torch.cat(outs).to(torch.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None, help="required unless --smoke")
    ap.add_argument("--split", choices=("training", "validation"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--frames-batch", type=int, default=8)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--smoke", default=None,
                    help="path to one clip .pt: render RGB/depth PNG and exit")
    args = ap.parse_args()

    torch.set_num_threads(4)  # residual CPU work must not oversubscribe
    device = torch.device(f"cuda:{args.gpu}")
    pre, model = load_model(args.model, device)

    if args.smoke:
        clip_path = Path(args.smoke)
        video = torch.load(clip_path, map_location="cpu", weights_only=True)
        depth = clip_depth(video, pre, model, device, args.frames_batch)
        print(f"[smoke] depth range {float(depth.min()):.2f}–"
              f"{float(depth.max()):.2f} m, shape {tuple(depth.shape)}")
        # PIL-only render (no matplotlib dependency).
        # Top row RGB, bottom row normalized inverse depth (near = bright).
        from PIL import Image

        ts = (0, 5, 10, 15)
        tile = 256
        canvas = Image.new("RGB", (tile * len(ts), tile * 2))
        inv = 1.0 / depth.float().clamp(min=0.1)
        inv = (inv - inv.min()) / (inv.max() - inv.min() + 1e-8)
        for k, t in enumerate(ts):
            rgb = Image.fromarray(
                video[t].permute(1, 2, 0).numpy()
            ).resize((tile, tile))
            d8 = (inv[t] * 255).byte().numpy()
            canvas.paste(rgb, (k * tile, 0))
            canvas.paste(Image.fromarray(d8, "L").convert("RGB"), (k * tile, tile))
        out_png = Path("outputs") / f"waymo_depth_smoke_{clip_path.stem}.png"
        out_png.parent.mkdir(exist_ok=True)
        canvas.save(out_png)
        print(f"[smoke] wrote {out_png}")
        return

    if not args.data_root or not args.split:
        raise SystemExit("--data-root and --split are required unless --smoke")
    root = Path(args.data_root)
    df = pd.read_csv(root / f"{args.split}_video_tensors" / "df_metadata.csv")
    clip_ids = sorted(int(c) for c in df["clip_id"])
    clip_ids = clip_ids[args.shard :: args.num_shards]
    out_dir = root / f"{args.split}_depth"
    out_dir.mkdir(exist_ok=True)

    done = skipped = 0
    for clip_id in clip_ids:
        out_path = out_dir / f"{clip_id}.pt"
        if out_path.exists():
            skipped += 1
            continue
        video = torch.load(
            root / f"{args.split}_video_tensors" / f"{clip_id}.pt",
            map_location="cpu",
            weights_only=True,
        )
        depth = clip_depth(video, pre, model, device, args.frames_batch)
        tmp = out_path.with_suffix(".tmp")
        torch.save(depth, tmp)
        tmp.rename(out_path)  # atomic-ish: no partial .pt on interrupt
        done += 1
        if done % 100 == 0:
            print(f"[shard {args.shard}] {done}/{len(clip_ids)} clips")
    print(f"[shard {args.shard}] DONE: {done} written, {skipped} existed")


if __name__ == "__main__":
    main()
