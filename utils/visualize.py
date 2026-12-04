"""Batch visualization: render what a training run actually consumes.

PIL-only (no matplotlib). One row per (clip, camera), one column per sampled
frame. Optional overlays for batches with ``square_center`` /
``circle_center`` labels in the stored ``(x, y)`` convention. An optional
context/target divider is drawn after frame ``n_context − 1``.

Used by the Trainer's ``save_batch_visual`` startup hook (a PNG per run dir)
and by its PCA latent panels during validation.
"""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

_PAD = 4          # px between tiles
_HEADER = 22      # px label strip above each row


def _font(size: int = 14):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older PIL: no size kwarg
        return ImageFont.load_default()


def _to_uint8_hwc(frame: torch.Tensor) -> torch.Tensor:
    """[3, H, W] uint8/float → HWC uint8."""
    f = frame.detach().cpu()
    if f.dtype != torch.uint8:
        f = f.float().clamp(0, 255)
        if f.max() <= 1.5:  # normalized floats
            f = f * 255.0
        f = f.round().to(torch.uint8)
    return f.permute(1, 2, 0).contiguous()


def _grid_hw(grid: int | tuple[int, int]) -> tuple[int, int]:
    """A token grid as ``(rows, cols)``: an int side (square) or the pair."""
    if isinstance(grid, (tuple, list)):
        return int(grid[0]), int(grid[1])
    return int(grid), int(grid)


def _pick_frames(T: int, max_frames: int) -> list[int]:
    if T <= max_frames:
        return list(range(T))
    idx = torch.linspace(0, T - 1, max_frames).round().long().tolist()
    # De-duplicate while keeping order (linspace can repeat at small T).
    seen: set[int] = set()
    return [i for i in idx if not (i in seen or seen.add(i))]


def _draw_cross(draw: ImageDraw.ImageDraw, x: float, y: float, color, r: int = 6):
    draw.line([(x - r, y), (x + r, y)], fill=color, width=2)
    draw.line([(x, y - r), (x, y + r)], fill=color, width=2)


def render_video_batch(
    video: dict[str, torch.Tensor],
    square_center: torch.Tensor | None = None,
    circle_center: torch.Tensor | None = None,
    row_labels: list[str] | None = None,
    max_clips: int = 4,
    max_frames: int = 10,
    n_context: int | None = None,
) -> Image.Image:
    """Compose the batch grid. ``video``: {cam: [B, T, 3, H, W]}."""
    cams = list(video.keys())
    B, T = video[cams[0]].shape[:2]
    n_clips = min(B, max_clips)
    frames = _pick_frames(T, max_frames)
    H, W = video[cams[0]].shape[-2:]

    n_rows = n_clips * len(cams)
    n_cols = len(frames)
    canvas = Image.new(
        "RGB",
        (n_cols * (W + _PAD) + _PAD, n_rows * (H + _PAD + _HEADER) + _PAD),
        (24, 24, 24),
    )
    draw = ImageDraw.Draw(canvas)
    font = _font(14)

    for row in range(n_rows):
        b, ci = divmod(row, len(cams))
        cam = cams[ci]
        y0 = _PAD + row * (H + _PAD + _HEADER)
        label = row_labels[b] if row_labels and ci == 0 else ""
        head = f"clip {b}" + (f" [{label}]" if label else "")
        if len(cams) > 1:
            head += f"  cam={cam}"
        draw.text((_PAD, y0 + 2), head, fill=(230, 230, 230), font=font)
        if square_center is not None and ci == 0:
            draw.text(
                (_PAD + 260, y0 + 2),
                "+ square_center (red)   + circle_center (cyan)",
                fill=(160, 160, 160),
                font=font,
            )
        for col, t in enumerate(frames):
            x0 = _PAD + col * (W + _PAD)
            y1 = y0 + _HEADER
            tile = Image.fromarray(_to_uint8_hwc(video[cam][b, t]).numpy())
            canvas.paste(tile, (x0, y1))
            tdraw = ImageDraw.Draw(canvas)
            tag = f"t={t}"
            if n_context is not None:
                tag += " ctx" if t < n_context else " tgt"
            tdraw.text((x0 + 3, y1 + 2), tag, fill=(255, 255, 0), font=font)
            if ci == 0 and square_center is not None:
                sx, sy = (float(v) for v in square_center[b, t])
                _draw_cross(tdraw, x0 + sx, y1 + sy, (255, 64, 64))
            if ci == 0 and circle_center is not None:
                cx, cy = (float(v) for v in circle_center[b, t])
                _draw_cross(tdraw, x0 + cx, y1 + cy, (64, 220, 255))
                tdraw.ellipse(
                    [x0 + cx - 12, y1 + cy - 12, x0 + cx + 12, y1 + cy + 12],
                    outline=(64, 220, 255),
                    width=2,
                )
            # Context/target divider: a green line after the last ctx frame.
            if (
                n_context is not None
                and col + 1 < n_cols
                and frames[col] < n_context <= frames[col + 1]
            ):
                xd = x0 + W + _PAD // 2
                tdraw.line([(xd, y1), (xd, y1 + H)], fill=(0, 255, 0), width=2)
    return canvas


def pca_rgb_frames(
    fit_tokens: torch.Tensor,
    frames_tokens: torch.Tensor,
    patches_per_side: int | tuple[int, int],
    patch_size: int = 16,
    robust: bool = False,
) -> torch.Tensor:
    """PCA latent panels (the mapping follows FlowWM's ``utils/utils_visualisation.py``).

    PCA(3) is fit on ``fit_tokens`` (the Trainer passes the FIRST frame's
    tokens) and applied to every frame; values map through
    ``sigmoid(0.8·x)`` to RGB and upsample per patch. No background mask.
    Returns uint8 ``[T, 3, H·P, W·P]``.

    ``robust=True`` rescales each component to its own 2nd–98th percentile
    over the clip before the sigmoid. DINO tokens have a large projection
    spread that otherwise saturates the sigmoid into flat blocks. OFF by
    default.

    fit_tokens: ``[N, D]``; frames_tokens: ``[T, N, D]`` (raw token space).
    ``patches_per_side``: an int side or ``(rows, cols)``.
    """
    T, N, D = frames_tokens.shape
    H, W = _grid_hw(patches_per_side)
    fit = fit_tokens.detach().float().cpu()
    mu = fit.mean(dim=0, keepdim=True)
    # Top-3 right singular vectors of the centered fit tokens = PCA components.
    _, _, vh = torch.linalg.svd(fit - mu, full_matrices=False)
    comps = vh[:3]  # [3, D]
    flat = frames_tokens.detach().float().cpu().reshape(T * N, D)
    proj = (flat - mu) @ comps.T  # [T·N, 3]
    grid = proj.reshape(T, H, W, 3).permute(0, 3, 1, 2)  # [T, 3, H, W]
    if robust:
        # Per-component 2/98 percentiles over the whole clip, mapped to
        # sigmoid's roughly-linear band [-2.5, 2.5]; one basis and one
        # scaling for all frames, so a frame stays comparable to its
        # neighbours within the row.
        flat_c = grid.permute(1, 0, 2, 3).reshape(3, -1)
        lo = torch.quantile(flat_c, 0.02, dim=1).view(1, 3, 1, 1)
        hi = torch.quantile(flat_c, 0.98, dim=1).view(1, 3, 1, 1)
        grid = (grid - lo) / (hi - lo).clamp_min(1e-6) * 5.0 - 2.5
        rgb = torch.sigmoid(grid)
    else:
        rgb = torch.sigmoid(0.8 * grid)
    rgb = rgb.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
    return (rgb * 255).clamp(0, 255).to(torch.uint8)


def render_val_panels(
    video: torch.Tensor,
    z_clean: torch.Tensor,
    z_pred: torch.Tensor,
    patches_per_side: int | tuple[int, int],
    patch_size: int = 16,
    square_center: torch.Tensor | None = None,
    circle_center: torch.Tensor | None = None,
    pred_square_xy: torch.Tensor | None = None,
    pred_circle_xy: torch.Tensor | None = None,
    n_context: int = 1,
    max_frames: int = 10,
    step: int | None = None,
) -> Image.Image:
    """During-run val visualization for ONE clip.

    Rows (frames as columns, ctx/tgt tags per tile):
      1. video + GT center crosses (red square / cyan circle);
      2. PCA of z_clean (GT latents; basis fit on frame 0's clean tokens);
      3. PCA of z_pred (sampled latents, SAME basis — drift/blur reads
         directly against row 2);
      4. (when head decodes are given) dark panel: predicted argmax centers
         as bright 5×5 dots (red square / blue circle) with GT
         as white crosses.

    video ``[T, 3, H, W]`` uint8; z_* ``[T, N, D]`` raw token space;
    centers/decodes ``[T, 2]`` (x, y).
    """
    T = video.shape[0]
    frames = _pick_frames(T, max_frames)
    Hpx, Wpx = video.shape[-2:]

    pca_clean = pca_rgb_frames(z_clean[0], z_clean, patches_per_side, patch_size)
    pca_pred = pca_rgb_frames(z_clean[0], z_pred, patches_per_side, patch_size)

    rows: list[tuple[str, torch.Tensor]] = [
        ("video + GT centers", video),
        ("PCA z_clean (basis: frame 0)", pca_clean),
        ("PCA z_pred (same basis)", pca_pred),
    ]
    has_decode = pred_square_xy is not None and pred_circle_xy is not None
    if has_decode:
        dark = torch.full((T, 3, Hpx, Wpx), 20, dtype=torch.uint8)
        rows.append(("pred centers (dots) vs GT (white cross)", dark))

    n_cols = len(frames)
    canvas = Image.new(
        "RGB",
        (n_cols * (Wpx + _PAD) + _PAD, len(rows) * (Hpx + _PAD + _HEADER) + _PAD),
        (24, 24, 24),
    )
    draw = ImageDraw.Draw(canvas)
    font = _font(14)

    for ri, (label, tensor) in enumerate(rows):
        y0 = _PAD + ri * (Hpx + _PAD + _HEADER)
        head = label + (f"   step={step}" if step is not None and ri == 0 else "")
        draw.text((_PAD, y0 + 2), head, fill=(230, 230, 230), font=font)
        for col, t in enumerate(frames):
            x0 = _PAD + col * (Wpx + _PAD)
            y1 = y0 + _HEADER
            canvas.paste(Image.fromarray(_to_uint8_hwc(tensor[t]).numpy()), (x0, y1))
            tdraw = ImageDraw.Draw(canvas)
            tag = f"t={t} " + ("ctx" if t < n_context else "tgt")
            tdraw.text((x0 + 3, y1 + 2), tag, fill=(255, 255, 0), font=font)
            if ri == 0 and square_center is not None:
                sx, sy = (float(v) for v in square_center[t])
                _draw_cross(tdraw, x0 + sx, y1 + sy, (255, 64, 64))
            if ri == 0 and circle_center is not None:
                cx, cy = (float(v) for v in circle_center[t])
                _draw_cross(tdraw, x0 + cx, y1 + cy, (64, 220, 255))
            if has_decode and ri == len(rows) - 1:
                px, py = (float(v) for v in pred_square_xy[t])
                tdraw.ellipse([x0 + px - 3, y1 + py - 3, x0 + px + 3, y1 + py + 3],
                              fill=(255, 64, 64))
                px, py = (float(v) for v in pred_circle_xy[t])
                tdraw.ellipse([x0 + px - 3, y1 + py - 3, x0 + px + 3, y1 + py + 3],
                              fill=(64, 96, 255))
                if square_center is not None:
                    sx, sy = (float(v) for v in square_center[t])
                    _draw_cross(tdraw, x0 + sx, y1 + sy, (255, 255, 255), r=5)
                if circle_center is not None:
                    cx, cy = (float(v) for v in circle_center[t])
                    _draw_cross(tdraw, x0 + cx, y1 + cy, (255, 255, 255), r=5)
    return canvas


def save_batch_visual(
    batch: dict,
    out_path: str | Path,
    max_clips: int = 4,
    max_frames: int = 10,
    n_context: int | None = None,
) -> Path | None:
    """Render a loader batch dict to ``out_path``; None if it has no video."""
    video = batch.get("video")
    if not isinstance(video, dict) or not video:
        return None
    labels = None
    if "ic_id" in batch and "traj_id" in batch:
        labels = [f"{i}_{t}" for i, t in zip(batch["ic_id"], batch["traj_id"])]
    img = render_video_batch(
        video,
        square_center=batch.get("square_center"),
        circle_center=batch.get("circle_center"),
        row_labels=labels,
        max_clips=max_clips,
        max_frames=max_frames,
        n_context=n_context,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


# --------------------------------------------------------------------------- #
# PCA component-group panels (multi-camera identity models)                    #
# --------------------------------------------------------------------------- #


def pca_basis(tokens: torch.Tensor, n_comp: int = 9) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PCA basis on pooled tokens ``[M, D]`` → ``(mu [1, D], comps [n, D], evr [n])``.

    Pooled over every frame and camera of the clip, unlike the val panel's
    frame-0-only fit: one basis for the whole clip, so a component means the
    same thing in every tile.
    """
    x = tokens.detach().float().cpu()
    mu = x.mean(dim=0, keepdim=True)
    _, s, vh = torch.linalg.svd(x - mu, full_matrices=False)
    n = min(int(n_comp), vh.shape[0])
    var = s.pow(2)
    return mu, vh[:n], (var[:n] / var.sum().clamp_min(1e-12))


def position_mean(z: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Per-(camera, grid-slot) mean token of a val batch → ``(pos_mean [C·N, D], frac)``.

    ``z`` is ``[B, T, C·N, D]`` (the val pass's clean latents). The mean is
    taken over clips × frames, so it is the DC component of each lattice slot:
    the RoPE / positional manifold an e2e encoder entangles with content —
    plus, for a batch that does not span many episodes, that episode's static
    scene. ``frac`` is its share of total token variance over this one batch.

    ``E‖z − mu‖² = E‖z‖² − ‖mu‖²`` holds because ``mu`` (the mean of
    ``pos_mean`` over slots) IS the global mean token — so the variance needs
    no ``[B·T, C·N, D]`` residual. That identity cancels, and a ViT's DC token
    norm can dwarf the per-token spread, so the two scalars accumulate in
    fp64; the returned ``pos_mean`` stays fp32.
    """
    x = z.detach().reshape(-1, z.shape[-2], z.shape[-1])            # [B·T, C·N, D]
    pos_mean = x.mean(dim=0, dtype=torch.float32)                   # [C·N, D]
    pm64 = pos_mean.double()
    mu = pm64.mean(dim=0, keepdim=True)                             # [1, D]
    total_var = (
        torch.linalg.vector_norm(x, dim=-1, dtype=torch.float64).pow(2).mean()
        - mu.pow(2).sum()
    )
    pos_var = (pm64 - mu).pow(2).sum(1).mean()
    return pos_mean, float(pos_var / total_var.clamp_min(1e-12))


def pca_group_rgb(
    frames_tokens: torch.Tensor,
    mu: torch.Tensor,
    comps3: torch.Tensor,
    grid: int | tuple[int, int],
    patch_px: int,
    lo: torch.Tensor | None = None,
    hi: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project ``[T, N, D]`` tokens (one camera, ``grid`` an int side or ``(rows, cols)``) on 3 components → RGB.

    Robust per-component scaling: the 2nd–98th percentile over the clip maps to
    sigmoid's linear band. ``lo``/``hi`` may be supplied (the z_clean scaling,
    reused for z_pred so both rows share one color scale). Returns
    ``(uint8 [T, 3, rows·patch_px, cols·patch_px], lo, hi)``.
    """
    T, N, D = frames_tokens.shape
    gh, gw = _grid_hw(grid)
    flat = frames_tokens.detach().float().cpu().reshape(T * N, D)
    proj = (flat - mu) @ comps3.T                                   # [T·N, 3]
    g = proj.reshape(T, gh, gw, 3).permute(0, 3, 1, 2)              # [T, 3, gh, gw]
    if lo is None or hi is None:
        flat_c = g.permute(1, 0, 2, 3).reshape(3, -1)
        lo = torch.quantile(flat_c, 0.02, dim=1).view(1, 3, 1, 1)
        hi = torch.quantile(flat_c, 0.98, dim=1).view(1, 3, 1, 1)
    g = (g - lo) / (hi - lo).clamp_min(1e-6) * 5.0 - 2.5
    rgb = torch.sigmoid(g)
    rgb = rgb.repeat_interleave(patch_px, dim=2).repeat_interleave(patch_px, dim=3)
    return (rgb * 255).clamp(0, 255).to(torch.uint8), lo, hi


def render_pca_group_panels(
    videos: dict[str, torch.Tensor],
    z_clean: torch.Tensor,
    z_pred: torch.Tensor,
    cameras: list[str],
    grid: int | tuple[int, int],
    patch_px: int,
    groups: tuple[tuple[int, int], ...] = ((0, 3), (3, 6), (6, 9)),
    n_context: int = 1,
    max_frames: int = 10,
    tile_px: int = 112,
    step: int | None = None,
    basis_label: str = "z_clean",
    title: str | None = None,
) -> Image.Image:
    """Per-camera PCA component-group panels for ONE clip.

    Basis: PCA(9) fit on the pooled z_clean tokens of every frame × camera.
    Rows per camera: the GT video frames, then for each component group
    (PC 1-3 / 4-6 / 7-9 by default) the z_clean (GT latent) projection and
    the z_pred (generated latent, SAME basis and SAME color scale) projection.
    Header carries the explained-variance ratio per component. Tiles are
    resized so their longer side is ``tile_px``, keeping the grid's aspect, so a
    2-camera panel stays a ~2 MB PNG.

    videos: ``{cam: [T, 3, H, W]}``; z_*: ``[T, C·N, D]`` camera-major
    (the encoder's concatenation order), ``grid`` an int side or ``(rows, cols)``,
    N = rows·cols.

    ``basis_label`` names what the basis was fit on in the header — the
    position-removed panel passes the SAME z_clean / z_pred minus
    ``position_mean(...)`` and says so there. ``title`` (the Trainer's
    "clip k of B src=... ep=...") goes in the header after ``step=``; None
    omits it.
    """
    T = z_clean.shape[0]
    C = len(cameras)
    gh, gw = _grid_hw(grid)
    N = gh * gw
    tile_h, tile_w = round(tile_px * gh / max(gh, gw)), round(tile_px * gw / max(gh, gw))
    if z_clean.shape[1] != C * N:
        raise ValueError(f"z_clean has {z_clean.shape[1]} tokens/frame, expected {C}×{N}")
    frames = _pick_frames(T, max_frames)
    n_comp = max(b for _, b in groups)
    mu, comps, evr = pca_basis(z_clean.reshape(T * C * N, -1), n_comp)

    rows: list[tuple[str, torch.Tensor]] = []
    for ci, cam in enumerate(cameras):
        vid = videos[cam]
        vid_t = torch.stack([_to_uint8_hwc(vid[t]).permute(2, 0, 1) for t in range(vid.shape[0])])
        vid_t = torch.nn.functional.interpolate(vid_t.float(), size=(tile_h, tile_w), mode="bilinear",
                                                antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8)
        rows.append((f"[{cam}] video", vid_t))
        zc = z_clean[:, ci * N:(ci + 1) * N]
        zp = z_pred[:, ci * N:(ci + 1) * N]
        for a, b in groups:
            rgb_c, lo, hi = pca_group_rgb(zc, mu, comps[a:b], grid, patch_px)
            rgb_p, _, _ = pca_group_rgb(zp, mu, comps[a:b], grid, patch_px, lo, hi)
            for name, rgb in ((f"PC{a + 1}-{b} z_clean", rgb_c), (f"PC{a + 1}-{b} z_pred", rgb_p)):
                if rgb.shape[-2:] != (tile_h, tile_w):
                    rgb = torch.nn.functional.interpolate(rgb.float(), size=(tile_h, tile_w),
                                                          mode="nearest").to(torch.uint8)
                rows.append((f"[{cam}] {name}", rgb))

    n_cols = len(frames)
    header = (f"PCA({n_comp}) on pooled {basis_label}, evr "
              + " ".join(f"{v * 100:.1f}" for v in evr.tolist()) + " %")
    if title:
        header = f"{title}   " + header
    if step is not None:
        header = f"step={step}   " + header
    font = _font(13)
    # The header is a long line on the position-removed panel: widen the canvas
    # rather than clip it (a no-op on the panels that fit).
    width = max(n_cols * (tile_w + _PAD) + _PAD, int(font.getlength(header)) + 2 * _PAD)
    canvas = Image.new(
        "RGB",
        (width, len(rows) * (tile_h + _PAD + _HEADER) + _PAD + _HEADER),
        (24, 24, 24),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((_PAD, 2), header, fill=(230, 230, 230), font=font)
    for ri, (label, tensor) in enumerate(rows):
        y0 = _HEADER + _PAD + ri * (tile_h + _PAD + _HEADER)
        draw.text((_PAD, y0 + 2), label, fill=(230, 230, 230), font=font)
        for col, t in enumerate(frames):
            x0 = _PAD + col * (tile_w + _PAD)
            y1 = y0 + _HEADER
            canvas.paste(Image.fromarray(_to_uint8_hwc(tensor[t]).numpy()), (x0, y1))
            tag = f"t={t} " + ("ctx" if t < n_context else "tgt")
            draw.text((x0 + 3, y1 + 2), tag, fill=(255, 255, 0), font=font)
    return canvas
