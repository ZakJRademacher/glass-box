"""Turn a drawing into a 28x28 MNIST-style input. The browser mirrors this exactly."""

import torch
import torch.nn.functional as F

INK = 0.1  # pixels above this count as ink
MIN_INK_AT_280 = 30  # fewer ink pixels than this (scaled to canvas size) means "blank"
SIDE = 20
CANVAS = 28
CENTRE = 13.5


def mnist_prepare(img: torch.Tensor) -> torch.Tensor | None:
    """img: [H, W] floats in 0..1. Returns [784] in 0..1 (not normalised), or None if blank.

    1. Ink = pixels > 0.1. If the ink count is below max(1, 30*H*W/(280*280)), return None.
    2. Crop to the ink bounding box.
    3. Area-average resize so the longer side is 20 px; the shorter side is
       max(1, round(short*20/long)) (aspect kept).
    4. Paste into a 28x28 zero canvas at offset ((28-h)//2, (28-w)//2).
    5. Compute the centre of mass (intensity weighted). Shift the whole canvas by
       round(13.5 - com) pixels in each axis, with the shift clamped so no ink leaves
       the canvas.
    6. Flatten.
    """
    h, w = img.shape
    ink = img > INK
    if int(ink.sum()) < max(1.0, MIN_INK_AT_280 * h * w / (280 * 280)):
        return None
    rows = torch.nonzero(ink.any(1))
    cols = torch.nonzero(ink.any(0))
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    crop = img[r0:r1, c0:c1]
    ch, cw = crop.shape
    if ch >= cw:
        nh, nw = SIDE, max(1, round(cw * SIDE / ch))
    else:
        nh, nw = max(1, round(ch * SIDE / cw)), SIDE
    small = F.interpolate(crop[None, None], size=(nh, nw), mode="area")[0, 0]
    canvas = torch.zeros(CANVAS, CANVAS)
    top, left = (CANVAS - nh) // 2, (CANVAS - nw) // 2
    canvas[top:top + nh, left:left + nw] = small
    total = canvas.sum()
    idx = torch.arange(CANVAS, dtype=canvas.dtype)
    com_r = float((canvas.sum(1) * idx).sum() / total)
    com_c = float((canvas.sum(0) * idx).sum() / total)
    ys = torch.nonzero(canvas.sum(1) > 0)
    xs = torch.nonzero(canvas.sum(0) > 0)
    dr = max(-int(ys[0]), min(CANVAS - 1 - int(ys[-1]), round(CENTRE - com_r)))
    dc = max(-int(xs[0]), min(CANVAS - 1 - int(xs[-1]), round(CENTRE - com_c)))
    canvas = torch.roll(canvas, shifts=(dr, dc), dims=(0, 1))
    return canvas.clamp(0, 1).reshape(-1)


UPSCALE = 10  # a 28x28 image becomes 280x280, the size of the page's drawing pad


def as_drawing(img28: torch.Tensor, mode: str = "bilinear") -> torch.Tensor | None:
    """Treat a 28x28 image as if it had been drawn on the page: upscale x10, then mnist_prepare.

    img28: [28, 28] (or [784]) floats in 0..1. Returns [784] in 0..1, or None if blank.
    Every image the network trains on or is measured on goes through this path, so the
    network never sees a difference between "prepared" and "not prepared" images.
    """
    x = img28.reshape(1, 1, CANVAS, CANVAS).float()
    if mode == "nearest":
        big = F.interpolate(x, scale_factor=UPSCALE, mode="nearest")
    else:
        big = F.interpolate(x, scale_factor=UPSCALE, mode=mode, align_corners=False)
    return mnist_prepare(big[0, 0].clamp(0, 1))


def as_drawing_batch(images: torch.Tensor, mode: str = "bilinear") -> tuple[torch.Tensor, torch.Tensor]:
    """as_drawing for each row of [N, 784] (or [N, 28, 28]).

    Returns (prepared [M, 784], keep [N] bool); rows where as_drawing returned None are dropped.
    """
    out, keep = [], []
    for im in images:
        p = as_drawing(im, mode)
        keep.append(p is not None)
        if p is not None:
            out.append(p)
    prepared = torch.stack(out) if out else torch.zeros(0, CANVAS * CANVAS)
    return prepared, torch.tensor(keep, dtype=torch.bool)
