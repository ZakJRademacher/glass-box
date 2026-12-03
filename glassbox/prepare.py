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
