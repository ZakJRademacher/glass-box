"""Generated non-digit images ("scribbles") used as outlier-exposure data.

Drawn on a 112x112 canvas with a thick pen, then prepared with mnist_prepare exactly
like a visitor's drawing in the browser. Blank canvases and specks the browser would
reject are never produced.
"""

import math
from typing import Literal

import torch
import torch.nn.functional as F

from glassbox.prepare import mnist_prepare

CANVAS = 112
GENERATOR_VERSION = 2  # bump when the generated images change; part of the cache file names

# kinds: (strokes, near-blank marks, filled blobs, textured shapes) probabilities
# max_bright: at most this fraction of the 28x28 pixels may be > 0.5
_STYLES = {
    "train": {"kinds": (0.55, 0.10, 0.10, 0.25), "max_bright": 0.75, "strokes": (1, 3),
              "width": (0.06, 0.08), "steps": (10, 30), "turn": 0.6},
    "test": {"kinds": (0.70, 0.10, 0.20, 0.0), "max_bright": 0.45, "strokes": (2, 5),
             "width": (0.07, 0.10), "steps": (15, 40), "turn": 1.1},
}

_YS, _XS = torch.meshgrid(torch.arange(CANVAS).float(), torch.arange(CANVAS).float(), indexing="ij")


def _uniform(g: torch.Generator, lo: float, hi: float) -> float:
    return lo + (hi - lo) * torch.rand(1, generator=g).item()


def _randint(g: torch.Generator, lo: int, hi: int) -> int:
    """Integer in [lo, hi] inclusive."""
    return int(torch.randint(lo, hi + 1, (1,), generator=g).item())


def _render(points: list[tuple[float, float, float]]) -> torch.Tensor:
    """Soft-edged discs (x, y, radius) unioned by max, on the 112x112 canvas."""
    p = torch.tensor(points)
    d = ((_XS[None] - p[:, 0, None, None]) ** 2 + (_YS[None] - p[:, 1, None, None]) ** 2).sqrt()
    return (p[:, 2, None, None] + 0.5 - d).clamp(0, 1).amax(0)


def _stroke_points(g: torch.Generator, cfg: dict) -> list[tuple[float, float, float]]:
    radius = _uniform(g, *cfg["width"]) * CANVAS / 2
    x, y = _uniform(g, 15, 97), _uniform(g, 15, 97)
    angle = _uniform(g, 0, 2 * math.pi)
    pts = []
    for _ in range(_randint(g, *cfg["steps"])):
        pts.append((x, y, radius))
        angle += _uniform(g, -cfg["turn"], cfg["turn"])
        x = min(max(x + 4 * math.cos(angle), 6), 105)
        y = min(max(y + 4 * math.sin(angle), 6), 105)
    return pts


def _shape_mask(g: torch.Generator) -> torch.Tensor:
    """Boolean mask of one filled shape: ellipse, rectangle, rotated rectangle or triangle."""
    kind = _randint(g, 0, 3)
    sx, sy = _uniform(g, 30, 90), _uniform(g, 30, 90)
    cx, cy = _uniform(g, 30, 82), _uniform(g, 30, 82)
    dx, dy = _XS - cx, _YS - cy
    if kind == 0:
        return (dx / (sx / 2)) ** 2 + (dy / (sy / 2)) ** 2 <= 1
    if kind == 1:
        return (dx.abs() <= sx / 2) & (dy.abs() <= sy / 2)
    if kind == 2:
        a = _uniform(g, 0, math.pi)
        u = dx * math.cos(a) + dy * math.sin(a)
        v = -dx * math.sin(a) + dy * math.cos(a)
        return (u.abs() <= sx / 2) & (v.abs() <= sy / 2)
    # triangle: apex above the centre, base below
    verts = [(0.0, -sy / 2), (-sx / 2, sy / 2), (sx / 2, sy / 2)]
    signs = []
    for (x1, y1), (x2, y2) in zip(verts, verts[1:] + verts[:1]):
        signs.append((x2 - x1) * (dy - y1) - (y2 - y1) * (dx - x1))
    return (torch.stack(signs) >= 0).all(0) | (torch.stack(signs) <= 0).all(0)


def _texture(g: torch.Generator) -> torch.Tensor:
    """A 112x112 field of values in 0..1: flat, stripes, checkerboard, smooth noise or gradient."""
    kind = _randint(g, 0, 4)
    if kind == 0:
        return torch.full((CANVAS, CANVAS), _uniform(g, 0.35, 1.0))
    if kind == 1:
        period, a = _uniform(g, 4, 12), _uniform(g, 0, math.pi)
        t = (_XS * math.cos(a) + _YS * math.sin(a)) / period
        return (t.floor() % 2 == 0).float()
    if kind == 2:
        cell = _uniform(g, 3, 8)
        return (((_XS / cell).floor() + (_YS / cell).floor()) % 2 == 0).float()
    if kind == 3:
        grid = torch.rand(1, 1, 7, 7, generator=g)
        return F.interpolate(grid, size=(CANVAS, CANVAS), mode="bilinear", align_corners=False)[0, 0]
    a = _uniform(g, 0, 2 * math.pi)
    lo, hi = _uniform(g, 0, 0.4), _uniform(g, 0.7, 1.0)
    t = _XS * math.cos(a) + _YS * math.sin(a)
    t = (t - t.min()) / (t.max() - t.min())
    return lo + (hi - lo) * t


def _textured(g: torch.Generator) -> torch.Tensor:
    """1 to 3 filled, textured shapes (optionally outlined) combined by max."""
    img = torch.zeros(CANVAS, CANVAS)
    for _ in range(_randint(g, 1, 3)):
        mask = _shape_mask(g)
        tex = _texture(g)
        shape = torch.where(mask, tex, torch.zeros(()))
        if torch.rand(1, generator=g).item() < 0.5:
            w = _randint(g, 2, 4)
            inner = 1 - F.max_pool2d((~mask).float()[None, None], 2 * w + 1, 1, w)[0, 0]
            shape = torch.where(mask & (inner == 0), torch.ones(()), shape)
        img = torch.maximum(img, shape)
    return img


def _draw(g: torch.Generator, cfg: dict) -> torch.Tensor:
    r = torch.rand(1, generator=g).item()
    p_stroke, p_near, _, p_texture = cfg["kinds"]
    pts: list[tuple[float, float, float]] = []
    if r < p_stroke:
        for _ in range(_randint(g, *cfg["strokes"])):
            pts += _stroke_points(g, cfg)
    elif r < p_stroke + p_near:  # small marks; they pass the ink threshold and get centred
        for _ in range(_randint(g, 1, 3)):
            pts.append((_uniform(g, 5, 107), _uniform(g, 5, 107), _uniform(g, 2.0, 4.5)))
    elif r >= 1 - p_texture:
        return _textured(g)
    else:  # filled blobs
        for _ in range(_randint(g, 1, 3)):
            pts.append((_uniform(g, 25, 87), _uniform(g, 25, 87), _uniform(g, 8, 28)))
    return _render(pts)


def make_scribbles(n: int, seed: int, style: Literal["train", "test"]) -> torch.Tensor:
    """n prepared scribbles as floats in 0..1, shape [n, 784]. Deterministic per (seed, style)."""
    cfg = _STYLES[style]
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros(n, 784)
    for i in range(n):
        while True:  # redraw anything the browser would reject, or that is mostly solid
            prepared = mnist_prepare(_draw(g, cfg))
            if prepared is not None and (prepared > 0.5).float().mean() <= cfg["max_bright"]:
                out[i] = prepared
                break
    return out
