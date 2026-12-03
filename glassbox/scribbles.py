"""Generated non-digit images ("scribbles") used as outlier-exposure data.

Drawn on a 112x112 canvas with a thick pen, then prepared with mnist_prepare exactly
like a visitor's drawing in the browser. Blank canvases and specks the browser would
reject are never produced.
"""

import math
from typing import Literal

import torch

from glassbox.prepare import mnist_prepare

CANVAS = 112
MAX_BRIGHT = 0.45  # at most this fraction of the 28x28 pixels may be > 0.5

# kinds: (strokes, near-blank marks, filled blobs) probabilities
_STYLES = {
    "train": {"kinds": (0.75, 0.10, 0.15), "strokes": (1, 3), "width": (0.06, 0.08),
              "steps": (10, 30), "turn": 0.6},
    "test": {"kinds": (0.70, 0.10, 0.20), "strokes": (2, 5), "width": (0.07, 0.10),
             "steps": (15, 40), "turn": 1.1},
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


def _draw(g: torch.Generator, cfg: dict) -> torch.Tensor:
    r = torch.rand(1, generator=g).item()
    p_stroke, p_near, _ = cfg["kinds"]
    pts: list[tuple[float, float, float]] = []
    if r < p_stroke:
        for _ in range(_randint(g, *cfg["strokes"])):
            pts += _stroke_points(g, cfg)
    elif r < p_stroke + p_near:  # small marks; they pass the ink threshold and get centred
        for _ in range(_randint(g, 1, 3)):
            pts.append((_uniform(g, 5, 107), _uniform(g, 5, 107), _uniform(g, 2.0, 4.5)))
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
            if prepared is not None and (prepared > 0.5).float().mean() <= MAX_BRIGHT:
                out[i] = prepared
                break
    return out
