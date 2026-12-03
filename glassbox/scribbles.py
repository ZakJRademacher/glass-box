"""Generated non-digit images ("scribbles") used as outlier-exposure data."""

from typing import Literal

import torch

SIZE = 28

# kind probabilities: stroke drawing, blank, near-blank (specks), filled blob
_STYLES = {
    "train": {"kinds": (0.70, 0.10, 0.10, 0.10), "strokes": (1, 4), "width": (1.0, 2.5), "steps": (15, 40)},
    "test": {"kinds": (0.60, 0.15, 0.10, 0.15), "strokes": (3, 8), "width": (2.0, 4.0), "steps": (25, 60)},
}

_YS, _XS = torch.meshgrid(torch.arange(SIZE).float(), torch.arange(SIZE).float(), indexing="ij")


def _uniform(g: torch.Generator, lo: float, hi: float) -> float:
    return lo + (hi - lo) * torch.rand(1, generator=g).item()


def _randint(g: torch.Generator, lo: int, hi: int) -> int:
    """Integer in [lo, hi] inclusive."""
    return int(torch.randint(lo, hi + 1, (1,), generator=g).item())


def _stamp(img: torch.Tensor, cx: float, cy: float, radius: float) -> None:
    """Draw a soft-edged disc, taking the max with what is already there."""
    d = ((_XS - cx) ** 2 + (_YS - cy) ** 2).sqrt()
    img.copy_(torch.maximum(img, (radius + 0.5 - d).clamp(0, 1)))


def _stroke(img: torch.Tensor, g: torch.Generator, cfg: dict) -> None:
    x, y = _uniform(g, 3, 24), _uniform(g, 3, 24)
    angle = _uniform(g, 0, 6.2832)
    width = _uniform(g, *cfg["width"])
    for _ in range(_randint(g, *cfg["steps"])):
        _stamp(img, x, y, width / 2)
        angle += _uniform(g, -0.7, 0.7)  # gentle turning gives curvy strokes
        x = min(max(x + 1.2 * torch.cos(torch.tensor(angle)).item(), 1), 26)
        y = min(max(y + 1.2 * torch.sin(torch.tensor(angle)).item(), 1), 26)


def _one(g: torch.Generator, cfg: dict) -> torch.Tensor:
    img = torch.zeros(SIZE, SIZE)
    r = torch.rand(1, generator=g).item()
    p_stroke, p_blank, p_near, _ = cfg["kinds"]
    if r < p_stroke:
        for _ in range(_randint(g, *cfg["strokes"])):
            _stroke(img, g, cfg)
    elif r < p_stroke + p_blank:
        pass
    elif r < p_stroke + p_blank + p_near:
        for _ in range(_randint(g, 1, 4)):
            _stamp(img, _uniform(g, 0, 27), _uniform(g, 0, 27), _uniform(g, 0.3, 0.8))
    else:
        for _ in range(_randint(g, 1, 3)):
            _stamp(img, _uniform(g, 6, 21), _uniform(g, 6, 21), _uniform(g, 3, 9))
    return img.clamp(0, 1)


def make_scribbles(n: int, seed: int, style: Literal["train", "test"]) -> torch.Tensor:
    """n scribbles as floats in 0..1, shape [n, 784]. Deterministic per (seed, style)."""
    cfg = _STYLES[style]
    g = torch.Generator().manual_seed(seed)
    if n == 0:
        return torch.zeros(0, SIZE * SIZE)
    return torch.stack([_one(g, cfg) for _ in range(n)]).reshape(n, SIZE * SIZE)
