"""Dataset loaders. Images are floats in 0..1, flattened to [N, 784], not normalised.

The `load_drawn_*` loaders and `load_letters` return images prepared like a drawing on the
page (glassbox.prepare.as_drawing). Training and evaluation both use them, so every image
the network learns from or is measured on goes through the same path as a visitor's drawing.
"""

from pathlib import Path
from typing import Callable, Literal, TypeVar

import torch
from torch.utils.data import TensorDataset
from torchvision import datasets

from glassbox.constants import EXCLUDED_LETTERS, MEAN, SEED, STD
from glassbox.prepare import as_drawing_batch

N_VAL = 5_000
# Part of the prepared-data cache file names. The cache keys do not include the settings the
# cached images depend on, so bump this whenever mnist_prepare, as_drawing or UPSCALE, the
# validation split (N_VAL) or SEED change; otherwise stale caches are silently reused.
PREP_VERSION = 3

T = TypeVar("T")


def cached(path: Path, make: Callable[[], T]) -> T:
    """Load `path` if it exists, otherwise make it, save it there and return it."""
    path = Path(path)
    if path.exists():
        return torch.load(path)
    value = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(value, path)
    return value


def _to_float(images: torch.Tensor) -> torch.Tensor:
    """uint8 [N,28,28] to float [N,784] in 0..1."""
    return images.float().div(255).reshape(len(images), -1)


def load_digits(root: Path) -> tuple[TensorDataset, TensorDataset, TensorDataset]:
    """MNIST as (train 55k, val 5k, test 10k). The val split is a seeded shuffle of the 60k train set."""
    train = datasets.MNIST(root, train=True, download=True)
    test = datasets.MNIST(root, train=False, download=True)
    x, y = _to_float(train.data), train.targets.long()
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED))
    val_idx, train_idx = perm[:N_VAL], perm[N_VAL:]
    return (
        TensorDataset(x[train_idx], y[train_idx]),
        TensorDataset(x[val_idx], y[val_idx]),
        TensorDataset(_to_float(test.data), test.targets.long()),
    )


def draw_digit_set(ds: TensorDataset) -> tuple[TensorDataset, int]:
    """Prepare every image like a drawing. Returns the set and how many blank images were dropped."""
    x, y = ds.tensors
    prepared, keep = as_drawing_batch(x)
    return TensorDataset(prepared, y[keep]), int((~keep).sum())


def load_drawn_digits(root: Path) -> tuple[TensorDataset, TensorDataset, TensorDataset, dict[str, int]]:
    """load_digits, with every image prepared like a drawing (cached).

    Returns (train, val, test, dropped) where dropped counts blank images removed per split.
    """
    def make():
        out = {}
        for name, ds in zip(("train", "val", "test"), load_digits(root)):
            drawn, dropped = draw_digit_set(ds)
            out[name] = (*drawn.tensors, dropped)
        return out

    sets = cached(Path(root) / "cache" / f"digits_v{PREP_VERSION}.pt", make)
    train, val, test = (TensorDataset(sets[k][0], sets[k][1]) for k in ("train", "val", "test"))
    return train, val, test, {k: sets[k][2] for k in ("train", "val", "test")}


def letter_keep_mask(labels: torch.Tensor) -> torch.Tensor:
    """EMNIST letters labels are 1..26 for a..z. False for letters that look like digits."""
    excluded = {ord(c.lower()) - ord("a") + 1 for c in EXCLUDED_LETTERS}
    return ~torch.isin(labels, torch.tensor(sorted(excluded), dtype=labels.dtype))


def fix_emnist_orientation(images: torch.Tensor) -> torch.Tensor:
    """EMNIST images are stored transposed; swap the last two dims."""
    return images.transpose(-1, -2).contiguous()


def load_letters(root: Path, split: Literal["train", "test"]) -> torch.Tensor:
    """EMNIST letters without the look-alike letters, upright, prepared like a drawing (cached).

    [N,784] in 0..1. Blank images are dropped.
    """
    def make():
        ds = datasets.EMNIST(root, split="letters", train=(split == "train"), download=True)
        keep = letter_keep_mask(ds.targets)
        imgs = fix_emnist_orientation(ds.data[keep]).float().div(255)
        return as_drawing_batch(imgs)[0]

    return cached(Path(root) / "cache" / f"letters_{split}_v{PREP_VERSION}.pt", make)


def load_fashion(root: Path) -> torch.Tensor:
    """Fashion-MNIST test split, [10000,784] in 0..1."""
    ds = datasets.FashionMNIST(root, train=False, download=True)
    return _to_float(ds.data)


def load_drawn_fashion(root: Path) -> torch.Tensor:
    """Fashion-MNIST test split prepared like a drawing (cached). Only ever used to measure."""
    return cached(
        Path(root) / "cache" / f"fashion_test_v{PREP_VERSION}.pt",
        lambda: as_drawing_batch(load_fashion(root))[0],
    )


def normalise(x: torch.Tensor) -> torch.Tensor:
    return (x - MEAN) / STD
