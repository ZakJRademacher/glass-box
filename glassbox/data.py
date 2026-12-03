"""Dataset loaders. Images are floats in 0..1, flattened to [N, 784], not normalised."""

from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import TensorDataset
from torchvision import datasets

from glassbox.constants import EXCLUDED_LETTERS, MEAN, SEED, STD
from glassbox.prepare import mnist_prepare

N_VAL = 5_000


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


def letter_keep_mask(labels: torch.Tensor) -> torch.Tensor:
    """EMNIST letters labels are 1..26 for a..z. False for letters that look like digits."""
    excluded = {ord(c.lower()) - ord("a") + 1 for c in EXCLUDED_LETTERS}
    return ~torch.isin(labels, torch.tensor(sorted(excluded), dtype=labels.dtype))


def fix_emnist_orientation(images: torch.Tensor) -> torch.Tensor:
    """EMNIST images are stored transposed; swap the last two dims."""
    return images.transpose(-1, -2).contiguous()


def load_letters(root: Path, split: Literal["train", "test"]) -> torch.Tensor:
    """EMNIST letters without the look-alike letters, upright, prepared like MNIST, [N,784] in 0..1."""
    ds = datasets.EMNIST(root, split="letters", train=(split == "train"), download=True)
    keep = letter_keep_mask(ds.targets)
    imgs = fix_emnist_orientation(ds.data[keep]).float().div(255)
    # EMNIST pads letters differently from MNIST, so prepare them like a drawing.
    prepared = [mnist_prepare(im) for im in imgs]
    return torch.stack([p for p in prepared if p is not None])


def load_fashion(root: Path) -> torch.Tensor:
    """Fashion-MNIST test split, [10000,784] in 0..1."""
    ds = datasets.FashionMNIST(root, train=False, download=True)
    return _to_float(ds.data)


def normalise(x: torch.Tensor) -> torch.Tensor:
    return (x - MEAN) / STD
