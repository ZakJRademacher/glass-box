"""Train the network, keeping snapshots along the way, and export for the browser."""

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import TensorDataset

from glassbox.constants import LAMBDA, SEED
from glassbox.data import cached, load_drawn_digits, load_drawn_fashion, load_letters, normalise
from glassbox.losses import outlier_exposure_loss
from glassbox.model import GlassBoxNet
from glassbox.scribbles import GENERATOR_VERSION, make_scribbles
from glassbox.threshold import catch_rate, confidence, pick_threshold

BATCH = 128
LR = 1e-3
N_TRAIN_SCRIBBLES = 30_000
N_HELDOUT_SCRIBBLES = 2_000


@dataclass
class TrainingData:
    digits_train: TensorDataset
    digits_val: TensorDataset
    digits_test: TensorDataset
    letters_train: Tensor
    scribbles_train: Tensor
    scribbles_heldout: Tensor
    digits_dropped: dict[str, int] = field(default_factory=dict)  # blank after as_drawing


@dataclass
class Snapshot:
    step: int
    state: dict[str, Tensor]
    digit_accuracy: float
    threshold: float
    junk_caught: float


def snapshot_steps(total_steps: int, n: int = 15, first: int = 50) -> list[int]:
    """Step 0, then roughly evenly spaced on a log scale up to the last step."""
    first = min(first, total_steps)
    spaced = np.geomspace(first, total_steps, n - 1)
    steps = {0, total_steps} | {int(round(s)) for s in spaced}
    return sorted(steps)


@torch.no_grad()
def _probs(model: GlassBoxNet, pixels: Tensor) -> Tensor:
    return model.activations(normalise(pixels))["probs"]


def _snapshot(model: GlassBoxNet, step: int, data: TrainingData) -> Snapshot:
    x_val, _ = data.digits_val.tensors
    x_test, y_test = data.digits_test.tensors
    threshold = pick_threshold(confidence(_probs(model, x_val)))
    accuracy = float((_probs(model, x_test).argmax(1) == y_test).float().mean())
    junk = catch_rate(confidence(_probs(model, data.scribbles_heldout)), threshold)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return Snapshot(step, state, accuracy, threshold, junk)


def train(data: TrainingData, outlier_exposure: bool, epochs: int = 5) -> list[Snapshot]:
    """Train from a seeded start. Returns snapshots at step 0 and at log-spaced steps."""
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = GlassBoxNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    x, y = data.digits_train.tensors
    x = normalise(x)
    letters = normalise(data.letters_train)
    scribbles = normalise(data.scribbles_train)
    per_epoch = -(-len(x) // BATCH)
    total = per_epoch * epochs
    wanted = set(snapshot_steps(total))
    snapshots = [_snapshot(model, 0, data)]
    step = 0
    half = BATCH // 2
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=gen)
        for i in range(per_epoch):
            idx = order[i * BATCH:(i + 1) * BATCH]
            logits = model(x[idx])
            if outlier_exposure:
                li = torch.randint(len(letters), (half,), generator=gen)
                si = torch.randint(len(scribbles), (half,), generator=gen)
                out = model(torch.cat([letters[li], scribbles[si]]))
                loss = outlier_exposure_loss(logits, y[idx], out, LAMBDA)
            else:
                loss = torch.nn.functional.cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step in wanted:
                snapshots.append(_snapshot(model, step, data))
    return snapshots


def build_training_data(root: Path) -> TrainingData:
    """Digits and letters prepared like a drawing; scribbles are drawn and prepared already."""
    train_set, val_set, test_set, dropped = load_drawn_digits(root)
    cache = root / "cache"
    return TrainingData(
        digits_train=train_set,
        digits_val=val_set,
        digits_test=test_set,
        letters_train=load_letters(root, "train"),
        scribbles_train=cached(
            cache / f"scribbles_train_v{GENERATOR_VERSION}.pt",
            lambda: make_scribbles(N_TRAIN_SCRIBBLES, SEED, "train"),
        ),
        scribbles_heldout=cached(
            cache / f"scribbles_heldout_v{GENERATOR_VERSION}.pt",
            lambda: make_scribbles(N_HELDOUT_SCRIBBLES, SEED + 1, "test"),
        ),
        digits_dropped=dropped,
    )


def _report(name: str, snaps: list[Snapshot]) -> None:
    last = snaps[-1]
    print(
        f"{name}: digit accuracy {last.digit_accuracy:.4f}, "
        f"threshold {last.threshold:.4f}, junk caught {last.junk_caught:.4f}"
    )


def main() -> None:
    from glassbox.export import (
        write_fixtures,
        write_manifest,
        write_prepare_fixtures,
        write_snapshot,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("web/public/model"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    start = time.time()
    data = build_training_data(args.data)
    print(f"digits dropped as blank after as_drawing: {data.digits_dropped}")
    print(f"data ready in {time.time() - start:.0f} s")
    base = train(data, outlier_exposure=False, epochs=args.epochs)
    oe = train(data, outlier_exposure=True, epochs=args.epochs)
    _report("baseline", base)
    _report("outlier exposure", oe)

    models = args.data / "models"
    models.mkdir(parents=True, exist_ok=True)
    torch.save(base[-1].state, models / "baseline.pt")
    torch.save(oe[-1].state, models / "outlier_exposure.pt")

    write_manifest(oe, args.out)
    model = GlassBoxNet()
    model.load_state_dict(oe[-1].state)
    x_test, y_test = data.digits_test.tensors
    g = torch.Generator().manual_seed(SEED)
    d_idx = torch.randperm(len(x_test), generator=g)[:25]
    n_scrib, n_let = 9, 8
    # Every fixture is a prepared image, the same as what the page feeds the network.
    outliers = torch.cat([
        make_scribbles(n_scrib, SEED + 2, "test"),
        data.letters_train[:n_let],
        load_drawn_fashion(args.data)[:25 - n_scrib - n_let],
    ])
    pixels = torch.cat([x_test[d_idx], outliers])
    labels = torch.cat([y_test[d_idx], torch.full((25,), -1)])
    write_fixtures(model, pixels, labels, args.out)
    write_prepare_fixtures(Path("web/test/fixtures/prepare_fixtures.json"))
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
