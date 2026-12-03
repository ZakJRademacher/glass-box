import torch
from torch.utils.data import TensorDataset

from glassbox.train import TrainingData, snapshot_steps, train


def test_snapshot_steps():
    assert snapshot_steps(3200, n=8, first=50) == [0, 50, 100, 200, 400, 800, 1600, 3200]


def test_snapshot_steps_short_run():
    steps = snapshot_steps(4)
    assert steps[0] == 0 and steps[-1] == 4 and steps == sorted(set(steps))


def _digits(n):
    return TensorDataset(torch.rand(n, 784), torch.randint(0, 10, (n,)))


def test_train_tiny():
    data = TrainingData(
        digits_train=_digits(512),
        digits_val=_digits(64),
        digits_test=_digits(64),
        letters_train=torch.rand(256, 784),
        scribbles_train=torch.rand(256, 784),
        scribbles_heldout=torch.rand(32, 784),
    )
    for oe in (True, False):
        snaps = train(data, outlier_exposure=oe, epochs=1)
        assert snaps[0].step == 0
        assert snaps[-1].step == 4
        assert all(0 <= s.digit_accuracy <= 1 and 0 <= s.junk_caught <= 1 for s in snaps)
