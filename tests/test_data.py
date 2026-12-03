import torch

from glassbox.data import fix_emnist_orientation, letter_keep_mask, normalise


def test_letter_keep_mask():
    labels = torch.tensor([1, 2, 3, 15])  # a, b, c, o
    assert letter_keep_mask(labels).tolist() == [False, False, True, False]


def test_emnist_orientation_fixed():
    x = torch.zeros(1, 28, 28)
    x[0, 2, 5] = 1
    y = fix_emnist_orientation(x)
    assert y[0, 5, 2] == 1
    assert y.sum() == 1


def test_normalise():
    assert torch.allclose(normalise(torch.tensor([0.1307])), torch.tensor([0.0]), atol=1e-6)
