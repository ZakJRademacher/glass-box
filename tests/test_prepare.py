import torch

from glassbox.prepare import mnist_prepare


def _com(x):
    img = x.reshape(28, 28)
    idx = torch.arange(28).float()
    return (img.sum(1) * idx).sum() / img.sum(), (img.sum(0) * idx).sum() / img.sum()


def test_blank_is_none():
    assert mnist_prepare(torch.zeros(280, 280)) is None


def test_tiny_dot_is_none():
    x = torch.zeros(280, 280)
    x[100:103, 100:103] = 1
    assert mnist_prepare(x) is None


def test_bar_scaled_to_20_by_2():
    x = torch.zeros(280, 280)
    x[50:150, 100:110] = 1  # 100 tall, 10 wide
    out = mnist_prepare(x).reshape(28, 28)
    rows = torch.nonzero(out.sum(1) > 0.1)
    cols = torch.nonzero(out.sum(0) > 0.1)
    assert abs(len(rows) - 20) <= 1
    assert abs(len(cols) - 2) <= 1


def test_corner_square_gets_centred():
    x = torch.zeros(112, 112)
    x[0:30, 0:30] = 1
    r, c = _com(mnist_prepare(x))
    assert abs(r - 13.5) <= 1 and abs(c - 13.5) <= 1


def test_centred_digit_changes_little():
    x = torch.zeros(28, 28)
    x[4:24, 12:16] = 1  # a "1": 20 tall, 4 wide, centred
    out = mnist_prepare(x)
    assert (out - x.reshape(-1)).abs().mean() < 0.05
