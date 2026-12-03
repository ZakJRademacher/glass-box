import torch

from glassbox.prepare import as_drawing, as_drawing_batch, mnist_prepare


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


def _fixture_like_seven():
    """A 28x28 MNIST-style digit: ink in a 20x20 box, centred by mass."""
    x = torch.zeros(28, 28)
    x[4:7, 6:22] = 1.0  # top bar
    for t in range(17):  # diagonal down-left
        r, c = 7 + t, 20 - t // 2
        x[r, c - 1:c + 2] = 1.0
    return x


def test_as_drawing_shape_and_range():
    out = as_drawing(_fixture_like_seven())
    assert out.shape == (784,)
    assert out.dtype == torch.float32
    assert float(out.min()) >= 0 and float(out.max()) <= 1


def test_as_drawing_keeps_digit_centred():
    out = as_drawing(_fixture_like_seven())
    r, c = _com(out)
    assert abs(r - 13.5) <= 1 and abs(c - 13.5) <= 1
    img = out.reshape(28, 28)
    rows = torch.nonzero(img.sum(1) > 0.1)
    assert abs(len(rows) - 20) <= 1  # longer side scaled to 20


def test_as_drawing_blank_is_none():
    assert as_drawing(torch.zeros(28, 28)) is None


def test_as_drawing_nearest_mode():
    out = as_drawing(_fixture_like_seven(), mode="nearest")
    assert out.shape == (784,)


def test_as_drawing_batch_drops_blanks():
    batch = torch.stack([_fixture_like_seven(), torch.zeros(28, 28), _fixture_like_seven()]).reshape(3, 784)
    out, keep = as_drawing_batch(batch)
    assert keep.tolist() == [True, False, True]
    assert out.shape == (2, 784)
    assert torch.equal(out[0], as_drawing(_fixture_like_seven()))
