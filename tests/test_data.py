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


def test_draw_digit_set_prepares_and_drops_blanks():
    from torch.utils.data import TensorDataset

    from glassbox.data import draw_digit_set
    from glassbox.prepare import as_drawing

    x = torch.zeros(3, 784)
    x[0].reshape(28, 28)[4:24, 12:16] = 1.0  # a "1"
    x[2].reshape(28, 28)[6:22, 8:20] = 0.8  # a block
    y = torch.tensor([1, 5, 7])
    out, dropped = draw_digit_set(TensorDataset(x, y))
    px, labels = out.tensors
    assert dropped == 1
    assert labels.tolist() == [1, 7]
    assert torch.equal(px[0], as_drawing(x[0]))
    assert torch.equal(px[1], as_drawing(x[2]))


def test_cached_makes_once(tmp_path):
    from glassbox.data import cached

    calls = []

    def make():
        calls.append(1)
        return torch.arange(3)

    p = tmp_path / "sub" / "t.pt"
    assert torch.equal(cached(p, make), torch.arange(3))
    assert torch.equal(cached(p, make), torch.arange(3))
    assert len(calls) == 1
