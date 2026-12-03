import torch

from glassbox.scribbles import make_scribbles


def test_scribbles_shape_range_seeded():
    a = make_scribbles(32, 0, "train")
    assert a.shape == (32, 784)
    assert a.min() >= 0 and a.max() <= 1
    assert torch.equal(a, make_scribbles(32, 0, "train"))
    assert not torch.equal(a, make_scribbles(32, 1, "train"))


def test_scribble_styles_differ():
    tr = make_scribbles(500, 0, "train").mean()
    te = make_scribbles(500, 0, "test").mean()
    assert abs(tr - te) > 0.01


def test_test_style_not_saturated():
    x = make_scribbles(200, 0, "test")
    assert ((x > 0.5).float().mean(1) <= 0.45).all()
    assert (x.sum(1) > 0).all()
