import pytest
import torch

from glassbox import scribbles
from glassbox.scribbles import make_scribbles

OLD_TRAIN_SUM = 645.5697021484375  # version 1 generator, make_scribbles(8, 0, "train")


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


def test_test_style_unchanged_by_generator_v2():
    # recorded from the generator before textured shapes were added
    x = make_scribbles(20, 1, "test")
    # tolerances, not exact floats: other platforms and torch builds differ in the last bits
    assert x.sum().item() == pytest.approx(2862.180908203125, rel=1e-5)
    expected = torch.tensor([1.0, 0.9470544457435608, 0, 0, 0, 0, 0, 0, 0, 0])
    assert torch.allclose(x[0, 300:310], expected, atol=1e-5)


def test_generator_version_and_styles():
    assert scribbles.GENERATOR_VERSION == 2
    assert len(scribbles._STYLES["train"]["kinds"]) == 4
    assert scribbles._STYLES["test"]["kinds"][3] == 0.0
    assert scribbles._STYLES["train"]["max_bright"] == 0.75
    assert scribbles._STYLES["test"]["max_bright"] == 0.45


def test_textured_shapes_in_range_and_deterministic():
    cfg = scribbles._STYLES["train"]
    g = torch.Generator().manual_seed(3)
    for _ in range(40):
        img = scribbles._textured(g)
        assert img.shape == (112, 112)
        assert img.min() >= 0 and img.max() <= 1 and img.max() > 0
    a = scribbles._textured(torch.Generator().manual_seed(5))
    assert torch.equal(a, scribbles._textured(torch.Generator().manual_seed(5)))
    x = make_scribbles(50, 2, "train")
    assert x.shape == (50, 784) and x.min() >= 0 and x.max() <= 1
    assert ((x > 0.5).float().mean(1) <= cfg["max_bright"]).all()
    assert torch.equal(x, make_scribbles(50, 2, "train"))


def test_train_style_output_differs_from_version_1():
    # version 1 train output for seed 0, first 8 images, summed
    assert abs(make_scribbles(8, 0, "train").sum().item() - OLD_TRAIN_SUM) > 1e-3
