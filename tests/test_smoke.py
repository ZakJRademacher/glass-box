from glassbox import constants


def test_torch_imports():
    import torch

    assert torch.__version__


def test_mean_constant():
    assert constants.MEAN == 0.1307
