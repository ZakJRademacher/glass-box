import numpy as np
import pytest
import torch

from glassbox.threshold import catch_rate, confidence, pick_threshold


def test_pick_threshold():
    scores = np.arange(1, 101) / 100
    assert pick_threshold(scores) == pytest.approx(0.04)


def test_pick_threshold_unsorted():
    scores = np.arange(1, 101) / 100
    np.random.default_rng(0).shuffle(scores)
    assert pick_threshold(scores) == pytest.approx(0.04)


def test_pick_threshold_rejects_empty():
    with pytest.raises(ValueError):
        pick_threshold(np.array([]))


@pytest.mark.parametrize("rate", [0.0, -0.1, 1.5])
def test_pick_threshold_rejects_bad_pass_rate(rate):
    with pytest.raises(ValueError):
        pick_threshold(np.array([0.5, 0.9]), pass_rate=rate)


def test_catch_rate():
    assert catch_rate(np.array([0.01, 0.02, 0.5, 0.9]), 0.04) == 0.5


def test_confidence_is_row_max():
    probs = torch.tensor([[0.1, 0.9], [0.6, 0.4]])
    out = confidence(probs)
    assert isinstance(out, np.ndarray)
    assert np.allclose(out, [0.9, 0.6])
