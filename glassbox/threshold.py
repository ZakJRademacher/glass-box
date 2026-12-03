"""Pick the confidence cut-off, and measure how much junk it catches."""

import numpy as np
import torch
from torch import Tensor

from glassbox.constants import PASS_RATE


def pick_threshold(scores: np.ndarray, pass_rate: float = PASS_RATE) -> float:
    """Return the highest cut-off that still lets `pass_rate` of real digits through.

    `scores` are the model's confidences on held-out real digits. Anything below
    the returned value is treated as "not sure".
    """
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        raise ValueError("scores must not be empty")
    if not 0 < pass_rate <= 1:
        raise ValueError("pass_rate must be in (0, 1]")
    ordered = np.sort(scores)
    # Keeping the top k scores passes k/n of them; the k-th largest is the cut-off.
    k = int(np.ceil(pass_rate * ordered.size - 1e-9))
    return float(ordered[ordered.size - k])


def catch_rate(outlier_scores: np.ndarray, t: float) -> float:
    """Share of non-digit inputs whose confidence falls below the cut-off."""
    return float(np.mean(np.asarray(outlier_scores) < t))


def confidence(probs: Tensor) -> np.ndarray:
    """The model's confidence for each input: its highest class probability."""
    return probs.detach().cpu().max(dim=1).values.numpy()
