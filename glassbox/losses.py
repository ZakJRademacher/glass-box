"""Training loss: learn the digits, and spread your bets on everything else."""

import torch
import torch.nn.functional as F
from torch import Tensor

from glassbox.constants import LAMBDA


def outlier_exposure_loss(
    digit_logits: Tensor,
    digit_labels: Tensor,
    outlier_logits: Tensor,
    lam: float = LAMBDA,
) -> Tensor:
    """Cross-entropy on real digits plus a penalty for being confident on junk.

    For non-digit inputs the target is the uniform answer (1/10 for each class),
    so the model learns to say "I'm not sure" instead of guessing.
    """
    digits_part = F.cross_entropy(digit_logits, digit_labels)
    if outlier_logits.shape[0] == 0:
        return digits_part
    log_probs = F.log_softmax(outlier_logits, dim=1)
    outliers_part = (-log_probs.sum(dim=1) / log_probs.shape[1]).mean()
    return digits_part + lam * outliers_part
