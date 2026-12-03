import math

import torch
import torch.nn.functional as F

from glassbox.losses import outlier_exposure_loss


def test_all_zero_logits():
    digits = torch.zeros(3, 10)
    labels = torch.tensor([0, 4, 9])
    outliers = torch.zeros(5, 10)
    loss = outlier_exposure_loss(digits, labels, outliers)
    assert abs(loss.item() - 1.5 * math.log(10)) < 1e-6
    assert abs(loss.item() - 3.4538776) < 1e-6


def test_lambda_zero_is_cross_entropy():
    torch.manual_seed(0)
    digits = torch.randn(8, 10)
    labels = torch.randint(0, 10, (8,))
    outliers = torch.randn(6, 10)
    loss = outlier_exposure_loss(digits, labels, outliers, lam=0.0)
    assert torch.allclose(loss, F.cross_entropy(digits, labels), atol=1e-6)


def test_confident_outlier_costs_more():
    digits = torch.zeros(3, 10)
    labels = torch.tensor([0, 4, 9])
    calm = torch.zeros(2, 10)
    confident = torch.zeros(2, 10)
    confident[:, 0] = 10.0
    assert (outlier_exposure_loss(digits, labels, confident)
            > outlier_exposure_loss(digits, labels, calm))


def test_no_outliers_gives_plain_cross_entropy():
    digits = torch.randn(4, 10)
    labels = torch.tensor([1, 2, 3, 4])
    loss = outlier_exposure_loss(digits, labels, torch.zeros(0, 10))
    assert torch.allclose(loss, F.cross_entropy(digits, labels), atol=1e-6)
