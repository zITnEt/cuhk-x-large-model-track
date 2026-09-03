"""Opt-in consistency regularization for categorical answer distributions."""

import math

import torch
from torch.nn import functional as F


def rdrop_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    targets: torch.Tensor,
    *,
    weight: float,
) -> torch.Tensor:
    """Average two NLLs plus symmetric KL, with gradients through both passes.

    Inputs are normalized log probabilities, including the complete 15-set
    distribution for multi. Invalid candidates may be -inf in BOTH passes.
    Weight zero is a matched two-pass supervised control, not the one-pass default.
    """
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("R-Drop weight must be finite and nonnegative")
    if first.ndim != 2 or first.shape != second.shape or first.shape[0] == 0:
        raise ValueError("R-Drop expects two equally shaped nonempty [batch, class] tensors")
    if targets.shape != (first.shape[0],):
        raise ValueError("R-Drop needs one categorical target per example")
    support = torch.isfinite(first)
    if (
        not torch.equal(support, torch.isfinite(second))
        or not support.any(dim=1).all()
        or not (support | torch.isneginf(first)).all()
        or not (support | torch.isneginf(second)).all()
    ):
        raise ValueError("Both R-Drop passes need identical valid candidate support")
    supervised = 0.5 * (F.nll_loss(first, targets) + F.nll_loss(second, targets))
    if weight == 0:
        return supervised
    # Avoid 0 * (-inf - -inf) at masked candidates, without detaching either view.
    difference = torch.where(support, first, 0.0) - torch.where(support, second, 0.0)
    symmetric_kl = 0.5 * ((first.exp() - second.exp()) * difference).sum(dim=1).mean()
    return supervised + weight * symmetric_kl
