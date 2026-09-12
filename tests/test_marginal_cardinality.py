"""Final joint cardinality marginal, weighting, stability and permutation semantics."""

import math

import pytest
import torch
from torch.nn import functional as F

from cuhkx.joint_multi import joint_cardinality_loss, marginal_cardinality_log_probs
from cuhkx.stage2 import MULTI_COMBINATIONS
from cuhkx.stage2_head import _multi_set_log_probabilities


def test_uniform_sets_have_combinatorial_cardinality_marginal():
    logp = torch.full((4, 15), -math.log(15), dtype=torch.float64)
    expected = torch.tensor([4, 6, 4, 1], dtype=torch.float64) / 15
    torch.testing.assert_close(marginal_cardinality_log_probs(logp).exp(), expected.expand(4, 4))
    labels = torch.tensor([next(i for i, s in enumerate(MULTI_COMBINATIONS) if len(s) == k)
                           for k in range(1, 5)])
    total, set_nll, card_nll = joint_cardinality_loss(logp, labels, weight=0.3)
    assert set_nll.item() == pytest.approx(math.log(15))
    assert card_nll.item() == pytest.approx(-expected.log().mean().item())
    torch.testing.assert_close(total, set_nll + 0.3 * card_nll)


def test_all_targets_match_probability_sum_and_conditional_decomposition():
    torch.manual_seed(7)
    logp = _multi_set_log_probabilities(
        torch.randn(15, 4, dtype=torch.float64), torch.randn(15, 4, dtype=torch.float64),
    )
    targets = torch.arange(15)
    gold_p = logp.exp().diag()
    card_p = torch.stack([
        logp[i].exp()[[len(s) == len(gold) for s in MULTI_COMBINATIONS]].sum()
        for i, gold in enumerate(MULTI_COMBINATIONS)
    ])
    total, set_nll, card_nll = joint_cardinality_loss(logp, targets, weight=0.3)
    torch.testing.assert_close(card_nll, -card_p.log().mean())
    torch.testing.assert_close(total, -1.3 * card_p.log().mean() - (gold_p / card_p).log().mean())
    zero, _, _ = joint_cardinality_loss(logp, targets, weight=0)
    torch.testing.assert_close(zero, F.nll_loss(logp, targets), rtol=0, atol=0)
    torch.testing.assert_close(set_nll, zero, rtol=0, atol=0)


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_auxiliary_has_finite_gradients_into_both_towers(scale):
    options = (torch.tensor([[2., -1., 3., -4.]]) * scale).requires_grad_()
    counts = (torch.tensor([[1., -2., 3., -1.]]) * scale).requires_grad_()
    logp = _multi_set_log_probabilities(options, counts)
    _, _, auxiliary = joint_cardinality_loss(logp, torch.tensor([14]), weight=0.3)
    auxiliary.backward()
    for tensor in (options, counts):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


def test_candidate_permutation_preserves_loss():
    options, counts = torch.randn(1, 4), torch.randn(1, 4)
    permutation = [2, 0, 3, 1]
    gold = {0, 3}
    remapped = {i for i, original in enumerate(permutation) if original in gold}
    target = next(i for i, s in enumerate(MULTI_COMBINATIONS) if set(s) == gold)
    moved = next(i for i, s in enumerate(MULTI_COMBINATIONS) if set(s) == remapped)
    before = joint_cardinality_loss(
        _multi_set_log_probabilities(options, counts), torch.tensor([target]), weight=0.3,
    )
    after = joint_cardinality_loss(
        _multi_set_log_probabilities(options[:, permutation], counts),
        torch.tensor([moved]), weight=0.3,
    )
    for a, b in zip(before, after, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("weight", [-0.1, float("nan"), float("inf")])
def test_invalid_weight_rejected(weight):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        joint_cardinality_loss(torch.zeros(1, 15), torch.tensor([0]), weight=weight)
