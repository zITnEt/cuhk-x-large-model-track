import torch
import torch.nn.functional as F

from cuhkx.sequence_ctc import sequence_ctc_loss, sequence_ctc_permutation_scores
from cuhkx.stage2 import SEQUENCE_PERMUTATIONS
from cuhkx.stage2_head import (
    SEQUENCE_PAIRWISE_TARGETS,
    compute_sequence_loss,
    sequence_pairwise_loss,
)


def _finite_nonzero_gradient(loss, values):
    gradient = torch.autograd.grad(loss, values)[0]
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_sequence_loss_exact_coefficients():
    result = compute_sequence_loss(
        torch.tensor(10.0), torch.tensor(5.0), torch.tensor(2.0), 0.1
    )
    torch.testing.assert_close(result, torch.tensor(7.7), atol=0, rtol=0)


def test_permutation_ce_shape_finite_and_reaches_window_scores():
    torch.manual_seed(3)
    window_scores = torch.randn(2, 12, 5, requires_grad=True)
    permutation_scores = sequence_ctc_permutation_scores(window_scores)
    assert permutation_scores.shape == (2, 24)
    loss = F.cross_entropy(permutation_scores, torch.tensor([0, 17]))
    assert torch.isfinite(loss)
    _finite_nonzero_gradient(loss, window_scores)


def test_almost_one_hot_distribution_reproduces_canonical_pair_relations():
    pair_matrix = torch.as_tensor(SEQUENCE_PAIRWISE_TARGETS)
    for target in range(len(SEQUENCE_PERMUTATIONS)):
        scores = torch.full((1, 24), -100.0)
        scores[0, target] = 100.0
        pair_probabilities = torch.softmax(scores, dim=1) @ pair_matrix
        torch.testing.assert_close(pair_probabilities[0], pair_matrix[target])


def test_ctc_permutation_pairwise_and_combined_gradients_are_finite_nonzero():
    targets = torch.tensor([2, 19])

    torch.manual_seed(11)
    ctc_windows = torch.randn(2, 14, 5, requires_grad=True)
    ctc = sequence_ctc_loss(ctc_windows, targets)
    assert torch.isfinite(ctc)
    _finite_nonzero_gradient(ctc, ctc_windows)

    torch.manual_seed(12)
    permutation_windows = torch.randn(2, 14, 5, requires_grad=True)
    permutation = F.cross_entropy(
        sequence_ctc_permutation_scores(permutation_windows), targets
    )
    assert torch.isfinite(permutation)
    _finite_nonzero_gradient(permutation, permutation_windows)

    torch.manual_seed(13)
    pairwise_windows = torch.randn(2, 14, 5, requires_grad=True)
    pairwise = sequence_pairwise_loss(
        sequence_ctc_permutation_scores(pairwise_windows), targets
    )
    assert torch.isfinite(pairwise)
    _finite_nonzero_gradient(pairwise, pairwise_windows)

    torch.manual_seed(14)
    combined_windows = torch.randn(2, 14, 5, requires_grad=True)
    permutation_scores = sequence_ctc_permutation_scores(combined_windows)
    combined = compute_sequence_loss(
        sequence_ctc_loss(combined_windows, targets),
        F.cross_entropy(permutation_scores, targets),
        sequence_pairwise_loss(permutation_scores, targets),
        0.1,
    )
    assert torch.isfinite(combined)
    _finite_nonzero_gradient(combined, combined_windows)


def test_pairwise_requires_canonical_24_way_scores():
    try:
        sequence_pairwise_loss(torch.randn(2, 23), torch.tensor([0, 1]))
    except ValueError as error:
        assert "[B, 24]" in str(error)
    else:
        raise AssertionError("Expected noncanonical permutation scores to be rejected")
