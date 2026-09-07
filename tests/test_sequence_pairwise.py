import pytest
import torch

from cuhkx.sequence_ctc import sequence_ctc_loss, sequence_ctc_permutation_scores
from cuhkx.stage2 import SEQUENCE_PERMUTATIONS
from cuhkx.stage2_head import sequence_pairwise_loss


def ordered_logits():
    time = torch.arange(64).float()[None, :, None]
    centers = torch.tensor([8.0, 24.0, 40.0, 56.0])[None, None]
    actions = -(time - centers).square() / 4
    return torch.cat([actions, torch.zeros(1, 64, 1)], -1)


def test_order_loss_low_for_correct_high_for_reverse_and_gradient():
    scores = ordered_logits().requires_grad_()
    target = torch.tensor([0])
    loss = sequence_pairwise_loss(scores, target)
    reverse = sequence_pairwise_loss(scores.flip(1), target)
    assert torch.isfinite(loss) and torch.isfinite(reverse)
    assert loss < 1e-5 and reverse > 10
    reverse.backward()
    assert scores.grad[..., :4].abs().sum() > 0
    assert not scores.grad[..., 4].any()


def test_candidate_permutation_preserves_loss_for_all_24_orders():
    torch.manual_seed(6)
    scores = torch.randn(24, 64, 5, requires_grad=True)
    targets = torch.arange(24)
    permutation = [2, 0, 3, 1]
    relabeled = torch.tensor(
        [
            SEQUENCE_PERMUTATIONS.index(tuple(permutation.index(c) for c in order))
            for order in SEQUENCE_PERMUTATIONS
        ]
    )
    shuffled = scores[..., permutation + [4]]
    torch.testing.assert_close(
        sequence_pairwise_loss(scores, targets), sequence_pairwise_loss(shuffled, relabeled)
    )


def test_blank_ignored_and_weight_zero_leaves_ctc_objective_and_gradients_unchanged():
    torch.manual_seed(4)
    scores = torch.randn(2, 64, 5, requires_grad=True)
    targets = torch.tensor([0, 23])
    changed = scores.detach().clone()
    changed[..., 4] = 10000
    torch.testing.assert_close(
        sequence_pairwise_loss(scores, targets), sequence_pairwise_loss(changed, targets)
    )
    primary = sequence_ctc_loss(scores, targets)
    total = primary + 0.0 * sequence_pairwise_loss(scores, targets)
    torch.testing.assert_close(total, primary, atol=0, rtol=0)
    g0 = torch.autograd.grad(primary, scores, retain_graph=True)[0]
    g1 = torch.autograd.grad(total, scores)[0]
    torch.testing.assert_close(g0, g1, atol=0, rtol=0)
    assert sequence_ctc_permutation_scores(scores).shape == (2, 24)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_temperature_rejected(value):
    with pytest.raises(ValueError, match="temperatures"):
        sequence_pairwise_loss(ordered_logits(), torch.tensor([0]), temperature=value)
