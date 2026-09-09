import torch
import torch.nn.functional as F
import pytest

from cuhkx.stage2_head import sequence_pairwise_loss, _sequence_pairwise_accuracy, SEQUENCE_PAIRWISE_TARGETS, SEQUENCE_PERMUTATIONS
from cuhkx.sequence_ctc import sequence_ctc_permutation_scores
from cuhkx.hierarchical_head import HierarchicalDecoderBlock

def test_ctc_scores_shape():
    logits = torch.randn(2, 10, 5, requires_grad=True)
    scores = sequence_ctc_permutation_scores(logits)
    assert scores.shape == (2, 24)

def test_permutation_ce():
    logits = torch.randn(2, 10, 5, requires_grad=True)
    scores = sequence_ctc_permutation_scores(logits)
    targets = torch.tensor([0, 1])
    loss = F.cross_entropy(scores, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None

def test_order_probabilities():
    logits = torch.randn(2, 10, 5)
    scores = sequence_ctc_permutation_scores(logits)
    probs = torch.softmax(scores, dim=1)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2))

def test_pairwise_marginalized():
    scores = torch.randn(2, 24, requires_grad=True)
    targets = torch.tensor([0, 1])
    loss = sequence_pairwise_loss(scores, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert scores.grad is not None

def test_one_hot_order():
    scores = torch.full((1, 24), -100.0)
    scores[0, 5] = 100.0
    targets = torch.tensor([5])
    pair_matrix = torch.as_tensor(SEQUENCE_PAIRWISE_TARGETS, dtype=torch.float32)
    order_probabilities = torch.softmax(scores, dim=1)
    pair_probabilities = order_probabilities @ pair_matrix
    assert torch.allclose(pair_probabilities[0], pair_matrix[5])

def test_category_conditioning():
    block = HierarchicalDecoderBlock(64, 4, 0.1)
    query = torch.randn(2, 10, 64, requires_grad=True)
    streams = [torch.randn(2, 5, 64) for _ in range(10)]
    weights = [torch.ones(2, 5) for _ in range(10)]
    category = torch.randn(2, 64, requires_grad=True)
    out, _, _ = block(query, streams, weights, category)
    out.sum().backward()
    assert category.grad is not None

