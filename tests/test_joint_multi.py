"""Exact-set equations, actual-width gradients, identity mapping and diagnostics."""

import itertools

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.joint_multi import cardinality_features, score_features, set_metrics
from cuhkx.stage2_head import (
    MULTI_COMBINATION_LABELS,
    MULTI_SUBSET_MASK,
    _decode_multi_set,
    _load_saved_shared_head,
    _multi_set_log_probabilities,
    _multi_set_scores,
    _multi_target_indices,
    _numpy_multi_set_log_probabilities,
)


def test_actual_width_shapes_and_backward():
    torch.set_num_threads(2)
    model = SharedCategoryMISTHead(512, 6, dropout=0.05879083892766053)
    query = torch.randn(3, 4, 256, requires_grad=True)
    logits = model.multi_option_scorer(query).squeeze(-1)
    scores = score_features(logits)
    features = cardinality_features(query, logits)
    counts = model.multi_cardinality_rho(features)
    sets = _multi_set_scores(logits, counts)
    log_probs = _multi_set_log_probabilities(logits, counts)
    assert logits.shape == counts.shape == (3, 4)
    assert scores.shape == (3, 9) and features.shape == (3, 521)
    assert sets.shape == log_probs.shape == (3, 15)
    torch.testing.assert_close(log_probs.exp().sum(1), torch.ones(3))
    targets = torch.tensor([0, 6, 14])
    torch.testing.assert_close(F.cross_entropy(sets, targets), F.nll_loss(log_probs, targets))
    F.cross_entropy(sets, targets).backward()
    for p in [
        query,
        *model.multi_option_scorer.parameters(),
        *model.multi_cardinality_rho.parameters(),
    ]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert sum(p.numel() for p in model.multi_cardinality_rho.parameters()) == 34710
    # The auxiliary objective adds no modules or parameters.
    assert sum(p.numel() for p in model.parameters()) == 6779161


def test_full_width_decoder_backward():
    from cuhkx.limu_features import DEVICE_DIM, EMBED_DIM, PACKED_DIM, QUALITY_START

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SharedCategoryMISTHead(512, 6).to(device).eval()
    video = torch.randn(2, 6, 64, 512, device=device)
    imu = video[:, 4]
    imu[..., QUALITY_START:PACKED_DIM] = 1
    imu[..., PACKED_DIM:] = 0
    imu[..., :QUALITY_START].reshape(2, 64, 5, DEVICE_DIM)[..., EMBED_DIM + 12 :] = 1
    observed = []

    def capture(module, args):
        query = args[0]
        query.retain_grad()
        observed.append(query)

    handle = model.multi_option_scorer.register_forward_pre_hook(capture)
    logits, counts = model.forward_multi(
        video,
        torch.randn(2, 4, 512, device=device),
        torch.ones(2, 6, dtype=torch.bool, device=device),
        vjepa_video=torch.randn(2, 4, 32, 1024, device=device),
    )
    F.cross_entropy(
        _multi_set_scores(logits, counts), torch.tensor([1, 8], device=device)
    ).backward()
    assert observed[0].shape == (2, 4, 256)
    assert torch.isfinite(observed[0].grad).all() and observed[0].grad.abs().sum() > 0
    for block in model.query_decoder:
        for attention in block.cross_attention:
            gradient = attention.in_proj_weight.grad
            assert (
                gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
            )
    handle.remove()


def test_exact_equation_and_global_competition():
    logits = torch.tensor([[2.0, -1.0, 3.0, -4.0]], dtype=torch.float64)
    counts = torch.tensor([[1.0, 2.0, -1.0, 0.0]], dtype=torch.float64)
    actual = _multi_set_scores(logits, counts)[0]
    expected = []
    for label in MULTI_COMBINATION_LABELS:
        value = counts.log_softmax(-1)[0, len(label) - 1]
        for i, letter in enumerate("ABCD"):
            value = value + F.logsigmoid(logits[0, i] if letter in label else -logits[0, i])
        expected.append(value)
    torch.testing.assert_close(actual, torch.stack(expected))
    # Equal logits/count priors give 15 equiprobable sets, not four equiprobable size groups.
    uniform = _multi_set_log_probabilities(torch.zeros(1, 4), torch.zeros(1, 4)).exp()
    torch.testing.assert_close(uniform, torch.full((1, 15), 1 / 15))
    numpy_probs = _numpy_multi_set_log_probabilities(logits[0].numpy(), counts[0].numpy())
    np.testing.assert_allclose(numpy_probs, actual.log_softmax(-1).numpy())
    assert _decode_multi_set(logits[0].numpy(), counts[0].numpy()) == "AC"


def test_all_subsets_roundtrip_and_identity_permutations():
    labels = MULTI_COMBINATION_LABELS
    assert len(set(labels)) == 15
    np.testing.assert_array_equal(_multi_target_indices(np.array(labels)), np.arange(15))
    for label in labels:
        index = _multi_target_indices(np.array([label[::-1]]))[0]
        assert labels[index] == label
        logits = np.where(MULTI_SUBSET_MASK[index], 20.0, -20.0)
        assert _decode_multi_set(logits, np.zeros(4)) == label
        for permutation in itertools.permutations(range(4)):
            permuted = _decode_multi_set(logits[list(permutation)], np.zeros(4))
            mapped = "".join(sorted("ABCD"[permutation["ABCD".index(c)]] for c in permuted))
            assert mapped == label


def test_extremes_ties_and_invariance():
    query = torch.randn(2, 4, 256)
    logits = torch.tensor([[-50.0, -20.0, 20.0, 50.0], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    head = SharedCategoryMISTHead(512, 6).eval().multi_cardinality_rho
    count = head(cardinality_features(query, logits))
    permutation = [2, 0, 3, 1]
    torch.testing.assert_close(
        count, head(cardinality_features(query[:, permutation], logits[:, permutation]))
    )
    sets = _multi_set_scores(logits, count)
    probs = _multi_set_log_probabilities(logits, count)
    assert torch.isfinite(sets).all() and torch.isfinite(probs).all()
    F.cross_entropy(sets, torch.tensor([5, 14])).backward()
    assert torch.isfinite(logits.grad).all()
    np.testing.assert_allclose(
        score_features(torch.tensor([[8.0, 7.5, 1.0, 0.8]]))[0, :7],
        [8.0, 7.5, 1.0, 0.8, 0.5, 6.5, 0.2],
        atol=1e-6,
    )


def test_metrics_use_selected_set_and_known_confusion():
    gold = _multi_target_indices(np.array(["A", "AB", "ABC", "ABCD"]))
    predicted = _multi_target_indices(np.array(["AB", "A", "ABD", "ABCD"]))
    result = set_metrics(predicted, gold)
    assert result["exact_set_accuracy"] == 0.25
    assert result["cardinality_accuracy"] == 0.5
    assert result["overprediction_count"] == result["underprediction_count"] == 1
    assert result["false_positives_per_question"] == 0.5
    assert result["false_negatives_per_question"] == 0.5
    assert result["exact_given_correct_cardinality"] == 0.5
    assert result["cardinality_confusion_matrix"] == [
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]


def test_old_formulation_checkpoint_rejected():
    with pytest.raises(ValueError, match="Old Multi checkpoint"):
        _load_saved_shared_head(
            {"decoder": "shared_category_mist", "architecture": {"architecture_version": 31}}
        )
