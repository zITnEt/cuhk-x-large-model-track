from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from cuhkx import stage2_head as head
from cuhkx.regularization import rdrop_loss
from cuhkx.stage2 import STAGE2_MODALITIES


def test_rdrop_matches_nll_for_identical_predictions_and_is_symmetric():
    torch.manual_seed(7)
    first = torch.randn(3, 15).log_softmax(1)
    second = torch.randn(3, 15).log_softmax(1)
    targets = torch.tensor([0, 7, 14])
    assert torch.allclose(rdrop_loss(first, first, targets, weight=1), F.nll_loss(first, targets))
    control = 0.5 * (F.nll_loss(first, targets) + F.nll_loss(second, targets))
    assert torch.allclose(rdrop_loss(first, second, targets, weight=0), control)
    assert rdrop_loss(first, second, targets, weight=1) > control
    assert torch.allclose(rdrop_loss(first, second, targets, weight=1),
                          rdrop_loss(second, first, targets, weight=1))


def test_rdrop_masks_invalid_candidates_and_backpropagates_both_passes():
    first = torch.randn(2, 4, requires_grad=True)
    second = torch.randn(2, 4, requires_grad=True)
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    a = first.masked_fill(~mask, float("-inf")).log_softmax(1)
    b = second.masked_fill(~mask, float("-inf")).log_softmax(1)
    rdrop_loss(a, b, torch.tensor([0, 2]), weight=1).backward()
    for logits in (first, second):
        assert torch.isfinite(logits.grad).all()
        assert logits.grad[mask].abs().sum() > 0
        assert (logits.grad[~mask] == 0).all()
    with pytest.raises(ValueError, match="support"):
        rdrop_loss(a, second.log_softmax(1), torch.tensor([0, 2]), weight=1)


def test_multi_rdrop_reaches_membership_and_cardinality_heads():
    a, b, c, d = [torch.randn(3, 4, requires_grad=True) for _ in range(4)]
    loss = rdrop_loss(
        head._multi_set_log_probabilities(a, b),
        head._multi_set_log_probabilities(c, d),
        torch.tensor([0, 6, 14]), weight=1,
    )
    loss.backward()
    for logits in (a, b, c, d):
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() > 0


def test_opt_in_rdrop_training_resume_and_metadata(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(head, "MIST_HIDDEN_DIMENSION", 16)
    torch.set_num_threads(2)
    rng = np.random.default_rng(2)
    count, dimension = 12, 8
    categories = np.asarray(["multi", "emotion"] * 6)
    targets = np.zeros((count, 4), dtype=np.float32)
    targets[:, 0] = 1
    targets[::2, 1] = 1
    options = np.ones((count, 4), dtype=bool)
    options[1::2, 3] = False
    features = head.FeatureSet(
        qa_ids=np.asarray([f"q{i}" for i in range(count)]),
        paths=np.asarray([f"HAU/user{i // 2}/clip" for i in range(count)]),
        categories=categories, answers=np.asarray(["AB", "A"] * 6),
        video=rng.normal(size=(count, 4, 4, dimension)).astype(np.float32),
        modality_mask=np.ones((count, 4), dtype=bool),
        text=rng.normal(size=(count, 4, dimension)).astype(np.float32),
        multi_text=np.zeros((count, 15, dimension)),
        sequence_text=np.zeros((count, 24, dimension)),
        option_mask=options, targets=targets, windows=4,
        window_counts=np.full(count, 4), default_windows=4, temporal_windows=4,
        modalities=STAGE2_MODALITIES,
    )
    validation = np.asarray([False] * 8 + [True] * 4)
    params = head._sample_uniform_hyperparameters(points=1, seed=42)[0]
    snapshots = []
    torch.manual_seed(42)
    heads, report = head._fit_shared_categories(
        features, validation, epochs=2, hyperparameters=params, batch_size=2,
        rdrop_weight=1.0, epoch_callback=lambda state: snapshots.append(deepcopy(state)),
    )
    torch.manual_seed(123)
    resumed, resumed_report = head._fit_shared_categories(
        features, validation, epochs=2, hyperparameters=params, batch_size=2,
        rdrop_weight=1.0, resume_state=snapshots[0],
    )
    for key, value in heads["shared"]["state_dict"].items():
        assert torch.equal(value, resumed["shared"]["state_dict"][key])
    assert resumed_report == report
    assert heads["shared"]["regularization"]["multi_distribution"] == "all_15_nonempty_sets"
    assert all(report[cat]["regularization"]["weight"] == 1 for cat in categories)
    with pytest.raises(ValueError, match="different R-Drop"):
        head._fit_shared_categories(
            features, validation, epochs=2, hyperparameters=params, resume_state=snapshots[0],
        )
