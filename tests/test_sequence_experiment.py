from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from cuhkx.sequence_experiment import (
    freeze_except_sequence,
    sequence_metrics,
    sequence_order_loss,
    validation_partition,
)
from cuhkx.stage2 import SEQUENCE_PERMUTATIONS
from cuhkx.stage2_head import (
    SharedCategoryMISTHead,
    _sequence_drop_dtw_loss,
    _soft_drop_dtw_permutation_scores,
)


def test_order_loss_matches_gold_control_and_pushes_down_wrong_orders():
    torch.manual_seed(12)
    logits = torch.randn(2, 8, 4, requires_grad=True)
    targets = torch.tensor([0, 23])
    scores = _soft_drop_dtw_permutation_scores(logits)
    control = sequence_order_loss(scores, targets, order_weight=0)
    assert torch.allclose(control, _sequence_drop_dtw_loss(logits, targets), atol=1e-6)
    loss = sequence_order_loss(scores, targets)
    assert torch.allclose(loss - control, F.cross_entropy(scores, targets))
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0

    # Equal gold costs alone cannot distinguish models with strong wrong orders.
    good = torch.full((1, 24), -3.0)
    good[0, 0] = 0
    bad = good.clone()
    bad[0, 1] = 3
    assert sequence_order_loss(good, targets[:1]) < sequence_order_loss(bad, targets[:1])


def test_order_loss_is_equivariant_to_option_relabeling():
    torch.manual_seed(8)
    logits = torch.randn(2, 8, 4)
    targets = torch.tensor([3, 17])
    reorder = [2, 0, 3, 1]
    labels = list(SEQUENCE_PERMUTATIONS)
    remapped = torch.tensor([
        labels.index(tuple(reorder.index(action) for action in labels[t])) for t in targets
    ])
    original = sequence_order_loss(_soft_drop_dtw_permutation_scores(logits), targets)
    permuted = sequence_order_loss(
        _soft_drop_dtw_permutation_scores(logits[:, :, reorder]), remapped
    )
    assert torch.allclose(original, permuted, atol=1e-5)


def test_sequence_update_preserves_other_predictions_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(11)
    torch.set_num_threads(2)
    model = SharedCategoryMISTHead(
        8, 2, hidden_dimension=8, heads=2, iterations=1, temporal_encoder_layers=0,
    ).eval()
    parameters = freeze_except_sequence(model)
    video, text = torch.randn(2, 2, 8, 8), torch.randn(2, 4, 8)
    mask = torch.ones(2, 2, dtype=torch.bool)
    before = deepcopy(model.state_dict())
    with torch.no_grad():
        single = model.forward_classification("single", video, text, mask)
        multi = model.forward_multi(video, text, mask)
    scores = _soft_drop_dtw_permutation_scores(model.forward_sequence(video, text, mask))
    loss = sequence_order_loss(scores, torch.tensor([0, 23]))
    loss.backward()
    torch.optim.SGD(parameters, lr=0.01).step()
    changed = [k for k, v in model.state_dict().items() if not torch.equal(before[k], v)]
    assert changed and all(k.startswith("sequence_") for k in changed)
    with torch.no_grad():
        assert torch.equal(single, model.forward_classification("single", video, text, mask))
        assert all(torch.equal(a, b) for a, b in zip(
            multi, model.forward_multi(video, text, mask), strict=True
        ))
    path = tmp_path / "state.pt"
    torch.save(model.state_dict(), path)
    restored = deepcopy(model)
    restored.load_state_dict(torch.load(path, weights_only=True))
    with torch.no_grad():
        assert torch.equal(model.forward_sequence(video, text, mask),
                           restored.forward_sequence(video, text, mask))


def test_validation_partition_rejects_subject_leakage():
    features = SimpleNamespace(
        qa_ids=np.array(["q1", "q2", "q3"]),
        paths=np.array(["user1/a", "user1/b", "user2/c"]),
    )
    manifest = {"validation_qa_ids": ["q3"], "validation_subjects": ["user2"],
                "training_subjects": ["user1"]}
    assert validation_partition(features, manifest).tolist() == [False, False, True]
    manifest["validation_qa_ids"] = ["q1"]
    with pytest.raises(ValueError, match="overlap"):
        validation_partition(features, manifest)


def test_pairwise_metric_measures_decoded_order():
    scores = torch.zeros(1, 24)
    scores[0, list(SEQUENCE_PERMUTATIONS).index((0, 1, 3, 2))] = 1
    metrics = sequence_metrics(scores, torch.tensor([0]))
    assert metrics["correct"] == 0
    assert metrics["decoded_pairwise_accuracy"] == pytest.approx(5 / 6)
