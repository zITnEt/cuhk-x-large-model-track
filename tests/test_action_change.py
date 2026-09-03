import hashlib
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch

from cuhkx import stage2_head as head
from cuhkx.action_change import ActionChangeTargets, candidate_regression_loss, no_antonym_delta
from cuhkx.action_change_cache import build_targets, training_pairs
from cuhkx.stage2 import STAGE2_MODALITIES


@pytest.fixture
def data(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(head, "MIST_HIDDEN_DIMENSION", 16)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    records = []
    for clip in range(6):
        for category in ("multi", "emotion"):
            answer = "AB" if category == "multi" and clip % 2 else "A"
            records.append(
                {
                    "qa_id": f"q{len(records)}",
                    "source": "HAU",
                    "path": f"HAU/user{clip // 2}/clip{clip}",
                    "category": category,
                    "answer": answer,
                    "A": f"action{clip}" if category == "multi" else "slowly",
                    "B": "walking" if category == "multi" else "quickly",
                    "C": "steadily",
                    "D": "sitting" if category == "multi" else "",
                }
            )
    frame = pd.DataFrame(records)
    count, dimension = len(frame), 8
    targets = np.zeros((count, 4), dtype=np.float32)
    targets[:, 0] = 1
    targets[frame.answer.eq("AB"), 1] = 1
    options = np.asarray([[bool(r[c]) for c in "ABCD"] for r in records])
    features = head.FeatureSet(
        qa_ids=frame.qa_id.to_numpy(),
        paths=frame.path.to_numpy(),
        categories=frame.category.to_numpy(),
        answers=frame.answer.to_numpy(),
        video=rng.normal(size=(count, 4, 4, dimension)).astype(np.float32),
        modality_mask=np.ones((count, 4), dtype=bool),
        text=rng.normal(size=(count, 4, dimension)).astype(np.float32),
        multi_text=np.zeros((count, 15, dimension)),
        sequence_text=np.zeros((count, 24, dimension)),
        option_mask=options,
        targets=targets,
        windows=4,
        window_counts=np.full(count, 4),
        default_windows=4,
        temporal_windows=4,
        modalities=STAGE2_MODALITIES,
    )
    validation = np.asarray([False] * 8 + [True] * 4)
    return features, validation, frame


def fake_encode(texts):
    values = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
        value = np.random.default_rng(seed).normal(size=8)
        values.append(value / np.linalg.norm(value))
    return np.asarray(values, dtype=np.float32)


def cache_for(data):
    features, validation, frame = data
    return build_targets(
        features, validation, training_pairs(features, validation, frame), fake_encode
    )


def test_scalar_target_and_masked_mse_are_not_softmax_or_embedding_regression():
    verb = torch.tensor([[1.0, 0.0]], requires_grad=True)
    delta = no_antonym_delta(verb, verb, torch.tensor([[0.0, 1.0]]))
    assert delta.item() == pytest.approx(2**0.5)
    assert not delta.requires_grad
    predicted = torch.tensor([[0.1, 0.2, 0.3, 0.1]], requires_grad=True)
    mask = torch.ones(1, 4, dtype=torch.bool)
    gold, target_delta = torch.tensor([1]), torch.tensor([0.6], requires_grad=True)
    loss = candidate_regression_loss(predicted, gold, target_delta, mask)
    assert loss.item() == pytest.approx(0.0675)
    mask[0, 3] = False
    masked = candidate_regression_loss(predicted, gold, target_delta, mask)
    assert masked.item() == pytest.approx(0.26 / 3)
    order = torch.tensor([2, 0, 3, 1])
    assert torch.allclose(
        masked,
        candidate_regression_loss(
            predicted[:, order], order.argsort()[gold], target_delta, mask[:, order]
        ),
    )
    masked.backward()
    assert predicted.grad[0, 3] == 0 and predicted.grad[0, 1] < 0
    assert target_delta.grad is None


def test_cache_uses_only_single_positive_training_pairs_and_roundtrips(data, tmp_path):
    features, validation, frame = data
    pairs = training_pairs(features, validation, frame)
    assert [p["qa_id"] for p in pairs] == ["q1", "q5"]
    changed = frame.copy()
    changed.loc[validation, "answer"] = "invalid heldout label"
    assert training_pairs(features, validation, changed) == pairs
    encoded = []

    def encode(texts):
        encoded.extend(texts)
        return fake_encode(texts)

    cache = build_targets(features, validation, pairs, encode)
    assert all("action4" not in text and "action5" not in text for text in encoded)
    assert cache.metadata["eligible_rows"] == 2
    assert np.median(cache.delta[cache.eligible]) == pytest.approx(1)
    # Store explicit Unicode ids, never pickled object arrays.
    path = tmp_path / "targets.npz"
    cache.save(path)
    loaded = ActionChangeTargets.load(path)
    a, b, contract = loaded.aligned(features, validation)
    assert a.tolist() == cache.eligible.tolist() and np.array_equal(b, cache.delta)
    perm = np.arange(len(cache.qa_ids))[::-1]
    loaded.qa_ids, loaded.eligible, loaded.delta = (
        loaded.qa_ids[perm],
        loaded.eligible[perm],
        loaded.delta[perm],
    )
    assert loaded.aligned(features, validation)[2] == contract
    with pytest.raises(FileExistsError):
        cache.save(path)


def test_cache_rejects_leakage_changed_labels_split_and_duplicate_ids(data):
    features, validation, frame = data
    cache = cache_for(data)
    bad = deepcopy(cache)
    bad.eligible[9], bad.delta[9] = True, 1
    with pytest.raises(ValueError, match="training emotion"):
        bad.aligned(features, validation)
    with pytest.raises(ValueError, match="different validation"):
        cache.aligned(features, ~validation)
    bad = deepcopy(features)
    bad.answers[1] = "B"
    with pytest.raises(ValueError, match="annotation identity"):
        cache.aligned(bad, validation)
    bad = deepcopy(cache)
    bad.qa_ids[0] = bad.qa_ids[1]
    with pytest.raises(ValueError, match="unique"):
        bad.aligned(features, validation)
    pairs = [{"qa_id": "q9", "multi_qa_id": "q8", "action": "secret", "manner": "secret"}]
    with pytest.raises(ValueError, match="training emotion"):
        build_targets(features, validation, pairs, lambda _: pytest.fail("Must not encode heldout"))


def fit(data, cache, weight, snapshots, *, resume=None, target="text"):
    features, validation, _ = data
    torch.manual_seed(42)
    return head._fit_shared_categories(
        features,
        validation,
        epochs=2,
        hyperparameters=head._sample_uniform_hyperparameters(points=1, seed=42)[0],
        batch_size=3,
        action_change=cache,
        action_change_weight=weight,
        action_change_target=target,
        resume_state=resume,
        epoch_callback=lambda state: snapshots.append(deepcopy(state)),
    )


def test_zero_weight_control_matches_original_training_exactly(data):
    plain, control = [], []
    a, _ = fit(data, None, 0, plain)
    b, _ = fit(data, cache_for(data), 0, control)
    for key, value in a["shared"]["state_dict"].items():
        assert torch.equal(value, b["shared"]["state_dict"][key])
    for key, value in plain[-1]["model_state"].items():
        assert torch.equal(value, control[-1]["model_state"][key])
    assert control[-1]["emotion_training"]["eligible_rows"] == 2
    assert control[-1]["emotion_training"]["weighted_auxiliary"] == 0


def test_auxiliary_updates_shared_layers_and_resumes_both_scorers_exactly(data):
    cache = cache_for(data)
    control, trained, resumed = [], [], []
    fit(data, cache, 0, control)
    heads, report = fit(data, cache, 0.1, trained)
    resumed_heads, resumed_report = fit(data, cache, 0.1, resumed, resume=trained[0])
    assert any(
        not torch.equal(value, control[-1]["model_state"][key])
        for key, value in trained[-1]["model_state"].items()
        if key.startswith("query_decoder.")
    )
    assert not torch.equal(
        trained[-1]["action_change_state"]["weight"], control[-1]["action_change_state"]["weight"]
    )
    for key, value in trained[-1]["model_state"].items():
        assert torch.equal(value, resumed[-1]["model_state"][key])
    for key, value in trained[-1]["action_change_state"].items():
        assert torch.equal(value, resumed[-1]["action_change_state"][key])
    for key, value in heads["shared"]["state_dict"].items():
        assert torch.equal(value, resumed_heads["shared"]["state_dict"][key])
    assert report == resumed_report
    assert all("change" not in key for key in heads["shared"]["state_dict"])
    head._load_saved_shared_head(heads["shared"])  # Existing inference loader, strict=True.
    with pytest.raises(ValueError, match="different action-change"):
        fit(data, cache, 0.2, [], resume=trained[0])
    with pytest.raises(ValueError, match="different action-change"):
        fit(data, cache, 0.1, [], resume=trained[0], target="fixed")
    changed = deepcopy(cache)
    changed.delta[changed.eligible] *= 2
    with pytest.raises(ValueError, match="different action-change"):
        fit(data, changed, 0.1, [], resume=trained[0])
