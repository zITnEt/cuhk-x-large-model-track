from copy import deepcopy
from dataclasses import fields
from itertools import groupby, product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from cuhkx import limu_search as search
from cuhkx import stage2_head as head
from cuhkx.limu_features import IMU_ENCODER
from cuhkx.multi_calibration import fit_multi_temperatures, temperature_pair
from cuhkx.sequence_ctc import sequence_ctc_loss, sequence_ctc_permutation_scores
from cuhkx.stage2 import SEQUENCE_PERMUTATIONS, STAGE2_MODALITIES


@pytest.fixture(autouse=True)
def small_cpu_models(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(head, "MIST_HIDDEN_DIMENSION", 16)
    torch.set_num_threads(2)


def test_ctc_scores_match_exhaustive_path_sum_and_gold_loss():
    torch.manual_seed(8)
    logits = torch.randn(1, 6, 5, dtype=torch.float64, requires_grad=True)
    probabilities = logits.detach().softmax(-1)[0].numpy()
    expected = np.zeros(24)
    orders = list(SEQUENCE_PERMUTATIONS)
    for path in product(range(5), repeat=6):
        collapsed = tuple(action for action, _ in groupby(path) if action != 4)
        if collapsed in orders:
            expected[orders.index(collapsed)] += np.prod(probabilities[np.arange(6), path])
    scores = sequence_ctc_permutation_scores(logits)
    np.testing.assert_allclose(scores.detach().exp()[0], expected, rtol=1e-10)
    loss = sequence_ctc_loss(logits, torch.tensor([7]))
    assert torch.allclose(loss, -scores[0, 7])
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_ctc_reversal_relabeling_and_blank_gaps():
    order = (2, 0, 3, 1)
    path = [4, 2, 2, 4, 0, 0, 4, 3, 4, 1, 1, 4]
    logits = torch.full((1, len(path), 5), -10.0)
    logits[0, torch.arange(len(path)), path] = 10
    orders = list(SEQUENCE_PERMUTATIONS)
    scores = sequence_ctc_permutation_scores(logits)
    assert scores.argmax().item() == orders.index(order)
    reversed_scores = sequence_ctc_permutation_scores(logits.flip(1))
    assert torch.allclose(reversed_scores[:, head.SEQUENCE_REVERSE_INDEX], scores, atol=1e-4)
    reorder = [2, 0, 3, 1]
    remap = [orders.index(tuple(reorder.index(action) for action in item)) for item in orders]
    relabeled = sequence_ctc_permutation_scores(logits[:, :, reorder + [4]])
    assert torch.allclose(relabeled[:, remap], scores, atol=1e-4)
    with pytest.raises(ValueError, match="four windows"):
        sequence_ctc_permutation_scores(logits[:, :3])
    with pytest.raises(ValueError, match="indices"):
        sequence_ctc_loss(logits, torch.tensor([24]))


def test_ctc_shared_gradients_option_equivariance_and_legacy_roundtrip(tmp_path):
    config = dict(input_dimension=8, modalities=2, hidden_dimension=8, heads=2,
                  iterations=1, temporal_encoder_layers=0, dropout=0.0)
    torch.manual_seed(5)
    legacy = head.SharedCategoryMISTHead(**config).eval()
    torch.manual_seed(5)
    ctc = head.SharedCategoryMISTHead(**config, sequence_decoder="ctc").eval()
    for key, value in legacy.state_dict().items():
        assert torch.equal(value, ctc.state_dict()[key])
    video, text = torch.randn(2, 2, 8, 8), torch.randn(2, 4, 8)
    mask = torch.ones(2, 2, dtype=torch.bool)
    scores = ctc.forward_sequence(video, text, mask)
    reordered = ctc.forward_sequence(video, text[:, [2, 0, 3, 1]], mask)
    assert torch.allclose(reordered, scores[:, :, [2, 0, 3, 1, 4]], atol=1e-6)
    sequence_ctc_loss(scores, torch.tensor([0, 23])).backward()
    assert not any("temporal_encoder" in name for name, _ in ctc.named_parameters())
    for prefix in ("query_decoder.", "sequence_blank_scorer."):
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for name, p in ctc.named_parameters() if name.startswith(prefix))
    for model in (legacy, ctc):
        saved = {"decoder": "shared_category_mist", "architecture": model.config,
                 "state_dict": model.state_dict()}
        path = tmp_path / f"{model.sequence_decoder}.pt"
        torch.save(saved, path)
        restored = head._load_saved_shared_head(torch.load(path, weights_only=True))
        assert torch.equal(model.forward_sequence(video, text, mask),
                           restored.forward_sequence(video, text, mask))

    historical = head.SharedCategoryMISTHead(
        **config, independent_visual_projections=False
    ).eval()
    historical_architecture = dict(historical.config)
    historical_architecture.pop("independent_visual_projections")
    restored_historical = head._load_saved_shared_head(
        {
            "decoder": "shared_category_mist",
            "architecture": historical_architecture,
            "state_dict": historical.state_dict(),
        }
    )
    assert restored_historical.independent_visual_projections is False
    assert torch.equal(
        historical.forward_sequence(video, text, mask),
        restored_historical.forward_sequence(video, text, mask),
    )


def test_two_temperatures_preserve_normalization_and_can_change_map():
    options = torch.tensor([[10.0, 8.0, -10.0, -10.0]])
    counts = torch.tensor([[0.2, 0.0, -10.0, -10.0]])
    before = head._multi_set_log_probabilities(options, counts)
    after = head._multi_set_log_probabilities(options, counts / 20)
    assert before.argmax() != after.argmax()
    assert after.exp().sum() == pytest.approx(1.0)
    for size in range(1, 5):
        marginal = after.exp()[:, head.MULTI_SUBSET_SIZES == size].sum()
        assert marginal == pytest.approx((counts / 20).softmax(1)[0, size - 1].item())
    np.testing.assert_allclose(
        after.numpy()[0], head._numpy_multi_set_log_probabilities(
            options.numpy()[0], counts.numpy()[0] / 20
        ), atol=2e-6,
    )


def test_calibration_fit_is_detached_bounded_and_improves_overconfident_nll():
    torch.manual_seed(17)
    options = (8 * torch.randn(50, 4)).requires_grad_()
    counts = (8 * torch.randn(50, 4)).requires_grad_()
    labels = torch.arange(50) % 15
    calibration = fit_multi_temperatures(options, counts, labels)
    assert calibration["fit_nll_after"] < calibration["fit_nll_before"]
    assert all(0.05 <= temp <= 20.00001 for temp in temperature_pair(calibration))
    assert options.grad is None and counts.grad is None
    assert temperature_pair(None) == (1, 1)
    for value in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and positive"):
            temperature_pair({**calibration, "count_temperature": value})


def _features():
    rng = np.random.default_rng(9)
    n, dim, windows = 18, 8, 8
    return head.FeatureSet(
        qa_ids=np.asarray([f"q{i}" for i in range(n)]),
        paths=np.asarray([f"HAU/user{i // 3 + 1}/clip" for i in range(n)]),
        categories=np.asarray(["multi", "sequence", "single"] * 6),
        answers=np.asarray(["AB", "DCBA", "A"] * 6),
        video=rng.normal(size=(n, 4, windows, dim)).astype(np.float32),
        modality_mask=np.ones((n, 4), dtype=bool),
        text=rng.normal(size=(n, 4, dim)).astype(np.float32),
        multi_text=np.zeros((n, 15, dim)), sequence_text=np.zeros((n, 24, dim)),
        option_mask=np.ones((n, 4), dtype=bool), targets=np.tile([1, 1, 0, 0], (n, 1)),
        windows=windows, window_counts=np.full(n, windows), default_windows=windows,
        temporal_windows=windows, modalities=STAGE2_MODALITIES,
    )


def test_subject_reservation_rejects_leakage():
    features = _features()
    validation = np.array([False] * 15 + [True] * 3)
    with pytest.raises(ValueError, match="overlap"):
        head._calibration_subject_mask(features, validation, ("user6",))
    with pytest.raises(ValueError, match="absent"):
        head._calibration_subject_mask(features, validation, ("user99",))
    mask = head._calibration_subject_mask(features, validation, ("user1",))
    assert mask.sum() == 3  # Every category for this subject is excluded, not just multi.


def test_ctc_training_resume_and_calibrated_checkpoint_inference(tmp_path, monkeypatch):
    features = _features()
    validation = head.subject_validation_mask(features.paths, seed=7)
    params = head._sample_uniform_hyperparameters(points=1, seed=7)[0]
    snapshots = []
    torch.manual_seed(7)
    trained, report = head._fit_shared_categories(
        features, validation, epochs=2, hyperparameters=params, batch_size=3,
        sequence_decoder="ctc", epoch_callback=lambda state: snapshots.append(deepcopy(state)),
    )
    resumed, resumed_report = head._fit_shared_categories(
        features, validation, epochs=2, hyperparameters=params, batch_size=3,
        sequence_decoder="ctc", resume_state=snapshots[0],
    )
    assert report == resumed_report
    assert report["sequence"]["decoder"] == "shared_query_decoder_ctc"
    for key, value in trained["shared"]["state_dict"].items():
        assert torch.equal(value, resumed["shared"]["state_dict"][key])
    with pytest.raises(ValueError, match="different sequence decoder"):
        head._fit_shared_categories(features, validation, epochs=2, hyperparameters=params,
                                    resume_state=snapshots[0])

    cache = tmp_path / "features.npz"
    np.savez_compressed(cache, format_version=head.FEATURE_FORMAT_VERSION,
                        **{field.name: getattr(features, field.name) for field in fields(features)})
    reserved = head.subject_from_path(features.paths[~validation][0])
    output = tmp_path / "ctc_calibrated.pt"
    head.train_heads(cache, output=output, epochs=1, search_points=1, seed=7,
                     folds=1, sequence_decoder="ctc", multi_calibration_subjects=(reserved,))
    checkpoint = torch.load(output, weights_only=True)
    partition = checkpoint["calibration_partition"]
    assert reserved not in partition["training_subjects"] + partition["validation_subjects"]
    assert partition["calibration_subjects"] == [reserved]
    saved = checkpoint["heads"]["shared"]
    model = head._load_saved_shared_head(saved)
    video, text, mask = features.video[0], features.text[0], features.modality_mask[0]
    with torch.no_grad():
        raw_o, raw_c = model.forward_multi(torch.tensor(video[None]), torch.tensor(text[None]),
                                           torch.tensor(mask[None]))
    actual_o, actual_c = head._apply_saved_shared_multi(video, text, mask, model)
    option_t, count_t = temperature_pair(saved["multi_calibration"])
    np.testing.assert_allclose(actual_o, raw_o[0].numpy() / option_t)
    np.testing.assert_allclose(actual_c, raw_c[0].numpy() / count_t)
    assert checkpoint["uncalibrated_selection_report"]["sequence"]["decoder"].endswith("ctc")

    # Exercise the actual inference router and submission validation, not only helpers.
    table = pd.DataFrame({"qa_id": features.qa_ids, "category": features.categories,
                          **{letter: [letter] * len(features.qa_ids) for letter in "ABCD"}})
    sample = pd.DataFrame({"qa_id": features.qa_ids, "answer": [""] * len(features.qa_ids)})
    monkeypatch.setattr(head, "discover_dataset", lambda _: None)
    monkeypatch.setattr(head, "load_tables", lambda _: (table, table, sample))
    submission = tmp_path / "predictions.csv"
    head.build_predictions(cache, output, output=submission)
    predictions = pd.read_csv(submission)
    for row in np.flatnonzero(features.categories == "sequence"):
        windows = head.normalize_features(features.video[row])
        queries = head.normalize_features(features.text[row])
        logits = head._apply_saved_shared_sequence(
            windows, queries, features.modality_mask[row], model
        )
        expected = head.SEQUENCE_PERMUTATION_LABELS[int(sequence_ctc_permutation_scores(
            torch.tensor(logits[None])
        ).argmax())]
        assert predictions.iloc[row]["answer"] == expected
    for row in np.flatnonzero(features.categories == "multi"):
        options, counts = head._apply_saved_shared_multi(
            head.normalize_features(features.video[row]),
            head.normalize_features(features.text[row]), features.modality_mask[row], model,
        )
        assert predictions.iloc[row]["answer"] == head._decode_multi_set(options, counts)


def test_distributed_trials_are_disjoint_reserve_subjects_and_finalize_fresh(tmp_path, monkeypatch):
    features = _features()
    validation = head.subject_validation_mask(features.paths, seed=7)
    reserved = head.subject_from_path(features.paths[~validation][0])
    cache = tmp_path / "metadata.npz"
    np.savez(cache, split="train", imu_encoder=IMU_ENCODER, imu_contract="",
             paths=features.paths, qa_ids=features.qa_ids, categories=features.categories)
    manifest_path = tmp_path / "manifest.json"
    manifest = search.prepare_manifest(
        cache,
        manifest_path,
        seed=7,
        sequence_decoder="ctc",
        calibration_subjects=(reserved,),
        final_training_mode="fresh",
        folds=1,
        max_epochs=100,
    )
    laptop = [t for t in manifest["trials"] if t["worker"] == "laptop"]
    kaggle = [t for t in manifest["trials"] if t["worker"] == "kaggle"]
    assert [t["trial"] for t in laptop] == list(range(1, 26))
    assert [t["trial"] for t in kaggle] == list(range(26, 51))
    assert len({tuple(t["hyperparameters"].values()) for t in manifest["trials"]}) == 50
    assert all(len(t["hyperparameters"]) == 4 for t in manifest["trials"])
    assert reserved not in manifest["training_subjects"] + manifest["validation_subjects"]
    calls, calibrations = [], []

    def fit(selected, validation, **kwargs):
        assert not set(selected.qa_ids) & set(manifest["calibration_qa_ids"])
        assert kwargs["sequence_decoder"] == "ctc"
        calls.append(kwargs)
        return {"shared": {"state_dict": {"dummy": torch.tensor(1.0)}, "best_epoch": 1,
                           "architecture": {"sequence_decoder": "ctc",
                                            "temporal_encoder_layers": 0,
                                            "visual_temporal_encoder": "none"},
                           "visual_temporal_encoder": "none",
                           "visual_temporal_encoder_contract": None,
                           "epochs_trained": kwargs["epochs"]}}, {
            "multi": {"validation_rows": int(validation.sum()), "validation_exact_accuracy": 0.5},
        }

    def calibrate(saved, calibration, selected, validation, report):
        calibrations.append(calibration.qa_ids.tolist())
        saved["multi_calibration"] = {"subjects": [reserved]}

    monkeypatch.setattr(search, "FeatureSet", SimpleNamespace(load=lambda _: features))
    monkeypatch.setattr(search, "_fit_shared_categories", fit)
    monkeypatch.setattr(search, "_calibrate_shared_multi", calibrate)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock GPU")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    output = tmp_path / "laptop"
    search.run_search(cache, manifest_path, output, worker="laptop")
    assert len(calls) == 25 and all(call["epochs"] == 100 for call in calls)
    assert not calibrations
    final = tmp_path / "final"
    search.run_search(cache, manifest_path, final, worker="laptop", winner=output / "trial_01.pt")
    assert calls[-1]["epochs"] == 200 and calls[-1]["initial_state_dict"] is None
    assert calibrations == [manifest["calibration_qa_ids"]]
    checkpoint = torch.load(final / "final_200e.pt", weights_only=True)
    search.validate_completed(checkpoint, manifest, phase="continuation")
