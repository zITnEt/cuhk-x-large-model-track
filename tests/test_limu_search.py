import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cuhkx import limu_search as search
from cuhkx import stage2_head as head
from cuhkx.limu_features import IMU_ENCODER, PACKED_DIM, QUALITY_START
from cuhkx.limu_search import ACTIVE_HYPERPARAMETERS, select_winner
from cuhkx.stage2 import STAGE2_MULTIMODAL_MODALITIES


def test_epoch_resume_reproduces_uninterrupted_training(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(head, "MIST_HIDDEN_DIMENSION", 16)
    rng = np.random.default_rng(6)
    video = rng.normal(size=(8, 6, 2, 512)).astype(np.float32)
    video[:, 4, :, QUALITY_START:] = 0
    video[:, 4, :, QUALITY_START:PACKED_DIM:2] = 1
    targets = np.eye(4, dtype=np.float32)[np.arange(8) % 4]
    features = head.FeatureSet(
        qa_ids=np.asarray([str(i) for i in range(8)]),
        paths=np.asarray([f"HAU/user{i + 1}/clip" for i in range(8)]),
        categories=np.asarray(["single"] * 8),
        answers=np.asarray(list("ABCDABCD")),
        video=video,
        modality_mask=np.ones((8, 6), dtype=bool),
        text=rng.normal(size=(8, 4, 512)).astype(np.float32),
        multi_text=np.zeros((8, 15, 512)),
        sequence_text=np.zeros((8, 24, 512)),
        option_mask=np.ones((8, 4), dtype=bool),
        targets=targets,
        windows=2,
        window_counts=np.full(8, 2),
        default_windows=2,
        temporal_windows=2,
        modalities=STAGE2_MULTIMODAL_MODALITIES,
        imu_encoder=IMU_ENCODER,
    )
    validation = np.asarray([False] * 6 + [True] * 2)
    params = head._sample_uniform_hyperparameters(points=1, seed=42)[0]
    params = {key: params[key] for key in ACTIVE_HYPERPARAMETERS}
    snapshots = []
    torch.manual_seed(42)
    original, report = head._fit_shared_categories(
        features,
        validation,
        epochs=3,
        hyperparameters=params,
        batch_size=2,
        epoch_callback=lambda state: snapshots.append(deepcopy(state)),
    )
    resumed_snapshots = []
    torch.manual_seed(111)  # RNG restoration must undo this different initialization.
    resumed, resumed_report = head._fit_shared_categories(
        features,
        validation,
        epochs=3,
        hyperparameters=params,
        batch_size=2,
        resume_state=snapshots[0],
        epoch_callback=lambda state: resumed_snapshots.append(deepcopy(state)),
    )
    assert report == resumed_report
    assert resumed["shared"]["epochs_trained"] == 3
    for key, value in original["shared"]["state_dict"].items():
        torch.testing.assert_close(value, resumed["shared"]["state_dict"][key], rtol=0, atol=0)
    for key, value in snapshots[-1]["model_state"].items():
        torch.testing.assert_close(value, resumed_snapshots[-1]["model_state"][key], rtol=0, atol=0)


def test_search_cannot_choose_winner_until_all_fifty_trials_exist(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"experiment_id": "test"}')
    with pytest.raises(ValueError, match="all 50 trials"):
        select_winner(manifest, [tmp_path], tmp_path / "result")


def test_default_manifest_is_five_fold_no_temporal_and_evenly_distributed(tmp_path):
    subjects = [f"user{index}" for index in range(1, 19)]
    paths = np.asarray(
        [f"HAU/{subject}/clip{row}" for subject in subjects for row in range(2)]
    )
    cache = tmp_path / "metadata.npz"
    np.savez(
        cache,
        split="train",
        imu_encoder=IMU_ENCODER,
        imu_contract="test-contract",
        paths=paths,
        qa_ids=np.asarray([f"q{index}" for index in range(len(paths))]),
        categories=np.asarray(["single"] * len(paths)),
    )

    manifest = search.prepare_manifest(
        cache, tmp_path / "manifest.json", seed=7, sequence_decoder="ctc"
    )

    assert manifest["folds"] == 5
    assert manifest["max_epochs"] == 200
    assert manifest["patience"] == 30
    assert manifest["final_training_mode"] == "fresh"
    assert manifest["window_temporal_encoders"] == 0
    assert manifest["visual_temporal_encoder"] == "none"
    assert [trial["trial"] for trial in manifest["trials"] if trial["worker"] == "laptop"] == list(
        range(1, 26)
    )
    assert [trial["trial"] for trial in manifest["trials"] if trial["worker"] == "kaggle"] == list(
        range(26, 51)
    )
    fold_subjects = [set(items) for items in manifest["fold_subjects"]]
    assert set.union(*fold_subjects) == set(subjects)
    assert all(
        left.isdisjoint(right)
        for index, left in enumerate(fold_subjects)
        for right in fold_subjects[index + 1 :]
    )
    validation_ids = [qa_id for fold in manifest["validation_qa_ids_by_fold"] for qa_id in fold]
    assert sorted(validation_ids) == sorted(f"q{index}" for index in range(len(paths)))
    assert len({json.dumps(t["hyperparameters"], sort_keys=True) for t in manifest["trials"]}) == 50


def test_cv_checkpoint_aggregates_all_folds_and_rejects_temporal_architecture():
    manifest = {
        "experiment_id": "cv-test",
        "features_sha256": "features",
        "source_sha256": {},
        "imu_contract": "contract",
        "skeleton_encoder": "handcrafted",
        "skeleton_contract": "",
        "epochs_per_trial": 200,
        "max_epochs": 200,
        "patience": 30,
        "folds": 5,
        "batch_size": 32,
        "seed": 42,
        "sequence_decoder": "ctc",
        "final_training_mode": "fresh",
        "fold_subjects": [[f"user{fold}"] for fold in range(1, 6)],
        "training_subjects_by_fold": [["others"] for _ in range(5)],
        "trials": [{"hyperparameters": {"lr": 0.1}}],
    }
    architecture = {
        "sequence_decoder": "ctc",
        "temporal_encoder_layers": 0,
        "visual_temporal_encoder": "none",
    }
    fold_heads = [
        {"shared": {
            "architecture": dict(architecture),
            "visual_temporal_encoder": "none",
            "visual_temporal_encoder_contract": None,
            "best_epoch": fold + 1,
            "epochs_trained": 31 + fold,
        }}
        for fold in range(5)
    ]
    fold_reports = [
        {"single": {
            "validation_rows": fold + 1,
            "validation_exact_accuracy": fold / 4,
            "best_epoch": fold + 1,
            "epochs_trained": 31 + fold,
        }}
        for fold in range(5)
    ]
    features = SimpleNamespace(
        video=np.zeros((15, 6, 2, 8)),
        modalities=("a", "b", "c", "d", "e", "f"),
        imu_encoder=IMU_ENCODER,
        imu_contract="contract",
        skeleton_encoder="handcrafted",
        skeleton_contract="",
        radar_encoder="none",
        radar_contract="",
        default_windows=2,
        temporal_windows=2,
    )
    checkpoint = search._cross_validation_checkpoint(
        features,
        manifest,
        {"trial": 1, "hyperparameters": {"lr": 0.1}},
        fold_heads,
        fold_reports,
    )

    search.validate_completed(checkpoint, manifest)
    assert checkpoint["training_mode"] == "cross_validation"
    assert "heads" not in checkpoint
    assert len(checkpoint["fold_heads"]) == 5
    assert checkpoint["training_protocol"]["window_temporal_encoders"] == 0
    checkpoint["fold_heads"][0]["shared"]["architecture"]["temporal_encoder_layers"] = 1
    with pytest.raises(ValueError, match="decoder or calibration protocol"):
        search.validate_completed(checkpoint, manifest)


def test_selection_compares_all_fifty_workers_and_rejects_duplicates(tmp_path):
    manifest = {
        "experiment_id": "test",
        "features_sha256": "features",
        "source_sha256": {},
        "imu_contract": "contract",
        "epochs_per_trial": 100,
        "continuation_epochs": 200,
        "batch_size": 32,
        "seed": 42,
        "trials": [{"hyperparameters": {"lr": trial / 10000}} for trial in range(1, 51)],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    workers = [tmp_path / "laptop", tmp_path / "kaggle"]
    for worker in workers:
        worker.mkdir()
    for trial in range(1, 51):
        checkpoint = {
            "experiment_id": "test",
            "features_sha256": "features",
            "source_sha256": {},
            "imu_contract": "contract",
            "epochs_trained": 100,
            "phase": "search",
            "format_version": head.HEAD_FORMAT_VERSION,
            "batch_size": 32,
            "seed": 42,
            "search": {
                "best_trial": trial,
                "best_hyperparameters": manifest["trials"][trial - 1]["hyperparameters"],
                "best_weighted_validation_accuracy": 0.8 if trial in (12, 37) else 0.5,
                "best_macro_validation_accuracy": 0.7 if trial == 37 else 0.6,
            },
        }
        torch.save(checkpoint, workers[int(trial > 25)] / f"trial_{trial:02d}.pt")
    torch.save({"not": "a final trial"}, workers[0] / "trial_01_fold_1.pt")
    output = tmp_path / "selected"
    select_winner(manifest_path, workers, output)
    assert json.loads((output / "search_ranking.json").read_text())["winner"]["trial"] == 37
    assert torch.load(output / "search_winner.pt", weights_only=True)["search"]["best_trial"] == 37
    with pytest.raises(ValueError, match="Duplicate"):
        select_winner(manifest_path, [*workers, workers[0]], output)
