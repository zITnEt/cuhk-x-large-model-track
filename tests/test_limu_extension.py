import json

import pytest
import torch

from cuhkx.limu_extension import (
    NEW_COUNTS,
    SAMPLING_SEEDS,
    build_manifest,
    select_extension_winner,
    signature,
    validate_relationship,
)
from cuhkx.limu_search import ACTIVE_HYPERPARAMETERS, atomic_json, sha256_file
from cuhkx.stage2_head import HEAD_FORMAT_VERSION, _sample_uniform_hyperparameters


def parent_manifest():
    points = _sample_uniform_hyperparameters(points=50, seed=42)
    return {
        "format": 1,
        "head_format": HEAD_FORMAT_VERSION,
        "experiment_id": "parent",
        "seed": 42,
        "epochs_per_trial": 100,
        "continuation_epochs": 200,
        "batch_size": 32,
        "features_sha256": "features",
        "imu_contract": "contract",
        "source_sha256": {},
        "questions": 100,
        "validation_qa_ids": ["held_out"],
        "training_subjects": ["train_subject"],
        "validation_subjects": ["validation_subject"],
        "trials": [
            {
                "trial": i + 1,
                "worker": "laptop" if i < 25 else "kaggle",
                "hyperparameters": {key: point[key] for key in ACTIVE_HYPERPARAMETERS},
            }
            for i, point in enumerate(points)
        ],
    }


def checkpoint(manifest, trial, winner):
    return {
        "experiment_id": manifest["experiment_id"],
        "features_sha256": manifest["features_sha256"],
        "source_sha256": manifest["source_sha256"],
        "imu_contract": manifest["imu_contract"],
        "epochs_trained": 100,
        "phase": "search",
        "format_version": HEAD_FORMAT_VERSION,
        "batch_size": 32,
        "seed": 42,
        "search": {
            "best_trial": trial,
            "best_hyperparameters": manifest["trials"][trial - 1]["hyperparameters"],
            "best_weighted_validation_accuracy": 0.9 if trial == winner else 0.5,
            "best_macro_validation_accuracy": 0.8 if trial == winner else 0.4,
        },
    }


def setup_search(tmp_path, winner=18):
    parent_run, child_run = tmp_path / "original", tmp_path / "extension"
    (parent_run / "laptop").mkdir(parents=True)
    parent = parent_manifest()
    parent_path = parent_run / "limu9_experiment.json"
    atomic_json(parent_path, parent)
    hashes = {}
    for trial in range(1, 26):
        path = parent_run / "laptop" / f"trial_{trial:02d}.pt"
        torch.save(checkpoint(parent, trial, winner), path)
        hashes[str(trial)] = sha256_file(path)
    child = build_manifest(parent, sha256_file(parent_path), hashes)
    atomic_json(child_run / "limu9_experiment.json", child)
    return parent_run, child_run, parent, child


def test_new_batches_have_distinct_seeds_and_no_repeated_points(tmp_path):
    parent_run, _, parent, child = setup_search(tmp_path)
    validate_relationship(parent, child, parent_run / "limu9_experiment.json")
    assert child["sampling_seeds"] == SAMPLING_SEEDS
    assert len(set(SAMPLING_SEEDS.values()) | {42}) == 3
    assert child["seed"] == parent["seed"] == 42
    assert child["validation_qa_ids"] == parent["validation_qa_ids"]
    assert child["source_sha256"] == parent["source_sha256"]
    assert child["epochs_per_trial"] == 100
    assert child["continuation_epochs"] == 200
    for worker, count in NEW_COUNTS.items():
        assert len([t for t in child["trials"] if t["worker"] == worker]) == count
    original = {signature(t["hyperparameters"]) for t in parent["trials"]}
    added = {signature(t["hyperparameters"]) for t in child["trials"][25:]}
    assert len(added) == 25 and not original.intersection(added)
    assert len({signature(t["hyperparameters"]) for t in child["trials"]}) == 50
    assert [t["trial"] for t in child["trials"] if t["worker"] == "laptop"] == list(range(26, 38))
    assert [t["trial"] for t in child["trials"] if t["worker"] == "kaggle"] == list(range(38, 51))
    assert (
        build_manifest(parent, child["parent_manifest_sha256"], child["parent_checkpoint_sha256"])
        == child
    )


@pytest.mark.parametrize("winner", [18, 30, 45])
def test_combined_selection_requires_all_50_and_preserves_winner_provenance(tmp_path, winner):
    parent_run, child_run, parent, child = setup_search(tmp_path, winner)
    output = child_run / "final"
    with pytest.raises(ValueError, match="all 50"):
        select_extension_winner(parent_run, child_run, output)
    assert not output.exists()
    for trial in child["trials"][25:]:
        directory = child_run / trial["worker"]
        directory.mkdir(exist_ok=True)
        torch.save(
            checkpoint(child, trial["trial"], winner), directory / f"trial_{trial['trial']:02d}.pt"
        )
    select_extension_winner(parent_run, child_run, output)
    selected = torch.load(output / "search_winner.pt", weights_only=True)
    expected = parent if winner <= 25 else child
    assert selected["search"]["best_trial"] == winner
    assert selected["experiment_id"] == expected["experiment_id"]
    assert json.loads((output / "winner_manifest.json").read_text()) == expected
    assert len(json.loads((output / "search_ranking.json").read_text())["ranking"]) == 50
    # A valid but modified old checkpoint must fail its recorded provenance hash.
    path = parent_run / "laptop/trial_01.pt"
    changed = torch.load(path, weights_only=True)
    changed["unexpected_change"] = True
    torch.save(changed, path)
    with pytest.raises(ValueError, match="checkpoint 1 changed"):
        select_extension_winner(parent_run, child_run, output)


def test_sampling_refuses_duplicates_instead_of_scheduling_them(tmp_path, monkeypatch):
    from cuhkx import limu_extension

    _, _, parent, child = setup_search(tmp_path)
    repeated = parent["trials"][0]["hyperparameters"]
    monkeypatch.setattr(
        limu_extension, "_sample_uniform_hyperparameters", lambda **kwargs: [repeated] * 256
    )
    with pytest.raises(ValueError, match="Insufficient distinct"):
        build_manifest(parent, child["parent_manifest_sha256"], child["parent_checkpoint_sha256"])


@pytest.mark.parametrize("winner", [18, 26])
def test_explicit_stopped_search_preserves_best_available_checkpoint(tmp_path, winner):
    parent_run, child_run, parent, child = setup_search(tmp_path, winner)
    (child_run / "laptop").mkdir()
    torch.save(checkpoint(child, 26, winner), child_run / "laptop/trial_26.pt")
    stop = {
        "experiment_id": child["experiment_id"],
        "user_authorized_stop": True,
        "local_status": "stopped",
        "kaggle_status": "CANCEL_ACKNOWLEDGED",
        "completed_local_trials": list(range(1, 27)),
        "kaggle_completed_observed": [{
            "experiment_id": child["experiment_id"], "trial": 38, "epoch": 100,
            "best_validation_accuracy": 0.6,
        }],
        "interrupted_trials": [{"trial": 27, "best_validation_accuracy": 0.7}],
    }
    atomic_json(child_run / "search_stop.json", stop)
    output = child_run / "final"
    with pytest.raises(ValueError, match="all 50"):
        select_extension_winner(parent_run, child_run, output)
    select_extension_winner(parent_run, child_run, output, stopped_search=True)
    ranking = json.loads((output / "search_ranking.json").read_text())
    assert ranking["winner"]["trial"] == winner
    assert ranking["completed_checkpoints_validated"] == 26
    assert ranking["completed_trials_observed"] == 27
    assert ranking["selection_mode"] == "user_stopped_search"
    assert json.loads((output / "winner_manifest.json").read_text()) == (
        parent if winner == 18 else child
    )
    stop["kaggle_completed_observed"][0]["best_validation_accuracy"] = 0.95
    atomic_json(child_run / "search_stop.json", stop)
    with pytest.raises(ValueError, match="Retrieve the competitive"):
        select_extension_winner(parent_run, child_run, output, stopped_search=True)
    stop["kaggle_completed_observed"][0]["best_validation_accuracy"] = 0.6
    stop["interrupted_trials"][0]["best_validation_accuracy"] = 0.95
    atomic_json(child_run / "search_stop.json", stop)
    with pytest.raises(ValueError, match="interrupted trial may be best"):
        select_extension_winner(parent_run, child_run, output, stopped_search=True)
    stop["local_status"] = "running"
    atomic_json(child_run / "search_stop.json", stop)
    with pytest.raises(ValueError, match="recorded user stop request"):
        select_extension_winner(parent_run, child_run, output, stopped_search=True)
