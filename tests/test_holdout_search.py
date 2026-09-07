import json

import numpy as np
import pytest

from cuhkx.holdout_search import holdout_split, sample_trials, select_winner
from cuhkx.stage2_head import subject_from_path


def test_split_preserves_subjects_and_recordings():
    paths = np.array([f"HAU/user{i}/a" for i in range(5) for _ in range(4)])
    categories = np.array(["single", "multi", "sequence", "emotion"] * 5)
    mask = holdout_split(paths, categories)
    assert mask.sum() == 4
    assert not set(paths[mask]) & set(paths[~mask])
    assert not {subject_from_path(p) for p in paths[mask]} & {
        subject_from_path(p) for p in paths[~mask]
    }
    assert set(categories[mask]) == set(categories)
    np.testing.assert_array_equal(mask, holdout_split(paths, categories))


def test_fifty_unique_points_and_disjoint_workers():
    trials = sample_trials()
    assert trials == sample_trials()
    assert len({json.dumps(t["hyperparameters"], sort_keys=True) for t in trials}) == 50
    for worker in ("laptop", "kaggle"):
        assert sum(t["worker"] == worker for t in trials) == 25


def test_refit_requires_all_fifty_and_checks_provenance(tmp_path):
    manifest = {"trials": sample_trials(), "epochs": 100, "split": {"validation_rows": 817}}
    with pytest.raises(ValueError, match="all 50"):
        select_winner(manifest, tmp_path, "hash")
    for trial in manifest["trials"]:
        root = tmp_path / trial["worker"] / f"trial_{trial['id']:02d}"
        root.mkdir(parents=True)
        result = {
            "trial": trial,
            "manifest_sha256": "hash",
            "epochs_completed": 100,
            "statistics": {"validation": {"rows": 817, "accuracy": trial["id"] / 100, "nll": 1}},
        }
        (root / "result.json").write_text(json.dumps(result))
    assert select_winner(manifest, tmp_path, "hash")["trial"]["id"] == 50
    with pytest.raises(ValueError, match="provenance"):
        select_winner(manifest, tmp_path, "different-hash")
    result["epochs_completed"] = 99
    (root / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="provenance"):
        select_winner(manifest, tmp_path, "hash")
