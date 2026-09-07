import json
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest

from cuhkx.controlled_retrieval_experiment import parameter_report, prepare
from cuhkx.limu_search import sha256_file


def baseline_fixture(tmp_path):
    archive = tmp_path / "features.npz"
    np.savez(
        archive,
        qa_ids=np.array(["q0", "q1", "q2"]),
        paths=np.array(["HAU/user1/a", "HAU/user2/b", "HAU/user3/c"]),
    )
    manifest = {
        "seed": 42,
        "epochs": 100,
        "batch_size": 16,
        "features_sha256": sha256_file(archive),
        "folds": [{"subjects": [f"user{i + 1}"], "qa_ids": [f"q{i}"]} for i in range(3)],
        "trials": [
            {
                "id": 27,
                "worker": "laptop",
                "hyperparameters": {
                    "classification_learning_rate": 0.0001,
                    "multi_learning_rate": 0.0004,
                    "sequence_learning_rate": 0.0006,
                    "weight_decay": 0.011,
                    "dropout": 0.076,
                    "modality_dropout": 0.279,
                },
            }
        ],
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(manifest))
    return archive, path, manifest


def test_prepare_preserves_config27_and_never_trains(tmp_path):
    archive, baseline, original = baseline_fixture(tmp_path)
    output = tmp_path / "controlled"
    with patch("cuhkx.controlled_retrieval_experiment.subprocess.run") as subprocess_run:
        prepare(baseline, archive, output)
        subprocess_run.assert_not_called()
    manifest = json.loads((output / "manifest.json").read_text())
    for key in ("folds", "epochs", "seed", "batch_size", "features_sha256"):
        assert manifest[key] == original[key]
    assert len(manifest["trials"]) == 1
    expected = deepcopy(original["trials"][0]["hyperparameters"])
    expected["sequence_pairwise_loss_weight"] = 0.1
    assert manifest["trials"][0]["hyperparameters"] == expected
    assert manifest["head_format_version"] == 31
    assert all(
        sha256_file(output / "runtime/cuhkx" / name) == digest
        for name, digest in manifest["source_sha256"].items()
    )
    with pytest.raises(FileExistsError):
        prepare(baseline, archive, output)


def test_prepare_rejects_feature_change_and_fold_leakage(tmp_path):
    archive, baseline, manifest = baseline_fixture(tmp_path)
    manifest["features_sha256"] = "wrong"
    baseline.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Feature archive differs"):
        prepare(baseline, archive, tmp_path / "out")
    manifest["features_sha256"] = sha256_file(archive)
    manifest["folds"][0]["qa_ids"] = ["q1"]
    baseline.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fold identifiers"):
        prepare(baseline, archive, tmp_path / "out")


def test_parameter_accounting():
    report = parameter_report()
    assert report["format30_parameters"] == 9_533_063
    assert report["unique_cross_attention_per_block"] == 4
    assert report["unique_cross_attention_total"] == 8
    assert (
        report["format31_parameters"] - report["format30_parameters"]
        == report["cardinality_parameter_increase"] - report["attention_parameter_reduction"]
    )
