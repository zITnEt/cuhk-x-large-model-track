import argparse
import json
import os
import shutil
from pathlib import Path
from unittest import mock

import pytest
import torch
import numpy as np

import sys
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import train_marginal_cardinality_cv as script

def test_epochs_300():
    assert script.EPOCHS == 300

@mock.patch("train_marginal_cardinality_cv.git")
def test_folds_argument(mock_git):
    mock_git.return_value = "fake_commit"
    with mock.patch("train_marginal_cardinality_cv.stage._fit_shared_categories") as mock_fit, \
         mock.patch("train_marginal_cardinality_cv.stage._write_prediction_diagnostics") as mock_write, \
         mock.patch("train_marginal_cardinality_cv.stage._prediction_diagnostic_paths") as mock_paths, \
         mock.patch("torch.save"), \
         mock.patch("torch.load"), \
         mock.patch("train_marginal_cardinality_cv.atomic_checkpoint"), \
         mock.patch("train_marginal_cardinality_cv.atomic_json") as mock_json:
        
        fake_features = mock.MagicMock()
        fake_features.qa_ids = np.arange(4087)
        fake_features.modalities = ["vision"]
        
        fake_masks = [np.array([True]*10) for _ in range(5)]
        fake_config = {"hyperparameters": {}}
        
        args = argparse.Namespace(
            output=Path("fake_output_1"),
            folds="1,2,3",
            memory_fraction=1.0
        )
        args.output.mkdir(parents=True, exist_ok=True)
        
        mock_fit.return_value = ({"shared": {}}, {"validation_score": 0.0})
        mock_load = mock.patch("torch.load").start()
        mock_load.return_value = {"model_state": {}, "best_epoch": 1, "validation_report": {}, "provenance": fake_config}
        
        script.train(args, fake_features, fake_masks, fake_config, require_clean_git=False)
        assert mock_fit.call_count == 3
        
@mock.patch("train_marginal_cardinality_cv.git")
def test_seeds_and_folds(mock_git):
    with mock.patch("random.seed") as mock_seed, \
         mock.patch("train_marginal_cardinality_cv.stage._fit_shared_categories") as mock_fit, \
         mock.patch("train_marginal_cardinality_cv.stage._write_prediction_diagnostics") as mock_write, \
         mock.patch("train_marginal_cardinality_cv.stage._prediction_diagnostic_paths") as mock_paths, \
         mock.patch("train_marginal_cardinality_cv.atomic_checkpoint"), \
         mock.patch("train_marginal_cardinality_cv.atomic_json"), \
         mock.patch("torch.load"):
         
        mock_fit.return_value = ({"shared": {}}, {"validation_score": 0.0})
        fake_masks = [np.array([True]*10) for _ in range(5)]
        
        args1 = argparse.Namespace(output=Path("fake1"), folds="1,2,3", memory_fraction=1.0)
        args1.output.mkdir(parents=True, exist_ok=True)
        script.train(args1, mock.MagicMock(), fake_masks, {"hyperparameters": {}}, require_clean_git=False)
        assert mock_seed.call_args_list == [mock.call(42), mock.call(43), mock.call(44)]
        
        mock_seed.reset_mock()
        
        args2 = argparse.Namespace(output=Path("fake2"), folds="4,5", memory_fraction=1.0)
        args2.output.mkdir(parents=True, exist_ok=True)
        script.train(args2, mock.MagicMock(), fake_masks, {"hyperparameters": {}}, require_clean_git=False)
        assert mock_seed.call_args_list == [mock.call(45), mock.call(46)]

def test_finalize_only_refuses_incomplete():
    tmp_path = Path("fake_tmp_1")
    tmp_path.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(output=tmp_path, finalize_only=True)
    fake_config = {}
    with pytest.raises(RuntimeError, match="Fold 1 is incomplete"):
        script.finalize(args, mock.MagicMock(), fake_config)

def test_finalize_only_succeeds():
    tmp_path = Path("fake_tmp_2")
    tmp_path.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(output=tmp_path, finalize_only=True)
    fake_config = {}
    
    for fold in range(1, 6):
        d = tmp_path / f"fold_{fold}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps({"epochs_completed": 300}))
        (d / "best_model.pt").write_bytes(b"")
        
    with mock.patch("train_marginal_cardinality_cv.stage._prediction_diagnostic_paths") as mock_paths, \
         mock.patch("train_marginal_cardinality_cv.summarize_predictions") as mock_sum:
        
        mock_sum.return_value = {"acc": 1.0}
        
        def fake_diagnostic_paths(p):
            # p looks like fake_tmp_2/fold_1/best_model.pt
            fold_name = p.parent.name
            fold_idx = int(fold_name.split("_")[1])
            path = tmp_path / f"{fold_name}_preds.jsonl"
            
            # create predictions for this fold
            lines = []
            for i in range(1000 * (fold_idx - 1), min(1000 * fold_idx, 4087)):
                lines.append(json.dumps({"split": "validation", "qa_id": i}))
            path.write_text("\n".join(lines))
            return {"predictions": path}
            
        mock_paths.side_effect = fake_diagnostic_paths
        
        fake_features = mock.MagicMock()
        fake_features.qa_ids = np.arange(4087)
        
        script.finalize(args, fake_features, fake_config)
        
        assert (tmp_path / "oof_predictions.jsonl").exists()
        assert (tmp_path / "result.json").exists()
        assert json.loads((tmp_path / "progress.json").read_text())["status"] == "complete"
