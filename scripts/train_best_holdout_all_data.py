"""Refit the best completed Format31 holdout trial on every labeled question.

This deliberately permits an interrupted hyperparameter campaign: selection is
made only among the completed 100-epoch trials and is recorded in the output.
It does not claim that the incomplete campaign exhausted its planned 50 points.
"""

from __future__ import annotations

import json
import importlib
from pathlib import Path

import numpy as np
import torch

try:
    from scripts.holdout_streaming import install_streaming
except ModuleNotFoundError:  # Direct `python scripts/...` execution.
    from holdout_streaming import install_streaming

from cuhkx.hierarchical_cv_search import source_hashes, summarize_predictions
from cuhkx.limu_search import atomic_checkpoint, atomic_json, sha256_file
from cuhkx.stage2_head import (
    HEAD_FORMAT_VERSION,
    FeatureSet,
    _fit_shared_categories,
    _prediction_diagnostic_paths,
    _write_prediction_diagnostics,
    build_predictions,
)


PROJECT = Path(__file__).resolve().parents[1]
CAMPAIGN = PROJECT / "artifacts/models/format31_holdout_20260907"
FEATURES = PROJECT / "artifacts/features/stage2_train_hierarchical_aux12_v2.npz"
TEST_FEATURES = PROJECT / "artifacts/features/stage2_test_hierarchical_aux12_v2.npz"
ROOT = CAMPAIGN / "final_best_completed_all_data"
FINAL_EPOCHS = 100


def completed_trials(manifest: dict, manifest_hash: str) -> list[dict]:
    records = []
    for trial in manifest["trials"]:
        path = CAMPAIGN / trial["worker"] / f"trial_{trial['id']:02d}" / "result.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record.get("manifest_sha256") == manifest_hash
            and record.get("trial") == trial
            and record.get("epochs_completed") == manifest["epochs"]
            and record.get("statistics", {}).get("validation", {}).get("rows")
            == manifest["split"]["validation_rows"]
        ):
            records.append(record)
    if not records:
        raise RuntimeError("No complete, provenance-matched holdout trials are available")
    return records


def select_best(records: list[dict]) -> dict:
    return min(
        records,
        key=lambda record: (
            -record["statistics"]["validation"]["accuracy"],
            record["statistics"]["validation"]["nll"],
            record["trial"]["id"],
        ),
    )


def main() -> None:
    torch.set_num_threads(4)
    manifest_path = CAMPAIGN / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = sha256_file(manifest_path)
    if source_hashes() != manifest["source_sha256"]:
        raise RuntimeError("Source changed from the holdout campaign; refusing an unreproducible refit")
    if sha256_file(FEATURES) != manifest["features_sha256"]:
        raise RuntimeError("Training feature checksum differs from the holdout campaign")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the all-data refit")

    records = completed_trials(manifest, manifest_hash)
    winner = select_best(records)
    ROOT.mkdir(parents=True, exist_ok=True)
    selection = {
        "method": "best completed fixed-holdout trial",
        "selection_key": "highest validation exact accuracy; lower validation NLL; lower trial ID",
        "planned_trials": len(manifest["trials"]),
        "completed_trials": len(records),
        "incomplete_trials": len(manifest["trials"]) - len(records),
        "winner": winner,
        "note": "The campaign was stopped by user request. This is the best observed configuration, not a claim that all planned points were evaluated.",
    }
    atomic_json(ROOT / "selection.json", selection)
    refit_manifest = {
        "experiment": manifest["experiment"],
        "format_version": HEAD_FORMAT_VERSION,
        "source_sha256": manifest["source_sha256"],
        "campaign_manifest_sha256": manifest_hash,
        "features_sha256": manifest["features_sha256"],
        "training_questions": len(manifest["split"]["training_qa_ids"]) + len(manifest["split"]["validation_qa_ids"]),
        "validation_questions": 0,
        "epochs": FINAL_EPOCHS,
        "batch_size": manifest["batch_size"],
        "seed": manifest["seed"],
        "initialization": "fresh",
        "selected_trial": winner["trial"],
        "selection_file": "selection.json",
    }
    atomic_json(ROOT / "manifest.json", refit_manifest)
    install_streaming(ROOT, manifest)
    features = FeatureSet.load(FEATURES)
    if len(features.qa_ids) != refit_manifest["training_questions"]:
        raise RuntimeError("Unexpected training question count")
    validation = np.zeros(len(features.qa_ids), dtype=bool)
    resume = ROOT / "resume.pt"
    final = ROOT / "final_100e.pt"
    torch.manual_seed(refit_manifest["seed"])
    last = {}

    def after_epoch(progress: dict) -> None:
        atomic_checkpoint(resume, progress)
        record = {
            "status": "training",
            "epoch": progress["epochs_trained"],
            "training_questions": len(features.qa_ids),
            "validation_questions": 0,
            "train_eval_report": progress["train_eval_report"],
            "training_statistics": progress["training_statistics"],
            "epoch_seconds": progress["epoch_seconds"],
            "learning_rates": progress["learning_rates"],
            "cuda_peak_allocated_bytes": progress["cuda_peak_allocated_bytes"],
        }
        last.clear()
        last.update(record)
        atomic_json(ROOT / "progress.json", record)
        with (ROOT / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps({"epoch": record["epoch"], "seconds": record["epoch_seconds"]}), flush=True)

    if final.exists():
        checkpoint = torch.load(final, map_location="cpu", weights_only=True)
        if checkpoint.get("provenance") != refit_manifest:
            raise RuntimeError("Existing all-data checkpoint provenance differs")
        heads = checkpoint["heads"]
    else:
        state = torch.load(resume, map_location="cpu", weights_only=True) if resume.exists() else None
        heads, report = _fit_shared_categories(
            features,
            validation,
            epochs=refit_manifest["epochs"],
            hyperparameters=winner["trial"]["hyperparameters"],
            batch_size=refit_manifest["batch_size"],
            sequence_decoder="ctc",
            training_statistics=True,
            train_on_all_data=True,
            resume_state=state,
            epoch_callback=after_epoch,
        )
        if report:
            raise RuntimeError("All-data refit unexpectedly produced validation metrics")
        checkpoint = {
            "format_version": HEAD_FORMAT_VERSION,
            "dimension": 512,
            "modalities": list(features.modalities),
            "imu_encoder": features.imu_encoder,
            "imu_contract": features.imu_contract,
            "skeleton_encoder": features.skeleton_encoder,
            "skeleton_contract": features.skeleton_contract,
            "default_windows": 64,
            "temporal_windows": 64,
            "heads": heads,
            "report": {},
            "provenance": refit_manifest,
            "train_eval_report": last.get("train_eval_report"),
        }
        atomic_checkpoint(final, checkpoint)

    _write_prediction_diagnostics(features, (validation,), [heads], winner["trial"]["hyperparameters"], final)
    statistics = summarize_predictions(_prediction_diagnostic_paths(final)["predictions"])
    atomic_json(ROOT / "training_statistics.json", statistics)
    if resume.exists():
        resume.unlink()
    torch.cuda.empty_cache()
    submission = PROJECT / "artifacts/submissions/format31_best_completed_all_data100_raw.csv"
    # Test features are small enough to load directly.  Restore the original
    # loader because the training streaming adapter is keyed to train features.
    from cuhkx import stage2_head as inference_head
    inference_head = importlib.reload(inference_head)
    test_features = inference_head.FeatureSet.load(TEST_FEATURES)
    inference_checkpoint = final
    if checkpoint.get("imu_contract", "") != test_features.imu_contract:
        trained_contract = json.loads(checkpoint["imu_contract"])
        test_contract = json.loads(test_features.imu_contract)
        trained_dataset_hash = trained_contract.pop("aux_upgrade_sha256", None)
        test_dataset_hash = test_contract.pop("aux_upgrade_sha256", None)
        if trained_contract != test_contract:
            raise RuntimeError("Train/test IMU contracts differ beyond their dataset-specific cache hash")
        compatible = dict(checkpoint)
        compatible["training_imu_contract"] = checkpoint["imu_contract"]
        compatible["imu_contract"] = test_features.imu_contract
        compatible["test_contract_compatibility"] = {
            "difference": "aux_upgrade_sha256_only",
            "training_aux_upgrade_sha256": trained_dataset_hash,
            "test_aux_upgrade_sha256": test_dataset_hash,
        }
        inference_checkpoint = ROOT / "final_100e_test_compatible.pt"
        atomic_checkpoint(inference_checkpoint, compatible)
    inference_head.build_predictions(TEST_FEATURES, inference_checkpoint, output=submission)
    atomic_json(
        ROOT / "result.json",
        {
            "status": "complete",
            "checkpoint": str(final),
            "inference_checkpoint": str(inference_checkpoint),
            "checkpoint_sha256": sha256_file(final),
            "submission": str(submission),
            "submission_sha256": sha256_file(submission),
            "submission_rows": sum(1 for _ in submission.open(encoding="utf-8")) - 1,
            "training_statistics": statistics,
        },
    )
    atomic_json(ROOT / "progress.json", {"status": "complete", "epoch": refit_manifest["epochs"]})


if __name__ == "__main__":
    main()
