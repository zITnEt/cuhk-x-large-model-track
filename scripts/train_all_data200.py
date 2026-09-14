"""Train exactly one model on every labeled question for 200 epochs."""
import json
from pathlib import Path

import numpy as np
import torch

from cuhkx.limu_search import atomic_checkpoint, atomic_json, sha256_file
from cuhkx.stage2_head import (
    HEAD_FORMAT_VERSION, FeatureSet, _fit_shared_categories, _write_prediction_diagnostics,
)
from cuhkx.hierarchical_cv_search import summarize_predictions

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "artifacts/models/hierarchical_all_data_200e"


def main():
    torch.set_num_threads(4)
    ROOT.mkdir(exist_ok=True)
    features_path = PROJECT / "artifacts/features/stage2_train_hierarchical_aux12_v2.npz"
    features = FeatureSet.load(features_path)
    assert len(features.qa_ids) == 4087 and len(set(features.qa_ids)) == 4087
    validation = np.zeros(len(features.qa_ids), dtype=bool)
    search = PROJECT / "artifacts/models/hierarchical_cv_20260906"
    hp = json.loads((search / "laptop/trial_27/cv_summary.json").read_text())["trial"]["hyperparameters"]
    manifest = {"training_questions": 4087, "validation_questions": 0, "models": 1,
        "epochs": 200, "seed": 42, "batch_size": 16, "hyperparameters": hp,
        "initialization": "fresh", "selection": "final_epoch_200_no_validation_selection",
        "features_sha256": sha256_file(features_path),
        "previous_cv_accuracy": 0.6263763151455836}
    manifest_path = ROOT / "manifest.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest
    atomic_json(manifest_path, manifest)
    resume = ROOT / "resume.pt"
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume.exists() else None
    torch.manual_seed(42)
    last = {}

    def after_epoch(progress):
        atomic_checkpoint(resume, progress)
        train_report = {c: {k.replace("validation_", "train_"): v for k, v in stats.items()}
                        for c, stats in progress["train_eval_report"].items()}
        record = {"status": "training", "epoch": progress["epochs_trained"],
            "training_questions": 4087, "validation_questions": 0,
            "train_eval_report": train_report, "training_statistics": progress["training_statistics"],
            "epoch_seconds": progress["epoch_seconds"], "learning_rates": progress["learning_rates"],
            "cuda_peak_allocated_bytes": progress["cuda_peak_allocated_bytes"]}
        assert sum(s["rows"] for s in progress["training_statistics"].values()) == 4087
        last.clear(); last.update(record)
        atomic_json(ROOT / "progress.json", record)
        with (ROOT / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps({"epoch": record["epoch"], "training_questions": 4087,
                          "epoch_seconds": record["epoch_seconds"]}), flush=True)

    heads, report = _fit_shared_categories(features, validation, epochs=200,
        hyperparameters=hp, batch_size=16, sequence_decoder="ctc", training_statistics=True,
        train_on_all_data=True, resume_state=state, epoch_callback=after_epoch)
    assert not report and heads["shared"]["epochs_trained"] == 200
    final = ROOT / "final_200e.pt"
    atomic_checkpoint(final, {"format_version": HEAD_FORMAT_VERSION, "dimension": 512,
        "modalities": list(features.modalities), "imu_encoder": features.imu_encoder,
        "imu_contract": features.imu_contract, "skeleton_encoder": features.skeleton_encoder,
        "skeleton_contract": features.skeleton_contract,
        "iv2_resolution_contract": features.iv2_resolution_contract, "default_windows": 64,
        "text_prompt_version": features.text_prompt_version,
        "multi_query_prompt_version": features.multi_query_prompt_version,
        "temporal_windows": 64, "heads": heads, "report": {}, "provenance": manifest,
        "train_eval_report": last.get("train_eval_report")})
    del state
    torch.cuda.empty_cache()
    _write_prediction_diagnostics(features, (validation,), [heads], hp, final)
    stats = summarize_predictions(ROOT / "final_200e.predictions.jsonl")
    assert "validation" not in stats and stats["train"]["rows"] == 4087
    atomic_json(ROOT / "training_statistics.json", stats)
    atomic_json(ROOT / "progress.json", {**last, "status": "complete", "epoch": 200,
        "training_questions": 4087, "validation_questions": 0})


if __name__ == "__main__":
    main()
