"""One fresh hierarchical-fusion training run on the recorded baseline subject split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .limu_search import atomic_checkpoint, atomic_json, sha256_file
from .stage2_head import (
    HEAD_FORMAT_VERSION,
    FeatureSet,
    _fit_shared_categories,
    _prediction_diagnostic_paths,
    _write_prediction_diagnostics,
    subject_from_path,
)


def run(args):
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    final = args.output / "selected.pt"
    if final.exists():
        raise FileExistsError(f"Completed run already exists: {final}")
    baseline = torch.load(args.baseline, map_location="cpu", weights_only=True)
    manifest = json.loads(args.manifest.read_text())
    features = FeatureSet.load(args.features)
    validation = np.isin(features.qa_ids, manifest["validation_qa_ids"])
    assert validation.sum() == len(manifest["validation_qa_ids"])
    subjects = np.array([subject_from_path(p) for p in features.paths])
    assert set(subjects[validation]) == set(manifest["validation_subjects"])
    assert not set(subjects[validation]) & set(subjects[~validation])
    hyperparameters = baseline["search"]["best_hyperparameters"]
    sources = [
        "hierarchical_head.py",
        "stage2_head.py",
        "sensor_fusion.py",
        "limu_features.py",
        "hierarchical_experiment.py",
    ]
    provenance = {
        "architecture": "ten_stream_native_attention_four_visual_pairs_then_six_modalities",
        "head_format": HEAD_FORMAT_VERSION,
        "features": str(args.features.resolve()),
        "features_sha256": sha256_file(args.features),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hyperparameters": hyperparameters,
        "initialization": "fresh_trainable_weights_no_baseline_state_loaded",
        "training_subjects": sorted(set(subjects[~validation])),
        "validation_subjects": sorted(set(subjects[validation])),
        "validation_qa_ids": features.qa_ids[validation].tolist(),
        "source_sha256": {s: sha256_file(Path(__file__).with_name(s)) for s in sources},
    }
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != provenance:
            raise ValueError("Run configuration or source changed; use a new output directory")
    else:
        atomic_json(manifest_path, provenance)
    resume = args.output / "resume.pt"
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume.exists() else None
    torch.manual_seed(args.seed)
    started = time.monotonic()

    def after_epoch(progress):
        atomic_checkpoint(resume, progress)
        summary = {
            "status": "training",
            "epoch": progress["epochs_trained"],
            "best_epoch": progress["best_epoch"],
            "best_accuracy": progress["best_score"][0],
            "validation_accuracy": progress["validation_score"][0],
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "category_report": progress["validation_report"],
        }
        atomic_json(args.output / "progress.json", summary)
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(summary) + "\n")
        print(json.dumps({k: v for k, v in summary.items() if k != "category_report"}), flush=True)

    print("Starting one fresh CTC training run", flush=True)
    heads, report = _fit_shared_categories(
        features,
        validation,
        epochs=args.epochs,
        hyperparameters=hyperparameters,
        batch_size=args.batch_size,
        sequence_decoder="ctc",
        epoch_callback=after_epoch,
        resume_state=state,
    )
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
        "report": report,
        "provenance": provenance,
        "prediction_diagnostics": {
            k: str(v) for k, v in _prediction_diagnostic_paths(final).items()
        },
    }
    # Save trained weights before exporting the review artifacts.
    atomic_checkpoint(final, checkpoint)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _write_prediction_diagnostics(features, (validation,), [heads], hyperparameters, final)
    atomic_json(args.output / "progress.json", {"status": "complete", "report": report})
    print(f"Complete: {final}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("artifacts/models/vjepa_ctc_local_continuation/final_200e.pt"),
    )
    parser.add_argument("--manifest", type=Path, default=Path("local_manifest.json"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/models/hierarchical_aux12_20260905")
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    run(args)


if __name__ == "__main__":
    main()
