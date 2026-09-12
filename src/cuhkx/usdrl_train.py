"""Fixed parent hyperparameters, five subject folds, 200 epochs; no HPO."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .ensemble_train import HP_TRIAL_10
from .stage2_head import FeatureSet, _fit_shared_categories, subject_cross_validation_masks
from .usdrl import SKELETON_ENCODER, sha256

PARENT_COMMIT = "af4284b"


def atomic_json(path, value):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def atomic_save(path, value):
    temp = path.with_suffix(".tmp.pt")
    torch.save(value, temp)
    temp.replace(path)


def train(features_path, output, *, session_hours=10.5):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    features = FeatureSet.load(Path(features_path))
    if features.skeleton_encoder != SKELETON_ENCODER:
        raise ValueError("This experiment requires verified USDRL features")
    masks = subject_cross_validation_masks(features.paths, folds=5, seed=42)
    coverage = np.stack(masks).sum(0)
    if not np.all(coverage == 1):
        raise ValueError("Every question must be held out exactly once")
    config = {
        "parent_commit": PARENT_COMMIT,
        "hyperparameters": HP_TRIAL_10,
        "epochs": 200,
        "folds": 5,
        "batch_size": 16,
        "seed": 42,
        "hyperparameter_search": False,
        "sequence_ctc_loss_weight": 0.25,
        "sequence_permutation_loss_weight": 1.0,
        "feature_sha256": sha256(features_path),
        "skeleton_contract": json.loads(features.skeleton_contract),
        "validation_qa_ids": [features.qa_ids[mask].astype(str).tolist() for mask in masks],
        "selection": "best_validation_checkpoint_and_final_epoch_saved",
        "cv_caveat": (
            "Parent hyperparameters were already selected on these data; this is not nested CV."
        ),
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != config:
        raise ValueError("Resume configuration changed; choose a new output directory")
    atomic_json(manifest_path, config)
    deadline = time.monotonic() + session_hours * 3600
    for fold, mask in enumerate(masks, 1):
        directory = output / f"fold_{fold}"
        directory.mkdir(exist_ok=True)
        if (directory / "result.json").exists():
            result = json.loads((directory / "result.json").read_text())
            if result.get("epochs_completed") != 200 or not (directory / "best_model.pt").exists():
                raise ValueError("Incomplete fold marked complete")
            continue
        random.seed(42 + fold)
        np.random.seed(42 + fold)
        torch.manual_seed(42 + fold)
        resume_path = directory / "resume.pt"
        resume_metadata = (
            torch.load(resume_path, map_location="cpu", weights_only=True)
            if resume_path.exists()
            else None
        )
        if resume_metadata is not None:
            # Discard history newer than the last fully persisted optimizer state.
            history_path = directory / "history.jsonl"
            if history_path.exists():
                records = [
                    json.loads(line) for line in history_path.read_text().splitlines() if line
                ]
                history_path.write_text(
                    "".join(
                        json.dumps(r) + "\n"
                        for r in records
                        if r["epochs_trained"] <= resume_metadata["epochs_trained"]
                    )
                )
            del resume_metadata

        def after_epoch(progress):
            atomic_save(resume_path, progress)
            record = {
                key: progress[key]
                for key in (
                    "epochs_trained",
                    "best_epoch",
                    "best_score",
                    "validation_score",
                    "validation_report",
                    "train_eval_report",
                    "training_statistics",
                    "epoch_seconds",
                    "learning_rates",
                )
            }
            with (directory / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            atomic_json(output / "progress.json", {"status": "running", "fold": fold, **record})
            epoch = progress["epochs_trained"]
            score = progress["validation_score"]
            best = progress["best_score"]
            print(
                f"Fold {fold}/5 epoch {epoch}/200 validation={score} best={best}",
                flush=True,
            )
            if time.monotonic() >= deadline and progress["epochs_trained"] < 200:
                atomic_json(
                    output / "status.json",
                    {
                        "status": "paused",
                        "fold": fold,
                        "epoch": progress["epochs_trained"],
                        "reason": "session_budget",
                        "resume": str(resume_path),
                    },
                )
                raise SystemExit(0)

        heads, report = _fit_shared_categories(
            features,
            mask,
            epochs=200,
            hyperparameters=dict(HP_TRIAL_10),
            batch_size=16,
            sequence_decoder="ctc",
            training_statistics=True,
            epoch_callback=after_epoch,
            # Load as a temporary argument so restored checkpoint tensors can be freed
            # immediately instead of remaining referenced by this training loop.
            resume_state=(
                torch.load(resume_path, map_location="cpu", weights_only=True)
                if resume_path.exists()
                else None
            ),
            train_on_all_data=False,
        )
        checkpoint = {
            "heads": heads,
            "skeleton_encoder": SKELETON_ENCODER,
            "skeleton_contract": features.skeleton_contract,
            "experiment": config,
            "fold": fold,
        }
        atomic_save(directory / "best_model.pt", checkpoint)
        final_state = torch.load(resume_path, map_location="cpu", weights_only=True)
        atomic_json(
            directory / "result.json",
            {
                "fold": fold,
                "epochs_completed": 200,
                "report": report,
                "best_epoch": final_state["best_epoch"],
                "final_report": final_state["validation_report"],
            },
        )
        if time.monotonic() >= deadline and fold < 5:
            atomic_json(
                output / "status.json",
                {"status": "paused", "next_fold": fold + 1, "reason": "session_budget"},
            )
            return
    atomic_json(output / "status.json", {"status": "complete", "folds": 5, "epochs_per_fold": 200})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session-hours", type=float, default=10.5)
    args = parser.parse_args()
    if not np.isfinite(args.session_hours) or args.session_hours <= 0:
        parser.error("session-hours must be positive")
    torch.set_num_threads(4)
    train(args.features, args.output, session_hours=args.session_hours)
