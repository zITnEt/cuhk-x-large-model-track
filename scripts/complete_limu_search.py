"""Select the CV winner, retrain fresh on all subjects, validate, and submit once."""

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

import torch

from cuhkx.data import discover_dataset, load_tables
from cuhkx.limu_extension import select_extension_winner
from cuhkx.limu_search import (
    atomic_json,
    run_search,
    select_winner,
    sha256_file,
    validate_completed,
)
from cuhkx.stage2_head import FeatureSet, build_predictions
from cuhkx.submission import validate_file

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/models/limu9_search"
MANIFEST = RUN / "limu9_experiment.json"
TRAIN = ROOT / "artifacts/features/stage2_train_64w_limu9_skeleton.npz"
TEST = ROOT / "artifacts/features/stage2_test_64w_limu9_skeleton.npz"
COMPETITION = "cuhk-x-competition-large-model-track"
KAGGLE = ROOT / ".venv/Scripts/kaggle.exe"


def existing_submission(marker: str):
    response = subprocess.run(
        [str(KAGGLE), "competitions", "submissions", "-c", COMPETITION, "--csv"],
        capture_output=True,
        text=True,
        check=True,
        encoding="utf-8",
        errors="replace",
    ).stdout
    lines = response.splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith("fileName,")), None)
    if header is None:
        if "No submissions" in response:
            return None
        raise RuntimeError("Cannot safely parse submission history; refusing a duplicate upload")
    records = csv.DictReader(io.StringIO("\n".join(lines[header:])))
    return next((record for record in records if marker in record.get("description", "")), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--run-root", type=Path, default=RUN)
    parser.add_argument("--parent-run", type=Path)
    parser.add_argument("--stopped-search", action="store_true")
    args = parser.parse_args()
    run = args.run_root.resolve()
    manifest_path = run / "limu9_experiment.json"
    manifest = json.loads(manifest_path.read_text())
    final_dir = run / "final"
    status = run / "completion_progress.json"
    if args.stopped_search and not args.parent_run:
        raise ValueError("Stopped-search finalization requires the original experiment")
    atomic_json(status, {
        "phase": "checking_stopped_search" if args.stopped_search else "checking_all_50_trials",
        "experiment_id": manifest["experiment_id"],
    })
    if args.parent_run:
        select_extension_winner(
            args.parent_run.resolve(), run, final_dir, stopped_search=args.stopped_search
        )
        training_manifest_path = final_dir / "winner_manifest.json"
    else:
        select_winner(manifest_path, [run / "laptop", run / "kaggle"], final_dir)
        training_manifest_path = manifest_path
    training_manifest = json.loads(training_manifest_path.read_text())
    winner = final_dir / "search_winner.pt"
    final_path = final_dir / "final_200e.pt"
    if not final_path.exists():
        if int(training_manifest.get("folds", 1)) > 1:
            from cuhkx.stage2_head import retrain_full_heads

            atomic_json(status, {"phase": "fresh_full_data_training_all_18_subjects_200_epochs"})
            retrain_full_heads(
                TRAIN,
                cv_checkpoint_path=winner,
                output=final_path,
                epochs=200,
                expected_subjects=18,
            )
        else:
            atomic_json(status, {"phase": (
                "training_winning_configuration_200_epochs"
                if training_manifest.get("final_training_mode") == "fresh"
                else "continuing_winner_200_epochs"
            )})
            run_search(TRAIN, training_manifest_path, final_dir, worker="laptop", winner=winner)
    final = torch.load(final_path, map_location="cpu", weights_only=True)
    if int(training_manifest.get("folds", 1)) > 1:
        if (
            final.get("training_mode") != "full_data"
            or final.get("epochs") != 200
            or final.get("training_subject_count") != 18
            or final.get("validation_subjects") != []
            or final.get("initialization") != "fresh_random"
            or final.get("source_checkpoint_weights_loaded") is not False
            or "fold_heads" in final
        ):
            raise ValueError("Final checkpoint violates the fresh 18-subject retraining contract")
    else:
        validate_completed(final, training_manifest, phase="continuation")
    test_features = FeatureSet.load(TEST)
    if test_features.imu_contract != manifest["imu_contract"]:
        raise ValueError("Test preprocessing differs from training; do not submit")
    del test_features
    submission = ROOT / f"artifacts/submissions/limu9_{manifest['experiment_id']}.csv"
    atomic_json(status, {"phase": "generating_test_predictions", "checkpoint": str(final_path)})
    torch.set_num_threads(4)
    build_predictions(TEST, final_path, output=submission)
    _, test, sample = load_tables(discover_dataset())
    errors = validate_file(submission, test, sample)
    if errors:
        raise ValueError(f"Submission validation failed: {errors}")
    validation = {
        "experiment_id": manifest["experiment_id"],
        "phase": "submission_validated",
        "submission": str(submission),
        "sha256": sha256_file(submission),
        "rows": len(sample),
        "checkpoint_sha256": sha256_file(final_path),
        "errors": [],
    }
    atomic_json(final_dir / "submission_validation.json", validation)
    atomic_json(status, validation)
    if not args.submit:
        return
    method = "CTC-CAL" if manifest.get("sequence_decoder") == "ctc" else "LIMU9"
    marker = f"{method}-{manifest['experiment_id']}"
    receipt_path = final_dir / "submission_receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("sha256") != validation["sha256"]:
            raise ValueError("A different file was already submitted for this experiment")
        print(json.dumps(receipt, indent=2))
        return
    existing = existing_submission(marker)
    if existing:
        atomic_json(receipt_path, {**validation, "phase": "submission_found", "record": existing})
        atomic_json(status, {"phase": "submission_found", "record": existing})
        return
    intent_path = final_dir / "submission_intent.json"
    if intent_path.exists():
        raise RuntimeError(
            "A prior submission attempt is unresolved. Inspect Kaggle before retrying."
        )
    atomic_json(intent_path, {**validation, "competition": COMPETITION, "marker": marker})
    result = subprocess.run(
        [
            str(KAGGLE),
            "competitions",
            "submit",
            "-c",
            COMPETITION,
            "-f",
            str(submission),
            "-m",
            f"{marker}: "
            + ("user-stopped search" if args.stopped_search else "50 x 100 epochs")
            + ("; winning configuration trained fresh for 200 epochs"
               if manifest.get("final_training_mode") == "fresh"
               else "; winner continued 200 epochs"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        atomic_json(
            status,
            {
                "phase": "submission_needs_review",
                "returncode": result.returncode,
                "message": (result.stdout + result.stderr)[-3000:],
            },
        )
        raise RuntimeError("Submission did not report success; inspect history before retrying")
    receipt = {
        **validation,
        "phase": "submitted",
        "competition": COMPETITION,
        "message": result.stdout.strip(),
    }
    atomic_json(receipt_path, receipt)
    atomic_json(status, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
