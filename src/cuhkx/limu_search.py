"""Reproducible, resumable 25/25 laptop and Kaggle hyperparameter search."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .limu_features import IMU_ENCODER
from .stage2_head import (
    HEAD_FORMAT_VERSION,
    FeatureSet,
    _calibrate_shared_multi,
    _calibration_subject_mask,
    _fit_shared_categories,
    _sample_uniform_hyperparameters,
    _select_feature_rows,
    subject_from_path,
    subject_validation_mask,
)

ACTIVE_HYPERPARAMETERS = (
    "classification_learning_rate",
    "multi_learning_rate",
    "sequence_learning_rate",
    "weight_decay",
    "sequence_match_temperature",
    "sequence_drop_percentile",
    "sequence_drop_dtw_temperature",
    "sequence_cluster_temperature",
)
CORE_FILES = (
    "limu_features.py",
    "sensor_fusion.py",
    "stage2_head.py",
    "stgcnpp.py",
    "stage2.py",
    "limu_search.py",
    "sequence_ctc.py",
    "multi_calibration.py",
    "limu_full_imu.py",
    "action_change.py",
    "regularization.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def source_hashes() -> dict:
    return {name: sha256_file(Path(__file__).parent / name) for name in CORE_FILES}


def prepare_manifest(
    features: Path, output: Path, *, seed: int = 42, batch_size: int = 32,
    sequence_decoder: str = "drop_dtw", calibration_subjects: tuple[str, ...] = (),
    final_training_mode: str = "continuation",
):
    if sequence_decoder not in ("drop_dtw", "ctc"):
        raise ValueError("Sequence decoder must be drop_dtw or ctc")
    if final_training_mode not in ("continuation", "fresh"):
        raise ValueError("Final training mode must be continuation or fresh")
    with np.load(features, allow_pickle=False) as cache:
        if str(cache["split"].item()) != "train" or str(cache["imu_encoder"].item()) != IMU_ENCODER:
            raise ValueError(
                "The search requires training features with the nine-axis IMU contract"
            )
        paths, qa_ids = cache["paths"].astype(str), cache["qa_ids"].astype(str)
        validation = subject_validation_mask(paths, seed=seed)
        subjects = np.asarray([subject_from_path(path) for path in paths])
        contract = str(cache["imu_contract"].item())
        skeleton_encoder = (str(cache["skeleton_encoder"].item())
                            if "skeleton_encoder" in cache else "handcrafted")
        skeleton_contract = (str(cache["skeleton_contract"].item())
                             if "skeleton_contract" in cache else "")
        calibration = np.isin(subjects, calibration_subjects)
        if calibration_subjects:
            if (len(set(calibration_subjects)) != len(calibration_subjects)
                    or set(calibration_subjects) - set(subjects)):
                raise ValueError("Calibration subjects must be distinct and present in the cache")
            if np.any(calibration & validation):
                raise ValueError("Calibration subjects overlap validation")
            if not np.any(calibration & (cache["categories"].astype(str) == "multi")):
                raise ValueError("Calibration partition has no multi questions")
    points = _sample_uniform_hyperparameters(points=50, seed=seed)
    active_parameters = (
        ACTIVE_HYPERPARAMETERS[:4] if sequence_decoder == "ctc" else ACTIVE_HYPERPARAMETERS
    )
    trials = [
        {
            "trial": i + 1,
            "worker": "laptop" if i < 25 else "kaggle",
            "hyperparameters": {key: point[key] for key in active_parameters},
        }
        for i, point in enumerate(points)
    ]
    assert len({json.dumps(t["hyperparameters"], sort_keys=True) for t in trials}) == 50
    payload = {
        "format": 1,
        "head_format": HEAD_FORMAT_VERSION,
        "seed": seed,
        "epochs_per_trial": 100,
        "continuation_epochs": 200,
        "batch_size": batch_size,
        "features_sha256": sha256_file(features),
        "imu_contract": contract,
        "skeleton_encoder": skeleton_encoder,
        "skeleton_contract": skeleton_contract,
        "source_sha256": source_hashes(),
        "questions": len(paths),
        "validation_qa_ids": qa_ids[validation].tolist(),
        "training_subjects": sorted(set(subjects[~validation & ~calibration])),
        "validation_subjects": sorted(set(subjects[validation])),
        "selection": "maximum weighted validation exact accuracy; macro accuracy; lowest trial ID",
        "continuation": "start from winning validation checkpoint; fresh AdamW; 200 further epochs",
        "trials": trials,
    }
    if (sequence_decoder != "drop_dtw" or calibration_subjects
            or final_training_mode != "continuation"):
        payload.update({
            "sequence_decoder": sequence_decoder,
            "calibration_subjects": list(calibration_subjects),
            "calibration_qa_ids": qa_ids[calibration].tolist(),
            "calibration": "Fit once after final checkpoint selection; never fit during search",
            "final_training_mode": final_training_mode,
            "continuation": ("fresh initialization; winning hyperparameters; 200 total epochs"
                             if final_training_mode == "fresh" else payload["continuation"]),
            "active_search_parameters": list(ACTIVE_HYPERPARAMETERS[:4]
                                             if sequence_decoder == "ctc"
                                             else ACTIVE_HYPERPARAMETERS),
        })
    payload["experiment_id"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()[:16]
    atomic_json(output, payload)
    print(
        json.dumps(
            {
                key: value
                for key, value in payload.items()
                if key not in ("trials", "validation_qa_ids", "imu_contract")
            },
            indent=2,
        )
    )
    return payload


class TrainingPaused(Exception):
    """A clean session boundary; all epoch state was written before raising."""


def _checkpoint(features, manifest, trial, heads, report, epochs, phase):
    shared = heads["shared"]
    weighted = sum(r["validation_rows"] * r["validation_exact_accuracy"] for r in report.values())
    weighted /= sum(r["validation_rows"] for r in report.values())
    macro = float(np.mean([r["validation_exact_accuracy"] for r in report.values()]))
    return {
        "format_version": HEAD_FORMAT_VERSION,
        "dimension": features.video.shape[-1],
        "modalities": list(features.modalities),
        "imu_encoder": features.imu_encoder,
        "imu_contract": features.imu_contract,
        "skeleton_encoder": features.skeleton_encoder,
        "skeleton_contract": features.skeleton_contract,
        "default_windows": features.default_windows,
        "temporal_windows": features.temporal_windows,
        "seed": manifest["seed"],
        "epochs": epochs,
        "heads": heads,
        "report": report,
        "experiment_id": manifest["experiment_id"],
        "phase": phase,
        "features_sha256": manifest["features_sha256"],
        "source_sha256": manifest["source_sha256"],
        "batch_size": manifest["batch_size"],
        "training_protocol": {
            "sequence_decoder": manifest.get("sequence_decoder", "drop_dtw"),
            "calibration_subjects": manifest.get("calibration_subjects", []),
            "final_training_mode": manifest.get("final_training_mode", "continuation"),
        },
        "search": {
            "points": 50,
            "completed_points": 1,
            "best_trial": trial["trial"],
            "best_weighted_validation_accuracy": weighted,
            "best_macro_validation_accuracy": macro,
            "best_hyperparameters": trial["hyperparameters"],
        },
        "epochs_trained": shared["epochs_trained"],
    }


def validate_completed(checkpoint: dict, manifest: dict, *, phase: str = "search"):
    epochs = manifest["epochs_per_trial"] if phase == "search" else manifest["continuation_epochs"]
    if (
        checkpoint.get("experiment_id") != manifest["experiment_id"]
        or checkpoint.get("features_sha256") != manifest["features_sha256"]
        or checkpoint.get("source_sha256") != manifest["source_sha256"]
        or checkpoint.get("imu_contract") != manifest["imu_contract"]
        or checkpoint.get("skeleton_encoder", "handcrafted")
        != manifest.get("skeleton_encoder", "handcrafted")
        or checkpoint.get("skeleton_contract", "") != manifest.get("skeleton_contract", "")
        or checkpoint.get("epochs_trained") != epochs
        or checkpoint.get("phase") != phase
    ):
        raise ValueError("Incomplete checkpoint or mismatched experiment; refusing to reuse it")
    trial = int(checkpoint["search"]["best_trial"])
    if not 1 <= trial <= 50:
        raise ValueError("Trial index must be in the shared 1–50 search")
    if (
        checkpoint.get("format_version") != HEAD_FORMAT_VERSION
        or checkpoint.get("batch_size") != manifest["batch_size"]
        or checkpoint.get("seed") != manifest["seed"]
    ):
        raise ValueError("Checkpoint training conditions do not match the shared manifest")
    if (
        checkpoint["search"]["best_hyperparameters"]
        != manifest["trials"][trial - 1]["hyperparameters"]
    ):
        raise ValueError("Checkpoint hyperparameters do not match the shared search manifest")
    if "sequence_decoder" in manifest:
        expected = {key: manifest[key] for key in (
            "sequence_decoder", "calibration_subjects", "final_training_mode",
        )}
        if (checkpoint.get("training_protocol") != expected
                or checkpoint["heads"]["shared"]["architecture"].get("sequence_decoder", "drop_dtw")
                != manifest["sequence_decoder"]):
            raise ValueError("Checkpoint decoder or calibration protocol differs from the manifest")
        if phase == "continuation" and manifest.get("calibration_subjects"):
            calibration = checkpoint["heads"]["shared"].get("multi_calibration", {})
            if sorted(calibration.get("subjects", [])) != sorted(manifest["calibration_subjects"]):
                raise ValueError("Final checkpoint is missing the reserved-subject calibration")


def run_search(
    features_path: Path,
    manifest_path: Path,
    output: Path,
    *,
    worker: str,
    session_hours: float | None = None,
    winner: Path | None = None,
):
    manifest = json.loads(manifest_path.read_text())
    if source_hashes() != manifest["source_sha256"]:
        raise ValueError("Training source changed after the shared manifest was created")
    if sha256_file(features_path) != manifest["features_sha256"]:
        raise ValueError("Training archive differs from the shared search manifest")
    if not torch.cuda.is_available():
        raise RuntimeError("This long search requires CUDA; refusing an accidental CPU run")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    features = FeatureSet.load(features_path)
    validation = subject_validation_mask(features.paths, seed=manifest["seed"])
    if features.qa_ids[validation].tolist() != manifest["validation_qa_ids"]:
        raise ValueError("Validation rows do not match across workers")
    calibration_features = None
    if manifest.get("calibration_subjects"):
        calibration_mask = _calibration_subject_mask(
            features, validation, tuple(manifest["calibration_subjects"])
        )
        if features.qa_ids[calibration_mask].tolist() != manifest["calibration_qa_ids"]:
            raise ValueError("Calibration rows do not match across workers")
        calibration_features = _select_feature_rows(features, calibration_mask)
        features = _select_feature_rows(features, ~calibration_mask)
        validation = validation[~calibration_mask]
    output.mkdir(parents=True, exist_ok=True)
    start_time = time.monotonic()
    phase = "continuation" if winner else "search"
    initial_state = None
    if winner:
        parent = torch.load(winner, map_location="cpu", weights_only=True)
        validate_completed(parent, manifest)
        trials = [manifest["trials"][parent["search"]["best_trial"] - 1]]
        if manifest.get("final_training_mode", "continuation") == "continuation":
            initial_state = parent["heads"]["shared"]["state_dict"]
    else:
        trials = [trial for trial in manifest["trials"] if trial["worker"] == worker]
    epochs = manifest["continuation_epochs"] if winner else manifest["epochs_per_trial"]
    resume_path = output / f"{phase}_resume.pt"
    progress_path = output / f"{phase}_progress.json"
    environment = {
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "worker": worker,
        "experiment_id": manifest["experiment_id"],
        "phase": phase,
    }
    atomic_json(output / "environment.json", environment)
    for trial in trials:
        trial_id = trial["trial"]
        checkpoint_path = output / ("final_200e.pt" if winner else f"trial_{trial_id:02d}.pt")
        if checkpoint_path.exists():
            validate_completed(
                torch.load(checkpoint_path, map_location="cpu", weights_only=True),
                manifest,
                phase=phase,
            )
            continue
        torch.manual_seed(manifest["seed"])
        resumed = None
        if resume_path.exists():
            saved = torch.load(resume_path, map_location="cpu", weights_only=True)
            if saved["experiment_id"] != manifest["experiment_id"] or saved["phase"] != phase:
                raise ValueError("Resume state belongs to a different experiment")
            if saved["trial"] == trial_id:
                resumed = saved["training_state"]
        last_epoch_time = time.monotonic()

        def after_epoch(state):
            nonlocal last_epoch_time
            atomic_checkpoint(
                resume_path,
                {
                    "experiment_id": manifest["experiment_id"],
                    "trial": trial_id,
                    "phase": phase,
                    "training_state": state,
                },
            )
            now = time.monotonic()
            progress = {
                **environment,
                "status": "running",
                "trial": trial_id,
                "epoch": state["epochs_trained"],
                "target_epochs": epochs,
                "best_epoch": state["best_epoch"],
                "best_validation_accuracy": state["best_score"][0],
                "validation_accuracy": state["validation_score"][0],
                "epoch_seconds": now - last_epoch_time,
                "session_seconds": now - start_time,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            last_epoch_time = now
            atomic_json(progress_path, progress)
            print(json.dumps(progress), flush=True)
            if session_hours is not None and now - start_time >= session_hours * 3600:
                progress["status"] = "paused_at_session_budget"
                atomic_json(progress_path, progress)
                raise TrainingPaused()

        try:
            heads, report = _fit_shared_categories(
                features,
                validation,
                epochs=epochs,
                hyperparameters=trial["hyperparameters"],
                batch_size=manifest["batch_size"],
                resume_state=resumed,
                initial_state_dict=initial_state,
                epoch_callback=after_epoch,
                sequence_decoder=manifest.get("sequence_decoder", "drop_dtw"),
            )
        except TrainingPaused:
            print("Session budget reached; saved epoch state is ready to resume.", flush=True)
            return
        selection_report = None
        if winner and calibration_features is not None:
            from copy import deepcopy
            selection_report = deepcopy(report)
            _calibrate_shared_multi(
                heads["shared"], calibration_features, features, validation, report
            )
        checkpoint = _checkpoint(features, manifest, trial, heads, report, epochs, phase)
        if selection_report is not None:
            checkpoint["uncalibrated_selection_report"] = selection_report
            checkpoint["calibration_partition"] = {
                key: manifest[key] for key in (
                    "training_subjects", "validation_subjects", "calibration_subjects",
                    "validation_qa_ids", "calibration_qa_ids",
                )
            }
        if "final_training_mode" in manifest:
            checkpoint["final_training_mode"] = manifest["final_training_mode"]
        atomic_checkpoint(checkpoint_path, checkpoint)
        atomic_json(
            checkpoint_path.with_suffix(".json"),
            {
                "experiment_id": manifest["experiment_id"],
                "trial": trial_id,
                "phase": phase,
                "epochs_trained": epochs,
                "best_epoch": heads["shared"]["best_epoch"],
                "validation_accuracy": checkpoint["search"]["best_weighted_validation_accuracy"],
                "macro_accuracy": checkpoint["search"]["best_macro_validation_accuracy"],
            },
        )
        del heads, checkpoint, resumed
        torch.cuda.empty_cache()
    atomic_json(
        progress_path,
        {
            **environment,
            "status": "complete",
            "trials": [t["trial"] for t in trials],
            "epochs_per_trial": epochs,
        },
    )


def select_winner(manifest_path: Path, directories: list[Path], output: Path):
    manifest = json.loads(manifest_path.read_text())
    candidates = {}
    for directory in directories:
        for path in directory.glob("trial_*.pt"):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            validate_completed(checkpoint, manifest)
            trial = int(checkpoint["search"]["best_trial"])
            if trial in candidates:
                raise ValueError(f"Duplicate trial {trial}; supply one final result per trial")
            candidates[trial] = {
                "trial": trial,
                "path": str(path.resolve()),
                "validation_accuracy": checkpoint["search"]["best_weighted_validation_accuracy"],
                "macro_accuracy": checkpoint["search"]["best_macro_validation_accuracy"],
            }
    missing = sorted(set(range(1, 51)) - candidates.keys())
    if missing:
        raise ValueError(f"Cannot select the winner before all 50 trials finish; missing {missing}")
    ranking = sorted(
        candidates.values(),
        key=lambda c: (-c["validation_accuracy"], -c["macro_accuracy"], c["trial"]),
    )
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ranking[0]["path"], output / "search_winner.pt")
    atomic_json(
        output / "search_ranking.json",
        {
            "experiment_id": manifest["experiment_id"],
            "winner": ranking[0],
            "ranking": ranking,
        },
    )
    print(json.dumps(ranking[0], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--features", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--batch-size", type=int, default=32)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--sequence-decoder", choices=("drop_dtw", "ctc"), default="drop_dtw")
    prepare.add_argument("--calibration-subjects", nargs="+", default=[])
    prepare.add_argument("--final-training-mode", choices=("continuation", "fresh"),
                         default="continuation")
    run = commands.add_parser("run")
    run.add_argument("--features", type=Path, required=True)
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--worker", choices=["laptop", "kaggle"], required=True)
    run.add_argument("--session-hours", type=float)
    run.add_argument("--winner", type=Path)
    select = commands.add_parser("select")
    select.add_argument("--manifest", type=Path, required=True)
    select.add_argument("--directories", type=Path, nargs="+", required=True)
    select.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_manifest(args.features, args.output, batch_size=args.batch_size, seed=args.seed,
                         sequence_decoder=args.sequence_decoder,
                         calibration_subjects=tuple(args.calibration_subjects),
                         final_training_mode=args.final_training_mode)
    elif args.command == "run":
        run_search(
            args.features,
            args.manifest,
            args.output,
            worker=args.worker,
            session_hours=args.session_hours,
            winner=args.winner,
        )
    else:
        select_winner(args.manifest, args.directories, args.output)


if __name__ == "__main__":
    main()
