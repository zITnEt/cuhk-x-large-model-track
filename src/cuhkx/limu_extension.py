"""Extend the completed 25-trial search with 12 laptop and 13 Kaggle trials."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from copy import deepcopy
from pathlib import Path

import torch

from .limu_search import (
    ACTIVE_HYPERPARAMETERS,
    atomic_json,
    sha256_file,
    source_hashes,
    validate_completed,
)
from .stage2_head import _sample_uniform_hyperparameters

SAMPLING_SEEDS = {"laptop": 20260831, "kaggle": 20260832}
NEW_COUNTS = {"laptop": 12, "kaggle": 13}
UNCHANGED_FIELDS = (
    "head_format",
    "seed",
    "epochs_per_trial",
    "continuation_epochs",
    "batch_size",
    "features_sha256",
    "imu_contract",
    "source_sha256",
    "questions",
    "validation_qa_ids",
    "training_subjects",
    "validation_subjects",
)


def signature(parameters: dict) -> str:
    return json.dumps(parameters, sort_keys=True, separators=(",", ":"), allow_nan=False)


def experiment_id(manifest: dict) -> str:
    payload = {key: value for key, value in manifest.items() if key != "experiment_id"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def build_manifest(parent: dict, parent_sha256: str, checkpoints: dict) -> dict:
    if set(checkpoints) != {str(trial) for trial in range(1, 26)}:
        raise ValueError("Exactly 25 completed parent checkpoints are required")
    if len(set(SAMPLING_SEEDS.values()) | {parent["seed"]}) != 3:
        raise ValueError("The two sampling seeds must differ from each other and the parent")
    result = deepcopy(parent)
    result.pop("experiment_id")
    result["format"] = 2
    result["parent_experiment_id"] = parent["experiment_id"]
    result["parent_manifest_sha256"] = parent_sha256
    result["parent_checkpoint_sha256"] = checkpoints
    result["sampling_seeds"] = dict(SAMPLING_SEEDS)
    result["new_trial_counts"] = dict(NEW_COUNTS)
    result["sampling_note"] = (
        "Independent sampling seeds; reject duplicates against all original 50 planned points "
        "and both new batches. Training and validation seed remain unchanged."
    )
    result["trials"] = deepcopy(parent["trials"][:25])
    for trial in result["trials"]:
        trial["worker"] = "completed_laptop"
    seen = {signature(trial["hyperparameters"]) for trial in parent["trials"]}
    for worker, count in NEW_COUNTS.items():
        accepted = 0
        # Extra candidates allow deterministic rejection without risking duplicate trials.
        candidates = _sample_uniform_hyperparameters(points=256, seed=SAMPLING_SEEDS[worker])
        for point in candidates:
            parameters = {key: point[key] for key in ACTIVE_HYPERPARAMETERS}
            key = signature(parameters)
            if key in seen:
                continue
            seen.add(key)
            result["trials"].append(
                {
                    "trial": len(result["trials"]) + 1,
                    "worker": worker,
                    "sampling_seed": SAMPLING_SEEDS[worker],
                    "hyperparameters": parameters,
                }
            )
            accepted += 1
            if accepted == count:
                break
        if accepted != count:
            raise ValueError("Insufficient distinct samples; refusing duplicate hyperparameters")
    result["experiment_id"] = experiment_id(result)
    return result


def validate_relationship(parent: dict, child: dict, parent_path: Path) -> None:
    if (
        child["parent_experiment_id"] != parent["experiment_id"]
        or child["parent_manifest_sha256"] != sha256_file(parent_path)
        or child["experiment_id"] != experiment_id(child)
    ):
        raise ValueError("Extension provenance or manifest identity changed")
    for key in UNCHANGED_FIELDS:
        if child[key] != parent[key]:
            raise ValueError(f"Training conditions changed: {key}")
    if [t["trial"] for t in child["trials"]] != list(range(1, 51)):
        raise ValueError("Expected trial IDs 1 through 50")
    if child["sampling_seeds"] != SAMPLING_SEEDS or child["new_trial_counts"] != NEW_COUNTS:
        raise ValueError("The authorized 12/13 allocation or sampling seeds changed")
    if any(t["worker"] != "completed_laptop" for t in child["trials"][:25]):
        raise ValueError("The completed parent trials must not be trained again")
    for old, retained in zip(parent["trials"][:25], child["trials"][:25], strict=True):
        if old["hyperparameters"] != retained["hyperparameters"]:
            raise ValueError("Completed hyperparameters changed")
    old_points = {signature(t["hyperparameters"]) for t in parent["trials"]}
    new_points = [signature(t["hyperparameters"]) for t in child["trials"][25:]]
    if len(set(new_points)) != 25 or old_points.intersection(new_points):
        raise ValueError("Duplicate hyperparameters in the extension")
    for worker, count in NEW_COUNTS.items():
        assigned = [t for t in child["trials"] if t["worker"] == worker]
        if len(assigned) != count or any(
            t.get("sampling_seed") != SAMPLING_SEEDS[worker] for t in assigned
        ):
            raise ValueError(f"Invalid {worker} trial allocation")


def prepare_extension(parent_run: Path, output: Path) -> dict:
    parent_path = parent_run / "limu9_experiment.json"
    parent = json.loads(parent_path.read_text())
    if source_hashes() != parent["source_sha256"]:
        raise ValueError("Original training source must remain unchanged")
    paths = sorted((parent_run / "laptop").glob("trial_*.pt"))
    if [p.name for p in paths] != [f"trial_{trial:02d}.pt" for trial in range(1, 26)]:
        raise ValueError("Exactly 25 completed laptop checkpoints are required")
    checkpoints = {}
    for trial, path in enumerate(paths, 1):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        validate_completed(checkpoint, parent)
        if checkpoint["search"]["best_trial"] != trial:
            raise ValueError("Checkpoint filename and trial ID disagree")
        checkpoints[str(trial)] = sha256_file(path)
    child = build_manifest(parent, sha256_file(parent_path), checkpoints)
    validate_relationship(parent, child, parent_path)
    if output.exists() and json.loads(output.read_text()) != child:
        raise ValueError("Refusing to overwrite an existing different extension")
    if not output.exists():
        atomic_json(output, child)
    return child


def select_extension_winner(
    parent_run: Path, child_run: Path, output: Path, *, stopped_search: bool = False
) -> None:
    parent_path = parent_run / "limu9_experiment.json"
    child_path = child_run / "limu9_experiment.json"
    parent = json.loads(parent_path.read_text())
    child = json.loads(child_path.read_text())
    validate_relationship(parent, child, parent_path)
    candidates = {}
    groups = [
        (parent_run / "laptop", parent, parent_path, set(range(1, 26))),
        (
            child_run / "laptop",
            child,
            child_path,
            {t["trial"] for t in child["trials"] if t["worker"] == "laptop"},
        ),
        (
            child_run / "kaggle",
            child,
            child_path,
            {t["trial"] for t in child["trials"] if t["worker"] == "kaggle"},
        ),
    ]
    for directory, manifest, manifest_path, expected_ids in groups:
        for path in sorted(directory.glob("trial_*.pt")):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            validate_completed(checkpoint, manifest)
            search = checkpoint["search"]
            trial = int(search["best_trial"])
            if trial in candidates or trial not in expected_ids:
                raise ValueError(f"Duplicate or incorrectly assigned trial {trial}")
            if trial <= 25 and sha256_file(path) != child["parent_checkpoint_sha256"][str(trial)]:
                raise ValueError(f"Original checkpoint {trial} changed after extension creation")
            candidates[trial] = {
                "trial": trial,
                "path": str(path.resolve()),
                "manifest_path": str(manifest_path.resolve()),
                "experiment_id": manifest["experiment_id"],
                "validation_accuracy": search["best_weighted_validation_accuracy"],
                "macro_accuracy": search["best_macro_validation_accuracy"],
            }
    missing = sorted(set(range(1, 51)) - candidates.keys())
    if missing and not stopped_search:
        raise ValueError(f"Cannot select before all 50 trials finish; missing {missing}")
    ranking = sorted(
        candidates.values(),
        key=lambda c: (-c["validation_accuracy"], -c["macro_accuracy"], c["trial"]),
    )
    stop = None
    unretrieved = []
    if stopped_search:
        stop = json.loads((child_run / "search_stop.json").read_text())
        if (
            stop.get("experiment_id") != child["experiment_id"]
            or stop.get("user_authorized_stop") is not True
            or stop.get("local_status") != "stopped"
            or stop.get("kaggle_status") not in {"CANCEL_ACKNOWLEDGED", "CANCELED", "CANCELLED"}
        ):
            raise ValueError("Stopped-search selection requires the recorded user stop request")
        local_ids = {trial for trial in candidates if trial <= 37}
        if local_ids != set(stop["completed_local_trials"]) or not set(range(1, 26)) <= local_ids:
            raise ValueError("Completed local checkpoints differ from the stop record")
        if not ranking:
            raise ValueError("No completed checkpoint is available")
        winner_score = ranking[0]["validation_accuracy"]
        for record in stop["kaggle_completed_observed"]:
            trial = record["trial"]
            score = record["best_validation_accuracy"]
            if (
                record["experiment_id"] != child["experiment_id"]
                or not 38 <= trial <= 50
                or record["epoch"] != 100
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("Invalid completed Kaggle log record")
            if trial not in candidates:
                if score >= winner_score:
                    raise ValueError("Retrieve the competitive Kaggle checkpoint before selection")
                unretrieved.append(record)
        # Do not silently discard a better checkpoint from either interrupted trial.
        for record in stop["interrupted_trials"]:
            score = record["best_validation_accuracy"]
            if not math.isfinite(score) or score >= winner_score:
                raise ValueError("An interrupted trial may be best; recover its checkpoint first")
    output.mkdir(parents=True, exist_ok=True)
    winner = ranking[0]
    # Preserve the winning checkpoint's original experiment ID and training manifest.
    shutil.copy2(winner["path"], output / "search_winner.pt")
    shutil.copy2(winner["manifest_path"], output / "winner_manifest.json")
    atomic_json(
        output / "search_ranking.json",
        {
            "experiment_id": child["experiment_id"],
            "parent_experiment_id": parent["experiment_id"],
            "winner": winner,
            "ranking": ranking,
            "selection_mode": "user_stopped_search" if stopped_search else "all_50_completed",
            "completed_checkpoints_validated": len(ranking),
            "unretrieved_lower_scoring_kaggle_results": unretrieved,
            "completed_trials_observed": len(ranking) + len(unretrieved),
            "missing_checkpoint_trials": missing,
            "search_stop_sha256": sha256_file(child_run / "search_stop.json") if stop else None,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare_extension(args.parent_run, args.output)
    print(
        json.dumps(
            {
                "experiment_id": manifest["experiment_id"],
                "retained_trials": 25,
                "new_trial_counts": manifest["new_trial_counts"],
                "sampling_seeds": manifest["sampling_seeds"],
                "training_seed": manifest["seed"],
                "unique_hyperparameter_points": len(
                    {signature(t["hyperparameters"]) for t in manifest["trials"]}
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
