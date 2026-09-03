"""Paired R-Drop continuation pilot; does not replace the production checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .limu_search import atomic_checkpoint, atomic_json, sha256_file
from .sequence_experiment import validation_partition
from .stage2_head import (
    HEAD_FORMAT_VERSION,
    FeatureSet,
    _aggregate_validation_accuracy,
    _fit_shared_categories,
    _load_saved_shared_head,
    _normalized_feature_tensor,
    _shared_validation_report,
)


def evaluate_checkpoint(features, validation, heads, hyperparameters, batch_size):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load_saved_shared_head(heads["shared"]).to(device)
    video = _normalized_feature_tensor(
        features.video, device=device, imu_encoder=features.imu_encoder
    )
    text = _normalized_feature_tensor(features.text, device=device)
    modalities = torch.as_tensor(features.modality_mask, device=device)
    options = torch.as_tensor(features.option_mask, device=device)
    targets = torch.as_tensor(features.targets, device=device)
    with torch.no_grad():
        reports = {
            name: _shared_validation_report(
                model, features, selection, video, text, modalities, options, targets,
                hyperparameters, batch_size=batch_size,
            )
            for name, selection in (("training", ~validation), ("validation", validation))
        }
    return {name: {
        "overall_exact": _aggregate_validation_accuracy(report)[0],
        "categories": {cat: {
            "rows": item["validation_rows"], "exact": item["validation_exact_accuracy"],
        } for cat, item in report.items()},
    } for name, report in reports.items()}


def run(args):
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("Epochs and batch size must be positive")
    if not np.isfinite(args.weight) or args.weight <= 0:
        raise ValueError("R-Drop experimental weight must be finite and positive")
    checkpoint = torch.load(args.head, map_location="cpu", weights_only=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if checkpoint["format_version"] != HEAD_FORMAT_VERSION or "fold_heads" in checkpoint:
        raise ValueError("Requires a current single-split checkpoint")
    feature_hash = sha256_file(args.features)
    if (
        checkpoint.get("features_sha256") != feature_hash
        or manifest["features_sha256"] != feature_hash
        or checkpoint.get("experiment_id") != manifest["experiment_id"]
    ):
        raise ValueError("Parent, split manifest and features must describe the same experiment")
    with np.load(args.features, allow_pickle=False) as cache:
        if str(cache["split"].item()) != "train":
            raise ValueError("Regularization experiments require labeled training features")
    features = FeatureSet.load(args.features)
    validation = validation_partition(features, manifest)
    if (
        checkpoint["imu_encoder"] != features.imu_encoder
        or checkpoint["imu_contract"] != features.imu_contract
        or checkpoint.get("skeleton_encoder", "handcrafted") != features.skeleton_encoder
        or checkpoint.get("skeleton_contract", "") != features.skeleton_contract
        or tuple(checkpoint["modalities"]) != features.modalities
    ):
        raise ValueError("Checkpoint and feature contracts differ")
    args.output.mkdir(parents=True, exist_ok=False)
    source_output = args.output / "source" / "cuhkx"
    source_output.mkdir(parents=True)
    # Capture the exact source used by both arms, including concurrent workspace work.
    hashes = {}
    for source in Path(__file__).parent.glob("*.py"):
        hashes[source.name] = sha256_file(source)
        shutil.copyfile(source, source_output / source.name)
    config = {
        "parent": str(args.head.resolve()), "parent_sha256": sha256_file(args.head),
        "features_sha256": feature_hash, "source_sha256": hashes,
        "seed": args.seed, "epochs_per_arm": args.epochs, "batch_size": args.batch_size,
        "control_weight": 0.0, "rdrop_weight": args.weight,
        "target_categories": ["multi", "emotion"],
        "all_categories_continue_training": True,
        "paired_design": "same initialization, seed, batches, 2 dropout passes, optimizer",
        "selection": "overall validation exact; macro exact tie-break; parent epoch 0 eligible",
        "training_subjects": manifest["training_subjects"],
        "validation_subjects": manifest["validation_subjects"],
        "limitation": "Continuation of a selected model on reused validation; pilot only",
    }
    atomic_json(args.output / "manifest.json", config)
    hyperparameters = checkpoint["search"]["best_hyperparameters"]
    torch.set_num_threads(4)
    results = {"parent": evaluate_checkpoint(
        features, validation, checkpoint["heads"], hyperparameters, args.batch_size
    )}
    atomic_json(args.output / "comparison.json", results)
    print(json.dumps({"parent": results["parent"]}), flush=True)
    for name, weight in (("two_pass_control", 0.0), ("rdrop", args.weight)):
        # Refuse comparisons across source revisions if another task edits the trainer.
        if any(sha256_file(Path(__file__).parent / key) != value for key, value in hashes.items()):
            raise RuntimeError("Training source changed during experiment; use captured source")
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        started = time.monotonic()
        history = []

        def record(state):
            entry = {
                "run": name, "epoch": state["epochs_trained"],
                "overall_exact": state["validation_score"][0],
                "best_overall_exact": state["best_score"][0],
                "best_epoch": state["best_epoch"],
                "categories": {cat: item["validation_exact_accuracy"]
                               for cat, item in state["validation_report"].items()},
                "seconds": round(time.monotonic() - started, 2),
            }
            history.append(entry)
            atomic_json(args.output / f"{name}_progress.json", entry)
            atomic_json(args.output / f"{name}_history.json", history)
            print(json.dumps(entry), flush=True)

        heads, report = _fit_shared_categories(
            features, validation, epochs=args.epochs, hyperparameters=hyperparameters,
            batch_size=args.batch_size, initial_state_dict=checkpoint["heads"]["shared"][
                "state_dict"
            ], epoch_callback=record, rdrop_weight=weight,
        )
        output = deepcopy(checkpoint)
        output["heads"], output["report"] = heads, report
        output["parent_search"] = output.pop("search")
        output["phase"] = "regularization_pilot"
        output["epochs"] = output["epochs_trained"] = args.epochs
        output["regularization_experiment"] = {**config, "run": name, "weight": weight}
        atomic_checkpoint(args.output / f"{name}.pt", output)
        results[name] = {
            "selected_epoch": heads["shared"]["best_epoch"],
            **evaluate_checkpoint(features, validation, heads, hyperparameters, args.batch_size),
        }
        atomic_json(args.output / "comparison.json", results)
        print(json.dumps({"completed": name, "results": results[name]}), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "head", "manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
