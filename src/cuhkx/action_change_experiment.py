"""Resumable CE/fixed-target/text-target emotion experiments on frozen features.

Defaults to fresh shared-head training, not continuation of an overfit checkpoint.
The base head supplies feature contracts and hyperparameters. Never promotes a run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .action_change import ActionChangeTargets
from .limu_search import atomic_checkpoint, atomic_json, sha256_file
from .regularization_experiment import evaluate_checkpoint
from .sequence_experiment import validation_partition
from .stage2_head import HEAD_FORMAT_VERSION, FeatureSet, _fit_shared_categories


def package_hashes():
    return {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def run(args):
    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.weight) or args.weight < 0:
        raise ValueError("Epochs/batch size must be positive and weight finite/nonnegative")
    template = torch.load(args.base_head, map_location="cpu", weights_only=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if template["format_version"] != HEAD_FORMAT_VERSION or "fold_heads" in template:
        raise ValueError("Requires a current-format, single-split base head")
    feature_hash = sha256_file(args.features)
    if (
        feature_hash != manifest["features_sha256"]
        or feature_hash != template.get("features_sha256")
        or manifest["experiment_id"] != template.get("experiment_id")
    ):
        raise ValueError("Base head, feature cache and split manifest do not match")
    with np.load(args.features, allow_pickle=False) as archive:
        if str(archive["split"].item()) != "train":
            raise ValueError("Experiments require labeled training features")
    features = FeatureSet.load(args.features)
    validation = validation_partition(features, manifest)
    if (
        template["imu_encoder"] != features.imu_encoder
        or template["imu_contract"] != features.imu_contract
        or template.get("skeleton_encoder", "handcrafted") != features.skeleton_encoder
        or template.get("skeleton_contract", "") != features.skeleton_contract
        or tuple(template["modalities"]) != features.modalities
    ):
        raise ValueError("Base head and feature modality/IMU contracts differ")
    targets = ActionChangeTargets.load(args.targets)
    if targets.metadata["features_sha256"] != feature_hash:
        raise ValueError("Targets were prepared for different frozen features")
    _, _, target_contract = targets.aligned(features, validation)
    hyperparameters = template["search"]["best_hyperparameters"]
    weight = 0.0 if args.variant == "ce" else args.weight
    target_type = "fixed" if args.variant == "fixed" else "text"
    source_hashes = package_hashes()
    config = {
        "version": 1,
        "variant": args.variant,
        "weight": weight,
        "target": target_type,
        "initialization": args.initialization,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "base_head_sha256": sha256_file(args.base_head),
        "features_sha256": feature_hash,
        "targets_sha256": sha256_file(args.targets),
        "target_contract": target_contract,
        "split_manifest_sha256": sha256_file(args.manifest),
        "training_subjects": manifest["training_subjects"],
        "validation_subjects": manifest["validation_subjects"],
        "hyperparameters": hyperparameters,
        "source_sha256": source_hashes,
        "selection": "overall validation exact then macro exact at one common checkpoint",
        "rdrop": None,
        "all_categories_train": True,
        "limitation": "Reused development subjects/hyperparameters; not a test estimate",
        "runtime": {
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "tf32": False,
            "torch_threads": 4,
        },
    }
    experiment_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    config["experiment_id"] = experiment_id
    resume_state, history = None, []
    if args.resume:
        recorded = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
        if recorded != config:
            raise ValueError(
                "Resume requires identical sources, targets, split and training settings"
            )
        resumed = torch.load(args.output / "resume.pt", map_location="cpu", weights_only=True)
        if resumed["experiment_id"] != experiment_id:
            raise ValueError("Resume state belongs to a different experiment")
        resume_state, history = resumed["training_state"], resumed["history"]
        if args.epochs < resume_state["epochs_trained"]:
            raise ValueError("Requested total epochs precede the resume state")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        snapshot = args.output / "source" / "cuhkx"
        snapshot.mkdir(parents=True)
        for name in source_hashes:
            shutil.copyfile(Path(__file__).with_name(name), snapshot / name)
        atomic_json(args.output / "manifest.json", config)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    def record(state):
        entry = {
            "epoch": state["epochs_trained"],
            "best_epoch": state["best_epoch"],
            "overall_exact": state["validation_score"][0],
            "best_overall_exact": state["best_score"][0],
            "categories": {
                key: value["validation_exact_accuracy"]
                for key, value in state["validation_report"].items()
            },
            "emotion_training": state["emotion_training"],
        }
        history.append(entry)
        # One atomic artifact is authoritative for both history and resumable weights.
        atomic_checkpoint(
            args.output / "resume.pt",
            {
                "experiment_id": experiment_id,
                "training_state": state,
                "history": history,
            },
        )
        atomic_json(args.output / "history.json", {"epochs": history})
        print(json.dumps(entry), flush=True)

    heads, report = _fit_shared_categories(
        features,
        validation,
        epochs=args.epochs,
        hyperparameters=hyperparameters,
        batch_size=args.batch_size,
        resume_state=resume_state,
        initial_state_dict=(
            template["heads"]["shared"]["state_dict"] if args.initialization == "parent" else None
        ),
        epoch_callback=record,
        action_change=targets,
        action_change_weight=weight,
        action_change_target=target_type,
    )
    if package_hashes() != source_hashes:
        raise RuntimeError("Sources changed during training; rerun from the saved source snapshot")
    output = deepcopy(template)
    output["parent_search"] = output.pop("search")
    output["parent_experiment_id"] = output["experiment_id"]
    output.update(
        {
            "heads": heads,
            "report": report,
            "experiment_id": experiment_id,
            "source_sha256": source_hashes,
            "phase": "action_change_experiment",
            "epochs": args.epochs,
            "epochs_trained": args.epochs,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "action_change_experiment": config,
        }
    )
    atomic_checkpoint(args.output / "best.pt", output)
    metrics = evaluate_checkpoint(features, validation, heads, hyperparameters, args.batch_size)
    result = {"selected_epoch": heads["shared"]["best_epoch"], **metrics}
    atomic_json(args.output / "results.json", result)
    print(json.dumps({"completed": args.variant, "results": result}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "base-head", "manifest", "targets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--variant", choices=("ce", "fixed", "text"), default="text")
    parser.add_argument("--weight", type=float, default=0.1)
    parser.add_argument("--initialization", choices=("scratch", "parent"), default="scratch")
    parser.add_argument(
        "--epochs", type=int, default=100, help="Total epochs, including resumed ones"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
