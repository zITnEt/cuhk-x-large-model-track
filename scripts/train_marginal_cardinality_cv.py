"""Fixed Trial-36, five subject folds, 150 epochs, marginal-cardinality lambda 0.3."""

# ruff: noqa: E402 -- use this worktree with the shared virtualenv
from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import holdout_streaming
from train_joint_set_cardinality import install_readonly_cache

from cuhkx import stage2_head as stage
from cuhkx.hierarchical_cv_search import source_hashes, summarize_predictions
from cuhkx.limu_search import atomic_checkpoint, atomic_json, sha256_file

PARENT_COMMIT = "0820c5d"
WEIGHT = 0.3
EPOCHS = 150
FOLDS = 5


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT, text=True).strip()


@contextmanager
def run_lock(output):
    with (output / "run.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def fold_records(features):
    masks = stage.subject_cross_validation_masks(features.paths, folds=FOLDS, seed=42)
    subjects = np.array([stage.subject_from_path(path) for path in features.paths])
    coverage = np.stack(masks).sum(0)
    if len(set(features.qa_ids)) != len(features.qa_ids) or not np.all(coverage == 1):
        raise ValueError("Each unique question must be held out exactly once")
    records = []
    for fold, mask in enumerate(masks, 1):
        if set(subjects[mask]) & set(subjects[~mask]):
            raise ValueError("Subject leakage")
        if set(features.paths[mask]) & set(features.paths[~mask]):
            raise ValueError("Recording leakage")
        counts = {
            c: int(((features.categories == c) & mask).sum())
            for c in stage.TRAINABLE_CATEGORIES
        }
        if any(n == 0 or n == (features.categories == c).sum() for c, n in counts.items()):
            raise ValueError("Every category must appear in training and validation")
        records.append({
            "fold": fold, "seed": 42 + fold - 1,
            "validation_subjects": sorted(set(subjects[mask])),
            "validation_qa_ids": features.qa_ids[mask].tolist(),
            "validation_category_counts": counts,
            "training_rows": int((~mask).sum()), "validation_rows": int(mask.sum()),
        })
    return masks, records


def prepare(args):
    campaign = json.loads((args.campaign / "manifest.json").read_text())
    trial = next(t for t in campaign["trials"] if t["id"] == 36)
    print("Verifying original features and reusable read-only cache...", flush=True)
    feature_hash = sha256_file(args.features)
    if feature_hash != campaign["features_sha256"]:
        raise ValueError("Features differ from the parent Trial-36 archive")
    transfer = json.loads(args.cache_manifest.read_text())["files"]
    cache = args.campaign / "streaming_cache" / feature_hash
    hashes = {}
    for path in sorted(cache.glob("*.npy")):
        key = (
            "project/artifacts/models/format31_holdout_20260907/streaming_cache/"
            + feature_hash + "/" + path.name
        )
        digest = sha256_file(path)
        if transfer.get(key) != digest:
            raise ValueError(f"Cached feature checksum mismatch: {path.name}")
        hashes[path.name] = digest
    if len(hashes) != 8:
        raise ValueError("Expected the parent's five raw and three normalized banks")
    args.output.mkdir(parents=True, exist_ok=True)
    install_readonly_cache(args.output, args.campaign, campaign)
    features = stage.FeatureSet.load(args.features)
    if len(features.qa_ids) != 4087:
        raise ValueError("Expected all 4,087 training questions")
    masks, folds = fold_records(features)
    hp = {**trial["hyperparameters"], "multi_marginal_cardinality_weight": WEIGHT}
    config = {
        "experiment": "joint-cardinality-marginal03-5fold",
        "parent_branch": "experiment/joint-set-cardinality",
        "parent_commit": git("rev-parse", PARENT_COMMIT),
        "implementation_commit": git("rev-parse", "HEAD"),
        "hyperparameters": hp, "parent_trial": trial,
        "multi_objective": "set_nll + 0.3 * final_joint_marginal_cardinality_nll",
        "epochs_per_fold": EPOCHS, "folds": folds, "batch_size": 16,
        "initialization": "fresh_seed_42_plus_zero_based_fold",
        "sequence_decoder": "ctc", "hyperparameter_search": False,
        "optimizer": "AdamW", "scheduler": None, "gradient_clip_max_norm": 1.0,
        "precision": "float32", "features_sha256": feature_hash,
        "cache_sha256": hashes, "source_sha256": source_hashes(),
        "runner_sha256": sha256_file(Path(__file__)),
        "streaming_sha256": sha256_file(Path(holdout_streaming.__file__)),
        "cache_adapter_sha256": sha256_file(PROJECT / "scripts/train_joint_set_cardinality.py"),
        "campaign_manifest_sha256": sha256_file(args.campaign / "manifest.json"),
        "selection": "best_overall_validation_exact_then_macro; final_epoch_also_saved",
        "cv_caveat": "Parent HP and per-fold epochs selected using these data; not nested CV.",
    }
    path = args.output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Resume provenance changed; choose a new experiment directory")
    atomic_json(args.output / "preflight.json", config)
    print(json.dumps({
        "weight": WEIGHT, "epochs_per_fold": EPOCHS,
        "folds": [{k: v for k, v in f.items() if k != "validation_qa_ids"} for f in folds],
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }, indent=2), flush=True)
    return features, masks, config


def train(args, features, masks, config, *, require_clean_git=True):
    if require_clean_git and git("status", "--porcelain"):
        raise RuntimeError("Commit changes in this worktree before training")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    atomic_json(args.output / "manifest.json", config)
    atomic_json(args.output / "environment.json", {
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "pid": os.getpid(),
    })
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
    torch.cuda.set_per_process_memory_fraction(0.75)
    for fold, mask in enumerate(masks, 1):
        root = args.output / f"fold_{fold}"
        root.mkdir(exist_ok=True)
        result_path = root / "result.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result["epochs_completed"] != EPOCHS or not (root / "best_model.pt").is_file():
                raise ValueError("Incomplete fold marked complete")
            continue
        seed = 42 + fold - 1
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        resume_path = root / "resume.pt"
        history = root / "history.jsonl"
        state = None
        if resume_path.exists():
            state = torch.load(resume_path, map_location="cpu", weights_only=True)
            if state["provenance"] != config:
                raise ValueError("Checkpoint provenance mismatch")
            if history.exists():
                records = [json.loads(line) for line in history.read_text().splitlines() if line]
                history.write_text("".join(
                    json.dumps(r) + "\n" for r in records
                    if r["epochs_trained"] <= state["epochs_trained"]
                ))

        def after_epoch(progress):
            progress.update(provenance=config, scheduler_state=None)
            atomic_checkpoint(resume_path, progress)
            record = {k: progress[k] for k in (
                "epochs_trained", "best_epoch", "best_score", "validation_score",
                "validation_report", "train_eval_report", "training_statistics",
                "epoch_seconds", "learning_rates", "multi_marginal_cardinality_weight",
            )}
            with history.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            atomic_json(args.output / "progress.json", {
                "status": "training", "fold": fold, **record,
            })
            print(json.dumps({
                "fold": fold, "epoch": progress["epochs_trained"],
                "validation": progress["validation_score"],
                "multi": progress["training_statistics"]["multi"],
            }), flush=True)

        heads, report = stage._fit_shared_categories(
            features, mask, epochs=EPOCHS, hyperparameters=config["hyperparameters"],
            batch_size=16, sequence_decoder="ctc", training_statistics=True,
            epoch_callback=after_epoch, resume_state=state,
        )
        del state
        checkpoint = {
            "format_version": stage.HEAD_FORMAT_VERSION,
            "heads": heads, "hyperparameters": config["hyperparameters"],
            "modalities": list(features.modalities), "imu_encoder": features.imu_encoder,
            "imu_contract": features.imu_contract,
            "skeleton_encoder": features.skeleton_encoder,
            "skeleton_contract": features.skeleton_contract,
            "experiment": config, "fold": fold,
        }
        atomic_checkpoint(root / "best_model.pt", checkpoint)
        final = torch.load(resume_path, map_location="cpu", weights_only=True)
        final_heads = {"shared": {**heads["shared"], "state_dict": final["model_state"]}}
        atomic_checkpoint(root / f"final_{EPOCHS}e.pt", {**checkpoint, "heads": final_heads})
        stage._write_prediction_diagnostics(
            features, (mask,), [heads], config["hyperparameters"], root / "best_model.pt",
        )
        prediction_path = stage._prediction_diagnostic_paths(root / "best_model.pt")["predictions"]
        atomic_json(result_path, {
            "fold": fold, "epochs_completed": EPOCHS, "best_epoch": final["best_epoch"],
            "best_report": report, "final_report": final["validation_report"],
            "prediction_metrics": summarize_predictions(prediction_path),
        })
        del final, final_heads, checkpoint, heads
        torch.cuda.empty_cache()
    destination = args.output / "oof_predictions.jsonl"
    seen = set()
    with destination.with_suffix(".tmp").open("w", encoding="utf-8") as output:
        for fold in range(1, FOLDS + 1):
            path = stage._prediction_diagnostic_paths(
                args.output / f"fold_{fold}" / "best_model.pt",
            )["predictions"]
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row["split"] == "validation":
                    if row["qa_id"] in seen:
                        raise ValueError("Duplicate OOF question")
                    seen.add(row["qa_id"])
                    row["fold"] = fold
                    output.write(json.dumps(row) + "\n")
    if seen != set(features.qa_ids):
        raise ValueError("Incomplete OOF coverage")
    destination.with_suffix(".tmp").replace(destination)
    atomic_json(args.output / "result.json", {
        "status": "complete", "folds": FOLDS, "epochs_per_fold": EPOCHS,
        "oof_metrics": summarize_predictions(destination), "provenance": config,
    })
    atomic_json(args.output / "progress.json", {"status": "complete", "folds": FOLDS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with run_lock(args.output):
        features, masks, config = prepare(args)
        if args.train:
            train(args, features, masks, config)


if __name__ == "__main__":
    main()
