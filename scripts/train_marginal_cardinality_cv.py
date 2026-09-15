"""Fixed Trial-36 CV with marginal-cardinality 0.3 and Sequence CTC025 loss."""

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

from cuhkx import stage2_head as stage
from cuhkx.hierarchical_cv_search import source_hashes, summarize_predictions
from cuhkx.limu_search import atomic_checkpoint, atomic_json, sha256_file

PARENT_BRANCH = "codex/joint-cardinality-marginal03-5fold"
PARENT_COMMIT = "ae7fec568ae309c5500652ed4caeb9e2266492d1"
SEQUENCE_LOSS_REFERENCE_BRANCH = "experiment/sequence-ctc025-permutation-category-crossattn"
SEQUENCE_LOSS_REFERENCE_COMMIT = "af4284b2049fd915a01c73c3d606ed20be88a7a7"
EXPERIMENT = "joint-cardinality-marginal03-sequence-ctc025-permutation-caption-v2-5fold"
TEXT_PROMPT_VERSION = "caption_ensemble_v2"
PARENT_FEATURE_SHA256 = "1d0045181915c2a2caa4cd4d0fbd54ec9fdfe2524889bf88c0fd27a3247f4bbd"
WEIGHT = 0.3
EPOCHS = 300
FOLDS = 5


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT, text=True).strip()


def install_caption_v2_cache(output, parent_cache, feature_hash):
    """Reuse parent media banks but materialize caption-v2 text from the new archive."""
    extract_raw_array = holdout_streaming.raw_array
    build_normalized_bank = holdout_streaming.normalized_bank

    def raw_array(archive, name, destination):
        if name == "text":
            return extract_raw_array(archive, name, destination)
        source = parent_cache / f"raw-{name}.npy"
        with archive.open(name + ".npy") as stream:
            version = np.lib.format.read_magic(stream)
            shape, _, _ = np.lib.format._read_array_header(stream, version)
        array = np.load(source, mmap_mode="c", allow_pickle=False).view(
            holdout_streaming.MappedArray
        )
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError(f"Parent cache shape/dtype mismatch for {name}")
        return array

    def normalized_bank(values, device, imu_encoder, original, cache):
        return build_normalized_bank(values, device, imu_encoder, original, cache)

    holdout_streaming.raw_array = raw_array
    holdout_streaming.normalized_bank = normalized_bank
    holdout_streaming.install_streaming(output, {"features_sha256": feature_hash})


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
    if campaign["features_sha256"] != PARENT_FEATURE_SHA256:
        raise ValueError("Campaign is not the verified parent Trial-36 feature source")
    trial = next(t for t in campaign["trials"] if t["id"] == 36)
    print("Verifying caption-v2 features and reusable parent media cache...", flush=True)
    feature_hash = sha256_file(args.features)
    with np.load(args.features, allow_pickle=False) as archive:
        required = {
            "text_prompt_version": TEXT_PROMPT_VERSION,
            "text_token_policy": "complete_to_position_limit",
            "text_source_archive_sha256": campaign["features_sha256"],
        }
        text_provenance = {
            key: str(archive[key].item()) if key in archive else None for key in required
        }
    if text_provenance != required:
        raise ValueError(
            "Features must be caption_ensemble_v2 text over the exact parent Trial-36 archive"
        )
    transfer = json.loads(args.cache_manifest.read_text())["files"]
    cache = args.campaign / "streaming_cache" / campaign["features_sha256"]
    hashes = {}
    for path in sorted(cache.glob("raw-*.npy")) if cache.is_dir() else ():
        key = (
            "project/artifacts/models/format31_holdout_20260907/streaming_cache/"
            + campaign["features_sha256"] + "/" + path.name
        )
        digest = sha256_file(path)
        if transfer.get(key) != digest:
            raise ValueError(f"Cached feature checksum mismatch: {path.name}")
        hashes[path.name] = digest
    args.output.mkdir(parents=True, exist_ok=True)
    if len(hashes) == 5:
        cache_strategy = "verified_parent_media_banks_plus_caption_v2_text"
        install_caption_v2_cache(args.output, cache, feature_hash)
    else:
        cache_strategy = "rebuild_streaming_banks_from_crc_preserved_caption_v2_archive"
        holdout_streaming.install_streaming(args.output, {"features_sha256": feature_hash})
    features = stage.FeatureSet.load(args.features)
    if len(features.qa_ids) != 4087:
        raise ValueError("Expected all 4,087 training questions")
    masks, folds = fold_records(features)
    hp = {
        **trial["hyperparameters"],
        "multi_marginal_cardinality_weight": WEIGHT,
        "sequence_ctc_loss_weight": stage.SEQUENCE_CTC_LOSS_WEIGHT,
        "sequence_permutation_loss_weight": stage.SEQUENCE_PERMUTATION_LOSS_WEIGHT,
    }
    config = {
        "experiment": EXPERIMENT,
        "parent_branch": PARENT_BRANCH,
        "parent_commit": PARENT_COMMIT,
        "sequence_loss_reference_branch": SEQUENCE_LOSS_REFERENCE_BRANCH,
        "sequence_loss_reference_commit": SEQUENCE_LOSS_REFERENCE_COMMIT,
        "implementation_commit": git("rev-parse", "HEAD"),
        "hyperparameters": hp, "parent_trial": trial,
        "multi_objective": "set_nll + 0.3 * final_joint_marginal_cardinality_nll",
        "sequence_objective": stage.SEQUENCE_OBJECTIVE,
        "sequence_ctc_loss_weight": stage.SEQUENCE_CTC_LOSS_WEIGHT,
        "sequence_permutation_loss_weight": stage.SEQUENCE_PERMUTATION_LOSS_WEIGHT,
        "sequence_pairwise_loss_weight": hp["sequence_pairwise_loss_weight"],
        "epochs_per_fold": EPOCHS, "folds": folds, "batch_size": 16,
        "initialization": "fresh_seed_42_plus_zero_based_fold",
        "sequence_decoder": "ctc", "hyperparameter_search": False,
        "optimizer": "AdamW", "scheduler": None, "gradient_clip_max_norm": 1.0,
        "precision": "float32", "features_sha256": feature_hash,
        "text_prompt_version": TEXT_PROMPT_VERSION,
        "text_feature_provenance": text_provenance,
        "cache_strategy": cache_strategy,
        "parent_cache_sha256": hashes,
        "source_sha256": source_hashes(),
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
    if args.memory_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)

    selected_folds = None
    if args.folds:
        selected_folds = [int(x.strip()) for x in args.folds.split(",")]
        for f in selected_folds:
            if f not in [1, 2, 3, 4, 5]:
                raise ValueError("Fold IDs must be 1,2,3,4,5")

    for fold, mask in enumerate(masks, 1):
        if selected_folds is not None and fold not in selected_folds:
            continue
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
            state = torch.load(resume_path, map_location="cpu")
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
                "sequence_objective", "sequence_ctc_loss_weight",
                "sequence_permutation_loss_weight", "sequence_pairwise_loss_weight",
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
                "sequence": progress["training_statistics"]["sequence"],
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
        final = torch.load(resume_path, map_location="cpu")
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
    
    if selected_folds is not None and len(selected_folds) < FOLDS:
        atomic_json(args.output / "progress.json", {"status": "partial_complete"})
        return
    
    finalize(args, features, config)



def finalize(args, features, config):
    for fold in range(1, FOLDS + 1):
        root = args.output / f"fold_{fold}"
        result_path = root / "result.json"
        best_model_path = root / "best_model.pt"
        if not result_path.exists() or not best_model_path.exists():
            raise RuntimeError(f"Fold {fold} is incomplete")
        result = json.loads(result_path.read_text())
        if result.get("epochs_completed") != EPOCHS:
            raise RuntimeError(f"Fold {fold} is incomplete (epochs_completed mismatch)")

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
    parser.add_argument("--folds", type=str, help="Comma separated list of 1-based fold IDs, e.g., 1,2,3")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--memory-fraction", type=float, default=1.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with run_lock(args.output):
        features, masks, config = prepare(args)
        if args.finalize_only:
            finalize(args, features, config)
        elif args.train:
            train(args, features, masks, config)


if __name__ == "__main__":
    main()
