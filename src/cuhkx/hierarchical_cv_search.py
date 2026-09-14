"""Resumable 50-configuration, subject-disjoint hierarchical model search."""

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
    subject_cross_validation_masks,
    subject_from_path,
)


def source_hashes():
    return {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def prepare(features_path, manifest_path):
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    with np.load(features_path, allow_pickle=False) as cache:
        paths, ids = cache["paths"].astype(str), cache["qa_ids"].astype(str)
        categories = cache["categories"].astype(str)
    folds = subject_cross_validation_masks(paths, folds=3, seed=42)
    subjects = np.array([subject_from_path(p) for p in paths])
    assert np.all(np.stack(folds).sum(0) == 1)
    split_records = []
    for mask in folds:
        assert not set(subjects[mask]) & set(subjects[~mask])
        counts = {c: int(((categories == c) & mask).sum()) for c in np.unique(categories)}
        assert all(0 < n < (categories == c).sum() for c, n in counts.items())
        split_records.append(
            {
                "subjects": sorted(set(subjects[mask])),
                "qa_ids": ids[mask].tolist(),
                "category_counts": counts,
            }
        )
    rng = np.random.default_rng(42)
    trials = []
    for i in range(50):
        hp = {
            k: float(10 ** rng.uniform(-4.5, -2.7))
            for k in (
                "classification_learning_rate",
                "multi_learning_rate",
                "sequence_learning_rate",
            )
        }
        hp.update(
            weight_decay=float(10 ** rng.uniform(-5, -1)),
            dropout=float(rng.uniform(0.05, 0.3)),
            modality_dropout=float(rng.uniform(0.05, 0.3)),
            sequence_match_temperature=1.0,
            sequence_drop_percentile=30.0,
            sequence_drop_dtw_temperature=0.1,
            sequence_cluster_temperature=0.1,
        )
        trials.append(
            {"id": i + 1, "worker": "kaggle" if i < 25 else "laptop", "hyperparameters": hp}
        )
    atomic_json(
        manifest_path,
        {
            "seed": 42,
            "epochs": 100,
            "batch_size": 16,
            "features_sha256": sha256_file(features_path),
            "source_sha256": source_hashes(),
            "folds": split_records,
            "trials": trials,
            "selection_note": "CV tunes hyperparameters; its maximum is not an unbiased test score.",
        },
    )


def summarize_predictions(path):
    groups = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            correct = row["predicted_answer"] == row["correct_answer"]
            prefix = (
                "set"
                if row["category"] == "multi"
                else ("permutation" if row["category"] == "sequence" else "option")
            )
            labels = row["sequence_labels"] if prefix == "permutation" else row[prefix + "_labels"]
            probs = np.asarray(row[prefix + "_probabilities"])
            target = labels.index(row["correct_answer"])
            nll = float(-np.log(max(probs[target], 1e-30)))
            brier = float(np.sum((probs - np.eye(len(probs))[target]) ** 2))
            for key in (
                row["split"],
                row["split"] + "/category/" + row["category"],
                row["split"] + "/subject/" + row["subject"],
            ):
                g = groups.setdefault(
                    key,
                    {"rows": 0, "correct": 0, "nll_sum": 0.0, "brier_sum": 0.0, "confusion": {}},
                )
                g["rows"] += 1
                g["correct"] += int(correct)
                g["nll_sum"] += nll
                g["brier_sum"] += brier
                pair = row["correct_answer"] + "->" + row["predicted_answer"]
                g["confusion"][pair] = g["confusion"].get(pair, 0) + 1
    for g in groups.values():
        g.update(
            accuracy=g["correct"] / g["rows"],
            nll=g["nll_sum"] / g["rows"],
            brier=g["brier_sum"] / g["rows"],
        )
    return groups


class SessionBudgetReached(Exception):
    pass


def run(args):
    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text())
    if source_hashes() != manifest["source_sha256"]:
        raise ValueError("Source changed: run the frozen source snapshot")
    if sha256_file(args.features) != manifest["features_sha256"]:
        raise ValueError("Feature checksum differs")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this search")
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.output / "environment.json",
        {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "worker": args.worker,
        },
    )
    features = FeatureSet.load(args.features)
    started = time.monotonic()
    for trial in manifest["trials"]:
        if trial["worker"] != args.worker:
            continue
        hp = trial["hyperparameters"]
        reports = []
        for fold, split in enumerate(manifest["folds"]):
            root = args.output / f"trial_{trial['id']:02d}" / f"fold_{fold}"
            root.mkdir(parents=True, exist_ok=True)
            result = root / "statistics.json"
            if result.exists():
                reports.append(json.loads(result.read_text()))
                continue
            validation = np.isin(features.qa_ids, split["qa_ids"])
            assert int(validation.sum()) == len(split["qa_ids"])
            final, resume = root / "selected.pt", root / "resume.pt"
            torch.manual_seed(manifest["seed"] + fold)

            def after_epoch(progress):
                atomic_checkpoint(resume, progress)
                record = {
                    k: progress[k]
                    for k in (
                        "epochs_trained",
                        "best_epoch",
                        "best_score",
                        "validation_score",
                        "validation_report",
                        "train_eval_report",
                        "training_statistics",
                        "epoch_seconds",
                        "learning_rates",
                        "cuda_peak_allocated_bytes",
                    )
                }
                record.update(trial=trial["id"], fold=fold, status="training")
                atomic_json(args.output / "progress.json", record)
                with (root / "history.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                print(
                    json.dumps(
                        {
                            k: record[k]
                            for k in (
                                "trial",
                                "fold",
                                "epochs_trained",
                                "best_score",
                                "epoch_seconds",
                            )
                        }
                    ),
                    flush=True,
                )
                if time.monotonic() - started > args.session_hours * 3600:
                    atomic_json(args.output / "progress.json", {**record, "status": "paused"})
                    raise SessionBudgetReached

            if final.exists():
                checkpoint = torch.load(final, map_location="cpu", weights_only=True)
                heads = checkpoint["heads"]
            else:
                state = (
                    torch.load(resume, map_location="cpu", weights_only=True)
                    if resume.exists()
                    else None
                )
                heads, report = _fit_shared_categories(
                    features,
                    validation,
                    epochs=manifest["epochs"],
                    hyperparameters=hp,
                    batch_size=manifest["batch_size"],
                    sequence_decoder="ctc",
                    resume_state=state,
                    epoch_callback=after_epoch,
                    training_statistics=True,
                )
                checkpoint = {
                    "format_version": HEAD_FORMAT_VERSION,
                    "dimension": 512,
                    "modalities": list(features.modalities),
                    "imu_encoder": features.imu_encoder,
                    "imu_contract": features.imu_contract,
                    "skeleton_encoder": features.skeleton_encoder,
                    "skeleton_contract": features.skeleton_contract,
                    "iv2_resolution_contract": features.iv2_resolution_contract,
                    "text_prompt_version": features.text_prompt_version,
                    "multi_query_prompt_version": features.multi_query_prompt_version,
                    "default_windows": 64,
                    "temporal_windows": 64,
                    "heads": heads,
                    "report": report,
                    "trial": trial,
                    "fold": fold,
                    "manifest_sha256": sha256_file(args.manifest),
                }
                atomic_checkpoint(final, checkpoint)
                del state
            torch.cuda.empty_cache()
            _write_prediction_diagnostics(features, (validation,), [heads], hp, final)
            stats = summarize_predictions(_prediction_diagnostic_paths(final)["predictions"])
            atomic_json(result, stats)
            reports.append(stats)
            del heads, checkpoint
            torch.cuda.empty_cache()
        n = sum(r["validation"]["rows"] for r in reports)
        atomic_json(
            args.output / f"trial_{trial['id']:02d}" / "cv_summary.json",
            {
                "trial": trial,
                "validation_rows": n,
                "oof_accuracy": sum(r["validation"]["correct"] for r in reports) / n,
                "fold_accuracy": [r["validation"]["accuracy"] for r in reports],
                "fold_std": float(np.std([r["validation"]["accuracy"] for r in reports])),
            },
        )
    atomic_json(args.output / "progress.json", {"status": "complete", "worker": args.worker})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=("laptop", "kaggle"))
    parser.add_argument("--session-hours", type=float, default=1000)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.features, args.manifest)
    else:
        if args.output is None or args.worker is None:
            parser.error("run requires --output and --worker")
        try:
            run(args)
        except SessionBudgetReached:
            print("Session budget reached; rerun with the same output to resume.", flush=True)


if __name__ == "__main__":
    main()
