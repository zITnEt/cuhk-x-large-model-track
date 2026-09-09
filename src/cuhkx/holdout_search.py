"""Fixed subject-disjoint holdout search followed by one all-data refit."""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .hierarchical_cv_search import source_hashes, summarize_predictions
from .limu_search import atomic_checkpoint, atomic_json, sha256_file
from .stage2_head import (
    HEAD_FORMAT_VERSION,
    FeatureSet,
    _fit_shared_categories,
    _prediction_diagnostic_paths,
    _write_prediction_diagnostics,
    subject_from_path,
)


def holdout_split(paths, categories):
    """Closest attainable 20% with whole subjects; balance categories to break ties."""
    subjects = np.array([subject_from_path(p) for p in paths])
    names = sorted(set(subjects))
    labels = sorted(set(categories))
    counts = np.array(
        [[np.sum((subjects == s) & (categories == c)) for c in labels] for s in names]
    )
    totals = counts.sum(0)
    best = None
    for size in range(1, len(names)):
        for indices in itertools.combinations(range(len(names)), size):
            selected = counts[list(indices)].sum(0)
            if np.any(selected == 0) or np.any(selected == totals):
                continue
            score = (
                abs(int(selected.sum()) - len(paths) * 0.2),
                float(np.mean(np.abs(selected / totals - 0.2))),
                indices,
            )
            if best is None or score < best:
                best = score
    if best is None:
        raise ValueError("Cannot make a subject-disjoint split with all categories")
    return np.isin(subjects, [names[i] for i in best[2]])


def sample_trials(seed=20260907):
    rng = np.random.default_rng(seed)
    result = []
    for index in range(50):
        hp = {
            "classification_learning_rate": float(
                10 ** rng.uniform(np.log10(3e-5), np.log10(3e-4))
            ),
            "multi_learning_rate": float(10 ** rng.uniform(-4, -3)),
            "sequence_learning_rate": float(10 ** rng.uniform(-4, -3)),
            "weight_decay": float(10 ** rng.uniform(-4, np.log10(0.05))),
            "dropout": float(rng.uniform(0.05, 0.3)),
            "modality_dropout": float(rng.uniform(0.05, 0.3)),
            "sequence_pairwise_loss_weight": 0.1,
            "sequence_match_temperature": 1.0,
            "sequence_drop_percentile": 30.0,
            "sequence_drop_dtw_temperature": 0.1,
            "sequence_cluster_temperature": 0.1,
        }
        result.append(
            {"id": index + 1, "worker": "kaggle" if index < 25 else "laptop", "hyperparameters": hp}
        )
    return result


def prepare(features_path, output):
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    with np.load(features_path, allow_pickle=False) as cache:
        paths, ids = cache["paths"].astype(str), cache["qa_ids"].astype(str)
        categories = cache["categories"].astype(str)
    mask = holdout_split(paths, categories)
    subjects = np.array([subject_from_path(p) for p in paths])
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate question IDs")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "format31-holdout-20260907",
        "format_version": HEAD_FORMAT_VERSION,
        "seed": 42,
        "sampling_seed": 20260907,
        "epochs": 80,
        "final_epochs": 80,
        "batch_size": 16,
        "features_sha256": sha256_file(features_path),
        "source_sha256": source_hashes(),
        "total_rows": len(ids),
        "split": {
            "validation_qa_ids": ids[mask].tolist(),
            "training_qa_ids": ids[~mask].tolist(),
            "validation_subjects": sorted(set(subjects[mask])),
            "training_subjects": sorted(set(subjects[~mask])),
            "validation_rows": int(mask.sum()),
            "training_rows": int((~mask).sum()),
            "category_counts": {
                c: {
                    "train": int(((categories == c) & ~mask).sum()),
                    "validation": int(((categories == c) & mask).sum()),
                }
                for c in sorted(set(categories))
            },
        },
        "trials": sample_trials(),
        "selection": "Best validation exact accuracy; ties: lower validation NLL, then trial ID. "
        "This is a tuning holdout, not an unbiased test estimate.",
    }
    atomic_json(manifest_path, manifest)
    snapshot = output / "runtime" / "cuhkx"
    snapshot.mkdir(parents=True)
    for filename in manifest["source_sha256"]:
        shutil.copy2(Path(__file__).parent / filename, snapshot / filename)
    print(json.dumps(manifest["split"], default=str), flush=True)


class SessionBudgetReached(Exception):
    pass


def select_winner(manifest, result_root, manifest_hash):
    results = []
    for trial in manifest["trials"]:
        path = result_root / trial["worker"] / f"trial_{trial['id']:02d}" / "result.json"
        if not path.exists():
            raise ValueError(f"Cannot refit before all 50 trials finish: missing {path}")
        result = json.loads(path.read_text())
        if (
            result["manifest_sha256"] != manifest_hash
            or result["trial"] != trial
            or result["epochs_completed"] != manifest["epochs"]
            or result["statistics"]["validation"]["rows"] != manifest["split"]["validation_rows"]
        ):
            raise ValueError(f"Invalid/incomplete trial provenance: {path}")
        results.append(result)
    if len(results) != 50 or len({r["trial"]["id"] for r in results}) != 50:
        raise ValueError("Expected 50 distinct completed configurations")
    return min(
        results,
        key=lambda r: (
            -r["statistics"]["validation"]["accuracy"],
            r["statistics"]["validation"]["nll"],
            r["trial"]["id"],
        ),
    )


def run(args):
    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text())
    manifest_hash = sha256_file(args.manifest)
    if source_hashes() != manifest["source_sha256"]:
        raise ValueError("Source changed: use frozen runtime")
    if sha256_file(args.features) != manifest["features_sha256"]:
        raise ValueError("Feature checksum differs")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    refit = args.command == "refit"
    if refit:
        winner = select_winner(manifest, args.output, manifest_hash)
        trials = [winner["trial"]]
        atomic_json(args.output / "winner.json", winner)
    else:
        trials = [t for t in manifest["trials"] if t["worker"] == args.worker]
    root = args.output / ("final_all_data" if refit else args.worker)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(
        root / "environment.json",
        {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "manifest_sha256": manifest_hash,
        },
    )
    features = FeatureSet.load(args.features)
    if set(features.qa_ids) != set(
        manifest["split"]["training_qa_ids"] + manifest["split"]["validation_qa_ids"]
    ):
        raise ValueError("Question IDs differ from manifest")
    validation = (
        np.zeros(len(features.qa_ids), dtype=bool)
        if refit
        else np.isin(features.qa_ids, manifest["split"]["validation_qa_ids"])
    )
    epochs = manifest["final_epochs"] if refit else manifest["epochs"]
    started = time.monotonic()
    for trial in trials:
        trial_root = root if refit else root / f"trial_{trial['id']:02d}"
        trial_root.mkdir(parents=True, exist_ok=True)
        result_path = trial_root / "result.json"
        if result_path.exists():
            previous = json.loads(result_path.read_text())
            if (
                previous["manifest_sha256"] != manifest_hash
                or previous["epochs_completed"] != epochs
            ):
                raise ValueError("Existing result provenance differs")
            continue
        hp = trial["hyperparameters"]
        resume = trial_root / "resume.pt"
        final = trial_root / ("final_200e.pt" if refit else "selected.pt")
        torch.manual_seed(manifest["seed"])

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
            record.update(
                trial=trial["id"], status="training", all_data=refit, manifest_sha256=manifest_hash
            )
            atomic_json(root / "progress.json", record)
            with (trial_root / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            print(
                json.dumps(
                    {
                        k: record[k]
                        for k in (
                            "trial",
                            "epochs_trained",
                            "best_score",
                            "epoch_seconds",
                            "all_data",
                        )
                    }
                ),
                flush=True,
            )
            if time.monotonic() - started > args.session_hours * 3600:
                atomic_json(root / "progress.json", {**record, "status": "paused"})
                raise SessionBudgetReached

        if final.exists():
            checkpoint = torch.load(final, map_location="cpu", weights_only=True)
            if checkpoint["manifest_sha256"] != manifest_hash:
                raise ValueError("Checkpoint provenance differs")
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
                epochs=epochs,
                hyperparameters=hp,
                batch_size=manifest["batch_size"],
                sequence_decoder="ctc",
                resume_state=state,
                epoch_callback=after_epoch,
                training_statistics=True,
                train_on_all_data=refit,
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
                "trial": trial,
                "manifest_sha256": manifest_hash,
                "all_data": refit,
            }
            atomic_checkpoint(final, checkpoint)
            del state
        torch.cuda.empty_cache()
        _write_prediction_diagnostics(features, (validation,), [heads], hp, final)
        statistics = summarize_predictions(_prediction_diagnostic_paths(final)["predictions"])
        atomic_json(
            result_path,
            {
                "trial": trial,
                "manifest_sha256": manifest_hash,
                "epochs_completed": epochs,
                "all_data": refit,
                "statistics": statistics,
            },
        )
        # Completed runs retain selected model, full epoch history and prediction ledger.
        # Only unfinished runs need the larger optimizer/RNG resume checkpoint.
        if resume.exists():
            resume.unlink()
        del heads, checkpoint
        torch.cuda.empty_cache()
    atomic_json(
        root / "progress.json",
        {"status": "complete", "all_data": refit, "manifest_sha256": manifest_hash},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "refit"))
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=("laptop", "kaggle"))
    parser.add_argument("--session-hours", type=float, default=1000)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.features, args.output)
    else:
        if args.manifest is None or (args.command == "run" and args.worker is None):
            parser.error("run/refit requires manifest; run also requires worker")
        try:
            run(args)
        except SessionBudgetReached:
            print("Session paused after checkpoint; resume with the same output.", flush=True)


if __name__ == "__main__":
    main()
