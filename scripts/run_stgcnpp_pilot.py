"""Small paired, subject-disjoint QA pilot; never replace the selected checkpoint.

Both arms start from the same random initialization and use the parent's fixed
hyperparameters and subject partition. This is an integration pilot, not a
full-budget model selection experiment or evidence of leaderboard improvement.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from cuhkx.limu_search import atomic_checkpoint, atomic_json, sha256_file
from cuhkx.stage2_head import (
    HEAD_FORMAT_VERSION,
    FeatureSet,
    _aggregate_validation_accuracy,
    _fit_shared_categories,
    subject_from_path,
)
from cuhkx.stgcnpp_features import augment_archive

ROW_KEYS = (
    "qa_ids",
    "paths",
    "categories",
    "answers",
    "video",
    "modality_mask",
    "text",
    "multi_text",
    "sequence_text",
    "option_mask",
    "targets",
    "window_counts",
)


def run(args):
    if args.epochs < 1 or args.recordings_per_group < 1:
        raise ValueError("Epochs and recordings per source/subject must be positive")
    if args.output.exists():
        raise FileExistsError("Choose a new pilot directory to preserve prior results")
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    digest = sha256_file(args.features)
    if digest != manifest["features_sha256"] or digest != parent.get("features_sha256"):
        raise ValueError("Parent, manifest and baseline features must match")
    with np.load(args.features, allow_pickle=False) as archive:
        if str(archive["split"].item()) != "train":
            raise ValueError("Pilot requires labeled training data")
        if (
            "skeleton_encoder" in archive
            and str(archive["skeleton_encoder"].item()) != "handcrafted"
        ):
            raise ValueError("Pilot baseline must use the existing handcrafted skeleton features")
        paths = archive["paths"].astype(str)
        groups = {}
        for path in sorted(set(paths)):
            source = path.replace("\\", "/").split("/")[0]
            groups.setdefault((source, subject_from_path(path)), []).append(path)
        rng = np.random.default_rng(args.seed)
        selected_paths = set()
        for paths_in_group in groups.values():
            selected_paths.update(
                rng.choice(
                    paths_in_group,
                    min(args.recordings_per_group, len(paths_in_group)),
                    replace=False,
                ).tolist()
            )
        indices = np.flatnonzero(np.isin(paths, list(selected_paths)))
        arrays = {
            key: archive[key][indices] if key in ROW_KEYS else archive[key] for key in archive.files
        }
    args.output.mkdir(parents=True)
    baseline = args.output / "baseline.npz"
    learned = args.output / "stgcnpp.npz"
    np.savez_compressed(baseline, **arrays)
    del arrays
    gc.collect()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    begin = time.perf_counter()
    totals = augment_archive(
        baseline, learned, device=device, batch_size=16, data_dir=args.data_dir
    )
    extraction_seconds = time.perf_counter() - begin
    results = {}
    for name, path in (("baseline", baseline), ("stgcnpp", learned)):
        features = FeatureSet.load(path)
        subjects = np.asarray([subject_from_path(p) for p in features.paths])
        validation = np.isin(subjects, manifest["validation_subjects"])
        if not validation.any() or validation.all():
            raise ValueError("Pilot needs both training and held-out subjects")
        expected_validation = np.isin(features.qa_ids, manifest["validation_qa_ids"])
        if not np.array_equal(validation, expected_validation):
            raise ValueError("Pilot partition differs from parent")
        if set(subjects[~validation]) - set(manifest["training_subjects"]):
            raise ValueError("Pilot has unexpected training subjects")
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        begin = time.perf_counter()
        heads, report = _fit_shared_categories(
            features,
            validation,
            epochs=args.epochs,
            hyperparameters=parent["search"]["best_hyperparameters"],
            batch_size=32,
        )
        results[name] = {
            "overall_exact": _aggregate_validation_accuracy(report)[0],
            "training_seconds": time.perf_counter() - begin,
            "report": report,
            "training_rows": int((~validation).sum()),
            "validation_rows": int(validation.sum()),
        }
        atomic_checkpoint(
            args.output / f"{name}_head.pt",
            {
                "format_version": HEAD_FORMAT_VERSION,
                "dimension": 512,
                "modalities": list(features.modalities),
                "heads": heads,
                "default_windows": features.default_windows,
                "temporal_windows": features.temporal_windows,
                "imu_encoder": features.imu_encoder,
                "imu_contract": features.imu_contract,
                "skeleton_encoder": features.skeleton_encoder,
                "skeleton_contract": features.skeleton_contract,
                "seed": args.seed,
                "epochs": args.epochs,
                "report": report,
                "pilot_only": True,
                "features_sha256": sha256_file(path),
            },
        )
        del features, heads
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = {
        "purpose": "small paired integration pilot; not full-budget accuracy evidence",
        "baseline_source_sha256": digest,
        "parent_sha256": sha256_file(args.parent),
        "manifest_sha256": sha256_file(args.manifest),
        "seed": args.seed,
        "epochs": args.epochs,
        "initialization": "fresh_same_seed_both_arms;no_parent_weight_reuse",
        "hyperparameters": parent["search"]["best_hyperparameters"],
        "selected_recordings": len(selected_paths),
        "questions": len(indices),
        "training_subjects": manifest["training_subjects"],
        "validation_subjects": manifest["validation_subjects"],
        "extraction_seconds": extraction_seconds,
        "extraction": totals,
        "results": results,
    }
    atomic_json(args.output / "result.json", result)
    print(
        json.dumps(
            {
                key: {
                    "overall_exact": value["overall_exact"],
                    "validation_rows": value["validation_rows"],
                }
                for key, value in results.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--recordings-per-group", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
