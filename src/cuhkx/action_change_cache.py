"""Build split-specific emotion targets without re-extracting video/sensor features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from .action_change import ActionChangeTargets, dataset_identity, no_antonym_delta
from .limu_search import sha256_file
from .sequence_experiment import validation_partition
from .stage2 import DEFAULT_UPSTREAM_REVISION, Stage2Backend, checkpoint_path, model_id


def feature_annotations(path):
    """Read only small arrays from the feature archive, not its video tensor."""
    with np.load(path, allow_pickle=False) as cache:
        if str(cache["split"].item()) != "train":
            raise ValueError("Action-change supervision requires labeled training features")
        result = SimpleNamespace(
            **{
                key: cache[key]
                for key in (
                    "qa_ids",
                    "paths",
                    "categories",
                    "answers",
                    "option_mask",
                )
            }
        )
        result.model_id = str(cache["model_id"].item())
        result.upstream_revision = str(cache["upstream_revision"].item())
    return result


def _clean(value):
    return " ".join(str(value).split()).casefold()


def training_pairs(features, validation, frame):
    """Only training answers are consulted; multi-action clips are not expanded."""
    required = {"qa_id", "source", "path", "category", "answer", "A", "B", "C", "D"}
    if not required.issubset(frame.columns) or frame.qa_id.duplicated().any():
        raise ValueError("Training CSV requires unique QA ids and answer/option columns")
    if set(frame.qa_id) != set(features.qa_ids):
        raise ValueError("Training CSV and feature QA ids differ")
    rows = frame.set_index("qa_id")
    train = rows.loc[features.qa_ids[~validation]].copy()
    positions = {str(q): i for i, q in enumerate(features.qa_ids)}
    for qa_id, row in train.iterrows():
        i = positions[qa_id]
        if (
            row["path"].replace("\\", "/") != str(features.paths[i]).replace("\\", "/")
            or row["category"] != features.categories[i]
            or row["answer"] != features.answers[i]
            or [bool(str(row[c]).strip()) for c in "ABCD"] != features.option_mask[i].tolist()
        ):
            raise ValueError(f"Training annotations disagree with features for {qa_id}")
    multi = {}
    for qa_id, row in train[train.category.eq("multi")].iterrows():
        key = (row["source"], row["path"].replace("\\", "/"))
        multi.setdefault(key, []).append((qa_id, row))
    pairs = []
    for qa_id, row in train[train.category.eq("emotion")].iterrows():
        key = (row["source"], row["path"].replace("\\", "/"))
        candidates = multi.get(key, [])
        if len(candidates) != 1:
            continue
        action_id, action_row = candidates[0]
        answer = str(action_row["answer"]).strip().upper()
        if len(answer) != 1:
            continue
        emotion_answer = str(row["answer"]).strip().upper()
        if answer not in "ABCD" or emotion_answer not in tuple("ABCD"):
            raise ValueError("Single-action/manner supervision requires valid answer letters")
        action, manner = _clean(action_row[answer]), _clean(row[emotion_answer])
        if not action or not manner:
            raise ValueError("Annotated action and manner must be nonempty")
        pairs.append({"qa_id": qa_id, "multi_qa_id": action_id, "action": action, "manner": manner})
    if not pairs:
        raise ValueError("No training emotion rows with one annotated positive action")
    return sorted(pairs, key=lambda item: item["qa_id"])


def build_targets(features, validation, pairs, encode, *, normalization="median", provenance=None):
    if normalization not in ("median", "none"):
        raise ValueError("Target normalization must be median or none")
    positions = {str(q): i for i, q in enumerate(features.qa_ids)}
    seen = set()
    for pair in pairs:
        i, j = positions[pair["qa_id"]], positions[pair["multi_qa_id"]]
        if (
            pair["qa_id"] in seen
            or validation[i]
            or validation[j]
            or features.categories[i] != "emotion"
            or features.categories[j] != "multi"
            or features.paths[i] != features.paths[j]
            or len(features.answers[j]) != 1
        ):
            raise ValueError(
                "Pairs must link unique training emotion and single-positive multi rows"
            )
        seen.add(pair["qa_id"])
    if not pairs:
        raise ValueError("No eligible training pairs")
    texts = sorted(
        {
            text
            for p in pairs
            for text in (
                p["action"],
                p["manner"],
                f"{p['action']} {p['manner']}",
            )
        }
    )
    embeddings = np.asarray(encode(texts), dtype=np.float32)
    if embeddings.ndim != 2 or len(embeddings) != len(texts):
        raise ValueError("Text encoder returned an incompatible embedding matrix")
    if not np.isfinite(embeddings).all() or (np.linalg.norm(embeddings, axis=1) < 1e-8).any():
        raise ValueError("Text embeddings must be finite and nonzero")
    index = {text: i for i, text in enumerate(texts)}

    def take(values):
        return torch.from_numpy(embeddings[[index[value] for value in values]])

    raw = no_antonym_delta(
        take([p["action"] for p in pairs]),
        take([p["manner"] for p in pairs]),
        take([f"{p['action']} {p['manner']}" for p in pairs]),
    ).numpy()
    scale = float(np.median(raw)) if normalization == "median" else 1.0
    if not np.isfinite(scale) or scale < 1e-8:
        raise ValueError("Text targets have a degenerate median; inspect the encoder/prompt policy")
    eligible = np.zeros(len(features.qa_ids), dtype=bool)
    delta = np.zeros(len(features.qa_ids), dtype=np.float32)
    for pair, value in zip(pairs, raw, strict=True):
        i = positions[pair["qa_id"]]
        if eligible[i]:
            raise ValueError("Duplicate action/manner pair for a QA id")
        eligible[i], delta[i] = True, value / scale
    metadata = {
        **(provenance or {}),
        "dataset_identity": dataset_identity(features),
        "validation_qa_ids": sorted(features.qa_ids[validation].tolist()),
        "prompt_policy": "lowercase_whitespace_normalized_action_then_space_then_manner",
        "formula": "norm(g(action manner)-g(action))*abs(cos(g(action),g(manner)))",
        "normalization": normalization,
        "normalization_scale": scale,
        "eligible_rows": len(pairs),
        "unique_texts": len(texts),
        "pairs": pairs,
        "raw_delta_quantiles": np.quantile(raw, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        "zero_targets": int((raw == 0).sum()),
    }
    result = ActionChangeTargets(features.qa_ids.copy(), eligible, delta, metadata)
    result.aligned(features, validation)
    return result


def prepare(args):
    if args.output.exists():
        raise FileExistsError(f"Target cache already exists: {args.output}")
    if args.batch_size < 1:
        raise ValueError("Text batch size must be positive")
    features = feature_annotations(args.features)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    feature_hash = sha256_file(args.features)
    if feature_hash != manifest["features_sha256"]:
        raise ValueError("Feature archive differs from the split manifest")
    if features.model_id != model_id() or features.upstream_revision != DEFAULT_UPSTREAM_REVISION:
        raise ValueError("Text encoder must match the frozen feature cache's model and revision")
    validation = validation_partition(features, manifest)
    frame = pd.read_csv(args.train_csv, dtype=str, keep_default_na=False)
    pairs = training_pairs(features, validation, frame)
    print(json.dumps({"eligible_training_emotion_rows": len(pairs)}), flush=True)
    provenance = {
        "features_sha256": feature_hash,
        "train_csv_sha256": sha256_file(args.train_csv),
        "split_manifest_sha256": sha256_file(args.manifest),
        "encoder": {
            "model_id": features.model_id,
            "upstream_revision": features.upstream_revision,
            "checkpoint_sha256": sha256_file(checkpoint_path(local_only=True)),
            "dtype": args.dtype,
            "embedding_normalization": "l2",
        },
        "source_sha256": {
            name: sha256_file(Path(__file__).with_name(name))
            for name in (
                "stage2.py",
                "action_change.py",
                "action_change_cache.py",
            )
        },
    }
    backend = Stage2Backend.load(dtype=args.dtype, text_only=True)

    def encode(texts):
        return np.concatenate(
            [
                backend._encode_text_batch(texts[i : i + args.batch_size])
                for i in range(0, len(texts), args.batch_size)
            ]
        )

    targets = build_targets(
        features, validation, pairs, encode, normalization=args.normalization, provenance=provenance
    )
    targets.save(args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                **{
                    key: targets.metadata[key]
                    for key in (
                        "eligible_rows",
                        "unique_texts",
                        "normalization_scale",
                        "raw_delta_quantiles",
                        "zero_targets",
                    )
                },
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "manifest", "train-csv", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--normalization", choices=("median", "none"), default="median")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
