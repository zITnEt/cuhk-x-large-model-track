"""Paired sequence-only fine-tuning without changing the shared QA backbone.

Run with ``python -m cuhkx.sequence_experiment --help``. Existing training and
inference defaults are unchanged. Outputs use the ordinary head checkpoint format.
"""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .limu_search import atomic_checkpoint, atomic_json, sha256_file
from .stage2 import SEQUENCE_PERMUTATION_LABELS
from .stage2_head import (
    HEAD_FORMAT_VERSION,
    SEQUENCE_PAIRWISE_TARGETS,
    FeatureSet,
    _load_saved_shared_head,
    _normalized_feature_tensor,
    _sequence_clustering_loss,
    _sequence_target_indices,
    _soft_drop_dtw_permutation_scores,
    subject_from_path,
)


def sequence_order_loss(
    scores: torch.Tensor, targets: torch.Tensor, *, order_weight: float = 1.0
) -> torch.Tensor:
    """Gold alignment cost plus normalized competition against all 23 wrong orders.

    Scores are negative Drop-DTW costs, using the same decoder as inference.
    Weight zero recovers the original gold-cost objective, without a second DP.
    """
    if scores.ndim != 2 or scores.shape[1] != 24:
        raise ValueError("Expected [batch, 24] permutation scores")
    if targets.shape != (scores.shape[0],):
        raise ValueError("Expected one permutation target per example")
    if not np.isfinite(order_weight) or order_weight < 0:
        raise ValueError("Order weight must be finite and nonnegative")
    gold_cost = -scores.gather(1, targets[:, None]).mean()
    return gold_cost + order_weight * F.cross_entropy(scores, targets)


def freeze_except_sequence(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Only the five existing sequence scoring modules may change."""
    parameters = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("sequence_"))
        if parameter.requires_grad:
            parameters.append(parameter)
    if not parameters:
        raise ValueError("Model has no sequence scoring parameters")
    # Disable dropout in the frozen encoders/decoder, including during fine-tuning.
    model.eval()
    return parameters


def validation_partition(features: FeatureSet, manifest: dict) -> np.ndarray:
    """Reuse the parent's exact partition; never silently choose a new split."""
    ids = set(manifest["validation_qa_ids"])
    if not ids or not ids.issubset(set(features.qa_ids)):
        raise ValueError("Manifest validation IDs are missing from the feature cache")
    validation = np.isin(features.qa_ids, list(ids))
    subjects = np.asarray([subject_from_path(path) for path in features.paths])
    if set(subjects[validation]) & set(subjects[~validation]):
        raise ValueError("Training and validation subjects overlap")
    if set(subjects[validation]) != set(manifest["validation_subjects"]):
        raise ValueError("Validation subjects differ from the parent manifest")
    if set(subjects[~validation]) != set(manifest["training_subjects"]):
        raise ValueError("Training subjects differ from the parent manifest")
    return validation


def sequence_metrics(scores: torch.Tensor, targets: torch.Tensor) -> dict:
    predicted = scores.argmax(dim=1)
    pairs = torch.as_tensor(SEQUENCE_PAIRWISE_TARGETS, device=scores.device)
    return {
        "rows": len(targets),
        "correct": int((predicted == targets).sum()),
        "exact_accuracy": float((predicted == targets).float().mean()),
        "decoded_pairwise_accuracy": float((pairs[predicted] == pairs[targets]).float().mean()),
        "order_cross_entropy": float(F.cross_entropy(scores, targets)),
        "mean_top_two_margin": float(scores.topk(2, dim=1).values.diff(dim=1).neg().mean()),
    }


def run_experiment(args: argparse.Namespace) -> dict:
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    if not np.isfinite(args.order_weight) or args.order_weight <= 0:
        raise ValueError("Experimental order weight must be finite and positive")
    # Refuse to overwrite a completed/partial experiment or the source checkpoint.
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    checkpoint = torch.load(args.head, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != HEAD_FORMAT_VERSION or "fold_heads" in checkpoint:
        raise ValueError("Requires a current-format, single-split parent checkpoint")
    feature_hash = sha256_file(args.features)
    if feature_hash != manifest["features_sha256"]:
        raise ValueError("Feature cache differs from the parent's training manifest")
    if checkpoint.get("features_sha256") != feature_hash:
        raise ValueError("Parent checkpoint and feature cache do not match")
    if checkpoint.get("experiment_id") != manifest["experiment_id"]:
        raise ValueError("Parent checkpoint and split manifest do not match")
    with np.load(args.features, allow_pickle=False) as cache:
        if str(cache["split"].item()) != "train":
            raise ValueError("Experiments require labeled training features")
    features = FeatureSet.load(args.features)
    if (
        checkpoint.get("skeleton_encoder", "handcrafted") != features.skeleton_encoder
        or checkpoint.get("skeleton_contract", "") != features.skeleton_contract
    ):
        raise ValueError("Parent checkpoint and skeleton feature contracts do not match")
    validation = validation_partition(features, manifest)
    selected = features.categories == "sequence"
    validation = validation[selected]
    if not validation.any() or validation.all():
        raise ValueError("Sequence needs both training and validation subjects")
    device = args.device
    torch.set_num_threads(4)
    video = _normalized_feature_tensor(
        features.video[selected, :, :features.temporal_windows],
        device=device, imu_encoder=features.imu_encoder,
    )
    vjepa_video = (
        _normalized_feature_tensor(features.vjepa_video[selected], device=device)
        if features.vjepa_video is not None
        else None
    )
    text = _normalized_feature_tensor(features.text[selected], device=device)
    mask = torch.as_tensor(features.modality_mask[selected], device=device)
    targets = torch.as_tensor(_sequence_target_indices(features.answers[selected]), device=device)
    qa_ids = features.qa_ids[selected]
    recording_ids = features.paths[selected]
    answers = features.answers[selected]
    available_modalities = features.modality_mask[selected]
    modality_names = features.modalities
    subjects = np.asarray([subject_from_path(p) for p in features.paths[selected]])
    del features
    train = torch.as_tensor(np.flatnonzero(~validation), device=device)
    valid = torch.as_tensor(np.flatnonzero(validation), device=device)
    saved = checkpoint["heads"]["shared"]
    settings = {key: saved[f"sequence_{key}"] for key in (
        "match_temperature", "drop_percentile", "drop_dtw_temperature"
    )}
    provenance = {
        "parent_checkpoint": str(args.head.resolve()),
        "parent_sha256": sha256_file(args.head),
        "features_sha256": feature_hash,
        "split_manifest": str(args.manifest.resolve()),
        "experiment_source_sha256": sha256_file(Path(__file__)),
        "head_source_sha256": sha256_file(Path(__file__).with_name("stage2_head.py")),
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "order_weight": args.order_weight,
        "train_rows": len(train), "validation_rows": len(valid),
        "training_subjects": sorted(set(subjects[~validation])),
        "validation_subjects": sorted(set(subjects[validation])),
        "trainable_parameters": "sequence_* only; shared model frozen in eval mode",
        "augmentation": "none",
        "selection": "highest validation exact accuracy, then lowest order cross entropy",
        "caution": "Reuses model-selection validation subjects; not an unbiased test estimate",
    }
    atomic_json(args.output / "manifest.json", provenance)

    def evaluate(model, indices):
        with torch.no_grad():
            logits = torch.cat([
                model.forward_sequence(
                    video[b], text[b], mask[b],
                    vjepa_video=vjepa_video[b] if vjepa_video is not None else None,
                )
                for b in indices.split(args.batch_size)
            ])
            return _soft_drop_dtw_permutation_scores(logits, **settings)

    def prediction_records(model, indices, split: str) -> list[dict]:
        """Evaluation-mode, per-question sequence evidence for training review."""
        with torch.no_grad():
            window_logits = torch.cat([
                model.forward_sequence(
                    video[batch], text[batch], mask[batch],
                    vjepa_video=vjepa_video[batch] if vjepa_video is not None else None,
                )
                for batch in indices.split(args.batch_size)
            ])
            scores = _soft_drop_dtw_permutation_scores(window_logits, **settings)
            score_probabilities = scores.softmax(dim=1).cpu().tolist()
            window_probabilities = window_logits.softmax(dim=-1).cpu().tolist()
            score_values = scores.cpu().tolist()
        records = []
        for local, index in enumerate(indices.cpu().tolist()):
            probabilities = score_probabilities[local]
            records.append({
                "split": split,
                "qa_id": str(qa_ids[index]),
                "recording_id": str(recording_ids[index]),
                "subject": str(subjects[index]),
                "category": "sequence",
                "correct_answer": str(answers[index]),
                "available_modalities": [
                    name for name, available in zip(
                        modality_names, available_modalities[index], strict=True
                    ) if available
                ],
                "predicted_answer": SEQUENCE_PERMUTATION_LABELS[int(np.argmax(probabilities))],
                "sequence_labels": list(SEQUENCE_PERMUTATION_LABELS),
                "permutation_scores": score_values[local],
                "permutation_probabilities": probabilities,
                "window_labels": list("ABCD"),
                "window_action_blank_probabilities": window_probabilities[local],
            })
        return records

    results = {}
    for name, weight in (("control", 0.0), ("order_contrastive", args.order_weight)):
        torch.manual_seed(args.seed)
        model = _load_saved_shared_head(saved).to(device)
        params = freeze_except_sequence(model)
        optimizer = torch.optim.AdamW(
            params, lr=args.learning_rate,
            weight_decay=checkpoint["search"]["best_hyperparameters"]["weight_decay"],
        )
        initial_scores = evaluate(model, valid)
        baseline = sequence_metrics(initial_scores, targets[valid])
        best_metrics, best_epoch = baseline, 0
        best_state = deepcopy(saved["state_dict"])
        history = []
        started = time.monotonic()
        print(json.dumps({"run": name, "baseline": baseline}), flush=True)
        for epoch in range(1, args.epochs + 1):
            total_loss = 0.0
            for batch in train[torch.randperm(len(train), device=device)].split(args.batch_size):
                expected = targets[batch]
                logits, diagnostics = model.forward_sequence(
                    video[batch], text[batch], mask[batch],
                    vjepa_video=vjepa_video[batch] if vjepa_video is not None else None,
                    return_diagnostics=True,
                )
                scores = _soft_drop_dtw_permutation_scores(logits, **settings)
                loss = sequence_order_loss(scores, expected, order_weight=weight)
                loss = loss + _sequence_clustering_loss(
                    diagnostics["cluster_video"], diagnostics["cluster_text"],
                    temperature=saved["sequence_cluster_temperature"],
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {name} loss at epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                total_loss += float(loss.detach()) * len(batch)
            metrics = sequence_metrics(evaluate(model, valid), targets[valid])
            if (metrics["correct"], -metrics["order_cross_entropy"]) > (
                best_metrics["correct"], -best_metrics["order_cross_entropy"]
            ):
                best_metrics, best_epoch = metrics, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            entry = {"run": name, "epoch": epoch, "loss": total_loss / len(train),
                     "validation": metrics, "best_epoch": best_epoch,
                     "seconds": round(time.monotonic() - started, 2)}
            history.append(entry)
            print(json.dumps(entry), flush=True)
            atomic_json(args.output / f"{name}_progress.json", entry)
        # Check the preservation guarantee before producing a usable checkpoint.
        changed = [k for k, v in best_state.items() if not torch.equal(v, saved["state_dict"][k])]
        if any(not k.startswith("sequence_") for k in changed):
            raise AssertionError("Fine-tuning changed shared or non-sequence state")
        model.load_state_dict(best_state)
        result = {"baseline": baseline, "selected_validation": best_metrics,
                  "selected_training": sequence_metrics(evaluate(model, train), targets[train]),
                  "selected_epoch": best_epoch, "changed_parameters": changed, "history": history}
        # Save train and validation evidence with dropout disabled; validation rows
        # are directly comparable to the selected metric above.
        atomic_json(args.output / f"{name}_predictions.json", {
            "format": "cuhkx-stage2-predictions-v1",
            "evaluation_mode": True,
            "dropout_enabled": False,
            "records": prediction_records(model, train, "train")
            + prediction_records(model, valid, "validation"),
        })
        output = deepcopy(checkpoint)
        output["heads"]["shared"]["state_dict"] = best_state
        output["heads"]["shared"]["sequence_finetuning"] = {
            "objective": "L_dtw + L_clust + weight * CE(all_24_orders)",
            "order_weight": weight, "selected_epoch": best_epoch,
        }
        output["report"]["sequence"].update({
            "validation_exact_accuracy": best_metrics["exact_accuracy"],
            "validation_decoded_pairwise_accuracy": best_metrics["decoded_pairwise_accuracy"],
            "training_objective": "L_dtw + L_clust + weight * CE(all_24_orders)",
            "order_weight": weight, "sequence_finetune_best_epoch": best_epoch,
        })
        # The old expected-time metric and overall search score do not describe this head.
        output["report"]["sequence"].pop("validation_pairwise_accuracy", None)
        output["parent_search"] = output.pop("search")
        output["sequence_experiment"] = {**provenance, "run": name, "order_weight": weight}
        output["phase"] = "sequence_finetuning"
        atomic_checkpoint(args.output / f"{name}.pt", output)
        atomic_json(args.output / f"{name}_report.json", result)
        results[name] = {k: v for k, v in result.items() if k != "history"}
        del model, optimizer
    atomic_json(args.output / "comparison.json", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--order-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    print(json.dumps(run_experiment(args), indent=2))


if __name__ == "__main__":
    main()
