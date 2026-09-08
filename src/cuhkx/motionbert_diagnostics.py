"""Evaluation-only diagnostics and training-subject linear probe."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import stage2_head as stage
from .motionbert_features import atomic_npz


def emotion_details(model, features, selected, video, text, mask, vjepa, embeddings=False):
    rows, reps, pair, fusion = [], [], [], []
    indices = np.flatnonzero(selected & (features.categories == "emotion"))
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), 16):
            batch = indices[start : start + 16]
            _, query, _, weights = model._encode(
                video[batch],
                text[batch],
                mask[batch],
                vjepa_video=vjepa[batch],
                category="emotion",
                return_weights=True,
            )
            logits = model.classification_scorers["emotion"](query).squeeze(-1)
            available = torch.as_tensor(features.option_mask[batch], device=logits.device)
            logits = logits.masked_fill(~available, -1e4)
            gold = torch.as_tensor(features.targets[batch].argmax(1), device=logits.device)
            losses = F.cross_entropy(logits, gold, reduction="none")
            probabilities = logits.softmax(-1)
            predicted = probabilities.argmax(-1)
            for j, index in enumerate(batch):
                row = dict(
                    example_id=str(features.qa_ids[index]),
                    subject=stage.subject_from_path(str(features.paths[index])),
                    gold_label=str(features.answers[index]),
                    predicted_label="ABCD"[predicted[j]],
                    candidate_logits=logits[j].cpu().tolist(),
                    candidate_probabilities=probabilities[j].cpu().tolist(),
                    loss=float(losses[j]),
                    confidence=float(probabilities[j].max()),
                    correct=bool(predicted[j] == gold[j]),
                )
                if features.choice_labels is not None:
                    row["gold_class"] = str(features.choice_labels[index, int(gold[j])])
                    row["predicted_class"] = str(features.choice_labels[index, int(predicted[j])])
                rows.append(row)
            if embeddings:
                reps.append(query.cpu().numpy())
                pair.append(weights["pair_weights"].cpu().numpy())
                fusion.append(weights["modality_weights"].cpu().numpy())
    subjects = {}
    for row in rows:
        info = subjects.setdefault(
            row["subject"], dict(total=0, correct=0, loss_sum=0.0, classes={})
        )
        info["total"] += 1
        info["correct"] += int(row["correct"])
        info["loss_sum"] += row["loss"]
        label = row.get("gold_class", row["gold_label"])
        info["classes"][label] = info["classes"].get(label, 0) + 1
    for info in subjects.values():
        info["accuracy"] = info["correct"] / info["total"]
        info["loss"] = info.pop("loss_sum") / info["total"]
    labels = sorted(
        {r.get("gold_class", r["gold_label"]) for r in rows}
        | {r.get("predicted_class", r["predicted_label"]) for r in rows}
    )
    confusion = np.zeros((len(labels), len(labels)), int)
    for row in rows:
        confusion[
            labels.index(row.get("gold_class", row["gold_label"])),
            labels.index(row.get("predicted_class", row["predicted_label"])),
        ] += 1
    risks = [s["loss"] for s in subjects.values()]
    stats = dict(
        subjects=subjects,
        confusion_labels=labels,
        confusion=confusion.tolist(),
        ordinary_ce=float(np.mean([r["loss"] for r in rows])) if rows else 0.0,
        subject_risk_mean=float(np.mean(risks)) if risks else 0.0,
        subject_risk_std=float(np.std(risks)) if risks else 0.0,
        subject_risk_variance=float(np.var(risks)) if risks else 0.0,
        subject_risk_min=min(risks, default=0.0),
        subject_risk_max=max(risks, default=0.0),
    )
    dense = {}
    if embeddings and reps:
        dense = dict(
            candidate_representations=np.concatenate(reps),
            pair_weights=np.concatenate(pair),
            modality_weights=np.concatenate(fusion),
            example_ids=features.qa_ids[indices],
            subjects=np.array([r["subject"] for r in rows]),
        )
    return rows, stats, dense


def gzip_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)


def tensors(features):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    normalize = stage._normalized_feature_tensor
    return (
        normalize(features.video, device=device, imu_encoder=features.imu_encoder),
        normalize(features.text, device=device),
        torch.as_tensor(features.modality_mask, device=device),
        normalize(features.vjepa_video, device=device),
    )


def detailed_predictions(model, features, output, validation, labeled=True):
    video, text, mask, vjepa = tensors(features)
    rows = []
    model.eval()
    with torch.inference_mode():
        for category in stage.TRAINABLE_CATEGORIES:
            ids = np.flatnonzero(features.categories == category)
            for start in range(0, len(ids), 16):
                batch = ids[start : start + 16]
                args = (video[batch], text[batch], mask[batch])
                if category == "multi":
                    logits, cardinality = model.forward_multi(*args, vjepa_video=vjepa[batch])
                    scores = stage._multi_set_scores(logits, cardinality)
                    probabilities = scores.softmax(-1)
                    labels = stage.MULTI_COMBINATION_LABELS
                elif category == "sequence":
                    logits = model.forward_sequence(*args, vjepa_video=vjepa[batch])
                    scores = stage.sequence_ctc_permutation_scores(logits)
                    probabilities = scores.softmax(-1)
                    labels = stage.SEQUENCE_PERMUTATION_LABELS
                else:
                    logits = model.forward_classification(category, *args, vjepa_video=vjepa[batch])
                    available = torch.as_tensor(features.option_mask[batch], device=logits.device)
                    scores = logits.masked_fill(~available, -1e4)
                    probabilities = scores.softmax(-1)
                    labels = list("ABCD")
                for j, index in enumerate(batch):
                    order = probabilities[j].argsort(descending=True).cpu().tolist()
                    row = dict(
                        qa_id=str(features.qa_ids[index]),
                        category=category,
                        subject=stage.subject_from_path(str(features.paths[index]))
                        if labeled
                        else "unknown",
                        split="validation" if validation[index] else "train" if labeled else "test",
                        predicted_answer=labels[order[0]],
                        probabilities=probabilities[j].cpu().tolist(),
                        confidence=float(probabilities[j].max()),
                        scores=scores[j].cpu().tolist(),
                    )
                    if labeled:
                        gold = str(features.answers[index])
                        row["correct_answer"] = gold
                        row["correct"] = row["predicted_answer"] == gold
                        for k in (1, 2, 3):
                            row[f"top_{k}"] = gold in [labels[x] for x in order[:k]]
                    if category == "multi":
                        row.update(
                            membership_logits=logits[j].cpu().tolist(),
                            cardinality_logits=cardinality[j].cpu().tolist(),
                            exact_set_scores=scores[j].cpu().tolist(),
                        )
                    elif category == "sequence":
                        row.update(
                            permutation_scores=scores[j].cpu().tolist(),
                            window_scores=logits[j].cpu().tolist(),
                        )
                    else:
                        row["candidate_logits"] = scores[j].cpu().tolist()
                    rows.append(row)
    gzip_jsonl(Path(output) / "predictions.jsonl.gz", rows)
    if labeled:
        for split, selected in (("train", ~validation), ("validation", validation)):
            emotion, stats, dense = emotion_details(
                model, features, selected, video, text, mask, vjepa, embeddings=True
            )
            gzip_jsonl(Path(output) / f"emotion_{split}.jsonl.gz", emotion)
            (Path(output) / f"emotion_{split}_summary.json").write_text(json.dumps(stats, indent=2))
            if dense:
                atomic_npz(Path(output) / f"emotion_{split}_embeddings.npz", **dense)
    return rows


def subject_probe(path, output):
    """Candidate-mean query representation; train/holdout only within train subjects."""
    with np.load(path, allow_pickle=False) as data:
        x = data["candidate_representations"].mean(1)
        subjects = data["subjects"]
    names = sorted(set(subjects))
    y = np.array([names.index(s) for s in subjects])
    rng = np.random.default_rng(42)
    held = np.zeros(len(y), bool)
    for index in range(len(names)):
        selected = rng.permutation(np.flatnonzero(y == index))
        held[selected[: max(1, len(selected) // 5)]] = True
    torch.manual_seed(42)
    x = torch.tensor(x)
    y = torch.tensor(y)
    mean, scale = x[~held].mean(0), x[~held].std(0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / scale
    probe = torch.nn.Linear(x.shape[-1], len(names))
    optimizer = torch.optim.AdamW(probe.parameters(), lr=0.01, weight_decay=0.01)
    for _ in range(300):
        optimizer.zero_grad()
        F.cross_entropy(probe(x[~held]), y[~held]).backward()
        optimizer.step()
    with torch.no_grad():
        correct = probe(x).argmax(-1) == y
    result = dict(
        training_subjects=names,
        number_training_subjects=len(names),
        chance_accuracy=1 / len(names),
        train_accuracy=float(correct[~held].float().mean()),
        within_training_subject_holdout_accuracy=float(correct[held].float().mean()),
        selection_role="analysis_only",
        representation="mean of four pre-scoring candidate queries",
        warning=(
            "Within-subject question split can share recordings; "
            "diagnostic, not unseen-recording generalization"
        ),
    )
    Path(output).write_text(json.dumps(result, indent=2))
    return result
