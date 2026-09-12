"""Membership evidence and a small invariant cardinality head for exact sets."""

import math

import numpy as np
import torch
from torch import nn

from .stage2 import MULTI_COMBINATIONS


def marginal_cardinality_log_probs(set_log_probs):
    """Marginalize the final normalized set distribution in log space."""
    if set_log_probs.ndim != 2 or set_log_probs.shape[1] != len(MULTI_COMBINATIONS):
        raise ValueError("Expected normalized set log probabilities [B,15]")
    return torch.stack(
        [
            torch.logsumexp(
                set_log_probs[:, [i for i, s in enumerate(MULTI_COMBINATIONS) if len(s) == k]],
                dim=1,
            )
            for k in range(1, 5)
        ],
        dim=1,
    )


def joint_cardinality_loss(set_log_probs, targets, *, weight=0.0):
    """Return total, exact-set NLL and marginal-cardinality NLL (batch means).

    The auxiliary supervises the final distribution, not the raw count tower.
    Weight zero preserves the parent's exact-set objective.
    """
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Marginal cardinality weight must be finite and nonnegative")
    cardinality_log_probs = marginal_cardinality_log_probs(set_log_probs)
    sizes = torch.tensor(
        [len(s) - 1 for s in MULTI_COMBINATIONS], device=set_log_probs.device,
    )
    set_nll = torch.nn.functional.nll_loss(set_log_probs, targets)
    cardinality_nll = torch.nn.functional.nll_loss(cardinality_log_probs, sizes[targets])
    total = set_nll if weight == 0 else set_nll + weight * cardinality_nll
    return total, set_nll, cardinality_nll


def score_features(logits):
    """Four descending logits, three gaps, population mean and standard deviation."""
    ordered = logits.sort(dim=-1, descending=True).values
    return torch.cat(
        [
            ordered,
            ordered[:, :-1] - ordered[:, 1:],
            logits.mean(-1, keepdim=True),
            logits.std(-1, unbiased=False, keepdim=True),
        ],
        dim=-1,
    )


def cardinality_features(query, logits):
    return torch.cat([query.mean(1), query.max(1).values, score_features(logits)], dim=-1)


def cardinality_head(hidden_dimension, dropout):
    width = 2 * hidden_dimension + 9
    return nn.Sequential(
        nn.LayerNorm(width),
        nn.Linear(width, 64),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(64, 4),
    )


def set_metrics(predicted_indices, gold_indices):
    """Question-macro set metrics; cardinality always comes from the winning set."""
    mask = np.asarray([[i in subset for i in range(4)] for subset in MULTI_COMBINATIONS])
    predicted = mask[np.asarray(predicted_indices)]
    gold = mask[np.asarray(gold_indices)]
    sizes, true_sizes = predicted.sum(1), gold.sum(1)
    tp = (predicted & gold).sum(1)
    fp, fn = sizes - tp, true_sizes - tp
    exact, count_correct = (predicted == gold).all(1), sizes == true_sizes
    confusion = np.zeros((4, 4), dtype=int)
    np.add.at(confusion, (true_sizes - 1, sizes - 1), 1)
    return {
        "rows": len(gold),
        "exact_set_accuracy": float(exact.mean()),
        "set_precision": float((tp / sizes).mean()),
        "set_recall": float((tp / true_sizes).mean()),
        "set_f1": float((2 * tp / (sizes + true_sizes)).mean()),
        "averaging": "question_macro",
        "cardinality_accuracy": float(count_correct.mean()),
        "mean_absolute_cardinality_error": float(np.abs(sizes - true_sizes).mean()),
        "average_predicted_cardinality": float(sizes.mean()),
        "average_true_cardinality": float(true_sizes.mean()),
        "overprediction_count": int((sizes > true_sizes).sum()),
        "underprediction_count": int((sizes < true_sizes).sum()),
        "false_positives_per_question": float(fp.mean()),
        "false_negatives_per_question": float(fn.mean()),
        "exact_given_correct_cardinality": (
            float(exact[count_correct].mean()) if count_correct.any() else None
        ),
        "per_cardinality_accuracy": {
            str(k): {
                "rows": int((true_sizes == k).sum()),
                "exact_set_accuracy": float(exact[true_sizes == k].mean())
                if (true_sizes == k).any()
                else None,
                "cardinality_accuracy": float(count_correct[true_sizes == k].mean())
                if (true_sizes == k).any()
                else None,
            }
            for k in range(1, 5)
        },
        "cardinality_confusion_matrix": confusion.tolist(),
        "confusion_axes": "rows=true 1..4, columns=predicted 1..4",
    }
