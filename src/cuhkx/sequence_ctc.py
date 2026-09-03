"""CTC over four question-specific actions and a learned background/blank token."""

import torch
from torch.nn import functional as F

from .stage2 import SEQUENCE_PERMUTATIONS

CTC_BLANK = 4


def _log_probs(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or logits.shape[2] != 5 or logits.shape[1] < 4:
        raise ValueError("Sequence CTC expects [B,T,5] with at least four windows")
    if not logits.shape[0] or not torch.isfinite(logits).all():
        raise ValueError("Sequence CTC requires a nonempty batch of finite logits")
    return logits.log_softmax(dim=-1)


def sequence_ctc_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Gold-order CTC NLL, averaged per example (no extra clustering objective)."""
    log_probs = _log_probs(logits)
    if (targets.shape != (len(logits),) or targets.dtype != torch.long
            or ((targets < 0) | (targets >= 24)).any()):
        raise ValueError("Sequence CTC targets must be int64 permutation indices [B] in 0..23")
    permutations = torch.tensor(SEQUENCE_PERMUTATIONS, device=logits.device)
    return F.ctc_loss(
        log_probs.transpose(0, 1), permutations[targets],
        torch.full((len(logits),), logits.shape[1], dtype=torch.long),
        torch.full((len(logits),), 4, dtype=torch.long),
        blank=CTC_BLANK, reduction="none", zero_infinity=False,
    ).mean()


def sequence_ctc_permutation_scores(logits: torch.Tensor) -> torch.Tensor:
    """Exact log P(order | windows) for all 24 valid four-action permutations.

    Sum over CTC paths, including blank gaps and repeated consecutive emissions.
    Do not greedily collapse: that could omit actions or return duplicate actions.
    Scores need not sum to one over the constrained set; softmax conditions on it.
    """
    log_probs = _log_probs(logits)
    batch, windows, classes = log_probs.shape
    expanded = log_probs[:, None].expand(-1, 24, -1, -1).reshape(-1, windows, classes)
    permutations = torch.tensor(SEQUENCE_PERMUTATIONS, device=logits.device).repeat(batch, 1)
    costs = F.ctc_loss(
        expanded.transpose(0, 1).contiguous(), permutations,
        torch.full((batch * 24,), windows, dtype=torch.long),
        torch.full((batch * 24,), 4, dtype=torch.long),
        blank=CTC_BLANK, reduction="none", zero_infinity=False,
    )
    return -costs.reshape(batch, 24)
