"""Training-subject balanced Emotion risk with population V-REx."""

from __future__ import annotations

import torch


def subject_risks(losses, subjects):
    if losses.ndim != 1 or subjects.shape != losses.shape:
        raise ValueError("Expected aligned per-example losses and subject IDs")
    names = torch.unique(subjects, sorted=True)
    risks = (
        torch.stack([losses[subjects == name].mean() for name in names]) if len(names) else losses
    )
    return names, risks


def vrex_loss(losses, subjects, weight):
    names, risks = subject_risks(losses, subjects)
    mean = risks.mean() if len(risks) else losses.sum() * 0
    variance = risks.var(unbiased=False) if len(risks) > 1 else mean * 0
    return mean + weight * variance, mean, variance, names, risks


def effective_lambda(target, fraction, epoch, total_epochs):
    if target < 0 or not 0 <= fraction <= 1 or total_epochs < 1:
        raise ValueError("Invalid V-REx schedule")
    return target if fraction == 0 else target * min(1.0, epoch / (fraction * total_epochs))
