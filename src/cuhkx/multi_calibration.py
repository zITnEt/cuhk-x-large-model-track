"""Two-factor temperature calibration, fitted only after freezing the QA head."""

import math
from typing import Any

import torch
from torch.nn import functional as F


def temperature_pair(calibration: dict[str, Any] | None) -> tuple[float, float]:
    if calibration is None:
        return 1.0, 1.0
    if calibration.get("method") != "two_factor_temperature":
        raise ValueError("Unsupported multi calibration method")
    option = float(calibration["option_temperature"])
    count = float(calibration["count_temperature"])
    if not all(math.isfinite(value) and value > 0 for value in (option, count)):
        raise ValueError("Multi temperatures must be finite and positive")
    return option, count


def fit_multi_temperatures(
    option_logits: torch.Tensor,
    count_logits: torch.Tensor,
    targets: torch.Tensor,
    *, steps: int = 300,
) -> dict[str, Any]:
    """Minimize exact-set NLL with two bounded positive temperatures.

    Inputs must come from subjects excluded from both weight fitting and model
    selection. This numerical routine cannot establish that provenance itself;
    train_heads reserves whole subjects before fitting and calls this only once
    after selecting the uncalibrated checkpoint. Never fit on outer validation.
    """
    from .stage2_head import _multi_set_log_probabilities

    if (option_logits.ndim != 2 or option_logits.shape[1] != 4
            or count_logits.shape != option_logits.shape or not len(option_logits)):
        raise ValueError("Calibration expects nonempty option/count logits [B,4]")
    if not torch.isfinite(option_logits).all() or not torch.isfinite(count_logits).all():
        raise ValueError("Calibration logits must be finite")
    if (targets.shape != (len(option_logits),) or targets.dtype != torch.long
            or ((targets < 0) | (targets >= 15)).any()):
        raise ValueError("Calibration targets must be int64 set indices [B] in 0..14")
    if steps <= 0:
        raise ValueError("Calibration steps must be positive")
    # CPU float64, detached: the calibration cannot change the model weights.
    options = option_logits.detach().to(device="cpu", dtype=torch.float64)
    counts = count_logits.detach().to(device="cpu", dtype=torch.float64)
    labels = targets.detach().cpu()
    log_temperatures = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([log_temperatures], lr=0.05)

    def distribution(log_t: torch.Tensor) -> torch.Tensor:
        return _multi_set_log_probabilities(options / log_t[0].exp(), counts / log_t[1].exp())

    baseline = float(F.nll_loss(distribution(log_temperatures), labels).detach())
    best_loss, best = baseline, log_temperatures.detach().clone()
    for _ in range(steps):
        loss = F.nll_loss(distribution(log_temperatures), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            log_temperatures.clamp_(math.log(0.05), math.log(20.0))
            candidate = float(F.nll_loss(distribution(log_temperatures), labels))
            if math.isfinite(candidate) and candidate < best_loss:
                best_loss, best = candidate, log_temperatures.detach().clone()
    with torch.no_grad():
        before = distribution(torch.zeros_like(best)).argmax(1)
        after = distribution(best).argmax(1)
    return {
        "method": "two_factor_temperature",
        "option_temperature": float(best[0].exp()),
        "count_temperature": float(best[1].exp()),
        "temperature_bounds": [0.05, 20.0],
        "objective": "normalized_set_negative_log_likelihood",
        "rows": len(labels), "steps": steps,
        "fit_nll_before": baseline, "fit_nll_after": best_loss,
        "fit_exact_accuracy_before": float((before == labels).double().mean()),
        "fit_exact_accuracy_after": float((after == labels).double().mean()),
    }
