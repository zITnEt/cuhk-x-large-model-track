"""Training-only action/manner supervision; inference architecture is unchanged."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

TARGET_FORMAT_VERSION = 1


@torch.no_grad()
def no_antonym_delta(verb, adverb, verb_adverb):
    """No-antonym scalar target, with absolute cosine as in the authors' code.

    https://github.com/dmoltisanti/air-cvpr23/blob/main/text_encoder.py
    Inputs use the same frozen text encoder and normalization policy. This is
    a semantic proxy, not a physical speed measurement. Targets have no gradient.
    """
    if verb.ndim != 2 or verb.shape != adverb.shape or verb.shape != verb_adverb.shape:
        raise ValueError("Expected three matching [batch, text_dimension] tensors")
    if not all(torch.isfinite(value).all() for value in (verb, adverb, verb_adverb)):
        raise ValueError("Text embeddings must be finite")
    distance = torch.linalg.vector_norm(verb_adverb - verb, dim=-1)
    return distance * F.cosine_similarity(verb, adverb, dim=-1).abs()


def candidate_regression_loss(predicted, gold, delta, option_mask):
    """Per-example valid-choice MSE, averaged over the provided eligible rows.

    The caller multiplies by eligible_rows / full_emotion_batch_rows. Predictions
    are raw scores, not probabilities or -inf-masked classification logits.
    """
    if predicted.ndim != 2 or predicted.shape != option_mask.shape:
        raise ValueError("Predictions and option mask must be matching [B,C] tensors")
    batch = predicted.shape[0]
    if batch == 0 or gold.shape != (batch,) or delta.shape != (batch,):
        raise ValueError("Expected a nonempty batch and one gold index/delta per row")
    if gold.dtype != torch.long or option_mask.dtype != torch.bool:
        raise ValueError("Gold indices must be long and option_mask must be boolean")
    if ((gold < 0) | (gold >= predicted.shape[1])).any():
        raise ValueError("Gold index is out of bounds")
    if not option_mask.gather(1, gold[:, None]).all():
        raise ValueError("The correct choice must be available")
    if not torch.isfinite(predicted).all() or not torch.isfinite(delta).all():
        raise ValueError("Regression predictions and targets must be finite")
    if (delta < 0).any():
        raise ValueError("Expected nonnegative absolute-cosine targets")
    target = torch.zeros_like(predicted)
    target.scatter_(1, gold[:, None], delta.detach().to(predicted)[:, None])
    error = (predicted - target).square().masked_fill(~option_mask, 0)
    return (error.sum(-1) / option_mask.sum(-1)).mean()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def dataset_identity(features):
    """Order-independent annotation identity; paths are never semantic inputs."""
    rows = sorted(
        zip(
            features.qa_ids.tolist(),
            features.paths.tolist(),
            features.categories.tolist(),
            features.answers.tolist(),
            features.option_mask.tolist(),
            strict=True,
        )
    )
    return _digest(rows)


@dataclass
class ActionChangeTargets:
    qa_ids: np.ndarray
    eligible: np.ndarray
    delta: np.ndarray
    metadata: dict

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as cache:
            if int(cache["format_version"].item()) != TARGET_FORMAT_VERSION:
                raise ValueError("Unsupported action-change target cache version")
            return cls(
                cache["qa_ids"],
                cache["eligible"],
                cache["delta"],
                json.loads(str(cache["metadata"].item())),
            )

    def save(self, path: Path):
        if path.exists():
            raise FileExistsError(f"Target cache already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                format_version=TARGET_FORMAT_VERSION,
                qa_ids=self.qa_ids.astype(str),
                eligible=self.eligible,
                delta=self.delta,
                metadata=np.asarray(json.dumps(self.metadata, sort_keys=True)),
            )
        temporary.replace(path)

    def aligned(self, features, validation):
        """Validate provenance/leakage and align by QA id, never implicit row order."""
        count = len(self.qa_ids)
        if (
            self.qa_ids.shape != (count,)
            or self.eligible.shape != (count,)
            or self.delta.shape != (count,)
            or self.eligible.dtype != np.bool_
            or len(set(self.qa_ids)) != count
            or len(set(features.qa_ids)) != len(features.qa_ids)
            or set(self.qa_ids) != set(features.qa_ids)
        ):
            raise ValueError("Target cache needs unique, matching QA ids and aligned arrays")
        if validation.shape != (len(features.qa_ids),) or validation.dtype != np.bool_:
            raise ValueError("Expected a boolean validation mask aligned to features")
        if self.metadata["dataset_identity"] != dataset_identity(features):
            raise ValueError("Target cache annotation identity differs from features")
        if set(self.metadata["validation_qa_ids"]) != set(features.qa_ids[validation]):
            raise ValueError("Target cache was prepared for a different validation split")
        if not np.isfinite(self.delta).all() or (self.delta < 0).any():
            raise ValueError("Action-change targets must be finite and nonnegative")
        if (self.delta[~self.eligible] != 0).any():
            raise ValueError("Ineligible rows must have zero targets")
        positions = {str(key): i for i, key in enumerate(self.qa_ids)}
        order = np.asarray([positions[str(key)] for key in features.qa_ids])
        eligible = self.eligible[order].copy()
        delta = self.delta[order].astype(np.float32, copy=True)
        if (
            not eligible.any()
            or (eligible & (validation | (features.categories != "emotion"))).any()
        ):
            raise ValueError("Auxiliary supervision must select only training emotion rows")
        contract = {
            "target_fingerprint": _digest(
                {
                    "metadata": self.metadata,
                    "rows": sorted(
                        zip(
                            self.qa_ids.tolist(),
                            self.eligible.tolist(),
                            self.delta.tolist(),
                            strict=True,
                        )
                    ),
                }
            ),
            "eligible_rows": int(eligible.sum()),
            "normalization_scale": self.metadata.get("normalization_scale", 1.0),
            "features_sha256": self.metadata.get("features_sha256"),
        }
        return eligible, delta, contract
