from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .action_change import ActionChangeTargets, candidate_regression_loss
from .data import discover_dataset, load_tables, resolve_video_files
from .hierarchical_head import SharedCategoryMISTHead
from .joint_multi import set_metrics
from .limu_features import IMU_ENCODER, PACKED_DIM, QUALITY_START
from .limu_full_imu import IMU_ENCODER as FULL_IMU_ENCODER
from .limu_full_imu import FullImuSensorProjection, validate_packed
from .multi_calibration import fit_multi_temperatures, temperature_pair
from .regularization import rdrop_loss
from .sensor_fusion import LimuSensorProjection
from .sequence_ctc import sequence_ctc_loss, sequence_ctc_permutation_scores
from .stage2 import (
    DEFAULT_UPSTREAM_REVISION,
    DEFAULT_WINDOWS,
    GUMBEL_WINDOW_CATEGORIES,
    MULTI_COMBINATION_LABELS,
    MULTI_COMBINATIONS,
    SEQUENCE_PERMUTATION_LABELS,
    SEQUENCE_PERMUTATIONS,
    SINGLE_CHOICE_CATEGORIES,
    STAGE2_MODALITIES,
    STAGE2_MULTIMODAL_MODALITIES,
    STAGE2_SENSOR_MODALITIES,
    TEMPORAL_WINDOWS,
    Stage2Backend,
    decode_option_scores,
    model_id,
    normalize_features,
    relaxed_window_pool,
    windows_for_category,
)
from .stgcnpp import SKELETON_ENCODER
from .submission import build_submission, validate_frame

FEATURE_FORMAT_VERSION = 7
HEAD_FORMAT_VERSION = 32
MEDIA_CACHE_FORMAT_VERSION = 2
PACKED_IMU_ENCODERS = (IMU_ENCODER, FULL_IMU_ENCODER)
DEFAULT_SEARCH_POINTS = 50
DEFAULT_CV_FOLDS = 5
DEFAULT_CV_SEARCH_POINTS = 10
DEFAULT_HEAD_EPOCHS = 200
MIST_HIDDEN_DIMENSION = 256
MIST_ATTENTION_HEADS = 4
MIST_ITERATIONS = 2
MIST_TOP_K_WINDOWS = 8
MIST_DROPOUT = 0.1
# New heads use one layer per modality group; saved architectures retain their depth.
TEMPORAL_ENCODER_LAYERS = 1
HEAD_TRAINING_BATCH_SIZE = 256
MODALITY_DROPOUT_PROBABILITY = 0.15
HYPERPARAMETER_RANGES = {
    "classification_learning_rate": (1e-4, 3e-3),
    "multi_learning_rate": (1e-4, 3e-3),
    "sequence_learning_rate": (1e-4, 3e-3),
    "weight_decay": (0.0, 1e-2),
    "adapter_regularization": (1e-4, 3e-3),
    "scale_regularization": (1e-5, 5e-4),
    "temporal_regularization": (1e-5, 5e-4),
    "gumbel_temperature": (2.5e-1, 5.0),
    "sequence_match_temperature": (5e-1, 2.0),
    "sequence_drop_percentile": (20.0, 50.0),
    "sequence_drop_dtw_temperature": (5e-2, 5e-1),
    "sequence_cluster_temperature": (5e-2, 5e-1),
}
MULTI_TO_INDEX = {label: index for index, label in enumerate(MULTI_COMBINATION_LABELS)}
MULTI_SUBSET_MASK = np.asarray(
    [[option in subset for option in range(4)] for subset in MULTI_COMBINATIONS],
    dtype=bool,
)
MULTI_SUBSET_SIZES = MULTI_SUBSET_MASK.sum(axis=1).astype(np.int64)
SEQUENCE_TO_INDEX = {label: index for index, label in enumerate(SEQUENCE_PERMUTATION_LABELS)}
SEQUENCE_OPTION_PAIRS = tuple(combinations(range(4), 2))
SEQUENCE_PAIRWISE_TARGETS = np.asarray(
    [
        [
            permutation.index(left) < permutation.index(right)
            for left, right in SEQUENCE_OPTION_PAIRS
        ]
        for permutation in SEQUENCE_PERMUTATIONS
    ],
    dtype=np.float32,
)


def _propagate_recording_vjepa_features(
    vjepa_video: np.ndarray,
    paths: np.ndarray,
) -> np.ndarray:
    """Share recording-level V-JEPA features across every QA row for that recording.

    V-JEPA encodes the visual recording, not a question category. Some historical
    archives populated the sidecar only for single-choice rows, leaving the multi
    and sequence rows for the same recording all-zero. Repair those rows in memory
    and reject archives where a recording has no source features or conflicting
    copies, so training and inference cannot silently lose the V-JEPA stream.
    """
    paths = np.asarray(paths).astype(str)
    if vjepa_video.ndim != 4 or vjepa_video.shape[0] != len(paths):
        raise ValueError(
            "V-JEPA features must have shape [question, modality, window, dimension]"
        )
    if vjepa_video.shape[1] != len(STAGE2_MODALITIES) or min(vjepa_video.shape[2:]) <= 0:
        raise ValueError("V-JEPA modality, window, or embedding dimensions are invalid")

    source_by_recording: dict[str, int] = {}
    missing_rows: list[tuple[int, str]] = []
    for index, (path, row) in enumerate(zip(paths, vjepa_video, strict=True)):
        if not np.isfinite(row).all():
            raise ValueError(f"V-JEPA features contain nonfinite values at row {index}")
        recording = str(path).replace("\\", "/").casefold()
        if np.any(row):
            previous = source_by_recording.get(recording)
            if previous is not None and not np.array_equal(vjepa_video[previous], row):
                raise ValueError(
                    f"V-JEPA features disagree across QA rows for recording {path!r}"
                )
            source_by_recording[recording] = index
        else:
            missing_rows.append((index, recording))

    missing_recordings = sorted({
        paths[index]
        for index, recording in missing_rows
        if recording not in source_by_recording
    })
    if missing_recordings:
        preview = ", ".join(map(repr, missing_recordings[:3]))
        suffix = " ..." if len(missing_recordings) > 3 else ""
        raise ValueError(
            f"V-JEPA archive has no source features for {len(missing_recordings)} "
            f"recording(s): {preview}{suffix}"
        )

    for index, recording in missing_rows:
        vjepa_video[index] = vjepa_video[source_by_recording[recording]]
    return vjepa_video


SEQUENCE_ALIGNMENT_TEMPERATURE = 1.0
SEQUENCE_DROP_DTW_TEMPERATURE = 0.1
SEQUENCE_DROP_PERCENTILE = 30.0
SEQUENCE_CLUSTER_TEMPERATURE = 0.1
SEQUENCE_PAIRWISE_TEMPERATURE = 1.0
DEFAULT_SEQUENCE_PAIRWISE_LOSS_WEIGHT = 0.1
TRAINABLE_CATEGORIES = (
    "single",
    "multi",
    "emotion",
    "combination",
    "object_interaction",
    "sequence",
)
CATEGORY_TO_INDEX = {
    category: index for index, category in enumerate(TRAINABLE_CATEGORIES)
}


def _mist_hidden_dimension(input_dimension: int) -> int:
    hidden = min(MIST_HIDDEN_DIMENSION, max(32, input_dimension))
    return ((hidden + MIST_ATTENTION_HEADS - 1) // MIST_ATTENTION_HEADS) * MIST_ATTENTION_HEADS


def _sinusoidal_temporal_encoding(
    windows: int,
    dimension: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    positions = torch.arange(windows, device=device, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, dimension, 2, device=device, dtype=torch.float32)
        * (-np.log(10_000.0) / dimension)
    )
    encoding = torch.zeros((windows, dimension), device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(positions * frequencies)
    encoding[:, 1::2] = torch.cos(positions * frequencies)
    return encoding.to(dtype=dtype)


class TemporalWindowEncoder(nn.Module):
    """Contextualize windows within each modality before candidate decoding."""

    def __init__(
        self,
        hidden_dimension: int,
        heads: int,
        layers: int = TEMPORAL_ENCODER_LAYERS,
        dropout: float = MIST_DROPOUT,
    ) -> None:
        super().__init__()
        if layers <= 0:
            raise ValueError("Temporal encoder layers must be positive")
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dimension,
            nhead=heads,
            dim_feedforward=hidden_dimension * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(hidden_dimension),
            enable_nested_tensor=False,
        )

    def forward(self, video: torch.Tensor, modality_mask: torch.Tensor,
                window_mask: torch.Tensor | None = None) -> torch.Tensor:
        if video.ndim != 4:
            raise ValueError("Temporal encoder expects video [B,M,T,H]")
        if modality_mask.shape != video.shape[:2]:
            raise ValueError("Temporal encoder modality mask does not match the video")
        batch, modalities, windows, hidden = video.shape
        sequences = video.reshape(batch * modalities, windows, hidden)
        if window_mask is not None:
            if window_mask.shape != video.shape[:3]:
                raise ValueError("Temporal window mask does not match video")
            valid = window_mask & modality_mask[:, :, None]
            valid_flat = valid.reshape(batch * modalities, windows)
            # An all-masked sequence would produce NaNs. Unmask a zero sentinel,
            # then remove every output from that sequence below.
            safe = valid_flat.clone()
            safe[~safe.any(dim=1), 0] = True
            sequences = sequences.masked_fill(~valid_flat[..., None], 0)
            contextualized = self.encoder(sequences, src_key_padding_mask=~safe)
            return contextualized.reshape(batch, modalities, windows, hidden).masked_fill(
                ~valid[..., None], 0
            )
        contextualized = self.encoder(sequences).reshape(batch, modalities, windows, hidden)
        return contextualized * modality_mask[:, :, None, None].to(video.dtype)


class DilatedTemporalSequenceEncoder(nn.Module):
    """Lightweight sequence-only temporal context at the native window rate."""

    def __init__(self, hidden_dimension: int, *, layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        if layers <= 0:
            raise ValueError("Sequence temporal layers must be positive")
        self.blocks = nn.ModuleList()
        for layer in range(layers):
            dilation = 2**layer
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "norm": nn.LayerNorm(hidden_dimension),
                        "depthwise": nn.Conv1d(
                            hidden_dimension,
                            hidden_dimension,
                            kernel_size=3,
                            padding=dilation,
                            dilation=dilation,
                            groups=hidden_dimension,
                        ),
                        "pointwise": nn.Conv1d(hidden_dimension, hidden_dimension, kernel_size=1),
                        "dropout": nn.Dropout(dropout),
                    }
                )
            )

    def forward(self, timeline: torch.Tensor) -> torch.Tensor:
        if timeline.ndim != 4:
            raise ValueError("Sequence temporal encoder expects [B,C,T,H]")
        batch, candidates, windows, hidden = timeline.shape
        output = timeline
        for block in self.blocks:
            residual = output
            encoded = block["norm"](output).reshape(batch * candidates, windows, hidden)
            encoded = encoded.transpose(1, 2)
            encoded = block["depthwise"](encoded)
            encoded = torch.nn.functional.gelu(encoded)
            encoded = block["pointwise"](encoded).transpose(1, 2)
            encoded = encoded.reshape(batch, candidates, windows, hidden)
            output = residual + block["dropout"](encoded)
        return output


class IterativeCandidateAttention(nn.Module):
    """One MIST-style select, fuse, and residual query-update iteration."""

    def __init__(self, hidden_dimension: int, heads: int, top_k: int, dropout: float) -> None:
        super().__init__()
        self.hidden_dimension = hidden_dimension
        self.top_k = top_k
        self.query_norm = nn.LayerNorm(hidden_dimension)
        self.timeline_norm = nn.LayerNorm(hidden_dimension)
        self.memory_norm = nn.LayerNorm(hidden_dimension)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dimension,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_residual_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(hidden_dimension)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dimension, hidden_dimension * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension * 4, hidden_dimension),
        )
        self.ffn_residual_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        video: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, candidates, hidden = query.shape
        _, modalities, windows, _ = video.shape
        query_for_selection = self.query_norm(query)
        memory_for_selection = self.memory_norm(video)

        available = modality_mask[:, :, None, None].to(video.dtype)
        timeline = (memory_for_selection * available).sum(dim=1)
        timeline = timeline / available.sum(dim=1).clamp_min(1.0)
        timeline = self.timeline_norm(timeline)
        temporal_scores = torch.einsum("bch,bth->bct", query_for_selection, timeline) / np.sqrt(
            hidden
        )
        selected_count = min(self.top_k, windows)
        selected_indices = temporal_scores.topk(selected_count, dim=-1).indices
        selected_windows = torch.zeros_like(temporal_scores, dtype=torch.bool)
        selected_windows.scatter_(-1, selected_indices, True)
        temporal_weights = temporal_scores.masked_fill(~selected_windows, float("-inf")).softmax(
            dim=-1
        )

        modality_scores = torch.einsum(
            "bch,bmth->bcmt", query_for_selection, memory_for_selection
        ) / np.sqrt(hidden)
        modality_scores = modality_scores.masked_fill(
            ~modality_mask[:, None, :, None], float("-inf")
        )
        modality_weights = modality_scores.softmax(dim=2)

        active_tokens = modality_mask[:, None, :, None] & selected_windows[:, :, None, :]
        joint_weights = temporal_weights[:, :, None, :] * modality_weights
        # Restore a feature-scale magnitude after multiplying two probability
        # distributions; attention dropout remains inside MultiheadAttention.
        value_scale = float(selected_count * modalities)
        expanded_memory = memory_for_selection[:, None].expand(
            batch, candidates, modalities, windows, hidden
        )
        keys = expanded_memory.reshape(batch * candidates, modalities * windows, hidden)
        values = (expanded_memory * joint_weights[..., None] * value_scale).reshape(
            batch * candidates, modalities * windows, hidden
        )
        key_padding_mask = ~active_tokens.reshape(batch * candidates, modalities * windows)
        query_token = query_for_selection.reshape(batch * candidates, 1, hidden)
        attended, _ = self.cross_attention(
            query_token,
            keys,
            values,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        query = query + self.attention_residual_dropout(attended.reshape(batch, candidates, hidden))
        query = query + self.ffn_residual_dropout(self.ffn(self.ffn_norm(query)))
        return query, {
            "temporal_scores": temporal_scores,
            "temporal_weights": temporal_weights,
            "selected_windows": selected_windows,
            "modality_weights": modality_weights,
        }


class CandidateMISTHead(nn.Module):
    """Iteratively update every answer candidate from spatial-temporal evidence."""

    def __init__(
        self,
        input_dimension: int,
        modalities: int,
        *,
        hidden_dimension: int | None = None,
        heads: int = MIST_ATTENTION_HEADS,
        iterations: int = MIST_ITERATIONS,
        top_k: int = MIST_TOP_K_WINDOWS,
        dropout: float = MIST_DROPOUT,
        temporal_encoder_layers: int = TEMPORAL_ENCODER_LAYERS,
    ) -> None:
        super().__init__()
        hidden_dimension = hidden_dimension or _mist_hidden_dimension(input_dimension)
        if hidden_dimension % heads:
            raise ValueError("MIST hidden dimension must be divisible by the attention heads")
        if modalities <= 0 or iterations <= 0 or top_k <= 0:
            raise ValueError("MIST modalities, iterations, and top-k must be positive")
        self.config = {
            "input_dimension": int(input_dimension),
            "modalities": int(modalities),
            "hidden_dimension": int(hidden_dimension),
            "heads": int(heads),
            "iterations": int(iterations),
            "top_k": int(top_k),
            "dropout": float(dropout),
            "temporal_encoder_layers": int(temporal_encoder_layers),
        }
        self.video_input_norm = nn.LayerNorm(input_dimension)
        self.text_input_norm = nn.LayerNorm(input_dimension)
        self.video_projection = nn.Linear(input_dimension, hidden_dimension, bias=False)

        self.modality_embedding = nn.Parameter(torch.zeros(modalities, hidden_dimension))
        nn.init.normal_(self.modality_embedding, std=0.02)
        self.embedding_dropout = nn.Dropout(dropout)
        self.temporal_encoder = TemporalWindowEncoder(
            hidden_dimension,
            heads,
            layers=temporal_encoder_layers,
            dropout=dropout,
        )
        self.iteration_blocks = nn.ModuleList(
            [
                IterativeCandidateAttention(hidden_dimension, heads, top_k, dropout)
                for _ in range(iterations)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dimension)
        self.scorer = nn.Linear(hidden_dimension, 1)

    def _encode_candidates(
        self,
        video: torch.Tensor,
        text: torch.Tensor,
        modality_mask: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, torch.Tensor]]]:
        if video.ndim != 4 or text.ndim != 3:
            raise ValueError("MIST expects video [B,M,T,D] and text [B,C,D]")
        if video.shape[0] != text.shape[0] or video.shape[-1] != text.shape[-1]:
            raise ValueError("MIST video and text batch/embedding dimensions must match")
        if modality_mask.shape != video.shape[:2] or not modality_mask.any(dim=1).all():
            raise ValueError("Every MIST example needs at least one available modality")
        if video.shape[1] != self.config["modalities"]:
            raise ValueError("MIST input modality count does not match its configuration")

        windows = video.shape[2]
        temporal_encoding = _sinusoidal_temporal_encoding(
            windows,
            self.config["hidden_dimension"],
            device=video.device,
            dtype=video.dtype,
        )
        projected_video = self.video_projection(self.video_input_norm(video))
        projected_video = projected_video + self.modality_embedding[None, :, None, :]
        projected_video = projected_video + temporal_encoding[None, None, :, :]
        projected_video = self.embedding_dropout(self.video_projection_norm(projected_video))
        projected_video = self.temporal_encoder(projected_video, modality_mask)
        initial_query = self.embedding_dropout(
            self.text_projection_norm(self.text_projection(self.text_input_norm(text)))
        )
        query = initial_query

        diagnostics: list[dict[str, torch.Tensor]] = []
        for block in self.iteration_blocks:
            query, iteration_diagnostics = block(query, projected_video, modality_mask)
            if return_diagnostics:
                diagnostics.append(iteration_diagnostics)
        return initial_query, query, diagnostics

    def forward(
        self,
        video: torch.Tensor,
        text: torch.Tensor,
        modality_mask: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        _, query, diagnostics = self._encode_candidates(
            video,
            text,
            modality_mask,
            return_diagnostics=return_diagnostics,
        )
        logits = self.scorer(self.final_norm(query)).squeeze(-1)
        if return_diagnostics:
            return logits, diagnostics
        return logits


class MultiSetMISTHead(CandidateMISTHead):
    """Score four options and predict set cardinality without imposing an order."""

    def __init__(
        self,
        input_dimension: int,
        modalities: int,
        *,
        hidden_dimension: int | None = None,
        heads: int = MIST_ATTENTION_HEADS,
        iterations: int = MIST_ITERATIONS,
        top_k: int = MIST_TOP_K_WINDOWS,
        dropout: float = MIST_DROPOUT,
        temporal_encoder_layers: int = TEMPORAL_ENCODER_LAYERS,
    ) -> None:
        super().__init__(
            input_dimension,
            modalities,
            hidden_dimension=hidden_dimension,
            heads=heads,
            iterations=iterations,
            top_k=top_k,
            dropout=dropout,
            temporal_encoder_layers=temporal_encoder_layers,
        )
        hidden = self.config["hidden_dimension"]
        self.evidence_norm = nn.LayerNorm(hidden)
        self.cardinality_phi = nn.Sequential(
            nn.Linear(hidden + 1, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
        )
        self.cardinality_rho = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 4),
        )

    def forward(
        self,
        video: torch.Tensor,
        text: torch.Tensor,
        modality_mask: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[dict[str, torch.Tensor]]]
    ):
        initial_query, query, diagnostics = self._encode_candidates(
            video,
            text,
            modality_mask,
            return_diagnostics=return_diagnostics,
        )
        option_logits = self.scorer(self.final_norm(query)).squeeze(-1)
        visual_evidence = self.evidence_norm(query - initial_query)
        cardinality_input = torch.cat(
            (visual_evidence, option_logits.unsqueeze(-1)),
            dim=-1,
        )
        per_option = self.cardinality_phi(cardinality_input)
        set_summary = torch.cat(
            (per_option.mean(dim=1), per_option.max(dim=1).values),
            dim=-1,
        )
        cardinality_logits = self.cardinality_rho(set_summary)
        if return_diagnostics:
            return option_logits, cardinality_logits, diagnostics
        return option_logits, cardinality_logits


class SequenceTransformerBlock(nn.Module):
    """Relate action queries, then update them from the complete video timeline."""

    def __init__(self, hidden_dimension: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.action_norm = nn.LayerNorm(hidden_dimension)
        self.action_attention = nn.MultiheadAttention(
            hidden_dimension,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.action_residual_dropout = nn.Dropout(dropout)
        self.query_norm = nn.LayerNorm(hidden_dimension)
        self.memory_norm = nn.LayerNorm(hidden_dimension)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dimension,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_residual_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(hidden_dimension)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dimension, hidden_dimension * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension * 4, hidden_dimension),
        )
        self.ffn_residual_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        video: torch.Tensor,
        modality_mask: torch.Tensor,
        memory_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized_actions = self.action_norm(query)
        related_actions, _ = self.action_attention(
            normalized_actions,
            normalized_actions,
            normalized_actions,
            need_weights=False,
        )
        query = query + self.action_residual_dropout(related_actions)

        batch, modalities, windows, hidden = video.shape
        memory = self.memory_norm(video).reshape(batch, modalities * windows, hidden)
        memory_mask = ~modality_mask[:, :, None].expand(-1, -1, windows).reshape(
            batch, modalities * windows
        )
        values = memory
        if memory_weights is not None:
            if memory_weights.shape != (batch, modalities, windows):
                raise ValueError("Token relevance dimensions do not match memory")
            flat_weights = memory_weights.reshape(batch, modalities * windows)
            memory_mask = memory_mask | (flat_weights <= 0)
            values = memory * flat_weights.unsqueeze(-1)
        empty_memory = memory_mask.all(dim=1)
        memory_mask = memory_mask.clone()
        memory_mask[empty_memory, 0] = False
        attended, _ = self.cross_attention(
            self.query_norm(query),
            memory,
            values,
            key_padding_mask=memory_mask,
            need_weights=False,
        )
        attended = attended.masked_fill(empty_memory[:, None, None], 0)
        query = query + self.attention_residual_dropout(attended)
        return query + self.ffn_residual_dropout(self.ffn(self.ffn_norm(query)))


class SequenceMISTHead(nn.Module):
    """Produce dense action-time alignment scores with full-timeline attention."""

    def __init__(
        self,
        input_dimension: int,
        modalities: int,
        *,
        hidden_dimension: int | None = None,
        heads: int = MIST_ATTENTION_HEADS,
        iterations: int = MIST_ITERATIONS,
        dropout: float = MIST_DROPOUT,
        temporal_encoder_layers: int = TEMPORAL_ENCODER_LAYERS,
    ) -> None:
        super().__init__()
        hidden_dimension = hidden_dimension or _mist_hidden_dimension(input_dimension)
        if hidden_dimension % heads:
            raise ValueError("Sequence hidden dimension must be divisible by the attention heads")
        if modalities <= 0 or iterations <= 0:
            raise ValueError("Sequence modalities and iterations must be positive")
        self.config = {
            "input_dimension": int(input_dimension),
            "modalities": int(modalities),
            "hidden_dimension": int(hidden_dimension),
            "heads": int(heads),
            "iterations": int(iterations),
            "dropout": float(dropout),
            "temporal_encoder_layers": int(temporal_encoder_layers),
        }
        self.video_input_norm = nn.LayerNorm(input_dimension)
        self.text_input_norm = nn.LayerNorm(input_dimension)
        self.video_projection = nn.Linear(input_dimension, hidden_dimension, bias=False)

        self.modality_embedding = nn.Parameter(torch.zeros(modalities, hidden_dimension))
        nn.init.normal_(self.modality_embedding, std=0.02)
        self.embedding_dropout = nn.Dropout(dropout)
        self.temporal_encoder = TemporalWindowEncoder(
            hidden_dimension,
            heads,
            layers=temporal_encoder_layers,
            dropout=dropout,
        )
        self.iteration_blocks = nn.ModuleList(
            [SequenceTransformerBlock(hidden_dimension, heads, dropout) for _ in range(iterations)]
        )
        self.final_norm = nn.LayerNorm(hidden_dimension)
        self.alignment_memory_norm = nn.LayerNorm(hidden_dimension)
        self.modality_query = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.modality_key = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.alignment_query = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.alignment_key = nn.Linear(hidden_dimension, hidden_dimension, bias=False)

    def forward(
        self,
        video: torch.Tensor,
        text: torch.Tensor,
        modality_mask: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if video.ndim != 4 or text.ndim != 3 or text.shape[1] != 4:
            raise ValueError("Sequence MIST expects video [B,M,T,D] and four text queries")
        if video.shape[0] != text.shape[0] or video.shape[-1] != text.shape[-1]:
            raise ValueError("Sequence video and text batch/embedding dimensions must match")
        if modality_mask.shape != video.shape[:2] or not modality_mask.any(dim=1).all():
            raise ValueError("Every sequence example needs at least one available modality")
        if video.shape[1] != self.config["modalities"]:
            raise ValueError("Sequence input modality count does not match its configuration")

        windows = video.shape[2]
        temporal_encoding = _sinusoidal_temporal_encoding(
            windows,
            self.config["hidden_dimension"],
            device=video.device,
            dtype=video.dtype,
        )
        projected_video = self.video_projection(self.video_input_norm(video))
        projected_video = projected_video + self.modality_embedding[None, :, None, :]
        projected_video = projected_video + temporal_encoding[None, None, :, :]
        projected_video = self.embedding_dropout(self.video_projection_norm(projected_video))
        projected_video = self.temporal_encoder(projected_video, modality_mask)
        initial_query = self.embedding_dropout(
            self.text_projection_norm(self.text_projection(self.text_input_norm(text)))
        )
        query = initial_query

        for block in self.iteration_blocks:
            query = block(query, projected_video, modality_mask)

        query = self.final_norm(query)
        memory = self.alignment_memory_norm(projected_video)
        modality_scores = torch.einsum(
            "bch,bmth->bcmt",
            self.modality_query(query),
            self.modality_key(memory),
        ) / np.sqrt(self.config["hidden_dimension"])
        modality_scores = modality_scores.masked_fill(
            ~modality_mask[:, None, :, None],
            float("-inf"),
        )
        modality_weights = modality_scores.softmax(dim=2)
        fused_timeline = torch.einsum("bcmt,bmth->bcth", modality_weights, memory)
        alignment_scores = torch.einsum(
            "bch,bcth->bct",
            self.alignment_query(query),
            self.alignment_key(fused_timeline),
        ) / np.sqrt(self.config["hidden_dimension"])
        window_scores = alignment_scores.transpose(1, 2)
        if return_diagnostics:
            available = modality_mask[:, :, None, None].to(projected_video.dtype)
            cluster_video = (projected_video * available).sum(dim=1) / available.sum(
                dim=1
            ).clamp_min(1.0)
            return window_scores, {
                "modality_weights": modality_weights,
                "cluster_video": cluster_video,
                "cluster_text": initial_query,
            }
        return window_scores



class PreviousSharedCategoryMISTHead(nn.Module):
    """Visual/sensor temporal encoders and one decoder shared across categories."""

    def __init__(
        self,
        input_dimension: int,
        modalities: int,
        *,
        vjepa_dimension: int = 1024,
        visual_fusion_mode: str = "iv2_vjepa_gated",
        hidden_dimension: int | None = None,
        heads: int = MIST_ATTENTION_HEADS,
        iterations: int = MIST_ITERATIONS,
        dropout: float = MIST_DROPOUT,
        temporal_encoder_layers: int = TEMPORAL_ENCODER_LAYERS,
        sensor_modalities: int = 0,
        imu_encoder: str = "handcrafted",
        skeleton_encoder: str = "handcrafted",
        sequence_decoder: str = "drop_dtw",
        sequence_temporal_layers: int = 2,
    ) -> None:
        super().__init__()
        if sequence_decoder not in ("drop_dtw", "ctc"):
            raise ValueError("Sequence decoder must be drop_dtw or ctc")
        self.sequence_decoder = sequence_decoder
        self.multi_calibration: dict[str, Any] | None = None
        hidden_dimension = hidden_dimension or _mist_hidden_dimension(input_dimension)
        if hidden_dimension % heads:
            raise ValueError("Shared hidden dimension must be divisible by attention heads")
        if modalities <= 0 or iterations <= 0:
            raise ValueError("Shared modalities and decoder iterations must be positive")
        if sequence_temporal_layers <= 0:
            raise ValueError("Sequence temporal layers must be positive")
        if not 0 <= sensor_modalities <= modalities:
            raise ValueError("Sensor modality count must be between zero and all modalities")
        if imu_encoder not in ("handcrafted", *PACKED_IMU_ENCODERS):
            raise ValueError(f"Unsupported IMU encoder: {imu_encoder}")
        if skeleton_encoder not in ("handcrafted", SKELETON_ENCODER):
            raise ValueError(f"Unsupported skeleton encoder: {skeleton_encoder}")
        if skeleton_encoder == SKELETON_ENCODER and (
            input_dimension != 512 or sensor_modalities != 2 or modalities != 6
        ):
            raise ValueError("ST-GCN++ requires six modalities and 512-wide padded features")
        self.skeleton_encoder = skeleton_encoder
        if imu_encoder in PACKED_IMU_ENCODERS and (
            input_dimension != 512 or sensor_modalities != 2
        ):
            raise ValueError("LIMU-BERT requires the six-stream, 512-coordinate packed cache")
        if visual_fusion_mode not in ("iv2_only", "vjepa_only", "iv2_vjepa_gated"):
            raise ValueError(f"Invalid visual_fusion_mode: {visual_fusion_mode}")

        self.config = {
            "input_dimension": int(input_dimension),
            "modalities": int(modalities),
            "vjepa_dimension": int(vjepa_dimension),
            "visual_fusion_mode": visual_fusion_mode,
            "hidden_dimension": int(hidden_dimension),
            "heads": int(heads),
            "iterations": int(iterations),
            "dropout": float(dropout),
            "temporal_encoder_layers": int(temporal_encoder_layers),
            "sensor_modalities": int(sensor_modalities),
            "imu_encoder": imu_encoder,
            "sequence_temporal_layers": int(sequence_temporal_layers),
        }
        if skeleton_encoder != "handcrafted":
            self.config["skeleton_encoder"] = skeleton_encoder
        if sequence_decoder != "drop_dtw":
            self.config["sequence_decoder"] = sequence_decoder
        
        self.video_input_norm = nn.LayerNorm(input_dimension)
        self.video_projection = nn.Linear(input_dimension, hidden_dimension, bias=False)
        self.video_projection_norm = nn.LayerNorm(hidden_dimension)

        self.vjepa_input_norm = nn.LayerNorm(vjepa_dimension)
        self.vjepa_projection = nn.Linear(vjepa_dimension, hidden_dimension, bias=False)
        self.vjepa_projection_norm = nn.LayerNorm(hidden_dimension)

        self.visual_fusion_norm = nn.LayerNorm(hidden_dimension)
        self.visual_category_embedding = nn.Embedding(
            len(TRAINABLE_CATEGORIES), hidden_dimension
        )
        self.visual_gate = nn.Sequential(
            nn.LayerNorm(hidden_dimension * 3 + 1),
            nn.Linear(hidden_dimension * 3 + 1, hidden_dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, 1),
        )
        nn.init.normal_(self.visual_gate[-1].weight, std=0.02)
        nn.init.zeros_(self.visual_gate[-1].bias)

        self.text_input_norm = nn.LayerNorm(input_dimension)
        self.text_projection = nn.Linear(input_dimension, hidden_dimension, bias=False)
        self.text_projection_norm = nn.LayerNorm(hidden_dimension)
        # Video streams share InternVideo2's representation, while IMU and pose
        # have very different statistics. Small modality-specific projections
        # adapt those sensor tokens without changing either InternVideo2 encoder.
        self.sensor_input_norms = nn.ModuleList(
            [nn.LayerNorm(input_dimension) for _ in range(sensor_modalities)]
        )
        self.sensor_projections = nn.ModuleList(
            [
                nn.Linear(input_dimension, hidden_dimension, bias=False)
                for _ in range(sensor_modalities)
            ]
        )
        self.limu_projection = (
            LimuSensorProjection(hidden_dimension, dropout) if imu_encoder == IMU_ENCODER else None
        )
        if imu_encoder == FULL_IMU_ENCODER:
            self.limu_projection = FullImuSensorProjection(hidden_dimension, dropout)

        self.modality_embedding = nn.Parameter(torch.zeros(modalities, hidden_dimension))
        nn.init.normal_(self.modality_embedding, std=0.02)
        self.embedding_dropout = nn.Dropout(dropout)

        # Visual streams now use V-JEPA and gated fusion (no TemporalWindowEncoder).
        # Sensor streams keep their existing temporal encoders.
        # Every answer category reuses these encoders and one decoder.

        self.sensor_temporal_encoders = nn.ModuleList(
            [
                TemporalWindowEncoder(
                    hidden_dimension,
                    heads,
                    layers=temporal_encoder_layers,
                    dropout=dropout,
                )
                for _ in range(sensor_modalities)
            ]
        )
        self.query_decoder = nn.ModuleList(
            [SequenceTransformerBlock(hidden_dimension, heads, dropout) for _ in range(iterations)]
        )
        self.final_norm = nn.LayerNorm(hidden_dimension)

        self.classification_scorers = nn.ModuleDict(
            {category: nn.Linear(hidden_dimension, 1) for category in SINGLE_CHOICE_CATEGORIES}
        )
        self.multi_option_scorer = nn.Linear(hidden_dimension, 1)
        self.multi_evidence_norm = nn.LayerNorm(hidden_dimension)
        self.multi_cardinality_phi = nn.Sequential(
            nn.Linear(hidden_dimension + 1, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
        )
        self.multi_cardinality_rho = nn.Sequential(
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 4),
        )
        self.sequence_memory_norm = nn.LayerNorm(hidden_dimension)
        self.sequence_modality_query = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.sequence_modality_key = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.sequence_alignment_query = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.sequence_alignment_key = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.sequence_temporal_encoder = DilatedTemporalSequenceEncoder(
            hidden_dimension,
            layers=sequence_temporal_layers,
            dropout=dropout,
        )
        # Only the opt-in architecture adds parameters or consumes initialization RNG.
        if sequence_decoder == "ctc":
            self.sequence_blank_scorer = nn.Linear(hidden_dimension, 1)

    @staticmethod
    def _align_temporal_features(features: torch.Tensor, windows: int) -> torch.Tensor:
        """Linearly align a modality timeline without reducing the target resolution."""
        if features.ndim != 4 or windows <= 0:
            raise ValueError("Temporal alignment expects [B,M,T,H] and positive windows")
        if features.shape[2] == windows:
            return features
        batch, modalities, source_windows, hidden = features.shape
        aligned = torch.nn.functional.interpolate(
            features.permute(0, 1, 3, 2).reshape(
                batch * modalities, hidden, source_windows
            ),
            size=windows,
            mode="linear",
            align_corners=False,
        )
        return aligned.reshape(batch, modalities, hidden, windows).permute(0, 1, 3, 2)

    def _conditioned_visual_gate(
        self,
        initial_query: torch.Tensor,
        h_iv: torch.Tensor,
        h_vj: torch.Tensor,
        availability: torch.Tensor,
        category: str,
    ) -> torch.Tensor:
        """Return an InternVideo2 mixture weight for each example and modality."""
        if category not in CATEGORY_TO_INDEX:
            raise ValueError(f"Unsupported visual-fusion category: {category}")
        if h_iv.shape != h_vj.shape or h_iv.ndim != 4:
            raise ValueError("Visual fusion streams must have matching [B,M,T,H] shapes")
        if availability.shape != h_iv.shape[:2]:
            raise ValueError("Visual availability does not match the fusion streams")
        category_index = torch.full(
            (h_iv.shape[0],),
            CATEGORY_TO_INDEX[category],
            device=h_iv.device,
            dtype=torch.long,
        )
        question = initial_query.mean(dim=1) + self.visual_category_embedding(category_index)
        question = question[:, None].expand(-1, h_iv.shape[1], -1)
        gate_input = torch.cat(
            (
                question,
                h_iv.mean(dim=2),
                h_vj.mean(dim=2),
                availability.to(h_iv.dtype).unsqueeze(-1),
            ),
            dim=-1,
        )
        return torch.sigmoid(self.visual_gate(gate_input)).unsqueeze(-1)

    def _encode(
        self,
        video: torch.Tensor,
        text: torch.Tensor,
        modality_mask: torch.Tensor,
        *,
        vjepa_video: torch.Tensor | None = None,
        category: str = "single",
        return_weights: bool = False,
    ) -> tuple:
        if video.ndim != 4 or text.ndim != 3:
            raise ValueError("Shared MIST expects video [B,M,T,D] and text [B,C,D]")
        if video.shape[0] != text.shape[0] or video.shape[-1] != text.shape[-1]:
            raise ValueError("Shared MIST video and text dimensions must match")
        if modality_mask.shape != video.shape[:2] or not modality_mask.any(dim=1).all():
            raise ValueError("Every shared MIST example needs an available modality")
        if video.shape[1] != self.config["modalities"]:
            raise ValueError("Shared MIST modality count does not match its configuration")

        temporal_encoding = _sinusoidal_temporal_encoding(
            video.shape[2],
            self.config["hidden_dimension"],
            device=video.device,
            dtype=video.dtype,
        )
        initial_query = self.embedding_dropout(
            self.text_projection_norm(self.text_projection(self.text_input_norm(text)))
        )
        memory_weights = (
            modality_mask[:, :, None].expand(-1, -1, video.shape[2]).to(video.dtype).clone()
        )
        visual_modalities = video.shape[1] - self.config["sensor_modalities"]
        
        iv2_video = video[:, :visual_modalities]

        if visual_modalities and vjepa_video is None:
            raise ValueError("vjepa_video must be provided for visual modalities")
        if visual_modalities and (
            vjepa_video.ndim != 4
            or vjepa_video.shape[:2] != (video.shape[0], visual_modalities)
            or vjepa_video.shape[2] <= 0
        ):
            raise ValueError(
                "vjepa_video must have shape [batch, visual modality, window, dimension]"
            )

        encoded_modalities: list[torch.Tensor] = []
        if visual_modalities:
            visual_availability = modality_mask[:, :visual_modalities]
            available = visual_availability[:, :, None, None].to(video.dtype)
            if self.config["visual_fusion_mode"] in ("vjepa_only", "iv2_vjepa_gated"):
                h_vj = self.vjepa_projection(self.vjepa_input_norm(vjepa_video))
                h_vj = self.vjepa_projection_norm(h_vj)
                h_vj = self._align_temporal_features(h_vj, video.shape[2]) * available

            if self.config["visual_fusion_mode"] in ("iv2_only", "iv2_vjepa_gated"):
                h_iv = self.video_projection(self.video_input_norm(iv2_video))
                h_iv = self.video_projection_norm(h_iv) * available

            if self.config["visual_fusion_mode"] == "iv2_only":
                fused_visual = h_iv
            elif self.config["visual_fusion_mode"] == "vjepa_only":
                fused_visual = h_vj
            else:
                gate = self._conditioned_visual_gate(
                    initial_query,
                    h_iv,
                    h_vj,
                    visual_availability,
                    category,
                )
                fused_visual = self.visual_fusion_norm(gate * h_iv + (1.0 - gate) * h_vj)
                fused_visual = fused_visual * available
            
            # Add embedding before storing
            visual_emb = self.modality_embedding[None, :visual_modalities, None, :]
            visual_temp = temporal_encoding[None, None, :, :]

            fused_visual = fused_visual + visual_emb + visual_temp
            fused_visual = self.embedding_dropout(fused_visual) * available
            
            encoded_modalities.append(fused_visual)
        projected_sensors: list[torch.Tensor] = []
        for sensor_index, (normalization, projection) in enumerate(
            zip(self.sensor_input_norms, self.sensor_projections, strict=True)
        ):
            sensor = video[:, visual_modalities + sensor_index]

                
            if sensor_index == 0 and self.limu_projection is not None:
                projected, relevance, _ = self.limu_projection(sensor, initial_query)
                projected_sensors.append(projected.unsqueeze(1))
                memory_weights[:, visual_modalities] = (
                    relevance * modality_mask[:, visual_modalities, None]
                )
            else:
                projected_sensors.append(projection(normalization(sensor)).unsqueeze(1))
                if sensor_index == 1 and self.skeleton_encoder == SKELETON_ENCODER:
                    memory_weights[:, visual_modalities + sensor_index] *= sensor.any(dim=-1)

        if projected_sensors:
            sensor_memory = torch.cat(projected_sensors, dim=1)
            sensor_emb = self.modality_embedding[None, visual_modalities:, None, :]
            sensor_memory = sensor_memory + sensor_emb
            sensor_memory = sensor_memory + temporal_encoding[None, None, :, :]
            sensor_memory = self.embedding_dropout(self.video_projection_norm(sensor_memory))
            
            for sensor_index, encoder in enumerate(self.sensor_temporal_encoders):
                modality_index = visual_modalities + sensor_index
                extra = {}
                if sensor_index == 1 and self.skeleton_encoder == SKELETON_ENCODER:
                    extra["window_mask"] = memory_weights[:, modality_index:modality_index + 1] > 0
                encoded_modalities.append(
                    encoder(
                        sensor_memory[:, sensor_index : sensor_index + 1],
                        modality_mask[:, modality_index : modality_index + 1],
                        **extra,
                    )
                )

        memory = torch.cat(encoded_modalities, dim=1)
        query = initial_query
        for block in self.query_decoder:
            query = block(
                query, memory, modality_mask,
                memory_weights=memory_weights if (
                    self.limu_projection is not None or self.skeleton_encoder == SKELETON_ENCODER
                ) else None,
            )
        result = (initial_query, self.final_norm(query), memory)
        return (*result, memory_weights) if return_weights else result

    def forward_classification(
        self,
        category: str,
        video: torch.Tensor,
        text: torch.Tensor,
        modality_mask: torch.Tensor,
        *,
        vjepa_video: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if category not in self.classification_scorers:
            raise ValueError(f"Unsupported shared classification category: {category}")
        _, query, _ = self._encode(
            video,
            text,
            modality_mask,
            vjepa_video=vjepa_video,
            category=category,
        )
        return self.classification_scorers[category](query).squeeze(-1)

    def forward_multi(
        self,
        video: torch.Tensor,
        text: torch.Tensor,
        modality_mask: torch.Tensor,
        *,
        vjepa_video: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        initial_query, query, _ = self._encode(
            video,
            text,
            modality_mask,
            vjepa_video=vjepa_video,
            category="multi",
        )
        option_logits = self.multi_option_scorer(query).squeeze(-1)
        evidence = self.multi_evidence_norm(query - self.final_norm(initial_query))
        per_option = self.multi_cardinality_phi(
            torch.cat((evidence, option_logits.unsqueeze(-1)), dim=-1)
        )
        summary = torch.cat((per_option.mean(dim=1), per_option.max(dim=1).values), dim=-1)
        return option_logits, self.multi_cardinality_rho(summary)

    def forward_sequence(
        self,
        video: torch.Tensor,
        text: torch.Tensor,
        modality_mask: torch.Tensor,
        *,
        vjepa_video: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if text.shape[1] != 4:
            raise ValueError("Shared sequence decoding requires four action queries")
        initial_query, query, contextualized_memory, memory_weights = self._encode(
            video,
            text,
            modality_mask,
            vjepa_video=vjepa_video,
            category="sequence",
            return_weights=True,
        )
        memory = self.sequence_memory_norm(contextualized_memory)
        modality_scores = torch.einsum(
            "bch,bmth->bcmt",
            self.sequence_modality_query(query),
            self.sequence_modality_key(memory),
        ) / np.sqrt(self.config["hidden_dimension"])
        modality_scores = modality_scores.masked_fill(
            ~modality_mask[:, None, :, None], float("-inf")
        )
        if self.limu_projection is not None or self.skeleton_encoder == SKELETON_ENCODER:
            modality_scores = modality_scores + memory_weights[:, None].clamp_min(1e-8).log()
            # A completely missing time bin has zero evidence, not a NaN softmax.
            modality_scores = modality_scores.masked_fill(memory_weights[:, None] <= 0, -1e4)
        modality_weights = modality_scores.softmax(dim=2)
        if self.limu_projection is not None or self.skeleton_encoder == SKELETON_ENCODER:
            modality_weights = modality_weights * (memory_weights[:, None] > 0)
            modality_weights = modality_weights / modality_weights.sum(
                dim=2, keepdim=True
            ).clamp_min(1e-8)
        fused_timeline = torch.einsum("bcmt,bmth->bcth", modality_weights, memory)
        fused_timeline = self.sequence_temporal_encoder(fused_timeline)
        alignment_scores = torch.einsum(
            "bch,bcth->bct",
            self.sequence_alignment_query(query),
            self.sequence_alignment_key(fused_timeline),
        ) / np.sqrt(self.config["hidden_dimension"])
        window_scores = alignment_scores.transpose(1, 2)
        if self.sequence_decoder == "ctc":
            # Averaging candidate-conditioned timelines keeps blank invariant to
            # option relabeling, while retaining modality availability/quality masks.
            blank_logits = self.sequence_blank_scorer(fused_timeline.mean(dim=1))
            window_scores = torch.cat((window_scores, blank_logits), dim=-1)
        if return_diagnostics:
            available = modality_mask[:, :, None, None].to(contextualized_memory.dtype)
            if self.skeleton_encoder == SKELETON_ENCODER:
                available = (memory_weights > 0).unsqueeze(-1).to(contextualized_memory.dtype)
            cluster_video = (contextualized_memory * available).sum(
                dim=1
            ) / available.sum(dim=1).clamp_min(1.0)
            return window_scores, {
                "modality_weights": modality_weights,
                "cluster_video": cluster_video,
                "cluster_text": initial_query,
            }
        return window_scores


@dataclass(frozen=True)
class FeatureSet:
    qa_ids: np.ndarray
    paths: np.ndarray
    categories: np.ndarray
    answers: np.ndarray
    video: np.ndarray
    modality_mask: np.ndarray
    text: np.ndarray
    multi_text: np.ndarray
    sequence_text: np.ndarray
    option_mask: np.ndarray
    targets: np.ndarray
    windows: int
    window_counts: np.ndarray
    default_windows: int
    temporal_windows: int
    modalities: tuple[str, ...]
    imu_encoder: str = "handcrafted"
    imu_contract: str = ""
    skeleton_encoder: str = "handcrafted"
    skeleton_contract: str = ""
    vjepa_video: np.ndarray | None = None
    iv2_video_16: np.ndarray | None = None
    iv2_video_8: np.ndarray | None = None
    iv2_resolution_contract: str = ""
    text_prompt_version: str = ""
    multi_query_prompt_version: str = ""

    @classmethod
    def load(cls, path: Path) -> FeatureSet:
        with np.load(path, allow_pickle=False) as data:
            version = int(data["format_version"].item())
            if version != FEATURE_FORMAT_VERSION:
                raise ValueError(f"Unsupported Stage 2 feature format: {version}")
            modalities = tuple(data["modalities"].astype(str).tolist())
            valid_modalities = (STAGE2_MODALITIES, STAGE2_MULTIMODAL_MODALITIES)
            if modalities not in valid_modalities:
                raise ValueError(
                    f"Expected Stage 2 modalities in {valid_modalities}, found {modalities}"
                )
            video = data["video"].astype(np.float32)
            modality_mask = data["modality_mask"].astype(bool)
            if video.ndim != 4 or video.shape[1] != len(modalities):
                raise ValueError("Expected video features shaped [question, modality, window, dim]")
            if modality_mask.shape != video.shape[:2]:
                raise ValueError("Stage 2 modality mask does not match video features")
            stored_windows = int(data["windows"].item())
            default_windows = int(data["default_windows"].item())
            temporal_windows = int(data["temporal_windows"].item())
            if stored_windows != video.shape[2]:
                raise ValueError("Stored Stage 2 window count does not match video features")
            if min(default_windows, temporal_windows) <= 0:
                raise ValueError("Stage 2 sampling window counts must be positive")
            if max(default_windows, temporal_windows) > stored_windows:
                raise ValueError("Stage 2 sampling window counts exceed stored video features")
            window_counts = data["window_counts"].astype(np.int64)
            if window_counts.shape != (video.shape[0],):
                raise ValueError("Stage 2 window counts do not match video features")
            if (window_counts <= 0).any() or (window_counts > video.shape[2]).any():
                raise ValueError("Stage 2 window counts are outside the stored feature range")
            categories = data["categories"].astype(str)
            paths = data["paths"].astype(str)
            expected_counts = np.asarray(
                [
                    windows_for_category(
                        category,
                        default_windows=default_windows,
                        temporal_windows=temporal_windows,
                    )
                    for category in categories
                ],
                dtype=np.int64,
            )
            if not np.array_equal(window_counts, expected_counts):
                raise ValueError("Stage 2 window counts do not match question categories")
            text = data["text"].astype(np.float32)
            multi_text = data["multi_text"].astype(np.float32)
            sequence_text = data["sequence_text"].astype(np.float32)
            option_mask = data["option_mask"].astype(bool)
            targets = data["targets"].astype(np.float32)
            expected_text_shape = (video.shape[0], 4, video.shape[-1])
            if text.shape != expected_text_shape:
                raise ValueError("Expected Stage 2 text features shaped [question, 4 options, dim]")
            expected_multi_shape = (
                video.shape[0],
                len(MULTI_COMBINATIONS),
                video.shape[-1],
            )
            if multi_text.shape != expected_multi_shape:
                raise ValueError(
                    "Expected Stage 2 multi text features shaped [question, 15 candidates, dim]"
                )
            expected_sequence_shape = (
                video.shape[0],
                len(SEQUENCE_PERMUTATIONS),
                video.shape[-1],
            )
            if sequence_text.shape != expected_sequence_shape:
                raise ValueError(
                    "Expected Stage 2 sequence text features shaped [question, 24 candidates, dim]"
                )
            if option_mask.shape != text.shape[:2]:
                raise ValueError("Stage 2 option mask does not match text features")
            if targets.shape != (video.shape[0], 4):
                raise ValueError("Stage 2 targets must contain four option indicators")
            imu_encoder = (
                str(data["imu_encoder"].item()) if "imu_encoder" in data else "handcrafted"
            )
            imu_contract = str(data["imu_contract"].item()) if "imu_contract" in data else ""
            skeleton_encoder = (str(data["skeleton_encoder"].item())
                                if "skeleton_encoder" in data else "handcrafted")
            skeleton_contract = (str(data["skeleton_contract"].item())
                                 if "skeleton_contract" in data else "")
            if skeleton_encoder not in ("handcrafted", SKELETON_ENCODER):
                raise ValueError(f"Unsupported cached skeleton encoder: {skeleton_encoder}")
            if skeleton_encoder == SKELETON_ENCODER:
                if modalities != STAGE2_MULTIMODAL_MODALITIES or video.shape[-1] != 512:
                    raise ValueError("ST-GCN++ requires the six-stream 512-wide cache")
                if not skeleton_contract or json.loads(skeleton_contract).get(
                    "encoder"
                ) != skeleton_encoder:
                    raise ValueError("ST-GCN++ cache is missing its preprocessing contract")
                skeleton = video[:, 5]
                if not np.isfinite(skeleton).all() or np.any(skeleton[..., 256:] != 0):
                    raise ValueError("ST-GCN++ requires finite embeddings and zero padding")
                valid_bins = np.any(skeleton != 0, axis=-1)
                if not np.array_equal(valid_bins.any(axis=-1), modality_mask[:, 5]):
                    raise ValueError("Skeleton availability disagrees with its temporal features")
                if np.any(valid_bins & (np.arange(stored_windows)[None] >= window_counts[:, None])):
                    raise ValueError("Skeleton features extend past the question's window count")
            if imu_encoder not in ("handcrafted", *PACKED_IMU_ENCODERS):
                raise ValueError(f"Unsupported cached IMU encoder: {imu_encoder}")
            if imu_encoder in PACKED_IMU_ENCODERS:
                if modalities != STAGE2_MULTIMODAL_MODALITIES or video.shape[-1] != 512:
                    raise ValueError("LIMU-BERT features require the six-stream packed layout")
                if not imu_contract or json.loads(imu_contract).get("encoder") != imu_encoder:
                    raise ValueError("LIMU-BERT cache is missing its preprocessing contract")
                imu = video[:, 4]
                if imu_encoder == FULL_IMU_ENCODER:
                    validate_packed(imu)
                    if json.loads(imu_contract).get("model_version") != "base_v1":
                        raise ValueError("Full IMU cache must use pretrained base_v1")
                else:
                    quality = imu[..., QUALITY_START:PACKED_DIM]
                    if not np.isfinite(imu).all() or (quality < 0).any() or (quality > 1).any():
                        raise ValueError("Invalid LIMU-BERT embeddings or quality fields")
                    if np.any(imu[..., PACKED_DIM:] != 0):
                        raise ValueError("LIMU-BERT padding must be zero")
                    from .limu_features import AUX_CHANNELS, DEVICE_DIM, EMBED_DIM

                    if json.loads(imu_contract).get("aux_channels") != list(AUX_CHANNELS):
                        raise ValueError("Rebuild IMU cache: expected twelve auxiliary fields")
                    devices = imu[..., :QUALITY_START].reshape(*imu.shape[:-1], 5, DEVICE_DIM)
                    availability = devices[..., EMBED_DIM + 12:]
                    if (availability < 0).any() or (availability > 1).any():
                        raise ValueError("Invalid IMU auxiliary availability")
            vjepa_video = data["vjepa_video"].astype(np.float32) if "vjepa_video" in data else None
            if vjepa_video is not None:
                vjepa_video = _propagate_recording_vjepa_features(vjepa_video, paths)
            iv2_video_16 = (
                data["iv2_video_16"].astype(np.float32) if "iv2_video_16" in data else None
            )
            iv2_video_8 = (
                data["iv2_video_8"].astype(np.float32) if "iv2_video_8" in data else None
            )
            if (iv2_video_16 is None) != (iv2_video_8 is None):
                raise ValueError("Multi-resolution caches require both 16- and 8-window IV2 arrays")
            if iv2_video_16 is not None:
                expected_prefix = (video.shape[0], 4)
                if iv2_video_16.shape != (*expected_prefix, 16, video.shape[-1]):
                    raise ValueError("Expected iv2_video_16 shaped [question,4,16,dim]")
                if iv2_video_8.shape != (*expected_prefix, 8, video.shape[-1]):
                    raise ValueError("Expected iv2_video_8 shaped [question,4,8,dim]")
                if not np.isfinite(iv2_video_16).all() or not np.isfinite(iv2_video_8).all():
                    raise ValueError("Multi-resolution IV2 features must be finite")
                for resolution in (iv2_video_16, iv2_video_8):
                    present = np.any(resolution != 0, axis=(-2, -1))
                    if not np.array_equal(present, modality_mask[:, :4]):
                        raise ValueError(
                            "Multi-resolution IV2 availability disagrees with the 64-window cache"
                        )
            iv2_resolution_contract = (
                str(data["iv2_resolution_contract"].item())
                if "iv2_resolution_contract" in data else ""
            )
            text_prompt_version = (
                str(data["text_prompt_version"].item())
                if "text_prompt_version" in data else ""
            )
            multi_query_prompt_version = (
                str(data["multi_query_prompt_version"].item())
                if "multi_query_prompt_version" in data else ""
            )
            return cls(
                qa_ids=data["qa_ids"].astype(str),
                paths=paths,
                categories=categories,
                answers=data["answers"].astype(str),
                video=video,
                modality_mask=modality_mask,
                text=text,
                multi_text=multi_text,
                sequence_text=sequence_text,
                option_mask=option_mask,
                targets=targets,
                windows=stored_windows,
                window_counts=window_counts,
                default_windows=default_windows,
                temporal_windows=temporal_windows,
                modalities=modalities,
                imu_encoder=imu_encoder,
                imu_contract=imu_contract,
                skeleton_encoder=skeleton_encoder,
                skeleton_contract=skeleton_contract,
                vjepa_video=vjepa_video,
                iv2_video_16=iv2_video_16,
                iv2_video_8=iv2_video_8,
                iv2_resolution_contract=iv2_resolution_contract,
                text_prompt_version=text_prompt_version,
                multi_query_prompt_version=multi_query_prompt_version,
            )


def _target_vector(answer: str) -> np.ndarray:
    selected = set(str(answer).strip().upper())
    return np.asarray([float(letter in selected) for letter in "ABCD"], dtype=np.float32)


def _videos_by_modality(videos: list[Path]) -> dict[str, Path]:
    wanted = {name.casefold(): name for name in STAGE2_MODALITIES}
    indexed: dict[str, Path] = {}
    for video in videos:
        canonical = wanted.get(video.parent.name.casefold())
        if canonical is not None:
            indexed[canonical] = video
    return indexed


def _encode_modalities(
    backend: Stage2Backend,
    videos: list[Path],
    *,
    windows: int,
) -> tuple[np.ndarray, np.ndarray]:
    indexed = _videos_by_modality(videos)
    encoded: dict[str, np.ndarray] = {}
    for modality in STAGE2_MODALITIES:
        path = indexed.get(modality)
        if path is not None:
            encoded[modality] = backend.encode_video(path, windows=windows)
    if not encoded:
        raise FileNotFoundError("No supported Stage 2 visual modality is available")

    example = next(iter(encoded.values()))
    features = np.zeros(
        (len(STAGE2_MODALITIES), windows, example.shape[-1]),
        dtype=np.float32,
    )
    mask = np.zeros(len(STAGE2_MODALITIES), dtype=bool)
    for index, modality in enumerate(STAGE2_MODALITIES):
        if modality in encoded:
            features[index] = encoded[modality]
            mask[index] = True
    return features, mask


def extract_features(
    split: str,
    *,
    output: Path,
    windows: int = DEFAULT_WINDOWS,
    temporal_windows: int = TEMPORAL_WINDOWS,
    dtype: str = "bf16",
    data_dir: str | Path | None = None,
) -> Path:
    from tqdm import tqdm

    if output.suffix.casefold() != ".npz":
        output = output.with_suffix(".npz")
    paths = discover_dataset(data_dir)
    train, test, _ = load_tables(paths)
    table = train if split == "train" else test
    storage_windows = max(windows, temporal_windows)
    video_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    media_cache_dir = output.parent / f"{output.stem}_media_cache"
    media_cache_dir.mkdir(parents=True, exist_ok=True)
    expected_media_caches = []
    for _, row in table.iterrows():
        row_windows = windows_for_category(
            row["category"],
            default_windows=windows,
            temporal_windows=temporal_windows,
        )
        cache_key = sha256(
            (f"{MEDIA_CACHE_FORMAT_VERSION}|{model_id()}|{row_windows}|{row['path']}").encode()
        ).hexdigest()[:24]
        expected_media_caches.append(media_cache_dir / f"{cache_key}.npz")
    complete_media_cache = all(path.is_file() for path in expected_media_caches)
    backend = Stage2Backend.load(dtype=dtype, text_only=complete_media_cache)

    video_rows: list[np.ndarray] = []
    modality_masks: list[np.ndarray] = []
    text_rows: list[np.ndarray] = []
    multi_text_rows: list[np.ndarray] = []
    sequence_text_rows: list[np.ndarray] = []
    option_masks: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    answers: list[str] = []
    window_counts: list[int] = []

    for _, row in tqdm(table.iterrows(), total=len(table), desc=f"Stage 2 {split}"):
        media_key = str(row["path"])
        row_windows = windows_for_category(
            row["category"],
            default_windows=windows,
            temporal_windows=temporal_windows,
        )
        cache_id = (media_key, row_windows)
        if cache_id not in video_cache:
            cache_key = sha256(
                f"{MEDIA_CACHE_FORMAT_VERSION}|{model_id()}|{row_windows}|{media_key}".encode()
            ).hexdigest()[:24]
            cache_file = media_cache_dir / f"{cache_key}.npz"
            if cache_file.exists():
                with np.load(cache_file, allow_pickle=False) as cached:
                    cached_video = cached["video"].astype(np.float32)
                    cached_mask = cached["modality_mask"].astype(bool)
                    expected_shape = (len(STAGE2_MODALITIES), row_windows)
                    if cached_video.shape[:2] != expected_shape:
                        raise ValueError(f"Invalid Stage 2 media cache shape: {cache_file}")
                    if cached_mask.shape != (len(STAGE2_MODALITIES),):
                        raise ValueError(f"Invalid Stage 2 media cache mask: {cache_file}")
                    video_cache[cache_id] = cached_video, cached_mask
            else:
                videos = resolve_video_files(paths, media_key)
                video_cache[cache_id] = _encode_modalities(
                    backend,
                    videos,
                    windows=row_windows,
                )
                video, modality_mask = video_cache[cache_id]
                temporary = cache_file.with_suffix(".tmp.npz")
                np.savez_compressed(
                    temporary,
                    video=video.astype(np.float16),
                    modality_mask=modality_mask,
                )
                temporary.replace(cache_file)
        video, modality_mask = video_cache[cache_id]
        padded_video = np.zeros(
            (len(STAGE2_MODALITIES), storage_windows, video.shape[-1]),
            dtype=np.float32,
        )
        padded_video[:, :row_windows] = video
        video_rows.append(padded_video)
        modality_masks.append(modality_mask)
        window_counts.append(row_windows)

        labels, encoded = backend.encode_options(row)
        padded = np.zeros((4, encoded.shape[1]), dtype=np.float32)
        option_mask = np.zeros(4, dtype=bool)
        for label, feature in zip(labels, encoded, strict=True):
            index = ord(label) - ord("A")
            padded[index] = feature
            option_mask[index] = True
        text_rows.append(padded)
        option_masks.append(option_mask)

        multi_padded = np.zeros(
            (len(MULTI_COMBINATIONS), encoded.shape[1]),
            dtype=np.float32,
        )
        if str(row["category"]).strip().casefold() == "multi":
            labels, multi_padded = backend.encode_multi_combinations(row)
            if tuple(labels) != MULTI_COMBINATION_LABELS:
                raise ValueError("Multi query order must match the canonical 15 sets")
        multi_text_rows.append(multi_padded)

        sequence_padded = np.zeros(
            (len(SEQUENCE_PERMUTATIONS), encoded.shape[1]),
            dtype=np.float32,
        )
        # Retain this legacy field for schema compatibility. The sequence head
        # consumes the four individual option embeddings and scores all orders.
        sequence_text_rows.append(sequence_padded)
        answer = str(row.get("answer", ""))
        answers.append(answer)
        targets.append(_target_vector(answer))

    stacked_modality_masks = np.stack(modality_masks)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        format_version=np.asarray(FEATURE_FORMAT_VERSION, dtype=np.int64),
        split=np.asarray(split),
        model_id=np.asarray(model_id()),
        upstream_revision=np.asarray(DEFAULT_UPSTREAM_REVISION),
        windows=np.asarray(storage_windows, dtype=np.int64),
        window_counts=np.asarray(window_counts, dtype=np.int64),
        default_windows=np.asarray(windows, dtype=np.int64),
        temporal_windows=np.asarray(temporal_windows, dtype=np.int64),
        modalities=np.asarray(STAGE2_MODALITIES),
        qa_ids=table["qa_id"].astype(str).to_numpy(dtype=str),
        paths=table["path"].astype(str).to_numpy(dtype=str),
        categories=table["category"].astype(str).to_numpy(dtype=str),
        answers=np.asarray(answers),
        video=np.stack(video_rows).astype(np.float16),
        modality_mask=stacked_modality_masks,
        text=np.stack(text_rows).astype(np.float16),
        multi_text=np.stack(multi_text_rows).astype(np.float16),
        multi_query_format=np.asarray("combination_question_first_full_v1"),
        sequence_text=np.stack(sequence_text_rows).astype(np.float16),
        option_mask=np.stack(option_masks),
        targets=np.stack(targets).astype(np.float32),
    )
    modality_counts = {
        modality: int(stacked_modality_masks[:, index].sum())
        for index, modality in enumerate(STAGE2_MODALITIES)
    }
    print(
        json.dumps(
            {
                "split": split,
                "questions": len(table),
                "unique_clips": int(table["path"].nunique()),
                "video_encodings": len(video_cache),
                "default_windows": windows,
                "temporal_windows": temporal_windows,
                "stored_windows": storage_windows,
                "modality_counts": modality_counts,
                "output": str(output),
            },
            indent=2,
        )
    )
    return output


def subject_from_path(value: str) -> str:
    for part in str(value).replace("\\", "/").split("/"):
        if re.fullmatch(r"user\d+", part, flags=re.IGNORECASE):
            return part.casefold()
    return str(value).casefold()


def subject_validation_mask(
    paths: np.ndarray, *, seed: int = 42, fraction: float = 0.2
) -> np.ndarray:
    subjects = np.asarray([subject_from_path(item) for item in paths])
    unique = np.unique(subjects)
    if len(unique) < 2:
        raise ValueError("At least two subjects are required for held-out validation")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    count = max(1, min(len(unique) - 1, int(round(len(unique) * fraction))))
    return np.isin(subjects, unique[:count])


def subject_cross_validation_masks(
    paths: np.ndarray,
    *,
    folds: int = DEFAULT_CV_FOLDS,
    seed: int = 42,
) -> tuple[np.ndarray, ...]:
    """Return deterministic subject-disjoint validation masks covering every row once."""
    subjects = np.asarray([subject_from_path(item) for item in paths])
    unique = np.unique(subjects)
    if folds < 2:
        raise ValueError("Cross-validation requires at least two folds")
    if folds > len(unique):
        raise ValueError(
            f"Cross-validation folds ({folds}) exceed unique subjects ({len(unique)})"
        )
    shuffled = unique.copy()
    np.random.default_rng(seed).shuffle(shuffled)
    return tuple(
        np.isin(subjects, fold_subjects) for fold_subjects in np.array_split(shuffled, folds)
    )


def _masked_modality_weights(mask: Any, gate_logits: Any) -> Any:
    expanded = gate_logits.unsqueeze(0).expand(mask.shape[0], -1)
    return expanded.masked_fill(~mask, float("-inf")).softmax(dim=1)


def _multimodal_logits(
    video: Any,
    text: Any,
    modality_mask: Any,
    weight: Any,
    logit_scale: Any,
    bias: Any,
    gate_logits: Any,
    temporal_scale: Any,
) -> Any:
    import torch

    sim = torch.einsum("nmwd,nod->nmow", video, text)
    scaled_sim = sim * temporal_scale.exp()[None, :, None, None]
    attn = scaled_sim.softmax(dim=-1)
    attended_video = torch.einsum("nmow,nmwd->nmod", attn, video)
    interaction = attended_video * text[:, None, :, :]
    per_modality = (interaction * weight[None, :, None, :]).sum(dim=-1)
    per_modality = per_modality * logit_scale.exp()[None, :, None] + bias[None, :, None]
    gates = _masked_modality_weights(modality_mask, gate_logits)
    return (per_modality * gates[:, :, None]).sum(dim=1)


def _multimodal_window_logits(
    video: Any,
    text: Any,
    modality_mask: Any,
    weight: Any,
    logit_scale: Any,
    bias: Any,
    gate_logits: Any,
    temporal_scale: Any,
) -> Any:
    interaction = video[:, :, :, None, :] * text[:, None, None, :, :]
    per_modality = (interaction * weight[None, :, None, None, :]).sum(dim=-1)
    per_modality = per_modality * logit_scale.exp()[None, :, None, None] + bias[None, :, None, None]
    gates = _masked_modality_weights(modality_mask, gate_logits)
    return (per_modality * gates[:, :, None, None]).sum(dim=1)


def _classification_logits(
    video: Any,
    text: Any,
    modality_mask: Any,
    parameters: tuple[Any, ...],
    category: str,
    *,
    gumbel_temperature: float,
    sample_gumbel: bool,
) -> Any:
    """Apply the category-specific temporal pooling used by classification heads."""
    if category in GUMBEL_WINDOW_CATEGORIES:
        window_logits = _multimodal_window_logits(
            video,
            text,
            modality_mask,
            *parameters,
        )
        return _gumbel_softmax_window_pool(
            window_logits,
            temperature=gumbel_temperature,
            sample_gumbel=sample_gumbel,
        )
    return _multimodal_logits(video, text, modality_mask, *parameters)


def _gumbel_softmax_window_pool(
    window_logits: Any,
    *,
    temperature: float,
    sample_gumbel: bool,
) -> Any:
    """Use Eq. 6.79 weights to average each option's window logits."""
    import torch

    if window_logits.ndim != 3 or window_logits.shape[1] <= 0:
        raise ValueError("Gumbel pooling expects [batch, window, option] logits")
    if temperature <= 0:
        raise ValueError("Gumbel-softmax temperature must be positive")
    option_windows = window_logits.transpose(1, 2)
    if sample_gumbel:
        epsilon = torch.finfo(option_windows.dtype).eps
        uniform = torch.rand_like(option_windows).clamp(min=epsilon, max=1.0 - epsilon)
        noise = -torch.log(-torch.log(uniform))
        selector_logits = option_windows + noise
    else:
        selector_logits = option_windows
    weights = torch.softmax(selector_logits / temperature, dim=-1)
    return (weights * option_windows).sum(dim=-1)


def _exact_predictions(logits: Any, mask: Any, category: str, threshold: float = 0.5) -> Any:
    import torch

    if category == "multi":
        predictions = (logits.sigmoid() >= threshold) & mask
        empty = ~predictions.any(dim=1)
        if empty.any():
            fallback = logits.masked_fill(~mask, float("-inf")).argmax(dim=1)
            predictions[empty, fallback[empty]] = True
        return predictions
    chosen = logits.masked_fill(~mask, float("-inf")).argmax(dim=1)
    return torch.nn.functional.one_hot(chosen, num_classes=4).bool()


def _validation_accuracy(
    logits: Any,
    mask: Any,
    targets: Any,
    category: str,
    threshold: float = 0.5,
) -> float:
    predicted = _exact_predictions(logits, mask, category, threshold=threshold)
    expected = targets.bool() & mask
    return float((predicted == expected).all(dim=1).float().mean().item())


def _selected_video_windows(
    features: FeatureSet,
    selected: np.ndarray,
    category: str,
) -> np.ndarray:
    counts = np.unique(features.window_counts[selected])
    if counts.shape != (1,):
        raise ValueError(f"Category {category} has inconsistent window counts: {counts.tolist()}")
    return features.video[selected, :, : int(counts[0]), :]


def _pairwise_pool_windows(video: np.ndarray) -> np.ndarray:
    """Average consecutive windows while preserving the embedding dimension."""
    windows = video.shape[-2]
    if windows % 2:
        raise ValueError("Consecutive-pair pooling requires an even window count")
    paired_shape = (*video.shape[:-2], windows // 2, 2, video.shape[-1])
    return video.reshape(paired_shape).mean(axis=-2)


def _pool_windows_to_segments(video: np.ndarray, *, segments: int = 4) -> np.ndarray:
    """Pool a uniformly sampled timeline into consecutive temporal segments."""
    windows = video.shape[-2]
    if segments <= 0 or windows % segments:
        raise ValueError("Window count must be divisible by the temporal segment count")
    pooled_shape = (*video.shape[:-2], segments, windows // segments, video.shape[-1])
    return video.reshape(pooled_shape).mean(axis=-2)


def _sequence_target_indices(answers: np.ndarray) -> np.ndarray:
    indices: list[int] = []
    for answer in answers:
        canonical = str(answer).strip().upper()
        if canonical not in SEQUENCE_TO_INDEX:
            raise ValueError(f"Expected a four-option sequence, found {answer!r}")
        indices.append(SEQUENCE_TO_INDEX[canonical])
    return np.asarray(indices, dtype=np.int64)


def _multi_target_indices(answers: np.ndarray) -> np.ndarray:
    indices: list[int] = []
    for answer in answers:
        raw = str(answer).strip().upper()
        canonical = "".join(sorted(raw))
        if len(set(raw)) != len(raw) or canonical not in MULTI_TO_INDEX:
            raise ValueError(f"Expected a non-empty combination of options A-D, found {answer!r}")
        indices.append(MULTI_TO_INDEX[canonical])
    return np.asarray(indices, dtype=np.int64)


def _multi_set_scores(option_logits: torch.Tensor, cardinality_logits: torch.Tensor) -> torch.Tensor:
    """Unnormalized joint scores in the repository's canonical subset order."""
    if option_logits.ndim != 2 or option_logits.shape[1] != 4:
        raise ValueError("Multi set loss expects option logits [B,4]")
    if cardinality_logits.shape != option_logits.shape:
        raise ValueError("Multi set loss expects cardinality logits [B,4]")
    mask = torch.as_tensor(MULTI_SUBSET_MASK, device=option_logits.device,
                           dtype=option_logits.dtype)
    sizes = torch.as_tensor(MULTI_SUBSET_SIZES - 1, device=option_logits.device)
    included = torch.nn.functional.logsigmoid(option_logits) @ mask.T
    excluded = torch.nn.functional.logsigmoid(-option_logits) @ (1 - mask).T
    return torch.log_softmax(cardinality_logits, dim=-1)[:, sizes] + included + excluded


def _multi_set_log_probabilities(option_logits, cardinality_logits):
    """All fifteen nonempty sets compete in one global normalization."""
    return torch.log_softmax(_multi_set_scores(option_logits, cardinality_logits), dim=-1)


def _numpy_multi_set_log_probabilities(option_logits, cardinality_logits):
    if option_logits.shape != (4,) or cardinality_logits.shape != (4,):
        raise ValueError("Multi set decoding expects four option and four cardinality logits")

    def log_softmax(values):
        maximum = values.max()
        return values - maximum - np.log(np.exp(values - maximum).sum())

    logits = option_logits.astype(np.float64)
    mask = MULTI_SUBSET_MASK.astype(np.float64)
    scores = (log_softmax(cardinality_logits.astype(np.float64))[MULTI_SUBSET_SIZES - 1]
              + mask @ -np.logaddexp(0, -logits)
              + (1 - mask) @ -np.logaddexp(0, logits))
    return log_softmax(scores)


def _decode_multi_set(
    option_logits: np.ndarray,
    cardinality_logits: np.ndarray,
) -> str:
    index = int(_numpy_multi_set_log_probabilities(option_logits, cardinality_logits).argmax())
    return MULTI_COMBINATION_LABELS[index]


def _decode_multi_combination(logits: np.ndarray) -> str:
    if logits.shape != (len(MULTI_COMBINATION_LABELS),):
        raise ValueError("Multi decoding expects one score for each of the 15 candidates")
    return MULTI_COMBINATION_LABELS[int(logits.argmax())]


def _decode_sequence_candidate(logits: np.ndarray) -> str:
    if logits.shape != (len(SEQUENCE_PERMUTATION_LABELS),):
        raise ValueError("Sequence decoding expects one score for each of the 24 candidates")
    return SEQUENCE_PERMUTATION_LABELS[int(logits.argmax())]


def _smooth_minimum(values: torch.Tensor, *, temperature: float) -> torch.Tensor:
    """Paper-style differentiable minimum over the last dimension."""
    if temperature <= 0:
        raise ValueError("Smooth-min temperature must be positive")
    finite = torch.isfinite(values)
    has_finite = finite.any(dim=-1, keepdim=True)
    safe_values = torch.where(finite, values, torch.zeros_like(values))
    logits = torch.where(
        finite,
        -values / temperature,
        torch.full_like(values, float("-inf")),
    )
    logits = torch.where(has_finite, logits, torch.zeros_like(logits))
    weights = torch.softmax(logits, dim=-1)
    result = (weights * safe_values).sum(dim=-1)
    return torch.where(
        has_finite.squeeze(-1),
        result,
        torch.full_like(result, float("inf")),
    )


def _soft_drop_dtw_alignment_cost(
    match_costs: torch.Tensor,
    drop_costs: torch.Tensor,
    *,
    temperature: float = SEQUENCE_DROP_DTW_TEMPERATURE,
) -> torch.Tensor:
    """The paper's one-sided Drop-DTW recurrence.

    ``match_costs`` is shaped ``[..., action, window]`` and ``drop_costs`` is
    broadcast-compatible with ``[..., window]``. Video windows may be dropped;
    actions may not be dropped. The ``D+`` table is retained separately because
    its top transition lets adjacent actions match the same video window, as in
    the paper's exact recurrence.
    """
    if match_costs.ndim < 2:
        raise ValueError("Drop-DTW match costs need action and window dimensions")
    actions, windows = match_costs.shape[-2:]
    if actions <= 0 or windows <= 0:
        raise ValueError("Drop-DTW needs at least one action and one window")
    if drop_costs.shape[-1:] != (windows,):
        raise ValueError("Drop-DTW drop costs must match the window dimension")
    try:
        drop_costs = torch.broadcast_to(drop_costs, (*match_costs.shape[:-2], windows))
    except RuntimeError as error:
        raise ValueError("Drop-DTW drop costs do not broadcast to match costs") from error

    leading_shape = match_costs.shape[:-2]
    zero = match_costs.new_zeros(leading_shape)
    infinity = torch.full_like(zero, float("inf"))

    # D[0,j] drops every observed video window. D+[0,j>0] is unreachable.
    previous_best = [zero]
    for timestamp in range(windows):
        previous_best.append(previous_best[-1] + drop_costs[..., timestamp])
    previous_match = [zero] + [infinity] * windows

    for action in range(actions):
        current_best = [infinity]
        current_match = [infinity]
        for timestamp in range(windows):
            match = match_costs[..., action, timestamp] + _smooth_minimum(
                torch.stack(
                    (
                        previous_best[timestamp],
                        current_best[timestamp],
                        previous_match[timestamp + 1],
                    ),
                    dim=-1,
                ),
                temperature=temperature,
            )
            drop = drop_costs[..., timestamp] + current_best[timestamp]
            current_match.append(match)
            current_best.append(
                _smooth_minimum(
                    torch.stack((match, drop), dim=-1),
                    temperature=temperature,
                )
            )
        previous_best = current_best
        previous_match = current_match
    return previous_best[-1]


def _sequence_drop_dtw_loss(
    window_logits: torch.Tensor,
    target_indices: torch.Tensor,
    *,
    match_temperature: float = SEQUENCE_ALIGNMENT_TEMPERATURE,
    drop_percentile: float = SEQUENCE_DROP_PERCENTILE,
    drop_dtw_temperature: float = SEQUENCE_DROP_DTW_TEMPERATURE,
) -> torch.Tensor:
    """L_DTW from the paper, evaluated on each example's labeled action order."""
    if window_logits.ndim != 3 or window_logits.shape[-1] != 4:
        raise ValueError("Sequence Drop-DTW expects [batch, window, 4] logits")
    if target_indices.shape != (window_logits.shape[0],):
        raise ValueError("Sequence targets must contain one permutation index per example")
    if match_temperature <= 0:
        raise ValueError("Sequence match temperature must be positive")
    if not 0.0 <= drop_percentile <= 100.0:
        raise ValueError("Sequence drop percentile must be between 0 and 100")

    match_costs = -torch.log_softmax(window_logits / match_temperature, dim=-1)
    match_costs = match_costs.transpose(1, 2)
    permutations = torch.as_tensor(
        SEQUENCE_PERMUTATIONS,
        device=window_logits.device,
        dtype=torch.long,
    )
    gold_orders = permutations[target_indices]
    ordered_costs = match_costs.gather(
        1,
        gold_orders.unsqueeze(-1).expand(-1, -1, window_logits.shape[1]),
    )
    drop_cost = torch.quantile(
        match_costs.flatten(start_dim=1),
        drop_percentile / 100.0,
        dim=1,
    )
    drop_costs = drop_cost[:, None].expand(-1, window_logits.shape[1])
    return _soft_drop_dtw_alignment_cost(
        ordered_costs,
        drop_costs,
        temperature=drop_dtw_temperature,
    ).mean()


def _sequence_clustering_loss(
    video_features: torch.Tensor,
    action_features: torch.Tensor,
    *,
    temperature: float = SEQUENCE_CLUSTER_TEMPERATURE,
) -> torch.Tensor:
    """L_clust = ||I - X_hat Z^T||_2 from the Drop-DTW paper."""
    if video_features.ndim != 3 or action_features.ndim != 3:
        raise ValueError("Clustering expects video [B,T,H] and actions [B,K,H]")
    if (
        video_features.shape[0] != action_features.shape[0]
        or video_features.shape[-1] != action_features.shape[-1]
    ):
        raise ValueError("Clustering video and action dimensions must match")
    if temperature <= 0:
        raise ValueError("Sequence clustering temperature must be positive")

    video = torch.nn.functional.normalize(video_features, dim=-1)
    actions = torch.nn.functional.normalize(action_features, dim=-1)
    attention = torch.softmax(
        torch.einsum("bth,bkh->bkt", video, actions) / temperature,
        dim=-1,
    )
    pooled_video = torch.einsum("bkt,bth->bkh", attention, video)
    correspondence = torch.einsum("bkh,blh->bkl", pooled_video, actions)
    identity = torch.eye(
        action_features.shape[1],
        device=action_features.device,
        dtype=action_features.dtype,
    )
    return torch.linalg.matrix_norm(
        identity.unsqueeze(0) - correspondence,
        ord="fro",
        dim=(-2, -1),
    ).mean()


def _soft_drop_dtw_permutation_scores(
    window_logits: torch.Tensor,
    *,
    match_temperature: float = SEQUENCE_ALIGNMENT_TEMPERATURE,
    drop_percentile: float = SEQUENCE_DROP_PERCENTILE,
    drop_dtw_temperature: float = SEQUENCE_DROP_DTW_TEMPERATURE,
) -> torch.Tensor:
    """Score all 24 orders with differentiable one-sided Drop-DTW."""
    if window_logits.ndim != 3 or window_logits.shape[-1] != 4:
        raise ValueError("Sequence Drop-DTW expects [batch, window, 4] logits")
    if window_logits.shape[1] < 4:
        raise ValueError("Sequence Drop-DTW needs at least four temporal windows")
    if match_temperature <= 0:
        raise ValueError("Sequence match temperature must be positive")
    if not 0.0 <= drop_percentile <= 100.0:
        raise ValueError("Sequence drop percentile must be between 0 and 100")

    match_costs = -torch.log_softmax(window_logits / match_temperature, dim=-1)
    match_costs = match_costs.transpose(1, 2)
    drop_cost = torch.quantile(
        match_costs.flatten(start_dim=1),
        drop_percentile / 100.0,
        dim=1,
    )
    permutation_indices = torch.as_tensor(
        SEQUENCE_PERMUTATIONS,
        device=window_logits.device,
        dtype=torch.long,
    )
    permuted_costs = match_costs[:, permutation_indices, :]
    drop_costs = drop_cost[:, None, None].expand(
        -1,
        len(SEQUENCE_PERMUTATIONS),
        window_logits.shape[1],
    )
    alignment_costs = _soft_drop_dtw_alignment_cost(
        permuted_costs,
        drop_costs,
        temperature=drop_dtw_temperature,
    )
    return -alignment_costs


def _numpy_smooth_minimum(values: np.ndarray, *, temperature: float) -> float:
    if temperature <= 0:
        raise ValueError("Smooth-min temperature must be positive")
    finite = np.isfinite(values)
    if not finite.any():
        return float("inf")
    finite_values = values[finite]
    shifted = -(finite_values - finite_values.min()) / temperature
    weights = np.exp(shifted)
    weights /= weights.sum()
    return float(np.dot(weights, finite_values))


def _numpy_drop_dtw_alignment_cost(
    match_costs: np.ndarray,
    drop_costs: np.ndarray,
    *,
    temperature: float = SEQUENCE_DROP_DTW_TEMPERATURE,
) -> float:
    if match_costs.ndim != 2:
        raise ValueError("Drop-DTW match costs need [action, window]")
    actions, windows = match_costs.shape
    if actions <= 0 or windows <= 0:
        raise ValueError("Drop-DTW needs at least one action and one window")
    if drop_costs.shape != (windows,):
        raise ValueError("Drop-DTW drop costs must match the window dimension")

    previous_best = np.empty(windows + 1, dtype=np.float64)
    previous_best[0] = 0.0
    previous_best[1:] = np.cumsum(drop_costs, dtype=np.float64)
    previous_match = np.full(windows + 1, np.inf, dtype=np.float64)
    previous_match[0] = 0.0
    for action in range(actions):
        current_best = np.full(windows + 1, np.inf, dtype=np.float64)
        current_match = np.full(windows + 1, np.inf, dtype=np.float64)
        for timestamp in range(windows):
            match = float(match_costs[action, timestamp]) + _numpy_smooth_minimum(
                np.asarray(
                    (
                        previous_best[timestamp],
                        current_best[timestamp],
                        previous_match[timestamp + 1],
                    )
                ),
                temperature=temperature,
            )
            drop = float(drop_costs[timestamp]) + current_best[timestamp]
            current_match[timestamp + 1] = match
            current_best[timestamp + 1] = _numpy_smooth_minimum(
                np.asarray((match, drop)),
                temperature=temperature,
            )
        previous_best = current_best
        previous_match = current_match
    return float(previous_best[-1])


def _numpy_drop_dtw_permutation_scores(
    window_logits: np.ndarray,
    *,
    match_temperature: float = SEQUENCE_ALIGNMENT_TEMPERATURE,
    drop_percentile: float = SEQUENCE_DROP_PERCENTILE,
    drop_dtw_temperature: float = SEQUENCE_DROP_DTW_TEMPERATURE,
) -> np.ndarray:
    """NumPy inference equivalent of `_soft_drop_dtw_permutation_scores`."""
    if window_logits.ndim != 2 or window_logits.shape[1] != 4:
        raise ValueError("Sequence Drop-DTW expects [window, 4] logits")
    if window_logits.shape[0] < 4:
        raise ValueError("Sequence Drop-DTW needs at least four temporal windows")
    if match_temperature <= 0:
        raise ValueError("Sequence match temperature must be positive")
    if not 0.0 <= drop_percentile <= 100.0:
        raise ValueError("Sequence drop percentile must be between 0 and 100")

    scaled = window_logits.astype(np.float64) / match_temperature
    maximum = scaled.max(axis=1, keepdims=True)
    log_normalizer = maximum + np.log(np.exp(scaled - maximum).sum(axis=1, keepdims=True))
    match_costs = -(scaled - log_normalizer).T
    drop_cost = float(np.percentile(match_costs, drop_percentile))
    drop_costs = np.full(window_logits.shape[0], drop_cost, dtype=np.float64)
    scores = np.empty(len(SEQUENCE_PERMUTATIONS), dtype=np.float32)
    for index, permutation in enumerate(SEQUENCE_PERMUTATIONS):
        scores[index] = -_numpy_drop_dtw_alignment_cost(
            match_costs[np.asarray(permutation)],
            drop_costs,
            temperature=drop_dtw_temperature,
        )
    return scores


def sequence_pairwise_loss(
    window_scores: torch.Tensor,
    target_indices: torch.Tensor,
    *,
    temperature: float = SEQUENCE_PAIRWISE_TEMPERATURE,
    pairwise_temperature: float = SEQUENCE_PAIRWISE_TEMPERATURE,
) -> torch.Tensor:
    """Training-only order BCE from expected action times; the CTC blank is ignored.

    Times use native window indices (0..T-1), matching the existing pairwise utility.
    A positive right-minus-left logit means that left occurs before right.
    """
    if (window_scores.ndim != 3 or window_scores.shape[-1] != 5
            or window_scores.shape[0] == 0 or window_scores.shape[1] < 4):
        raise ValueError("Pairwise sequence loss expects nonempty [B,T,5], T >= 4")
    if (not np.isfinite(temperature) or temperature <= 0
            or not np.isfinite(pairwise_temperature) or pairwise_temperature <= 0):
        raise ValueError("Pairwise temperatures must be finite and positive")
    if (target_indices.shape != (window_scores.shape[0],) or target_indices.dtype != torch.long
            or ((target_indices < 0) | (target_indices >= len(SEQUENCE_PAIRWISE_TARGETS))).any()):
        raise ValueError("Pairwise targets must be int64 permutation indices [B] in 0..23")
    actions = window_scores[..., :4]
    if not torch.isfinite(actions).all():
        raise ValueError("Pairwise action logits must be finite")
    timestamps = torch.arange(actions.shape[1], device=actions.device, dtype=actions.dtype)
    expected_times = (torch.softmax(actions / temperature, dim=1)
                      * timestamps[None, :, None]).sum(dim=1)
    logits = torch.stack([
        (expected_times[:, right] - expected_times[:, left]) / pairwise_temperature
        for left, right in SEQUENCE_OPTION_PAIRS
    ], dim=1)
    targets = torch.as_tensor(SEQUENCE_PAIRWISE_TARGETS, device=actions.device,
                              dtype=actions.dtype)[target_indices.to(actions.device)]
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)


def _sequence_pairwise_accuracy(
    window_logits: torch.Tensor,
    target_indices: torch.Tensor,
) -> float:
    timestamps = torch.arange(
        window_logits.shape[1],
        device=window_logits.device,
        dtype=window_logits.dtype,
    )
    expected_times = (
        torch.softmax(window_logits / SEQUENCE_PAIRWISE_TEMPERATURE, dim=1)
        * timestamps[None, :, None]
    ).sum(dim=1)
    predicted = torch.stack(
        [
            expected_times[:, left] < expected_times[:, right]
            for left, right in SEQUENCE_OPTION_PAIRS
        ],
        dim=1,
    )
    targets = torch.as_tensor(
        SEQUENCE_PAIRWISE_TARGETS,
        device=window_logits.device,
        dtype=torch.bool,
    )[target_indices]
    return float((predicted == targets).float().mean().item())


def _initialize_sequence_from_single(
    model: SequenceMISTHead,
    initial_state: dict[str, torch.Tensor] | None,
) -> int:
    if initial_state is None:
        return 0
    target_state = model.state_dict()
    compatible = {
        name: value
        for name, value in initial_state.items()
        if name in target_state and target_state[name].shape == value.shape
    }
    target_state.update(compatible)
    model.load_state_dict(target_state, strict=True)
    return len(compatible)


def _initial_parameters(modalities: int, dimension: int, device: str) -> tuple[Any, ...]:
    import torch

    weight = torch.nn.Parameter(torch.ones((modalities, dimension), device=device))
    logit_scale = torch.nn.Parameter(torch.full((modalities,), float(np.log(10.0)), device=device))
    bias = torch.nn.Parameter(torch.zeros(modalities, device=device))
    gate_logits = torch.nn.Parameter(torch.zeros(modalities, device=device))
    temporal_scale = torch.nn.Parameter(
        torch.full((modalities,), float(np.log(10.0)), device=device)
    )
    return weight, logit_scale, bias, gate_logits, temporal_scale


def _capture_state(parameters: tuple[Any, ...]) -> dict[str, Any]:
    weight, logit_scale, bias, gate_logits, temporal_scale = parameters
    return {
        "weight": weight.detach().cpu().clone(),
        "logit_scale": logit_scale.detach().cpu().clone(),
        "bias": bias.detach().cpu().clone(),
        "gate_logits": gate_logits.detach().cpu().clone(),
        "temporal_scale": temporal_scale.detach().cpu().clone(),
    }


def _capture_module_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def _state_weights(state: dict[str, Any]) -> list[float]:
    import torch

    return torch.softmax(state["gate_logits"].float(), dim=0).tolist()


def _fit_classification_category(
    features: FeatureSet,
    category: str,
    validation: np.ndarray,
    *,
    epochs: int,
    hyperparameters: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if category not in SINGLE_CHOICE_CATEGORIES:
        raise ValueError(f"Candidate MIST does not train category {category!r}")
    selected = features.categories == category
    video = normalize_features(_selected_video_windows(features, selected, category))
    text = normalize_features(features.text[selected])
    modality_mask = features.modality_mask[selected]
    option_mask = features.option_mask[selected]
    targets = features.targets[selected]
    val = validation[selected]
    if not val.any() or val.all():
        raise ValueError(f"Category {category} needs both train and validation subjects")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    video_t = torch.from_numpy(video).float().to(device)
    text_t = torch.from_numpy(text).float().to(device)
    modality_mask_t = torch.from_numpy(modality_mask).bool().to(device)
    option_mask_t = torch.from_numpy(option_mask).bool().to(device)
    targets_t = torch.from_numpy(targets).float().to(device)
    train_t = torch.from_numpy(~val).bool().to(device)
    val_t = torch.from_numpy(val).bool().to(device)
    train_indices = torch.where(train_t)[0]
    target_index = targets_t.argmax(dim=1)

    model = CandidateMISTHead(
        video.shape[-1],
        video.shape[1],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hyperparameters["classification_learning_rate"],
        weight_decay=hyperparameters["weight_decay"],
    )

    best_accuracy = -1.0
    best_threshold = 0.5
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    epochs_trained = 0
    for epoch in range(epochs):
        epochs_trained = epoch + 1
        model.train()
        shuffled = train_indices[torch.randperm(train_indices.numel(), device=device)]
        for start in range(0, shuffled.numel(), HEAD_TRAINING_BATCH_SIZE):
            batch = shuffled[start : start + HEAD_TRAINING_BATCH_SIZE]
            logits = model(video_t[batch], text_t[batch], modality_mask_t[batch])
            loss = torch.nn.functional.cross_entropy(
                logits.masked_fill(~option_mask_t[batch], float("-inf")),
                target_index[batch],
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_logits = model(video_t[val_t], text_t[val_t], modality_mask_t[val_t])
            accuracy = _validation_accuracy(
                validation_logits,
                option_mask_t[val_t],
                targets_t[val_t],
                category,
            )
            threshold = 0.5
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
            best_state = {
                "state_dict": _capture_module_state(model),
                "architecture": dict(model.config),
            }
            best_epoch = epoch + 1

    assert best_state is not None
    best_state["threshold"] = float(best_threshold)
    best_state["decoder"] = "candidate_mist"
    best_state["temporal_pooling"] = "iterative_candidate_attention"
    return best_state, {
        "rows": int(selected.sum()),
        "validation_rows": int(val.sum()),
        "validation_exact_accuracy": best_accuracy,
        "threshold": float(best_threshold),
        "decoder": "candidate_mist",
        "temporal_pooling": "iterative_candidate_attention",
        "architecture": dict(model.config),
        "normalization": "input_l2_then_layer_norm_with_pre_norm_residual_blocks",
        "modality_selection": "candidate_conditioned_per_iteration",
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
    }


def _fit_multi_category(
    features: FeatureSet,
    validation: np.ndarray,
    *,
    epochs: int,
    hyperparameters: dict[str, float],
    initial_state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    selected = features.categories == "multi"
    video = normalize_features(_selected_video_windows(features, selected, "multi"))
    text = normalize_features(features.text[selected])
    modality_mask = features.modality_mask[selected]
    if not features.option_mask[selected].all():
        raise ValueError("Multi training requires options A-D")
    target_indices = _multi_target_indices(features.answers[selected])
    val = validation[selected]
    if not val.any() or val.all():
        raise ValueError("Category multi needs both train and validation subjects")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    video_t = torch.from_numpy(video).float().to(device)
    text_t = torch.from_numpy(text).float().to(device)
    modality_mask_t = torch.from_numpy(modality_mask).bool().to(device)
    target_indices_t = torch.from_numpy(target_indices).long().to(device)
    train_t = torch.from_numpy(~val).bool().to(device)
    val_t = torch.from_numpy(val).bool().to(device)
    train_indices = torch.where(train_t)[0]

    model = MultiSetMISTHead(video.shape[-1], video.shape[1]).to(device)
    initialization = "random"
    if initial_state is not None:
        incompatible = model.load_state_dict(initial_state, strict=False)
        allowed_prefixes = ("evidence_norm.", "cardinality_phi.", "cardinality_rho.")
        if incompatible.unexpected_keys or any(
            not key.startswith(allowed_prefixes) for key in incompatible.missing_keys
        ):
            raise ValueError("Single-choice MIST state is incompatible with the multi head")
        initialization = "single_candidate_mist"
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hyperparameters["multi_learning_rate"],
        weight_decay=hyperparameters["weight_decay"],
    )

    best_accuracy = -1.0
    best_cardinality_accuracy = -1.0
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    epochs_trained = 0
    for epoch in range(epochs):
        epochs_trained = epoch + 1
        model.train()
        shuffled = train_indices[torch.randperm(train_indices.numel(), device=device)]
        for start in range(0, shuffled.numel(), HEAD_TRAINING_BATCH_SIZE):
            batch = shuffled[start : start + HEAD_TRAINING_BATCH_SIZE]
            option_logits, cardinality_logits = model(
                video_t[batch],
                text_t[batch],
                modality_mask_t[batch],
            )
            set_log_probs = _multi_set_log_probabilities(option_logits, cardinality_logits)
            loss = torch.nn.functional.nll_loss(
                set_log_probs,
                target_indices_t[batch],
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_option_logits, validation_cardinality_logits = model(
                video_t[val_t],
                text_t[val_t],
                modality_mask_t[val_t],
            )
            validation_set_log_probs = _multi_set_log_probabilities(
                validation_option_logits,
                validation_cardinality_logits,
            )
            predictions = validation_set_log_probs.argmax(dim=1)
            expected = target_indices_t[val_t]
            accuracy = float((predictions == expected).float().mean().item())
            expected_cardinality = torch.as_tensor(
                MULTI_SUBSET_SIZES[target_indices[val]],
                device=device,
            )
            cardinality_accuracy = float(
                (validation_cardinality_logits.argmax(dim=1) + 1 == expected_cardinality)
                .float()
                .mean()
                .item()
            )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_cardinality_accuracy = cardinality_accuracy
            best_state = {
                "state_dict": _capture_module_state(model),
                "architecture": dict(model.config),
            }
            best_epoch = epoch + 1

    assert best_state is not None
    best_state["decoder"] = "candidate_mist_cardinality_set"
    best_state["decoding_strategy"] = "joint_map"
    best_state["temporal_pooling"] = "iterative_candidate_attention"
    return best_state, {
        "rows": int(selected.sum()),
        "validation_rows": int(val.sum()),
        "validation_exact_accuracy": best_accuracy,
        "validation_cardinality_accuracy": best_cardinality_accuracy,
        "decoder": "candidate_mist_cardinality_set",
        "decoding_strategy": "joint_map",
        "classes": len(MULTI_COMBINATIONS),
        "cardinalities": 4,
        "cardinality_head": "deep_sets_mean_max_with_option_logit",
        "loss": "normalized_set_negative_log_likelihood",
        "initialization": initialization,
        "temporal_pooling": "iterative_candidate_attention",
        "architecture": dict(model.config),
        "normalization": "input_l2_then_layer_norm_with_pre_norm_residual_blocks",
        "modality_selection": "candidate_conditioned_per_iteration",
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
    }


def _fit_sequence_category(
    features: FeatureSet,
    validation: np.ndarray,
    *,
    epochs: int,
    hyperparameters: dict[str, float],
    initial_state: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    selected = features.categories == "sequence"
    video = normalize_features(_selected_video_windows(features, selected, "sequence"))
    text = normalize_features(features.text[selected])
    modality_mask = features.modality_mask[selected]
    option_mask = features.option_mask[selected]
    if not option_mask.all():
        raise ValueError("Sequence permutation training requires all four options")
    target_indices = _sequence_target_indices(features.answers[selected])
    val = validation[selected]
    if not val.any() or val.all():
        raise ValueError("Category sequence needs both train and validation subjects")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    video_t = torch.from_numpy(video).float().to(device)
    text_t = torch.from_numpy(text).float().to(device)
    modality_mask_t = torch.from_numpy(modality_mask).bool().to(device)
    target_indices_t = torch.from_numpy(target_indices).long().to(device)
    train_t = torch.from_numpy(~val).bool().to(device)
    val_t = torch.from_numpy(val).bool().to(device)

    train_indices = torch.where(train_t)[0]

    model = SequenceMISTHead(video.shape[-1], video.shape[1]).to(device)
    initialized_parameters = _initialize_sequence_from_single(model, initial_state)
    initialization = "single_candidate_mist" if initialized_parameters else "random"
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hyperparameters["sequence_learning_rate"],
        weight_decay=hyperparameters["weight_decay"],
    )

    best_accuracy = -1.0
    best_pairwise_accuracy = -1.0
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    epochs_trained = 0
    for epoch in range(epochs):
        epochs_trained = epoch + 1
        model.train()
        shuffled = train_indices[torch.randperm(train_indices.numel(), device=device)]
        for start in range(0, shuffled.numel(), HEAD_TRAINING_BATCH_SIZE):
            batch = shuffled[start : start + HEAD_TRAINING_BATCH_SIZE]
            window_scores, diagnostics = model(
                video_t[batch],
                text_t[batch],
                modality_mask_t[batch],
                return_diagnostics=True,
            )
            dtw_loss = _sequence_drop_dtw_loss(
                window_scores,
                target_indices_t[batch],
                match_temperature=hyperparameters["sequence_match_temperature"],
                drop_percentile=hyperparameters["sequence_drop_percentile"],
                drop_dtw_temperature=hyperparameters["sequence_drop_dtw_temperature"],
            )
            clustering_loss = _sequence_clustering_loss(
                diagnostics["cluster_video"],
                diagnostics["cluster_text"],
                temperature=hyperparameters["sequence_cluster_temperature"],
            )
            loss = dtw_loss + clustering_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_window_scores = model(
                video_t[val_t],
                text_t[val_t],
                modality_mask_t[val_t],
            )
            validation_scores = _soft_drop_dtw_permutation_scores(
                validation_window_scores,
                match_temperature=hyperparameters["sequence_match_temperature"],
                drop_percentile=hyperparameters["sequence_drop_percentile"],
                drop_dtw_temperature=hyperparameters["sequence_drop_dtw_temperature"],
            )
            accuracy = float(
                (validation_scores.argmax(dim=1) == target_indices_t[val_t]).float().mean().item()
            )
            pairwise_accuracy = _sequence_pairwise_accuracy(
                validation_window_scores,
                target_indices_t[val_t],
            )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_pairwise_accuracy = pairwise_accuracy
            best_state = {
                "state_dict": _capture_module_state(model),
                "architecture": dict(model.config),
            }
            best_epoch = epoch + 1

    assert best_state is not None
    best_state["decoder"] = "sequence_mist_drop_dtw"
    best_state["match_temperature"] = hyperparameters["sequence_match_temperature"]
    best_state["drop_percentile"] = hyperparameters["sequence_drop_percentile"]
    best_state["drop_dtw_temperature"] = hyperparameters["sequence_drop_dtw_temperature"]
    best_state["cluster_temperature"] = hyperparameters["sequence_cluster_temperature"]
    return best_state, {
        "rows": int(selected.sum()),
        "validation_rows": int(val.sum()),
        "validation_exact_accuracy": best_accuracy,
        "validation_pairwise_accuracy": best_pairwise_accuracy,
        "decoder": "sequence_mist_drop_dtw",
        "classes": len(SEQUENCE_PERMUTATIONS),
        "temporal_windows": int(video.shape[2]),
        "architecture": dict(model.config),
        "alignment": "differentiable_one_sided_drop_dtw",
        "match_temperature": hyperparameters["sequence_match_temperature"],
        "drop_percentile": hyperparameters["sequence_drop_percentile"],
        "drop_dtw_temperature": hyperparameters["sequence_drop_dtw_temperature"],
        "cluster_temperature": hyperparameters["sequence_cluster_temperature"],
        "action_drops": "forbidden",
        "video_window_drops": "interspersed",
        "training_objective": "L_dtw + L_clust",
        "score_loss": "gold_order_drop_dtw_alignment_cost",
        "clustering_loss": "identity_visual_text_correspondence",
        "initialization": initialization,
        "initialized_parameter_tensors": initialized_parameters,
        "modality_selection": "candidate_and_timestamp_conditioned",
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
    }


def _sample_uniform_hyperparameters(
    *,
    points: int,
    seed: int,
) -> list[dict[str, float]]:
    """Sample reproducible points uniformly and independently within every range."""
    if points <= 0:
        raise ValueError("Hyperparameter search points must be positive")
    generator = np.random.default_rng(seed)
    return [
        {
            name: float(generator.uniform(lower, upper))
            for name, (lower, upper) in HYPERPARAMETER_RANGES.items()
        }
        for _ in range(points)
    ]


def _shared_validation_report(
    model: SharedCategoryMISTHead,
    features: FeatureSet,
    validation: np.ndarray,
    video: torch.Tensor,
    text: torch.Tensor,
    modality_mask: torch.Tensor,
    option_mask: torch.Tensor,
    targets: torch.Tensor,
    hyperparameters: dict[str, float],
    batch_size: int = HEAD_TRAINING_BATCH_SIZE,
    vjepa_video: torch.Tensor | None = None,
    iv2_video_16: torch.Tensor | None = None,
    iv2_video_8: torch.Tensor | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate all tasks at one common shared-backbone checkpoint."""
    report: dict[str, dict[str, Any]] = {}
    model.eval()
    with torch.no_grad():
        for category in TRAINABLE_CATEGORIES:
            selected_np = (features.categories == category) & validation
            if not selected_np.any():
                continue
            selected = torch.from_numpy(selected_np).to(video.device)
            indices = torch.where(selected)[0]
            category_video = video[indices]
            category_text = text[indices]
            category_modalities = modality_mask[indices]
            category_vjepa = vjepa_video[indices] if vjepa_video is not None else None
            category_iv2_16 = iv2_video_16[indices] if iv2_video_16 is not None else None
            category_iv2_8 = iv2_video_8[indices] if iv2_video_8 is not None else None
            if category == "multi":
                category_multi_text = _normalized_feature_tensor(
                    features.multi_text[selected_np], device=video.device,
                )
                if category_vjepa is not None:
                    set_scores, option_logits, cardinality_logits, _ = _batched_forward(
                        lambda v, t, m, vj, r16, r8, mt: model.forward_multi_distribution(
                            v, t, m, vjepa_video=vj, multi_text=mt,
                            iv2_video_16=r16, iv2_video_8=r8,
                        ),
                        batch_size,
                        category_video,
                        category_text,
                        category_modalities,
                        category_vjepa,
                        category_iv2_16,
                        category_iv2_8,
                        category_multi_text,
                    )
                else:
                    set_scores, option_logits, cardinality_logits, _ = _batched_forward(
                        lambda v, t, m, mt: model.forward_multi_distribution(v, t, m, multi_text=mt),
                        batch_size, category_video, category_text, category_modalities, category_multi_text,
                    )
                expected_np = _multi_target_indices(features.answers[selected_np])
                expected = torch.from_numpy(expected_np).long().to(video.device)
                exact = float((set_scores.argmax(dim=1) == expected).float().mean().item())
                multi_metrics = set_metrics(set_scores.argmax(1).cpu().numpy(), expected_np)
                cardinality_accuracy = multi_metrics["cardinality_accuracy"]
                report[category] = {
                    "rows": int((features.categories == category).sum()),
                    "validation_rows": int(selected_np.sum()),
                    "validation_exact_accuracy": exact,
                    "validation_cardinality_accuracy": cardinality_accuracy,
                    "decoder": model.config.get("multi_probability_fusion", "none"),
                    "loss": "normalized_set_negative_log_likelihood",
                    "classes": len(MULTI_COMBINATIONS),
                    "cardinalities": 4,
                    "cardinality_head": "mean_max_sorted_scores_64",
                    "multi_metrics": multi_metrics,
                }
                if model.multi_calibration is not None:
                    report[category]["calibration"] = deepcopy(model.multi_calibration)
            elif category == "sequence":
                if category_vjepa is not None:
                    window_scores = _batched_forward(
                        lambda v, t, m, vj, r16, r8: model.forward_sequence(
                            v, t, m, vjepa_video=vj,
                            iv2_video_16=r16, iv2_video_8=r8,
                        ),
                        batch_size,
                        category_video,
                        category_text,
                        category_modalities,
                        category_vjepa,
                        category_iv2_16,
                        category_iv2_8,
                    )
                else:
                    window_scores = _batched_forward(model.forward_sequence, batch_size,
                        category_video, category_text, category_modalities
                    )
                expected = torch.from_numpy(
                    _sequence_target_indices(features.answers[selected_np])
                ).long().to(video.device)
                if model.sequence_decoder == "ctc":
                    scores = sequence_ctc_permutation_scores(window_scores)
                    pairwise = torch.as_tensor(SEQUENCE_PAIRWISE_TARGETS, device=video.device)
                    report[category] = {
                        "rows": int((features.categories == category).sum()),
                        "validation_rows": int(selected_np.sum()),
                        "validation_exact_accuracy": float(
                            (scores.argmax(1) == expected).float().mean()
                        ),
                        "validation_pairwise_accuracy": float(
                            (pairwise[scores.argmax(1)] == pairwise[expected]).float().mean()
                        ),
                        "decoder": "shared_query_decoder_ctc",
                        "training_objective": "gold_order_ctc_negative_log_likelihood",
                        "alignment": "ctc_sum_over_paths",
                        "temporal_windows": int(category_video.shape[2]),
                        "classes": 5, "blank_index": 4, "valid_orders": 24,
                        "action_drops": "forbidden",
                    }
                    continue
                permutation_scores = _soft_drop_dtw_permutation_scores(
                    window_scores,
                    match_temperature=hyperparameters["sequence_match_temperature"],
                    drop_percentile=hyperparameters["sequence_drop_percentile"],
                    drop_dtw_temperature=hyperparameters[
                        "sequence_drop_dtw_temperature"
                    ],
                )
                exact = float(
                    (permutation_scores.argmax(dim=1) == expected).float().mean().item()
                )
                report[category] = {
                    "rows": int((features.categories == category).sum()),
                    "validation_rows": int(selected_np.sum()),
                    "validation_exact_accuracy": exact,
                    "validation_pairwise_accuracy": _sequence_pairwise_accuracy(
                        window_scores, expected
                    ),
                    "decoder": "shared_query_decoder_drop_dtw",
                    "training_objective": "L_dtw + L_clust",
                    "score_loss": "gold_order_drop_dtw_alignment_cost",
                    "clustering_loss": "identity_visual_text_correspondence",
                    "temporal_windows": int(category_video.shape[2]),
                    "alignment": "differentiable_one_sided_drop_dtw",
                    "match_temperature": hyperparameters["sequence_match_temperature"],
                    "drop_percentile": hyperparameters["sequence_drop_percentile"],
                    "drop_dtw_temperature": hyperparameters[
                        "sequence_drop_dtw_temperature"
                    ],
                    "cluster_temperature": hyperparameters[
                        "sequence_cluster_temperature"
                    ],
                    "action_drops": "forbidden",
                    "video_window_drops": "interspersed",
                }
            else:
                if category_vjepa is not None:
                    logits = _batched_forward(
                        lambda v, t, m, vj, r16, r8: model.forward_classification(
                            category, v, t, m, vjepa_video=vj,
                            iv2_video_16=r16, iv2_video_8=r8,
                        ),
                        batch_size,
                        category_video,
                        category_text,
                        category_modalities,
                        category_vjepa,
                        category_iv2_16,
                        category_iv2_8,
                    )
                else:
                    logits = _batched_forward(
                        lambda *items: model.forward_classification(category, *items), batch_size,
                        category_video, category_text, category_modalities
                    )
                exact = _validation_accuracy(
                    logits,
                    option_mask[indices],
                    targets[indices],
                    category,
                )
                report[category] = {
                    "rows": int((features.categories == category).sum()),
                    "validation_rows": int(selected_np.sum()),
                    "validation_exact_accuracy": exact,
                    "threshold": 0.5,
                    "decoder": "shared_query_decoder",
                    "loss": "masked_cross_entropy",
                }
    return report


def _batched_forward(method: Callable, batch_size: int, *inputs: torch.Tensor):
    """Bound evaluation activations just as training batches are bounded."""
    pieces = [method(*(value[start:start + batch_size] for value in inputs))
              for start in range(0, inputs[0].shape[0], batch_size)]
    if isinstance(pieces[0], tuple):
        return tuple(torch.cat([piece[index] for piece in pieces])
                     for index in range(len(pieces[0])))
    return torch.cat(pieces)


def _normalized_feature_tensor(values: np.ndarray, *, device: str,
                               imu_encoder: str = "handcrafted") -> torch.Tensor:
    """Copy features once, then L2-normalize them without a full-size temporary."""
    tensor = torch.from_numpy(values).to(device=device, dtype=torch.float32, copy=True)
    norms = torch.linalg.vector_norm(tensor, dim=-1, keepdim=True).clamp_min_(1e-12)
    if imu_encoder in PACKED_IMU_ENCODERS:
        # Preserve native per-device embeddings and absolute coverage/gap fields.
        norms[:, 4] = 1.0
    tensor.div_(norms)
    return tensor


def _modality_dropout(
    modality_mask: torch.Tensor,
    probability: float = MODALITY_DROPOUT_PROBABILITY,
) -> torch.Tensor:
    """Randomly hide streams while always retaining one available modality."""
    if not 0.0 <= probability < 1.0:
        raise ValueError("Modality dropout probability must be in [0, 1)")
    if modality_mask.ndim != 2 or not modality_mask.any(dim=1).all():
        raise ValueError("Every row needs at least one modality before dropout")
    if probability == 0.0:
        return modality_mask
    retained = modality_mask & (
        torch.rand(modality_mask.shape, device=modality_mask.device) >= probability
    )
    empty = ~retained.any(dim=1)
    if empty.any():
        fallback_scores = torch.rand(
            modality_mask.shape, device=modality_mask.device
        ).masked_fill(~modality_mask, -1.0)
        fallback = fallback_scores.argmax(dim=1)
        retained[empty, fallback[empty]] = True
    return retained


def _fit_shared_categories(
    features: FeatureSet,
    validation: np.ndarray,
    *,
    epochs: int,
    hyperparameters: dict[str, float],
    batch_size: int = HEAD_TRAINING_BATCH_SIZE,
    resume_state: dict | None = None,
    initial_state_dict: dict | None = None,
    epoch_callback: Callable | None = None,
    rdrop_weight: float | None = None,
    action_change: ActionChangeTargets | None = None,
    action_change_weight: float = 0.0,
    action_change_target: str = "text",
    sequence_decoder: str = "drop_dtw",
    training_statistics: bool = False,
    train_on_all_data: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Jointly train every category through the same visual/sensor/query backbone.

    R-Drop is opt-in for multi/emotion only. None preserves the original one-pass
    objective; zero runs a matched two-pass control without consistency loss.
    Action-change regression uses a separate training-only scorer. Passing its
    cache with weight zero runs the matched CE control. It is not mixed with R-Drop.
    """
    pairwise_weight = hyperparameters.get(
        "sequence_pairwise_loss_weight",
        DEFAULT_SEQUENCE_PAIRWISE_LOSS_WEIGHT if sequence_decoder == "ctc" else 0.0,
    )
    if not np.isfinite(pairwise_weight) or pairwise_weight < 0:
        raise ValueError("Sequence pairwise loss weight must be finite and nonnegative")
    if sequence_decoder != "ctc" and pairwise_weight != 0:
        raise ValueError("The pairwise auxiliary experiment requires CTC")
    if resume_state is not None:
        if resume_state["architecture"].get("architecture_version") != HEAD_FORMAT_VERSION:
            raise ValueError("Cannot resume an old checkpoint; Format-32 architecture is required")
        if resume_state.get("sequence_pairwise_loss_weight") != pairwise_weight:
            raise ValueError("Cannot resume with a different sequence pairwise loss weight")
    if (resume_state is not None
            and resume_state["architecture"].get("sequence_decoder", "drop_dtw")
            != sequence_decoder):
        raise ValueError("Cannot resume with a different sequence decoder")
    if rdrop_weight is not None and (not np.isfinite(rdrop_weight) or rdrop_weight < 0):
        raise ValueError("R-Drop weight must be finite and nonnegative")
    if resume_state is not None and resume_state.get("rdrop_weight") != rdrop_weight:
        raise ValueError("Cannot resume with different R-Drop training settings")
    if not np.isfinite(action_change_weight) or action_change_weight < 0:
        raise ValueError("Action-change weight must be finite and nonnegative")
    if action_change_target not in ("text", "fixed"):
        raise ValueError("Action-change target must be text or fixed")
    action_change_config = None
    if action_change is None:
        if action_change_weight != 0 or action_change_target != "text":
            raise ValueError("Action-change training requires a target cache")
    else:
        if rdrop_weight is not None:
            raise ValueError("Run action-change and R-Drop experiments separately")
        eligible_np, delta_np, contract = action_change.aligned(features, validation)
        if action_change_target == "fixed":
            delta_np = eligible_np.astype(np.float32)
        action_change_config = {
            **contract, "weight": float(action_change_weight), "target": action_change_target,
            "method": "no_antonym_action_change", "training_only": True,
            "reduction": "valid_choice_mean_then_full_emotion_batch_mean",
        }
    if resume_state is not None and resume_state.get("action_change") != action_change_config:
        raise ValueError("Cannot resume with different action-change settings or targets")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    video = _normalized_feature_tensor(
        features.video, device=device, imu_encoder=features.imu_encoder
    )
    text = _normalized_feature_tensor(features.text, device=device)
    modality_mask = torch.from_numpy(features.modality_mask).bool().to(device)

    vjepa_video = None
    if hasattr(features, "vjepa_video") and features.vjepa_video is not None:
        vjepa_video = _normalized_feature_tensor(features.vjepa_video, device=device)
    if features.iv2_video_16 is None or features.iv2_video_8 is None:
        raise ValueError(
            "Format-32 training requires 64-, 16-, and 8-window InternVideo2 features"
        )
    if features.text_prompt_version != "caption_ensemble_v2":
        raise ValueError("Format-32 training requires caption_ensemble_v2 query embeddings")
    if features.multi_query_prompt_version != "caption_ensemble_v2":
        raise ValueError("Format-32 training requires caption-v2 Multi Combination queries")
    iv2_video_16 = _normalized_feature_tensor(features.iv2_video_16, device=device)
    iv2_video_8 = _normalized_feature_tensor(features.iv2_video_8, device=device)

    option_mask = torch.from_numpy(features.option_mask).bool().to(device)
    targets = torch.from_numpy(features.targets).float().to(device)
    sensor_modalities = sum(
        modality in STAGE2_SENSOR_MODALITIES for modality in features.modalities
    )
    model = SharedCategoryMISTHead(
        video.shape[-1],
        video.shape[1],
        sensor_modalities=sensor_modalities,
        imu_encoder=features.imu_encoder,
        skeleton_encoder=features.skeleton_encoder,
        sequence_decoder=sequence_decoder,
        dropout=hyperparameters.get("dropout", MIST_DROPOUT),
        emotion_memory_adapter=hyperparameters.get("emotion_memory_adapter", "temporal"),
    ).to(device)
    multi_text = _normalized_feature_tensor(features.multi_text, device=device)
    selected_multi = features.multi_text[features.categories == "multi"]
    if (not np.isfinite(selected_multi).all()
            or np.any(np.linalg.norm(selected_multi, axis=-1) == 0)):
        raise ValueError("Rebuild Multi Combination text features before training this branch")
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict, strict=True)

    change_scorer = None
    if action_change is not None:
        # Preserve the default model's RNG stream, including the weight-zero control.
        # Construct on CPU: no CUDA RNG is consumed before moving to the device.
        with torch.random.fork_rng(devices=[]):
            change_scorer = nn.Linear(model.config["hidden_dimension"], 1).to(device)
        change_eligible = torch.as_tensor(eligible_np, device=device)
        change_delta = torch.as_tensor(delta_np, device=device)
    clipping_parameters = list(model.parameters())
    classification_parameters = list(model.classification_scorers.parameters())
    if change_scorer is not None:
        classification_parameters.extend(change_scorer.parameters())
        clipping_parameters.extend(change_scorer.parameters())
    multi_parameters = (
        list(model.multi_option_scorer.parameters())
        + list(model.multi_cardinality_rho.parameters())
    )
    sequence_parameters = (
        list(model.sequence_memory_norm.parameters())
        + list(model.sequence_alignment_query.parameters())
        + list(model.sequence_alignment_key.parameters())
        + list(model.sequence_temporal_encoder.parameters())
    )
    if sequence_decoder == "ctc":
        sequence_parameters.extend(model.sequence_blank_scorer.parameters())
    output_ids = {
        id(parameter)
        for parameter in classification_parameters + multi_parameters + sequence_parameters
    }
    shared_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in output_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": shared_parameters,
                "lr": hyperparameters["classification_learning_rate"],
            },
            {
                "params": classification_parameters,
                "lr": hyperparameters["classification_learning_rate"],
            },
            {"params": multi_parameters, "lr": hyperparameters["multi_learning_rate"]},
            {"params": sequence_parameters, "lr": hyperparameters["sequence_learning_rate"]},
        ],
        weight_decay=hyperparameters["weight_decay"],
    )

    training_indices: dict[str, torch.Tensor] = {}
    for category in TRAINABLE_CATEGORIES:
        category_rows = features.categories == category
        if not category_rows.any():
            continue
        category_validation = validation[category_rows]
        if train_on_all_data and validation.any():
            raise ValueError("All-data training requires an empty validation partition")
        if not train_on_all_data and (not category_validation.any() or category_validation.all()):
            raise ValueError(f"Category {category} needs both train and validation subjects")
        train_rows = category_rows & ~validation
        training_indices[category] = torch.from_numpy(np.flatnonzero(train_rows)).long().to(device)

    best_score = (-1.0, -1.0)
    best_state: dict[str, torch.Tensor] | None = None
    best_report: dict[str, dict[str, Any]] | None = None
    best_epoch = 0
    epochs_trained = 0
    best_change_state = None
    if resume_state is not None:
        model.load_state_dict(resume_state["model_state"], strict=True)
        if change_scorer is not None:
            change_scorer.load_state_dict(resume_state["action_change_state"], strict=True)
            best_change_state = resume_state["best_action_change_state"]
        optimizer.load_state_dict(resume_state["optimizer_state"])
        epochs_trained = int(resume_state["epochs_trained"])
        best_score = tuple(resume_state["best_score"])
        best_state = resume_state["best_state"]
        best_report = resume_state["best_report"]
        best_epoch = int(resume_state["best_epoch"])
        torch.set_rng_state(resume_state["rng_state"].cpu())
        if device == "cuda" and resume_state["cuda_rng_states"]:
            torch.cuda.set_rng_state_all([state.cpu() for state in resume_state["cuda_rng_states"]])
    elif initial_state_dict is not None:
        best_report = _shared_validation_report(
            model, features, validation, video, text, modality_mask, option_mask,
            targets, hyperparameters, batch_size=batch_size, vjepa_video=vjepa_video,
            iv2_video_16=iv2_video_16, iv2_video_8=iv2_video_8,
        )
        best_score = _aggregate_validation_accuracy(best_report)
        best_state = _capture_module_state(model)
        if change_scorer is not None:
            best_change_state = _capture_module_state(change_scorer)
    for epoch in range(epochs_trained, epochs):
        epoch_started = time.monotonic()
        training_totals = {}
        if training_statistics and device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        epochs_trained = epoch + 1
        model.train()
        emotion_totals = {"rows": 0, "eligible_rows": 0, "ce_sum": 0.0, "aux_sum": 0.0}
        # Rotate the category order so no task is always the first or last update.
        category_order = list(training_indices)
        rotation = epoch % len(category_order)
        category_order = category_order[rotation:] + category_order[:rotation]
        for category in category_order:
            category_started = time.monotonic()
            totals = {"rows": 0, "batches": 0, "loss_sum": 0.0,
                      "gradient_norm_sum": 0.0, "clipped_batches": 0}
            indices = training_indices[category]
            shuffled = indices[torch.randperm(indices.numel(), device=device)]
            for start in range(0, shuffled.numel(), batch_size):
                batch = shuffled[start : start + batch_size]
                training_modality_mask = _modality_dropout(
                    modality_mask[batch],
                    probability=hyperparameters.get(
                        "modality_dropout", MODALITY_DROPOUT_PROBABILITY
                    ),
                )
                batch_vjepa = vjepa_video[batch] if vjepa_video is not None else None
                batch_iv2_16 = iv2_video_16[batch]
                batch_iv2_8 = iv2_video_8[batch]
                if category == "multi":
                    set_log_probs, _, _, _ = model.forward_multi_distribution(
                        video[batch],
                        text[batch],
                        training_modality_mask,
                        vjepa_video=batch_vjepa,
                        iv2_video_16=batch_iv2_16,
                        iv2_video_8=batch_iv2_8,
                        multi_text=multi_text[batch],
                    )
                    expected = torch.from_numpy(
                        _multi_target_indices(features.answers[batch.cpu().numpy()])
                    ).long().to(device)
                    loss = torch.nn.functional.nll_loss(
                        set_log_probs,
                        expected,
                    )
                    if rdrop_weight is not None:
                        second_log_probs, _, _, _ = model.forward_multi_distribution(
                            video[batch],
                            text[batch],
                            training_modality_mask,
                            vjepa_video=batch_vjepa,
                            iv2_video_16=batch_iv2_16,
                            iv2_video_8=batch_iv2_8,
                            multi_text=multi_text[batch],
                        )
                        loss = rdrop_loss(
                            set_log_probs,
                            second_log_probs,
                            expected,
                            weight=rdrop_weight,
                        )
                elif category == "sequence":
                    expected = torch.from_numpy(
                        _sequence_target_indices(features.answers[batch.cpu().numpy()])
                    ).long().to(device)
                    window_scores, diagnostics = model.forward_sequence(
                        video[batch],
                        text[batch],
                        training_modality_mask,
                        vjepa_video=batch_vjepa,
                        iv2_video_16=batch_iv2_16,
                        iv2_video_8=batch_iv2_8,
                        return_diagnostics=True,
                    )
                    if sequence_decoder == "ctc":
                        ctc_loss = sequence_ctc_loss(window_scores, expected)
                        pairwise_loss = sequence_pairwise_loss(window_scores, expected)
                        loss = ctc_loss + pairwise_weight * pairwise_loss
                        if training_statistics:
                            for key, component in (("ctc_loss_sum", ctc_loss),
                                                   ("pairwise_loss_sum", pairwise_loss)):
                                totals[key] = (
                                    totals.get(key, 0.0) + float(component.detach()) * len(batch)
                                )
                    else:
                        dtw_loss = _sequence_drop_dtw_loss(
                            window_scores,
                            expected,
                            match_temperature=hyperparameters["sequence_match_temperature"],
                            drop_percentile=hyperparameters["sequence_drop_percentile"],
                            drop_dtw_temperature=hyperparameters[
                                "sequence_drop_dtw_temperature"
                            ],
                        )
                        clustering_loss = _sequence_clustering_loss(
                            diagnostics["cluster_video"],
                            diagnostics["cluster_text"],
                            temperature=hyperparameters["sequence_cluster_temperature"],
                        )
                        loss = dtw_loss + clustering_loss
                else:
                    if category == "emotion" and change_scorer is not None:
                        _, emotion_query, _ = model._encode(
                            video[batch],
                            text[batch],
                            training_modality_mask,
                            vjepa_video=batch_vjepa,
                            iv2_video_16=batch_iv2_16,
                            iv2_video_8=batch_iv2_8,
                            category="emotion",
                        )
                        logits = model.classification_scorers[category](emotion_query).squeeze(-1)
                    else:
                        logits = model.forward_classification(
                            category,
                            video[batch],
                            text[batch],
                            training_modality_mask,
                            vjepa_video=batch_vjepa,
                            iv2_video_16=batch_iv2_16,
                            iv2_video_8=batch_iv2_8,
                        )
                    loss = torch.nn.functional.cross_entropy(
                        logits.masked_fill(~option_mask[batch], float("-inf")),
                        targets[batch].argmax(dim=1),
                    )
                    if category == "emotion" and change_scorer is not None:
                        selected = change_eligible[batch]
                        auxiliary = logits.new_zeros(())
                        if selected.any():
                            # Do not detach emotion_query: supervision must reach shared layers.
                            predicted_change = change_scorer(emotion_query[selected]).squeeze(-1)
                            auxiliary = candidate_regression_loss(
                                predicted_change, targets[batch][selected].argmax(dim=1),
                                change_delta[batch][selected], option_mask[batch][selected],
                            ) * selected.float().mean()
                        emotion_totals["rows"] += len(batch)
                        emotion_totals["eligible_rows"] += int(selected.sum())
                        emotion_totals["ce_sum"] += float(loss.detach()) * len(batch)
                        emotion_totals["aux_sum"] += float(auxiliary.detach()) * len(batch)
                        # Skip backward through the auxiliary branch in the CE control.
                        if action_change_weight > 0:
                            loss = loss + action_change_weight * auxiliary
                    if category == "emotion" and rdrop_weight is not None:
                        second_logits = model.forward_classification(
                            category,
                            video[batch],
                            text[batch],
                            training_modality_mask,
                            vjepa_video=batch_vjepa,
                            iv2_video_16=batch_iv2_16,
                            iv2_video_8=batch_iv2_8,
                        )
                        loss = rdrop_loss(
                            torch.log_softmax(
                                logits.masked_fill(~option_mask[batch], float("-inf")), dim=1
                            ),
                            torch.log_softmax(
                                second_logits.masked_fill(~option_mask[batch], float("-inf")),
                                dim=1,
                            ),
                            targets[batch].argmax(dim=1),
                            weight=rdrop_weight,
                        )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss in epoch {epoch + 1}, {category}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    clipping_parameters, max_norm=1.0, error_if_nonfinite=True
                )
                optimizer.step()
                if training_statistics:
                    totals["rows"] += len(batch)
                    totals["batches"] += 1
                    totals["loss_sum"] += float(loss.detach()) * len(batch)
                    totals["gradient_norm_sum"] += float(gradient_norm)
                    totals["clipped_batches"] += int(float(gradient_norm) > 1)
            if training_statistics:
                training_totals[category] = {
                    **totals, "mean_loss": totals["loss_sum"] / totals["rows"],
                    "mean_gradient_norm": totals["gradient_norm_sum"] / totals["batches"],
                    "clipped_fraction": totals["clipped_batches"] / totals["batches"],
                    "seconds": time.monotonic() - category_started,
                }
                if category == "sequence" and sequence_decoder == "ctc":
                    training_totals[category].update(
                        ctc_loss=totals["ctc_loss_sum"] / totals["rows"],
                        pairwise_loss=totals["pairwise_loss_sum"] / totals["rows"],
                        weighted_pairwise_loss=(
                            pairwise_weight * totals["pairwise_loss_sum"] / totals["rows"]
                        ),
                        total_sequence_loss=totals["loss_sum"] / totals["rows"],
                    )

        report = _shared_validation_report(
            model,
            features,
            validation,
            video,
            text,
            modality_mask,
            option_mask,
            targets,
            hyperparameters,
            batch_size=batch_size,
            vjepa_video=vjepa_video,
            iv2_video_16=iv2_video_16,
            iv2_video_8=iv2_video_8,
        )
        if "sequence" in report and sequence_decoder == "ctc":
            report["sequence"].update(
                training_objective="ctc_plus_expected_time_pairwise_bce",
                sequence_pairwise_loss_weight=float(pairwise_weight),
            )
        score = (-1.0, -1.0) if train_on_all_data else _aggregate_validation_accuracy(report)
        train_eval_report = None
        if training_statistics:
            train_eval_report = _shared_validation_report(
                model, features, ~validation, video, text, modality_mask, option_mask,
                targets, hyperparameters, batch_size=batch_size, vjepa_video=vjepa_video,
                iv2_video_16=iv2_video_16, iv2_video_8=iv2_video_8,
            )
            if "sequence" in train_eval_report and sequence_decoder == "ctc":
                train_eval_report["sequence"].update(
                    training_objective="ctc_plus_expected_time_pairwise_bce",
                    sequence_pairwise_loss_weight=float(pairwise_weight),
                )
        if train_on_all_data or score > best_score:
            best_score = score
            best_state = _capture_module_state(model)
            best_report = deepcopy(report)
            best_epoch = epoch + 1
            if change_scorer is not None:
                best_change_state = _capture_module_state(change_scorer)
        if epoch_callback is not None:
            epoch_callback({
                "epochs_trained": epochs_trained, "best_epoch": best_epoch,
                "best_score": best_score, "best_state": best_state, "best_report": best_report,
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                "architecture": dict(model.config), "validation_score": score,
                "validation_report": report,
                "training_statistics": training_totals if training_statistics else None,
                "train_eval_report": train_eval_report,
                "epoch_seconds": time.monotonic() - epoch_started,
                "learning_rates": [group["lr"] for group in optimizer.param_groups],
                "cuda_peak_allocated_bytes": (
                    torch.cuda.max_memory_allocated() if device == "cuda" else None
                ),
                "rdrop_weight": rdrop_weight,
                "sequence_pairwise_loss_weight": float(pairwise_weight),
                "action_change": action_change_config,
                "action_change_state": (
                    _capture_module_state(change_scorer) if change_scorer is not None else None
                ),
                "best_action_change_state": best_change_state,
                "emotion_training": ({
                    "rows": emotion_totals["rows"],
                    "eligible_rows": emotion_totals["eligible_rows"],
                    "cross_entropy": emotion_totals["ce_sum"] / emotion_totals["rows"],
                    "auxiliary_mse": emotion_totals["aux_sum"] / emotion_totals["rows"],
                    "weighted_auxiliary": (
                        action_change_weight * emotion_totals["aux_sum"] / emotion_totals["rows"]
                    ),
                } if emotion_totals["rows"] else None),
            })

    assert best_state is not None and best_report is not None
    for item in best_report.values():
        item.update(
            {
                "architecture": dict(model.config),
                "shared_temporal_encoder": False,
                "independent_sensor_temporal_encoders": False,
                "sensor_temporal_encoder_layers": 0,
                "cross_attention_streams": 10,
                "cross_attention_unique_modules_per_block": 4,
                "cross_attention_sharing": "backbone",
                "native_stream_windows": [64] * 4 + [32] * 4 + [64] * 2,
                "shared_temporal_encoders_across_categories": True,
                "shared_query_decoder": True,
                "visual_fusion": "ten_attention_branches_four_pairs_then_six_modalities",
                "vjepa_temporal_alignment": "native_32_no_resampling",
                "sequence_temporal_encoder": "dilated_depthwise_residual_conv",
                "sequence_temporal_layers": model.config["sequence_temporal_layers"],
                "best_epoch": best_epoch,
                "epochs_trained": epochs_trained,
                "modality_dropout_probability": hyperparameters.get(
                    "modality_dropout", MODALITY_DROPOUT_PROBABILITY
                ),
            }
        )
    saved = {
        "decoder": "shared_category_mist",
        "sequence_pairwise_loss_weight": float(pairwise_weight),
        "state_dict": best_state,
        "architecture": dict(model.config),
        "categories": list(training_indices),
        "shared_temporal_encoder": False,
        "independent_sensor_temporal_encoders": False,
        "sensor_temporal_encoder_layers": 0,
        "cross_attention_streams": 10,
        "cross_attention_unique_modules_per_block": 4,
        "cross_attention_sharing": "backbone",
        "native_stream_windows": [64] * 4 + [32] * 4 + [64] * 2,
        "shared_temporal_encoders_across_categories": True,
        "shared_query_decoder": True,
        "visual_fusion": "ten_attention_branches_four_pairs_then_six_modalities",
        "vjepa_temporal_alignment": "native_32_no_resampling",
        "sequence_temporal_encoder": "dilated_depthwise_residual_conv",
        "sequence_temporal_layers": model.config["sequence_temporal_layers"],
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "modality_dropout_probability": hyperparameters.get(
            "modality_dropout", MODALITY_DROPOUT_PROBABILITY
        ),
    }
    if sequence_decoder == "drop_dtw":
        saved.update({key: hyperparameters[key] for key in (
            "sequence_match_temperature", "sequence_drop_percentile",
            "sequence_drop_dtw_temperature", "sequence_cluster_temperature",
        )})
    if rdrop_weight is not None:
        regularization = {
            "method": "rdrop", "weight": rdrop_weight, "dropout_passes": 2,
            "categories": ["multi", "emotion"], "multi_distribution": "all_15_nonempty_sets",
        }
        saved["regularization"] = regularization
        for category in ("multi", "emotion"):
            if category in best_report:
                best_report[category]["regularization"] = dict(regularization)
    if action_change_config is not None:
        # Auxiliary parameters are deliberately outside the inference state_dict.
        saved["action_change"] = {
            **action_change_config, "scorer_state_dict": best_change_state,
        }
        best_report["emotion"]["action_change"] = dict(action_change_config)
    return {"shared": saved}, best_report


def _fit_all_categories(
    features: FeatureSet,
    validation: np.ndarray,
    *,
    epochs: int,
    hyperparameters: dict[str, float],
    sequence_decoder: str = "drop_dtw",
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    return _fit_shared_categories(
        features,
        validation,
        epochs=epochs,
        hyperparameters=hyperparameters,
        sequence_decoder=sequence_decoder,
    )


def _aggregate_validation_accuracy(report: dict[str, dict[str, Any]]) -> tuple[float, float]:
    validation_rows = sum(int(item["validation_rows"]) for item in report.values())
    if validation_rows <= 0 or not report:
        raise ValueError("Hyperparameter search requires validation rows")
    weighted = (
        sum(
            int(item["validation_rows"]) * float(item["validation_exact_accuracy"])
            for item in report.values()
        )
        / validation_rows
    )
    macro = sum(float(item["validation_exact_accuracy"]) for item in report.values()) / len(report)
    return weighted, macro


def _aggregate_cross_validation_reports(
    fold_reports: list[dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    if not fold_reports:
        raise ValueError("Cross-validation requires at least one fold report")
    categories = tuple(fold_reports[0])
    if any(tuple(report) != categories for report in fold_reports[1:]):
        raise ValueError("Cross-validation folds must report the same categories")

    aggregate: dict[str, dict[str, Any]] = {}
    for category in categories:
        items = [report[category] for report in fold_reports]
        validation_rows = sum(int(item["validation_rows"]) for item in items)
        combined = deepcopy(items[0])
        combined["validation_rows"] = validation_rows
        combined["validation_exact_accuracy"] = sum(
            int(item["validation_rows"]) * float(item["validation_exact_accuracy"])
            for item in items
        ) / validation_rows
        for metric in ("validation_cardinality_accuracy", "validation_pairwise_accuracy"):
            if metric in combined:
                combined[metric] = sum(
                    int(item["validation_rows"]) * float(item[metric]) for item in items
                ) / validation_rows
        combined["best_epochs"] = [int(item["best_epoch"]) for item in items]
        combined["epochs_trained_by_fold"] = [int(item["epochs_trained"]) for item in items]
        combined["fold_validation"] = [
            {
                "fold": fold + 1,
                "validation_rows": int(item["validation_rows"]),
                "validation_exact_accuracy": float(item["validation_exact_accuracy"]),
            }
            for fold, item in enumerate(items)
        ]
        combined.pop("best_epoch", None)
        combined.pop("epochs_trained", None)
        aggregate[category] = combined
    return aggregate


def _select_feature_rows(features: FeatureSet, mask: np.ndarray) -> FeatureSet:
    """Slice all per-question arrays while preserving feature/preprocessing contracts."""
    return replace(features, **{
        field.name: getattr(features, field.name)[mask]
        for field in fields(features) if isinstance(getattr(features, field.name), np.ndarray)
    })


def _calibration_subject_mask(
    features: FeatureSet, validation: np.ndarray, subjects: tuple[str, ...],
) -> np.ndarray:
    available = np.asarray([subject_from_path(path) for path in features.paths])
    if not subjects or len(set(subjects)) != len(subjects):
        raise ValueError("Specify distinct calibration subjects")
    if set(subjects) - set(available):
        raise ValueError("Calibration subjects are absent from the feature cache")
    mask = np.isin(available, subjects)
    if np.any(mask & validation):
        raise ValueError("Calibration subjects overlap validation/model-selection subjects")
    if not np.any(mask & (features.categories == "multi")):
        raise ValueError("Calibration subjects must contain multi questions")
    return mask


def _calibrate_shared_multi(
    saved: dict[str, Any], calibration_features: FeatureSet,
    features: FeatureSet, validation: np.ndarray, report: dict[str, Any],
) -> None:
    """Fit once after checkpoint selection; validation labels never enter the fit."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load_saved_shared_head(saved).to(device)
    if model.config.get("multi_probability_fusion", "none") != "none":
        raise ValueError("Two-temperature calibration is not supported for the fixed Multi mixture")

    def logits(selected_features: FeatureSet, selected: np.ndarray) -> tuple:
        rows = _select_feature_rows(selected_features, selected)
        with torch.no_grad():
            options, counts = _batched_forward(
                model.forward_multi, HEAD_TRAINING_BATCH_SIZE,
                _normalized_feature_tensor(rows.video, device=device, imu_encoder=rows.imu_encoder),
                _normalized_feature_tensor(rows.text, device=device),
                torch.as_tensor(rows.modality_mask, device=device),
            )
        labels = torch.as_tensor(_multi_target_indices(rows.answers), device=device)
        return options, counts, labels

    options, counts, labels = logits(
        calibration_features, calibration_features.categories == "multi"
    )
    calibration = fit_multi_temperatures(options, counts, labels)
    calibration.update({
        "subjects": sorted({subject_from_path(path) for path in calibration_features.paths}),
        "qa_ids": calibration_features.qa_ids[
            calibration_features.categories == "multi"
        ].astype(str).tolist(),
        "excluded_from_weight_fitting_and_model_selection": True,
        "fit_after_uncalibrated_checkpoint_selection": True,
    })
    saved["multi_calibration"] = calibration
    options, counts, labels = logits(features, validation & (features.categories == "multi"))
    option_t, count_t = temperature_pair(calibration)
    scores = _multi_set_log_probabilities(options / option_t, counts / count_t)
    report["multi"]["uncalibrated_validation_exact_accuracy"] = report["multi"][
        "validation_exact_accuracy"
    ]
    report["multi"]["validation_exact_accuracy"] = float(
        (scores.argmax(1) == labels).float().mean()
    )
    report["multi"]["validation_set_nll"] = float(
        torch.nn.functional.nll_loss(scores, labels)
    )
    report["multi"]["calibration"] = deepcopy(calibration)


def _prediction_diagnostic_paths(output: Path) -> dict[str, Path]:
    """Keep review artifacts beside the checkpoint that produced them."""
    stem = output.with_suffix("")
    return {
        "predictions": stem.with_name(stem.name + ".predictions.jsonl"),
        "metadata": stem.with_name(stem.name + ".predictions.metadata.json"),
    }


def _write_prediction_diagnostics(
    features: FeatureSet,
    validations: tuple[np.ndarray, ...],
    fold_heads: list[dict[str, dict[str, Any]]],
    hyperparameters: dict[str, float],
    output: Path,
) -> None:
    """Write deterministic, evaluation-mode predictions for training review.

    This deliberately evaluates both each fold's training partition and held-out
    partition.  It makes fit/generalization gaps inspectable without using
    dropout-time predictions.  In cross-validation, a row occurs once as
    validation and once per other fold as training; ``fold`` and ``split`` make
    that provenance explicit.
    """
    if len(validations) != len(fold_heads):
        raise ValueError("Prediction diagnostics need one saved head per validation fold")
    paths = _prediction_diagnostic_paths(output)
    paths["predictions"].parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    video = _normalized_feature_tensor(
        features.video, device=device, imu_encoder=features.imu_encoder
    )
    text = _normalized_feature_tensor(features.text, device=device)
    modality_mask = torch.from_numpy(features.modality_mask).bool().to(device)
    vjepa_video = (
        _normalized_feature_tensor(features.vjepa_video, device=device)
        if features.vjepa_video is not None
        else None
    )
    if features.iv2_video_16 is None or features.iv2_video_8 is None:
        raise ValueError("Prediction diagnostics require 16- and 8-window IV2 features")
    iv2_video_16 = _normalized_feature_tensor(features.iv2_video_16, device=device)
    iv2_video_8 = _normalized_feature_tensor(features.iv2_video_8, device=device)
    metadata = {
        "format": "cuhkx-stage2-predictions-v1",
        "checkpoint": str(output),
        "evaluation_mode": True,
        "dropout_enabled": False,
        "modalities": list(features.modalities),
        "folds": len(validations),
        "records": "One JSON object per question, fold, and split.",
        "cross_validation_note": (
            "With more than one fold, each question appears once in validation and "
            "in every other fold's training split. Filter split='validation' for OOF metrics."
        ),
        "sequence_decoder": fold_heads[0]["shared"]["architecture"].get(
            "sequence_decoder", "drop_dtw"
        ),
        "sequence_hyperparameters": {
            key: float(hyperparameters[key])
            for key in (
                "sequence_match_temperature",
                "sequence_drop_percentile",
                "sequence_drop_dtw_temperature",
            )
        },
    }
    with paths["predictions"].open("w", encoding="utf-8") as stream:
        for fold, (validation, saved_heads) in enumerate(zip(validations, fold_heads, strict=True)):
            model = _load_saved_shared_head(saved_heads["shared"]).to(device).eval()
            for split, selected in (("train", ~validation), ("validation", validation)):
                for category in TRAINABLE_CATEGORIES:
                    indices_np = np.flatnonzero((features.categories == category) & selected)
                    if not len(indices_np):
                        continue
                    indices = torch.from_numpy(indices_np).long().to(device)
                    with torch.inference_mode():
                        def predict(method, multi_text=None):
                            if multi_text is not None:
                                return _batched_forward(
                                    lambda v, t, m, j, r16, r8, mt: method(
                                        v, t, m, vjepa_video=j, multi_text=mt,
                                        iv2_video_16=r16, iv2_video_8=r8,
                                    ),
                                    16, video[indices], text[indices], modality_mask[indices],
                                    vjepa_video[indices], iv2_video_16[indices],
                                    iv2_video_8[indices], multi_text,
                                )
                            return _batched_forward(
                                lambda v, t, m, j, r16, r8: method(
                                    v, t, m, vjepa_video=j,
                                    iv2_video_16=r16, iv2_video_8=r8,
                                ),
                                16, video[indices], text[indices], modality_mask[indices],
                                vjepa_video[indices], iv2_video_16[indices],
                                iv2_video_8[indices],
                            )

                        if category == "multi":
                            set_log_probabilities, option_logits, cardinality_logits, combination_logits = predict(
                                model.forward_multi_distribution,
                                _normalized_feature_tensor(features.multi_text[indices_np], device=device),
                            )
                            option_t, count_t = temperature_pair(model.multi_calibration)
                            outputs = {
                                "option_logits": option_logits.cpu().numpy(),
                                "option_probabilities": option_logits.sigmoid().cpu().numpy(),
                                "cardinality_logits": cardinality_logits.cpu().numpy(),
                                "set_scores": set_log_probabilities.cpu().numpy(),
                                "combination_set_probabilities": combination_logits.softmax(-1).cpu().numpy(),
                                "previous_multi_set_probabilities": _multi_set_log_probabilities(
                                    option_logits / option_t, cardinality_logits / count_t,
                                ).exp().cpu().numpy(),
                                "cardinality_probabilities": torch.softmax(
                                    cardinality_logits / count_t, dim=1
                                ).cpu().numpy(),
                                "set_probabilities": set_log_probabilities.exp().cpu().numpy(),
                            }
                        elif category == "sequence":
                            window_scores = predict(model.forward_sequence)
                            if model.sequence_decoder == "ctc":
                                permutation_scores = sequence_ctc_permutation_scores(window_scores)
                            else:
                                permutation_scores = _soft_drop_dtw_permutation_scores(
                                    window_scores,
                                    match_temperature=hyperparameters["sequence_match_temperature"],
                                    drop_percentile=hyperparameters["sequence_drop_percentile"],
                                    drop_dtw_temperature=hyperparameters[
                                        "sequence_drop_dtw_temperature"
                                    ],
                                )
                            outputs = {
                                "window_scores": window_scores.cpu().numpy(),
                                "window_probabilities": torch.softmax(
                                    window_scores, dim=-1
                                ).cpu().numpy(),
                                "permutation_scores": permutation_scores.cpu().numpy(),
                                "permutation_probabilities": torch.softmax(
                                    permutation_scores, dim=1
                                ).cpu().numpy(),
                            }
                        else:
                            logits = predict(
                                lambda v, t, m, **kw: model.forward_classification(
                                    category, v, t, m, **kw
                                )
                            )
                            masked_logits = logits.masked_fill(
                                ~torch.from_numpy(features.option_mask[indices_np]).to(device),
                                float("-inf"),
                            )
                            outputs = {
                                "option_probabilities": torch.softmax(
                                    masked_logits, dim=1
                                ).cpu().numpy()
                            }
                    for local, row_index in enumerate(indices_np):
                        row = {
                            "fold": fold,
                            "split": split,
                            "qa_id": str(features.qa_ids[row_index]),
                            "recording_id": str(features.paths[row_index]),
                            "subject": subject_from_path(str(features.paths[row_index])),
                            "category": category,
                            "correct_answer": str(features.answers[row_index]),
                            "available_modalities": [
                                name for name, available in zip(
                                    features.modalities,
                                    features.modality_mask[row_index],
                                    strict=True,
                                ) if available
                            ],
                        }
                        if category == "multi":
                            probabilities = outputs["set_probabilities"][local]
                            row.update({
                                "predicted_answer": MULTI_COMBINATION_LABELS[
                                    int(probabilities.argmax())
                                ],
                                "option_logits": outputs["option_logits"][local].tolist(),
                                "option_probabilities": outputs["option_probabilities"][
                                    local
                                ].tolist(),
                                "cardinality_probabilities": outputs[
                                    "cardinality_probabilities"
                                ][local].tolist(),
                                "predicted_cardinality": int(
                                    MULTI_SUBSET_SIZES[int(probabilities.argmax())]
                                ),
                                "true_cardinality": len(row["correct_answer"]),
                                "cardinality_head_argmax": int(
                                    outputs["cardinality_probabilities"][local].argmax() + 1
                                ),
                                "cardinality_logits": outputs["cardinality_logits"][local].tolist(),
                                "set_scores": outputs["set_scores"][local].tolist(),
                                "set_labels": list(MULTI_COMBINATION_LABELS),
                                "set_probabilities": probabilities.tolist(),
                                "combination_set_probabilities": outputs["combination_set_probabilities"][local].tolist(),
                                "previous_multi_set_probabilities": outputs["previous_multi_set_probabilities"][local].tolist(),
                                "multi_probability_fusion": model.config.get("multi_probability_fusion", "none"),
                            })
                        elif category == "sequence":
                            probabilities = outputs["permutation_probabilities"][local]
                            labels = list(SEQUENCE_PERMUTATION_LABELS)
                            row.update({
                                "predicted_answer": labels[int(probabilities.argmax())],
                                "sequence_labels": labels,
                                "permutation_scores": outputs["permutation_scores"][local].tolist(),
                                "permutation_probabilities": probabilities.tolist(),
                                "window_labels": list("ABCD") + (
                                    ["blank"] if model.sequence_decoder == "ctc" else []
                                ),
                                "window_action_blank_probabilities": outputs[
                                    "window_probabilities"
                                ][local].tolist(),
                                "window_action_blank_scores": outputs[
                                    "window_scores"
                                ][local].tolist(),
                            })
                        else:
                            probabilities = outputs["option_probabilities"][local]
                            labels = [
                                letter for letter, present in zip(
                                    "ABCD", features.option_mask[row_index], strict=True
                                ) if present
                            ]
                            row.update({
                                "option_labels": labels,
                                "option_probabilities": [
                                    float(probabilities["ABCD".index(letter)]) for letter in labels
                                ],
                                "predicted_answer": "ABCD"[int(probabilities.argmax())],
                            })
                        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def train_heads(
    features_path: Path,
    *,
    output: Path,
    epochs: int = DEFAULT_HEAD_EPOCHS,
    seed: int = 42,
    search_points: int = DEFAULT_SEARCH_POINTS,
    folds: int = 1,
    selected_trial: int | None = None,
    sequence_decoder: str = "drop_dtw",
    multi_calibration_subjects: tuple[str, ...] = (),
) -> Path:
    import torch

    if epochs <= 0:
        raise ValueError("Epoch limit must be positive")
    if sequence_decoder not in ("drop_dtw", "ctc"):
        raise ValueError("Sequence decoder must be drop_dtw or ctc")
    if multi_calibration_subjects and folds != 1:
        raise ValueError("Subject-reserved calibration currently requires folds=1")
    features = FeatureSet.load(features_path)
    if folds <= 0:
        raise ValueError("Fold count must be positive")
    validations = (
        subject_cross_validation_masks(features.paths, folds=folds, seed=seed)
        if folds > 1
        else (subject_validation_mask(features.paths, seed=seed),)
    )
    calibration_features = None
    if multi_calibration_subjects:
        calibration_mask = _calibration_subject_mask(
            features, validations[0], multi_calibration_subjects
        )
        calibration_features = _select_feature_rows(features, calibration_mask)
        features = _select_feature_rows(features, ~calibration_mask)
        validations = (validations[0][~calibration_mask],)
    sampled_points = _sample_uniform_hyperparameters(points=search_points, seed=seed)
    if selected_trial is not None and not 1 <= selected_trial <= search_points:
        raise ValueError("Selected trial must be within the sampled hyperparameter points")
    best_score = (-1.0, -1.0)
    best_trial = -1
    best_heads: dict[str, dict[str, Any]] | None = None
    best_fold_heads: list[dict[str, dict[str, Any]]] | None = None
    best_report: dict[str, dict[str, Any]] | None = None
    best_fold_reports: list[dict[str, dict[str, Any]]] | None = None
    history: list[dict[str, Any]] = []

    trial_points = list(enumerate(sampled_points, start=1))
    if selected_trial is not None:
        trial_points = [trial_points[selected_trial - 1]]
    for trial, hyperparameters in trial_points:
        # Hold initialization and Gumbel draws constant across trials so validation
        # differences primarily reflect the sampled hyperparameters.
        fold_heads: list[dict[str, dict[str, Any]]] = []
        fold_reports: list[dict[str, dict[str, Any]]] = []
        for fold, validation in enumerate(validations):
            torch.manual_seed(seed + fold)
            heads, fold_report = _fit_all_categories(
                features,
                validation,
                epochs=epochs,
                hyperparameters=hyperparameters,
                **(
                    {"sequence_decoder": sequence_decoder} if sequence_decoder != "drop_dtw" else {}
                ),
            )
            fold_heads.append(heads)
            fold_reports.append(fold_report)
        report = (
            _aggregate_cross_validation_reports(fold_reports)
            if folds > 1
            else fold_reports[0]
        )
        weighted_accuracy, macro_accuracy = _aggregate_validation_accuracy(report)
        trial_record = {
            "trial": trial,
            "weighted_validation_accuracy": weighted_accuracy,
            "macro_validation_accuracy": macro_accuracy,
            "hyperparameters": deepcopy(hyperparameters),
        }
        history.append(trial_record)
        score = (weighted_accuracy, macro_accuracy)
        if score > best_score:
            best_score = score
            best_trial = trial
            best_heads = fold_heads[0]
            best_fold_heads = fold_heads
            best_report = report
            best_fold_reports = fold_reports
        print(
            json.dumps(
                {
                    "trial": trial,
                    "search_points": search_points,
                    "folds": folds,
                    "weighted_validation_accuracy": weighted_accuracy,
                    "best_weighted_validation_accuracy": best_score[0],
                }
            ),
            flush=True,
        )

    assert best_heads is not None and best_fold_heads is not None and best_report is not None
    assert best_fold_reports is not None
    selection_report = None
    if calibration_features is not None:
        selection_report = deepcopy(best_report)
        _calibrate_shared_multi(
            best_heads["shared"], calibration_features, features, validations[0], best_report
        )
    search = {
        "method": "subject_grouped_kfold_uniform_random" if folds > 1 else "uniform_random",
        "points": search_points,
        "completed_points": len(history),
        "selected_trial": selected_trial,
        "ranges": deepcopy(HYPERPARAMETER_RANGES),
        "best_trial": best_trial,
        "best_weighted_validation_accuracy": best_score[0],
        "best_macro_validation_accuracy": best_score[1],
        "best_hyperparameters": deepcopy(sampled_points[best_trial - 1]),
        "trials": history,
    }
    diagnostics_paths = _prediction_diagnostic_paths(output)
    checkpoint = {
        "format_version": HEAD_FORMAT_VERSION,
        "dimension": int(features.video.shape[-1]),
        "modalities": list(features.modalities),
        "imu_encoder": features.imu_encoder,
        "imu_contract": features.imu_contract,
        "skeleton_encoder": features.skeleton_encoder,
        "skeleton_contract": features.skeleton_contract,
        "iv2_resolution_contract": features.iv2_resolution_contract,
        "text_prompt_version": features.text_prompt_version,
        "multi_query_prompt_version": features.multi_query_prompt_version,
        "default_windows": int(features.default_windows),
        "temporal_windows": int(features.temporal_windows),
        "seed": int(seed),
        "epochs": int(epochs),
        "heads": best_heads,
        "report": deepcopy(best_report),
        "search": search,
        "prediction_diagnostics": {
            "format": "jsonl-v1",
            "predictions": str(diagnostics_paths["predictions"]),
            "metadata": str(diagnostics_paths["metadata"]),
            "description": (
                "Evaluation-mode train and validation predictions for every selected fold; "
                "cross-validation training rows intentionally repeat once per fold."
            ),
        },
    }
    if selection_report is not None:
        checkpoint["uncalibrated_selection_report"] = selection_report
        checkpoint["calibration_partition"] = {
            "training_subjects": sorted({
                subject_from_path(path) for path in features.paths[~validations[0]]
            }),
            "validation_subjects": sorted({
                subject_from_path(path) for path in features.paths[validations[0]]
            }),
            "calibration_subjects": list(best_heads["shared"]["multi_calibration"]["subjects"]),
            "validation_qa_ids": features.qa_ids[validations[0]].astype(str).tolist(),
            "note": "Validation selected the uncalibrated checkpoint; it is not a test set.",
        }
    if folds > 1:
        subjects = np.asarray([subject_from_path(item) for item in features.paths])
        checkpoint["fold_heads"] = best_fold_heads
        checkpoint["cross_validation"] = {
            "method": "subject_grouped_kfold",
            "folds": folds,
            "fold_subjects": [sorted(np.unique(subjects[mask]).tolist()) for mask in validations],
            "fold_reports": deepcopy(best_fold_reports),
            "weighted_out_of_fold_accuracy": best_score[0],
            "macro_out_of_fold_accuracy": best_score[1],
        }
    _write_prediction_diagnostics(
        features,
        validations,
        best_fold_heads,
        sampled_points[best_trial - 1],
        output,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "search": {key: value for key, value in search.items() if key != "trials"},
                "categories": best_report,
            },
            indent=2,
        )
    )
    return output


def _numpy_gates(modality_mask: np.ndarray, saved: dict[str, Any]) -> np.ndarray:
    logits = saved["gate_logits"].float().numpy().copy()
    logits[~modality_mask] = -np.inf
    logits -= np.max(logits)
    gates = np.exp(logits)
    return gates / gates.sum()


def _apply_saved_head(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
    saved: dict[str, Any],
) -> np.ndarray:
    weight = saved["weight"].float().numpy()
    scale = saved["logit_scale"].float().exp().numpy()
    bias = saved["bias"].float().numpy()
    temporal_scale = saved["temporal_scale"].float().exp().numpy()
    sim = np.einsum("mwd,od->mow", video, text)
    scaled_sim = sim * temporal_scale[:, None, None]
    max_sim = scaled_sim.max(axis=-1, keepdims=True)
    exp_sim = np.exp(scaled_sim - max_sim)
    attn = exp_sim / exp_sim.sum(axis=-1, keepdims=True)
    attended_video = np.einsum("mow,mwd->mod", attn, video)
    interaction = attended_video * text[None, :, :]
    per_modality = (interaction * weight[:, None, :]).sum(axis=-1)
    per_modality = per_modality * scale[:, None] + bias[:, None]
    return (per_modality * _numpy_gates(modality_mask, saved)[:, None]).sum(axis=0)


def _apply_saved_mist_head(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
    saved: dict[str, Any],
    *,
    model: CandidateMISTHead | None = None,
) -> np.ndarray:
    if saved.get("decoder") != "candidate_mist":
        raise ValueError("Single-choice head does not use candidate MIST decoding")
    if model is None:
        model = _load_saved_mist_head(saved)
    with torch.inference_mode():
        logits = model(
            torch.from_numpy(video[None]).float(),
            torch.from_numpy(text[None]).float(),
            torch.from_numpy(modality_mask[None]).bool(),
        )
    return logits[0].cpu().numpy()


def _load_saved_mist_head(saved: dict[str, Any]) -> CandidateMISTHead:
    if saved.get("decoder") != "candidate_mist":
        raise ValueError("Single-choice head does not use candidate MIST decoding")
    model = CandidateMISTHead(**dict(saved["architecture"]))
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval()


def _load_saved_multi_set_head(saved: dict[str, Any]) -> MultiSetMISTHead:
    if saved.get("decoder") != "candidate_mist_cardinality_set":
        raise ValueError("Multi head does not use candidate MIST set decoding")
    model = MultiSetMISTHead(**dict(saved["architecture"]))
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval()


def _apply_saved_multi_set_head(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
    saved: dict[str, Any],
    *,
    model: MultiSetMISTHead | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if saved.get("decoder") != "candidate_mist_cardinality_set":
        raise ValueError("Multi head does not use candidate MIST set decoding")
    if model is None:
        model = _load_saved_multi_set_head(saved)
    with torch.inference_mode():
        option_logits, cardinality_logits = model(
            torch.from_numpy(video[None]).float(),
            torch.from_numpy(text[None]).float(),
            torch.from_numpy(modality_mask[None]).bool(),
        )
    return option_logits[0].cpu().numpy(), cardinality_logits[0].cpu().numpy()


def _load_saved_sequence_head(saved: dict[str, Any]) -> SequenceMISTHead:
    if saved.get("decoder") != "sequence_mist_drop_dtw":
        raise ValueError("Sequence head does not use MIST Drop-DTW decoding")
    model = SequenceMISTHead(**dict(saved["architecture"]))
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval()


def _apply_saved_sequence_head(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
    saved: dict[str, Any],
    *,
    model: SequenceMISTHead | None = None,
) -> np.ndarray:
    if saved.get("decoder") != "sequence_mist_drop_dtw":
        raise ValueError("Sequence head does not use MIST Drop-DTW decoding")
    if model is None:
        model = _load_saved_sequence_head(saved)
    with torch.inference_mode():
        window_scores = model(
            torch.from_numpy(video[None]).float(),
            torch.from_numpy(text[None]).float(),
            torch.from_numpy(modality_mask[None]).bool(),
        )
    return window_scores[0].cpu().numpy()


def _load_saved_shared_head(saved: dict[str, Any]) -> SharedCategoryMISTHead:
    if saved.get("decoder") != "shared_category_mist":
        raise ValueError("Checkpoint does not contain the shared category MIST model")
    if saved.get("architecture", {}).get("architecture_version") != HEAD_FORMAT_VERSION:
        raise ValueError(
            "Incompatible shared head: Format-32 multi-resolution retrieval "
            "architecture required; older checkpoints must use their original source"
        )
    if saved["architecture"].get("multi_formulation") != "joint_15_set_v1":
        raise ValueError("Old Multi checkpoint: use its original source; joint_15_set_v1 required")
    architecture = dict(saved["architecture"])
    # Parent checkpoints predate category-conditioned retrieval and adapters.
    architecture.setdefault("decoder_adaptation", "none")
    architecture.setdefault("emotion_memory_adapter", "none")
    architecture.setdefault("multi_probability_fusion", "none")
    model = SharedCategoryMISTHead(**architecture)
    model.load_state_dict(saved["state_dict"], strict=True)
    temperature_pair(saved.get("multi_calibration"))
    model.multi_calibration = deepcopy(saved.get("multi_calibration"))
    return model.eval()


def _apply_saved_shared_classification(
    category: str,
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
    model: SharedCategoryMISTHead,
    *,
    vjepa_video: np.ndarray | None = None,
    iv2_video_16: np.ndarray | None = None,
    iv2_video_8: np.ndarray | None = None,
) -> np.ndarray:
    with torch.inference_mode():
        logits = model.forward_classification(
            category,
            torch.from_numpy(video[None]).float(),
            torch.from_numpy(text[None]).float(),
            torch.from_numpy(modality_mask[None]).bool(),
            vjepa_video=(
                torch.from_numpy(vjepa_video[None]).float()
                if vjepa_video is not None
                else None
            ),
            iv2_video_16=(
                torch.from_numpy(iv2_video_16[None]).float()
                if iv2_video_16 is not None else None
            ),
            iv2_video_8=(
                torch.from_numpy(iv2_video_8[None]).float()
                if iv2_video_8 is not None else None
            ),
        )
    return logits[0].cpu().numpy()


def _apply_saved_shared_multi(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
    model: SharedCategoryMISTHead,
    *,
    vjepa_video: np.ndarray | None = None,
    iv2_video_16: np.ndarray | None = None,
    iv2_video_8: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if model.config.get("multi_probability_fusion", "none") != "none":
        raise ValueError("Use _apply_saved_shared_multi_distribution with the 15 Combination queries")
    with torch.inference_mode():
        option_logits, cardinality_logits = model.forward_multi(
            torch.from_numpy(video[None]).float(),
            torch.from_numpy(text[None]).float(),
            torch.from_numpy(modality_mask[None]).bool(),
            vjepa_video=(
                torch.from_numpy(vjepa_video[None]).float()
                if vjepa_video is not None
                else None
            ),
            iv2_video_16=(
                torch.from_numpy(iv2_video_16[None]).float()
                if iv2_video_16 is not None else None
            ),
            iv2_video_8=(
                torch.from_numpy(iv2_video_8[None]).float()
                if iv2_video_8 is not None else None
            ),
        )
    option_t, count_t = temperature_pair(model.multi_calibration)
    return option_logits[0].cpu().numpy() / option_t, cardinality_logits[0].cpu().numpy() / count_t


def _apply_saved_shared_multi_distribution(
    video, text, modality_mask, model, *, multi_text=None, vjepa_video=None,
    iv2_video_16=None, iv2_video_8=None,
):
    """Final set log probabilities for one row, including the saved fusion mode."""
    device = next(model.parameters()).device
    def tensor(value):
        return torch.as_tensor(value[None], dtype=torch.float32, device=device) if value is not None else None
    with torch.inference_mode():
        log_p, _, _, _ = model.forward_multi_distribution(
            tensor(video), tensor(text),
            torch.as_tensor(modality_mask[None], dtype=torch.bool, device=device),
            multi_text=tensor(multi_text), vjepa_video=tensor(vjepa_video),
            iv2_video_16=tensor(iv2_video_16), iv2_video_8=tensor(iv2_video_8),
        )
    return log_p[0].cpu().numpy()


def _apply_saved_shared_sequence(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
    model: SharedCategoryMISTHead,
    *,
    vjepa_video: np.ndarray | None = None,
    iv2_video_16: np.ndarray | None = None,
    iv2_video_8: np.ndarray | None = None,
) -> np.ndarray:
    with torch.inference_mode():
        window_scores = model.forward_sequence(
            torch.from_numpy(video[None]).float(),
            torch.from_numpy(text[None]).float(),
            torch.from_numpy(modality_mask[None]).bool(),
            vjepa_video=(
                torch.from_numpy(vjepa_video[None]).float()
                if vjepa_video is not None
                else None
            ),
            iv2_video_16=(
                torch.from_numpy(iv2_video_16[None]).float()
                if iv2_video_16 is not None else None
            ),
            iv2_video_8=(
                torch.from_numpy(iv2_video_8[None]).float()
                if iv2_video_8 is not None else None
            ),
        )
    return window_scores[0].cpu().numpy()


def _apply_saved_window_head(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
    saved: dict[str, Any],
) -> np.ndarray:
    weight = saved["weight"].float().numpy()
    scale = saved["logit_scale"].float().exp().numpy()
    bias = saved["bias"].float().numpy()
    interaction = video[:, :, None, :] * text[None, None, :, :]
    per_modality = (interaction * weight[:, None, None, :]).sum(axis=-1)
    per_modality = per_modality * scale[:, None, None] + bias[:, None, None]
    return (per_modality * _numpy_gates(modality_mask, saved)[:, None, None]).sum(axis=0)


def _uniform_window_scores(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
) -> np.ndarray:
    per_modality = np.einsum("mwd,od->mwo", video, text)
    gates = modality_mask.astype(np.float32)
    gates /= gates.sum()
    return (per_modality * gates[:, None, None]).sum(axis=0)


def _mean_score_probabilities(scores: list[np.ndarray]) -> np.ndarray:
    """Average independently normalized model scores for fold ensembling."""
    if not scores:
        raise ValueError("Fold ensembling requires at least one score vector")
    probabilities = []
    for score in scores:
        shifted = score.astype(np.float64) - np.max(score)
        probability = np.exp(shifted)
        probabilities.append(probability / probability.sum())
    return np.mean(probabilities, axis=0)


def build_predictions(
    features_path: Path,
    heads_path: Path,
    *,
    output: Path,
    data_dir: str | Path | None = None,
) -> Path:
    import torch

    features = FeatureSet.load(features_path)
    checkpoint = torch.load(heads_path, map_location="cpu", weights_only=True)
    if int(checkpoint["format_version"]) != HEAD_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported Stage 2 head checkpoint: expected format {HEAD_FORMAT_VERSION} "
            "with backbone-shared attention and the expanded cardinality MLP. "
            "Retrain the head using the "
            "existing cached features; old checkpoints are not migrated automatically."
        )
    if int(checkpoint["dimension"]) != features.video.shape[-1]:
        raise ValueError("Stage 2 head and feature dimensions do not match")
    if tuple(checkpoint["modalities"]) != features.modalities:
        raise ValueError("Stage 2 head and feature modalities do not match")
    if checkpoint.get("imu_encoder", "handcrafted") != features.imu_encoder:
        raise ValueError("Stage 2 head and feature IMU encoders do not match")
    if checkpoint.get("imu_contract", "") != features.imu_contract:
        raise ValueError("Stage 2 head and IMU preprocessing contracts do not match")
    if checkpoint.get("skeleton_encoder", "handcrafted") != features.skeleton_encoder:
        raise ValueError("Head and feature skeleton encoders differ; retrain the QA head")
    if checkpoint.get("skeleton_contract", "") != features.skeleton_contract:
        raise ValueError("Stage 2 head and skeleton preprocessing contracts do not match")
    if int(checkpoint["default_windows"]) != features.default_windows:
        raise ValueError("Stage 2 head and default feature windows do not match")
    if int(checkpoint["temporal_windows"]) != features.temporal_windows:
        raise ValueError("Stage 2 head and temporal feature windows do not match")
    if features.iv2_video_16 is None or features.iv2_video_8 is None:
        raise ValueError("Format-32 inference requires 16- and 8-window IV2 features")
    if checkpoint.get("iv2_resolution_contract", "") != features.iv2_resolution_contract:
        raise ValueError("Head and multi-resolution IV2 preprocessing contracts do not match")
    if checkpoint.get("text_prompt_version", "") != features.text_prompt_version:
        raise ValueError("Head and query-embedding prompt versions do not match")
    if checkpoint.get("multi_query_prompt_version", "") != features.multi_query_prompt_version:
        raise ValueError("Head and Multi query-embedding prompt versions do not match")

    head_sets = checkpoint.get("fold_heads", [checkpoint["heads"]])
    if not head_sets:
        raise ValueError("Stage 2 checkpoint contains no head sets")
    shared_models = []
    for heads in head_sets:
        if set(heads) != {"shared"}:
            raise ValueError("Stage 2 checkpoint must contain exactly one shared model per fold")
        model = _load_saved_shared_head(heads["shared"])
        if model is None and features.skeleton_encoder == SKELETON_ENCODER:
            raise ValueError("ST-GCN++ requires a trained QA head; raw text similarity is invalid")
        if model is not None and model.skeleton_encoder != features.skeleton_encoder:
            raise ValueError("Saved model architecture and skeleton feature contract differ")
        shared_models.append(model)
    predictions: dict[str, str] = {}
    for index, qa_id in enumerate(features.qa_ids):
        category = str(features.categories[index])
        option_mask = features.option_mask[index]
        modality_mask = features.modality_mask[index]
        letters = tuple(
            letter for letter, present in zip("ABCD", option_mask, strict=True) if present
        )
        row_windows = int(features.window_counts[index])
        video_windows = normalize_features(features.video[index, :, :row_windows, :])
        if features.imu_encoder in PACKED_IMU_ENCODERS:
            video_windows[4] = features.video[index, 4, :row_windows]
        vjepa_windows = (
            normalize_features(features.vjepa_video[index])
            if features.vjepa_video is not None
            else None
        )
        iv2_windows_16 = normalize_features(features.iv2_video_16[index])
        iv2_windows_8 = normalize_features(features.iv2_video_8[index])
        saved_heads = [heads["shared"] for heads in head_sets]
        saved = saved_heads[0]

        if category == "multi":
            if not option_mask.all():
                raise ValueError("Multi decoding requires options A-D")
            text = normalize_features(features.text[index])
            if saved is not None:
                fold_set_scores = []
                for fold, fold_saved in enumerate(saved_heads):
                    fold_set_scores.append(_apply_saved_shared_multi_distribution(
                        video_windows,
                        text,
                        modality_mask,
                        shared_models[fold],
                        multi_text=normalize_features(features.multi_text[index]),
                        vjepa_video=vjepa_windows,
                        iv2_video_16=iv2_windows_16,
                        iv2_video_8=iv2_windows_8,
                    ))
                predictions[str(qa_id)] = _decode_multi_combination(
                    _mean_score_probabilities(fold_set_scores)
                )
            else:
                option_window_scores = _uniform_window_scores(
                    video_windows,
                    text,
                    modality_mask,
                )
                option_scores = option_window_scores.mean(axis=0)
                predicted = option_scores >= 0.0
                if not predicted.any():
                    predicted[option_scores.argmax()] = True
                predictions[str(qa_id)] = "".join(np.asarray(list("ABCD"))[predicted])
            continue

        if category == "sequence":
            if not option_mask.all():
                raise ValueError("Sequence decoding requires options A-D")
            text = normalize_features(features.text[index])
            if saved is not None:
                candidate_score_rows = []
                for fold, fold_saved in enumerate(saved_heads):
                    window_scores = _apply_saved_shared_sequence(
                        video_windows,
                        text,
                        modality_mask,
                        shared_models[fold],
                        vjepa_video=vjepa_windows,
                        iv2_video_16=iv2_windows_16,
                        iv2_video_8=iv2_windows_8,
                    )
                    if shared_models[fold].sequence_decoder == "ctc":
                        candidate_score_rows.append(sequence_ctc_permutation_scores(
                            torch.from_numpy(window_scores[None])
                        )[0].numpy())
                        continue
                    candidate_score_rows.append(
                        _numpy_drop_dtw_permutation_scores(
                            window_scores,
                            match_temperature=float(
                                fold_saved["sequence_match_temperature"]
                            ),
                            drop_percentile=float(
                                fold_saved["sequence_drop_percentile"]
                            ),
                            drop_dtw_temperature=float(
                                fold_saved["sequence_drop_dtw_temperature"]
                            ),
                        )
                    )
                candidate_scores = _mean_score_probabilities(candidate_score_rows)
            else:
                window_scores = _uniform_window_scores(
                    video_windows,
                    text,
                    modality_mask,
                )
                candidate_scores = _numpy_drop_dtw_permutation_scores(
                    window_scores,
                    match_temperature=SEQUENCE_ALIGNMENT_TEMPERATURE,
                    drop_percentile=SEQUENCE_DROP_PERCENTILE,
                    drop_dtw_temperature=SEQUENCE_DROP_DTW_TEMPERATURE,
                )
            predictions[str(qa_id)] = _decode_sequence_candidate(candidate_scores)
            continue

        text = normalize_features(features.text[index, option_mask])
        raw_windows = _uniform_window_scores(video_windows, text, modality_mask)
        if category in GUMBEL_WINDOW_CATEGORIES:
            raw_global = relaxed_window_pool(raw_windows)
        else:
            raw_global = raw_windows.mean(axis=0)
        if saved is not None:
            if category not in SINGLE_CHOICE_CATEGORIES:
                raise ValueError(f"Unsupported candidate-MIST category: {category}")
            global_scores = _mean_score_probabilities(
                [
                    _apply_saved_shared_classification(
                        category,
                        video_windows,
                        text,
                        modality_mask,
                        shared_models[fold],
                        vjepa_video=vjepa_windows,
                        iv2_video_16=iv2_windows_16,
                        iv2_video_8=iv2_windows_8,
                    )
                    for fold, fold_saved in enumerate(saved_heads)
                ]
            )
            window_scores = raw_windows
        else:
            global_scores = raw_global
            window_scores = raw_windows

        predictions[str(qa_id)] = decode_option_scores(
            category,
            letters,
            global_scores,
            window_scores=window_scores,
        )

    paths = discover_dataset(data_dir)
    _, test, sample = load_tables(paths)
    output_frame = build_submission(test, sample, predictions)
    errors = validate_frame(output_frame, test, sample)
    if errors:
        raise ValueError("Generated invalid Stage 2 submission:\n" + "\n".join(errors))
    output.parent.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(output, index=False)
    print(json.dumps({"rows": len(output_frame), "output": str(output)}, indent=2))
    return output
