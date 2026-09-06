"""Small trainable, query-conditioned adapter for frozen wearable embeddings."""

import math

import torch
from torch import nn

from .limu_features import AUX_DIM, DEVICE_DIM, DEVICES, EMBED_DIM, PACKED_DIM, QUALITY_START


class MagneticResidualAdapter(nn.Module):
    """Add three magnetic channels to a pretrained 72-coordinate representation."""

    def __init__(self):
        super().__init__()
        self.magnetic_projection = nn.Linear(3, EMBED_DIM, bias=False)
        nn.init.zeros_(self.magnetic_projection.weight)

    def forward(self, inertial: torch.Tensor, magnetic_scaled: torch.Tensor):
        return inertial + self.magnetic_projection(magnetic_scaled)

class ExtraChannelsResidualAdapter(nn.Module):
    """Add 12 extra channels to a pretrained 72-coordinate representation."""

    def __init__(self):
        super().__init__()
        self.extra_projection = nn.Linear(12, EMBED_DIM, bias=False)
        nn.init.zeros_(self.extra_projection.weight)

    def forward(self, inertial: torch.Tensor, extra_scaled: torch.Tensor):
        return inertial + self.extra_projection(extra_scaled)


class NineAxisLimuEncoder(nn.Module):
    """Nine channels in, 72 out; only the six inertial channels are pretrained.

    Input acceleration/gyro must follow the UCI checkpoint's normalization;
    magnetic channels are in microtesla. The linear magnetic residual commutes
    with temporal mean pooling, so the head can train it from the cached means.
    """

    def __init__(self, pretrained: nn.Module):
        super().__init__()
        self.pretrained = pretrained.eval().requires_grad_(False)
        self.magnetic_adapter = MagneticResidualAdapter()

    def train(self, mode: bool = True):
        super().train(mode)
        self.pretrained.eval()
        return self

    def forward(self, samples: torch.Tensor):
        if samples.shape[-1] != 9:
            raise ValueError("Nine-axis IMU encoder expects [batch, time, 9]")
        with torch.no_grad():
            inertial = self.pretrained(samples[..., :6])
        return self.magnetic_adapter(inertial, samples[..., 6:9] / 100.0)


class LimuSensorProjection(nn.Module):
    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.magnetic_adapter = ExtraChannelsResidualAdapter()
        self.input_norm = nn.LayerNorm(EMBED_DIM)
        self.projection = nn.Sequential(
            nn.Linear(72, 128),
            nn.GELU(),
            nn.Linear(128, hidden),
        )
        self.dropout = nn.Dropout(dropout)
        self.device_embedding = nn.Parameter(torch.empty(DEVICES, hidden))
        nn.init.normal_(self.device_embedding, std=0.02)
        self.relevance_query = nn.Linear(hidden, hidden, bias=False)
        self.relevance_key = nn.Linear(hidden, hidden, bias=False)
        self.quality_score = nn.Linear(2, 1)
        nn.init.zeros_(self.quality_score.weight)
        nn.init.zeros_(self.quality_score.bias)

    def forward(self, packed: torch.Tensor, query: torch.Tensor):
        if packed.shape[-1] < PACKED_DIM:
            raise ValueError("Missing packed LIMU-BERT embeddings and quality fields")
        device_features = packed[..., :QUALITY_START].reshape(
            *packed.shape[:-1], DEVICES, DEVICE_DIM
        )
        embeddings = self.magnetic_adapter(
            device_features[..., :EMBED_DIM],
            device_features[..., EMBED_DIM:EMBED_DIM + AUX_DIM]
            * device_features[..., EMBED_DIM + AUX_DIM:DEVICE_DIM],
        )
        quality = packed[..., QUALITY_START:PACKED_DIM].reshape(*packed.shape[:-1], DEVICES, 2)
        return self._fuse_embeddings(embeddings, quality, query)

    def _fuse_embeddings(self, embeddings, quality, query):
        """Shared device projection/gating; subclasses supply a different input layout."""
        quality = quality.clamp(0, 1)
        available = quality[..., 0] > 0
        projected = (
            self.dropout(self.projection(self.input_norm(embeddings))) + self.device_embedding
        )
        # Averaging candidate queries preserves option-permutation equivariance.
        question = self.relevance_query(query.mean(dim=1))
        scores = torch.einsum("btdh,bh->btd", self.relevance_key(projected), question)
        scores = scores / math.sqrt(projected.shape[-1]) + self.quality_score(quality).squeeze(-1)
        weights = scores.sigmoid() * quality[..., 0] * available
        pooled = (projected * weights.unsqueeze(-1)).sum(dim=2)
        pooled = pooled / weights.sum(dim=2, keepdim=True).clamp_min(1e-6)
        # This scalar is also applied AFTER decoder LayerNorm to retain its effect.
        relevance = weights.sum(dim=2) / available.sum(dim=2).clamp_min(1)
        return pooled, relevance, weights
