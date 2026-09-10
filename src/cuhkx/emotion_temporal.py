"""Shared, mask-aware residual memory adapters for emotion retrieval."""

import torch
from torch import nn
from torch.nn import functional as F


class EmotionMemoryAdapter(nn.Module):
    def __init__(self, hidden=256, mode="temporal"):
        super().__init__()
        if mode not in ("temporal", "framewise"):
            raise ValueError("Expected temporal or framewise emotion adapter")
        self.input_projection = nn.Linear(hidden, 64)
        if mode == "temporal":
            self.layers = nn.ModuleList([
                nn.Conv1d(64, 64, 3, padding=1),
                nn.Conv1d(64, 64, 3, padding=2, dilation=2),
            ])
        else:
            # Nearly matched capacity, but no communication across time.
            self.layers = nn.ModuleList([nn.Conv1d(64, 192, 1), nn.Conv1d(192, 64, 1)])
        self.output_projection = nn.Linear(64, hidden)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, stream, valid):
        if stream.ndim != 3 or valid.shape != stream.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("Expected stream [B,T,H] and boolean validity [B,T]")
        clean = stream.masked_fill(~valid[..., None], 0)
        hidden = self.input_projection(clean).transpose(1, 2)
        mask = ~valid[:, None]
        hidden = hidden.masked_fill(mask, 0)
        for layer in self.layers:
            # Mask after each layer so biases at missing times cannot leak onward.
            hidden = F.gelu(layer(hidden)).masked_fill(mask, 0)
        correction = self.output_projection(hidden.transpose(1, 2))
        return (clean + correction).masked_fill(~valid[..., None], 0)
