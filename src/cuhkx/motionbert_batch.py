"""Explicit sidecar for depth and validity, without an extra retrieval modality."""

from dataclasses import dataclass

import torch


@dataclass
class MotionBatch:
    video: torch.Tensor
    depth: torch.Tensor
    valid: torch.Tensor

    @property
    def shape(self):
        return self.video.shape

    @property
    def device(self):
        return self.video.device

    def __getitem__(self, index):
        return MotionBatch(self.video[index], self.depth[index], self.valid[index])
