"""Checkpoint-compatible, PyTorch-only PYSKL ST-GCN++ inference backbone.

Adapted from OpenMMLab PYSKL (Apache-2.0), revision below. Only the NTU120
joint checkpoint's active configuration is retained; MMCV registries/builders
are replaced with their torch equivalents. See docs/licenses/pyskl.txt.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

UPSTREAM_REVISION = "f2bf3a6b08e2e8dec744692d64efdb187fd6719a"
CHECKPOINT_URL = (
    "https://download.openmmlab.com/mmaction/pyskl/ckpt/stgcnpp/stgcnpp_ntu120_xsub_3dkp/j.pth"
)
CHECKPOINT_SHA256 = "267127533fe670f47580ff4ead0eb1de723921011e87007470ffeadbf75bce56"
DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[2] / "artifacts/models/stgcnpp/ntu120_xsub_joint.pth"
)
SKELETON_ENCODER = "stgcnpp_ntu120_xsub_joint_h36m_v1"
EMBED_DIM = 256


def ntu_adjacency() -> torch.Tensor:
    edges = [
        (1, 2),
        (2, 21),
        (3, 21),
        (4, 3),
        (5, 21),
        (6, 5),
        (7, 6),
        (8, 7),
        (9, 21),
        (10, 9),
        (11, 10),
        (12, 11),
        (13, 1),
        (14, 13),
        (15, 14),
        (16, 15),
        (17, 1),
        (18, 17),
        (19, 18),
        (20, 19),
        (22, 8),
        (23, 8),
        (24, 12),
        (25, 12),
    ]
    inward = np.zeros((25, 25), dtype=np.float32)
    for child, parent in edges:
        inward[parent - 1, child - 1] = 1
    matrices = [np.eye(25, dtype=np.float32)]
    for matrix in (inward, inward.T):
        matrices.append(matrix / matrix.sum(0).clip(min=1))
    return torch.from_numpy(np.stack(matrices))


class UnitTCN(nn.Module):
    def __init__(self, channels_in, channels_out, kernel_size=9, stride=1, dilation=1, norm=True):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv2d(
            channels_in,
            channels_out,
            (kernel_size, 1),
            stride=(stride, 1),
            padding=(padding, 0),
            dilation=(dilation, 1),
        )
        self.bn = nn.BatchNorm2d(channels_out) if norm else nn.Identity()

    def forward(self, x):
        return self.bn(self.conv(x))


class MultiScaleTCN(nn.Module):
    def __init__(self, channels, stride):
        super().__init__()
        mid = channels // 6
        branches = []
        for index, dilation in enumerate((1, 2, 3, 4)):
            width = channels - 5 * mid if index == 0 else mid
            branches.append(
                nn.Sequential(
                    nn.Conv2d(channels, width, 1),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    UnitTCN(width, width, 3, stride, dilation, norm=False),
                )
            )
        branches.extend(
            [
                nn.Sequential(
                    nn.Conv2d(channels, mid, 1),
                    nn.BatchNorm2d(mid),
                    nn.ReLU(),
                    nn.MaxPool2d((3, 1), stride=(stride, 1), padding=(1, 0)),
                ),
                nn.Conv2d(channels, mid, 1, stride=(stride, 1)),
            ]
        )
        self.branches = nn.ModuleList(branches)
        self.transform = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        return self.bn(self.transform(torch.cat([branch(x) for branch in self.branches], 1)))


class UnitGCN(nn.Module):
    def __init__(self, channels_in, channels_out, adjacency):
        super().__init__()
        self.A = nn.Parameter(adjacency.clone())
        self.conv = nn.Conv2d(channels_in, channels_out * 3, 1)
        self.bn = nn.BatchNorm2d(channels_out)
        self.down = (
            nn.Sequential(nn.Conv2d(channels_in, channels_out, 1), nn.BatchNorm2d(channels_out))
            if channels_in != channels_out
            else nn.Identity()
        )
        self.act = nn.ReLU()

    def forward(self, x):
        residual = self.down(x)
        n, _, t, v = x.shape
        x = self.conv(x).view(n, 3, -1, t, v)
        x = torch.einsum("nkctv,kvw->nctw", x, self.A).contiguous()
        return self.act(self.bn(x) + residual)


class STGCNBlock(nn.Module):
    def __init__(self, channels_in, channels_out, adjacency, stride=1, residual=True):
        super().__init__()
        self.gcn = UnitGCN(channels_in, channels_out, adjacency)
        self.tcn = MultiScaleTCN(channels_out, stride)
        self.residual = (
            (
                nn.Identity()
                if channels_in == channels_out and stride == 1
                else UnitTCN(channels_in, channels_out, 1, stride)
            )
            if residual
            else None
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = self.residual(x) if self.residual is not None else 0
        return self.relu(self.tcn(self.gcn(x)) + residual)


class STGCNPlusPlus(nn.Module):
    """Return [B, persons, 256, downsampled_time, 25] before classifier pooling."""

    def __init__(self):
        super().__init__()
        self.data_bn = nn.BatchNorm1d(75)
        adjacency = ntu_adjacency()
        layers = [STGCNBlock(3, 64, adjacency, residual=False)]
        channels = 64
        for stage in range(2, 11):
            stride = 2 if stage in (5, 8) else 1
            next_channels = channels * stride
            layers.append(STGCNBlock(channels, next_channels, adjacency, stride))
            channels = next_channels
        self.gcn = nn.ModuleList(layers)

    def forward(self, x):
        if x.ndim != 5 or x.shape[-2:] != (25, 3) or min(x.shape[:3]) < 1:
            raise ValueError("ST-GCN++ expects nonempty [B, persons, time, 25, 3] input")
        n, m, t, v, c = x.shape
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = self.data_bn(x.view(n * m, v * c, t))
        x = x.view(n, m, v, c, t).permute(0, 1, 3, 4, 2).contiguous()
        x = x.view(n * m, c, t, v)
        for layer in self.gcn:
            x = layer(x)
        return x.reshape((n, m) + x.shape[1:])


def load_encoder(checkpoint: Path = DEFAULT_CHECKPOINT, *, device: str = "cpu"):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing {checkpoint}; run scripts/setup_stgcnpp.py")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("ST-GCN++ checkpoint checksum mismatch")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected_head = {"cls_head.fc_cls.weight", "cls_head.fc_cls.bias"}
    if {key for key in state if not key.startswith("backbone.")} != expected_head:
        raise ValueError("Unexpected ST-GCN++ checkpoint structure")
    model = STGCNPlusPlus()
    model.load_state_dict(
        {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")},
        strict=True,
    )
    return model.eval().requires_grad_(False).to(device)
