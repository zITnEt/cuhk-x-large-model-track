"""Pinned official full MotionBERT, frozen XY/confidence feature extraction.

Upstream Apache-2.0 source is in vendor/motionbert; only its DropPath import
was changed to a relative import. No architecture or tensor operations changed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .vendor.motionbert.dstformer import DSTformer

ENCODER = "motionbert_h36m17_xyconf_zaux_v1"
REVISION = "705d3a95354db8bdb696b3492e47a3b5537174ff"
HF_REVISION = "370a9196aa3c89198b134c82476143b01c0fb32c"
CHECKPOINT_SHA256 = "02a9ee017e5c9d688b5dd41e0055bddb75b6eee7f5eed326a8cdc6e5bf08eaf8"
CHECKPOINT_URL = (
    f"https://huggingface.co/walterzhu/MotionBERT/resolve/{HF_REVISION}/"
    "checkpoint/pretrain/MB_release/latest_epoch.bin"
)
CONFIG = dict(
    dim_in=3,
    dim_out=3,
    dim_feat=512,
    dim_rep=512,
    depth=5,
    num_heads=8,
    mlp_ratio=2,
    num_joints=17,
    maxlen=243,
    att_fuse=True,
)
JOINT_NAMES = (
    "pelvis",
    "right_hip",
    "right_knee",
    "right_ankle",
    "left_hip",
    "left_knee",
    "left_ankle",
    "spine",
    "thorax",
    "neck_nose",
    "head",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
)
H36M_MAPPING = tuple(range(17))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_checkpoint(path):
    import requests

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if sha256(path) != CHECKPOINT_SHA256:
            raise ValueError("Existing MotionBERT checkpoint checksum differs")
        return path
    temporary = path.with_suffix(".download")
    with requests.get(CHECKPOINT_URL, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with temporary.open("wb") as stream:
            for block in response.iter_content(1024 * 1024):
                stream.write(block)
    if sha256(temporary) != CHECKPOINT_SHA256:
        raise ValueError("Downloaded MotionBERT checkpoint checksum differs")
    temporary.replace(path)
    return path


def load_encoder(path, device="cpu"):
    if sha256(path) != CHECKPOINT_SHA256:
        raise ValueError("MotionBERT checkpoint checksum differs")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model_pos"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model = DSTformer(**CONFIG)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)
