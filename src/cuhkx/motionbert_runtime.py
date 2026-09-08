"""Read-only baseline arrays with explicit MotionBERT sidecars and batch streaming."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .motionbert import ENCODER
from .motionbert_batch import MotionBatch
from .stage2_head import _normalized_feature_tensor as tensor_normalize


def load_features(data_project, output, split="train"):
    import holdout_streaming as streaming

    from . import stage2_head as stage

    baseline = Path(data_project) / f"artifacts/features/stage2_{split}_hierarchical_aux12_v2.npz"
    campaign = Path(data_project) / "artifacts/models/format31_holdout_20260907"
    manifest = json.loads((campaign / "manifest.json").read_text())
    existing = campaign / "streaming_cache" / manifest["features_sha256"]
    original_raw = streaming.raw_array
    original_bank = streaming.normalized_bank
    original_load = stage.FeatureSet.load
    original_normalize = stage._normalized_feature_tensor
    original_methods = {
        k: getattr(stage.SharedCategoryMISTHead, k)
        for k in ("forward_classification", "forward_multi", "forward_sequence")
    }

    def raw(archive, name, destination):
        source = existing / f"raw-{name}.npy"
        if split == "train" and source.exists():
            return np.load(source, mmap_mode="c").view(streaming.MappedArray)
        return original_raw(archive, name, destination)

    def bank(values, device, imu_encoder, original, cache):
        identity = (
            f"{Path(values.filename).name}:{tuple(values.shape)}:{imu_encoder}:gpu-normalize-v1"
        )
        key = hashlib.sha256(identity.encode()).hexdigest()[:24]
        source = existing / f"normalized-{key}.npy"
        if split == "train" and source.exists():
            return streaming.FeatureBank(np.load(source, mmap_mode="r"), device)
        return original_bank(values, device, imu_encoder, original, cache)

    streaming.raw_array, streaming.normalized_bank = raw, bank
    try:
        streaming.install_streaming(
            Path(output) / split, {"features_sha256": manifest["features_sha256"]}
        )
        features = stage.FeatureSet.load(baseline)
    finally:
        streaming.raw_array, streaming.normalized_bank = original_raw, original_bank
        stage.FeatureSet.load = original_load
        stage._normalized_feature_tensor = original_normalize
        for name, method in original_methods.items():
            setattr(stage.SharedCategoryMISTHead, name, method)
    overlay = Path(output) / "motionbert" / f"{split}_features.npz"
    with np.load(overlay, allow_pickle=False) as archive:
        if str(archive["encoder"].item()) != ENCODER:
            raise ValueError("This experiment requires MotionBERT; ST-GCN++ fallback forbidden")
        if not np.array_equal(features.qa_ids, archive["qa_ids"]):
            raise ValueError("MotionBERT overlay row identity mismatch")
        motion, depth, valid = (archive[k] for k in ("motion", "depth", "valid"))
        skeleton_contract = str(archive["contract"].item())
    if (motion.shape, depth.shape, valid.shape) != (
        (len(features.qa_ids), 64, 512),
        (len(features.qa_ids), 64, 68),
        (len(features.qa_ids), 64),
    ):
        raise ValueError("MotionBERT overlay shape mismatch")
    if not np.isfinite(motion).all() or not np.isfinite(depth).all():
        raise ValueError("Nonfinite MotionBERT sidecar")
    if np.any(motion[~valid] != 0) or np.any(depth[~valid] != 0):
        raise ValueError("Missing bins must have zero features")
    features = replace(features, skeleton_encoder=ENCODER, skeleton_contract=skeleton_contract)
    features.modality_mask[:, 5] = valid.any(1)

    class MotionBank(streaming.FeatureBank):
        def __init__(self, base, indices=None):
            self.base = base
            super().__init__(base.array, base.device, indices)

        def __getitem__(self, index):
            if isinstance(index, torch.Tensor):
                index = index.cpu().numpy()
            return MotionBank(self.base, self.indices[index])

        def materialize(self):
            values = torch.tensor(np.asarray(self.array[self.indices]), device=self.device)
            mb = torch.tensor(motion[self.indices], device=self.device)
            values[:, 5] = torch.nn.functional.normalize(mb, dim=-1)
            return MotionBatch(
                values,
                torch.tensor(depth[self.indices], device=self.device),
                torch.tensor(valid[self.indices], device=self.device),
            )

    def normalize(values, *, device, imu_encoder="handcrafted"):
        # bank_normalize closes over original baseline normalization. No recursive patching.
        if isinstance(values, np.memmap):
            base = bank(
                values, device, imu_encoder, tensor_normalize, Path(output) / split / "normalized"
            )
            return MotionBank(base) if values is features.video else base
        return tensor_normalize(values, device=device, imu_encoder=imu_encoder)

    (Path(output) / split / "normalized").mkdir(parents=True, exist_ok=True)
    return replace(features, motion_normalize=normalize, motion_overlay=str(overlay))


def install_for(features):
    import holdout_streaming as streaming

    from . import stage2_head as stage

    stage._normalized_feature_tensor = features.motion_normalize
    for name in ("forward_classification", "forward_multi", "forward_sequence", "_encode"):
        method = getattr(stage.SharedCategoryMISTHead, name)
        if not getattr(method, "_motion_materialized", False):
            wrapped = streaming.materialized_call(method)
            wrapped._motion_materialized = True
            setattr(stage.SharedCategoryMISTHead, name, wrapped)
