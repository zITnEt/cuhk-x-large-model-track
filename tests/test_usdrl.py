import json

import numpy as np
import pytest
import torch

from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.limu_features import IMU_ENCODER
from cuhkx.stage2_head import FeatureSet, subject_cross_validation_masks
from cuhkx.usdrl import EMBED_DIM, SKELETON_ENCODER, build_backbone, load_encoder, temporal_features
from cuhkx.usdrl_features import validate_native_cache


def head():
    return SharedCategoryMISTHead(
        512,
        6,
        hidden_dimension=16,
        heads=4,
        iterations=1,
        dropout=0,
        temporal_encoder_layers=0,
        sensor_modalities=2,
        imu_encoder=IMU_ENCODER,
        skeleton_encoder=SKELETON_ENCODER,
        sequence_decoder="ctc",
    )


def test_native_temporal_features_and_frozen_checksum(tmp_path):
    model = build_backbone().eval()
    path = tmp_path / "encoder.pt"
    torch.save({"backbone_state": model.state_dict()}, path)
    import hashlib

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "encoder": SKELETON_ENCODER,
                "upstream_revision": "0b4d60c3430a6e777eda85790c29c1bc0cbfbe98",
                "checkpoint_sha256": digest,
            }
        )
    )
    loaded = load_encoder(path)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    output = temporal_features(loaded, torch.randn(1, 3, 64, 25, 2))
    assert output.shape == (1, 64, EMBED_DIM)
    path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_encoder(path)


def test_head_requires_and_uses_native_usdrl_features():
    model = head()
    video = torch.randn(2, 6, 64, 512)
    vjepa = torch.randn(2, 4, 32, 1024)
    text = torch.randn(2, 4, 512)
    mask = torch.ones(2, 6, dtype=torch.bool)
    with pytest.raises(ValueError, match="native temporal"):
        model.forward_sequence(video, text, mask, vjepa_video=vjepa)
    skeleton = torch.randn(2, 64, EMBED_DIM)
    result = model.forward_sequence(video, text, mask, vjepa_video=vjepa, skeleton_video=skeleton)
    assert result.shape == (2, 64, 5)
    result.square().mean().backward()
    assert model.skeleton_projection[1].weight.grad is not None


def test_feature_contract_and_five_subject_folds(tmp_path):
    rows = 10
    video = np.zeros((rows, 6, 64, 512), dtype=np.float32)
    native = np.zeros((rows, 64, EMBED_DIM), dtype=np.float16)
    native[:, :4] = 1
    video[:, 5, :4, 0] = 1
    mask = np.ones((rows, 6), dtype=bool)
    contract = {
        "encoder": SKELETON_ENCODER,
        "embedding_dimension": EMBED_DIM,
        "checkpoint_sha256": "abc",
        "frozen": True,
    }
    data = {"skeleton_video": native, "skeleton_contract": np.asarray(json.dumps(contract))}
    checked = validate_native_cache(data, video, mask, np.full(rows, 64))
    np.testing.assert_array_equal(checked, native.astype(np.float32))
    paths = np.asarray([f"train/user{i}/recording" for i in range(rows)])
    folds = subject_cross_validation_masks(paths, folds=5, seed=42)
    np.testing.assert_array_equal(np.stack(folds).sum(0), np.ones(rows))


def test_feature_loader_rejects_uncontracted_native_array(tmp_path):
    # The base loader must not silently accept native arrays under another encoder tag.
    source = tmp_path / "minimal.npz"
    np.savez(
        source,
        format_version=7,
        modalities=np.asarray([]),
        skeleton_video=np.zeros((1, 64, EMBED_DIM), dtype=np.float16),
    )
    with pytest.raises(ValueError):
        FeatureSet.load(source)
