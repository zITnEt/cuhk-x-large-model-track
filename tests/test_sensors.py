import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import cuhkx.sensors as sensors_module
from cuhkx.radar import (
    RADAR_ENCODER,
    RADAR_PACKED_DIMENSION,
    RADAR_QUALITY_INDEX,
    WAVE2BODY_PACKED_DIMENSION,
    WAVE2BODY_QUALITY_INDEX,
    WAVE2BODY_RADAR_ENCODER,
    Wave2BodyRadarEncoder,
    encode_radar,
    encode_wave2body_radar,
    radar_contract,
)
from cuhkx.sensors import augment_feature_archive, encode_imu, encode_skeleton, sensor_unit_path
from cuhkx.stage2 import (
    MULTI_COMBINATIONS,
    SEQUENCE_PERMUTATIONS,
    STAGE2_MULTIMODAL_MODALITIES,
    STAGE2_RADAR_MODALITIES,
)
from cuhkx.stage2_head import (
    FEATURE_FORMAT_VERSION,
    FeatureSet,
    SharedCategoryMISTHead,
    _load_saved_shared_head,
    _modality_dropout,
)


def test_sensor_unit_path_mirrors_train_and_trims_test_video_path() -> None:
    root = Path("sensors")
    assert sensor_unit_path(root, "HAU/user1/1-1-1", "train") == (
        root / "Training" / "HAU" / "user1" / "1-1-1"
    )
    assert (
        sensor_unit_path(
            root,
            "large_model_track_test/LM_test_0001/Depth/Depth.mp4",
            "test",
        )
        == root / "Testing" / "large_model_track_test" / "LM_test_0001"
    )


def test_imu_encoder_synchronizes_devices_and_marks_presence(tmp_path: Path) -> None:
    imu_dir = tmp_path / "IMU"
    imu_dir.mkdir()
    columns = ["time", "device", *[f"value_{index}" for index in range(19)]]
    rows = []
    for device in ("WTC", "WTLA"):
        for second in range(3):
            values = [0.1, 0.2, 1.0, 1.0, 2.0, 3.0, *([0.0] * 6), 1.0, 0.0, 0.0, 0.0]
            rows.append([f"2025-01-01 00:00:0{second}", f"{device}(address)", *values, 0, 0, 0])
    pd.DataFrame(rows, columns=columns).to_csv(imu_dir / "sample.csv", index=False)

    encoded, available = encode_imu(tmp_path, windows=5)

    assert available
    assert encoded.shape == (5, 512)
    np.testing.assert_array_equal(encoded[:, 60:65], [[1, 1, 0, 0, 0]] * 5)
    assert np.isfinite(encoded).all()


def test_skeleton_encoder_is_translation_invariant(tmp_path: Path) -> None:
    predictions = tmp_path / "Skeleton" / "predictions"
    predictions.mkdir(parents=True)
    base = np.arange(51, dtype=np.float32).reshape(17, 3) / 10
    for frame in range(3):
        pose = base + np.asarray([100.0 + frame, -50.0, 20.0])
        payload = [{"keypoints": pose.tolist(), "keypoint_scores": [0.9] * 17}]
        (predictions / f"frame_{frame:03}.json").write_text(json.dumps(payload))

    encoded, available = encode_skeleton(tmp_path, windows=5)

    assert available
    assert encoded.shape == (5, 512)
    np.testing.assert_allclose(encoded[:, :3], 0.0, atol=1e-6)
    assert np.isfinite(encoded).all()


def _write_sparse_radar(unit: Path) -> None:
    radar_dir = unit / "Radar"
    radar_dir.mkdir(parents=True)
    rows = []
    for frame, second in ((0, 0), (1, 1), (4, 4)):
        for detection in range(2):
            rows.append(
                {
                    "timestamp": f"2025-01-01 00:00:0{second}.000",
                    "frame": frame,
                    "DetObj#": detection,
                    "x": -0.2 + 0.4 * detection,
                    "y": 1.0 + frame * 0.1,
                    "z": 0.3,
                    "v": -0.5 + detection,
                    "snr": 120 + detection,
                    "noise": 500 + detection,
                }
            )
    pd.DataFrame(rows).to_csv(radar_dir / "Radar.csv", index=False)


def test_radar_encoder_emits_versioned_packed_windows_and_explicit_gaps(
    tmp_path: Path,
) -> None:
    _write_sparse_radar(tmp_path)

    encoded, window_mask, available = encode_radar(tmp_path, windows=5, context_frames=1)

    assert available
    assert encoded.shape == (5, 512)
    np.testing.assert_array_equal(window_mask, [True, True, False, False, True])
    np.testing.assert_array_equal(encoded[:, RADAR_QUALITY_INDEX] > 0, window_mask)
    assert np.all(encoded[~window_mask] == 0)
    assert np.all(encoded[:, RADAR_PACKED_DIMENSION:] == 0)
    assert np.isfinite(encoded).all()
    assert np.all((encoded[:, RADAR_QUALITY_INDEX] >= 0) & (encoded[:, RADAR_QUALITY_INDEX] <= 1))


def test_radar_archive_contract_round_trip(tmp_path: Path) -> None:
    _write_sparse_radar(tmp_path)
    radar, radar_mask, available = encode_radar(tmp_path, windows=5, context_frames=1)
    video = np.zeros((1, len(STAGE2_RADAR_MODALITIES), 5, 512), dtype=np.float32)
    video[0, -1] = radar
    modality_mask = np.zeros((1, len(STAGE2_RADAR_MODALITIES)), dtype=bool)
    modality_mask[0, 0] = True
    modality_mask[0, -1] = available
    path = tmp_path / "radar_features.npz"
    np.savez_compressed(
        path,
        format_version=np.asarray(FEATURE_FORMAT_VERSION),
        windows=np.asarray(5),
        window_counts=np.asarray([5]),
        default_windows=np.asarray(5),
        temporal_windows=np.asarray(5),
        modalities=np.asarray(STAGE2_RADAR_MODALITIES),
        qa_ids=np.asarray(["q1"]),
        paths=np.asarray(["HAU/user1/clip"]),
        categories=np.asarray(["single"]),
        answers=np.asarray(["A"]),
        video=video,
        modality_mask=modality_mask,
        text=np.zeros((1, 4, 512), dtype=np.float32),
        multi_text=np.zeros((1, len(MULTI_COMBINATIONS), 512), dtype=np.float32),
        sequence_text=np.zeros((1, len(SEQUENCE_PERMUTATIONS), 512), dtype=np.float32),
        option_mask=np.ones((1, 4), dtype=bool),
        targets=np.asarray([[1, 0, 0, 0]], dtype=np.float32),
        radar_encoder=np.asarray(RADAR_ENCODER),
        radar_contract=np.asarray(radar_contract(context_frames=1)),
        radar_window_mask=radar_mask[None],
    )

    loaded = FeatureSet.load(path)

    assert loaded.modalities == STAGE2_RADAR_MODALITIES
    assert loaded.radar_encoder == RADAR_ENCODER
    np.testing.assert_array_equal(loaded.radar_window_mask, radar_mask[None])


def test_radar_augmentation_appends_to_existing_six_stream_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_root = tmp_path / "dataset"
    unit = (
        dataset_root
        / "sensors"
        / "LMT_(IMU,Radar,Skeleton)"
        / "Training"
        / "HAU"
        / "user1"
        / "clip"
    )
    _write_sparse_radar(unit)
    source = tmp_path / "six_stream.npz"
    np.savez_compressed(
        source,
        split=np.asarray("train"),
        modalities=np.asarray(STAGE2_MULTIMODAL_MODALITIES),
        paths=np.asarray(["HAU/user1/clip"]),
        window_counts=np.asarray([5]),
        video=np.zeros((1, 6, 5, 512), dtype=np.float16),
        modality_mask=np.ones((1, 6), dtype=bool),
    )
    monkeypatch.setattr(
        sensors_module,
        "discover_dataset",
        lambda data_dir: SimpleNamespace(root=dataset_root),
    )
    output = tmp_path / "seven_stream.npz"

    augment_feature_archive(source, output, radar=True, workers=1)

    with np.load(output, allow_pickle=False) as archive:
        assert tuple(archive["modalities"].astype(str)) == STAGE2_RADAR_MODALITIES
        assert archive["video"].shape == (1, 7, 5, 512)
        assert archive["modality_mask"][0, -1]
        assert archive["radar_window_mask"].shape == (1, 5)
        assert str(archive["radar_encoder"].item()) == RADAR_ENCODER


def test_wave2body_adapter_loads_frozen_official_interface(tmp_path: Path) -> None:
    import torch

    source = tmp_path / "Wave2Body"
    package = source / "wave2body" / "models" / "mmwave_tokenizer"
    package.mkdir(parents=True)
    (source / "wave2body" / "__init__.py").write_text("")
    (source / "wave2body" / "models" / "__init__.py").write_text("")
    (package / "models.py").write_text("# source identity for the adapter contract\n")
    (package / "__init__.py").write_text(
        """
import torch
from torch import nn

class FakeTokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(128))

    def encode_tokens(self, points):
        batch = points.shape[0]
        scale = points.abs().mean(dim=(1, 2))
        tokens = scale[:, None, None] * self.weight[None, None, :]
        tokens = tokens.expand(batch, 96, 128)
        valid = torch.ones((batch, 96), dtype=torch.bool, device=points.device)
        support = torch.ones((batch, 96), dtype=points.dtype, device=points.device)
        return {"token_embeddings": tokens, "valid_mask": valid, "support_counts": support}

def create_mmwave_tokenizer(config):
    return FakeTokenizer()
""".strip()
    )
    checkpoint = tmp_path / "wave2body.pth"
    torch.save(
        {
            "config": {"mmwave_tokenizer": {"input_channels": 4, "latent_dim": 128}},
            "mmwave_tokenizer_state_dict": {"weight": torch.ones(128)},
        },
        checkpoint,
    )
    _write_sparse_radar(tmp_path)

    try:
        encoder = Wave2BodyRadarEncoder(source, checkpoint, device="cpu")
        encoded, window_mask, available = encode_wave2body_radar(
            tmp_path, windows=5, encoder=encoder, context_frames=1
        )
    finally:
        for name in tuple(sys.modules):
            if name == "wave2body" or name.startswith("wave2body."):
                sys.modules.pop(name)

    assert available
    np.testing.assert_array_equal(window_mask, [True, True, False, False, True])
    assert np.all(encoded[window_mask, :128] > 0)
    assert np.all(encoded[:, WAVE2BODY_PACKED_DIMENSION:] == 0)
    contract = json.loads(encoder.contract)
    assert contract["encoder"] == WAVE2BODY_RADAR_ENCODER
    assert contract["checkpoint_sha256"]


@pytest.mark.parametrize(
    ("radar_encoder", "packed_dimension", "quality_index"),
    [
        (RADAR_ENCODER, RADAR_PACKED_DIMENSION, RADAR_QUALITY_INDEX),
        (
            WAVE2BODY_RADAR_ENCODER,
            WAVE2BODY_PACKED_DIMENSION,
            WAVE2BODY_QUALITY_INDEX,
        ),
    ],
)
def test_radar_fusion_uses_quality_and_masks_invalid_windows(
    radar_encoder: str,
    packed_dimension: int,
    quality_index: int,
) -> None:
    import torch

    torch.manual_seed(6)
    model = SharedCategoryMISTHead(
        input_dimension=512,
        modalities=7,
        hidden_dimension=16,
        heads=4,
        iterations=1,
        dropout=0.0,
        sensor_modalities=3,
        radar_encoder=radar_encoder,
    ).eval()
    video = torch.randn(2, 7, 5, 512)
    video[:, -1] = 0
    video[:, -1, (1, 3), :packed_dimension] = torch.randn(2, 2, packed_dimension)
    video[:, -1, 1, quality_index] = 0.25
    video[:, -1, 3, quality_index] = 0.75
    text = torch.randn(2, 4, 512)
    modality_mask = torch.ones(2, 7, dtype=torch.bool)
    changed = video.clone()
    changed[:, -1, (0, 2, 4), :packed_dimension] = torch.randn(2, 3, packed_dimension) * 100
    changed[:, -1, (0, 2, 4), quality_index] = 0

    with torch.no_grad():
        _, query, memory, weights = model._encode(video, text, modality_mask, return_weights=True)
        _, changed_query, changed_memory, changed_weights = model._encode(
            changed, text, modality_mask, return_weights=True
        )

    expected = torch.tensor([0.0, 0.25, 0.0, 0.75, 0.0]).expand(2, -1)
    torch.testing.assert_close(weights[:, -1], expected)
    torch.testing.assert_close(changed_weights[:, -1], expected)
    assert not memory[:, -1, (0, 2, 4)].any()
    assert not changed_memory[:, -1, (0, 2, 4)].any()
    torch.testing.assert_close(query, changed_query)


def test_sensor_specific_projections_and_modality_dropout() -> None:
    import torch

    torch.manual_seed(4)
    model = SharedCategoryMISTHead(
        input_dimension=8,
        modalities=6,
        hidden_dimension=16,
        heads=4,
        iterations=1,
        dropout=0.0,
        sensor_modalities=2,
    )
    video = torch.randn(3, 6, 5, 8)
    text = torch.randn(3, 4, 8)
    mask = torch.tensor(
        [[True, True, True, True, True, True], [True, False, False, False, False, True]] * 2
    )[:3]
    dropped = _modality_dropout(mask, probability=0.99)
    logits = model.forward_classification("single", video, text, dropped)

    assert logits.shape == (3, 4)
    assert len(model.sensor_projections) == 2
    assert dropped.any(dim=1).all()
    assert not (dropped & ~mask).any()


def _sensor_model() -> SharedCategoryMISTHead:
    return SharedCategoryMISTHead(
        input_dimension=8,
        modalities=6,
        hidden_dimension=16,
        heads=4,
        iterations=2,
        dropout=0.0,
        sensor_modalities=2,
    )


def test_shared_sensor_model_has_no_window_temporal_encoders() -> None:
    model = _sensor_model().eval()
    assert not hasattr(model, "temporal_encoder")
    assert not hasattr(model, "sensor_temporal_encoders")
    assert model.config["temporal_encoder_layers"] == 0
    assert model.config["visual_temporal_encoder"] == "none"
    assert not any("temporal_encoder" in name for name in model.state_dict())


@pytest.mark.parametrize("sensor_index", [0, 1])
def test_sensor_memory_gradients_only_update_selected_projection(sensor_index: int) -> None:
    import torch

    model = _sensor_model()
    memory = model._encode(
        torch.randn(2, 6, 5, 8), torch.randn(2, 4, 8), torch.ones(2, 6, dtype=torch.bool)
    )[2]
    memory[:, 4 + sensor_index, 0, 0].sum().backward()
    for index, projection in enumerate(model.sensor_projections):
        gradient = projection.weight.grad
        has_gradient = gradient is not None and torch.count_nonzero(gradient).item() > 0
        assert has_gradient == (index == sensor_index)
    assert all(
        projection.weight.grad is None
        or torch.count_nonzero(projection.weight.grad).item() == 0
        for projection in model.visual_projections
    )


@pytest.mark.parametrize(
    "category", ["single", "emotion", "combination", "object_interaction", "multi", "sequence"]
)
def test_all_categories_train_window_projections_and_the_same_query_decoder(category: str) -> None:
    import torch

    torch.manual_seed(9)
    model = _sensor_model()
    video, text = torch.randn(2, 6, 5, 8), torch.randn(2, 4, 8)
    mask = torch.ones(2, 6, dtype=torch.bool)
    if category == "multi":
        logits, cardinality = model.forward_multi(video, text, mask)
        loss = logits.square().mean() + cardinality.square().mean()
    elif category == "sequence":
        loss = model.forward_sequence(video, text, mask).square().mean()
    else:
        loss = model.forward_classification(category, video, text, mask).square().mean()
    loss.backward()

    for projection in [*model.visual_projections, *model.sensor_projections]:
        gradient = projection.weight.grad
        assert gradient is not None and torch.count_nonzero(gradient).item() > 0
    assert len(model.query_decoder) == 2
    for block in model.query_decoder:
        gradient = block.cross_attention.in_proj_weight.grad
        assert gradient is not None and torch.count_nonzero(gradient).item() > 0


@pytest.mark.parametrize("visual_modalities", [0, 4])
def test_per_window_projections_preserve_missing_modality_masks(
    visual_modalities: int,
) -> None:
    import torch

    modalities = visual_modalities + 2
    model = SharedCategoryMISTHead(
        8, modalities, hidden_dimension=16, sensor_modalities=2, dropout=0.0
    ).eval()
    video, text = torch.randn(3, modalities, 5, 8), torch.randn(3, 4, 8)
    mask = torch.zeros(3, modalities, dtype=torch.bool)
    mask[0, -1] = True  # Only skeleton.
    mask[1, -2] = True  # Only IMU.
    mask[2, 0] = True  # Visual-only, or IMU-only when no visuals are configured.
    changed = video.clone()
    changed[~mask] = torch.randn_like(changed[~mask]) * 100
    with torch.no_grad():
        _, query, memory = model._encode(video, text, mask)
        _, changed_query, changed_memory = model._encode(changed, text, mask)
    assert torch.isfinite(query).all()
    assert not memory[~mask].any()
    torch.testing.assert_close(query, changed_query)
    torch.testing.assert_close(memory, changed_memory)


def test_no_temporal_shared_head_checkpoint_round_trip(tmp_path: Path) -> None:
    import torch

    model = SharedCategoryMISTHead(**_sensor_model().config).eval()
    path = tmp_path / "no_temporal_shared_head.pt"
    torch.save(
        {
            "decoder": "shared_category_mist",
            "architecture": model.config,
            "state_dict": model.state_dict(),
        },
        path,
    )
    restored = _load_saved_shared_head(torch.load(path, weights_only=True))
    video, text = torch.randn(2, 6, 5, 8), torch.randn(2, 4, 8)
    mask = torch.ones(2, 6, dtype=torch.bool)
    with torch.no_grad():
        for category in ("single", "emotion", "combination", "object_interaction"):
            torch.testing.assert_close(
                model.forward_classification(category, video, text, mask),
                restored.forward_classification(category, video, text, mask),
            )
        torch.testing.assert_close(
            model.forward_multi(video, text, mask), restored.forward_multi(video, text, mask)
        )
        torch.testing.assert_close(
            model.forward_sequence(video, text, mask), restored.forward_sequence(video, text, mask)
        )


def test_temporal_encoder_weights_are_not_silently_loaded() -> None:
    import torch

    model = _sensor_model()
    legacy_state = dict(model.state_dict())
    legacy_state["sensor_temporal_encoders.0.encoder.fake"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        _load_saved_shared_head(
            {
                "decoder": "shared_category_mist",
                "architecture": model.config,
                "state_dict": legacy_state,
            }
        )
