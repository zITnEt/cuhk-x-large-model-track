"""Verify base_v1 plus the requested 12-channel IMU motion context."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch

from cuhkx.limu_bert import DEFAULT_ROOT, load_encoder
from cuhkx.limu_full_imu import (
    AUX_CHANNELS,
    AUX_DIM,
    CSV_ALIASES,
    DEVICE_DIM,
    EMBED_DIM,
    IMU_ENCODER,
    INERTIAL_CHANNELS,
    PACKED_DIM,
    QUALITY_START,
    RAW_CHANNELS,
    FullImuFeatureExtractor,
    FullImuSensorProjection,
    augment_archive,
    prepare_full_windows,
    read_full_imu_rows,
    validate_packed,
)
from cuhkx.stage2 import STAGE2_MULTIMODAL_MODALITIES
from cuhkx.stage2_head import (
    FEATURE_FORMAT_VERSION,
    FeatureSet,
    SharedCategoryMISTHead,
    _normalized_feature_tensor,
)


def _rows(times=None):
    if times is None:
        times = np.arange(0, 2, 0.1)
    frame = pd.DataFrame(np.zeros((len(times), len(RAW_CHANNELS))), columns=RAW_CHANNELS)
    frame["time"] = [str(pd.Timestamp("2025-01-01") + pd.to_timedelta(t, unit="s")) for t in times]
    frame["device"] = "WTC(test)"
    frame["acc_x"] = times
    frame["acc_z"] = 1
    frame["gyro_x"] = 180
    frame[["mag_x", "mag_y", "mag_z"]] = [30, 40, 50]
    frame[["angle_x", "angle_y", "angle_z"]] = [20, 40, 60]
    frame[["q0", "q1", "q2", "q3"]] = [1, 0, 0, 0]
    frame[["temperature", "battery", "height", "pressure"]] = [25, 75, 100, 100]
    return frame


def _packed(batch=2, windows=8):
    packed = torch.zeros(batch, windows, 512)
    devices = packed[..., :QUALITY_START].reshape(batch, windows, 5, DEVICE_DIM)
    devices[..., : EMBED_DIM + AUX_DIM] = torch.randn(batch, windows, 5, EMBED_DIM + AUX_DIM)
    packed[..., QUALITY_START:PACKED_DIM:2] = 1
    packed[..., QUALITY_START + 1 : PACKED_DIM : 2] = 0.2
    return packed


def test_header_mapping_preserves_barometer_battery_and_optional_fields(tmp_path):
    imu = tmp_path / "IMU"
    imu.mkdir()
    rows = _rows()
    # English export puts height and pressure before version/battery.
    rows["firmware"] = "10080.1.21"
    columns = ["time", "device", *RAW_CHANNELS[:-3], "height", "pressure", "firmware", "battery"]
    english = rows[columns].rename(columns={k: aliases[-1] for k, aliases in CSV_ALIASES.items()})
    english.to_csv(imu / "english.csv", index=False)
    chinese = rows.drop(columns=["height", "pressure"]).rename(
        columns={k: aliases[0] for k, aliases in CSV_ALIASES.items()}
    )
    chinese.to_csv(imu / "chinese.csv", index=False)
    actual = read_full_imu_rows(tmp_path)
    assert actual["battery"].eq(75).all()
    assert actual["height"].isna().sum() == len(rows)
    assert actual["pressure"].dropna().eq(100).all()
    assert actual["firmware"].eq("10080.1.21").all()
    english["UnknownSensor"] = 1
    english.to_csv(imu / "english.csv", index=False)
    with pytest.raises(ValueError, match="Unmapped"):
        read_full_imu_rows(tmp_path)


def test_base_v1_units_requested_motion_context_and_gaps():
    rows = _rows(np.r_[np.arange(0, 2, 0.1), np.arange(4, 6, 0.1)])
    rows["pressure"] = np.nan
    original = rows.copy(deep=True)
    tasks = prepare_full_windows(rows, 12)
    assert tasks and not {t[0] for t in tasks}.intersection({4, 5, 6, 7})
    for _, _, native, pool, quality, aux, mask in tasks:
        assert native.shape[1] == 6 and aux.shape[1] == AUX_DIM == 12
        assert mask.shape[1] == AUX_DIM
        assert len(native) <= 120 and 0 <= pool.min() <= pool.max() < len(native)
        np.testing.assert_allclose(native[:, 2], 9.80665 / 9.8, rtol=1e-6)
        np.testing.assert_allclose(native[:, 3], np.pi, rtol=1e-6)
        np.testing.assert_allclose(
            aux[:, :3],
            np.tile([0.3, 0.4, 0.5], (len(native), 1)),
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            aux[:, 3:6], np.tile(np.asarray([20, 40, 60]) / 180, (len(aux), 1))
        )
        np.testing.assert_allclose(aux[:, 6:10], np.tile([1, 0, 0, 0], (len(aux), 1)))
        np.testing.assert_allclose(aux[:, 10], 0.1)
        assert not aux[:, 11].any() and not mask[:, 11].any()
        assert (mask[:, :11] == 1).all() and quality[0] > 0
    pd.testing.assert_frame_equal(rows, original)


def test_circular_angles_and_antipodal_quaternions_survive_duplicate_times():
    rows = _rows()
    rows["angle_x"] = np.where(np.arange(len(rows)) % 2, -179, 179)
    rows["q0"] = np.where(np.arange(len(rows)) % 2, -1, 1)
    duplicate = rows.iloc[[0]].copy()
    duplicate["q0"] *= -1
    tasks = prepare_full_windows(pd.concat([rows, duplicate]), 8)
    for task in tasks:
        aux = task[5]
        assert (aux[:, 3] > 0.99).all()  # no interpolation through 0 degrees
        np.testing.assert_allclose(np.linalg.norm(aux[:, 6:10], axis=-1), 1)
    flipped = rows.copy()
    flipped[["q0", "q1", "q2", "q3"]] *= -1
    for a, b in zip(prepare_full_windows(rows, 8), prepare_full_windows(flipped, 8), strict=True):
        np.testing.assert_allclose(a[5], b[5])


def test_missing_magnetic_and_orientation_channels_do_not_discard_valid_inertial_samples():
    rows = _rows()
    before = prepare_full_windows(rows, 8)
    rows[["mag_x", "angle_y", "q2", "height", "pressure"]] = np.nan
    after = prepare_full_windows(rows, 8)
    assert len(before) == len(after)
    for original, changed in zip(before, after, strict=True):
        np.testing.assert_array_equal(original[2], changed[2])
        auxiliary, masks = changed[5], changed[6]
        assert np.all(auxiliary[masks == 0] == 0)
        # Any invalid quaternion hides all four components; missing mag X leaves
        # mag Y/Z available, and each Euler coordinate has its own validity.
        assert not masks[:, [0, 4, 6, 7, 8, 9, 10, 11]].any()
        assert masks[:, [1, 2, 3, 5]].all()


def test_auxiliary_residual_can_be_trained_from_cached_means_without_losing_information():
    torch.manual_seed(7)
    module = FullImuSensorProjection(256, 0)
    torch.nn.init.normal_(module.auxiliary_projection.weight, std=0.02)
    values = torch.randn(3, 20, AUX_DIM)
    torch.testing.assert_close(
        module.auxiliary_projection(values).mean(dim=1),
        module.auxiliary_projection(values.mean(dim=1)),
    )


def test_base_v1_uses_existing_pretrained_weights_without_a_native_manifest(tmp_path):
    extractor = FullImuFeatureExtractor()
    assert extractor.contract["model_version"] == "base_v1"
    assert extractor.contract["checkpoint"]["name"] == "uci"
    assert extractor.contract["checkpoint"]["pretrained"] is True
    assert extractor.encoder.embed.lin.weight.shape == (72, 6)
    with pytest.raises(ValueError, match="Choose a checkpoint"):
        FullImuFeatureExtractor(checkpoint="base_v2")
    with pytest.raises(FileNotFoundError, match="not installed"):
        FullImuFeatureExtractor(root=tmp_path / "missing_weights")


def test_real_base_v1_uses_six_inputs_and_matches_the_original_pretrained_checkpoint():
    encoder = load_encoder("uci")
    inputs = torch.randn(2, 20, 6, requires_grad=True)
    outputs = encoder(inputs)
    assert outputs.shape == (2, 20, 72)
    (outputs * torch.randn_like(outputs)).mean().backward()
    assert (inputs.grad.abs().sum(dim=(0, 1)) > 0).all()
    with torch.no_grad():
        changed = inputs.detach().clone()
        changed[..., :3] += 0.5
        assert not torch.allclose(outputs, encoder(changed))
    assert all(p.grad is None for p in encoder.parameters())
    original = torch.load(
        DEFAULT_ROOT / "saved/pretrain_base_uci_20_120/uci.pt",
        map_location="cpu",
        weights_only=True,
    )
    for key, value in encoder.state_dict().items():
        torch.testing.assert_close(value, original["transformer." + key], rtol=0, atol=0)


def test_base_v1_csv_extraction_retains_exact_requested_channels(tmp_path):
    imu = tmp_path / "IMU"
    imu.mkdir()
    rows = _rows()
    rows[["q0", "q1", "q2", "q3"]] = [0.8, 0.2, 0.3, 0.4]
    rows.to_csv(imu / "example.csv", index=False)
    extractor = FullImuFeatureExtractor()
    baseline, available = extractor.encode(tmp_path, 8)
    assert available and baseline.shape == (8, 512)
    validate_packed(baseline)
    used_channels = (*INERTIAL_CHANNELS, *AUX_CHANNELS)
    for channel in used_channels:
        changed = rows.copy()
        changed[channel] += 0.5 if channel.startswith("q") else 3
        changed.to_csv(imu / "example.csv", index=False)
        actual, _ = extractor.encode(tmp_path, 8)
        assert not np.allclose(baseline, actual), channel
        if channel not in INERTIAL_CHANNELS:
            np.testing.assert_array_equal(baseline[:, :72], actual[:, :72])
    for channel in ("temperature", "battery"):
        changed = rows.copy()
        changed[channel] += 3
        changed.to_csv(imu / "example.csv", index=False)
        actual, _ = extractor.encode(tmp_path, 8)
        np.testing.assert_allclose(baseline, actual)
    assert not baseline[:, PACKED_DIM:].any()
    assert not baseline[:, DEVICE_DIM:QUALITY_START].any()


@pytest.mark.parametrize("category", ["single", "multi", "sequence"])
def test_full_imu_fusion_gradients_gating_normalization_and_checkpoint_roundtrip(category):
    torch.manual_seed(22)
    model = SharedCategoryMISTHead(
        512,
        6,
        hidden_dimension=16,
        sensor_modalities=2,
        temporal_encoder_layers=0,
        iterations=1,
        dropout=0,
        imu_encoder=IMU_ENCODER,
    )
    video = torch.randn(2, 6, 8, 512)
    video[:, 4] = _packed()
    video[:, 4, :2] = 0
    text = torch.randn(2, 4, 512)
    mask = torch.ones(2, 6, dtype=torch.bool)
    if category == "single":
        outputs = [model.forward_classification(category, video, text, mask)]
    elif category == "multi":
        outputs = model.forward_multi(video, text, mask)
    else:
        outputs = [model.forward_sequence(video, text, mask)]
    sum(x.square().mean() for x in outputs).backward()
    grad = model.limu_projection.auxiliary_projection.weight.grad
    assert torch.isfinite(grad).all() and (grad.abs().sum(dim=0) > 0).all()
    restored = SharedCategoryMISTHead(**model.config)
    restored.load_state_dict(model.state_dict(), strict=True)
    normalized = _normalized_feature_tensor(video.numpy(), device="cpu", imu_encoder=IMU_ENCODER)
    torch.testing.assert_close(normalized[:, 4], video[:, 4])
    assert not hasattr(model.limu_projection, "magnetic_adapter")


def test_projection_shape_masks_and_query_invariance():
    torch.manual_seed(15)
    module = FullImuSensorProjection(256, 0).eval()
    torch.nn.init.normal_(module.auxiliary_projection.weight, std=0.02)
    assert [
        (x.in_features, x.out_features) for x in module.projection if isinstance(x, torch.nn.Linear)
    ] == [(72, 128), (128, 256)]
    assert module.auxiliary_projection.in_features == 12
    assert module.auxiliary_projection.out_features == 72
    packed = _packed()
    packed[..., QUALITY_START + 2] = 0
    query = torch.randn(2, 4, 256)
    output, _, weights = module(packed, query)
    changed = packed.clone()
    changed[..., DEVICE_DIM : 2 * DEVICE_DIM] = 1000
    torch.testing.assert_close(output, module(changed, query)[0])
    torch.testing.assert_close(output, module(packed, query[:, [2, 1, 0, 3]])[0])
    assert (weights[..., 1] == 0).all()
    bad = packed.numpy().copy()
    bad[..., -1] = 1
    with pytest.raises(ValueError, match="padding"):
        validate_packed(bad)


def test_archive_migration_loads_new_contract_and_preserves_other_modalities(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from cuhkx import limu_full_imu

    monkeypatch.setattr(limu_full_imu, "discover_dataset", lambda _: SimpleNamespace(root=tmp_path))
    imu = tmp_path / "sensors/LMT_(IMU,Radar,Skeleton)/Training/example/IMU"
    imu.mkdir(parents=True)
    _rows().drop(columns=["height", "pressure"]).to_csv(imu / "sample.csv", index=False)
    source = tmp_path / "source.npz"
    output = tmp_path / "full_imu.npz"
    rng = np.random.default_rng(42)
    arrays = {
        "format_version": np.asarray(FEATURE_FORMAT_VERSION),
        "split": np.asarray("train"),
        "modalities": np.asarray(STAGE2_MULTIMODAL_MODALITIES),
        "video": rng.normal(size=(2, 6, 64, 512)).astype(np.float16),
        "modality_mask": np.ones((2, 6), dtype=bool),
        "windows": np.asarray(64),
        "default_windows": np.asarray(64),
        "temporal_windows": np.asarray(64),
        "window_counts": np.full(2, 64),
        "paths": np.asarray(["example", "example"]),
        "qa_ids": np.asarray(["1", "2"]),
        "categories": np.asarray(["single", "multi"]),
        "answers": np.asarray(["A", "AB"]),
        "text": np.ones((2, 4, 512)),
        "multi_text": np.ones((2, 15, 512)),
        "sequence_text": np.ones((2, 24, 512)),
        "option_mask": np.ones((2, 4), dtype=bool),
        "targets": np.eye(4)[:2],
    }
    np.savez_compressed(source, **arrays)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    augment_archive(source, output)
    features = FeatureSet.load(output)
    assert features.imu_encoder == IMU_ENCODER
    assert json.loads(features.imu_contract)["model_version"] == "base_v1"
    np.testing.assert_array_equal(
        features.video[:, [0, 1, 2, 3, 5]], arrays["video"][:, [0, 1, 2, 3, 5]]
    )
    np.testing.assert_array_equal(features.video[0, 4], features.video[1, 4])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    assert len(list((tmp_path / "full_imu_units").glob("*.npz"))) == 1
    with pytest.raises(ValueError, match="never overwritten"):
        augment_archive(source, output)
    with np.load(output, allow_pickle=False) as saved:
        corrupted = {k: saved[k] for k in saved.files}
    corrupted["video"][0, 4, 0, -1] = 1
    np.savez_compressed(tmp_path / "corrupted.npz", **corrupted)
    with pytest.raises(ValueError, match="padding"):
        FeatureSet.load(tmp_path / "corrupted.npz")
    corrupted["video"][0, 4, 0, -1] = 0
    corrupted["imu_encoder"] = np.asarray("original_limu_bert_base_v2_full_imu_v1")
    np.savez_compressed(tmp_path / "superseded_base_v2.npz", **corrupted)
    with pytest.raises(ValueError, match="Unsupported cached IMU encoder"):
        FeatureSet.load(tmp_path / "superseded_base_v2.npz")
