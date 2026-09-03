from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cuhkx.limu_bert import DEFAULT_ROOT, load_encoder
from cuhkx.limu_features import (
    DEVICE_DIM,
    IMU_ENCODER,
    PACKED_DIM,
    QUALITY_START,
    LimuFeatureExtractor,
    prepare_windows,
)
from cuhkx.sensor_fusion import LimuSensorProjection, NineAxisLimuEncoder
from cuhkx.stage2_head import SharedCategoryMISTHead, _normalized_feature_tensor


def _rows(times):
    rows = []
    for second in times:
        values = [second, 0, 1, 180, 0, 0, 999, 999, 999, 30, 40, 50, 1, 0, 0, 0]
        stamp = pd.Timestamp("2025-01-01") + pd.to_timedelta(second, unit="s")
        rows.append([str(stamp), "WTC(address)", *values])
    return pd.DataFrame(rows, columns=["time", "device", *[f"value_{i}" for i in range(16)]])


def _packed(batch=2, windows=8):
    data = torch.zeros(batch, windows, 512)
    data[..., :QUALITY_START] = torch.randn(batch, windows, QUALITY_START)
    data[..., QUALITY_START:PACKED_DIM:2] = 1
    data[..., QUALITY_START + 1 : PACKED_DIM : 2] = 0.2
    return data


def test_nine_channel_units_time_locality_and_no_interpolation_across_gaps():
    rows = _rows(np.r_[np.arange(0, 2, 0.1), np.arange(4, 6, 0.1)])
    # Duplicate timestamps must not create extra sensor samples.
    tasks = prepare_windows(pd.concat([rows, rows.iloc[:1]]), 12)
    assert tasks
    indices = {t[0] for t in tasks}
    assert not indices.intersection({4, 5, 6, 7})
    for _, device, samples, pool, quality in tasks:
        assert device == 0 and samples.shape[1] == 9
        assert 2 <= len(samples) <= 120
        np.testing.assert_allclose(samples[:, 2], 9.80665 / 9.8, rtol=1e-6)
        np.testing.assert_allclose(samples[:, 3], np.pi, rtol=1e-6)
        np.testing.assert_allclose(samples[:, 6:9], np.tile([30, 40, 50], (len(samples), 1)))
        assert pool.min() >= 0 and pool.max() < len(samples)
        assert quality[0] > 0 and quality[1] <= 1
    first, last = tasks[0], tasks[-1]
    assert first[2][first[3], 0].mean() < last[2][last[3], 0].mean()


def test_requested_projection_and_missing_device_and_query_weighting():
    torch.manual_seed(11)
    module = LimuSensorProjection(256, dropout=0).eval()
    assert [
        (layer.in_features, layer.out_features)
        for layer in module.projection
        if isinstance(layer, torch.nn.Linear)
    ] == [(72, 128), (128, 256)]
    packed = _packed()
    packed[..., QUALITY_START + 2] = 0  # missing device 1
    query = torch.randn(2, 4, 256)
    output, _, weights = module(packed, query)
    changed = packed.clone()
    changed[..., DEVICE_DIM : 2 * DEVICE_DIM] = 1e3
    torch.testing.assert_close(output, module(changed, query)[0])
    assert (weights[..., 1] == 0).all()
    assert not torch.allclose(weights, module(packed, -query)[2])
    torch.testing.assert_close(output, module(packed, query[:, [3, 0, 2, 1]])[0])
    output.square().mean().backward()
    for name in (
        "magnetic_adapter.magnetic_projection.weight",
        "relevance_query.weight",
        "projection.0.weight",
        "projection.2.weight",
    ):
        grad = dict(module.named_parameters())[name].grad
        assert grad is not None and grad.abs().sum() > 0, name


def test_normalization_preserves_magnetic_values_and_quality():
    data = torch.randn(2, 6, 8, 512).numpy()
    data[:, 4] = _packed().numpy()
    original = data.copy()
    actual = _normalized_feature_tensor(data, device="cpu", imu_encoder=IMU_ENCODER)
    np.testing.assert_array_equal(actual[:, 4].numpy(), original[:, 4])
    np.testing.assert_array_equal(data, original)
    torch.testing.assert_close(actual[:, 0].norm(dim=-1), torch.ones(2, 8))


@pytest.mark.parametrize("category", ["single", "multi", "sequence"])
def test_fusion_trains_magnetic_branch_and_survives_missing_bins(category):
    torch.manual_seed(14)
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
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[1] = False
    mask[1, 4] = True
    text = torch.randn(2, 4, 512)
    if category == "single":
        outputs = [model.forward_classification(category, video, text, mask)]
    elif category == "multi":
        outputs = model.forward_multi(video, text, mask)
    else:
        outputs = [model.forward_sequence(video, text, mask)]
    loss = sum(item.square().mean() for item in outputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.limu_projection.magnetic_adapter.magnetic_projection.weight.grad.abs().sum() > 0
    restored = SharedCategoryMISTHead(**model.config)
    restored.load_state_dict(model.state_dict(), strict=True)


@pytest.mark.skipif(
    not (DEFAULT_ROOT / "installation.json").exists(), reason="Original weights absent"
)
def test_real_nine_axis_encoder_and_cached_magnetic_branch_are_equivalent(tmp_path: Path):
    pretrained = load_encoder("uci")
    model = NineAxisLimuEncoder(pretrained)
    torch.nn.init.normal_(model.magnetic_adapter.magnetic_projection.weight, std=0.05)
    samples = torch.randn(2, 20, 9)
    samples[..., 6:9] *= 50
    output = model(samples)
    expected = model.magnetic_adapter(
        pretrained(samples[..., :6]).mean(dim=1), samples[..., 6:9].mean(dim=1) / 100
    )
    torch.testing.assert_close(output.mean(dim=1), expected)
    output.square().mean().backward()
    assert all(p.grad is None for p in pretrained.parameters())
    assert model.magnetic_adapter.magnetic_projection.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="9"):
        model(samples[..., :6])

    imu = tmp_path / "IMU"
    imu.mkdir()
    _rows(np.arange(0, 2, 0.1)).to_csv(imu / "unit.csv", index=False)
    encoded, available = LimuFeatureExtractor().encode(tmp_path, 8)
    assert available and encoded.shape == (8, 512)
    np.testing.assert_allclose(encoded[:, 72:75], np.tile([0.3, 0.4, 0.5], (8, 1)))
    assert np.ptp(encoded[:, :72], axis=0).max() > 1e-4
    assert not encoded[:, DEVICE_DIM:QUALITY_START].any()
