import importlib.util
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

from cuhkx.stage2_head import _normalized_feature_tensor

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/holdout_streaming.py"
spec = importlib.util.spec_from_file_location("holdout_streaming", SCRIPT)
streaming = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = streaming
spec.loader.exec_module(streaming)


def test_archive_mapping_is_exact_and_no_copy(tmp_path):
    values = np.random.default_rng(42).normal(size=(35, 6, 4, 16)).astype(np.float16)
    source = tmp_path / "source.npz"
    np.savez_compressed(source, video=values)
    with zipfile.ZipFile(source) as archive:
        mapped = streaming.raw_array(archive, "video", tmp_path / "raw.npy")
    assert isinstance(mapped, np.memmap)
    assert mapped.astype(np.float32) is mapped
    np.testing.assert_array_equal(mapped, values.astype(np.float32))
    mapped[1] = mapped[0]  # The real loader fills missing V-JEPA rows by recording.
    np.testing.assert_array_equal(mapped[1], mapped[0])


def test_normalization_lazy_category_slices_and_gradients(tmp_path):
    values = np.random.default_rng(2).normal(size=(35, 6, 4, 16)).astype(np.float32)
    raw = tmp_path / "raw.npy"
    np.save(raw, values)
    mapped = np.load(raw, mmap_mode="r")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full = _normalized_feature_tensor(values, device=device)
    bank = streaming.normalized_bank(
        mapped, device, "handcrafted", _normalized_feature_tensor, tmp_path
    )
    category = bank[torch.tensor([30, 4, 0, 6, 2, 9, 3], device=device)]
    assert isinstance(category, streaming.FeatureBank)
    assert category.array is bank.array
    torch.testing.assert_close(category[:3].materialize(), full[[30, 4, 0]], rtol=0, atol=0)
    layer = torch.nn.Linear(16, 5).to(device)
    expected = layer(full[[30, 4, 0]]).square().mean()
    expected.backward()
    grad = layer.weight.grad.clone()
    layer.zero_grad()
    actual = streaming.materialized_call(layer)(category[:3]).square().mean()
    actual.backward()
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    torch.testing.assert_close(grad, layer.weight.grad, rtol=0, atol=0)


def test_packed_imu_normalization_preserved(tmp_path):
    from cuhkx.limu_features import IMU_ENCODER

    values = np.ones((19, 6, 2, 512), dtype=np.float32) * 3
    path = tmp_path / "raw.npy"
    np.save(path, values)
    bank = streaming.normalized_bank(
        np.load(path, mmap_mode="r"), "cpu", IMU_ENCODER, _normalized_feature_tensor, tmp_path
    )
    torch.testing.assert_close(bank[:16].materialize()[:, 4], torch.from_numpy(values[:16, 4]))


def test_real_model_all_heads_match_streamed_features():
    from cuhkx.hierarchical_head import SharedCategoryMISTHead
    from cuhkx.limu_features import DEVICE_DIM, EMBED_DIM, PACKED_DIM, QUALITY_START

    torch.set_num_threads(2)
    torch.manual_seed(17)
    video = torch.randn(2, 6, 64, 512)
    imu = video[:, 4]
    imu[..., QUALITY_START:PACKED_DIM] = 1
    imu[..., PACKED_DIM:] = 0
    devices = imu[..., :QUALITY_START].reshape(2, 64, 5, DEVICE_DIM)
    devices[..., EMBED_DIM + 12 :] = 1
    text = torch.randn(2, 4, 512)
    vjepa = torch.randn(2, 4, 32, 16)
    mask = torch.ones(2, 6, dtype=torch.bool)
    model = SharedCategoryMISTHead(
        512, 6, vjepa_dimension=16, hidden_dimension=16, dropout=0, sequence_decoder="ctc"
    ).eval()
    banks = [streaming.FeatureBank(x.numpy(), "cpu") for x in (video, text, vjepa)]
    calls = [
        (model.forward_classification, ("emotion",)),
        (model.forward_multi, ()),
        (model.forward_sequence, ()),
    ]
    for method, prefix in calls:
        model.zero_grad()
        expected = method(*prefix, video, text, mask, vjepa_video=vjepa)
        outputs = expected if isinstance(expected, tuple) else (expected,)
        sum(x.sum() for x in outputs).backward()
        gradients = {
            name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None
        }
        model.zero_grad()
        actual = streaming.materialized_call(method)(
            *prefix, banks[0], banks[1], mask, vjepa_video=banks[2]
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        outputs = actual if isinstance(actual, tuple) else (actual,)
        sum(x.sum() for x in outputs).backward()
        for name, parameter in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)
