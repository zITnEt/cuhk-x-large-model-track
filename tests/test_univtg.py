from pathlib import Path

import pytest
import torch

from cuhkx.stage2_head import (
    SharedCategoryMISTHead,
    _capture_shared_head_state,
    _load_shared_head_state,
)
from cuhkx.univtg import (
    UNIVTG_CHECKPOINT_SHA256,
    _temporal_endpoint_features,
    verify_univtg_checkpoint,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = PROJECT_ROOT / "artifacts/univtg-official/model_best.ckpt"


def test_temporal_endpoint_features_match_univtg_video_tef_contract() -> None:
    actual = _temporal_endpoint_features(4, device=torch.device("cpu"), dtype=torch.float32)
    expected = torch.tensor(
        [[0.0, 0.25], [0.25, 0.5], [0.5, 0.75], [0.75, 1.0]],
        dtype=torch.float32,
    )
    assert torch.equal(actual, expected)


def test_512_wide_shared_head_has_no_univtg_or_other_window_encoder() -> None:
    model = SharedCategoryMISTHead(
        512,
        6,
        hidden_dimension=32,
        heads=4,
        iterations=1,
        dropout=0.0,
        sensor_modalities=2,
    )
    assert model.visual_temporal_encoder == "none"
    assert not hasattr(model, "temporal_encoder")
    assert not hasattr(model, "sensor_temporal_encoders")

    video = torch.randn(1, 6, 5, 512)
    text = torch.randn(1, 4, 512)
    mask = torch.tensor([[True, True, True, False, True, True]])
    option_logits, cardinality_logits = model.forward_multi(video, text, mask)
    (option_logits.mean() + cardinality_logits.mean()).backward()
    assert all(projection.weight.grad is not None for projection in model.visual_projections)

    state = _capture_shared_head_state(model)
    assert not any("temporal_encoder" in name for name in state)
    restored = SharedCategoryMISTHead(**model.config)
    _load_shared_head_state(restored, state)
    restored.eval()
    model.eval()
    with torch.no_grad():
        expected = model.forward_multi(video, text, mask)
        actual = restored.forward_multi(video, text, mask)
    assert all(torch.allclose(left, right) for left, right in zip(expected, actual, strict=True))


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="run scripts/setup_univtg.py")
def test_official_univtg_checkpoint_asset_is_unchanged() -> None:
    verification = verify_univtg_checkpoint(CHECKPOINT)
    assert verification["sha256"] == UNIVTG_CHECKPOINT_SHA256
