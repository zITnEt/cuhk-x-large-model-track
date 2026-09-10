"""Behavioral checks for emotion-only temporal memory processing."""

import pytest
import torch

from cuhkx.emotion_temporal import EmotionMemoryAdapter
from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.stage2_head import _load_saved_shared_head


def model(mode):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    return SharedCategoryMISTHead(
        512, 6, hidden_dimension=16, vjepa_dimension=16, dropout=0,
        emotion_memory_adapter=mode,
    ).eval()


def memories():
    return (
        torch.randn(2, 4, 16),
        [torch.randn(2, t, 16) for t in [64] * 4 + [32] * 4 + [64] * 2],
        [torch.ones(2, t) for t in [64] * 4 + [32] * 4 + [64] * 2],
    )


@pytest.mark.parametrize("mode,count", [("temporal", 57792), ("framewise", 57920)])
def test_identity_and_parameter_counts(mode, count):
    adapter = EmotionMemoryAdapter(mode=mode)
    assert sum(p.numel() for p in adapter.parameters()) == count
    x = torch.randn(2, 32, 256)
    valid = torch.ones(2, 32, dtype=torch.bool)
    torch.testing.assert_close(adapter(x, valid), x, rtol=0, atol=0)
    baseline = model("none")
    rng = torch.get_rng_state()
    adapted = model(mode)
    assert torch.equal(rng, torch.get_rng_state())
    for name, value in baseline.state_dict().items():
        torch.testing.assert_close(adapted.state_dict()[name], value, rtol=0, atol=0)
    args = memories()
    for category in baseline.categories:
        torch.testing.assert_close(
            adapted._decode(*args, category)[0], baseline._decode(*args, category)[0],
            rtol=0, atol=0,
        )


@pytest.mark.parametrize("mode", ["temporal", "framewise"])
def test_masking_and_gradient_flow(mode):
    torch.set_num_threads(2)
    adapter = EmotionMemoryAdapter(16, mode)
    x = torch.randn(2, 32, 16, requires_grad=True)
    valid = torch.ones(2, 32, dtype=torch.bool)
    valid[0, 8:12] = False
    valid[1] = False
    adapter(x, valid).square().sum().backward()
    assert adapter.output_projection.weight.grad.abs().sum() > 0
    with torch.no_grad():
        adapter.output_projection.weight.normal_(std=0.1)
        adapter.output_projection.bias.fill_(0.2)
    adapter.zero_grad(set_to_none=True)
    out = adapter(x, valid)
    assert (out[~valid] == 0).all()
    corrupted = x.detach().clone()
    corrupted[~valid] = float("nan")
    torch.testing.assert_close(adapter(corrupted, valid), out)
    out.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               and p.grad.abs().sum() > 0 for p in adapter.parameters())
    assert (x.grad[~valid] == 0).all()


def test_temporal_receptive_field_and_framewise_control():
    for mode in ("temporal", "framewise"):
        adapter = EmotionMemoryAdapter(1, mode)
        with torch.no_grad():
            for parameter in adapter.parameters():
                parameter.fill_(0.01)
        valid = torch.ones(1, 17, dtype=torch.bool)
        x = torch.zeros(1, 17, 1)
        before = adapter(x, valid)
        x[:, 8] = 1
        difference = (adapter(x, valid) - before).abs().squeeze()
        changed = set(torch.where(difference > 0)[0].tolist())
        assert changed == (set(range(5, 12)) if mode == "temporal" else {8})


def test_emotion_only_routing_native_lengths_and_option_equivariance():
    m = model("temporal")
    args = memories()
    before = {c: m._decode(*args, c)[0] for c in m.categories}
    with torch.no_grad():
        m.emotion_memory_adapter.output_projection.weight.normal_(std=0.1)
    seen = []
    handle = m.emotion_memory_adapter.register_forward_pre_hook(
        lambda _, args: seen.append(args[0].shape[1])
    )
    emotion = m._decode(*args, "emotion")[0]
    assert seen == [64] * 4 + [32] * 4 + [64] * 2
    assert not torch.allclose(emotion, before["emotion"])
    seen.clear()
    for category in m.categories:
        if category != "emotion":
            torch.testing.assert_close(m._decode(*args, category)[0], before[category],
                                       rtol=0, atol=0)
    assert not seen
    permutation = [2, 0, 3, 1]
    actual = m._decode(args[0][:, permutation], *args[1:], "emotion")[0]
    torch.testing.assert_close(actual, emotion[:, permutation], atol=2e-6, rtol=2e-5)
    handle.remove()
    (emotion * torch.randn_like(emotion)).sum().backward()
    assert m.emotion_memory_adapter.layers[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["none", "temporal", "framewise"])
def test_checkpoint_roundtrip_and_legacy_default(mode):
    m = model(mode)
    architecture = dict(m.config)
    if mode == "none":
        architecture.pop("emotion_memory_adapter")
    else:
        with torch.no_grad():
            m.emotion_memory_adapter.output_projection.weight.normal_(std=0.1)
    restored = _load_saved_shared_head({
        "decoder": "shared_category_mist", "architecture": architecture,
        "state_dict": m.state_dict(),
    })
    args = memories()
    torch.testing.assert_close(restored._decode(*args, "emotion")[0],
                               m._decode(*args, "emotion")[0], rtol=0, atol=0)


def test_invalid_mode_rejected():
    with pytest.raises(ValueError, match="Unsupported emotion memory adapter"):
        model("unknown")
