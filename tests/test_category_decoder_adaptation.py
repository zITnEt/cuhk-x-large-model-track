"""Category routing, identity initialization, gradients and checkpoint behavior."""

import pytest
import torch
from torch import nn

from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.stage2_head import _load_saved_shared_head


def make_model(adaptation="category_film_adapter_v1"):
    torch.set_num_threads(2)
    torch.manual_seed(21)
    return SharedCategoryMISTHead(
        512, 6, dropout=0, decoder_adaptation=adaptation, emotion_memory_adapter="none"
    ).eval()


def inputs(sequence=False):
    query = torch.randn((2, 4, 3, 256) if sequence else (2, 4, 256))
    streams = [torch.randn(2, 5, 256) for _ in range(10)]
    weights = [torch.ones(2, 5) for _ in range(10)]
    return query, streams, weights


@pytest.mark.parametrize("sequence", [False, True])
def test_identity_initialization_preserves_parent_and_rng(sequence):
    parent = make_model("none")
    parent_rng = torch.get_rng_state()
    child = make_model()
    assert torch.equal(parent_rng, torch.get_rng_state())
    for name, value in parent.state_dict().items():
        torch.testing.assert_close(child.state_dict()[name], value, rtol=0, atol=0)
    args = inputs(sequence)
    for category in child.categories:
        expected = parent._decode(*args, category)[0]
        actual = child._decode(*args, category)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert sum(p.numel() for p in child.parameters()) - sum(
        p.numel() for p in parent.parameters()
    ) == 109248


def test_category_affine_modifies_retrieval_queries_only_for_selected_category():
    model = make_model()
    block = model.query_decoder[0]
    args = inputs()
    ids = torch.tensor([model.categories.index("emotion")] * 2)
    category = model.category_embedding(ids)
    captured = []
    handle = block.cross_attention[0].register_forward_pre_hook(
        lambda _, values: captured.append(values[0].detach().clone())
    )
    block(*args, category, category_ids=ids)
    original = captured[0]
    captured.clear()
    with torch.no_grad():
        block.category_gamma[ids[0]].fill_(0.25)
        block.category_beta[ids[0]].fill_(0.1)
    block(*args, category, category_ids=ids)
    torch.testing.assert_close(captured[0], original * 1.25 + 0.1)
    captured.clear()
    other_ids = torch.tensor([model.categories.index("multi")] * 2)
    block(*args, category, category_ids=other_ids)
    torch.testing.assert_close(captured[0], original)
    handle.remove()


@pytest.mark.parametrize("sequence", [False, True])
def test_adapter_routing_placement_gradients_and_permutation(sequence):
    model = make_model()
    category = "sequence" if sequence else "multi"
    adapter = model.category_adapters[category]
    assert [type(layer) for layer in adapter] == [nn.LayerNorm, nn.Linear, nn.GELU, nn.Linear]
    assert adapter[1].weight.shape == (32, 256)
    assert adapter[3].weight.shape == (256, 32)
    args = inputs(sequence)
    order = []
    handles = [
        model.query_decoder[0].register_forward_hook(lambda *_: order.append("first")),
        model.query_decoder[1].register_forward_hook(lambda *_: order.append("second")),
        adapter.register_forward_hook(lambda *_: order.append("adapter")),
        model.final_norm.register_forward_hook(lambda *_: order.append("norm")),
    ]
    output = model._decode(*args, category)[0]
    assert order == ["first", "second", "adapter", "norm"]
    for handle in handles:
        handle.remove()
    (output * torch.randn_like(output)).sum().backward()
    assert adapter[-1].weight.grad.abs().sum() > 0
    for name, other in model.category_adapters.items():
        if name != category:
            assert all(p.grad is None for p in other.parameters())
    selected = model.categories.index(category)
    for block in model.query_decoder:
        for parameter in [block.category_gamma, block.category_beta]:
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad[selected].abs().sum() > 0
            assert parameter.grad.sum(0).equal(parameter.grad[selected])
    # Once the zero output projection learns, gradients reach the bottleneck too.
    with torch.no_grad():
        adapter[-1].weight.normal_(std=0.01)
        for block in model.query_decoder:
            block.category_gamma[selected].normal_(std=0.05)
            block.category_beta[selected].normal_(std=0.05)
    model.zero_grad(set_to_none=True)
    output = model._decode(*args, category)[0]
    (output * torch.randn_like(output)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter.parameters())
    permutation = [2, 0, 3, 1]
    actual = model._decode(args[0][:, permutation], *args[1:], category)[0]
    torch.testing.assert_close(actual, output[:, permutation], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_roundtrip(legacy):
    model = make_model("none" if legacy else "category_film_adapter_v1")
    architecture = dict(model.config)
    if legacy:
        architecture.pop("decoder_adaptation")
    else:
        with torch.no_grad():
            model.category_adapters["emotion"][-1].weight.normal_(std=0.01)
            model.query_decoder[0].category_beta.normal_(std=0.1)
    loaded = _load_saved_shared_head({
        "decoder": "shared_category_mist",
        "architecture": architecture,
        "state_dict": model.state_dict(),
    })
    args = inputs()
    torch.testing.assert_close(
        loaded._decode(*args, "emotion")[0], model._decode(*args, "emotion")[0], rtol=0, atol=0
    )


def test_adapter_requires_second_block():
    with pytest.raises(ValueError, match="second decoder block"):
        SharedCategoryMISTHead(512, 6, iterations=1)
