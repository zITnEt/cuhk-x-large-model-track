"""Smoke example for the opt-in action-change training loss.

CVPR 2023: https://arxiv.org/abs/2303.15086
No-antonym scalar target with absolute cosine as in the authors' released code.
Our adaptation keeps candidate CE and adds a separate candidate regression head.
Use only training rows with a defensible action/manner association initially.
"""

import torch
from torch import nn

from cuhkx.action_change import candidate_regression_loss, no_antonym_delta


def smoke_check():
    """Verify masks, option permutations and gradient flow on synthetic inputs."""
    torch.manual_seed(42)
    # A separate scalar regressor adds 257 parameters at our hidden width 256.
    regressor = nn.Linear(256, 1)
    query = torch.randn(2, 4, 256, requires_grad=True)
    verb = torch.randn(2, 512, requires_grad=True)
    adverb, phrase = torch.randn(2, 512), torch.randn(2, 512)
    delta = no_antonym_delta(verb, adverb, phrase)
    assert not delta.requires_grad
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    gold = torch.tensor([1, 3])
    prediction = regressor(query).squeeze(-1)
    loss = candidate_regression_loss(prediction, gold, delta, mask)
    permutation = torch.tensor([2, 0, 3, 1])
    permuted_gold = permutation.argsort()[gold]
    permuted_loss = candidate_regression_loss(
        prediction[:, permutation], permuted_gold, delta, mask[:, permutation]
    )
    assert torch.allclose(loss, permuted_loss)
    loss.backward()
    assert torch.isfinite(query.grad).all() and query.grad.abs().sum() > 0
    assert query.grad[0, 3].abs().sum() == 0
    assert regressor.weight.grad.abs().sum() > 0 and verb.grad is None
    print("Passed: finite gradients, frozen targets, masked choices, option permutation.")


if __name__ == "__main__":
    smoke_check()
