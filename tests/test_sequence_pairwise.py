import ast
import inspect
import subprocess
from pathlib import Path

import pytest
import torch

from cuhkx import stage2_head as head
from cuhkx.sequence_ctc import sequence_ctc_loss, sequence_ctc_permutation_scores
from cuhkx.stage2 import SEQUENCE_PERMUTATIONS


def test_explicit_loss_weights():
    losses = [torch.tensor(x, requires_grad=True) for x in (10., 5., 2.)]
    loss = head.compute_sequence_loss(*losses, 0.1)
    assert loss.item() == pytest.approx(7.7)
    loss.backward()
    assert [x.grad.item() for x in losses] == pytest.approx([0.25, 1., 0.1])


def test_permutation_ce_and_pairwise_backpropagate_to_timestep_logits():
    torch.manual_seed(6)
    logits = torch.randn(2, 8, 5, dtype=torch.float64, requires_grad=True)
    expected = torch.tensor([0, 23])
    scores = sequence_ctc_permutation_scores(logits)
    assert scores.shape == (2, 24)
    matrix = torch.as_tensor(head.SEQUENCE_PAIRWISE_TARGETS, dtype=scores.dtype)
    pairs = scores.softmax(1) @ matrix
    assert pairs.shape == (2, 6)
    expected_bce = torch.nn.functional.binary_cross_entropy(pairs.clamp(1e-6, 1 - 1e-6), matrix[expected])
    pair_loss = head.sequence_pairwise_loss(scores, expected)
    torch.testing.assert_close(pair_loss, expected_bce)
    for loss in (torch.nn.functional.cross_entropy(scores, expected), pair_loss):
        score_grad, logit_grad = torch.autograd.grad(loss, (scores, logits), retain_graph=True)
        assert torch.isfinite(score_grad).all() and score_grad.abs().sum() > 0
        assert torch.isfinite(logit_grad).all() and logit_grad.abs().sum() > 0
    torch.testing.assert_close(sequence_ctc_loss(logits, expected), -scores[torch.arange(2), expected].mean())
    accuracy = ((pairs > .5) == matrix[expected]).double().mean().item()
    assert head._sequence_marginalized_pairwise_accuracy(scores, expected) == pytest.approx(accuracy)


def test_candidate_relabeling_preserves_pairwise_loss():
    torch.manual_seed(6)
    logits = torch.randn(24, 8, 5)
    permutation = [2, 0, 3, 1]
    relabeled = torch.tensor([
        SEQUENCE_PERMUTATIONS.index(tuple(permutation.index(c) for c in order))
        for order in SEQUENCE_PERMUTATIONS])
    torch.testing.assert_close(
        head.sequence_pairwise_loss(sequence_ctc_permutation_scores(logits), torch.arange(24)),
        head.sequence_pairwise_loss(sequence_ctc_permutation_scores(logits[..., permutation + [4]]), relabeled))


def test_historical_pairwise_implementation_and_clamping_match():
    historical = subprocess.check_output([
        'git', 'show', 'experiment/sequence-ctc025-permutation-category-crossattn:src/cuhkx/stage2_head.py'
    ], text=True)
    tree = ast.parse(historical)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'sequence_pairwise_loss')
    current = ast.parse(inspect.getsource(head.sequence_pairwise_loss)).body[0]
    assert ast.dump(node, include_attributes=False) == ast.dump(current, include_attributes=False)
    scores = torch.full((1, 24), -1000.)
    scores[0, 23] = 1000.
    loss = head.sequence_pairwise_loss(scores, torch.tensor([0]))
    assert torch.isfinite(loss) and loss > 13


def test_architecture_inference_and_nonsequence_training_unchanged_from_parent():
    parent = subprocess.check_output(['git', 'show', 'e8457a5:src/cuhkx/stage2_head.py'], text=True)
    before = ast.parse(parent)
    after = ast.parse(inspect.getsource(head))
    allowed = {'sequence_pairwise_loss', '_fit_shared_categories', '_shared_validation_report'}
    current = {n.name: n for n in after.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for node in before.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name not in allowed:
            assert ast.dump(node) == ast.dump(current[node.name]), node.name
    def branches(tree):
        fit = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_fit_shared_categories')
        return [ast.dump(ast.Module(body=n.body, type_ignores=[])) for n in ast.walk(fit)
                if isinstance(n, ast.If) and ast.unparse(n.test) in ("category == 'multi'", "category == 'emotion'")]
    assert branches(before) == branches(after)
    root = Path(head.__file__).resolve().parents[2]
    for path in ('src/cuhkx/hierarchical_head.py', 'src/cuhkx/sequence_ctc.py'):
        assert subprocess.check_output(['git', 'show', f'e8457a5:{path}']).decode().splitlines() == (root / path).read_text().splitlines()
