import ast
import subprocess
from pathlib import Path

from cuhkx.stage2 import SEQUENCE_PERMUTATIONS
from cuhkx.stage2_head import SEQUENCE_OPTION_PAIRS, SEQUENCE_PAIRWISE_TARGETS


ROOT = Path(__file__).resolve().parents[1]
PARENT = "ae7fec568ae309c5500652ed4caeb9e2266492d1"


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def _function(source, name):
    tree = ast.parse(source)
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == name)
    return ast.dump(node, include_attributes=False)


def test_model_architecture_and_parameter_definitions_are_parent_exact():
    assert not _git("diff", PARENT, "--", "src/cuhkx/hierarchical_head.py")


def test_multi_objective_and_inference_functions_are_parent_exact():
    current = (ROOT / "src/cuhkx/stage2_head.py").read_text(encoding="utf-8")
    parent = _git("show", f"{PARENT}:src/cuhkx/stage2_head.py")
    for name in (
        "_multi_set_scores",
        "_multi_set_log_probabilities",
        "_apply_saved_shared_multi",
    ):
        assert _function(current, name) == _function(parent, name)
    assert not _git("diff", PARENT, "--", "src/cuhkx/joint_multi.py")


def test_pair_matrix_uses_repository_canonical_permutation_order():
    expected = [
        [order.index(left) < order.index(right) for left, right in SEQUENCE_OPTION_PAIRS]
        for order in SEQUENCE_PERMUTATIONS
    ]
    assert SEQUENCE_PAIRWISE_TARGETS.tolist() == expected
