import pytest
import torch
from torch import nn

from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.option_scorers import SINGLE_ANSWER_SCORER
from cuhkx.stage2 import SINGLE_CHOICE_CATEGORIES


def test_all_single_answer_categories_have_independent_mlp64_scorers():
    model = SharedCategoryMISTHead(512, 6, dropout=0.2)
    assert set(model.classification_scorers) == set(SINGLE_CHOICE_CATEGORIES)
    assert set(SINGLE_CHOICE_CATEGORIES) == {'single', 'emotion', 'combination', 'object_interaction'}
    assert model.config['single_choice_scorer'] == SINGLE_ANSWER_SCORER
    parameters = []
    for scorer in model.classification_scorers.values():
        assert [type(layer) for layer in scorer] == [nn.LayerNorm, nn.Linear, nn.GELU, nn.Dropout, nn.Linear]
        assert scorer[0].normalized_shape == (256,)
        assert (scorer[1].in_features, scorer[1].out_features) == (256, 64)
        assert (scorer[4].in_features, scorer[4].out_features) == (64, 1)
        assert scorer[3].p == 0.2
        parameters.extend(id(p) for p in scorer.parameters())
    assert len(parameters) == len(set(parameters))
    assert isinstance(model.multi_option_scorer, nn.Linear)
    assert isinstance(model.sequence_blank_scorer, nn.Linear)


@pytest.mark.parametrize('category', SINGLE_CHOICE_CATEGORIES)
def test_scorer_option_permutation_gradients_and_roundtrip(category):
    model = SharedCategoryMISTHead(512, 6, dropout=0).eval()
    scorer = model.classification_scorers[category]
    query = torch.randn(2, 4, 256, requires_grad=True)
    scores = scorer(query).squeeze(-1)
    assert scores.shape == (2, 4)
    order = [2, 0, 3, 1]
    torch.testing.assert_close(scorer(query[:, order]).squeeze(-1), scores[:, order])
    torch.nn.functional.cross_entropy(scores, torch.tensor([0, 2])).backward()
    assert query.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in scorer.parameters())
    restored = SharedCategoryMISTHead(**model.config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored.classification_scorers[category](query), scorer(query))
    legacy = dict(model.state_dict())
    for key in list(legacy):
        if key.startswith('classification_scorers.'):
            del legacy[key]
    legacy[f'classification_scorers.{category}.weight'] = torch.zeros(1, 256)
    with pytest.raises(RuntimeError):
        restored.load_state_dict(legacy, strict=True)
