"""Fixed probability mixture, real category routing, gradients, and old checkpoints."""
import numpy as np
import pytest
import torch

from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.stage2 import MULTI_COMBINATION_LABELS, Stage2Backend, multi_combination_candidates
from cuhkx.stage2_head import _load_saved_shared_head, _multi_set_log_probabilities


def setup_model():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    model = SharedCategoryMISTHead(
        512, 6, hidden_dimension=16, vjepa_dimension=16, dropout=0,
    ).eval()
    video = torch.randn(2, 6, 64, 512)
    text = torch.randn(2, 4, 512)
    mask = torch.ones(2, 6, dtype=torch.bool)
    vj = torch.randn(2, 4, 32, 16)
    r16 = torch.randn(2, 4, 16, 512)
    r8 = torch.randn(2, 4, 8, 512)
    sets = torch.randn(2, 15, 512)
    return model, video, text, mask, vj, r16, r8, sets


def test_fusion_matches_arithmetic_probabilities_and_routes_gradients():
    model, v, t, mask, vj, r16, r8, sets = setup_model()
    routes = []
    original = model._decode
    def decode(query, streams, weights, category):
        routes.append((category, query.shape[1]))
        return original(query, streams, weights, category)
    model._decode = decode
    log_p, options, counts, combination = model.forward_multi_distribution(
        v, t, mask, multi_text=sets, vjepa_video=vj,
        iv2_video_16=r16, iv2_video_8=r8,
    )
    expected = (
        .3 * combination.softmax(-1)
        + .7 * _multi_set_log_probabilities(options, counts).exp()
    )
    torch.testing.assert_close(log_p.exp(), expected)
    torch.testing.assert_close(log_p.exp().sum(-1), torch.ones(2))
    assert routes == [("multi", 4), ("combination", 15)]
    torch.nn.functional.nll_loss(log_p, torch.tensor([4, 14])).backward()
    for module in (model.classification_scorers["combination"], model.multi_option_scorer,
                   model.multi_cardinality_rho, model.category_adapters["combination"],
                   model.category_adapters["multi"]):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    for block in model.query_decoder:
        for category in ("multi", "combination"):
            assert block.category_beta.grad[model.categories.index(category)].abs().sum() > 0


def test_missing_queries_rejected_and_checkpoint_mode_preserved():
    model, v, t, mask, vj, r16, r8, sets = setup_model()
    with pytest.raises(ValueError, match="15 encoded"):
        model.forward_multi_distribution(
            v, t, mask, vjepa_video=vj, iv2_video_16=r16, iv2_video_8=r8,
        )
    with pytest.raises(ValueError, match="rebuild"):
        model.forward_multi_distribution(
            v, t, mask, multi_text=sets * 0, vjepa_video=vj,
            iv2_video_16=r16, iv2_video_8=r8,
        )
    saved = {
        "decoder": "shared_category_mist",
        "architecture": model.config,
        "state_dict": model.state_dict(),
    }
    restored = _load_saved_shared_head(saved)
    torch.testing.assert_close(
        restored.forward_multi_distribution(
            v, t, mask, multi_text=sets, vjepa_video=vj,
            iv2_video_16=r16, iv2_video_8=r8,
        )[0],
        model.forward_multi_distribution(
            v, t, mask, multi_text=sets, vjepa_video=vj,
            iv2_video_16=r16, iv2_video_8=r8,
        )[0],
    )
    saved["architecture"] = dict(model.config)
    saved["architecture"].pop("multi_probability_fusion")
    parent = _load_saved_shared_head(saved)
    log_p, options, counts, _ = parent.forward_multi_distribution(
        v, t, mask, vjepa_video=vj, iv2_video_16=r16, iv2_video_8=r8,
    )
    torch.testing.assert_close(log_p, _multi_set_log_probabilities(options, counts))


def test_queries_use_combination_prompts_in_canonical_set_order():
    row = {"A": "walking", "B": "sitting", "C": "jumping", "D": "waving",
           "category": "multi", "question": "Which actions occur?"}
    labels, texts = multi_combination_candidates(row)
    assert labels == MULTI_COMBINATION_LABELS
    assert texts[4] == "walking, sitting"
    assert texts[-1] == "walking, sitting, jumping, waving"
    class Backend:
        def encode_prompt_groups(self, groups, normalize_each, preserve_full_text):
            assert normalize_each
            assert preserve_full_text
            assert len(groups) == 15
            assert all("complete combination" in group[0] for group in groups)
            assert all("Which actions occur?" in group[0] for group in groups)
            return np.ones((15, 512), dtype=np.float32)
    labels, encoded = Stage2Backend.encode_multi_combinations(Backend(), row)
    assert encoded.shape == (15, 512)


def test_saved_prediction_helper_matches_fused_forward():
    from cuhkx.stage2_head import _apply_saved_shared_multi_distribution, _mean_score_probabilities
    model, v, t, mask, vj, r16, r8, sets = setup_model()
    expected = model.forward_multi_distribution(
        v, t, mask, multi_text=sets, vjepa_video=vj,
        iv2_video_16=r16, iv2_video_8=r8,
    )[0]
    rows = [
        _apply_saved_shared_multi_distribution(
            v[i].numpy(), t[i].numpy(), mask[i].numpy(), model,
            multi_text=sets[i].numpy(), vjepa_video=vj[i].numpy(),
            iv2_video_16=r16[i].numpy(), iv2_video_8=r8[i].numpy(),
        ) for i in range(2)
    ]
    np.testing.assert_allclose(np.stack(rows), expected.detach().numpy(), atol=2e-6)
    # Ensembling averages normalized set probabilities, preserving the mixture.
    actual = _mean_score_probabilities(rows)
    np.testing.assert_allclose(actual, np.exp(np.stack(rows)).mean(0), atol=1e-6)


def test_text_cache_upgrade_preserves_other_arrays_and_matches_ids(tmp_path):
    import importlib.util
    from pathlib import Path
    import pandas as pd

    path = Path(__file__).resolve().parents[1] / "scripts/prepare_multi_combination_queries.py"
    spec = importlib.util.spec_from_file_location("prepare_multi_queries", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original, output = tmp_path / "original.npz", tmp_path / "new.npz"
    questions = tmp_path / "questions.csv"
    np.savez(original, qa_ids=np.array(["m", "s"]), categories=np.array(["multi", "single"]),
             text=np.ones((2, 4, 512)), multi_text=np.zeros((2, 15, 512)),
             video=np.arange(48).reshape(2, 6, 4), custom_metadata=np.array("retained"))
    pd.DataFrame([
        dict(qa_id="s", category="single", question="single question", A="a", B="b", C="c", D="d"),
        dict(qa_id="m", category="multi", question="multi question", A="a", B="b", C="c", D="d"),
    ]).to_csv(questions, index=False)
    class Backend:
        def encode_multi_combinations(self, row):
            assert row.name == "m"
            return MULTI_COMBINATION_LABELS, np.ones((15, 512), dtype=np.float32)
    module.upgrade(original, questions, output, Backend())
    with np.load(original) as before, np.load(output) as after:
        for key in ("qa_ids", "categories", "text", "video", "custom_metadata"):
            np.testing.assert_array_equal(before[key], after[key])
        assert after["multi_text"][0].sum() == 15 * 512
        assert after["multi_text"][1].sum() == 0
        assert before["multi_text"].sum() == 0
        assert after["multi_query_format"].item() == "combination_question_first_full_v1"
    with pytest.raises(ValueError, match="never overwritten"):
        module.upgrade(original, questions, output, Backend())
