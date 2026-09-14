"""Behavioral checks for native-stream fusion and the twelve-field IMU contract."""

import numpy as np
import pandas as pd
import pytest
import torch

from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.limu_features import (
    AUX_CHANNELS,
    DEVICE_DIM,
    EMBED_DIM,
    IMU_ENCODER,
    PACKED_DIM,
    QUALITY_START,
    _scaled_auxiliary,
    prepare_windows,
)
from cuhkx.sequence_ctc import sequence_ctc_loss
from cuhkx.stage2_head import _load_saved_shared_head


def inputs():
    torch.manual_seed(17)
    video = torch.randn(2, 6, 64, 512)
    imu = video[:, 4]
    imu[..., QUALITY_START:PACKED_DIM] = 1
    imu[..., PACKED_DIM:] = 0
    devices = imu[..., :QUALITY_START].reshape(2, 64, 5, DEVICE_DIM)
    devices[..., EMBED_DIM + 12 :] = 1
    return (
        video,
        torch.randn(2, 4, 512),
        torch.ones(2, 6, dtype=torch.bool),
        torch.randn(2, 4, 32, 16),
    )


def model():
    torch.set_num_threads(2)
    return SharedCategoryMISTHead(512, 6, vjepa_dimension=16, hidden_dimension=16, dropout=0).eval()


def test_native_attention_lengths_gradient_and_no_sensor_transformers():
    m = model()
    v, t, mask, vj = inputs()
    assert not any(isinstance(x, torch.nn.TransformerEncoder) for x in m.modules())
    observed = []
    handles = [
        a.register_forward_pre_hook(lambda _, args: observed.append(args[1].shape[1]))
        for a in m.query_decoder[0].cross_attention
    ]
    out = m.forward_classification("emotion", v, t, mask, vjepa_video=vj)
    torch.nn.functional.cross_entropy(out, torch.tensor([0, 1])).backward()
    assert observed == [64] * 4 + [32] * 4 + [64] * 2
    for block in m.query_decoder:
        assert len(block.cross_attention) == 10
        for attention in block.cross_attention:
            assert attention.in_proj_weight.grad.abs().sum() > 0
    grad = m.limu_projection.magnetic_adapter.extra_projection.weight.grad
    assert (grad.abs().sum(0) > 0).all()  # all twelve fields reach the loss
    for h in handles:
        h.remove()


def test_masked_inputs_cannot_change_output_and_visual_pair_fallback():
    m = model()
    v, t, mask, vj = inputs()
    mask[:, [0, 4, 5]] = False
    initial, a, _, diag = m._encode(v, t, mask, vjepa_video=vj, return_weights=True)
    v[:, [0, 4, 5]] *= 100
    vj[:, 0] *= 100
    _, b, _ = m._encode(v, t, mask, vjepa_video=vj)
    torch.testing.assert_close(a, b)
    assert (diag["modality_weights"][..., [0, 4, 5]] == 0).all()
    assert (diag["pair_weights"][:, :, 0] == 0).all()
    # A physical stream can be available with only its IV2 backbone present.
    mask[:, 0] = True
    vj[:, 0] = 0
    _, _, _, diag = m._encode(v, t, mask, vjepa_video=vj, return_weights=True)
    torch.testing.assert_close(diag["pair_weights"][:, :, 0, 0], torch.ones(2, 4))
    assert (diag["pair_weights"][:, :, 0, 1] == 0).all()


def test_sequence_native_timeline_ctc_and_candidate_permutation():
    m = model()
    v, t, mask, vj = inputs()
    scores = m.forward_sequence(v, t, mask, vjepa_video=vj)
    assert scores.shape == (2, 64, 5)
    perm = [2, 0, 3, 1]
    permuted = m.forward_sequence(v, t[:, perm], mask, vjepa_video=vj)
    torch.testing.assert_close(permuted[..., :4], scores[..., perm], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(permuted[..., 4], scores[..., 4], atol=2e-6, rtol=2e-5)
    loss = sequence_ctc_loss(scores, torch.tensor([0, 1]))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(a.in_proj_weight.grad.abs().sum() > 0 for a in m.query_decoder[0].cross_attention)


def test_roundtrip_and_old_imu_rejected():
    m = model()
    restored = _load_saved_shared_head(
        {"decoder": "shared_category_mist", "architecture": m.config, "state_dict": m.state_dict()}
    )
    assert restored.config == m.config
    assert restored.config["temporal_encoder_layers"] == 0
    with pytest.raises(ValueError, match="Rebuild IMU"):
        SharedCategoryMISTHead(512, 6, imu_encoder="original_limu_bert_uci_magnetic_v1")


def test_auxiliary_fields_angles_quaternion_and_missing_height():
    raw = np.array(
        [
            [100, 200, 300, 179, 0, 0, 1, 0, 0, 0, 25, np.nan],
            [100, 200, 300, -179, 0, 0, -1, 0, 0, 0, 30, np.nan],
        ],
        dtype=float,
    )
    aux, valid = _scaled_auxiliary(raw)
    assert abs(aux[1, 3] - aux[0, 3]) < 0.02
    np.testing.assert_allclose(aux[:, 6], 1)
    np.testing.assert_allclose(aux[:, 10], [0.25, 0.30])
    assert not valid[:, 11].any()
    assert not aux[:, 11].any()
    rows = pd.DataFrame(
        {
            "time": pd.date_range("2026-09-01", periods=21, freq="50ms").astype(str),
            "device": ["WTC"] * 21,
            **{c: np.ones(21) for c in ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]},
            **{c: np.full(21, raw[0, i]) for i, c in enumerate(AUX_CHANNELS)},
        }
    )
    tasks = prepare_windows(rows, 64)
    assert tasks and tasks[0][2].shape[-1] == 30
    np.testing.assert_allclose(tasks[0][2][:, 16], 0.25)
    assert (tasks[0][2][:, 29] == 0).all()
    assert IMU_ENCODER != "original_limu_bert_uci_magnetic_v1"
    assert PACKED_DIM == 490


def test_training_and_prediction_export_for_all_categories(tmp_path, monkeypatch):
    import json
    from copy import deepcopy

    from cuhkx import stage2_head as head

    v, text, mask, vj = inputs()
    categories = [c for c in head.TRAINABLE_CATEGORIES for _ in range(2)]
    n = len(categories)
    features = head.FeatureSet(
        qa_ids=np.array([f"q{i}" for i in range(n)]),
        paths=np.array([f"HAU/user{i % 2}/clip{i}" for i in range(n)]),
        categories=np.array(categories),
        answers=np.array(
            ["ABCD" if c == "sequence" else "AB" if c == "multi" else "A" for c in categories]
        ),
        video=v.repeat(6, 1, 1, 1).numpy(),
        text=text.repeat(6, 1, 1).numpy(),
        modality_mask=mask.repeat(6, 1).numpy(),
        vjepa_video=vj.repeat(6, 1, 1, 1).numpy(),
        multi_text=np.random.default_rng(7).normal(size=(n, 15, 512)).astype(np.float32),
        sequence_text=np.zeros((n, 24, 512)),
        option_mask=np.ones((n, 4), bool),
        targets=np.tile([1, 0, 0, 0], (n, 1)),
        windows=64,
        window_counts=np.full(n, 64),
        default_windows=64,
        temporal_windows=64,
        modalities=("Depth", "Depth_Color", "IR", "Thermal", "IMU", "Skeleton"),
        imu_encoder=IMU_ENCODER,
    )
    constructor = head.SharedCategoryMISTHead

    def small(*args, **kwargs):
        kwargs.update(hidden_dimension=16, vjepa_dimension=16)
        return constructor(*args, **kwargs)

    monkeypatch.setattr(head, "SharedCategoryMISTHead", small)
    validation = np.arange(n) % 2 == 1
    params = head._sample_uniform_hyperparameters(points=1, seed=1)[0]
    progress = []
    saved, report = head._fit_shared_categories(
        features,
        validation,
        epochs=1,
        hyperparameters=params,
        batch_size=2,
        sequence_decoder="ctc",
        training_statistics=True,
        epoch_callback=progress.append,
    )
    assert progress[0]["train_eval_report"]
    assert progress[0]["training_statistics"]
    sequence_stats = progress[0]["training_statistics"]["sequence"]
    assert sequence_stats["weighted_ctc_loss"] == pytest.approx(.25 * sequence_stats["raw_ctc_loss"])
    assert sequence_stats["weighted_permutation_loss"] == sequence_stats["permutation_loss"]
    assert sequence_stats["weighted_pairwise_loss"] == pytest.approx(.1 * sequence_stats["pairwise_loss"])
    assert sequence_stats["sequence_ctc_loss_weight"] == .25
    assert sequence_stats["sequence_permutation_loss_weight"] == 1.
    assert sequence_stats["sequence_pairwise_loss_weight"] == .1
    assert sequence_stats["training_objective"] == head.SEQUENCE_TRAINING_OBJECTIVE
    assert sequence_stats["total_sequence_loss"] == pytest.approx(
        0.25 * sequence_stats["ctc_loss"] + sequence_stats["permutation_loss"]
        + 0.1 * sequence_stats["pairwise_loss"], rel=1e-5
    )
    assert progress[0]["sequence_pairwise_loss_weight"] == 0.1
    assert set(report) == set(head.TRAINABLE_CATEGORIES)
    head._write_prediction_diagnostics(
        features, (validation,), [saved], params, tmp_path / "smoke.pt"
    )
    records = [
        json.loads(line) for line in (tmp_path / "smoke.predictions.jsonl").read_text().splitlines()
    ]
    assert len(records) == n
    assert {r["split"] for r in records} == {"train", "validation"}
    multi = next(r for r in records if r["category"] == "multi")
    assert multi["predicted_cardinality"] == len(multi["predicted_answer"])
    assert multi["true_cardinality"] == len(multi["correct_answer"])
    assert len(multi["cardinality_logits"]) == len(multi["option_logits"]) == 4
    assert len(multi["set_scores"]) == len(multi["set_probabilities"]) == 15
    np.testing.assert_allclose(
        multi["set_probabilities"],
        .3 * np.array(multi["combination_set_probabilities"])
        + .7 * np.array(multi["previous_multi_set_probabilities"]), rtol=1e-6,
    )
    np.testing.assert_allclose(multi["option_probabilities"],
                               torch.tensor(multi["option_logits"]).sigmoid().numpy(), rtol=1e-6)
    sequence = next(r for r in records if r["category"] == "sequence")
    assert np.array(sequence["window_action_blank_scores"]).shape == (64, 5)
    assert len(sequence["permutation_probabilities"]) == 24
    from cuhkx.hierarchical_cv_search import summarize_predictions

    stats = summarize_predictions(tmp_path / "smoke.predictions.jsonl")
    assert stats["validation"]["rows"] == n // 2
    assert stats["train"]["rows"] == n // 2
    all_progress = []
    all_heads, all_report = head._fit_shared_categories(
        features,
        np.zeros(n, dtype=bool),
        epochs=2,
        hyperparameters=params,
        batch_size=2,
        sequence_decoder="ctc",
        training_statistics=True,
        train_on_all_data=True,
        epoch_callback=lambda p: all_progress.append(deepcopy(p)),
    )
    assert all_report == {}
    assert all_heads["shared"]["best_epoch"] == 2
    assert sum(s["rows"] for s in all_progress[-1]["training_statistics"].values()) == n
    assert all_progress[-1]["validation_report"] == {}
    for name, value in all_heads["shared"]["state_dict"].items():
        torch.testing.assert_close(value.cpu(), all_progress[-1]["model_state"][name].cpu())
    resumed, _ = head._fit_shared_categories(
        features,
        np.zeros(n, dtype=bool),
        epochs=2,
        hyperparameters=params,
        batch_size=2,
        sequence_decoder="ctc",
        training_statistics=True,
        train_on_all_data=True,
        resume_state=all_progress[0],
    )
    for name, value in all_heads["shared"]["state_dict"].items():
        torch.testing.assert_close(value, resumed["shared"]["state_dict"][name], atol=0, rtol=0)
    with pytest.raises(ValueError, match="different sequence pairwise loss weight"):
        head._fit_shared_categories(
            features,
            validation,
            epochs=2,
            sequence_decoder="ctc",
            hyperparameters={**params, "sequence_pairwise_loss_weight": 0.2},
            resume_state=all_progress[0],
        )
    with pytest.raises(ValueError, match="Format-31"):
        old_resume = deepcopy(all_progress[0])
        old_resume["architecture"].pop("architecture_version")
        head._fit_shared_categories(
            features,
            validation,
            epochs=2,
            hyperparameters=params,
            sequence_decoder="ctc",
            resume_state=old_resume,
        )
    with pytest.raises(ValueError, match="different sequence training objective"):
        old_objective = deepcopy(all_progress[0])
        old_objective.pop("sequence_training_objective")
        head._fit_shared_categories(
            features, validation, epochs=2, hyperparameters=params,
            sequence_decoder="ctc", resume_state=old_objective,
        )


def test_pairwise_auxiliary_alone_backpropagates_into_active_sequence_model():
    from cuhkx.stage2_head import sequence_pairwise_loss

    m = model()
    v, t, mask, vj = inputs()
    scores = m.forward_sequence(v, t, mask, vjepa_video=vj)
    from cuhkx.sequence_ctc import sequence_ctc_permutation_scores
    sequence_pairwise_loss(sequence_ctc_permutation_scores(scores), torch.tensor([0, 23])).backward()
    assert m.sequence_alignment_key.weight.grad.abs().sum() > 0
    assert m.query_decoder[0].cross_attention[0].in_proj_weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.sequence_blank_scorer.parameters())


def test_independent_attention_parameters_and_storage_across_streams_and_blocks():
    m = model()
    groups = []
    for block in m.query_decoder:
        attentions = [block.cross_attention_for_stream(i) for i in range(10)]
        assert len({id(a) for a in attentions}) == 10
        parameters = [p for a in attentions for p in a.parameters()]
        assert len({id(p) for p in parameters}) == len(parameters)
        assert len({p.data_ptr() for p in parameters}) == len(parameters)
        groups.append({id(p) for a in block.cross_attention for p in a.parameters()})
        assert (
            len(
                [
                    a
                    for a in block.cross_attention.modules()
                    if isinstance(a, torch.nn.MultiheadAttention)
                ]
            )
            == 10
        )
        assert len(block.memory_norms) == 10 and len(block.pair_fusions) == 4
    assert not groups[0] & groups[1]
    assert len({id(p[1].weight) for p in m.stream_projections}) == 8
    assert m.modality_embedding.shape == (10, 16)
    assert len(m.query_decoder) == 2


@pytest.mark.parametrize("stream_index", range(10))
@pytest.mark.parametrize("block_index", range(2))
def test_each_stream_alone_drives_only_its_own_retrieval_gradient(stream_index, block_index):
    m = model()
    block = m.query_decoder[block_index]
    streams = [torch.randn(2, n, 16, requires_grad=True) for n in [64] * 4 + [32] * 4 + [64] * 2]
    weights = [torch.zeros(2, s.shape[1]) for s in streams]
    weights[stream_index].fill_(1)
    query = torch.randn(2, 4, 16)
    result, _, _ = block(
        query, streams, weights, torch.randn(2, 16), category_ids=torch.zeros(2, dtype=torch.long)
    )
    result.square().mean().backward()
    attention = block.cross_attention_for_stream(stream_index)
    assert attention.in_proj_weight.grad.abs().sum() > 0
    assert streams[stream_index].grad.abs().sum() > 0
    for i, stream in enumerate(streams):
        if i != stream_index:
            assert stream.grad is None or not stream.grad.any()
            assert all(p.grad is None or not p.grad.any()
                       for p in block.cross_attention_for_stream(i).parameters())


def test_shared_attention_checkpoint_rejected_and_parameter_increase():
    m = model()
    saved = {"decoder": "shared_category_mist", "architecture": dict(m.config),
             "state_dict": m.state_dict()}
    saved["architecture"].pop("cross_attention_sharing")
    with pytest.raises(ValueError, match="independent_streams"):
        _load_saved_shared_head(saved)
    hidden = 16
    per_attention = 4 * hidden * hidden + 4 * hidden
    assert sum(p.numel() for b in m.query_decoder for p in b.cross_attention.parameters()) == 20 * per_attention
    assert m.config["cross_attention_sharing"] == "independent_streams"


def test_joint_multi_cardinality_shapes_gradients_and_set_equivariance():
    from cuhkx.stage2_head import MULTI_COMBINATION_LABELS, _multi_set_log_probabilities

    m = model()
    v, t, mask, vj = inputs()
    option, count = m.forward_multi(v, t, mask, vjepa_video=vj)
    assert option.shape == count.shape == (2, 4)
    assert not hasattr(m, "multi_cardinality_phi")
    assert not hasattr(m, "multi_evidence_norm")
    assert [
        (a.in_features, a.out_features)
        for a in m.multi_cardinality_rho if isinstance(a, torch.nn.Linear)
    ] == [(41, 64), (64, 4)]
    assert m.multi_cardinality_rho[0].normalized_shape == (41,)
    permutation = [2, 0, 3, 1]
    po, pc = m.forward_multi(v, t[:, permutation], mask, vjepa_video=vj)
    torch.testing.assert_close(po, option[:, permutation], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(pc, count, atol=2e-6, rtol=2e-5)
    sets = _multi_set_log_probabilities(option, count)
    psets = _multi_set_log_probabilities(po, pc)
    mapped = [
        MULTI_COMBINATION_LABELS.index(
            "".join(sorted("ABCD"[permutation["ABCD".index(c)]] for c in label))
        )
        for label in MULTI_COMBINATION_LABELS
    ]
    torch.testing.assert_close(psets, sets[:, mapped], atol=2e-6, rtol=2e-5)
    assert sets.shape == (2, 15)
    torch.testing.assert_close(sets.exp().sum(-1), torch.ones(2))
    torch.nn.functional.nll_loss(sets, torch.tensor([0, 7])).backward()
    for module in (m.multi_option_scorer, m.multi_cardinality_rho):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_format30_rejected_and_format31_strict_roundtrip(tmp_path):
    import json

    m = model()
    config = dict(m.config)
    del config["architecture_version"]
    with pytest.raises(ValueError, match="Format-30"):
        _load_saved_shared_head(
            {
                "decoder": "shared_category_mist",
                "architecture": config,
                "state_dict": m.state_dict(),
            }
        )
    path = tmp_path / "format31.pt"
    torch.save(
        {"decoder": "shared_category_mist", "architecture": m.config, "state_dict": m.state_dict()},
        path,
    )
    restored = _load_saved_shared_head(torch.load(path, weights_only=True))
    v, t, mask, vj = inputs()
    torch.testing.assert_close(
        m.forward_multi(v, t, mask, vjepa_video=vj),
        restored.forward_multi(v, t, mask, vjepa_video=vj),
    )
    assert json.loads(json.dumps(restored.config))["architecture_version"] == 31
