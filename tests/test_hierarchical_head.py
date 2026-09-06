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
        multi_text=np.zeros((n, 15, 512)),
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
    assert set(report) == set(head.TRAINABLE_CATEGORIES)
    head._write_prediction_diagnostics(
        features, (validation,), [saved], params, tmp_path / "smoke.pt"
    )
    records = [
        json.loads(line) for line in (tmp_path / "smoke.predictions.jsonl").read_text().splitlines()
    ]
    assert len(records) == n
    assert {r["split"] for r in records} == {"train", "validation"}
    sequence = next(r for r in records if r["category"] == "sequence")
    assert np.array(sequence["window_action_blank_scores"]).shape == (64, 5)
    assert len(sequence["permutation_probabilities"]) == 24
    from cuhkx.hierarchical_cv_search import summarize_predictions

    stats = summarize_predictions(tmp_path / "smoke.predictions.jsonl")
    assert stats["validation"]["rows"] == n // 2
    assert stats["train"]["rows"] == n // 2
    all_progress = []
    all_heads, all_report = head._fit_shared_categories(
        features, np.zeros(n, dtype=bool), epochs=2, hyperparameters=params,
        batch_size=2, sequence_decoder="ctc", training_statistics=True,
        train_on_all_data=True, epoch_callback=all_progress.append,
    )
    assert all_report == {}
    assert all_heads["shared"]["best_epoch"] == 2
    assert sum(s["rows"] for s in all_progress[-1]["training_statistics"].values()) == n
    assert all_progress[-1]["validation_report"] == {}
    for name, value in all_heads["shared"]["state_dict"].items():
        torch.testing.assert_close(value.cpu(), all_progress[-1]["model_state"][name].cpu())
