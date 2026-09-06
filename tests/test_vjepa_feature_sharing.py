from pathlib import Path

import numpy as np
import torch

from cuhkx.stage2 import MULTI_COMBINATIONS, SEQUENCE_PERMUTATIONS, STAGE2_MODALITIES
from cuhkx.stage2_head import (
    FEATURE_FORMAT_VERSION,
    FeatureSet,
    SharedCategoryMISTHead,
    _apply_saved_shared_sequence,
)


def _write_category_sparse_vjepa_archive(path: Path) -> Path:
    rows, windows, dimension = 3, 64, 8
    vjepa = np.zeros((rows, len(STAGE2_MODALITIES), 32, 16), dtype=np.float32)
    source = np.arange(vjepa.shape[1] * vjepa.shape[2] * vjepa.shape[3], dtype=np.float32)
    vjepa[0] = source.reshape(vjepa.shape[1:])
    np.savez_compressed(
        path,
        format_version=np.asarray(FEATURE_FORMAT_VERSION),
        windows=np.asarray(windows),
        window_counts=np.full(rows, windows),
        default_windows=np.asarray(windows),
        temporal_windows=np.asarray(windows),
        modalities=np.asarray(STAGE2_MODALITIES),
        qa_ids=np.asarray(["single_q", "multi_q", "sequence_q"]),
        paths=np.asarray(["HAU/user1/clip1"] * rows),
        categories=np.asarray(["single", "multi", "sequence"]),
        answers=np.asarray(["A", "AB", "ABCD"]),
        video=np.zeros((rows, len(STAGE2_MODALITIES), windows, dimension), dtype=np.float32),
        modality_mask=np.ones((rows, len(STAGE2_MODALITIES)), dtype=bool),
        text=np.zeros((rows, 4, dimension), dtype=np.float32),
        multi_text=np.zeros((rows, len(MULTI_COMBINATIONS), dimension), dtype=np.float32),
        sequence_text=np.zeros((rows, len(SEQUENCE_PERMUTATIONS), dimension), dtype=np.float32),
        option_mask=np.ones((rows, 4), dtype=bool),
        targets=np.asarray(
            [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=np.float32
        ),
        vjepa_video=vjepa,
    )
    return path


def test_feature_loader_shares_vjepa_with_multi_and_sequence_rows(tmp_path: Path) -> None:
    features = FeatureSet.load(
        _write_category_sparse_vjepa_archive(tmp_path / "category_sparse_vjepa.npz")
    )

    assert features.vjepa_video is not None
    assert np.array_equal(features.vjepa_video[1], features.vjepa_video[0])
    assert np.array_equal(features.vjepa_video[2], features.vjepa_video[0])
    assert np.any(features.vjepa_video[features.categories == "multi"])
    assert np.any(features.vjepa_video[features.categories == "sequence"])


def test_saved_sequence_inference_forwards_vjepa() -> None:
    class SequenceModelSpy:
        received_vjepa: torch.Tensor | None = None

        def forward_sequence(
            self,
            video: torch.Tensor,
            text: torch.Tensor,
            modality_mask: torch.Tensor,
            *,
            vjepa_video: torch.Tensor | None = None,
        ) -> torch.Tensor:
            self.received_vjepa = vjepa_video
            return torch.zeros((video.shape[0], video.shape[2], text.shape[1]))

    model = SequenceModelSpy()
    video = np.zeros((6, 64, 8), dtype=np.float32)
    text = np.zeros((4, 8), dtype=np.float32)
    modality_mask = np.ones(6, dtype=bool)
    vjepa = np.arange(4 * 32 * 16, dtype=np.float32).reshape(4, 32, 16)

    scores = _apply_saved_shared_sequence(
        video,
        text,
        modality_mask,
        model,  # type: ignore[arg-type]
        vjepa_video=vjepa,
    )

    assert scores.shape == (64, 4)
    assert model.received_vjepa is not None
    assert torch.equal(model.received_vjepa[0], torch.from_numpy(vjepa))


def _fusion_model(*, sequence_decoder: str = "ctc") -> SharedCategoryMISTHead:
    return SharedCategoryMISTHead(
        input_dimension=8,
        modalities=4,
        vjepa_dimension=16,
        hidden_dimension=16,
        heads=4,
        iterations=1,
        dropout=0.0,
        sequence_decoder=sequence_decoder,
        sequence_temporal_layers=2,
    )


def test_visual_gate_is_conditioned_balanced_and_availability_aware() -> None:
    torch.manual_seed(4)
    model = _fusion_model().eval()
    query = torch.randn(2, 4, 16)
    iv2 = torch.randn(2, 4, 64, 16)
    vjepa = torch.randn(2, 4, 64, 16)
    availability = torch.tensor(
        [[True, True, True, True], [True, False, True, False]]
    )

    single_gate = model._conditioned_visual_gate(
        query, iv2, vjepa, availability, "single"
    )
    sequence_gate = model._conditioned_visual_gate(
        query, iv2, vjepa, availability, "sequence"
    )
    changed_question_gate = model._conditioned_visual_gate(
        query.roll(1, dims=-1), iv2, vjepa, availability, "single"
    )

    assert single_gate.shape == (2, 4, 1, 1)
    assert torch.all((single_gate > 0) & (single_gate < 1))
    assert 0.35 < float(single_gate.mean()) < 0.65
    assert not torch.allclose(single_gate, sequence_gate)
    assert not torch.allclose(single_gate, changed_question_gate)

    changed_availability = availability.clone()
    changed_availability[0, 0] = False
    availability_gate = model._conditioned_visual_gate(
        query, iv2, vjepa, changed_availability, "single"
    )
    assert not torch.allclose(single_gate[0, 0], availability_gate[0, 0])


def test_sequence_preserves_64_iv2_steps_and_contextualizes_before_ctc() -> None:
    torch.manual_seed(8)
    model = _fusion_model().train()
    video = torch.randn(2, 4, 64, 8, requires_grad=True)
    text = torch.randn(2, 4, 8)
    modality_mask = torch.ones(2, 4, dtype=torch.bool)
    vjepa = torch.randn(2, 4, 32, 16, requires_grad=True)
    observed: dict[str, tuple[int, ...]] = {}

    def record_iv2_shape(_module, inputs, _output) -> None:
        observed["iv2"] = tuple(inputs[0].shape)

    def record_sequence_shape(_module, inputs, output) -> None:
        observed["sequence_input"] = tuple(inputs[0].shape)
        observed["sequence_output"] = tuple(output.shape)

    iv2_hook = model.video_projection.register_forward_hook(record_iv2_shape)
    sequence_hook = model.sequence_temporal_encoder.register_forward_hook(
        record_sequence_shape
    )
    scores = model.forward_sequence(
        video,
        text,
        modality_mask,
        vjepa_video=vjepa,
    )
    iv2_hook.remove()
    sequence_hook.remove()

    assert scores.shape == (2, 64, 5)
    assert observed["iv2"][2] == 64
    assert observed["sequence_input"][2] == 64
    assert observed["sequence_output"][2] == 64

    scores.square().mean().backward()
    assert model.visual_gate[-1].weight.grad is not None
    assert model.sequence_temporal_encoder.blocks[0]["depthwise"].weight.grad is not None
    assert video.grad is not None
    assert vjepa.grad is not None


def test_vjepa_interpolation_matches_iv2_timeline_without_repeating_pairs() -> None:
    source = torch.arange(32, dtype=torch.float32).reshape(1, 1, 32, 1)
    aligned = SharedCategoryMISTHead._align_temporal_features(source, 64)

    assert aligned.shape == (1, 1, 64, 1)
    assert torch.unique(aligned).numel() > 32
    assert not torch.equal(aligned[:, :, 0::2], aligned[:, :, 1::2])


def test_conditioned_fusion_and_temporal_conv_preserve_option_equivariance() -> None:
    torch.manual_seed(12)
    model = _fusion_model().eval()
    video = torch.randn(1, 4, 64, 8)
    text = torch.randn(1, 4, 8)
    modality_mask = torch.ones(1, 4, dtype=torch.bool)
    vjepa = torch.randn(1, 4, 32, 16)
    permutation = torch.tensor([2, 0, 3, 1])

    scores = model.forward_sequence(
        video, text, modality_mask, vjepa_video=vjepa
    )
    permuted_scores = model.forward_sequence(
        video,
        text[:, permutation],
        modality_mask,
        vjepa_video=vjepa,
    )

    torch.testing.assert_close(permuted_scores[..., :4], scores[..., permutation])
    torch.testing.assert_close(permuted_scores[..., 4], scores[..., 4])
