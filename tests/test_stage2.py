from pathlib import Path

import numpy as np
import pytest

import cuhkx.stage2_head as stage2_head
from cuhkx.stage2 import (
    GUMBEL_WINDOW_CATEGORIES,
    GUMBEL_WINDOW_TEMPERATURE,
    SEQUENCE_PERMUTATION_LABELS,
    SINGLE_CHOICE_CATEGORIES,
    STAGE2_MODALITIES,
    STAGE2_MULTIMODAL_MODALITIES,
    _parser,
    average_prompt_embeddings,
    decode_option_scores,
    multi_combination_candidates,
    option_prompts,
    relaxed_window_pool,
    sample_window_indices,
    score_embeddings,
    select_primary_video,
    sequence_permutation_candidates,
    single_choice_option_prompts,
    windows_for_category,
)
from cuhkx.stage2_head import (
    DEFAULT_CV_FOLDS,
    DEFAULT_CV_PATIENCE,
    DEFAULT_CV_SEARCH_POINTS,
    DEFAULT_HEAD_EPOCHS,
    DEFAULT_SEARCH_POINTS,
    EXPECTED_TRAINING_SUBJECTS,
    FEATURE_FORMAT_VERSION,
    FULL_TRAIN_EPOCHS,
    HEAD_FORMAT_VERSION,
    HYPERPARAMETER_RANGES,
    MULTI_COMBINATIONS,
    CandidateMISTHead,
    FeatureSet,
    MixedActivationOptionScorer,
    MultiSetMISTHead,
    SequenceMISTHead,
    SharedCategoryMISTHead,
    TemporalWindowEncoder,
    _apply_saved_head,
    _capture_state,
    _checkpoint_head_sets,
    _classification_logits,
    _decode_multi_combination,
    _decode_multi_set,
    _decode_sequence_candidate,
    _gumbel_softmax_window_pool,
    _initial_parameters,
    _mean_score_probabilities,
    _multi_set_log_probabilities,
    _multi_target_indices,
    _multimodal_logits,
    _multimodal_window_logits,
    _normalized_feature_tensor,
    _numpy_drop_dtw_alignment_cost,
    _numpy_drop_dtw_permutation_scores,
    _numpy_multi_set_log_probabilities,
    _pairwise_pool_windows,
    _pool_windows_to_segments,
    _sample_uniform_hyperparameters,
    _sequence_clustering_loss,
    _sequence_drop_dtw_loss,
    _sequence_target_indices,
    _soft_drop_dtw_alignment_cost,
    _soft_drop_dtw_permutation_scores,
    _videos_by_modality,
    retrain_full_heads,
    subject_cross_validation_masks,
    subject_from_path,
    subject_validation_mask,
    train_heads,
)


def test_normalized_feature_tensor_preserves_source_and_uses_float32() -> None:
    values = np.asarray([[[3.0, 4.0], [0.0, 0.0]]], dtype=np.float16)
    original = values.copy()

    normalized = _normalized_feature_tensor(values, device="cpu")

    assert normalized.dtype.is_floating_point
    assert str(normalized.dtype) == "torch.float32"
    np.testing.assert_array_equal(values, original)
    np.testing.assert_allclose(normalized.numpy()[0, 0], [0.6, 0.8])
    np.testing.assert_array_equal(normalized.numpy()[0, 1], [0.0, 0.0])


def test_window_indices_are_deterministic_and_bounded() -> None:
    indices = sample_window_indices(10, frames=4, windows=3)
    assert indices.shape == (3, 4)
    assert indices.tolist() == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]
    assert indices.min() == 0
    assert indices.max() == 9


def test_all_categories_use_sixty_four_windows() -> None:
    assert windows_for_category("single") == 64
    assert windows_for_category("emotion") == 64
    assert windows_for_category("combination") == 64
    assert windows_for_category("object_interaction") == 64
    assert windows_for_category("multi") == 64
    assert windows_for_category("sequence") == 64


def test_temporal_encoder_shares_information_between_windows_only() -> None:
    import torch

    torch.manual_seed(3)
    encoder = TemporalWindowEncoder(8, heads=2, layers=3, dropout=0.0).eval()
    video = torch.randn(1, 2, 5, 8)
    changed = video.clone()
    changed[:, 0, 0, 0] += 3.0
    mask = torch.tensor([[True, True]])

    original = encoder(video, mask)
    updated = encoder(changed, mask)

    assert not torch.allclose(original[:, 0, 1:], updated[:, 0, 1:])
    assert torch.allclose(original[:, 1], updated[:, 1], atol=1e-6)


def test_shared_model_has_no_window_temporal_encoder_and_keeps_query_decoder() -> None:
    import torch

    model = SharedCategoryMISTHead(
        input_dimension=8,
        modalities=2,
        hidden_dimension=16,
        heads=4,
        iterations=2,
        dropout=0.0,
    )
    video = torch.randn(2, 2, 6, 8)
    text = torch.randn(2, 4, 8)
    modality_mask = torch.ones((2, 2), dtype=torch.bool)

    single = model.forward_classification("single", video, text, modality_mask)
    multi, cardinality = model.forward_multi(video, text, modality_mask)
    sequence = model.forward_sequence(video, text, modality_mask)
    (single.mean() + multi.mean() + cardinality.mean() + sequence.mean()).backward()

    assert single.shape == (2, 4)
    assert multi.shape == cardinality.shape == (2, 4)
    assert sequence.shape == (2, 6, 4)
    assert len(model.visual_projections) == 2
    assert model.visual_projections[0].weight.data_ptr() != (
        model.visual_projections[1].weight.data_ptr()
    )
    assert all(projection.weight.grad is not None for projection in model.visual_projections)
    assert not hasattr(model, "temporal_encoder")
    assert not hasattr(model, "sensor_temporal_encoders")
    assert not any(isinstance(module, TemporalWindowEncoder) for module in model.modules())
    assert model.query_decoder[0].cross_attention.in_proj_weight.grad is not None


def test_selected_categories_use_gumbel_softmax_window_weights() -> None:
    import torch

    assert GUMBEL_WINDOW_CATEGORIES == {"single", "emotion", "object_interaction"}
    video = torch.tensor([[[[0.9, 0.1], [0.2, 0.8], [0.4, 0.3]]]])
    text = torch.eye(2)[None]
    modality_mask = torch.ones((1, 1), dtype=torch.bool)
    parameters = _initial_parameters(1, 2, "cpu")
    window_logits = _multimodal_window_logits(
        video,
        text,
        modality_mask,
        *parameters,
    )
    option_windows = window_logits.transpose(1, 2)
    weights = torch.softmax(option_windows / GUMBEL_WINDOW_TEMPERATURE, dim=-1)
    expected = (weights * option_windows).sum(dim=-1)

    for category in GUMBEL_WINDOW_CATEGORIES:
        actual = _classification_logits(
            video,
            text,
            modality_mask,
            parameters,
            category,
            gumbel_temperature=GUMBEL_WINDOW_TEMPERATURE,
            sample_gumbel=False,
        )
        assert torch.allclose(actual, expected)


def test_gumbel_window_pool_is_reparameterized_and_matches_numpy_at_inference() -> None:
    import torch

    window_logits = torch.tensor(
        [[[0.6, -0.2], [0.3, 0.7], [-0.4, 0.1]]],
        requires_grad=True,
    )
    stochastic = _gumbel_softmax_window_pool(
        window_logits,
        temperature=GUMBEL_WINDOW_TEMPERATURE,
        sample_gumbel=True,
    )
    stochastic.sum().backward()
    assert window_logits.grad is not None
    assert torch.isfinite(window_logits.grad).all()

    deterministic = _gumbel_softmax_window_pool(
        window_logits.detach(),
        temperature=GUMBEL_WINDOW_TEMPERATURE,
        sample_gumbel=False,
    )[0]
    numpy_pooled = relaxed_window_pool(window_logits.detach().numpy()[0])
    assert np.allclose(deterministic.numpy(), numpy_pooled)


def test_hyperparameters_are_sampled_uniformly_and_reproducibly() -> None:
    assert DEFAULT_SEARCH_POINTS == 50
    assert DEFAULT_CV_FOLDS == 5
    assert DEFAULT_CV_SEARCH_POINTS == 10
    assert DEFAULT_HEAD_EPOCHS == 200
    first = _sample_uniform_hyperparameters(points=10, seed=42)
    second = _sample_uniform_hyperparameters(points=10, seed=42)
    assert first == second
    assert len(first) == 10
    assert len({tuple(point.items()) for point in first}) == 10
    for point in first:
        assert point.keys() == HYPERPARAMETER_RANGES.keys()
        for name, value in point.items():
            lower, upper = HYPERPARAMETER_RANGES[name]
            assert lower <= value <= upper


def test_option_prompts_are_category_aware() -> None:
    assert "interacting with a towel" in option_prompts("object_interaction", "a towel")[0]
    assert "Walking and Pouring" in option_prompts("combination", "Walking, Pouring")[0]
    assert "calmly" in option_prompts("emotion", "Calmly")[0]
    assert (
        "Candidate answer: Walking"
        in option_prompts(
            "single",
            "Walking",
            question="Which action is performed?",
        )[-1]
    )


def test_single_choice_prompts_are_question_first_and_candidate_last() -> None:
    assert SINGLE_CHOICE_CATEGORIES == {
        "single",
        "emotion",
        "combination",
        "object_interaction",
    }
    question = "Which object is the person interacting with?"
    for category in SINGLE_CHOICE_CATEGORIES:
        prompts = single_choice_option_prompts(category, "a towel", question=question)
        assert len(prompts) == 3
        assert len(set(prompts)) == 3
        assert all(prompt.startswith(f"Question: {question}\n") for prompt in prompts)
        assert all(prompt.endswith("Candidate option: a towel.") for prompt in prompts)


def test_single_choice_prompt_embeddings_are_equally_weighted_then_normalized() -> None:
    prompt_embeddings = np.asarray([[3.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    single_choice = average_prompt_embeddings(prompt_embeddings, normalize_each=True)
    legacy = average_prompt_embeddings(prompt_embeddings, normalize_each=False)
    assert np.allclose(single_choice, np.sqrt(0.5))
    assert np.isclose(np.linalg.norm(single_choice), 1.0)
    assert legacy[0] > legacy[1]


def test_candidate_mist_updates_every_candidate_for_each_iteration() -> None:
    import torch

    torch.manual_seed(7)
    model = CandidateMISTHead(
        input_dimension=8,
        modalities=2,
        hidden_dimension=16,
        heads=4,
        iterations=2,
        top_k=2,
        dropout=0.0,
    )
    video = torch.randn(2, 2, 4, 8, requires_grad=True)
    text = torch.randn(2, 3, 8, requires_grad=True)
    modality_mask = torch.tensor([[True, True], [True, False]])
    logits, diagnostics = model(
        video,
        text,
        modality_mask,
        return_diagnostics=True,
    )

    assert logits.shape == (2, 3)
    assert len(diagnostics) == 2
    for iteration in diagnostics:
        assert iteration["temporal_weights"].shape == (2, 3, 4)
        assert iteration["modality_weights"].shape == (2, 3, 2, 4)
        assert torch.allclose(iteration["temporal_weights"].sum(dim=-1), torch.ones(2, 3))
        assert (iteration["temporal_weights"] > 0).sum(dim=-1).max().item() == 2
        assert torch.allclose(
            iteration["modality_weights"].sum(dim=2),
            torch.ones(2, 3, 4),
        )
        assert not iteration["modality_weights"][1, :, 1].any()

    logits.sum().backward()
    assert video.grad is not None and torch.isfinite(video.grad).all()
    assert text.grad is not None and torch.isfinite(text.grad).all()


def test_multi_set_head_is_option_permutation_equivariant_and_invariant() -> None:
    import torch

    torch.manual_seed(11)
    model = MultiSetMISTHead(
        input_dimension=8,
        modalities=2,
        hidden_dimension=16,
        heads=4,
        iterations=2,
        top_k=2,
        dropout=0.0,
    ).eval()
    video = torch.randn(2, 2, 4, 8)
    text = torch.randn(2, 4, 8)
    modality_mask = torch.tensor([[True, True], [True, False]])
    permutation = torch.tensor([2, 0, 3, 1])

    option_logits, cardinality_logits = model(video, text, modality_mask)
    permuted_options, permuted_cardinality = model(
        video,
        text[:, permutation],
        modality_mask,
    )

    assert torch.allclose(permuted_options, option_logits[:, permutation], atol=1e-6)
    assert torch.allclose(permuted_cardinality, cardinality_logits, atol=1e-6)


def test_multi_option_scorers_are_mixed_activation_ffns() -> None:
    import torch

    standalone = MultiSetMISTHead(
        input_dimension=8,
        modalities=2,
        hidden_dimension=16,
        heads=4,
        iterations=1,
        dropout=0.0,
    )
    shared = SharedCategoryMISTHead(
        input_dimension=8,
        modalities=2,
        hidden_dimension=16,
        heads=4,
        iterations=1,
        dropout=0.0,
    )

    for scorer in (standalone.scorer, shared.multi_option_scorer):
        assert isinstance(scorer, MixedActivationOptionScorer)
        assert any(isinstance(module, torch.nn.GELU) for module in scorer.modules())
        assert any(isinstance(module, torch.nn.SiLU) for module in scorer.modules())
        assert sum(isinstance(module, torch.nn.Linear) for module in scorer.modules()) == 3


def test_multi_set_loss_is_normalized_and_differentiable() -> None:
    import torch

    option_logits = torch.tensor(
        [[1.2, 0.3, -0.4, 0.8], [-0.2, 0.7, 1.1, -0.5]],
        requires_grad=True,
    )
    cardinality_logits = torch.tensor(
        [[0.1, 1.3, -0.2, -0.8], [0.9, -0.1, 0.4, -0.3]],
        requires_grad=True,
    )
    log_probabilities = _multi_set_log_probabilities(option_logits, cardinality_logits)
    numpy_log_probabilities = _numpy_multi_set_log_probabilities(
        option_logits[0].detach().numpy(),
        cardinality_logits[0].detach().numpy(),
    )

    assert log_probabilities.shape == (2, 15)
    assert torch.allclose(log_probabilities.exp().sum(dim=1), torch.ones(2), atol=1e-6)
    assert np.allclose(log_probabilities[0].detach().numpy(), numpy_log_probabilities)
    loss = torch.nn.functional.nll_loss(log_probabilities, torch.tensor([4, 2]))
    loss.backward()
    assert option_logits.grad is not None and torch.isfinite(option_logits.grad).all()
    assert cardinality_logits.grad is not None and torch.isfinite(cardinality_logits.grad).all()


def test_cardinality_gradient_flows_through_option_scorer() -> None:
    import torch

    torch.manual_seed(13)
    model = MultiSetMISTHead(
        input_dimension=8,
        modalities=2,
        hidden_dimension=16,
        heads=4,
        iterations=1,
        top_k=2,
        dropout=0.0,
    )
    video = torch.randn(2, 2, 4, 8)
    text = torch.randn(2, 4, 8)
    modality_mask = torch.ones((2, 2), dtype=torch.bool)
    _, cardinality_logits = model(video, text, modality_mask)

    torch.nn.functional.cross_entropy(cardinality_logits, torch.tensor([0, 2])).backward()

    assert model.scorer.output.weight.grad is not None
    assert model.scorer.output.weight.grad.abs().sum().item() > 0.0


def test_multi_set_decoder_returns_highest_probability_set() -> None:
    option_logits = np.asarray([3.0, 2.0, -1.0, -2.0], dtype=np.float32)
    cardinality_logits = np.asarray([-2.0, 4.0, -3.0, -4.0], dtype=np.float32)
    assert _decode_multi_set(option_logits, cardinality_logits) == "AB"


def test_multi_options_expand_into_combination_prompts() -> None:
    labels, candidates = multi_combination_candidates(
        {
            "A": "Walking",
            "B": "Sitting down",
            "C": "Pouring",
            "D": "Running",
        }
    )
    assert len(labels) == len(candidates) == 15
    assert labels[5] == "AC"
    assert candidates[5] == "Walking, Pouring"
    assert "Walking and Pouring" in option_prompts("combination", candidates[5])[0]


def test_sequence_options_encode_action_order_explicitly() -> None:
    row = {
        "A": "Walking",
        "B": "Sitting down",
        "C": "Pouring",
        "D": "Running",
    }
    labels, candidates = sequence_permutation_candidates(row)
    assert labels == SEQUENCE_PERMUTATION_LABELS
    assert len(labels) == len(candidates) == 24
    bacd = labels.index("BACD")
    prompts = option_prompts("ordered_sequence", candidates[bacd])
    assert "first Sitting down, second Walking, third Pouring, finally Running" in prompts[0]
    assert "first performs Sitting down" in prompts[1]


def test_embedding_scores_and_category_decoders() -> None:
    video = np.asarray([[1.0, 0.0], [0.8, 0.2]], dtype=np.float32)
    text = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    global_scores, window_scores = score_embeddings(video, text)

    assert decode_option_scores("single", "AB", global_scores) == "A"
    assert decode_option_scores("multi", "AB", [0.70, 0.68], multi_margin=0.03) == "AB"
    assert (
        decode_option_scores(
            "sequence",
            "AB",
            global_scores,
            window_scores=window_scores[:, ::-1],
        )
        == "BA"
    )


def test_sequence_decoder_uses_peak_window_order() -> None:
    temporal = np.asarray(
        [
            [0.9, 0.1, 0.2],
            [0.2, 0.8, 0.3],
            [0.1, 0.2, 0.95],
        ]
    )
    assert decode_option_scores("sequence", "ABC", [0.4, 0.4, 0.4], window_scores=temporal) == "ABC"
    assert (
        decode_option_scores(
            "sequence",
            "ABC",
            [0.4, 0.4, 0.4],
            window_scores=temporal,
            sequence_strategy="expected",
        )
        == "ABC"
    )


def test_consecutive_pair_pooling_produces_four_segments() -> None:
    video = np.arange(8, dtype=np.float32).reshape(1, 8, 1)
    pooled = _pairwise_pool_windows(video)
    assert pooled.shape == (1, 4, 1)
    assert pooled[0, :, 0].tolist() == [0.5, 2.5, 4.5, 6.5]


def test_sixteen_windows_pool_into_four_segments() -> None:
    video = np.arange(16, dtype=np.float32).reshape(1, 16, 1)
    pooled = _pool_windows_to_segments(video)
    assert pooled.shape == (1, 4, 1)
    assert pooled[0, :, 0].tolist() == [1.5, 5.5, 9.5, 13.5]


def test_sequence_decoder_checks_all_ordered_text_candidates() -> None:
    logits = np.zeros(24, dtype=np.float32)
    bacd = SEQUENCE_PERMUTATION_LABELS.index("BACD")
    logits[bacd] = 2.0
    assert _decode_sequence_candidate(logits) == "BACD"
    assert _sequence_target_indices(np.asarray(["ABCD", "BACD"])).tolist() == [0, bacd]


def test_multi_combination_decoder_checks_all_nonempty_subsets() -> None:
    assert len(MULTI_COMBINATIONS) == 15
    assert _multi_target_indices(np.asarray(["A", "CA", "ABCD"])).tolist() == [0, 5, 14]
    logits = np.zeros(15, dtype=np.float32)
    logits[4] = 1.8
    assert _decode_multi_combination(logits) == "AB"


def test_attended_candidate_training_and_prediction_math_match() -> None:
    import torch

    rng = np.random.default_rng(7)
    video = rng.normal(size=(4, 5, 6)).astype(np.float32)
    candidate_text = rng.normal(size=(15, 6)).astype(np.float32)
    modality_mask = np.asarray([True, True, False, True])
    parameters = _initial_parameters(4, 6, "cpu")

    torch_logits = _multimodal_logits(
        torch.from_numpy(video[None]),
        torch.from_numpy(candidate_text[None]),
        torch.from_numpy(modality_mask[None]),
        *parameters,
    )[0]
    saved = _capture_state(parameters)
    numpy_logits = _apply_saved_head(
        video,
        candidate_text,
        modality_mask,
        saved,
    )
    assert np.allclose(torch_logits.detach().numpy(), numpy_logits, atol=1e-5)


def test_depth_color_is_the_primary_stage2_video() -> None:
    videos = [Path("clip/Depth/Depth.mp4"), Path("clip/Depth_Color/Depth_Color.mp4")]
    assert select_primary_video(videos) == videos[1]


def test_stage2_indexes_all_supported_modalities() -> None:
    videos = [
        Path("clip/Depth/Depth.mp4"),
        Path("clip/Depth_Color/Depth_Color.mp4"),
        Path("clip/IR/IR.mp4"),
        Path("clip/Thermal/Thermal.mp4"),
        Path("clip/Other/Other.mp4"),
    ]
    assert tuple(_videos_by_modality(videos)) == STAGE2_MODALITIES


def test_subject_split_keeps_a_user_together() -> None:
    paths = np.asarray(
        [
            "HAU/user1/1-1-1",
            "HARn/0_Wash_face/user1/1-1-2",
            "HAU/user2/1-1-1",
            "HARn/0_Wash_face/user3/1-1-2",
        ]
    )
    mask = subject_validation_mask(paths, seed=7, fraction=0.34)
    assert mask[0] == mask[1]
    assert subject_from_path(paths[1]) == "user1"
    assert mask.any() and not mask.all()


def test_subject_cross_validation_covers_every_row_once() -> None:
    paths = np.asarray(
        [
            "HAU/user1/clip1",
            "HARn/action/user1/clip2",
            "HAU/user2/clip",
            "HAU/user3/clip",
            "HAU/user4/clip",
            "HAU/user5/clip",
        ]
    )
    first = subject_cross_validation_masks(paths, folds=3, seed=7)
    second = subject_cross_validation_masks(paths, folds=3, seed=7)
    assert len(first) == 3
    assert all(np.array_equal(left, right) for left, right in zip(first, second, strict=True))
    assert np.stack(first).sum(axis=0).tolist() == [1] * len(paths)
    assert all(mask[0] == mask[1] for mask in first)


def test_five_fold_cv_partitions_all_18_subjects_once() -> None:
    paths = np.asarray(
        [f"HAU/user{subject}/clip{row}" for subject in range(1, 19) for row in range(2)]
    )
    subjects = np.asarray([subject_from_path(path) for path in paths])
    masks = subject_cross_validation_masks(paths)
    validation_groups = [set(subjects[mask].tolist()) for mask in masks]
    assert len(masks) == 5
    assert sorted(map(len, validation_groups)) == [3, 3, 4, 4, 4]
    assert sorted(18 - len(group) for group in validation_groups) == [14, 14, 14, 15, 15]
    assert len(set.union(*validation_groups)) == 18
    assert sum(len(group) for group in validation_groups) == 18
    assert all(set(subjects[~mask]).isdisjoint(subjects[mask]) for mask in masks)
    assert np.stack(masks).sum(axis=0).tolist() == [1] * len(paths)


def _write_single_category_features(path: Path, subjects: int) -> Path:
    count = subjects
    video = np.zeros((count, len(STAGE2_MODALITIES), 2, 2), dtype=np.float32)
    modality_mask = np.zeros((count, len(STAGE2_MODALITIES)), dtype=bool)
    text = np.zeros((count, 4, 2), dtype=np.float32)
    option_mask = np.zeros((count, 4), dtype=bool)
    targets = np.zeros((count, 4), dtype=np.float32)
    answers = []
    for index in range(count):
        target = index % 2
        video[index, 0, :, target] = 1.0
        modality_mask[index, 0] = True
        text[index, 0, 0] = 1.0
        text[index, 1, 1] = 1.0
        option_mask[index, :2] = True
        targets[index, target] = 1.0
        answers.append("AB"[target])
    np.savez_compressed(
        path,
        format_version=np.asarray(FEATURE_FORMAT_VERSION),
        windows=np.asarray(2),
        window_counts=np.full(count, 2),
        default_windows=np.asarray(2),
        temporal_windows=np.asarray(2),
        modalities=np.asarray(STAGE2_MODALITIES),
        qa_ids=np.asarray([f"q{index}" for index in range(count)]),
        paths=np.asarray([f"HAU/user{index + 1}/clip" for index in range(count)]),
        categories=np.asarray(["single"] * count),
        answers=np.asarray(answers),
        video=video,
        modality_mask=modality_mask,
        text=text,
        multi_text=np.zeros((count, len(MULTI_COMBINATIONS), 2), dtype=np.float32),
        sequence_text=np.zeros(
            (count, len(SEQUENCE_PERMUTATION_LABELS), 2), dtype=np.float32
        ),
        option_mask=option_mask,
        targets=targets,
    )
    return path


def test_cv_and_full_retraining_defaults_are_explicit() -> None:
    import inspect

    assert DEFAULT_CV_FOLDS == 5
    assert DEFAULT_CV_PATIENCE == 30
    assert DEFAULT_HEAD_EPOCHS == FULL_TRAIN_EPOCHS == 200
    assert EXPECTED_TRAINING_SUBJECTS == 18
    signature = inspect.signature(train_heads)
    assert signature.parameters["folds"].default == 5
    assert signature.parameters["patience"].default == 30
    args = _parser().parse_args(["train-head", "--features", "features.npz"])
    assert args.folds == 5
    assert args.epochs == 200
    assert args.patience == 30


def test_cv_early_stopping_restores_best_epoch(tmp_path: Path, monkeypatch) -> None:
    import torch

    features = FeatureSet.load(_write_single_category_features(tmp_path / "features.npz", 4))
    validation = subject_validation_mask(features.paths, seed=7)
    parameters = _sample_uniform_hyperparameters(points=1, seed=7)[0]
    monkeypatch.setattr(stage2_head, "_aggregate_validation_accuracy", lambda _: (0.5, 0.5))
    torch.manual_seed(7)
    heads, report = stage2_head._fit_shared_categories(
        features,
        validation,
        epochs=10,
        patience=2,
        hyperparameters=parameters,
    )
    assert heads["shared"]["best_epoch"] == 1
    assert heads["shared"]["epochs_trained"] == 3
    assert report["single"]["best_epoch"] == 1
    assert report["single"]["epochs_trained"] == 3


def test_full_retraining_uses_all_18_subjects_and_no_cv_weights(tmp_path: Path) -> None:
    import torch

    features_path = _write_single_category_features(
        tmp_path / "features.npz", EXPECTED_TRAINING_SUBJECTS
    )
    features = FeatureSet.load(features_path)
    hyperparameters = _sample_uniform_hyperparameters(points=1, seed=7)[0]
    cv_path = tmp_path / "stage2_heads_cv.pt"
    torch.save(
        {
            "format_version": HEAD_FORMAT_VERSION,
            "training_mode": "cross_validation",
            "dimension": int(features.video.shape[-1]),
            "modalities": list(features.modalities),
            "imu_encoder": features.imu_encoder,
            "imu_contract": features.imu_contract,
            "skeleton_encoder": features.skeleton_encoder,
            "skeleton_contract": features.skeleton_contract,
            "radar_encoder": features.radar_encoder,
            "radar_contract": features.radar_contract,
            "default_windows": int(features.default_windows),
            "temporal_windows": int(features.temporal_windows),
            "seed": 7,
            "sequence_decoder": "drop_dtw",
            "best_hyperparameters": hyperparameters,
            "fold_heads": [{"shared": {"architecture": {"sequence_decoder": "drop_dtw"}}}],
            "search": {"best_trial": 1, "best_hyperparameters": hyperparameters},
        },
        cv_path,
    )
    output = tmp_path / "stage2_heads_full.pt"
    retrain_full_heads(features_path, cv_checkpoint_path=cv_path, output=output, epochs=2)
    checkpoint = torch.load(output, map_location="cpu", weights_only=True)
    assert checkpoint["training_mode"] == "full_data"
    assert "heads" in checkpoint and "fold_heads" not in checkpoint
    assert checkpoint["epochs"] == checkpoint["heads"]["shared"]["epochs_trained"] == 2
    assert checkpoint["training_subject_count"] == EXPECTED_TRAINING_SUBJECTS
    assert len(checkpoint["training_subjects"]) == EXPECTED_TRAINING_SUBJECTS
    assert checkpoint["training_rows"] == EXPECTED_TRAINING_SUBJECTS
    assert checkpoint["validation_subjects"] == []
    assert checkpoint["report"]["single"]["training_rows"] == EXPECTED_TRAINING_SUBJECTS
    assert checkpoint["report"]["single"]["validation_rows"] == 0
    assert checkpoint["report"]["single"]["state_selection"] == "final_epoch"
    assert checkpoint["initialization"] == "fresh_random"
    assert checkpoint["source_checkpoint_weights_loaded"] is False


def test_checkpoint_mode_controls_ensemble_selection() -> None:
    cv_folds = [{"shared": {"id": 1}}, {"shared": {"id": 2}}]
    full_heads = {"shared": {"id": 3}}
    assert _checkpoint_head_sets(
        {"training_mode": "cross_validation", "fold_heads": cv_folds}
    ) == cv_folds
    assert _checkpoint_head_sets(
        {"training_mode": "full_data", "heads": full_heads, "fold_heads": cv_folds}
    ) == [full_heads]


def test_fold_score_ensemble_averages_probabilities() -> None:
    scores = [
        np.asarray([0.0, 1.0], dtype=np.float32),
        np.asarray([2.0, 0.0], dtype=np.float32),
    ]
    actual = _mean_score_probabilities(scores)
    expected = np.mean(
        [
            np.exp(score - score.max()) / np.exp(score - score.max()).sum()
            for score in scores
        ],
        axis=0,
    )
    assert np.allclose(actual, expected)


@pytest.mark.parametrize("with_sensors", [False, True])
def test_lightweight_head_training_writes_a_safe_checkpoint(
    tmp_path: Path, with_sensors: bool
) -> None:
    import torch

    count = 8
    modalities = STAGE2_MULTIMODAL_MODALITIES if with_sensors else STAGE2_MODALITIES
    video = np.zeros((count, len(modalities), 2, 2), dtype=np.float32)
    modality_mask = np.zeros((count, len(modalities)), dtype=bool)
    text = np.zeros((count, 4, 2), dtype=np.float32)
    multi_text = np.zeros((count, len(MULTI_COMBINATIONS), 2), dtype=np.float32)
    sequence_text = np.zeros((count, len(SEQUENCE_PERMUTATION_LABELS), 2), dtype=np.float32)
    mask = np.zeros((count, 4), dtype=bool)
    targets = np.zeros((count, 4), dtype=np.float32)
    for index in range(count):
        target = index % 2
        video[index, 0, :, target] = 1.0
        modality_mask[index, 0] = True
        if index % 3:
            video[index, 1, :, target] = 1.0
            modality_mask[index, 1] = True
        if with_sensors:
            video[index, -2:, :, target] = 1.0
            modality_mask[index, -2:] = True
        text[index, 0, 0] = 1.0
        text[index, 1, 1] = 1.0
        mask[index, :2] = True
        targets[index, target] = 1.0

    features_path = tmp_path / "features.npz"
    np.savez_compressed(
        features_path,
        format_version=np.asarray(FEATURE_FORMAT_VERSION),
        windows=np.asarray(2),
        window_counts=np.full(count, 2),
        default_windows=np.asarray(2),
        temporal_windows=np.asarray(2),
        modalities=np.asarray(modalities),
        qa_ids=np.asarray([f"q{index}" for index in range(count)]),
        paths=np.asarray([f"HAU/user{index // 2 + 1}/clip" for index in range(count)]),
        categories=np.asarray(["single"] * count),
        answers=np.asarray(["A" if index % 2 == 0 else "B" for index in range(count)]),
        video=video,
        modality_mask=modality_mask,
        text=text,
        multi_text=multi_text,
        sequence_text=sequence_text,
        option_mask=mask,
        targets=targets,
    )
    output = tmp_path / "heads.pt"
    train_heads(features_path, output=output, epochs=3, seed=7, search_points=1, folds=2)

    checkpoint = torch.load(output, map_location="cpu", weights_only=True)
    assert checkpoint["format_version"] == HEAD_FORMAT_VERSION
    assert checkpoint["training_mode"] == "cross_validation"
    assert checkpoint["search"]["method"] == "subject_grouped_kfold_uniform_random"
    assert checkpoint["search"]["points"] == 1
    assert tuple(checkpoint["modalities"]) == modalities
    assert "heads" not in checkpoint
    assert len(checkpoint["fold_heads"]) == 2
    assert checkpoint["cross_validation"]["folds"] == 2
    assert checkpoint["report"]["single"]["validation_rows"] == count
    representative = checkpoint["fold_heads"][0]["shared"]
    assert representative["decoder"] == "shared_category_mist"
    assert representative["shared_temporal_encoder"] is False
    assert representative["independent_sensor_temporal_encoders"] is False
    assert representative["shared_temporal_encoders_across_categories"] is False
    assert representative["window_temporal_encoders"] == 0
    assert representative["architecture"]["sensor_modalities"] == (
        2 if with_sensors else 0
    )
    for fold in checkpoint["fold_heads"]:
        state = fold["shared"]["state_dict"]
        assert not any("temporal_encoder" in name for name in state)
    assert representative["shared_query_decoder"] is True
    assert representative["architecture"]["iterations"] == 2
    assert representative["architecture"]["temporal_encoder_layers"] == 0
    assert representative["architecture"]["visual_temporal_encoder"] == "none"
    assert checkpoint["report"]["single"]["epochs_trained_by_fold"] == [3, 3]
    diagnostics = checkpoint["cross_validation"]["fold_diagnostics"]
    assert all(
        set(item["training_subjects"]).isdisjoint(item["validation_subjects"])
        for item in diagnostics
    )
    assert sorted(subject for item in diagnostics for subject in item["validation_subjects"]) == [
        "user1",
        "user2",
        "user3",
        "user4",
    ]


def test_multi_head_trains_with_individual_option_queries_and_set_loss(tmp_path: Path) -> None:
    import torch

    count = 8
    windows = 16
    dimension = 8
    video = np.zeros((count, len(STAGE2_MODALITIES), windows, dimension), dtype=np.float32)
    modality_mask = np.ones((count, len(STAGE2_MODALITIES)), dtype=bool)
    text = np.repeat(np.eye(dimension, dtype=np.float32)[None, :4, :], count, axis=0)
    multi_text = np.zeros((count, len(MULTI_COMBINATIONS), dimension), dtype=np.float32)
    sequence_text = np.zeros(
        (count, len(SEQUENCE_PERMUTATION_LABELS), dimension),
        dtype=np.float32,
    )
    option_mask = np.ones((count, 4), dtype=bool)
    answers = np.asarray(["A" if row % 2 == 0 else "AB" for row in range(count)])
    targets = np.zeros((count, 4), dtype=np.float32)
    for row, answer in enumerate(answers):
        for letter in answer:
            option = ord(letter) - ord("A")
            video[row, :, row % windows, option] = 1.0
            targets[row, option] = 1.0

    features_path = tmp_path / "multi_features.npz"
    np.savez_compressed(
        features_path,
        format_version=np.asarray(FEATURE_FORMAT_VERSION),
        windows=np.asarray(windows),
        window_counts=np.full(count, windows),
        default_windows=np.asarray(8),
        temporal_windows=np.asarray(windows),
        modalities=np.asarray(STAGE2_MODALITIES),
        qa_ids=np.asarray([f"q{index}" for index in range(count)]),
        paths=np.asarray([f"HAU/user{index // 2 + 1}/clip" for index in range(count)]),
        categories=np.asarray(["multi"] * count),
        answers=answers,
        video=video,
        modality_mask=modality_mask,
        text=text,
        multi_text=multi_text,
        sequence_text=sequence_text,
        option_mask=option_mask,
        targets=targets,
    )
    output = tmp_path / "multi_heads.pt"
    train_heads(features_path, output=output, epochs=1, seed=7, search_points=1, folds=1)

    checkpoint = torch.load(output, map_location="cpu", weights_only=True)
    assert checkpoint["heads"]["shared"]["decoder"] == "shared_category_mist"
    assert checkpoint["report"]["multi"]["decoder"] == (
        "shared_query_decoder_cardinality_set"
    )
    assert checkpoint["report"]["multi"]["classes"] == 15
    assert checkpoint["report"]["multi"]["cardinalities"] == 4
    assert checkpoint["report"]["multi"]["loss"] == "normalized_set_negative_log_likelihood"
    assert checkpoint["report"]["multi"]["shared_temporal_encoder"] is False
    assert checkpoint["report"]["multi"]["window_temporal_encoders"] == 0
    assert checkpoint["report"]["multi"]["shared_query_decoder"] is True
    assert checkpoint["report"]["multi"]["epochs_trained"] == 1
    assert 0.0 <= checkpoint["report"]["multi"]["validation_exact_accuracy"] <= 1.0


def test_sequence_mist_is_option_permutation_equivariant() -> None:
    import torch

    torch.manual_seed(17)
    model = SequenceMISTHead(
        input_dimension=8,
        modalities=2,
        hidden_dimension=16,
        heads=4,
        iterations=2,
        dropout=0.0,
    ).eval()
    video = torch.randn(2, 2, 6, 8)
    text = torch.randn(2, 4, 8)
    modality_mask = torch.tensor([[True, True], [True, False]])
    permutation = torch.tensor([2, 0, 3, 1])

    scores = model(video, text, modality_mask)
    permuted_scores = model(video, text[:, permutation], modality_mask)

    assert scores.shape == (2, 6, 4)
    assert torch.allclose(permuted_scores, scores[:, :, permutation], atol=1e-6)


def test_drop_dtw_sequence_scores_match_numpy_and_respect_action_order() -> None:
    import torch

    window_scores = np.zeros((16, 4), dtype=np.float32)
    for timestamps, option in zip(
        ((1, 2), (5, 6), (9, 10), (13, 14)),
        (1, 0, 2, 3),
        strict=True,
    ):
        window_scores[np.asarray(timestamps), option] = 8.0

    torch_scores = _soft_drop_dtw_permutation_scores(
        torch.from_numpy(window_scores[None]),
    )[0]
    numpy_scores = _numpy_drop_dtw_permutation_scores(window_scores)
    assert np.allclose(torch_scores.numpy(), numpy_scores, atol=1e-5)
    assert _decode_sequence_candidate(numpy_scores) == "BACD"


def test_drop_dtw_drops_background_and_requires_every_action() -> None:
    import torch

    match_costs = np.asarray(
        [
            [0.1, 0.1, 5.0, 5.0, 5.0, 5.0],
            [5.0, 5.0, 5.0, 5.0, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    drop_costs = np.ones(6, dtype=np.float32)
    numpy_cost = _numpy_drop_dtw_alignment_cost(match_costs, drop_costs)
    torch_cost = _soft_drop_dtw_alignment_cost(
        torch.from_numpy(match_costs),
        torch.from_numpy(drop_costs),
    )
    assert np.isclose(torch_cost.item(), numpy_cost, atol=1e-5)
    assert numpy_cost < 3.0

    missing_action = match_costs.copy()
    missing_action[1] = 10.0
    assert _numpy_drop_dtw_alignment_cost(missing_action, drop_costs) > 5.0


def test_paper_drop_dtw_can_match_adjacent_actions_to_one_window() -> None:
    import torch

    match_costs = np.asarray([[0.1], [0.1]], dtype=np.float32)
    drop_costs = np.asarray([1.0], dtype=np.float32)
    numpy_cost = _numpy_drop_dtw_alignment_cost(match_costs, drop_costs)
    torch_cost = _soft_drop_dtw_alignment_cost(
        torch.from_numpy(match_costs), torch.from_numpy(drop_costs)
    )

    assert np.isclose(numpy_cost, 0.2)
    assert np.isclose(torch_cost.item(), numpy_cost)


def test_clustering_loss_prefers_distinct_action_visual_correspondences() -> None:
    import torch

    actions = torch.eye(4).unsqueeze(0)
    aligned_video = torch.eye(4).unsqueeze(0)
    collapsed_video = torch.zeros((1, 4, 4))
    collapsed_video[:, :, 0] = 1.0

    aligned = _sequence_clustering_loss(aligned_video, actions, temperature=0.05)
    collapsed = _sequence_clustering_loss(collapsed_video, actions, temperature=0.05)

    assert aligned < collapsed


def test_drop_dtw_and_clustering_losses_backpropagate() -> None:
    import torch

    torch.manual_seed(23)
    window_scores = torch.randn((2, 8, 4), requires_grad=True)
    video_features = torch.randn((2, 8, 6), requires_grad=True)
    action_features = torch.randn((2, 4, 6), requires_grad=True)
    targets = torch.tensor([0, 23])
    loss = _sequence_drop_dtw_loss(window_scores, targets)
    loss = loss + _sequence_clustering_loss(video_features, action_features)
    loss.backward()

    assert window_scores.grad is not None
    assert torch.isfinite(window_scores.grad).all()
    assert (window_scores.grad.abs() > 0).sum().item() > window_scores.shape[1]
    assert video_features.grad is not None
    assert torch.isfinite(video_features.grad).all()
    assert action_features.grad is not None
    assert torch.isfinite(action_features.grad).all()


def test_sequence_head_trains_with_drop_dtw_transformer(tmp_path: Path) -> None:
    import torch

    count = 8
    windows = 16
    dimension = 4
    video = np.zeros(
        (count, len(STAGE2_MODALITIES), windows, dimension),
        dtype=np.float32,
    )
    modality_mask = np.ones((count, len(STAGE2_MODALITIES)), dtype=bool)
    text = np.repeat(np.eye(dimension, dtype=np.float32)[None, :4, :], count, axis=0)
    multi_text = np.zeros(
        (count, len(MULTI_COMBINATIONS), dimension),
        dtype=np.float32,
    )
    sequence_text = np.zeros((count, len(SEQUENCE_PERMUTATION_LABELS), dimension), dtype=np.float32)
    option_mask = np.ones((count, 4), dtype=bool)
    answers: list[str] = []
    for row in range(count):
        order = "ABCD" if row % 2 == 0 else "DCBA"
        answers.append(order)
        for timestamp, letter in zip((1, 5, 9, 13), order, strict=True):
            option = ord(letter) - ord("A")
            video[row, :, timestamp, option] = 1.0

    features_path = tmp_path / "sequence_features.npz"
    np.savez_compressed(
        features_path,
        format_version=np.asarray(FEATURE_FORMAT_VERSION),
        windows=np.asarray(windows),
        window_counts=np.full(count, windows),
        default_windows=np.asarray(8),
        temporal_windows=np.asarray(16),
        modalities=np.asarray(STAGE2_MODALITIES),
        qa_ids=np.asarray([f"q{index}" for index in range(count)]),
        paths=np.asarray([f"HAU/user{index // 2 + 1}/clip" for index in range(count)]),
        categories=np.asarray(["sequence"] * count),
        answers=np.asarray(answers),
        video=video,
        modality_mask=modality_mask,
        text=text,
        multi_text=multi_text,
        sequence_text=sequence_text,
        option_mask=option_mask,
        targets=np.ones((count, 4), dtype=np.float32),
    )
    output = tmp_path / "sequence_heads.pt"
    train_heads(features_path, output=output, epochs=3, seed=7, search_points=1, folds=1)

    checkpoint = torch.load(output, map_location="cpu", weights_only=True)
    assert set(checkpoint["heads"]) == {"shared"}
    assert checkpoint["heads"]["shared"]["decoder"] == "shared_category_mist"
    assert checkpoint["report"]["sequence"]["temporal_windows"] == 16
    assert checkpoint["heads"]["shared"]["architecture"]["temporal_encoder_layers"] == 0
    assert checkpoint["heads"]["shared"]["architecture"]["visual_temporal_encoder"] == "none"
    assert checkpoint["report"]["sequence"]["alignment"] == (
        "differentiable_one_sided_drop_dtw"
    )
    assert checkpoint["report"]["sequence"]["decoder"] == (
        "shared_query_decoder_drop_dtw"
    )
    sequence_report = checkpoint["report"]["sequence"]
    shared_head = checkpoint["heads"]["shared"]
    assert 0.5 <= sequence_report["match_temperature"] <= 2.0
    assert 20.0 <= sequence_report["drop_percentile"] <= 50.0
    assert 0.05 <= sequence_report["drop_dtw_temperature"] <= 0.5
    assert shared_head["sequence_match_temperature"] == sequence_report[
        "match_temperature"
    ]
    assert shared_head["sequence_drop_percentile"] == sequence_report[
        "drop_percentile"
    ]
    assert shared_head["sequence_drop_dtw_temperature"] == sequence_report[
        "drop_dtw_temperature"
    ]
    assert checkpoint["report"]["sequence"]["action_drops"] == "forbidden"
    assert checkpoint["report"]["sequence"]["video_window_drops"] == "interspersed"
    assert checkpoint["report"]["sequence"]["training_objective"] == (
        "L_dtw + L_clust"
    )
    assert checkpoint["report"]["sequence"]["score_loss"] == (
        "gold_order_drop_dtw_alignment_cost"
    )
    assert checkpoint["report"]["sequence"]["clustering_loss"] == (
        "identity_visual_text_correspondence"
    )
    assert checkpoint["report"]["sequence"]["reversal_probability"] == 0.5
    assert checkpoint["report"]["sequence"]["shared_temporal_encoder"] is False
    assert checkpoint["report"]["sequence"]["window_temporal_encoders"] == 0
    assert checkpoint["report"]["sequence"]["shared_query_decoder"] is True
    assert checkpoint["report"]["sequence"]["epochs_trained"] == 3
    assert 0.0 <= checkpoint["report"]["sequence"]["validation_exact_accuracy"] <= 1.0
