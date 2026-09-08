from pathlib import Path

import numpy as np

from cuhkx.stage2 import (
    GUMBEL_WINDOW_CATEGORIES,
    GUMBEL_WINDOW_TEMPERATURE,
    SEQUENCE_PERMUTATION_LABELS,
    STAGE2_MODALITIES,
    decode_option_scores,
    multi_combination_candidates,
    option_prompts,
    relaxed_window_pool,
    sample_window_indices,
    score_embeddings,
    select_primary_video,
    sequence_permutation_candidates,
    windows_for_category,
)
from cuhkx.stage2_head import (
    DEFAULT_HEAD_EPOCHS,
    DEFAULT_SEARCH_POINTS,
    FEATURE_FORMAT_VERSION,
    HEAD_FORMAT_VERSION,
    HYPERPARAMETER_RANGES,
    MULTI_COMBINATIONS,
    _apply_saved_head,
    _capture_state,
    _classification_logits,
    _decode_multi_combination,
    _decode_sequence_candidate,
    _gumbel_softmax_window_pool,
    _initial_parameters,
    _monotonic_permutation_scores,
    _multi_target_indices,
    _multimodal_logits,
    _multimodal_window_logits,
    _numpy_monotonic_permutation_scores,
    _pairwise_pool_windows,
    _pool_windows_to_segments,
    _sample_uniform_hyperparameters,
    _sequence_target_indices,
    _videos_by_modality,
    subject_from_path,
    subject_validation_mask,
    train_heads,
)


def test_window_indices_are_deterministic_and_bounded() -> None:
    indices = sample_window_indices(10, frames=4, windows=3)
    assert indices.shape == (3, 4)
    assert indices.tolist() == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]
    assert indices.min() == 0
    assert indices.max() == 9


def test_all_categories_use_sixteen_windows() -> None:
    assert windows_for_category("single") == 16
    assert windows_for_category("emotion") == 16
    assert windows_for_category("combination") == 16
    assert windows_for_category("object_interaction") == 16
    assert windows_for_category("multi") == 16
    assert windows_for_category("sequence") == 16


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


def test_lightweight_head_training_writes_a_safe_checkpoint(tmp_path: Path) -> None:
    import torch

    count = 8
    video = np.zeros((count, len(STAGE2_MODALITIES), 2, 2), dtype=np.float32)
    modality_mask = np.zeros((count, len(STAGE2_MODALITIES)), dtype=bool)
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
        modalities=np.asarray(STAGE2_MODALITIES),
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
    train_heads(features_path, output=output, epochs=3, seed=7, search_points=1)

    checkpoint = torch.load(output, map_location="cpu", weights_only=True)
    assert checkpoint["format_version"] == HEAD_FORMAT_VERSION
    assert checkpoint["search"]["method"] == "uniform_random"
    assert checkpoint["search"]["points"] == 1
    assert tuple(checkpoint["modalities"]) == STAGE2_MODALITIES
    assert "single" in checkpoint["heads"]
    assert checkpoint["heads"]["single"]["temporal_pooling"] == "gumbel_softmax"


def test_multi_head_trains_with_fifteen_text_candidates(tmp_path: Path) -> None:
    import torch

    count = 8
    windows = 16
    dimension = len(MULTI_COMBINATIONS)
    video = np.zeros((count, len(STAGE2_MODALITIES), windows, dimension), dtype=np.float32)
    modality_mask = np.ones((count, len(STAGE2_MODALITIES)), dtype=bool)
    text = np.repeat(
        np.eye(dimension, dtype=np.float32)[None, :4, :],
        count,
        axis=0,
    )
    multi_text = np.repeat(
        np.eye(dimension, dtype=np.float32)[None, :, :],
        count,
        axis=0,
    )
    sequence_text = np.zeros(
        (count, len(SEQUENCE_PERMUTATION_LABELS), dimension),
        dtype=np.float32,
    )
    option_mask = np.ones((count, 4), dtype=bool)
    answers = np.asarray(["A" if row % 2 == 0 else "AB" for row in range(count)])
    targets = np.zeros((count, 4), dtype=np.float32)
    for row, answer in enumerate(answers):
        candidate = _multi_target_indices(np.asarray([answer]))[0]
        video[row, :, row % windows, candidate] = 1.0
        for letter in answer:
            option = ord(letter) - ord("A")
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
    train_heads(features_path, output=output, epochs=1, seed=7, search_points=1)

    checkpoint = torch.load(output, map_location="cpu", weights_only=True)
    assert checkpoint["heads"]["multi"]["decoder"] == "fifteen_text_option_classification"
    assert checkpoint["report"]["multi"]["classes"] == 15
    assert checkpoint["report"]["multi"]["temporal_pooling"] == "attention"
    assert checkpoint["report"]["multi"]["validation_exact_accuracy"] == 1.0


def test_monotonic_sequence_scores_match_numpy_and_respect_action_order() -> None:
    import torch

    window_scores = np.zeros((16, 4), dtype=np.float32)
    for timestamp, option in zip((1, 5, 9, 13), (1, 0, 2, 3), strict=True):
        window_scores[timestamp, option] = 4.0

    torch_scores = _monotonic_permutation_scores(torch.from_numpy(window_scores[None]))[0]
    numpy_scores = _numpy_monotonic_permutation_scores(window_scores)
    assert np.allclose(torch_scores.numpy(), numpy_scores)
    assert _decode_sequence_candidate(numpy_scores) == "BACD"


def test_sequence_head_trains_with_monotonic_window_permutations(tmp_path: Path) -> None:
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
    train_heads(features_path, output=output, epochs=3, seed=7, search_points=1)

    checkpoint = torch.load(output, map_location="cpu", weights_only=True)
    assert "sequence" in checkpoint["heads"]
    assert checkpoint["heads"]["sequence"]["decoder"] == "monotonic_window_permutation"
    assert checkpoint["report"]["sequence"]["temporal_windows"] == 16
    assert checkpoint["report"]["sequence"]["validation_exact_accuracy"] == 1.0
