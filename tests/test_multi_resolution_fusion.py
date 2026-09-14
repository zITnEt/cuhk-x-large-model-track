"""Feature-contract checks for 64/16/8 InternVideo2 fusion."""

import importlib.util
from pathlib import Path

import numpy as np

from cuhkx.stage2_head import FeatureSet


def _metadata():
    return {
        "qa_ids": np.asarray(["q1", "q2"]),
        "paths": np.asarray(["HAU/user1/a", "HAU/user2/b"]),
        "categories": np.asarray(["single", "multi"]),
        "answers": np.asarray(["A", "AB"]),
        "modality_mask": np.ones((2, 6), dtype=bool),
    }


def test_prepare_preserves_new_queries_and_adds_aligned_resolutions(tmp_path):
    rng = np.random.default_rng(4)
    common = _metadata()
    source_64 = tmp_path / "caption_v2_64.npz"
    source_16 = tmp_path / "iv2_16.npz"
    source_8 = tmp_path / "iv2_8.npz"
    output = tmp_path / "multi_resolution.npz"
    text = rng.normal(size=(2, 4, 512)).astype(np.float16)
    multi_text = rng.normal(size=(2, 15, 512)).astype(np.float16)
    sequence_text = rng.normal(size=(2, 24, 512)).astype(np.float16)
    np.savez_compressed(
        source_64,
        format_version=np.asarray(7),
        split=np.asarray("train"),
        model_id=np.asarray("test"),
        upstream_revision=np.asarray("test"),
        windows=np.asarray(64),
        window_counts=np.asarray([64, 64]),
        default_windows=np.asarray(64),
        temporal_windows=np.asarray(64),
        modalities=np.asarray(("Depth", "Depth_Color", "IR", "Thermal", "IMU", "Skeleton")),
        video=rng.normal(size=(2, 6, 64, 512)).astype(np.float16),
        text=text,
        multi_text=multi_text,
        sequence_text=sequence_text,
        option_mask=np.ones((2, 4), dtype=bool),
        targets=np.asarray([[1, 0, 0, 0], [1, 1, 0, 0]], dtype=np.float32),
        text_prompt_version=np.asarray("caption_ensemble_v2"),
        multi_query_prompt_version=np.asarray("caption_ensemble_v2"),
        **common,
    )
    visual_common = {**common, "modality_mask": common["modality_mask"][:, :4]}
    video_16 = rng.normal(size=(2, 4, 16, 512)).astype(np.float16)
    video_8 = rng.normal(size=(2, 4, 8, 512)).astype(np.float16)
    np.savez_compressed(source_16, video=video_16, **visual_common)
    np.savez_compressed(source_8, video=video_8, **visual_common)

    script = Path(__file__).resolve().parents[1] / "scripts/prepare_multi_resolution_features.py"
    spec = importlib.util.spec_from_file_location("prepare_multi_resolution", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.prepare(source_64, source_16, source_8, output)

    features = FeatureSet.load(output)
    np.testing.assert_array_equal(features.text, text.astype(np.float32))
    np.testing.assert_array_equal(features.multi_text, multi_text.astype(np.float32))
    np.testing.assert_array_equal(features.sequence_text, sequence_text.astype(np.float32))
    np.testing.assert_array_equal(features.iv2_video_16, video_16.astype(np.float32))
    np.testing.assert_array_equal(features.iv2_video_8, video_8.astype(np.float32))
    assert "caption_ensemble_v2" in features.iv2_resolution_contract
