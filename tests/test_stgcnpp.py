import ast
import copy
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from cuhkx import stgcnpp_features
from cuhkx.stage2 import STAGE2_MULTIMODAL_MODALITIES
from cuhkx.stage2_head import (
    FEATURE_FORMAT_VERSION,
    FeatureSet,
    SharedCategoryMISTHead,
    TemporalWindowEncoder,
    build_predictions,
    train_heads,
)
from cuhkx.stgcnpp import DEFAULT_CHECKPOINT, SKELETON_ENCODER, load_encoder
from cuhkx.stgcnpp_features import (
    IMPUTED_NTU,
    StgcnFeatureExtractor,
    map_h36m_to_ntu,
    normalize_ntu,
    prepare_windows,
    read_recording,
)


@pytest.fixture(autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def pose():
    return np.asarray(
        [
            [0, 0, 0],
            [0.12, 0, 0],
            [0.12, 0, -0.4],
            [0.12, 0, -0.8],
            [-0.12, 0, 0],
            [-0.12, 0, -0.4],
            [-0.12, 0, -0.8],
            [0, 0, 0.2],
            [0, 0, 0.5],
            [0, 0, 0.65],
            [0, 0, 0.8],
            [-0.2, 0, 0.5],
            [-0.4, 0, 0.4],
            [-0.6, 0, 0.3],
            [0.2, 0, 0.5],
            [0.4, 0, 0.4],
            [0.6, 0, 0.3],
        ],
        dtype=np.float32,
    )


def write_recording(unit, times, *, invalid=()):
    folder = unit / "Skeleton/predictions"
    folder.mkdir(parents=True)
    for i, second in enumerate(times):
        stamp = (datetime(2025, 1, 1) + timedelta(seconds=float(second))).strftime(
            "%Y-%m-%d_%H-%M-%S.%f"
        )
        p = pose()
        p[16, 2] += second * 0.2
        people = [] if i in invalid else [{"keypoints": p.tolist()}]
        (folder / f"{stamp}_{i:06}.json").write_text(json.dumps(people))


def arrays(count=8):
    rng = np.random.default_rng(123)
    return dict(
        format_version=np.asarray(FEATURE_FORMAT_VERSION),
        split=np.asarray("train"),
        windows=np.asarray(4),
        window_counts=np.full(count, 4),
        default_windows=np.asarray(4),
        temporal_windows=np.asarray(4),
        modalities=np.asarray(STAGE2_MULTIMODAL_MODALITIES),
        qa_ids=np.asarray([f"q{i}" for i in range(count)]),
        paths=np.asarray([f"HAU/user{i // 2 + 1}/clip" for i in range(count)]),
        categories=np.asarray(["single"] * count),
        answers=np.asarray(["A"] * count),
        video=rng.normal(size=(count, 6, 4, 512)).astype(np.float32),
        modality_mask=np.ones((count, 6), dtype=bool),
        text=rng.normal(size=(count, 4, 512)).astype(np.float32),
        multi_text=np.zeros((count, 15, 512), dtype=np.float32),
        sequence_text=np.zeros((count, 24, 512), dtype=np.float32),
        option_mask=np.ones((count, 4), dtype=bool),
        targets=np.tile([1, 0, 0, 0], (count, 1)).astype(np.float32),
    )


def test_anatomical_mapping_and_explicit_imputation():
    h36m = pose()[None]
    ntu = map_h36m_to_ntu(h36m)
    np.testing.assert_array_equal(ntu[0, [0, 4, 8, 12, 16, 20]], h36m[0, [0, 11, 14, 4, 1, 8]])
    np.testing.assert_array_equal(
        ntu[0, list(IMPUTED_NTU)], h36m[0, [13, 16, 6, 3, 13, 13, 16, 16]]
    )
    normalized = normalize_ntu(ntu)
    np.testing.assert_allclose(normalized[0, 1], 0, atol=1e-6)
    assert np.linalg.norm(normalized[0, 8] - normalized[0, 4]) == pytest.approx(0.35)
    np.testing.assert_allclose(normalized, normalize_ntu(ntu * 100 + 42), atol=1e-6)


def test_timestamps_keep_invalid_edges_gaps_and_local_contexts(tmp_path):
    write_recording(tmp_path, np.r_[np.arange(0, 2, 0.1), np.arange(4, 6, 0.1)], invalid=(0, 39))
    times, poses, duration, stats = read_recording(tmp_path)
    assert duration == pytest.approx(6)
    assert stats["invalid_frames"] == 2
    tasks = prepare_windows(times, poses, duration, 60)
    indices = {index for index, _ in tasks}
    assert not indices.intersection(range(21, 39))
    assert 0 not in indices and 59 not in indices
    assert all(clip.shape == (100, 25, 3) for _, clip in tasks)
    assert not np.allclose(tasks[0][1], tasks[-1][1])
    (tmp_path / "Skeleton/predictions/unknown.json").write_text("[]")
    with pytest.raises(ValueError, match="timestamp"):
        read_recording(tmp_path)


def test_color_frame_indices_use_documented_30fps_timing(tmp_path):
    directory = tmp_path / "Skeleton/predictions"
    directory.mkdir(parents=True)
    payload = json.dumps([{"keypoints": pose().tolist()}])
    for frame in (19, 20, 49):
        (directory / f"Color_{frame:08d}.json").write_text(payload)
    times, poses, duration, stats = read_recording(tmp_path)
    np.testing.assert_allclose(times, [1 / 60, 3 / 60, 61 / 60])
    assert duration == pytest.approx(31 / 30)
    assert poses.shape == (3, 17, 3)
    assert stats["timing_source"] == "color_frame_index_30fps"


def test_temporal_mask_blocks_invalid_values_and_handles_empty_sequences():
    torch.manual_seed(7)
    encoder = TemporalWindowEncoder(16, 4, layers=1, dropout=0).eval()
    values = torch.randn(2, 1, 5, 16, requires_grad=True)
    valid = torch.tensor([[[True, False, True, False, True]], [[False] * 5]])
    available = torch.ones(2, 1, dtype=torch.bool)
    out = encoder(values, available, valid)
    changed = values.detach().clone().masked_fill(~valid[..., None], 1e4)
    torch.testing.assert_close(out, encoder(changed, available, valid))
    assert torch.isfinite(out).all() and (out[~valid] == 0).all()
    out.square().sum().backward()
    assert (values.grad[~valid] == 0).all()


@pytest.mark.parametrize("category", ["single", "multi", "sequence"])
def test_shared_head_routes_skeleton_gaps_and_restores_configuration(category):
    torch.manual_seed(9)
    model = SharedCategoryMISTHead(
        512,
        6,
        hidden_dimension=16,
        heads=4,
        iterations=1,
        temporal_encoder_layers=0,
        sensor_modalities=2,
        skeleton_encoder=SKELETON_ENCODER,
        dropout=0,
    )
    video = torch.randn(2, 6, 6, 512)
    video[:, 5, :, 256:] = 0
    video[:, 5, 2:4] = 0
    mask = torch.ones(2, 6, dtype=torch.bool)
    mask[1, :5] = False  # Some time bins have no modality evidence at all.
    text = torch.randn(2, 4, 512)
    _, _, memory, relevance = model._encode(video, text, mask, return_weights=True)
    assert (memory[:, 5, 2:4] == 0).all() and (relevance[:, 5, 2:4] == 0).all()
    if category == "single":
        outputs = [model.forward_classification(category, video, text, mask)]
    elif category == "multi":
        outputs = model.forward_multi(video, text, mask)
    else:
        scores, diagnostics = model.forward_sequence(video, text, mask, return_diagnostics=True)
        assert (diagnostics["modality_weights"][:, :, 5, 2:4] == 0).all()
        outputs = [scores]
    loss = sum(output.square().mean() for output in outputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    restored = SharedCategoryMISTHead(**model.config)
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.skeleton_encoder == SKELETON_ENCODER


def test_archive_replaces_only_skeleton_and_reuses_recording_cache(tmp_path, monkeypatch):
    data = arrays()
    source, output = tmp_path / "baseline.npz", tmp_path / "stgcn.npz"
    np.savez_compressed(source, **data)
    sensor_root = tmp_path / "sensors/LMT_(IMU,Radar,Skeleton)"
    sensor_root.mkdir(parents=True)
    monkeypatch.setattr(
        stgcnpp_features, "discover_dataset", lambda _: SimpleNamespace(root=tmp_path)
    )
    calls = []

    class FakeExtractor:
        def __init__(self, **kwargs):
            pass

        def contract(self):
            return {"encoder": SKELETON_ENCODER}

        def encode(self, unit, windows):
            calls.append(unit)
            encoded = np.zeros((windows, 512), dtype=np.float32)
            encoded[::2, :256] = 1
            return encoded, True, {}

    monkeypatch.setattr(stgcnpp_features, "StgcnFeatureExtractor", FakeExtractor)
    stgcnpp_features.augment_archive(source, output)
    assert len(calls) == 4  # Two question rows share each recording.
    result = FeatureSet.load(output)
    np.testing.assert_array_equal(result.video[:, :5], data["video"][:, :5])
    np.testing.assert_array_equal(result.text, data["text"])
    assert result.skeleton_encoder == SKELETON_ENCODER
    with np.load(source, allow_pickle=False) as original:
        np.testing.assert_array_equal(original["video"], data["video"])
    with pytest.raises(ValueError, match="new output"):
        stgcnpp_features.augment_archive(source, source)
    with pytest.raises(ValueError, match="new output"):
        stgcnpp_features.augment_archive(source, output)
    output.unlink()  # Simulate interrupted final assembly, retaining per-recording caches.
    stgcnpp_features.augment_archive(source, output)
    assert len(calls) == 4
    with np.load(output, allow_pickle=False) as saved:
        corrupt = dict(saved)
    corrupt["video"][0, 5, 0, 300] = 1
    np.savez_compressed(output, **corrupt)
    with pytest.raises(ValueError, match="zero padding"):
        FeatureSet.load(output)


def test_train_save_predict_and_reject_old_feature_semantics(tmp_path, monkeypatch):
    data = arrays()
    data["video"][:, 5, :, 256:] = 0
    data["video"][:, 5, 1] = 0
    data["skeleton_encoder"] = np.asarray(SKELETON_ENCODER)
    data["skeleton_contract"] = np.asarray(json.dumps({"encoder": SKELETON_ENCODER}))
    features, checkpoint = tmp_path / "features.npz", tmp_path / "head.pt"
    np.savez_compressed(features, **data)
    monkeypatch.setattr("cuhkx.stage2_head._mist_hidden_dimension", lambda _: 16)
    train_heads(features, output=checkpoint, epochs=1, search_points=1, seed=7, folds=1)
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert saved["skeleton_contract"] == str(data["skeleton_contract"])
    assert saved["heads"]["shared"]["architecture"]["skeleton_encoder"] == SKELETON_ENCODER
    table = pd.DataFrame({"qa_id": data["qa_ids"], "category": data["categories"],
                          **{letter: [letter] * len(data["qa_ids"]) for letter in "ABCD"}})
    sample = pd.DataFrame({"qa_id": data["qa_ids"], "answer": "A"})
    monkeypatch.setattr("cuhkx.stage2_head.discover_dataset", lambda _: None)
    monkeypatch.setattr("cuhkx.stage2_head.load_tables", lambda _: (table, table, sample))
    prediction_path = tmp_path / "predictions.csv"
    build_predictions(features, checkpoint, output=prediction_path)
    assert len(pd.read_csv(prediction_path)) == len(data["qa_ids"])
    saved.pop("skeleton_encoder")
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="skeleton encoders"):
        build_predictions(features, checkpoint, output=prediction_path)


@pytest.mark.skipif(
    not DEFAULT_CHECKPOINT.is_file(), reason="Run setup_stgcnpp.py for real weights"
)
def test_official_checkpoint_frozen_temporal_features_and_corruption(tmp_path):
    extractor = StgcnFeatureExtractor(batch_size=2)
    assert not extractor.encoder.training
    assert not any(p.requires_grad for p in extractor.encoder.parameters())
    write_recording(tmp_path, np.arange(0, 3, 0.1))
    output, available, stats = extractor.encode(tmp_path, 6)
    assert available and stats["valid_bins"] == 6
    assert np.isfinite(output).all() and not output[:, 256:].any()
    assert output[:, :256].std(0).max() > 1e-4
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="checksum"):
        load_encoder(bad)


def test_optional_upstream_numerical_parity():
    root = Path(__file__).resolve().parents[1] / "artifacts/research/stgcnpp-upstream"
    if not root.is_dir() or not DEFAULT_CHECKPOINT.is_file():
        pytest.skip("Pinned upstream source and official checkpoint needed for parity test")
    # Only reviewed function/class definitions; do not import MMCV or run installers.
    namespace = dict(
        np=np,
        torch=torch,
        nn=nn,
        cp=copy,
        EPS=1e-4,
        build_norm_layer=lambda cfg, channels: ("bn", nn.BatchNorm2d(channels)),
        build_activation_layer=lambda cfg: nn.ReLU(),
    )
    selected = {"unit_tcn", "mstcn", "unit_gcn", "STGCNBlock", "STGCN"}
    paths = [
        "pyskl/utils/graph.py",
        "pyskl/models/gcns/utils/tcn.py",
        "pyskl/models/gcns/utils/gcn.py",
        "pyskl/models/gcns/stgcn.py",
    ]
    for relative in paths:
        tree = ast.parse((root / relative).read_text())
        tree.body = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and (relative.endswith("graph.py") or node.name in selected)
        ]
        for node in tree.body:
            node.decorator_list = []
        exec(compile(tree, relative, "exec"), namespace)
    reference = namespace["STGCN"](
        graph_cfg=dict(layout="nturgb+d", mode="spatial"),
        gcn_adaptive="init",
        gcn_with_res=True,
        tcn_type="mstcn",
    ).eval()
    actual = load_encoder()
    reference.load_state_dict(actual.state_dict(), strict=True)
    torch.manual_seed(4)
    with torch.no_grad():
        for frames in (24, 100):
            x = torch.randn(1, 2, frames, 25, 3)
            torch.testing.assert_close(actual(x), reference(x), atol=1e-6, rtol=1e-6)
        single = torch.randn(1, 1, 100, 25, 3)
        torch.testing.assert_close(
            actual(single).mean(1),
            actual(single.repeat(1, 2, 1, 1, 1)).mean(1),
            # Changing batch size changes CPU convolution accumulation slightly.
            atol=1e-5,
            rtol=1e-5,
        )
