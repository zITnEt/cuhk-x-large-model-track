from pathlib import Path

import numpy as np
import pytest
import torch

from cuhkx.emotion_vrex import effective_lambda, vrex_loss
from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.motionbert import ENCODER, H36M_MAPPING, JOINT_NAMES, load_encoder
from cuhkx.motionbert_batch import MotionBatch
from cuhkx.motionbert_features import chunk_slices, frame_representations, pool_bins, xyconf


def test_recording_cache_resume_and_missing_timestamp_mask(tmp_path):
    import json

    from cuhkx.motionbert_features import encode_recording

    folder = tmp_path / "unit/Skeleton/predictions"
    folder.mkdir(parents=True)
    pose = np.random.default_rng(42).normal(size=(17, 3)).tolist()
    sample = folder / "Color_2026-09-08_12-00-00.000_00000001.json"
    sample.write_text(json.dumps([dict(keypoints=pose, keypoint_scores=[1] * 17)]))

    class CounterModel:
        calls = 0

        def get_representation(self, x):
            self.calls += 1
            return (x[..., :1] + 1).expand(-1, -1, -1, 512)

    model = CounterModel()
    cache = tmp_path / "cache.npz"
    a = encode_recording(model, tmp_path / "unit", cache, {"version": 1}, "cpu")
    calls = model.calls
    b = encode_recording(model, tmp_path / "unit", cache, {"version": 1}, "cpu")
    assert model.calls == calls and calls > 0
    for x, y in zip(a[:3], b[:3], strict=True):
        np.testing.assert_array_equal(x, y)
    sample.rename(folder / "Color_00000001.json")
    m, z, v, meta = encode_recording(model, tmp_path / "unit", cache, {"version": 1}, "cpu")
    assert not v.any() and not m.any() and not z.any()
    assert meta["unaligned_files"] == 1


def test_z_never_changes_pretrained_input_but_changes_depth():
    rng = np.random.default_rng(42)
    poses = rng.normal(size=(100, 17, 3)).astype(np.float32)
    valid = np.ones((100, 17), bool)
    valid[3, 5] = False
    changed = poses.copy()
    changed[:, 5, 2] += np.arange(100)
    a, b = xyconf(poses, valid), xyconf(changed, valid)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[..., 2], valid)
    assert a[..., 2].min() >= 0 and a[..., 2].max() <= 1
    t = (np.arange(100) + 0.5) / 10
    reps = np.ones((100, 17, 512), np.float32)
    _, z, _ = pool_bins(t, poses, valid, reps, 10)
    _, changed_z, _ = pool_bins(t, changed, valid, reps, 10)
    assert z.shape == (64, 68) and not np.array_equal(z, changed_z)
    assert np.isfinite(z).all()


def test_joint_mapping_every_index():
    assert len(JOINT_NAMES) == 17
    assert H36M_MAPPING == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
    pose = np.zeros((2, 17, 3), np.float32)
    pose[:, :, 0] = np.arange(17)
    actual = xyconf(pose, np.ones((2, 17), bool))
    assert (np.diff(actual[0, :, 0]) > 0).all()


@pytest.mark.parametrize("length", [1, 242, 243, 244, 405, 486, 1000])
def test_chunk_coverage_overlap_and_tail(length):
    coverage = np.zeros(length, int)
    for part in chunk_slices(length):
        assert part.stop - part.start <= 243
        coverage[part] += 1
    assert (coverage > 0).all()

    class Echo:
        def get_representation(self, x):
            return x[..., :1].expand(-1, -1, -1, 512)

    inputs = np.ones((length, 17, 3), np.float32)
    inputs[:, :, 0] = np.arange(length)[:, None]
    result, _ = frame_representations(Echo(), inputs, "cpu")
    np.testing.assert_allclose(result[:, 0, 0], np.arange(length))


def test_missing_bins_not_fabricated_and_population_std():
    t = np.array([0.05, 0.15])
    p = np.zeros((2, 17, 3), np.float32)
    p[:, 1, 2] = [1, 3]
    m, z, v = pool_bins(t, p, np.ones((2, 17), bool), np.ones((2, 17, 512)), 6.4)
    assert v.sum() == 2 and not np.any(m[~v]) and not np.any(z[~v])
    _, z, _ = pool_bins(t, p, np.ones((2, 17), bool), np.ones((2, 17, 512)), 1, windows=1)
    assert z[0, 4:8].tolist() == [2.0, 1.0, 2.0, 0.0]


@pytest.mark.parametrize(
    "losses,subjects,mean,var",
    [
        ([1.0, 1.0, 1.0], [0, 1, 2], 1.0, 0.0),
        ([1.0, 3.0], [0, 1], 2.0, 1.0),
        ([1.0, 3.0], [0, 0], 2.0, 0.0),
        ([], [], 0.0, 0.0),
        ([1.0, 1.0, 3.0], [0, 0, 1], 2.0, 1.0),
    ],
)
def test_vrex_exact_cases_and_gradients(losses, subjects, mean, var):
    values = torch.tensor(losses, requires_grad=True)
    loss, risk, penalty, _, _ = vrex_loss(values, torch.tensor(subjects, dtype=torch.long), 2.0)
    assert risk.item() == mean and penalty.item() == var
    loss.backward()
    assert torch.isfinite(values.grad).all()


def test_warmup_fraction_scales_with_final_epochs():
    assert effective_lambda(2, 0.2, 0, 100) == 0
    assert effective_lambda(2, 0.2, 10, 100) == 1
    assert effective_lambda(2, 0.2, 20, 200) == 1
    assert effective_lambda(2, 0.2, 40, 200) == 2


def valid_inputs():
    from cuhkx.limu_features import DEVICE_DIM, EMBED_DIM, PACKED_DIM, QUALITY_START

    v = torch.randn(2, 6, 64, 512)
    v[:, 4, :, QUALITY_START:PACKED_DIM] = 1
    v[:, 4, :, PACKED_DIM:] = 0
    v[:, 4, :, :QUALITY_START].reshape(2, 64, 5, DEVICE_DIM)[..., EMBED_DIM + 12 :] = 1
    return (
        v,
        torch.randn(2, 4, 512),
        torch.ones(2, 6, dtype=torch.bool),
        torch.randn(2, 4, 32, 1024),
    )


def test_zero_residual_parent_equivalence_gradients_ten_streams():
    torch.set_num_threads(2)
    torch.manual_seed(4)
    old = SharedCategoryMISTHead(512, 6, dropout=0).eval()
    torch.manual_seed(4)
    new = SharedCategoryMISTHead(512, 6, dropout=0, skeleton_encoder=ENCODER).eval()
    v, t, mask, j = valid_inputs()
    batch = MotionBatch(v, torch.randn(2, 64, 68), torch.ones(2, 64, dtype=torch.bool))
    with torch.no_grad():
        for category in ("single", "emotion", "combination", "object_interaction"):
            torch.testing.assert_close(
                old.forward_classification(category, v, t, mask, vjepa_video=j),
                new.forward_classification(category, batch, t, mask, vjepa_video=j),
                rtol=0,
                atol=0,
            )
        torch.testing.assert_close(
            old.forward_sequence(v, t, mask, vjepa_video=j),
            new.forward_sequence(batch, t, mask, vjepa_video=j),
            rtol=0,
            atol=0,
        )
    from cuhkx.stage2_head import _multi_set_scores

    a, c = new.forward_multi(batch, t, mask, vjepa_video=j)
    assert _multi_set_scores(a, c).shape == (2, 15)
    (_multi_set_scores(a, c).sum()).backward()
    assert new.skeleton_projection[1].weight.grad.abs().sum() > 0
    assert new.skeleton_z_adapter[-1].weight.grad.abs().sum() > 0
    assert new.query_decoder[0].cross_attention[3].in_proj_weight.grad.abs().sum() > 0
    assert new.skeleton_z_adapter(batch.depth).shape == (2, 64, 256)
    assert len(new._streams(batch, t, mask, j)[1]) == 10
    assert new.forward_sequence(batch, t, mask, vjepa_video=j).shape == (2, 64, 5)
    with pytest.raises(ValueError, match="sidecars"):
        new.forward_multi(v, t, mask, vjepa_video=j)


def test_real_full_checkpoint_frozen_deterministic():
    checkpoint = Path(
        "D:/cuhkx-experiments/joint_set_motionbert_vrex/motionbert/checkpoint/latest_epoch.bin"
    )
    if not checkpoint.exists():
        pytest.skip("Official checkpoint not available")
    torch.set_num_threads(2)
    model = load_encoder(checkpoint)
    assert sum(p.numel() for p in model.parameters()) == 42466317
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    x = xyconf(
        np.random.default_rng(42).normal(size=(8, 17, 3)).astype(np.float32), np.ones((8, 17), bool)
    )
    a, _ = frame_representations(model, x, "cpu")
    b, _ = frame_representations(model, x, "cpu")
    np.testing.assert_array_equal(a, b)
    assert a.shape == (8, 17, 512) and np.isfinite(a).all()


def test_vrex_training_is_emotion_only_subject_disjoint_and_resumable(monkeypatch):
    from copy import deepcopy

    from cuhkx import emotion_vrex
    from cuhkx import stage2_head as stage
    from cuhkx.limu_features import IMU_ENCODER

    v, t, mask, j = valid_inputs()
    categories = np.repeat(stage.TRAINABLE_CATEGORIES, 3)
    n = len(categories)
    features = stage.FeatureSet(
        qa_ids=np.array([f"q{i}" for i in range(n)]),
        paths=np.array([f"HAU/user{i % 3}/clip{i}" for i in range(n)]),
        categories=categories,
        answers=np.array(
            ["ABCD" if c == "sequence" else "AB" if c == "multi" else "A" for c in categories]
        ),
        video=v[:1].repeat(n, 1, 1, 1).numpy(),
        text=t[:1].repeat(n, 1, 1).numpy(),
        modality_mask=mask[:1].repeat(n, 1).numpy(),
        vjepa_video=j[:1, :, :, :16].repeat(n, 1, 1, 1).numpy(),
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
        skeleton_encoder=ENCODER,
    )
    normalized = stage._normalized_feature_tensor

    def normalize(values, *, device, imu_encoder="handcrafted"):
        value = normalized(values, device=device, imu_encoder=imu_encoder)
        if values is features.video:
            return MotionBatch(
                value,
                torch.ones(n, 64, 68, device=device),
                torch.ones(n, 64, dtype=torch.bool, device=device),
            )
        return value

    monkeypatch.setattr(stage, "_normalized_feature_tensor", normalize)
    constructor = stage.SharedCategoryMISTHead

    def small(*args, **kwargs):
        return constructor(*args, **kwargs, hidden_dimension=16, vjepa_dimension=16)

    monkeypatch.setattr(stage, "SharedCategoryMISTHead", small)
    original = emotion_vrex.vrex_loss
    seen = []

    def spy(losses, subjects, weight):
        seen.append(subjects.tolist())
        assert set(subjects.tolist()) <= {0, 1}
        return original(losses, subjects, weight)

    monkeypatch.setattr(emotion_vrex, "vrex_loss", spy)
    hp = stage._sample_uniform_hyperparameters(points=1, seed=42)[0]
    hp.update(lambda_vrex=0.1, vrex_warmup_fraction=0.2)
    validation = np.arange(n) % 3 == 2
    progress = []
    torch.manual_seed(42)
    saved, _ = stage._fit_shared_categories(
        features,
        validation,
        epochs=2,
        hyperparameters=hp,
        batch_size=2,
        sequence_decoder="ctc",
        training_statistics=True,
        epoch_callback=lambda p: progress.append(deepcopy(p)),
    )
    assert len(seen) == 2  # one Emotion batch per epoch, no other category or evaluation
    assert progress[-1]["vrex_epoch"]["subject_risks"].keys() == {"user0", "user1"}
    resumed, _ = stage._fit_shared_categories(
        features,
        validation,
        epochs=2,
        hyperparameters=hp,
        batch_size=2,
        sequence_decoder="ctc",
        resume_state=progress[0],
    )
    for name, value in saved["shared"]["state_dict"].items():
        torch.testing.assert_close(value, resumed["shared"]["state_dict"][name], rtol=0, atol=0)
