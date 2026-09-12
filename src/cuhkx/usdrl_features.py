"""Timestamp-preserving native USDRL tokens cached independently of visual features."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import discover_dataset
from .sensors import sensor_unit_path
from .stgcnpp_features import (
    H36M_TO_NTU,
    IMPUTED_NTU,
    map_h36m_to_ntu,
    normalize_ntu,
    read_recording,
)
from .usdrl import (
    DEFAULT_CHECKPOINT,
    EMBED_DIM,
    SKELETON_ENCODER,
    load_encoder,
    sha256,
    temporal_features,
)


def validate_native_cache(data, video, modality_mask, counts):
    contract = json.loads(str(data["skeleton_contract"].item()))
    if (
        contract.get("encoder") != SKELETON_ENCODER
        or contract.get("embedding_dimension") != EMBED_DIM
    ):
        raise ValueError("Invalid USDRL preprocessing contract")
    if not contract.get("checkpoint_sha256") or not contract.get("frozen"):
        raise ValueError("USDRL cache requires verified frozen weights")
    native = np.asarray(data["skeleton_video"], dtype=np.float32)
    if native.shape != (len(video), video.shape[2], EMBED_DIM) or not np.isfinite(native).all():
        raise ValueError("Invalid native USDRL embedding dimensions or values")
    valid = np.any(native != 0, axis=-1)
    if not np.array_equal(valid.any(1), modality_mask[:, 5]):
        raise ValueError("USDRL availability differs from modality mask")
    if np.any(valid & (np.arange(video.shape[2])[None] >= counts[:, None])):
        raise ValueError("USDRL features extend beyond question windows")
    marker = np.zeros_like(video[:, 5])
    marker[..., 0] = valid
    if not np.array_equal(marker, video[:, 5]):
        raise ValueError("USDRL packed stream must contain only temporal availability markers")
    return native


class UsdrlFeatureExtractor:
    def __init__(
        self, checkpoint=DEFAULT_CHECKPOINT, device="cpu", max_gap_seconds=0.5, shoulder_width=0.35
    ):
        if not all(np.isfinite(v) and v > 0 for v in (max_gap_seconds, shoulder_width)):
            raise ValueError("Gap and nominal shoulder scale must be positive")
        self.encoder = load_encoder(checkpoint, device=device)
        self.manifest = json.loads(Path(checkpoint).with_suffix(".json").read_text())
        self.device, self.max_gap_seconds, self.shoulder_width = (
            device,
            max_gap_seconds,
            shoulder_width,
        )

    def contract(self):
        return {
            **self.manifest,
            "embedding_dimension": EMBED_DIM,
            "frozen": True,
            "extractor_sha256": sha256(__file__),
            "input_layout": "H36M17_xyz",
            "ntu_mapping": list(H36M_TO_NTU),
            "imputed_ntu_indices": list(IMPUTED_NTU),
            "persons": "observed_first_person_then_zero_second_person",
            "input_frames": 64,
            "output": "native_temporal_tokens_before_pooling",
            "alignment": "filename_time_bin_centers;absolute_video_offset_unverified",
            "normalization": "first_segment_spine_center_z_then_x_alignment_median_shoulders",
            "scale_status": "nominal_metres_heuristic_not_calibrated",
            "shoulder_width": self.shoulder_width,
            "max_gap_seconds": self.max_gap_seconds,
            "interpolation": "linear_within_contiguous_segments_only",
        }

    def encode(self, unit, windows):
        if windows < 1:
            raise ValueError("Window count must be positive")
        times, poses, duration, stats = read_recording(unit, max_gap_seconds=self.max_gap_seconds)
        output = np.zeros((windows, EMBED_DIM), dtype=np.float32)
        centers = (np.arange(windows) + 0.5) * duration / windows
        boundaries = np.r_[0, np.flatnonzero(np.diff(times) > self.max_gap_seconds) + 1, len(times)]
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            if stop - start < 2:
                continue
            t = times[start:stop]
            try:
                values = normalize_ntu(
                    map_h36m_to_ntu(poses[start:stop]), shoulder_width=self.shoulder_width
                )
            except ValueError:
                continue
            sample_times = np.linspace(t[0], t[-1], 64)
            flat = values.reshape(len(t), 75)
            sampled = np.stack(
                [np.interp(sample_times, t, flat[:, j]) for j in range(75)], axis=-1
            ).reshape(64, 25, 3)
            inputs = np.zeros((1, 3, 64, 25, 2), dtype=np.float32)
            inputs[0, :, :, :, 0] = sampled.transpose(2, 0, 1)
            with torch.inference_mode():
                encoded = (
                    temporal_features(self.encoder, torch.from_numpy(inputs).to(self.device))[0]
                    .cpu()
                    .numpy()
                )
            if not np.isfinite(encoded).all() or np.any(np.linalg.norm(encoded, axis=1) == 0):
                raise ValueError("Invalid USDRL encoder outputs")
            half_step = min(float(np.median(np.diff(t))) / 2, self.max_gap_seconds / 2)
            selected = np.flatnonzero(
                (centers >= t[0] - half_step) & (centers <= t[-1] + half_step)
            )
            output[selected] = np.stack(
                [
                    np.interp(centers[selected], sample_times, encoded[:, j])
                    for j in range(EMBED_DIM)
                ],
                axis=-1,
            )
        return output, {
            **stats,
            "valid_bins": int(np.any(output != 0, axis=-1).sum()),
            "duration_seconds": duration,
        }


def augment_archive(features, output, *, data_dir=None, **options):
    features, output = Path(features), Path(output)
    if features.resolve() == output.resolve() or output.exists():
        raise FileExistsError("Choose a new output; preserve existing feature archives")
    dataset = discover_dataset(data_dir)
    sensor_root = dataset.root / "sensors/LMT_(IMU,Radar,Skeleton)"
    if not sensor_root.is_dir():
        raise FileNotFoundError(sensor_root)
    with np.load(features, allow_pickle=False) as cache:
        arrays = {k: cache[k] for k in cache.files}
    from .stage2 import STAGE2_MULTIMODAL_MODALITIES

    video = arrays["video"]
    if (
        tuple(arrays["modalities"].astype(str)) != STAGE2_MULTIMODAL_MODALITIES
        or video.shape[-1] != 512
    ):
        raise ValueError("Expected the existing six-modality, 512-wide feature archive")
    extractor = UsdrlFeatureExtractor(**options)
    contract = extractor.contract()
    groups = defaultdict(list)
    for i, (path, count) in enumerate(zip(arrays["paths"], arrays["window_counts"], strict=True)):
        groups[(str(path), int(count))].append(i)
    native = np.zeros((len(video), video.shape[2], EMBED_DIM), dtype=np.float16)
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = output.parent / (output.stem + "_units")
    cache_dir.mkdir(exist_ok=True)
    import hashlib

    diagnostics = []
    for (path, count), rows in tqdm(groups.items(), desc="Frozen USDRL recordings"):
        unit = sensor_unit_path(sensor_root, path, str(arrays["split"].item()))
        stamps = [
            (p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted((unit / "Skeleton/predictions").glob("*.json"))
        ]
        key = hashlib.sha256(
            json.dumps([contract, str(unit.resolve()), count, stamps], sort_keys=True).encode()
        ).hexdigest()
        cache_file = cache_dir / (key + ".npz")
        if cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as cached:
                encoded, stats = cached["features"], json.loads(str(cached["diagnostics"].item()))
        else:
            encoded, stats = extractor.encode(unit, count)
            tmp = cache_file.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp, features=encoded.astype(np.float16), diagnostics=json.dumps(stats)
            )
            tmp.replace(cache_file)
        if encoded.shape != (count, EMBED_DIM) or not np.isfinite(encoded).all():
            raise ValueError("Invalid per-recording cached USDRL features")
        native[rows, :count] = encoded
        valid = np.any(encoded != 0, axis=-1)
        video[rows, 5] = 0
        video[rows, 5, :count, 0] = valid
        arrays["modality_mask"][rows, 5] = valid.any()
        diagnostics.append({"path": path, **stats})
    arrays.update(
        skeleton_video=native,
        skeleton_encoder=np.asarray(SKELETON_ENCODER),
        skeleton_contract=np.asarray(json.dumps(contract, sort_keys=True)),
    )
    validate_native_cache(arrays, video, arrays["modality_mask"], arrays["window_counts"])
    tmp = output.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(output)
    output.with_suffix(".json").write_text(
        json.dumps(
            {"contract": contract, "source_sha256": sha256(features), "recordings": diagnostics},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-gap-seconds", type=float, default=0.5)
    parser.add_argument("--shoulder-width", type=float, default=0.35)
    augment_archive(**vars(parser.parse_args()))
