"""Optional frozen ST-GCN++ features; preserve baseline archives and physical time."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import discover_dataset
from .sensors import sensor_unit_path
from .stage2 import STAGE2_MULTIMODAL_MODALITIES
from .stgcnpp import (
    CHECKPOINT_SHA256,
    DEFAULT_CHECKPOINT,
    EMBED_DIM,
    SKELETON_ENCODER,
    UPSTREAM_REVISION,
    load_encoder,
)

STAMP = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d+)_\d+\.json$")
FRAME_INDEX = re.compile(r"Color_(\d+)\.json$", re.IGNORECASE)
COLOR_FPS = 30.0
# Zero-based NTU joint -> H36M joint. Hands/tips/thumbs copy wrists; feet copy ankles.
H36M_TO_NTU = (
    0,
    7,
    9,
    10,
    11,
    12,
    13,
    13,
    14,
    15,
    16,
    16,
    4,
    5,
    6,
    6,
    1,
    2,
    3,
    3,
    8,
    13,
    13,
    16,
    16,
)
IMPUTED_NTU = (7, 11, 15, 19, 21, 22, 23, 24)
INPUT_FRAMES = 100


def map_h36m_to_ntu(poses: np.ndarray) -> np.ndarray:
    poses = np.asarray(poses, dtype=np.float32)
    if poses.ndim != 3 or poses.shape[1:] != (17, 3) or not np.isfinite(poses).all():
        raise ValueError("Expected finite H36M poses [T,17,3]")
    return poses[:, H36M_TO_NTU].copy()


def _rotation(source, target):
    """Proper rotation, including the antiparallel case; never reflect left/right."""
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if np.linalg.norm(source) < 1e-6:
        raise ValueError("Degenerate spine/shoulder direction")
    source /= np.linalg.norm(source)
    target /= np.linalg.norm(target)
    axis = np.cross(source, target)
    cosine = np.clip(source @ target, -1, 1)
    if np.linalg.norm(axis) < 1e-8:
        if cosine > 0:
            return np.eye(3)
        basis = np.eye(3)[np.argmin(np.abs(source))]
        axis = np.cross(source, basis)
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    sine = np.linalg.norm(axis)
    axis /= sine
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + sine * skew + (1 - cosine) * (skew @ skew)


def normalize_ntu(poses, *, shoulder_width=0.35):
    """PYSKL center/spine/shoulder alignment plus explicit CUHK-X scale adaptation.

    CUHK-X export units are unverified. The default sets median shoulder width
    to 0.35 nominal metres, a configurable heuristic, not measured calibration.
    All joints here are present or explicitly imputed: zero coordinates are not
    treated as missing. Preserve motion relative to the segment's first frame.
    """
    if not np.isfinite(shoulder_width) or shoulder_width <= 0:
        raise ValueError("Shoulder width must be finite and positive")
    poses = np.asarray(poses, dtype=np.float32).copy()
    widths = np.linalg.norm(poses[:, 8] - poses[:, 4], axis=-1)
    scale = float(np.median(widths))
    if not np.isfinite(scale) or scale < 1e-6:
        raise ValueError("Degenerate shoulder width")
    poses -= poses[0, 1].copy()
    poses = poses @ _rotation(poses[0, 1] - poses[0, 0], [0, 0, 1]).T
    poses = poses @ _rotation(poses[0, 8] - poses[0, 4], [1, 0, 0]).T
    return (poses * (shoulder_width / scale)).astype(np.float32)


def read_recording(unit: Path, *, max_gap_seconds=0.5):
    """Timestamp all files before filtering; choose the closest body pose per frame.

    Shape continuity is only a heuristic because these poses lack reliable track
    IDs/world coordinates. Reset it across long gaps; never join two people.
    """
    files = sorted((unit / "Skeleton/predictions").glob("*.json"))
    if not files:
        return np.empty(0), np.empty((0, 17, 3), dtype=np.float32), 0.0, {}
    stamped = []
    indexed = []
    for path in files:
        match = STAMP.search(path.name)
        if match is not None:
            stamped.append((datetime.strptime(match[1], "%Y-%m-%d_%H-%M-%S.%f"), path))
            continue
        frame = FRAME_INDEX.fullmatch(path.name)
        if frame is None:
            raise ValueError(f"Unsupported skeleton timestamp/index filename {path.name}")
        indexed.append((int(frame[1]), path))
    if stamped and indexed:
        raise ValueError("A recording cannot mix timestamped and indexed skeleton filenames")
    if stamped:
        stamped.sort(key=lambda item: item[0])
        origin = stamped[0][0]
        all_times = np.asarray([(stamp - origin).total_seconds() for stamp, _ in stamped])
        timed_paths = stamped
        timing_source = "filename_timestamp"
    else:
        indexed.sort(key=lambda item: item[0])
        origin = indexed[0][0]
        all_times = np.asarray([(frame - origin) / COLOR_FPS for frame, _ in indexed])
        timed_paths = indexed
        timing_source = "color_frame_index_30fps"
    if len(all_times) > 1 and np.any(np.diff(all_times) <= 0):
        raise ValueError("Skeleton timestamps must be unique and increasing")
    step = (
        1.0 / COLOR_FPS
        if timing_source == "color_frame_index_30fps"
        else float(np.median(np.diff(all_times)))
        if len(all_times) > 1
        else 0.1
    )
    # Frame support extends half a sampling interval either side; use bin centers.
    duration = float(all_times[-1] + step)
    times, poses = [], []
    previous = None
    stats = {
        "files": len(files),
        "invalid_frames": 0,
        "multiple_people_frames": 0,
        "timing_source": timing_source,
    }
    for second, (_, path) in zip(all_times, timed_paths, strict=True):
        candidates = []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = []
        for person in payload if isinstance(payload, list) else []:
            try:
                pose = np.asarray(person["keypoints"], dtype=np.float32)
            except (KeyError, TypeError, ValueError):
                continue
            if pose.shape != (17, 3) or not np.isfinite(pose).all():
                continue
            width = np.linalg.norm(pose[14] - pose[11])
            if width < 1e-6 or np.linalg.norm(pose[7] - pose[0]) < 1e-6:
                continue
            candidates.append((pose, (pose - pose[:1]) / width))
        if not candidates:
            stats["invalid_frames"] += 1
            continue
        stats["multiple_people_frames"] += int(len(candidates) > 1)
        if not times or second + step / 2 - times[-1] > max_gap_seconds:
            previous = None
        selected = (
            min(candidates, key=lambda p: np.mean((p[1] - previous) ** 2))
            if previous is not None
            else candidates[0]
        )
        poses.append(selected[0])
        previous = selected[1]
        times.append(second + step / 2)
    return (
        np.asarray(times),
        np.asarray(poses, dtype=np.float32).reshape(-1, 17, 3),
        duration,
        stats,
    )


def prepare_windows(
    times,
    poses,
    duration,
    windows,
    *,
    context_seconds=2.0,
    max_gap_seconds=0.5,
    shoulder_width=0.35,
):
    if windows < 1 or context_seconds <= 0 or max_gap_seconds <= 0:
        raise ValueError("Window count, context and maximum gap must be positive")
    if len(times) < 2:
        return []
    centers = (np.arange(windows) + 0.5) * duration / windows
    cuts = np.r_[0, np.flatnonzero(np.diff(times) > max_gap_seconds) + 1, len(times)]
    tasks = []
    for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
        if stop - start < 2:
            continue
        t = times[start:stop]
        try:
            values = normalize_ntu(
                map_h36m_to_ntu(poses[start:stop]), shoulder_width=shoulder_width
            )
        except ValueError:
            continue
        # Vary contexts even on short recordings; never repeat a global vector.
        context = min(context_seconds, (t[-1] - t[0]) / 2)
        half_step = min(float(np.median(np.diff(t))) / 2, max_gap_seconds / 2)
        for index in np.flatnonzero((centers >= t[0] - half_step) & (centers <= t[-1] + half_step)):
            center = np.clip(centers[index], t[0], t[-1])
            begin, end = max(t[0], center - context / 2), min(t[-1], center + context / 2)
            sample_times = np.linspace(begin, end, INPUT_FRAMES)
            flat = values.reshape(len(values), -1)
            clip = np.stack(
                [np.interp(sample_times, t, flat[:, j]) for j in range(75)], axis=-1
            ).reshape(INPUT_FRAMES, 25, 3)
            tasks.append((int(index), clip.astype(np.float32)))
    return tasks


class StgcnFeatureExtractor:
    def __init__(
        self,
        *,
        checkpoint=DEFAULT_CHECKPOINT,
        device="cpu",
        batch_size=16,
        context_seconds=2.0,
        max_gap_seconds=0.5,
        shoulder_width=0.35,
    ):
        options = (context_seconds, max_gap_seconds, shoulder_width)
        if batch_size < 1 or not all(np.isfinite(v) and v > 0 for v in options):
            raise ValueError("Batch size and preprocessing options must be positive and finite")
        self.encoder = load_encoder(checkpoint, device=device)
        self.device, self.batch_size = device, batch_size
        self.options = dict(
            context_seconds=context_seconds,
            max_gap_seconds=max_gap_seconds,
            shoulder_width=shoulder_width,
        )

    def contract(self):
        return {
            "encoder": SKELETON_ENCODER,
            "upstream_revision": UPSTREAM_REVISION,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "extractor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "backbone_sha256": hashlib.sha256(
                Path(__file__).with_name("stgcnpp.py").read_bytes()
            ).hexdigest(),
            "input_layout": "H36M17_xyz",
            "ntu_mapping": list(H36M_TO_NTU),
            "imputed_ntu_indices": list(IMPUTED_NTU),
            "embedding_dimension": EMBED_DIM,
            "layout": "256_embedding_then_256_zeros;all_zero_token_is_missing",
            "input_frames": INPUT_FRAMES,
            "frozen": True,
            "normalization": "first_segment_spine_center_z_then_x_alignment_median_shoulders",
            "scale_status": "nominal_metres_heuristic_not_calibrated",
            "person_policy": "first_valid_then_root_relative_shape_continuity",
            "pooling": "mean_time_and_joints_inside_each_local_window",
            "alignment": "filename_time_bin_centers;absolute_video_offset_unverified",
            "context_policy": "centered_clipped_min_requested_or_half_segment_span",
            "persons": "one;equivalent_to_duplicate_loop_padding_with_VC_batchnorm",
            **self.options,
        }

    def encode(self, unit: Path, windows: int):
        if windows < 1:
            raise ValueError("Window count must be positive")
        times, poses, duration, stats = read_recording(
            unit, max_gap_seconds=self.options["max_gap_seconds"]
        )
        tasks = prepare_windows(times, poses, duration, windows, **self.options)
        output = np.zeros((windows, 512), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(tasks), self.batch_size):
                batch = tasks[start : start + self.batch_size]
                inputs = torch.from_numpy(np.stack([p[1] for p in batch])[:, None]).to(self.device)
                embeddings = self.encoder(inputs).mean(dim=(1, 3, 4)).cpu().numpy()
                if not np.isfinite(embeddings).all() or np.any(
                    np.linalg.norm(embeddings, axis=1) == 0
                ):
                    raise ValueError("Invalid pretrained skeleton embeddings")
                for (index, _), embedding in zip(batch, embeddings, strict=True):
                    output[index, :EMBED_DIM] = embedding
        return (
            output,
            bool(tasks),
            {**stats, "valid_bins": len(tasks), "duration_seconds": duration},
        )


def augment_archive(features: Path, output: Path, *, data_dir=None, **options):
    if features.resolve() == output.resolve() or output.exists():
        raise ValueError("Choose a new output archive; preserve the baseline and completed caches")
    dataset = discover_dataset(data_dir)
    sensor_root = dataset.root / "sensors/LMT_(IMU,Radar,Skeleton)"
    if not sensor_root.is_dir():
        raise FileNotFoundError(f"Missing sensor dataset: {sensor_root}")
    with np.load(features, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if tuple(arrays["modalities"].astype(str)) != STAGE2_MULTIMODAL_MODALITIES:
        raise ValueError("Start with a six-stream visual/IMU/skeleton archive")
    video = arrays["video"]
    if video.ndim != 4 or video.shape[1] != 6 or video.shape[-1] != 512:
        raise ValueError("Expected [questions,6,windows,512] features")
    counts = arrays["window_counts"]
    if counts.shape != (len(video),) or np.any((counts < 1) | (counts > video.shape[2])):
        raise ValueError("Invalid per-question window counts")
    extractor = StgcnFeatureExtractor(**options)
    contract = json.dumps(extractor.contract(), sort_keys=True, separators=(",", ":"))
    split = str(arrays["split"].item())
    groups = defaultdict(list)
    for index, (path, count) in enumerate(zip(arrays["paths"], counts, strict=True)):
        groups[(str(path), int(count))].append(index)
    cache_root = output.parent / (output.stem + "_units")
    cache_root.mkdir(parents=True, exist_ok=True)
    totals = {"recording_window_groups": len(groups), "available_groups": 0, "valid_bins": 0}
    for (path, count), rows in tqdm(groups.items(), desc="Frozen ST-GCN++ recordings"):
        unit = sensor_unit_path(sensor_root, path, split)
        stamps = [
            (p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted((unit / "Skeleton/predictions").glob("*.json"))
        ]
        key = hashlib.sha256(
            json.dumps([contract, str(unit.resolve()), count, stamps]).encode()
        ).hexdigest()
        cache_file = cache_root / f"{key}.npz"
        if cache_file.is_file():
            with np.load(cache_file, allow_pickle=False) as cached:
                encoded = cached["features"]
                available = bool(cached["available"].item())
        else:
            encoded, available, stats = extractor.encode(unit, count)
            temporary = cache_file.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                features=encoded.astype(np.float16),
                available=available,
                diagnostics=json.dumps(stats),
            )
            temporary.replace(cache_file)
        if encoded.shape != (count, 512) or not np.isfinite(encoded).all():
            raise ValueError(f"Invalid per-recording skeleton cache: {cache_file}")
        arrays["video"][rows, 5] = 0
        arrays["video"][rows, 5, :count] = encoded
        arrays["modality_mask"][rows, 5] = available
        totals["available_groups"] += int(available)
        totals["valid_bins"] += int(np.any(encoded != 0, axis=-1).sum())
    arrays["skeleton_encoder"] = np.asarray(SKELETON_ENCODER)
    arrays["skeleton_contract"] = np.asarray(contract)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "contract": json.loads(contract),
                "source": str(features.resolve()),
                "output": str(output.resolve()),
                **totals,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context-seconds", type=float, default=2.0)
    parser.add_argument("--max-gap-seconds", type=float, default=0.5)
    parser.add_argument("--shoulder-width", type=float, default=0.35)
    print(json.dumps(augment_archive(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
