from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .data import discover_dataset
from .stage2 import STAGE2_MODALITIES, STAGE2_MULTIMODAL_MODALITIES

SENSOR_FEATURE_DIMENSION = 512
IMU_DEVICE_ORDER = ("WTC", "WTLA", "WTRA", "WTLL", "WTRL")
H36M_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (0, 4),
    (4, 5),
    (5, 6),
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (8, 11),
    (11, 12),
    (12, 13),
    (8, 14),
    (14, 15),
    (15, 16),
)
DEVICE_PATTERN = re.compile(r"^(WTC|WTLA|WTRA|WTLL|WTRL)", re.IGNORECASE)


def _resample(values: np.ndarray, source_times: np.ndarray, windows: int) -> np.ndarray:
    """Linearly resample a feature sequence onto a fixed normalized timeline."""
    values = np.asarray(values, dtype=np.float32)
    source_times = np.asarray(source_times, dtype=np.float64)
    if values.ndim != 2 or source_times.shape != (values.shape[0],):
        raise ValueError("Resampling expects values [time, feature] and one time per row")
    if values.shape[0] == 0:
        return np.zeros((windows, values.shape[1]), dtype=np.float32)
    order = np.argsort(source_times, kind="stable")
    source_times = source_times[order]
    values = values[order]
    unique_times, inverse = np.unique(source_times, return_inverse=True)
    if unique_times.size != source_times.size:
        sums = np.zeros((unique_times.size, values.shape[1]), dtype=np.float64)
        counts = np.zeros(unique_times.size, dtype=np.float64)
        np.add.at(sums, inverse, values)
        np.add.at(counts, inverse, 1.0)
        values = (sums / counts[:, None]).astype(np.float32)
        source_times = unique_times
    if source_times.size == 1:
        return np.repeat(values, windows, axis=0)
    targets = np.linspace(source_times[0], source_times[-1], windows)
    return np.stack(
        [np.interp(targets, source_times, values[:, column]) for column in range(values.shape[1])],
        axis=1,
    ).astype(np.float32)


def sensor_unit_path(sensor_root: Path, media_path: str, split: str) -> Path:
    relative = Path(str(media_path).replace("\\", "/"))
    parts = relative.parts
    if split.casefold() == "train":
        return sensor_root / "Training" / relative
    if split.casefold() == "test":
        # Test CSV paths may point to a particular video file. Sensors live at
        # Testing/large_model_track_test/LM_test_XXXX.
        if len(parts) < 2:
            return sensor_root / "Testing" / relative
        return sensor_root / "Testing" / Path(*parts[:2])
    raise ValueError(f"Unsupported feature split: {split}")


def _imu_rows(unit_path: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv_path in sorted((unit_path / "IMU").glob("*.csv")):
        frame = pd.read_csv(csv_path, encoding="utf-8-sig")
        if frame.empty or frame.shape[1] < 18:
            continue
        extracted = frame.iloc[:, :18].copy()
        extracted.columns = ["time", "device", *[f"value_{index}" for index in range(16)]]
        
        h_col = next((c for c in frame.columns if 'Height' in c or b'\xe9\xab\x98\xe5\xba\xa6'.decode('utf-8') in c), None)
        p_col = next((c for c in frame.columns if 'Pressure' in c or b'\xe6\xb0\x94\xe5\x8e\x8b'.decode('utf-8') in c), None)
        
        import numpy as np
        extracted['value_16'] = frame[h_col] if h_col else np.nan
        extracted['value_17'] = frame[p_col] if p_col else np.nan
        
        frames.append(extracted)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def encode_imu(unit_path: Path, windows: int) -> tuple[np.ndarray, bool]:
    """Encode five synchronized wearable IMUs into 64-style temporal tokens.

    Each device contributes acceleration, angular velocity, a normalized
    quaternion, and acceleration/angular-speed magnitudes. A five-value device
    presence vector is included so the fusion head can distinguish zeros from a
    missing wearable.
    """
    output = np.zeros((windows, SENSOR_FEATURE_DIMENSION), dtype=np.float32)
    rows = _imu_rows(unit_path)
    if rows.empty:
        return output, False

    rows["timestamp"] = pd.to_datetime(rows["time"], errors="coerce")
    rows["device_id"] = rows["device"].astype(str).str.extract(DEVICE_PATTERN, expand=False)
    numeric_columns = [f"value_{index}" for index in range(16)]
    rows[numeric_columns] = rows[numeric_columns].apply(pd.to_numeric, errors="coerce")
    rows = rows.dropna(subset=["timestamp", "device_id", *numeric_columns[:6]])
    if rows.empty:
        return output, False

    start = rows["timestamp"].min().value / 1e9
    end = rows["timestamp"].max().value / 1e9
    if not np.isfinite(start) or not np.isfinite(end):
        return output, False
    global_targets = np.linspace(start, max(start, end), windows)
    features: list[np.ndarray] = []
    presence = np.zeros(len(IMU_DEVICE_ORDER), dtype=np.float32)
    for device_index, device in enumerate(IMU_DEVICE_ORDER):
        device_rows = rows[rows["device_id"].str.upper() == device].sort_values("timestamp")
        if device_rows.empty:
            features.append(np.zeros((windows, 12), dtype=np.float32))
            continue
        presence[device_index] = 1.0
        times = device_rows["timestamp"].astype("int64").to_numpy(dtype=np.float64) / 1e9
        acceleration = device_rows[[f"value_{index}" for index in range(3)]].to_numpy(
            dtype=np.float32
        )
        angular_velocity = device_rows[[f"value_{index}" for index in range(3, 6)]].to_numpy(
            dtype=np.float32
        )
        quaternion = device_rows[[f"value_{index}" for index in range(12, 16)]].to_numpy(
            dtype=np.float32
        )
        quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True).clip(1e-6)
        # q and -q represent the same rotation. Enforcing sign continuity avoids
        # artificial jumps before interpolation.
        for row_index in range(1, quaternion.shape[0]):
            if np.dot(quaternion[row_index - 1], quaternion[row_index]) < 0:
                quaternion[row_index] *= -1
        values = np.concatenate(
            (
                np.tanh(acceleration / 4.0),
                np.tanh(angular_velocity / 500.0),
                quaternion,
                np.tanh(np.linalg.norm(acceleration, axis=1, keepdims=True) / 4.0),
                np.tanh(np.linalg.norm(angular_velocity, axis=1, keepdims=True) / 500.0),
            ),
            axis=1,
        )
        # Use the clip-wide targets so all five devices remain synchronized.
        resampled = np.stack(
            [np.interp(global_targets, times, values[:, column]) for column in range(12)],
            axis=1,
        ).astype(np.float32)
        features.append(resampled)

    dense = np.concatenate(features, axis=1)
    dense = np.concatenate((dense, np.repeat(presence[None], windows, axis=0)), axis=1)
    output[:, : dense.shape[1]] = dense
    return output, True


def encode_skeleton(unit_path: Path, windows: int) -> tuple[np.ndarray, bool]:
    """Encode Human3.6M-order pose predictions without using image coordinates."""
    output = np.zeros((windows, SENSOR_FEATURE_DIMENSION), dtype=np.float32)
    poses: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    for json_path in sorted((unit_path / "Skeleton" / "predictions").glob("*.json")):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not payload:
            continue
        keypoints = np.asarray(payload[0].get("keypoints", []), dtype=np.float32)
        if keypoints.shape != (17, 3) or not np.isfinite(keypoints).all():
            continue
        confidence = np.asarray(payload[0].get("keypoint_scores", np.ones(17)), dtype=np.float32)
        if confidence.shape != (17,):
            confidence = np.ones(17, dtype=np.float32)
        poses.append(keypoints)
        scores.append(np.nan_to_num(confidence, nan=0.0, posinf=1.0, neginf=0.0))
    if not poses:
        return output, False

    pose = np.stack(poses)
    confidence = np.stack(scores)
    pelvis = pose[:, :1].copy()
    centered = pose - pelvis
    bone_vectors = np.stack(
        [centered[:, child] - centered[:, parent] for parent, child in H36M_EDGES],
        axis=1,
    )
    lengths = np.linalg.norm(bone_vectors, axis=2)
    valid_lengths = lengths[np.isfinite(lengths) & (lengths > 1e-5)]
    scale = float(np.median(valid_lengths)) if valid_lengths.size else 1.0
    centered /= max(scale, 1e-5)
    bone_vectors /= max(scale, 1e-5)
    velocity = np.diff(centered, axis=0, prepend=centered[:1])
    descriptor = np.concatenate(
        (
            centered.reshape(centered.shape[0], -1),
            velocity.reshape(velocity.shape[0], -1),
            bone_vectors.reshape(bone_vectors.shape[0], -1),
            confidence,
        ),
        axis=1,
    )
    descriptor = np.clip(descriptor, -10.0, 10.0)
    resampled = _resample(descriptor, np.arange(descriptor.shape[0]), windows)
    output[:, : resampled.shape[1]] = resampled
    return output, True


def _encode_sensor_unit(
    task: tuple[Path, str, str, int],
) -> tuple[str, int, np.ndarray, bool, np.ndarray, bool]:
    sensor_root, media_path, split, windows = task
    unit = sensor_unit_path(sensor_root, media_path, split)
    imu, has_imu = encode_imu(unit, windows)
    skeleton, has_skeleton = encode_skeleton(unit, windows)
    return media_path, windows, imu, has_imu, skeleton, has_skeleton


def augment_feature_archive(
    features_path: Path,
    output_path: Path,
    *,
    data_dir: Path | None = None,
    workers: int | None = None,
) -> Path:
    """Append IMU and skeleton temporal features to an InternVideo2 archive."""
    dataset = discover_dataset(data_dir)
    sensor_root = dataset.root / "sensors" / "LMT_(IMU,Radar,Skeleton)"
    if not sensor_root.is_dir():
        raise FileNotFoundError(f"Sensor dataset not found: {sensor_root}")

    with np.load(features_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    modalities = tuple(arrays["modalities"].astype(str).tolist())
    if modalities != STAGE2_MODALITIES:
        raise ValueError(f"Expected base modalities {STAGE2_MODALITIES}, found {modalities}")
    video = arrays["video"]
    if video.ndim != 4 or video.shape[-1] != SENSOR_FEATURE_DIMENSION:
        raise ValueError("Sensor augmentation requires [row, modality, window, 512] features")
    split = str(arrays["split"].item())
    paths = arrays["paths"].astype(str)
    window_counts = arrays["window_counts"].astype(np.int64)
    sensors = np.zeros((video.shape[0], 2, video.shape[2], video.shape[3]), dtype=np.float16)
    sensor_mask = np.zeros((video.shape[0], 2), dtype=bool)
    rows_by_key: dict[tuple[str, int], list[int]] = {}
    for row, (media_path, row_windows) in enumerate(zip(paths, window_counts, strict=True)):
        rows_by_key.setdefault((media_path, int(row_windows)), []).append(row)
    tasks = [
        (sensor_root, media_path, split, row_windows)
        for media_path, row_windows in rows_by_key
    ]
    workers = workers or min(16, max(4, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        encoded_units = executor.map(_encode_sensor_unit, tasks)
        for media_path, row_windows, imu, has_imu, skeleton, has_skeleton in tqdm(
            encoded_units,
            total=len(tasks),
            desc=f"Sensor features ({workers} workers)",
        ):
            for row in rows_by_key[(media_path, row_windows)]:
                sensors[row, 0, :row_windows] = imu.astype(np.float16)
                sensors[row, 1, :row_windows] = skeleton.astype(np.float16)
                sensor_mask[row] = (has_imu, has_skeleton)

    arrays["video"] = np.concatenate((video, sensors), axis=1)
    arrays["modality_mask"] = np.concatenate((arrays["modality_mask"], sensor_mask), axis=1)
    arrays["modalities"] = np.asarray(STAGE2_MULTIMODAL_MODALITIES)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output_path)
    print(
        f"Wrote {output_path} with {sensor_mask[:, 0].sum()}/{len(paths)} IMU and "
        f"{sensor_mask[:, 1].sum()}/{len(paths)} skeleton rows available"
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IMU/skeleton Stage 2 features")
    parser.add_argument("features", type=Path, help="InternVideo2 Stage 2 feature archive")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    augment_feature_archive(
        args.features,
        args.output,
        data_dir=args.data_dir,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
