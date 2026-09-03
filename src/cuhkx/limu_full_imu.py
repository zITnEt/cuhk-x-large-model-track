"""Pretrained base_v1 plus a trainable residual for all remaining numeric IMU fields.

The original six-channel encoder stays frozen. Magnetometer, orientation and
telemetry remain available to the downstream head through a separate learned branch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from .data import discover_dataset
from .limu_bert import CHECKPOINTS, DEFAULT_ROOT, UPSTREAM_REVISION, load_encoder, verify_files
from .limu_features import CONTEXT_SAMPLES, MAX_GAP_SECONDS, SAMPLE_HZ
from .sensor_fusion import LimuSensorProjection
from .sensors import DEVICE_PATTERN, IMU_DEVICE_ORDER, sensor_unit_path
from .stage2 import STAGE2_MULTIMODAL_MODALITIES

IMU_ENCODER = "original_limu_bert_base_v1_full_imu_v1"
EMBED_DIM = 72
DEVICES = len(IMU_DEVICE_ORDER)
INERTIAL_CHANNELS = ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z")
RAW_CHANNELS = (
    *INERTIAL_CHANNELS,
    "mag_x",
    "mag_y",
    "mag_z",
    "angle_x",
    "angle_y",
    "angle_z",
    "q0",
    "q1",
    "q2",
    "q3",
    "temperature",
    "battery",
    "height",
    "pressure",
)
AUX_CHANNELS = (
    "mag_x",
    "mag_y",
    "mag_z",
    "angle_x_sin",
    "angle_y_sin",
    "angle_z_sin",
    "angle_x_cos",
    "angle_y_cos",
    "angle_z_cos",
    "q0",
    "q1",
    "q2",
    "q3",
    "temperature",
    "battery",
    "height",
    "pressure",
)
AUX_DIM = len(AUX_CHANNELS)
# Sin/cos of one Euler axis share validity; the four quaternion coordinates share
# validity. This preserves per-channel missingness without exceeding 512 features.
MASK_CHANNELS = (
    "mag_x",
    "mag_y",
    "mag_z",
    "angle_x",
    "angle_y",
    "angle_z",
    "quaternion",
    "temperature",
    "battery",
    "height",
    "pressure",
)
AUX_MASK_INDICES = (0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 6, 6, 6, 7, 8, 9, 10)
MASK_DIM = len(MASK_CHANNELS)
DEVICE_DIM = EMBED_DIM + AUX_DIM + MASK_DIM
QUALITY_START = DEVICES * DEVICE_DIM
PACKED_DIM = QUALITY_START + 2 * DEVICES  # 510, fits the existing 512-wide modality

# Resolve by header, never by a fixed column offset: some test files have two
# additional barometer columns before Version/Battery.
CSV_ALIASES = {
    "time": ("时间", "time"),
    "device": ("设备名称", "DeviceName"),
    "temperature": ("温度(°C)", "Temperature(°C)"),
    "battery": ("电量(%)", "Battery level(%)"),
    "firmware": ("版本号()", "Version()"),
    "height": ("高度(m)", "Height(m)"),
    "pressure": ("气压(kPa)", "Pressure(kPa)"),
}
for axis in "XYZ":
    for key, aliases in (
        ("acc", (f"加速度{axis}(g)", f"Acc{axis}(g)")),
        ("gyro", (f"角速度{axis}(°/s)", f"As{axis}(°/s)")),
        ("angle", (f"角度{axis}(°)", f"Angle{axis}(°)")),
        ("mag", (f"磁场{axis}(uT)", f"H{axis}(uT)")),
    ):
        CSV_ALIASES[f"{key}_{axis.lower()}"] = aliases
for index in range(4):
    CSV_ALIASES[f"q{index}"] = (f"四元数{index}()", f"Q{index}()")


def read_full_imu_rows(unit: Path) -> pd.DataFrame:
    frames = []
    aliases = {alias: key for key, values in CSV_ALIASES.items() for alias in (*values, key)}
    for path in sorted((unit / "IMU").glob("*.csv")):
        frame = pd.read_csv(path, encoding="utf-8-sig")
        unknown = set(frame.columns) - set(aliases)
        if unknown:
            raise ValueError(f"Unmapped IMU columns in {path}: {sorted(unknown)}")
        frame = frame.rename(columns=aliases)
        if frame.columns.duplicated().any():
            raise ValueError(f"Duplicate IMU channel headers in {path}")
        missing = {"time", "device", *INERTIAL_CHANNELS} - set(frame.columns)
        if missing:
            raise ValueError(f"Missing base_v1 IMU channels in {path}: {sorted(missing)}")
        for column in RAW_CHANNELS:
            if column not in frame:
                frame[column] = np.nan
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _auxiliary(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode circular angles and quaternion sign before duplicate aggregation."""
    magnetic = values[:, 6:9]
    magnetic_valid = np.isfinite(magnetic)
    magnetic = np.where(magnetic_valid, magnetic, 0) / 100.0
    angles = values[:, 9:12]
    angle_valid = np.isfinite(angles)
    radians = np.deg2rad(np.where(angle_valid, angles, 0))
    quaternion = values[:, 12:16].copy()
    norms = np.linalg.norm(quaternion, axis=1)
    q_valid = np.isfinite(quaternion).all(axis=1) & (norms > 1e-6)
    quaternion[~q_valid] = 0
    quaternion[q_valid] /= norms[q_valid, None]
    previous = None
    for i in np.flatnonzero(q_valid):
        q = quaternion[i]
        # Canonical starting sign makes an entire recording invariant to q -> -q.
        if previous is None:
            if q[np.argmax(np.abs(q))] < 0:
                quaternion[i] *= -1
        elif np.dot(previous, q) < 0:
            quaternion[i] *= -1
        previous = quaternion[i].copy()
    other = values[:, 16:20]
    other_valid = np.isfinite(other)
    # Fixed unit conversions; never estimate statistics from validation/test data.
    other = np.where(other_valid, other, 0) / np.array([100, 100, 1000, 100])
    auxiliary = np.concatenate(
        [magnetic, np.sin(radians), np.cos(radians), quaternion, other], axis=1
    )
    valid = np.concatenate([magnetic_valid, angle_valid, q_valid[:, None], other_valid], axis=1)
    return (
        np.where(valid[:, AUX_MASK_INDICES], auxiliary, 0).astype(np.float32),
        valid.astype(np.float32),
    )


def prepare_full_windows(rows: pd.DataFrame, windows: int) -> list[tuple]:
    """Return (bin, device, inertial6, pool, quality, aux17, availability11)."""
    if windows <= 0:
        raise ValueError("Window count must be positive")
    if rows.empty:
        return []
    rows = rows.copy()
    rows["timestamp"] = pd.to_datetime(rows["time"], errors="coerce", format="mixed")
    rows["device_id"] = rows["device"].astype(str).str.extract(DEVICE_PATTERN, expand=False)
    rows[list(RAW_CHANNELS)] = rows[list(RAW_CHANNELS)].apply(pd.to_numeric, errors="coerce")
    rows = rows.dropna(subset=["timestamp", "device_id"])
    rows = rows[np.isfinite(rows[list(INERTIAL_CHANNELS)].to_numpy()).all(axis=1)]
    if rows.empty:
        return []
    origin = int(rows["timestamp"].astype("int64").min())
    rows["seconds"] = (rows["timestamp"].astype("int64") - origin) / 1e9
    duration = float(rows["seconds"].max())
    if duration <= 0:
        return []
    centers = (np.arange(windows) + 0.5) * duration / windows
    tasks = []
    for device_index, device in enumerate(IMU_DEVICE_ORDER):
        selected = rows[rows["device_id"].str.upper() == device].sort_values("seconds")
        if len(selected) < 2:
            continue
        times = selected["seconds"].to_numpy(dtype=np.float64)
        values = selected[list(RAW_CHANNELS)].to_numpy(dtype=np.float32)
        boundaries = np.r_[0, np.flatnonzero(np.diff(times) > MAX_GAP_SECONDS) + 1, len(times)]
        for begin, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            raw = values[begin:end]
            aux, mask = _auxiliary(raw)
            combined = np.concatenate([raw[:, :6], aux, mask], axis=1)
            # Quaternion signs were aligned above, so antipodal duplicates cannot cancel.
            grouped = pd.DataFrame(combined, index=times[begin:end]).groupby(level=0).mean()
            local = grouped.index.to_numpy(dtype=np.float64)
            if len(local) < 2:
                continue
            sample_count = int(np.floor((local[-1] - local[0]) * SAMPLE_HZ)) + 1
            grid = local[0] + np.arange(sample_count) / SAMPLE_HZ
            if len(grid) < 2:
                continue
            source = grouped.to_numpy(dtype=np.float32)
            interpolated = np.stack(
                [np.interp(grid, local, source[:, c]) for c in range(source.shape[1])], axis=-1
            ).astype(np.float32)
            native = interpolated[:, :6].copy()
            native[:, :3] *= 9.80665 / 9.8
            native[:, 3:6] *= np.pi / 180
            aux = interpolated[:, 6 : 6 + AUX_DIM].copy()
            # Do not interpolate across missing auxiliary readings.
            mask = (interpolated[:, 6 + AUX_DIM :] >= 1 - 1e-6).astype(np.float32)
            norm = np.linalg.norm(aux[:, 9:13], axis=1, keepdims=True)
            mask[:, 6:7] *= norm > 1e-6
            aux[:, 9:13] /= norm.clip(1e-6)
            aux *= mask[:, AUX_MASK_INDICES]
            covered = np.flatnonzero((centers >= grid[0]) & (centers <= local[-1]))
            for target in covered:
                center = centers[target]
                nearest = int(np.argmin(np.abs(grid - center)))
                requested = min(CONTEXT_SAMPLES, max(4, len(grid) // 2))
                start = max(0, nearest - requested // 2)
                stop = min(len(grid), nearest + (requested + 1) // 2)
                pool = np.flatnonzero(np.abs(grid[start:stop] - center) <= duration / windows / 2)
                if not len(pool):
                    pool = np.array([nearest - start])
                raw_local = local[
                    (local >= grid[start] - 1 / SAMPLE_HZ)
                    & (local <= grid[stop - 1] + 1 / SAMPLE_HZ)
                ]
                gap = float(np.diff(raw_local).max()) if len(raw_local) > 1 else MAX_GAP_SECONDS
                quality = np.array(
                    [(stop - start) / requested, min(1, gap / MAX_GAP_SECONDS)], dtype=np.float32
                )
                tasks.append(
                    (
                        target,
                        device_index,
                        native[start:stop],
                        pool,
                        quality,
                        aux[start:stop],
                        mask[start:stop],
                    )
                )
    return tasks


class FullImuSensorProjection(LimuSensorProjection):
    """Pretrained base_v1 embedding plus magnetic/orientation/telemetry residual."""

    def __init__(self, hidden: int, dropout: float):
        super().__init__(hidden, dropout)
        del self.magnetic_adapter  # All extra fields use the combined auxiliary branch.
        self.auxiliary_projection = nn.Linear(AUX_DIM + MASK_DIM, EMBED_DIM, bias=False)
        nn.init.zeros_(self.auxiliary_projection.weight)

    def forward(self, packed: torch.Tensor, query: torch.Tensor):
        if packed.shape[-1] != 512:
            raise ValueError("Full IMU requires a 512-wide packed feature")
        device = packed[..., :QUALITY_START].reshape(*packed.shape[:-1], DEVICES, DEVICE_DIM)
        embeddings = device[..., :EMBED_DIM] + self.auxiliary_projection(device[..., EMBED_DIM:])
        quality = packed[..., QUALITY_START:PACKED_DIM].reshape(*packed.shape[:-1], DEVICES, 2)
        return self._fuse_embeddings(embeddings, quality, query)


def validate_packed(imu: np.ndarray) -> None:
    if imu.shape[-1] != 512 or not np.isfinite(imu).all():
        raise ValueError("Invalid full IMU packed features")
    quality = imu[..., QUALITY_START:PACKED_DIM]
    per_device = imu[..., :QUALITY_START].reshape(*imu.shape[:-1], DEVICES, DEVICE_DIM)
    masks = per_device[..., EMBED_DIM + AUX_DIM :]
    values = per_device[..., EMBED_DIM : EMBED_DIM + AUX_DIM]
    if (
        (quality < 0).any()
        or (quality > 1).any()
        or (masks < 0).any()
        or (masks > 1).any()
        or np.any(values[masks[..., AUX_MASK_INDICES] == 0] != 0)
        or np.any(imu[..., PACKED_DIM:] != 0)
    ):
        raise ValueError("Invalid full IMU masks, quality, or padding")


class FullImuFeatureExtractor:
    def __init__(
        self,
        *,
        checkpoint: str = "uci",
        device: str = "cpu",
        batch_size: int = 128,
        root: Path = DEFAULT_ROOT,
    ):
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")
        self.encoder = load_encoder(checkpoint, root=root, device=device)
        installation = verify_files(root)
        checkpoint_file = f"saved/pretrain_base_{checkpoint}_20_120/{checkpoint}.pt"
        self.device, self.batch_size = device, batch_size
        self.contract = {
            "encoder": IMU_ENCODER,
            "model_version": "base_v1",
            "checkpoint": {
                "name": checkpoint,
                "revision": UPSTREAM_REVISION,
                "sha256": installation["sha256"][checkpoint_file],
                "input_channels": 6,
                "pretrained": True,
            },
            "devices": list(IMU_DEVICE_ORDER),
            "encoder_channels": list(INERTIAL_CHANNELS),
            "raw_numeric_channels": list(RAW_CHANNELS),
            "auxiliary_features": list(AUX_CHANNELS),
            "availability_fields": list(MASK_CHANNELS),
            "auxiliary_mask_indices": list(AUX_MASK_INDICES),
            "magnetic_scale_from_microtesla": 0.01,
            "acceleration_scale_from_g": 9.80665 / 9.8,
            "gyro_scale_from_degrees_per_second": float(np.pi / 180),
            "auxiliary_scale": [100, 100, 1000, 100],
            "layout": "5x(72_base_v1+17_aux+11_availability)+5x2_quality+2_zero_padding",
            "sample_hz": SAMPLE_HZ,
            "context_samples": CONTEXT_SAMPLES,
            "context_policy": "centered_half_segment_capped_120_clipped_at_boundaries",
            "alignment": "normalized_recording_time_bin_centers",
            "max_gap_seconds": MAX_GAP_SECONDS,
            "pooling": "mean_contextual_tokens_in_video_bin",
            "excluded_metadata": ["time", "device", "firmware"],
            "source_sha256": {
                name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("limu_full_imu.py", "limu_bert.py", "sensor_fusion.py")
            },
        }

    def encode(self, unit: Path, windows: int) -> tuple[np.ndarray, bool]:
        output = np.zeros((windows, 512), dtype=np.float32)
        groups = defaultdict(list)
        for task in prepare_full_windows(read_full_imu_rows(unit), windows):
            groups[len(task[2])].append(task)
        with torch.inference_mode():
            for tasks in groups.values():
                for start in range(0, len(tasks), self.batch_size):
                    batch = tasks[start : start + self.batch_size]
                    inputs = torch.from_numpy(np.stack([t[2] for t in batch])).to(self.device)
                    embeddings = self.encoder(inputs).cpu().numpy()  # Six pretrained inputs.
                    for task, embedding in zip(batch, embeddings, strict=True):
                        target, device, _, pool, quality, aux, mask = task
                        offset = device * DEVICE_DIM
                        output[target, offset : offset + DEVICE_DIM] = np.concatenate(
                            [
                                embedding[pool].mean(axis=0),
                                aux[pool].mean(axis=0),
                                mask[pool].mean(axis=0),
                            ]
                        )
                        output[
                            target, QUALITY_START + 2 * device : QUALITY_START + 2 * device + 2
                        ] = quality
        validate_packed(output)
        return output, bool(groups)


def augment_archive(
    features: Path,
    output: Path,
    *,
    checkpoint: str = "uci",
    data_dir: Path | None = None,
    device: str = "cpu",
    batch_size: int = 128,
) -> Path:
    if features.resolve() == output.resolve() or output.exists():
        raise ValueError("Use a new output path; existing feature archives are never overwritten")
    extractor = FullImuFeatureExtractor(checkpoint=checkpoint, device=device, batch_size=batch_size)
    contract = json.dumps(extractor.contract, sort_keys=True, separators=(",", ":"))
    sensor_root = discover_dataset(data_dir).root / "sensors/LMT_(IMU,Radar,Skeleton)"
    with np.load(features, allow_pickle=False) as source:
        arrays = {k: source[k] for k in source.files}
    if tuple(arrays["modalities"].astype(str)) != STAGE2_MULTIMODAL_MODALITIES or arrays[
        "video"
    ].shape[1:] != (6, 64, 512):
        raise ValueError("Start from a six-stream, 64-bin, 512-feature archive")
    split = str(arrays["split"].item())
    grouped = defaultdict(list)
    for i, (path, count) in enumerate(zip(arrays["paths"], arrays["window_counts"], strict=True)):
        grouped[(str(path), int(count))].append(i)
    cache_root = output.parent / (output.stem + "_units")
    cache_root.mkdir(parents=True, exist_ok=True)
    for (path, count), indices in tqdm(grouped.items(), desc="Pretrained base_v1 + full IMU"):
        unit = sensor_unit_path(sensor_root, path, split)
        stamps = [
            (p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted((unit / "IMU").glob("*.csv"))
        ]
        key = hashlib.sha256(json.dumps([contract, path, count, stamps]).encode()).hexdigest()
        cache_file = cache_root / f"{key}.npz"
        if cache_file.is_file():
            with np.load(cache_file, allow_pickle=False) as cached:
                encoded, available = cached["features"], bool(cached["available"].item())
            validate_packed(encoded)
        else:
            encoded, available = extractor.encode(unit, count)
            temporary = cache_file.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, features=encoded, available=available)
            temporary.replace(cache_file)
        arrays["video"][indices, 4] = 0
        arrays["video"][indices, 4, :count] = encoded
        arrays["modality_mask"][indices, 4] = available
    arrays["imu_encoder"], arrays["imu_contract"] = np.asarray(IMU_ENCODER), np.asarray(contract)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "contract": extractor.contract,
                "source": str(features),
                "output": str(output),
                "recordings": len(grouped),
                "questions": len(arrays["qa_ids"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, default="uci")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    augment_archive(
        args.features,
        args.output,
        checkpoint=args.checkpoint,
        data_dir=args.data_dir,
        device=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
