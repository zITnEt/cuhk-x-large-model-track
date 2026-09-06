"""Frozen original LIMU-BERT features with an explicit five-device contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .data import discover_dataset
from .limu_bert import DEFAULT_ROOT, UPSTREAM_REVISION, load_encoder, verify_files
from .sensors import DEVICE_PATTERN, IMU_DEVICE_ORDER, sensor_unit_path
from .stage2 import STAGE2_MULTIMODAL_MODALITIES

IMU_ENCODER = "original_limu_bert_uci_orientation_temperature_height_v2"
EMBED_DIM = 72
DEVICES = len(IMU_DEVICE_ORDER)
AUX_CHANNELS = (
    "mag_x", "mag_y", "mag_z", "angle_x", "angle_y", "angle_z",
    "q0", "q1", "q2", "q3", "temperature", "height",
)
AUX_DIM = len(AUX_CHANNELS)
DEVICE_DIM = EMBED_DIM + AUX_DIM * 2  # 12 values and 12 availability fields
QUALITY_START = DEVICES * DEVICE_DIM
PACKED_DIM = QUALITY_START + DEVICES * 2
SAMPLE_HZ = 20
CONTEXT_SAMPLES = 120
MAX_GAP_SECONDS = 0.5


def feature_contract(root: Path = DEFAULT_ROOT) -> dict:
    manifest = verify_files(root)
    return {
        "encoder": IMU_ENCODER,
        "revision": UPSTREAM_REVISION,
        "checkpoint_sha256": manifest["sha256"]["saved/pretrain_base_uci_20_120/uci.pt"],
        "extractor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "devices": list(IMU_DEVICE_ORDER),
        "embedding_dimension": EMBED_DIM,
        "raw_channels_per_device": 18,
        "magnetic_branch": "trainable_linear_12_to_72_residual",
        "magnetic_scale_from_microtesla": 0.01,
        "sample_hz": SAMPLE_HZ,
        "context_samples": CONTEXT_SAMPLES,
        "context_policy": "centered_half_segment_capped_120_clipped_at_boundaries",
        "max_gap_seconds": MAX_GAP_SECONDS,
        "acceleration_scale_from_g": 9.80665 / 9.8,
        "gyro_scale_from_degrees_per_second": float(np.pi / 180),
        "pooling": "mean_contextual_tokens_in_video_bin",
        "alignment": "normalized_recording_time_bin_centers",
        "layout": "5x96_limu72_aux12_valid12_then_5x2_coverage_gap_then_zero_padding",
        "aux_channels": list(AUX_CHANNELS),
        "aux_scaling": "mag/100,euler_unwrapped_radians/pi,unit_quaternion,temp/100,height/1000",
        "missing_aux": "zero_with_per_channel_availability",
        "frozen": True,
    }


def _scaled_auxiliary(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Twelve named sensor fields; orientation continuity precedes interpolation."""
    valid = np.isfinite(raw)
    values = np.where(valid, raw, 0).astype(np.float32)
    values[:, :3] /= 100.0
    for axis in range(3, 6):
        indices = np.flatnonzero(valid[:, axis])
        # Do not unwrap across an interval with missing readings.
        for group in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            values[group, axis] = np.unwrap(np.deg2rad(values[group, axis])) / np.pi
    q = values[:, 6:10]
    norms = np.linalg.norm(q, axis=1)
    q_valid = valid[:, 6:10].all(1) & (norms > 1e-6)
    valid[:, 6:10] = q_valid[:, None]
    q[~q_valid] = 0
    q[q_valid] /= norms[q_valid, None]
    previous = None
    for i in np.flatnonzero(q_valid):
        if previous is None:
            if q[i, np.argmax(np.abs(q[i]))] < 0:
                q[i] *= -1
        elif np.dot(previous, q[i]) < 0:
            q[i] *= -1
        previous = q[i].copy()
    values[:, 10] /= 100.0
    values[:, 11] /= 1000.0
    return values, valid.astype(np.float32)


def prepare_windows(rows: pd.DataFrame, windows: int) -> list[tuple]:
    """Return variable-length contiguous windows; never send padding through BERT.

    Short recordings use shorter sequences. A token represents the local video
    bin, with up to six seconds of context, rather than a repeated clip average.
    """
    if windows <= 0:
        raise ValueError("Window count must be positive")
    if rows.empty:
        return []
    rows = rows.copy()
    rows["timestamp"] = pd.to_datetime(rows["time"], errors="coerce", format="mixed")
    rows["device_id"] = rows["device"].astype(str).str.extract(DEVICE_PATTERN, expand=False)
    columns = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", *AUX_CHANNELS]
    for column in columns:
        if column not in rows:
            rows[column] = np.nan
    rows[columns] = rows[columns].apply(pd.to_numeric, errors="coerce")
    rows = rows.dropna(subset=["timestamp", "device_id", *columns[:6]])
    rows = rows[np.isfinite(rows[columns[:6]].to_numpy()).all(axis=1)]
    if rows.empty:
        return []
    origin = int(rows["timestamp"].astype("int64").min())
    rows["seconds"] = (rows["timestamp"].astype("int64") - origin) / 1e9
    duration = float(rows["seconds"].max())
    if duration <= 0:
        return []
    centers = (np.arange(windows) + 0.5) * duration / windows
    bin_half_width = duration / windows / 2
    tasks = []
    for device_index, device in enumerate(IMU_DEVICE_ORDER):
        selected = rows.loc[rows["device_id"].str.upper() == device]
        selected = selected.sort_values("seconds")
        times = selected["seconds"].to_numpy(dtype=np.float64)
        values = selected[columns].to_numpy(dtype=np.float32)
        if len(times) < 2:
            continue
        values[:, :3] *= 9.80665 / 9.8
        values[:, 3:6] *= np.pi / 180
        boundaries = np.r_[0, np.flatnonzero(np.diff(times) > MAX_GAP_SECONDS) + 1, len(times)]
        for begin, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            segment_times, segment_values = times[begin:end], values[begin:end]
            if len(segment_times) < 2:
                continue
            aux, valid = _scaled_auxiliary(segment_values[:, 6:])
            combined = np.concatenate([segment_values[:, :6], aux, valid], axis=-1)
            grouped = pd.DataFrame(combined, index=segment_times).groupby(level=0).mean()
            segment_times = grouped.index.to_numpy(dtype=np.float64)
            segment_values = grouped.to_numpy(dtype=np.float32)
            if len(segment_times) < 2:
                continue
            grid = segment_times[0] + np.arange(
                int(np.floor((segment_times[-1] - segment_times[0]) * SAMPLE_HZ)) + 1
            ) / SAMPLE_HZ
            if len(grid) < 2:
                continue
            sequence = np.stack([
                np.interp(grid, segment_times, segment_values[:, channel])
                for channel in range(6 + 2 * AUX_DIM)
            ], axis=-1).astype(np.float32)
            # Interpolated missingness must not invent a valid auxiliary reading.
            sequence[:, 18:] = (sequence[:, 18:] >= 1 - 1e-6).astype(np.float32)
            sequence[:, 6:18] *= sequence[:, 18:]
            q = sequence[:, 12:16]
            q_norm = np.linalg.norm(q, axis=1, keepdims=True)
            q /= np.maximum(q_norm, 1e-6)
            covered = np.flatnonzero((centers >= grid[0]) & (centers <= segment_times[-1]))
            for target_index in covered:
                center = centers[target_index]
                nearest = int(np.argmin(np.abs(grid - center)))
                # The released tied-attention encoder often smooths tokens
                # within a context. Vary the local context even on short clips.
                requested = min(CONTEXT_SAMPLES, max(4, len(grid) // 2))
                start = max(0, nearest - requested // 2)
                stop = min(len(grid), nearest + (requested + 1) // 2)
                length = stop - start
                local_times = grid[start:stop]
                pool = np.flatnonzero(np.abs(local_times - center) <= bin_half_width)
                if not len(pool):
                    pool = np.asarray([nearest - start])
                raw_local = segment_times[
                    (segment_times >= local_times[0] - 1 / SAMPLE_HZ)
                    & (segment_times <= local_times[-1] + 1 / SAMPLE_HZ)
                ]
                gap = float(np.diff(raw_local).max()) if len(raw_local) > 1 else MAX_GAP_SECONDS
                quality = np.asarray([
                    length / requested, min(1.0, gap / MAX_GAP_SECONDS)
                ], dtype=np.float32)
                tasks.append((target_index, device_index, sequence[start:stop], pool, quality))
    return tasks


class LimuFeatureExtractor:
    def __init__(self, *, device: str = "cpu", batch_size: int = 128,
                 root: Path = DEFAULT_ROOT):
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")
        self.encoder = load_encoder("uci", root=root, device=device)
        self.device, self.batch_size = device, batch_size

    def encode(self, unit: Path, windows: int) -> tuple[np.ndarray, bool]:
        # Header-based reader handles Chinese/English CSVs and optional telemetry.
        from .limu_full_imu import read_full_imu_rows

        output = np.zeros((windows, 512), dtype=np.float32)
        groups = defaultdict(list)
        for task in prepare_windows(read_full_imu_rows(unit), windows):
            groups[len(task[2])].append(task)
        with torch.inference_mode():
            for tasks in groups.values():
                for start in range(0, len(tasks), self.batch_size):
                    batch = tasks[start:start + self.batch_size]
                    inputs = torch.from_numpy(np.stack([item[2] for item in batch])).to(self.device)
                    # The six-channel pretrained path is frozen. The linear
                    # magnetic residual is learned later; linearity lets us cache
                    # mean magnetic values without losing training equivalence.
                    embeddings = self.encoder(inputs[..., :6]).cpu().numpy()
                    for task, embedding in zip(batch, embeddings, strict=True):
                        target, device, _, pool, quality = task
                        offset = device * DEVICE_DIM
                        output[target, offset:offset + EMBED_DIM] = (
                            embedding[pool].mean(axis=0)
                        )
                        aux_valid = task[2][pool, 18:30]
                        raw_extra = task[2][pool, 6:18].sum(axis=0) / np.maximum(
                            aux_valid.sum(axis=0), 1
                        )
                        q = raw_extra[6:10]
                        q /= max(float(np.linalg.norm(q)), 1e-6)
                        output[target, offset + EMBED_DIM:offset + EMBED_DIM + AUX_DIM] = raw_extra
                        output[target, offset + EMBED_DIM + AUX_DIM:offset + DEVICE_DIM] = (
                            aux_valid.mean(axis=0)
                        )
                        quality_start = QUALITY_START + 2 * device
                        output[target, quality_start:quality_start + 2] = quality
        if not np.isfinite(output).all():
            raise ValueError(f"Nonfinite LIMU-BERT output for {unit}")
        return output, bool(groups)


def augment_archive(features: Path, output: Path, *, device: str = "cpu",
                    batch_size: int = 128, data_dir: Path | None = None) -> Path:
    if features.resolve() == output.resolve():
        raise ValueError("Preserve the baseline cache; choose a separate output path")
    dataset = discover_dataset(data_dir)
    sensor_root = dataset.root / "sensors/LMT_(IMU,Radar,Skeleton)"
    contract = json.dumps(feature_contract(), sort_keys=True, separators=(",", ":"))
    with np.load(features, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if tuple(arrays["modalities"].astype(str)) != STAGE2_MULTIMODAL_MODALITIES:
        raise ValueError("Start from the six-stream video/IMU/skeleton feature cache")
    if arrays["video"].shape[1:] != (6, 64, 512):
        raise ValueError("This experiment requires six modalities and 64 temporal bins")
    extractor = LimuFeatureExtractor(device=device, batch_size=batch_size)
    split = str(arrays["split"].item())
    rows_by_unit = defaultdict(list)
    for i, (path, count) in enumerate(zip(arrays["paths"], arrays["window_counts"], strict=True)):
        rows_by_unit[(str(path), int(count))].append(i)
    # Resume extraction by recording, with a contract-specific directory.
    cache_root = output.parent / (output.stem + "_units")
    cache_root.mkdir(parents=True, exist_ok=True)
    totals = {"recordings": len(rows_by_unit), "with_imu": 0, "valid_device_bins": 0}
    for (path, count), indices in tqdm(rows_by_unit.items(), desc="Frozen LIMU-BERT recordings"):
        unit = sensor_unit_path(sensor_root, path, split)
        source_stamp = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                        for p in sorted((unit / "IMU").glob("*.csv"))]
        key = hashlib.sha256(json.dumps([contract, path, count, source_stamp]).encode()).hexdigest()
        cache_file = cache_root / f"{key}.npz"
        if cache_file.is_file():
            with np.load(cache_file, allow_pickle=False) as cached:
                encoded, available = cached["features"], bool(cached["available"].item())
        else:
            encoded, available = extractor.encode(unit, count)
            temporary = cache_file.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, features=encoded.astype(np.float16), available=available)
            temporary.replace(cache_file)
        arrays["video"][indices, 4] = 0
        arrays["video"][indices, 4, :count] = encoded
        arrays["modality_mask"][indices, 4] = available
        totals["with_imu"] += int(available)
        totals["valid_device_bins"] += int((encoded[:, QUALITY_START:PACKED_DIM:2] > 0).sum())
    arrays["imu_encoder"] = np.asarray(IMU_ENCODER)
    arrays["imu_contract"] = np.asarray(contract)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
    output.with_suffix(".json").write_text(json.dumps({
        "contract": json.loads(contract), "source": str(features),
        "output": str(output), "questions": len(arrays["qa_ids"]), **totals,
    }, indent=2))
    print(json.dumps(totals), flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    augment_archive(args.features, args.output, device=args.device,
                    batch_size=args.batch_size, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
