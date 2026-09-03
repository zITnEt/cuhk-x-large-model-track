from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RADAR_ENCODER = "radar-point-window-v1"
RADAR_CONTRACT_VERSION = 1
RADAR_FEATURE_DIMENSION = 512
RADAR_PACKED_DIMENSION = 48
RADAR_QUALITY_INDEX = 4
RADAR_CONTEXT_FRAMES = 16
RADAR_COLUMNS = ("timestamp", "frame", "DetObj#", "x", "y", "z", "v", "snr", "noise")
WAVE2BODY_RADAR_ENCODER = "wave2body-point-mae-v1"
WAVE2BODY_TOKEN_DIMENSION = 128
WAVE2BODY_PACKED_DIMENSION = WAVE2BODY_TOKEN_DIMENSION + RADAR_PACKED_DIMENSION
WAVE2BODY_QUALITY_INDEX = WAVE2BODY_TOKEN_DIMENSION + RADAR_QUALITY_INDEX
RADAR_ENCODERS = (RADAR_ENCODER, WAVE2BODY_RADAR_ENCODER)


def radar_layout(encoder: str) -> tuple[int, int]:
    if encoder == RADAR_ENCODER:
        return RADAR_PACKED_DIMENSION, RADAR_QUALITY_INDEX
    if encoder == WAVE2BODY_RADAR_ENCODER:
        return WAVE2BODY_PACKED_DIMENSION, WAVE2BODY_QUALITY_INDEX
    raise ValueError(f"Unsupported radar encoder: {encoder}")


def radar_contract(*, context_frames: int = RADAR_CONTEXT_FRAMES) -> str:
    """Return the exact, serialized preprocessing contract stored with an archive."""
    payload = {
        "alignment": "uniform_clip_targets_with_overlapping_local_frame_context",
        "context_frames": int(context_frames),
        "contract_version": RADAR_CONTRACT_VERSION,
        "encoder": RADAR_ENCODER,
        "fields": ["x", "y", "z", "v", "snr", "noise", "point_count", "frame_count"],
        "feature_dimension": RADAR_FEATURE_DIMENSION,
        "missing_window": "all_zero_with_explicit_mask",
        "packed_dimension": RADAR_PACKED_DIMENSION,
        "quality": "bounded_point_and_frame_coverage_without_snr_noise_ratio",
        "quality_index": RADAR_QUALITY_INDEX,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


class Wave2BodyRadarEncoder:
    """Frozen adapter for the official Wave2Body Point-MAE mmWave tokenizer."""

    def __init__(
        self,
        source_root: Path,
        checkpoint_path: Path,
        *,
        device: str = "cuda",
        intensity_scale: float = 1.0,
        velocity_scale: float = 1.0,
        max_points: int = 1024,
    ) -> None:
        import torch

        self.source_root = source_root.expanduser().resolve()
        self.checkpoint_path = checkpoint_path.expanduser().resolve()
        if not (self.source_root / "wave2body" / "models" / "mmwave_tokenizer").is_dir():
            raise FileNotFoundError(f"Wave2Body source tree not found: {self.source_root}")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Wave2Body checkpoint not found: {self.checkpoint_path}")
        if max_points <= 0 or not np.isfinite([intensity_scale, velocity_scale]).all():
            raise ValueError("Wave2Body scales must be finite and max_points must be positive")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("Wave2Body CUDA inference was requested but CUDA is unavailable")

        source_text = str(self.source_root)
        sys.path.insert(0, source_text)
        try:
            module = importlib.import_module("wave2body.models.mmwave_tokenizer")
        finally:
            if sys.path[0] == source_text:
                sys.path.pop(0)
        module_path = Path(module.__file__).resolve()
        if self.source_root not in module_path.parents:
            raise ImportError(
                "A different wave2body package is already imported; start a fresh process "
                f"for {self.source_root}"
            )

        checkpoint: dict[str, Any] = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=True
        )
        config = checkpoint.get("config", {}).get("mmwave_tokenizer")
        state_dict = checkpoint.get("mmwave_tokenizer_state_dict")
        if not isinstance(state_dict, dict):
            state_dict = checkpoint.get("model_state_dict")
        if not isinstance(config, dict) or not isinstance(state_dict, dict):
            raise ValueError("Wave2Body checkpoint must contain tokenizer config and weights")
        self.model = module.create_mmwave_tokenizer(config)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.requires_grad_(False).eval().to(device)
        self.device = torch.device(device)
        self.input_channels = int(config.get("input_channels", 4))
        self.latent_dimension = int(config.get("latent_dim", -1))
        if self.input_channels not in (4, 5) or self.latent_dimension != WAVE2BODY_TOKEN_DIMENSION:
            raise ValueError("Radar fusion supports Wave2Body 4/5-channel, 128-D tokenizers")
        self.intensity_scale = float(intensity_scale)
        self.velocity_scale = float(velocity_scale)
        self.max_points = int(max_points)
        self.checkpoint_sha256 = _file_sha256(self.checkpoint_path)
        self.source_sha256 = _file_sha256(module_path.parent / "models.py")

    @property
    def contract(self) -> str:
        payload = {
            "alignment": "uniform_clip_targets_with_overlapping_local_frame_context",
            "checkpoint_sha256": self.checkpoint_sha256,
            "context_frames": RADAR_CONTEXT_FRAMES,
            "contract_version": RADAR_CONTRACT_VERSION,
            "encoder": WAVE2BODY_RADAR_ENCODER,
            "feature_dimension": RADAR_FEATURE_DIMENSION,
            "input_channels": self.input_channels,
            "input_mapping": "xyz,snr" if self.input_channels == 4 else "xyz,snr,velocity",
            "intensity_scale": self.intensity_scale,
            "max_points": self.max_points,
            "missing_window": "all_zero_with_explicit_mask",
            "packed_dimension": WAVE2BODY_PACKED_DIMENSION,
            "pooling": "support_weighted_mean_of_valid_96x128_patch_tokens",
            "quality_index": WAVE2BODY_QUALITY_INDEX,
            "sidecar": RADAR_ENCODER,
            "source_models_sha256": self.source_sha256,
            "velocity_scale": self.velocity_scale,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def encode_windows(self, windows: list[pd.DataFrame]) -> np.ndarray:
        """Return one support-weighted 128-D token for every non-empty window."""
        import torch

        if not windows:
            return np.zeros((0, WAVE2BODY_TOKEN_DIMENSION), dtype=np.float32)
        point_rows: list[np.ndarray] = []
        for frame in windows:
            ordered = frame.sort_values("snr", ascending=False).iloc[: self.max_points]
            xyz = ordered[["x", "y", "z"]].to_numpy(dtype=np.float32)
            intensity = ordered["snr"].to_numpy(dtype=np.float32)[:, None] * self.intensity_scale
            channels = [xyz, intensity]
            if self.input_channels == 5:
                channels.append(
                    ordered["v"].to_numpy(dtype=np.float32)[:, None] * self.velocity_scale
                )
            point_rows.append(np.concatenate(channels, axis=1))
        max_points = max(len(points) for points in point_rows)
        padded = np.zeros((len(point_rows), max_points, self.input_channels), dtype=np.float32)
        for index, points in enumerate(point_rows):
            padded[index, : len(points)] = points
        with torch.inference_mode():
            outputs = self.model.encode_tokens(torch.from_numpy(padded).to(self.device))
            tokens = outputs["token_embeddings"]
            valid = outputs["valid_mask"].to(dtype=tokens.dtype)
            support = outputs["support_counts"].to(dtype=tokens.dtype) * valid
            pooled = (tokens * support[..., None]).sum(dim=1) / support.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
        return pooled.detach().cpu().float().numpy()


def _bounded(values: np.ndarray, scale: float) -> np.ndarray:
    return np.tanh(np.asarray(values, dtype=np.float64) / scale).astype(np.float32)


def _quantiles(values: np.ndarray, probabilities: tuple[float, ...]) -> np.ndarray:
    return np.quantile(values, probabilities).astype(np.float32)


def _window_descriptor(
    points: pd.DataFrame,
    normalized_times: np.ndarray,
    *,
    target: float,
    half_width: float,
    context_frames: int,
) -> np.ndarray:
    xyz = points[["x", "y", "z"]].to_numpy(dtype=np.float32)
    velocity = points["v"].to_numpy(dtype=np.float32)
    snr = points["snr"].to_numpy(dtype=np.float32)
    noise = points["noise"].to_numpy(dtype=np.float32)
    radius = np.linalg.norm(xyz, axis=1)
    frame_count = np.unique(normalized_times).size
    point_count = len(points)
    time_span = float(np.ptp(normalized_times)) if frame_count > 1 else 0.0
    coverage = min(1.0, time_span / max(2.0 * half_width, 1e-6))
    target_offset = np.clip(
        (float(np.mean(normalized_times)) - target) / max(half_width, 1e-6), -1.0, 1.0
    )
    point_coverage = min(1.0, np.log1p(point_count) / np.log1p(128.0))
    frame_coverage = min(1.0, frame_count / max(context_frames, 1))
    quality = float(np.sqrt(point_coverage * frame_coverage))

    xyz_q10 = np.quantile(xyz, 0.10, axis=0)
    xyz_q90 = np.quantile(xyz, 0.90, axis=0)
    covariance = np.cov(xyz, rowvar=False) if point_count > 1 else np.zeros((3, 3))
    velocity_radius_covariance = float(np.cov(velocity, radius)[0, 1]) if point_count > 1 else 0.0
    descriptor = np.concatenate(
        (
            np.asarray(
                [
                    point_coverage,
                    frame_coverage,
                    coverage,
                    target_offset,
                    quality,
                ],
                dtype=np.float32,
            ),
            _bounded(np.median(xyz, axis=0), 3.0),
            _bounded(np.std(xyz, axis=0), 2.0),
            _bounded(xyz_q10, 3.0),
            _bounded(xyz_q90, 3.0),
            _bounded(_quantiles(radius, (0.10, 0.25, 0.50, 0.75, 0.90)), 5.0),
            np.asarray(
                [
                    *_bounded(
                        np.asarray(
                            [
                                np.mean(velocity),
                                np.std(velocity),
                                *_quantiles(velocity, (0.10, 0.50, 0.90)),
                                np.mean(np.abs(velocity)),
                            ]
                        ),
                        5.0,
                    ),
                    np.mean(np.abs(velocity) > 0.05),
                    np.mean(velocity > 0.0),
                ],
                dtype=np.float32,
            ),
            _bounded(
                np.asarray(
                    [
                        *_quantiles(snr, (0.10,)),
                        np.mean(snr),
                        *_quantiles(snr, (0.50, 0.90)),
                        np.std(snr),
                    ]
                ),
                512.0,
            ),
            _bounded(
                np.asarray(
                    [
                        *_quantiles(noise, (0.10,)),
                        np.mean(noise),
                        *_quantiles(noise, (0.50, 0.90)),
                        np.std(noise),
                    ]
                ),
                1024.0,
            ),
            np.asarray(
                [
                    min(1.0, points["DetObj#"].nunique() / 64.0),
                    min(1.0, point_count / max(frame_count, 1) / 16.0),
                    *_bounded(np.asarray([np.std(radius)]), 3.0),
                    *_bounded(
                        np.asarray(
                            [
                                covariance[0, 1],
                                covariance[0, 2],
                                covariance[1, 2],
                                velocity_radius_covariance,
                            ]
                        ),
                        2.0,
                    ),
                    np.mean(xyz[:, 2] >= 0.0),
                ],
                dtype=np.float32,
            ),
        )
    )
    if descriptor.shape != (RADAR_PACKED_DIMENSION,):
        raise AssertionError(f"Radar descriptor has unexpected shape {descriptor.shape}")
    return np.nan_to_num(descriptor, nan=0.0, posinf=1.0, neginf=-1.0)


def _load_radar_sequence(unit_path: Path) -> tuple[pd.DataFrame, np.ndarray] | None:
    csv_path = unit_path / "Radar" / "Radar.csv"
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return None
    try:
        rows = pd.read_csv(csv_path, encoding="utf-8-sig")
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    if rows.empty or not set(RADAR_COLUMNS).issubset(rows.columns):
        return None

    numeric = ["frame", "DetObj#", "x", "y", "z", "v", "snr", "noise"]
    rows[numeric] = rows[numeric].apply(pd.to_numeric, errors="coerce")
    rows = rows.dropna(subset=["x", "y", "z", "v", "snr", "noise"]).copy()
    if rows.empty:
        return None

    timestamps = pd.to_datetime(rows["timestamp"], errors="coerce")
    if timestamps.notna().all() and timestamps.nunique() > 1:
        times = timestamps.astype("int64").to_numpy(dtype=np.float64) / 1e9
    else:
        times = rows["frame"].to_numpy(dtype=np.float64)
    finite_time = np.isfinite(times)
    rows = rows.loc[finite_time].reset_index(drop=True)
    times = times[finite_time]
    if rows.empty:
        return None

    start, end = float(np.min(times)), float(np.max(times))
    if end > start:
        normalized_times = (times - start) / (end - start)
    else:
        normalized_times = np.full(times.shape, 0.5, dtype=np.float64)
    return rows, normalized_times


def _radar_window_inputs(
    rows: pd.DataFrame,
    normalized_times: np.ndarray,
    *,
    windows: int,
    context_frames: int,
) -> tuple[list[pd.DataFrame], list[np.ndarray], np.ndarray, float]:
    unique_times = np.unique(normalized_times)
    steps = np.diff(unique_times)
    median_step = float(np.median(steps[steps > 0])) if np.any(steps > 0) else 0.0
    sampling_floor = 0.5 / max(windows - 1, 1)
    half_width = max(sampling_floor, 0.5 * max(context_frames - 1, 0) * median_step)
    targets = np.linspace(0.0, 1.0, windows)
    point_windows: list[pd.DataFrame] = []
    time_windows: list[np.ndarray] = []
    for target in targets:
        selected = np.abs(normalized_times - target) <= half_width + 1e-12
        point_windows.append(rows.loc[selected])
        time_windows.append(normalized_times[selected])
    return point_windows, time_windows, targets, half_width


def encode_radar(
    unit_path: Path,
    windows: int,
    *,
    context_frames: int = RADAR_CONTEXT_FRAMES,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Encode point detections into overlapping temporal descriptors and a validity mask.

    The representation is intentionally versioned and checkpoint-free. It provides a
    deterministic radar pilot with the same [T, 512] archive interface as Wave2Body.
    SNR and noise remain separate because their recorded units do not justify a ratio.
    """
    if windows <= 0 or context_frames <= 0:
        raise ValueError("Radar windows and context size must be positive")
    output = np.zeros((windows, RADAR_FEATURE_DIMENSION), dtype=np.float32)
    window_mask = np.zeros(windows, dtype=bool)
    sequence = _load_radar_sequence(unit_path)
    if sequence is None:
        return output, window_mask, False
    rows, normalized_times = sequence
    point_windows, time_windows, targets, half_width = _radar_window_inputs(
        rows,
        normalized_times,
        windows=windows,
        context_frames=context_frames,
    )

    for index, (points, times, target) in enumerate(
        zip(point_windows, time_windows, targets, strict=True)
    ):
        if points.empty:
            continue
        descriptor = _window_descriptor(
            points,
            times,
            target=float(target),
            half_width=half_width,
            context_frames=context_frames,
        )
        output[index, :RADAR_PACKED_DIMENSION] = descriptor
        window_mask[index] = descriptor[RADAR_QUALITY_INDEX] > 0

    return output, window_mask, bool(window_mask.any())


def encode_wave2body_radar(
    unit_path: Path,
    windows: int,
    encoder: Wave2BodyRadarEncoder,
    *,
    context_frames: int = RADAR_CONTEXT_FRAMES,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Encode radar windows with frozen Wave2Body tokens plus the quality sidecar."""
    if windows <= 0 or context_frames <= 0:
        raise ValueError("Radar windows and context size must be positive")
    output = np.zeros((windows, RADAR_FEATURE_DIMENSION), dtype=np.float32)
    window_mask = np.zeros(windows, dtype=bool)
    sequence = _load_radar_sequence(unit_path)
    if sequence is None:
        return output, window_mask, False
    rows, normalized_times = sequence
    point_windows, time_windows, targets, half_width = _radar_window_inputs(
        rows,
        normalized_times,
        windows=windows,
        context_frames=context_frames,
    )
    valid_indices = [index for index, points in enumerate(point_windows) if not points.empty]
    if not valid_indices:
        return output, window_mask, False
    token_rows = encoder.encode_windows([point_windows[index] for index in valid_indices])
    for token_row, index in zip(token_rows, valid_indices, strict=True):
        descriptor = _window_descriptor(
            point_windows[index],
            time_windows[index],
            target=float(targets[index]),
            half_width=half_width,
            context_frames=context_frames,
        )
        output[index, :WAVE2BODY_TOKEN_DIMENSION] = token_row
        output[
            index,
            WAVE2BODY_TOKEN_DIMENSION:WAVE2BODY_PACKED_DIMENSION,
        ] = descriptor
        window_mask[index] = descriptor[RADAR_QUALITY_INDEX] > 0
    return output, window_mask, bool(window_mask.any())
