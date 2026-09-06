"""Add twelve named auxiliary fields while preserving cached frozen inertial embeddings."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .data import discover_dataset
from .limu_features import (
    AUX_DIM,
    DEVICE_DIM,
    EMBED_DIM,
    IMU_ENCODER,
    PACKED_DIM,
    QUALITY_START,
    feature_contract,
    prepare_windows,
)
from .limu_full_imu import read_full_imu_rows
from .sensors import sensor_unit_path


def upgrade_archive(source: Path, output: Path, data_dir: Path | None = None) -> Path:
    if source.resolve() == output.resolve():
        raise ValueError("Choose a new archive; preserve the original features")
    if output.exists():
        raise FileExistsError(output)
    dataset = discover_dataset(data_dir)
    contract = feature_contract()
    with np.load(source, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    old_contract = json.loads(str(arrays["imu_contract"].item()))
    if str(arrays["imu_encoder"].item()) != "original_limu_bert_uci_magnetic_v1":
        raise ValueError("Expected the original magnetic-only source cache")
    if (
        old_contract.get("layout")
        != "5x75_limu72_magnetic3_then_5x2_coverage_gap_then_zero_padding"
    ):
        raise ValueError("Unexpected source IMU layout")
    if old_contract["checkpoint_sha256"] != contract["checkpoint_sha256"]:
        raise ValueError("Frozen LIMU-BERT checkpoints differ")
    assert arrays["video"].shape[1:] == (6, 64, 512)
    assert arrays["vjepa_video"].shape[1:3] == (4, 32)
    contract["inertial_cache_policy"] = "preserve_source_limu72_and_coverage_gap_exactly"
    contract["source_imu_contract"] = old_contract
    contract["aux_upgrade_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    split = str(arrays["split"].item())
    recordings = defaultdict(list)
    for i, path in enumerate(arrays["paths"]):
        recordings[str(path)].append(i)
    units = output.parent / (output.stem + "_aux_units")
    units.mkdir(parents=True, exist_ok=True)
    observed = np.zeros(AUX_DIM, dtype=np.int64)
    for path, indices in tqdm(recordings.items(), desc="Twelve-field IMU recordings"):
        unit = sensor_unit_path(dataset.root / "sensors/LMT_(IMU,Radar,Skeleton)", path, split)
        stamp = [
            (p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted((unit / "IMU").glob("*.csv"))
        ]
        key = hashlib.sha256(
            json.dumps([contract, path, stamp], sort_keys=True).encode()
        ).hexdigest()
        cache = units / (key + ".npy")
        if cache.exists():
            auxiliary = np.load(cache, allow_pickle=False)
        else:
            auxiliary = np.zeros((64, 5, 24), dtype=np.float32)
            for target, device, sequence, pool, _ in prepare_windows(read_full_imu_rows(unit), 64):
                valid = sequence[pool, 18:30]
                values = sequence[pool, 6:18].sum(0) / np.maximum(valid.sum(0), 1)
                values[6:10] /= max(float(np.linalg.norm(values[6:10])), 1e-6)
                auxiliary[target, device, :12] = values
                auxiliary[target, device, 12:] = valid.mean(0)
            np.save(cache, auxiliary, allow_pickle=False)
        observed += (auxiliary[..., 12:] > 0).sum((0, 1))
        for i in indices:
            original = arrays["video"][i, 4].copy()
            packed = np.zeros((64, 512), dtype=original.dtype)
            devices = packed[:, :QUALITY_START].reshape(64, 5, DEVICE_DIM)
            devices[..., :EMBED_DIM] = original[:, :375].reshape(64, 5, 75)[..., :72]
            devices[..., EMBED_DIM:] = auxiliary
            packed[:, QUALITY_START:PACKED_DIM] = original[:, 375:385]
            arrays["video"][i, 4] = packed
    arrays["imu_encoder"] = np.asarray(IMU_ENCODER)
    arrays["imu_contract"] = np.asarray(json.dumps(contract, sort_keys=True))
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "source": str(source),
                "contract": contract,
                "recordings": len(recordings),
                "valid_device_bins_per_aux_field": dict(
                    zip(contract["aux_channels"], observed.tolist())
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(upgrade_archive(args.source, args.output))
