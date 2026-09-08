"""Execution-only adapters for the immutable holdout model and training code.

Raw float32 arrays and GPU-normalized arrays are disk-backed. Only selected batches
are materialized on CUDA; no full-dataset or full-category GPU copies are made.
"""

from __future__ import annotations

import functools
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

LARGE_FIELDS = {"video", "vjepa_video", "text", "multi_text", "sequence_text"}


class MappedArray(np.memmap):
    def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
        # These private cache files also support FeatureSet's V-JEPA row propagation.
        if np.dtype(dtype) == self.dtype:
            return self
        return super().astype(dtype, order=order, casting=casting, subok=subok, copy=copy)


def raw_array(archive, name, destination):
    if not destination.exists():
        with archive.open(name + ".npy") as stream:
            version = np.lib.format.read_magic(stream)
            shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
            if fortran or dtype.hasobject:
                raise ValueError("Streaming requires C-order numeric features")
            required = int(np.prod(shape)) * 4
            if shutil.disk_usage(destination.parent).free < required + 2 * 1024**3:
                raise OSError("Insufficient disk space for the streaming feature cache")
            temporary = destination.with_suffix(".tmp.npy")
            target = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
            per_row = int(np.prod(shape[1:]))
            for start in range(0, shape[0], 16):
                rows = min(16, shape[0] - start)
                buffer = stream.read(rows * per_row * dtype.itemsize)
                if len(buffer) != rows * per_row * dtype.itemsize:
                    raise ValueError("Truncated feature archive")
                target[start : start + rows] = np.frombuffer(buffer, dtype=dtype).reshape(
                    (rows, *shape[1:])
                )
                if start % 256 == 0:
                    target.flush()
            target.flush()
            del target
            temporary.replace(destination)
    return np.load(destination, mmap_mode="r+", allow_pickle=False).view(MappedArray)


class FeatureBank:
    def __init__(self, array, device, indices=None, *, normalizer=None, imu_encoder="handcrafted"):
        self.array = array
        self.device = torch.device(device)
        self.indices = np.arange(array.shape[0]) if indices is None else indices
        self.shape = (len(self.indices), *array.shape[1:])
        self.normalizer = normalizer
        self.imu_encoder = imu_encoder

    def __getitem__(self, index):
        if isinstance(index, torch.Tensor):
            index = index.detach().cpu().numpy()
        selected = self.indices[index]
        if np.ndim(selected) != 1:
            raise ValueError("FeatureBank expects a batch index, not a scalar")
        return FeatureBank(
            self.array,
            self.device,
            selected,
            normalizer=self.normalizer,
            imu_encoder=self.imu_encoder,
        )

    def materialize(self):
        # Advanced indexing copies only this batch, never the whole category.
        batch = np.asarray(self.array[self.indices])
        if self.normalizer is not None:
            return self.normalizer(batch, device=self.device, imu_encoder=self.imu_encoder)
        return torch.from_numpy(batch).to(self.device)


def normalized_bank(values, device, imu_encoder, original, cache):
    identity = f"{Path(values.filename).name}:{tuple(values.shape)}:{imu_encoder}:gpu-normalize-v1"
    key = hashlib.sha256(identity.encode()).hexdigest()[:24]
    destination = cache / f"normalized-{key}.npy"
    if not destination.exists():
        required = int(np.prod(values.shape)) * 4
        if shutil.disk_usage(cache).free < required + 2 * 1024**3:
            print("Normalizing selected batches on demand; no second disk cache is created.", flush=True)
            return FeatureBank(values, device, normalizer=original, imu_encoder=imu_encoder)
        temporary = destination.with_suffix(".tmp.npy")
        target = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.float32, shape=values.shape
        )
        for start in range(0, len(values), 16):
            # Same CUDA normalization as the frozen worker, including packed IMU handling.
            batch = np.array(values[start : start + 16], copy=True)
            tensor = original(batch, device=device, imu_encoder=imu_encoder)
            target[start : start + len(batch)] = tensor.cpu().numpy()
            del tensor
            if start % 256 == 0:
                target.flush()
        target.flush()
        del target
        temporary.replace(destination)
    return FeatureBank(np.load(destination, mmap_mode="r", allow_pickle=False), device)


def materialized_call(method):
    @functools.wraps(method)
    def call(*args, **kwargs):
        def convert(value):
            return value.materialize() if isinstance(value, FeatureBank) else value

        return method(*(convert(x) for x in args), **{k: convert(v) for k, v in kwargs.items()})

    return call


def install_streaming(root, manifest):
    from cuhkx import stage2_head as stage

    cache = root / "streaming_cache" / manifest["features_sha256"]
    cache.mkdir(parents=True, exist_ok=True)
    original_load = stage.FeatureSet.load
    numpy_load = np.load
    original_normalize = stage._normalized_feature_tensor

    def load(cls, path):
        print(
            "Loading disk-backed feature arrays; full-dataset RAM/GPU copies disabled.", flush=True
        )
        with zipfile.ZipFile(path) as archive, numpy_load(path, allow_pickle=False) as metadata:
            mapped = {}

            class Archive:
                def __enter__(self):
                    return self

                def __exit__(self, *unused):
                    return False

                def __contains__(self, key):
                    return key in metadata

                def __getitem__(self, key):
                    if key not in LARGE_FIELDS:
                        return metadata[key]
                    if key not in mapped:
                        print(f"Mapping feature array: {key}", flush=True)
                        # raw_array uses np.load for the generated .npy; dispatch preserves it.
                        mapped[key] = raw_array(archive, key, cache / f"raw-{key}.npy")
                    return mapped[key]

            def dispatch(candidate, *args, **kwargs):
                if Path(candidate).resolve() == Path(path).resolve():
                    return Archive()
                return numpy_load(candidate, *args, **kwargs)

            with patch.object(stage.np, "load", dispatch):
                result = original_load(path)
        return result

    def normalize(values, *, device, imu_encoder="handcrafted"):
        if isinstance(values, np.memmap):
            return normalized_bank(values, device, imu_encoder, original_normalize, cache)
        return original_normalize(values, device=device, imu_encoder=imu_encoder)

    stage.FeatureSet.load = classmethod(load)
    stage._normalized_feature_tensor = normalize
    for name in ("forward_classification", "forward_multi", "forward_sequence"):
        method = getattr(stage.SharedCategoryMISTHead, name)
        setattr(stage.SharedCategoryMISTHead, name, materialized_call(method))
    (root / "execution_adapter.json").write_text(
        json.dumps(
            {
                "mode": "disk_backed_batch_streaming",
                "batch_size_unchanged": True,
                "precision": "float32",
                "normalization": "original CUDA normalization in batches",
                "autograd_cpu_offload": False,
                "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "features_sha256": manifest["features_sha256"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
