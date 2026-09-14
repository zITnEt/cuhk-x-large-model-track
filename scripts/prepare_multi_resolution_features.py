"""Combine 64/16/8-window IV2 caches while preserving caption-v2 query embeddings."""

from __future__ import annotations

import argparse
import ast
import io
import json
import shutil
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cuhkx.limu_search import sha256_file  # noqa: E402


VISUAL_MODALITIES = ("Depth", "Depth_Color", "IR", "Thermal")
PROMPT_VERSION = "caption_ensemble_v2"


def _metadata(path: Path, *, allow_pickle: bool) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=allow_pickle) as archive:
        return {
            name: archive[name]
            for name in ("qa_ids", "paths", "categories", "answers", "modality_mask")
        }


def _array_shape(archive: zipfile.ZipFile, member: str) -> tuple[int, ...]:
    with archive.open(member) as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError(f"Invalid NPY member: {member}")
        major, minor = stream.read(2)
        if (major, minor) == (1, 0):
            header_size = struct.unpack("<H", stream.read(2))[0]
        else:
            header_size = struct.unpack("<I", stream.read(4))[0]
        header = ast.literal_eval(stream.read(header_size).decode("latin1"))
    return tuple(header["shape"])


def _write_array(destination: zipfile.ZipFile, name: str, value: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    destination.writestr(name + ".npy", buffer.getvalue())


def _copy_member(
    source: zipfile.ZipFile, destination: zipfile.ZipFile, source_name: str, target_name: str
) -> None:
    with source.open(source_name) as src, destination.open(
        target_name, "w", force_zip64=True
    ) as dst:
        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)


def prepare(source_64: Path, source_16: Path, source_8: Path, output: Path) -> Path:
    """Build a non-destructive Format-32 input cache from aligned feature archives."""
    if output.exists() or output.resolve() in {
        source_64.resolve(), source_16.resolve(), source_8.resolve()
    }:
        raise ValueError("Choose a new output archive; source caches are never overwritten")

    base = _metadata(source_64, allow_pickle=False)
    for path, allow_pickle in ((source_16, False), (source_8, True)):
        candidate = _metadata(path, allow_pickle=allow_pickle)
        for key in ("qa_ids", "paths", "categories", "answers"):
            if not np.array_equal(base[key].astype(str), candidate[key].astype(str)):
                raise ValueError(f"{path} has different {key} ordering")
        if not np.array_equal(base["modality_mask"][:, :4], candidate["modality_mask"]):
            raise ValueError(f"{path} has different visual modality availability")

    with np.load(source_64, allow_pickle=False) as archive:
        if tuple(archive["modalities"].astype(str))[:4] != VISUAL_MODALITIES:
            raise ValueError("The 64-window source has an incompatible modality order")
        if str(archive.get("text_prompt_version", np.asarray("")).item()) != PROMPT_VERSION:
            raise ValueError(
                f"The 64-window source must contain the new {PROMPT_VERSION} query embeddings"
            )
        if str(archive.get("multi_query_prompt_version", np.asarray("")).item()) != PROMPT_VERSION:
            raise ValueError(
                f"The 64-window source must contain {PROMPT_VERSION} Multi Combination queries"
            )
        if archive["video"].shape[1:] != (6, 64, 512):
            raise ValueError("Expected the base video array shaped [N,6,64,512]")

    contract = {
        "name": "iv2_evenly_spread_multi_resolution_v1",
        "backbone": "InternVideo2",
        "frames_per_window": 4,
        "window_counts": [64, 16, 8],
        "coverage": "evenly_spread_across_complete_clip",
        "source_sha256": {
            "64": sha256_file(source_64),
            "16": sha256_file(source_16),
            "8": sha256_file(source_8),
        },
        "query_prompt_version": PROMPT_VERSION,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    if temporary.exists():
        raise ValueError(f"Partial archive already exists: {temporary}")
    with (
        zipfile.ZipFile(source_64) as base_zip,
        zipfile.ZipFile(source_16) as source_16_zip,
        zipfile.ZipFile(source_8) as source_8_zip,
    ):
        rows = len(base["qa_ids"])
        if _array_shape(source_16_zip, "video.npy") != (rows, 4, 16, 512):
            raise ValueError("Expected the 16-window video array shaped [N,4,16,512]")
        if _array_shape(source_8_zip, "video.npy") != (rows, 4, 8, 512):
            raise ValueError("Expected the 8-window video array shaped [N,4,8,512]")
        with zipfile.ZipFile(
            temporary, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True
        ) as destination:
            excluded = {
                "iv2_video_16.npy", "iv2_video_8.npy", "iv2_resolution_contract.npy"
            }
            for member in base_zip.infolist():
                if member.filename not in excluded:
                    _copy_member(base_zip, destination, member.filename, member.filename)
            _copy_member(source_16_zip, destination, "video.npy", "iv2_video_16.npy")
            _copy_member(source_8_zip, destination, "video.npy", "iv2_video_8.npy")
            _write_array(
                destination,
                "iv2_resolution_contract",
                np.asarray(json.dumps(contract, sort_keys=True, separators=(",", ":"))),
            )
    temporary.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-64", type=Path, required=True)
    parser.add_argument("--source-16", type=Path, required=True)
    parser.add_argument("--source-8", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.source_64, args.source_16, args.source_8, args.output)
    print(f"Wrote {result}", flush=True)


if __name__ == "__main__":
    main()
