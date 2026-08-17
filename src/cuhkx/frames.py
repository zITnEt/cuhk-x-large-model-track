from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .data import DatasetPaths, resolve_video_files


def sample_video(video: Path, output_dir: Path, count: int = 8) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video}")

    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        capture.release()
        raise RuntimeError(f"Video contains no readable frames: {video}")

    indices = np.linspace(0, total - 1, num=min(count, total), dtype=int)
    outputs: list[Path] = []
    try:
        for output_index, frame_index in enumerate(indices):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok:
                continue
            destination = output_dir / f"{output_index:02d}_frame_{frame_index:05d}.jpg"
            if not cv2.imwrite(str(destination), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise RuntimeError(f"Could not write frame: {destination}")
            outputs.append(destination)
    finally:
        capture.release()
    return outputs


def extract_question_frames(
    qa_id: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    paths: DatasetPaths,
    output_root: Path,
    count: int = 8,
) -> list[Path]:
    matches = pd.concat([train, test], ignore_index=True)
    matches = matches.loc[matches["qa_id"] == qa_id]
    if matches.empty:
        raise KeyError(f"Unknown qa_id: {qa_id}")

    media_path = str(matches.iloc[0]["path"])
    videos = resolve_video_files(paths, media_path)
    if not videos:
        raise FileNotFoundError(f"No extracted modality videos found for {qa_id}: {media_path}")

    outputs: list[Path] = []
    for video in videos:
        modality = video.parent.name
        outputs.extend(sample_video(video, output_root / qa_id / modality, count=count))
    return outputs

