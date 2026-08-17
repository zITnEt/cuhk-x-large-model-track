from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DatasetPaths:
    root: Path
    train_csv: Path
    test_csv: Path
    sample_submission_csv: Path
    media_root: Path


def get_data_root(explicit: str | Path | None = None) -> Path:
    """Resolve the configured data root without scanning the video tree."""
    load_dotenv(PROJECT_ROOT / ".env")
    value = explicit or os.getenv("CUHKX_DATA_DIR") or PROJECT_ROOT / "data"
    return Path(value).expanduser().resolve()


def _first_existing(root: Path, relative_candidates: tuple[str, ...]) -> Path:
    for relative in relative_candidates:
        candidate = root / relative
        if candidate.is_file():
            return candidate
    rendered = "\n  - ".join(str(root / item) for item in relative_candidates)
    raise FileNotFoundError(f"Dataset file not found. Checked:\n  - {rendered}")


def discover_dataset(explicit_root: str | Path | None = None) -> DatasetPaths:
    root = get_data_root(explicit_root)
    train_csv = _first_existing(
        root,
        (
            "raw/Training/training_qa.csv",
            "Training/training_qa.csv",
            "Large-Model-Track/Training/training_qa.csv",
            "source/google-drive/Large-Model-Track/Training/training_qa.csv",
            "source/huggingface/Large-Model-Track/Training/training_qa.csv",
        ),
    )
    test_csv = _first_existing(
        root,
        (
            "raw/Testing/test_qa.csv",
            "Testing/test_qa.csv",
            "Large-Model-Track/Testing/test_qa.csv",
            "source/google-drive/Large-Model-Track/Testing/test_qa.csv",
            "source/huggingface/Large-Model-Track/Testing/test_qa.csv",
        ),
    )
    sample_csv = _first_existing(
        root,
        (
            "raw/Testing/sample_submission.csv",
            "Testing/sample_submission.csv",
            "Large-Model-Track/Testing/sample_submission.csv",
            "source/google-drive/Large-Model-Track/Testing/sample_submission.csv",
            "source/huggingface/Large-Model-Track/Testing/sample_submission.csv",
        ),
    )
    return DatasetPaths(root, train_csv, test_csv, sample_csv, root / "media")


def read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def load_tables(paths: DatasetPaths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = read_csv(paths.train_csv)
    test = read_csv(paths.test_csv)
    sample = read_csv(paths.sample_submission_csv)
    required = {"qa_id", "source", "path", "category", "question", "A", "B", "C", "D"}
    for label, frame in (("training", train), ("test", test)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} CSV is missing columns: {sorted(missing)}")
    if "answer" not in train.columns:
        raise ValueError("training CSV is missing the answer column")
    return train, test, sample


def available_letters(row: pd.Series) -> tuple[str, ...]:
    return tuple(letter for letter in "ABCD" if str(row.get(letter, "")).strip())


def resolve_video_files(paths: DatasetPaths, media_path: str) -> list[Path]:
    """Return all available modality videos for a CSV path value."""
    relative = Path(str(media_path).replace("\\", "/"))
    target = paths.media_root / relative

    if target.is_file():
        clip_dir = target.parent.parent
    elif target.is_dir():
        clip_dir = target
    else:
        return []

    videos = sorted(clip_dir.glob("*/*.mp4"))
    if target.is_file() and target not in videos:
        videos.insert(0, target)
    return videos

