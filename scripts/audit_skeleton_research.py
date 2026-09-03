"""Read-only, subject/source-stratified training skeleton audit; no raw data export."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from cuhkx.data import discover_dataset, load_tables
from cuhkx.sensors import H36M_EDGES, sensor_unit_path

STAMP = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d+)_([0-9]+)\.json$")


def quantiles(values: list | np.ndarray) -> list[float] | None:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    return np.round(np.quantile(array, [0, 0.5, 1]), 6).tolist() if array.size else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = discover_dataset()
    train, _, _ = load_tables(dataset)
    unique = train[["source", "path"]].drop_duplicates().copy()
    unique["subject"] = unique.path.str.extract(r"(user\d+)(?:/|$)", expand=False)
    if unique.subject.isna().any():
        raise ValueError("Some recording paths have no subject identifier")
    root = dataset.root / "sensors" / "LMT_(IMU,Radar,Skeleton)"
    coverage = Counter()
    records = []
    # Inventory every training recording; inspect all frames of one median-sorted
    # recording per source/subject. Never use the action-bearing path as a feature.
    for source, path in unique[["source", "path"]].itertuples(index=False, name=None):
        folder = sensor_unit_path(root, path, "train") / "Skeleton" / "predictions"
        coverage[f"{source}_recordings"] += 1
        coverage[f"{source}_with_json"] += int(next(folder.glob("*.json"), None) is not None)
    for sample, ((source, _), group) in enumerate(unique.groupby(["source", "subject"])):
        path = sorted(group.path)[len(group) // 2]
        files = sorted(
            (sensor_unit_path(root, path, "train") / "Skeleton" / "predictions").glob("*.json")
        )
        poses, scores, times, indices = [], [], [], []
        counts = Counter()
        people = Counter()
        for file in files:
            try:
                payload = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                counts["unreadable"] += 1
                continue
            if not isinstance(payload, list):
                counts["non_list"] += 1
                continue
            people[len(payload)] += 1
            if not payload:
                continue
            pose = np.asarray(payload[0].get("keypoints", []), dtype=float)
            if pose.shape != (17, 3) or not np.isfinite(pose).all():
                counts["invalid_first_pose"] += 1
                continue
            poses.append(pose)
            score = np.asarray(payload[0].get("keypoint_scores", []), dtype=float)
            if score.shape == (17,):
                scores.extend(score.tolist())
            match = STAMP.search(file.name)
            if match:
                times.append(datetime.strptime(match[1], "%Y-%m-%d_%H-%M-%S.%f").timestamp())
                indices.append(int(match[2]))
        item = {
            "sample_index": sample,
            "source": source,
            "json_files": len(files),
            "people_histogram": dict(people),
            "errors": dict(counts),
            "valid_first_poses": len(poses),
            "parsed_timestamps": len(times),
        }
        if poses:
            pose = np.stack(poses)
            bones = np.stack([pose[:, b] - pose[:, a] for a, b in H36M_EDGES], axis=1)
            lengths = np.linalg.norm(bones, axis=2)
            item.update(
                {
                    "scores_min_median_max": quantiles(scores),
                    "scores_all_one": bool(scores and np.all(np.asarray(scores) == 1)),
                    "root_xy_abs_max": float(np.abs(pose[:, 0, :2]).max()),
                    "fraction_frames_min_z_zero": float(np.isclose(pose[:, :, 2].min(1), 0).mean()),
                    "h36m_bone_length_min_median_max": quantiles(lengths),
                    "h36m_bone_cv_median": float(np.median(lengths.std(0) / lengths.mean(0))),
                    "root_z_min_median_max": quantiles(pose[:, 0, 2]),
                }
            )
        if len(times) > 1:
            dt = np.diff(times)
            item.update(
                {
                    "timestamp_delta_s_min_median_max": quantiles(dt),
                    "filename_span_s": round(times[-1] - times[0], 6),
                    "index_step_min_median_max": quantiles(np.diff(indices)),
                    "nonpositive_time_steps": int((dt <= 0).sum()),
                }
            )
        video = dataset.media_root / path / "Depth" / "Depth.mp4"
        capture = cv2.VideoCapture(str(video))
        if capture.isOpened():
            item["depth_video_fps"] = capture.get(cv2.CAP_PROP_FPS)
            item["depth_video_frames"] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        records.append(item)
    result = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "scope": "All training recordings inventoried for JSON presence; all frames read from "
        "one median-sorted recording per source/subject. Only first person analyzed. "
        "Training only; not a dataset-wide pose-quality audit. "
        "Quantiles are min/median/max.",
        "questions": len(train),
        "unique_recordings": len(unique),
        "subjects": int(unique.subject.nunique()),
        "inventory": dict(coverage),
        "sample_recordings": len(records),
        "sample_json_files": sum(r["json_files"] for r in records),
        "sample_valid_first_poses": sum(r["valid_first_poses"] for r in records),
        "question_categories": train.category.value_counts().to_dict(),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
