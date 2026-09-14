"""Create the controlled 5-fold/300-epoch Trial-8 manifest for this branch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cuhkx.hierarchical_cv_search import source_hashes  # noqa: E402
from cuhkx.limu_search import atomic_json, sha256_file  # noqa: E402
from cuhkx.stage2_head import FeatureSet  # noqa: E402


def prepare(parent_manifest: Path, features_path: Path, output: Path) -> Path:
    if output.exists():
        raise FileExistsError(output)
    parent = json.loads(parent_manifest.read_text(encoding="utf-8"))
    if len(parent.get("folds", ())) != 5:
        raise ValueError("The controlled parent manifest must contain exactly five folds")
    trials = parent.get("trials", ())
    if len(trials) != 1 or int(trials[0].get("id", -1)) != 8:
        raise ValueError("The controlled parent manifest must contain only Trial 8")
    features = FeatureSet.load(features_path)
    if features.iv2_video_16 is None or features.iv2_video_8 is None:
        raise ValueError("The experiment cache is missing multi-resolution IV2 features")
    if features.text_prompt_version != "caption_ensemble_v2":
        raise ValueError("The experiment cache is missing the new query embeddings")
    if features.multi_query_prompt_version != "caption_ensemble_v2":
        raise ValueError("The experiment cache is missing caption-v2 Multi Combination queries")
    fold_ids = [qa_id for fold in parent["folds"] for qa_id in fold["qa_ids"]]
    if len(fold_ids) != len(features.qa_ids) or set(fold_ids) != set(features.qa_ids.astype(str)):
        raise ValueError("Parent folds do not partition the new feature cache exactly once")
    manifest = {
        **parent,
        "experiment": "multi_resolution_64_16_8_combination_probability_fusion",
        "epochs": 300,
        "batch_size": 16,
        "features_sha256": sha256_file(features_path),
        "source_sha256": source_hashes(),
        "controlled_parent_manifest_sha256": sha256_file(parent_manifest),
        "feature_contract": {
            "iv2_resolutions": [64, 16, 8],
            "frames_per_window": 4,
            "query_prompt_version": features.text_prompt_version,
            "multi_query_prompt_version": features.multi_query_prompt_version,
            "iv2_resolution_contract": json.loads(features.iv2_resolution_contract),
        },
        "selection_note": (
            "Controlled child experiment: identical Trial-8 hyperparameters and five folds; "
            "only multi-resolution IV2 fusion and caption-v2 query embeddings change."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, manifest)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.parent_manifest, args.features, args.output), flush=True)


if __name__ == "__main__":
    main()
