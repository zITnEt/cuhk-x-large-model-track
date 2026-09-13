"""Kaggle entrypoint for fixed Trial-36, five-fold marginal-cardinality CV."""

# ruff: noqa: E402 -- import the extracted experiment source
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

import holdout_streaming
import train_marginal_cardinality_cv as cv

from cuhkx import stage2_head as stage
from cuhkx.hierarchical_cv_search import source_hashes
from cuhkx.limu_search import atomic_json, sha256_file

FEATURE_SHA256 = "1d0045181915c2a2caa4cd4d0fbd54ec9fdfe2524889bf88c0fd27a3247f4bbd"
IMPLEMENTATION_COMMIT = (PROJECT / "implementation_commit.txt").read_text().strip()
TRIAL_36 = {
    "classification_learning_rate": 4.338211637490459e-05,
    "multi_learning_rate": 0.00044393371515076145,
    "sequence_learning_rate": 0.00020098518404286253,
    "weight_decay": 0.0003919457055017924,
    "dropout": 0.05879083892766053,
    "modality_dropout": 0.13212106936207524,
    "sequence_pairwise_loss_weight": 0.1,
    "sequence_match_temperature": 1.0,
    "sequence_drop_percentile": 30.0,
    "sequence_drop_dtw_temperature": 0.1,
    "sequence_cluster_temperature": 0.1,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if sha256_file(args.features) != FEATURE_SHA256:
        raise ValueError("Kaggle features differ from the verified Trial-36 input")
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU is required")
    holdout_streaming.install_streaming(args.output, {"features_sha256": FEATURE_SHA256})
    features = stage.FeatureSet.load(args.features)
    if len(features.qa_ids) != 4087:
        raise ValueError("Expected all 4,087 training questions")
    masks, folds = cv.fold_records(features)
    hyperparameters = {**TRIAL_36, "multi_marginal_cardinality_weight": cv.WEIGHT}
    config = {
        "experiment": "joint-cardinality-marginal03-5fold-kaggle",
        "parent_branch": "experiment/joint-set-cardinality",
        "parent_commit": cv.PARENT_COMMIT,
        "implementation_commit": IMPLEMENTATION_COMMIT,
        "hyperparameters": hyperparameters,
        "parent_trial": {"id": 36, "worker": "laptop", "hyperparameters": TRIAL_36},
        "multi_objective": "set_nll + 0.3 * final_joint_marginal_cardinality_nll",
        "epochs_per_fold": cv.EPOCHS,
        "folds": folds,
        "batch_size": 16,
        "initialization": "fresh_seed_42_plus_zero_based_fold",
        "sequence_decoder": "ctc",
        "hyperparameter_search": False,
        "optimizer": "AdamW",
        "scheduler": None,
        "gradient_clip_max_norm": 1.0,
        "precision": "float32",
        "features_sha256": FEATURE_SHA256,
        "source_sha256": source_hashes(),
        "runner_sha256": sha256_file(Path(__file__)),
        "streaming_sha256": sha256_file(Path(holdout_streaming.__file__)),
        "selection": "best_overall_validation_exact_then_macro; final_epoch_also_saved",
        "cv_caveat": "Parent HP and epochs selected using these data; not nested CV.",
        "platform": "kaggle",
    }
    manifest = args.output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Kaggle resume provenance changed")
    atomic_json(args.output / "preflight.json", config)
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "folds": cv.FOLDS,
        "epochs_per_fold": cv.EPOCHS,
        "hyperparameter_search": False,
        "trial_36": TRIAL_36,
        "marginal_cardinality_weight": cv.WEIGHT,
    }, indent=2), flush=True)
    torch.set_num_threads(4)
    cv.train(args, features, masks, config, require_clean_git=False)


if __name__ == "__main__":
    main()
