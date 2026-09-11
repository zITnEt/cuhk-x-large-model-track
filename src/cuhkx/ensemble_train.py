from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from cuhkx.stage2_head import (
    FeatureSet,
    _fit_shared_categories,
    subject_cross_validation_masks,
)

HP_TRIAL_29 = {
    "classification_learning_rate": 0.000376,
    "multi_learning_rate": 0.002205,
    "sequence_learning_rate": 0.000345,
    "weight_decay": 0.009359,
    "dropout": 0.0, # Default since not specified
    "modality_dropout": 0.0, # Default since not specified
    "sequence_pairwise_loss_weight": 0.1, # Default in stage2.py usually
    "sequence_match_temperature": 1.673936,
    "sequence_drop_percentile": 43.853445,
    "sequence_drop_dtw_temperature": 0.475712,
    "sequence_cluster_temperature": 0.164023
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    features = FeatureSet.load(args.features)
    
    with np.load(args.features, allow_pickle=False) as cache:
        paths = cache["paths"].astype(str)
        
    folds = subject_cross_validation_masks(paths, folds=5, seed=42)
    torch.manual_seed(42)
    
    for fold_idx, validation_mask in enumerate(folds):
        print(f"\n=== Training Fold {fold_idx + 1} / 5 ===", flush=True)
        fold_dir = args.output / f"fold_{fold_idx+1}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        
        result_path = fold_dir / "result.json"
        if result_path.exists():
            print(f"Fold {fold_idx + 1} already complete. Skipping.")
            continue
            
        def after_epoch(progress):
            record = {
                k: progress[k]
                for k in (
                    "epochs_trained",
                    "best_epoch",
                    "best_score",
                    "validation_score",
                    "validation_report",
                    "train_eval_report",
                    "training_statistics",
                    "epoch_seconds",
                    "learning_rates",
                    "cuda_peak_allocated_bytes",
                )
            }
            with (fold_dir / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            print(f"Fold {fold_idx + 1} Epoch {progress['epochs_trained']} | Best Val: {progress.get('best_score', [0])[0]:.4f}", flush=True)

        heads, report = _fit_shared_categories(
            features,
            validation_mask,
            epochs=args.epochs,
            hyperparameters=HP_TRIAL_29,
            batch_size=16,
            sequence_decoder="ctc",
            epoch_callback=after_epoch,
            training_statistics=True,
            train_on_all_data=False,
        )
        
        torch.save({"heads": heads}, fold_dir / "best_model.pt")
        with result_path.open("w") as f:
            json.dump({"fold": fold_idx + 1, "report": report}, f)
            
    print("\nTraining Complete! You now have 5 independent models to form an ensemble.")

if __name__ == "__main__":
    main()
