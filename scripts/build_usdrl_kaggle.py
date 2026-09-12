"""Build the fixed-hyperparameter USDRL Kaggle notebook."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "kaggle_usdrl"

SOURCE = """from pathlib import Path
import json, os, sys, tarfile
import numpy as np
import torch

ASSETS = Path("/kaggle/input/cuhkx-usdrl-training-assets")
WORK = Path("/kaggle/working/cuhkx-usdrl")
SOURCE_ARCHIVE = ASSETS / "cuhkx_project.tar.gz"
BASE_FEATURES = ASSETS / "stage2_train_hierarchical_aux12_v2.npz"
CHECKPOINT = ASSETS / "usdrl_encoder.pt"
FEATURES = WORK / "stage2_train_usdrl.npz"
OUTPUT = Path("/kaggle/working/usdrl_cv_5fold_200e")

for required in (SOURCE_ARCHIVE, BASE_FEATURES, CHECKPOINT, CHECKPOINT.with_suffix(".json")):
    assert required.is_file(), f"Missing Kaggle asset: {required}"
WORK.mkdir(parents=True, exist_ok=True)
with tarfile.open(SOURCE_ARCHIVE, "r:gz") as archive:
    archive.extractall(WORK, filter="data")
sys.path.insert(0, str(WORK / "src"))
os.environ["PYTHONPATH"] = str(WORK / "src")

from cuhkx.usdrl import load_encoder
from cuhkx.usdrl_features import augment_archive
from cuhkx.usdrl_train import train

model = load_encoder(CHECKPOINT, device="cuda")
assert not model.training and not any(p.requires_grad for p in model.parameters())
del model
torch.cuda.empty_cache()
if not FEATURES.exists():
    augment_archive(
        BASE_FEATURES, FEATURES,
        data_dir=Path("/kaggle/input/cuhk-x-competition-large-model-track"),
        checkpoint=CHECKPOINT, device="cuda",
    )
with np.load(FEATURES, allow_pickle=False) as cache:
    print(json.dumps({
        "questions": len(cache["qa_ids"]),
        "skeleton_encoder": str(cache["skeleton_encoder"].item()),
        "skeleton_shape": list(cache["skeleton_video"].shape),
        "hyperparameter_search": False, "folds": 5, "epochs_per_fold": 200,
    }, indent=2))
train(FEATURES, OUTPUT, session_hours=11.5)
print((OUTPUT / "status.json").read_text())
"""


def main():
    KAGGLE.mkdir(exist_ok=True)
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Frozen USDRL skeleton encoder: fixed Trial 10, 5-fold CV\n",
                    "Runs 200 epochs per subject-grouped fold with no hyperparameter search.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in SOURCE.splitlines()],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (KAGGLE / "usdrl-5fold-training.ipynb").write_text(json.dumps(notebook, indent=1))
    metadata = {
        "id": "zafarnematov/cuhkx-usdrl-5fold-training",
        "title": "CUHK-X USDRL 5-Fold Training",
        "code_file": "usdrl-5fold-training.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "false",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["zafarnematov/cuhkx-usdrl-training-assets"],
        "competition_sources": ["cuhk-x-competition-large-model-track"],
        "kernel_sources": [],
        "model_sources": [],
    }
    (KAGGLE / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
