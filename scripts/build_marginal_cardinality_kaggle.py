"""Build the private Kaggle notebook for fixed Trial-36 five-fold training."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "kaggle_marginal_cardinality"
DATASET = "zafarnematov/cuhkx-joint-cardinality-marginal03-assets"
KERNEL = "zafarnematov/cuhk-x-joint-cardinality-marginal03-5fold"

SOURCE = """from pathlib import Path
import subprocess, sys, shutil

ASSETS = Path('/kaggle/input/cuhkx-joint-cardinality-marginal03-assets')
WORK = Path('/kaggle/working/cuhkx-joint-cardinality-marginal03')
ARCHIVE = ASSETS / 'cuhkx_project'
FEATURES = ASSETS / 'stage2_train_hierarchical_aux12_v2.npz'
OUTPUT = Path('/kaggle/working/joint_cardinality_marginal03_cv_5fold_150e')

import subprocess
print("DUMPING KAGGLE INPUT DIRECTORY:")
print(subprocess.check_output(["find", "/kaggle/input"], text=True))
print("DUMP COMPLETE")

assert FEATURES.is_file(), f'Missing features: {FEATURES}'
assert ARCHIVE.is_dir(), f'Missing private Kaggle code asset directory: {ARCHIVE}'

WORK.mkdir(parents=True, exist_ok=True)
shutil.copytree(ARCHIVE, WORK, dirs_exist_ok=True)

command = [
    sys.executable, '-u', str(WORK / 'scripts/train_marginal_cardinality_kaggle.py'),
    '--features', str(FEATURES), '--output', str(OUTPUT),
]
subprocess.run(command, cwd=WORK, check=True)
print((OUTPUT / 'result.json').read_text())
"""


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("Commit the Kaggle implementation before building")
    KAGGLE.mkdir(exist_ok=True)
    notebook = {
        "cells": [
            {
                "cell_type": "markdown", "metadata": {},
                "source": [
                    "# Joint marginal cardinality: fixed Trial 36, five-fold CV\n",
                    "Lambda 0.3, 150 epochs per fold, no hyperparameter search.\n",
                    f"Implementation commit: `{commit}`.\n",
                ],
            },
            {
                "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                "source": [line + "\n" for line in SOURCE.splitlines()],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    (KAGGLE / "marginal-cardinality-5fold.ipynb").write_text(json.dumps(notebook, indent=1))
    metadata = {
        "id": KERNEL, "title": "CUHK-X Joint Cardinality Marginal03 5Fold",
        "code_file": "marginal-cardinality-5fold.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
        "enable_internet": "false", "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [DATASET], "competition_sources": [],
        "kernel_sources": [], "model_sources": [],
    }
    (KAGGLE / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
