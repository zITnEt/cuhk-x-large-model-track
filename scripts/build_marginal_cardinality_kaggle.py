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

WORK = Path('/kaggle/working/cuhkx-joint-cardinality-marginal03')
OUTPUT = Path('/kaggle/working/joint_cardinality_marginal03_cv_5fold_200e')
PREVIOUS = Path('/kaggle/input/cuhk-x-joint-cardinality-marginal03-5fold/joint_cardinality_marginal03_cv_5fold_150e')

import os, subprocess
print("DUMPING KAGGLE INPUT DIRECTORY:")
print(subprocess.check_output(["find", "/kaggle/input"], text=True))
print("DUMP COMPLETE")

features_matches = list(Path('/kaggle/input').rglob('stage2_train_hierarchical_aux12_v2.npz'))
assert features_matches, "Could not find stage2_train_hierarchical_aux12_v2.npz in /kaggle/input"
FEATURES = features_matches[0]

archive_matches = list(Path('/kaggle/input').rglob('cuhkx_project/pyproject.toml'))
assert archive_matches, "Could not find cuhkx_project inside /kaggle/input"
ARCHIVE = archive_matches[0].parent

WORK.mkdir(parents=True, exist_ok=True)
shutil.copytree(ARCHIVE, WORK, dirs_exist_ok=True)

cv_script = WORK / 'scripts/train_marginal_cardinality_cv.py'
content = cv_script.read_text(encoding="utf-8")
content = content.replace('EPOCHS = 150', 'EPOCHS = 200')
content = content.replace('weights_only=True', 'weights_only=False')
cv_script.write_text(content, encoding="utf-8")

if PREVIOUS.is_dir():
    print(f"Resuming from previous output: {PREVIOUS}")
    shutil.copytree(PREVIOUS, OUTPUT, dirs_exist_ok=True)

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
                    "Lambda 0.3, 200 epochs per fold, no hyperparameter search.\n",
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
