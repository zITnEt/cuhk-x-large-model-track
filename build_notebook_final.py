import json

notebook = {
    "cells": [{
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os, sys, subprocess, torch\n",
            "print('CUDA:', torch.cuda.is_available())\n",
            "\n",
            "# Hardcoded paths from diagnostic v18:\n",
            "features = '/kaggle/input/datasets/zafarnematov/cuhkx-vjepa-features/stage2_train_vjepa.npz'\n",
            "src = '/kaggle/input/cuhkx-limu9-training-assets/cuhkx_limu_source/project/src'\n",
            "\n",
            "assert os.path.isfile(features), f'Features not found: {features}'\n",
            "assert os.path.isdir(src), f'Src not found: {src}'\n",
            "assert os.path.isfile(os.path.join(src, 'cuhkx', 'limu_search.py')), 'limu_search.py not found'\n",
            "print('All paths verified.')\n",
            "\n",
            "env = os.environ.copy()\n",
            "env['PYTHONPATH'] = src\n",
            "os.makedirs('/kaggle/working/project', exist_ok=True)\n",
            "\n",
            "# PREPARE\n",
            "print('=== Running PREPARE ===')\n",
            "r1 = subprocess.run(\n",
            "    ['python', '-m', 'cuhkx.limu_search', 'prepare',\n",
            "     '--features', features,\n",
            "     '--output', '/kaggle/working/search_manifest'],\n",
            "    env=env, cwd='/kaggle/working/project',\n",
            "    capture_output=True, text=True)\n",
            "print('STDOUT:', r1.stdout[-2000:] if len(r1.stdout) > 2000 else r1.stdout)\n",
            "print('STDERR:', r1.stderr[-2000:] if len(r1.stderr) > 2000 else r1.stderr)\n",
            "assert r1.returncode == 0, f'Prepare failed with code {r1.returncode}'\n",
            "print('=== PREPARE OK ===')\n",
            "\n",
            "# RUN (training)\n",
            "print('=== Running TRAINING ===')\n",
            "r2 = subprocess.run(\n",
            "    ['python', '-m', 'cuhkx.limu_search', 'run',\n",
            "     '--features', features,\n",
            "     '--manifest', '/kaggle/working/search_manifest/manifest.json',\n",
            "     '--output', '/kaggle/working/search_output',\n",
            "     '--worker', 'kaggle',\n",
            "     '--session-hours', '11.5'],\n",
            "    env=env, cwd='/kaggle/working/project',\n",
            "    capture_output=True, text=True)\n",
            "print('STDOUT:', r2.stdout[-5000:] if len(r2.stdout) > 5000 else r2.stdout)\n",
            "print('STDERR:', r2.stderr[-5000:] if len(r2.stderr) > 5000 else r2.stderr)\n",
            "print(f'Training exit code: {r2.returncode}')\n"
        ]
    }],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open("kaggle_notebook/train_vjepa.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f)

meta = json.load(open("kaggle_notebook/kernel-metadata.json", "r", encoding="utf-8"))
meta["dataset_sources"] = ["zafarnematov/cuhkx-limu9-training-assets", "zafarnematov/cuhkx-vjepa-features"]
with open("kaggle_notebook/kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f)
