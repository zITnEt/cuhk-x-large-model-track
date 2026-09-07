"""Windowless laptop worker + private Kaggle session continuation + one final refit."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

KERNEL = "zafarnematov/cuhkx-format31-holdout-search-20260907"
DATASET = "zafarnematov/cuhkx-format31-holdout-runtime-20260907"
FEATURE_DATASET = "zafarnematov/cuhkx-hierarchical-cv-20260906"
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def write_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(path)


def notebook(root, session):
    code = f"""import os, sys, subprocess, shutil, json, importlib.util
from pathlib import Path
if importlib.util.find_spec('dotenv') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'python-dotenv'], check=True)
inputs = Path('/kaggle/input')
manifest = next(p for p in inputs.rglob('manifest.json')
    if json.loads(p.read_text()).get('experiment') == 'format31-holdout-20260907')
bundle = manifest.parent
source = next(bundle.rglob('holdout_search.py')).parent.parent
features = next(inputs.rglob('features.npz'))
output = Path('/kaggle/working/holdout_results')
resume = bundle / 'resume' / 'kaggle'
if resume.exists():
    shutil.copytree(resume, output / 'kaggle', dirs_exist_ok=True)
output.mkdir(parents=True, exist_ok=True)
(output / 'session_started.json').write_text(json.dumps({{'session': {session}}}))
print('Session {session}: Format31; one fixed holdout; 100 epochs per configuration', flush=True)
env = dict(os.environ, PYTHONPATH=str(source))
subprocess.run([sys.executable, '-u', '-m', 'cuhkx.holdout_search', 'run',
    '--features', str(features), '--manifest', str(manifest),
    '--output', str(output), '--worker', 'kaggle', '--session-hours', '10'],
    env=env, check=True)
"""
    folder = root / "kaggle_notebook"
    folder.mkdir(exist_ok=True)
    write_json(
        folder / "train.ipynb",
        {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
            },
            "cells": [
                {
                    "cell_type": "code",
                    "metadata": {},
                    "execution_count": None,
                    "outputs": [],
                    "source": code.splitlines(keepends=True),
                }
            ],
        },
    )
    write_json(
        folder / "kernel-metadata.json",
        {
            "id": KERNEL,
            "title": "CUHKX Format31 Holdout Search 20260907",
            "code_file": "train.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_internet": "true",
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [FEATURE_DATASET, DATASET],
            "competition_sources": [],
            "kernel_sources": [],
        },
    )


def package(root):
    bundle = root / "kaggle_dataset"
    bundle.mkdir(exist_ok=True)
    shutil.copy2(root / "manifest.json", bundle / "manifest.json")
    write_json(
        bundle / "dataset-metadata.json",
        {
            "title": "CUHKX Format31 Holdout Runtime 20260907",
            "id": DATASET,
            "licenses": [{"name": "other"}],
        },
    )
    with zipfile.ZipFile(bundle / "runtime.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((root / "runtime").rglob("*.py")):
            archive.write(path, path.relative_to(root / "runtime").as_posix())
    notebook(root, 1)


class ExistingLaptop:
    """Observe the already-running windowless launcher without spawning a duplicate."""

    def __init__(self, pid):
        import ctypes
        from ctypes import wintypes

        self.pid = pid
        self.returncode = None
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.api.OpenProcess.restype = wintypes.HANDLE
        self.api.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        self.handle = self.api.OpenProcess(0x1000, False, pid)
        if not self.handle:
            raise OSError(f"Cannot observe existing laptop process {pid}")

    def poll(self):
        import ctypes
        from ctypes import wintypes

        code = wintypes.DWORD()
        if not self.api.GetExitCodeProcess(self.handle, ctypes.byref(code)):
            raise OSError("Cannot read laptop process state")
        self.returncode = None if code.value == 259 else code.value
        return self.returncode


def campaign(root, workspace, laptop_pid=None):
    from holdout_supervision import run_campaign

    return run_campaign(root, workspace, laptop_pid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("package", "run"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--laptop-pid", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "package":
        package(root)
    else:
        campaign(root, Path(__file__).resolve().parents[1], args.laptop_pid)
