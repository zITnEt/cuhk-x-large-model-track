"""Package the authorized private derived-feature training experiment for Kaggle."""

import argparse
import json
import tarfile
from pathlib import Path

from cuhkx.limu_search import sha256_file

ROOT = Path(__file__).resolve().parents[1]
DATASET = "zafarnematov/cuhkx-limu9-training-assets"
KERNEL = "zafarnematov/cuhkx-limu9-distributed-search"
STAGING = ROOT / "artifacts/kaggle-limu9-training"
NOTEBOOK = ROOT / "kaggle/limu9-training"
EXPERIMENT = ROOT / "artifacts/models/limu9_search/limu9_experiment.json"
FEATURES = ROOT / "artifacts/features/stage2_train_64w_limu9_skeleton.npz"

CODE = """from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import torch

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

manifests = list(Path('/kaggle/input').rglob('limu9_experiment.json'))
assert len(manifests) == 1, f'Expected one experiment manifest, got {manifests}'
asset_root = manifests[0].parent
assert sha256_file(manifests[0]) == EXPERIMENT_SHA256
manifest = json.loads(manifests[0].read_text())
assert manifest['folds'] == 5
assert manifest['max_epochs'] == 200 and manifest['patience'] == 30
assert manifest['window_temporal_encoders'] == 0
assert manifest['visual_temporal_encoder'] == 'none'
assert manifest['final_training_mode'] == 'fresh'
publication_path = asset_root / 'publication_manifest.json'
assert sha256_file(publication_path) == PUBLICATION_SHA256
publication = json.loads(publication_path.read_text())
work = Path('/kaggle/working/project')
expanded_roots = [path for path in (
    asset_root / 'project', asset_root / 'cuhkx_limu_source' / 'project'
) if path.is_dir()]
assert len(expanded_roots) <= 1, 'Ambiguous expanded source directories'
if expanded_roots:
    shutil.copytree(expanded_roots[0], work, dirs_exist_ok=True)
else:
    archive = asset_root / 'cuhkx_limu_source.tar.gz'
    assert sha256_file(archive) == publication['archive_sha256']
    with tarfile.open(archive) as bundle:
        bundle.extractall(work.parent, filter='data')
for relative, expected in publication['source_files'].items():
    path = (work / relative).resolve()
    assert path.is_relative_to(work.resolve())
    assert sha256_file(path) == expected, relative
output = Path('/kaggle/working/limu9_kaggle')
output.mkdir(parents=True, exist_ok=True)
resume_manifests = list(Path('/kaggle/input').rglob('limu9_resume_manifest.json'))
assert len(resume_manifests) <= 1
if resume_manifests:
    resume_root = resume_manifests[0].parent
    resume = json.loads(resume_manifests[0].read_text())
    assert resume['experiment_id'] == manifest['experiment_id']
    for name, expected in resume['files'].items():
        assert Path(name).name == name and name.endswith('.pt')
        assert sha256_file(resume_root / name) == expected
        shutil.copy2(resume_root / name, output / name)
assert torch.cuda.is_available(), 'GPU required; no accidental CPU training'
env = os.environ.copy()
env['PYTHONPATH'] = str(work / 'src')
env['PYTHONUNBUFFERED'] = '1'
command = [sys.executable, '-u', '-m', 'cuhkx.limu_search', 'run',
           '--features', str(asset_root / 'stage2_train_64w_limu9_skeleton.npz'),
           '--manifest', str(manifests[0]), '--output', str(output),
           '--worker', 'kaggle', '--session-hours', '8']
kaggle_trials = [t['trial'] for t in manifest['trials'] if t['worker'] == 'kaggle']
launch = {'experiment_id': manifest['experiment_id'], 'trials': kaggle_trials,
          'sampling_seed': manifest.get('sampling_seed', manifest['seed']),
          'training_seed': manifest['seed'],
          'folds': manifest['folds'], 'max_epochs': manifest['max_epochs'],
          'patience': manifest['patience'], 'batch_size': manifest['batch_size'],
          'window_temporal_encoders': manifest['window_temporal_encoders'],
          'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
          'private_training_features': True, 'raw_recordings_uploaded': False,
          'command': command}
Path('/kaggle/working/training_launch.json').write_text(json.dumps(launch, indent=2))
print(json.dumps(launch, indent=2), flush=True)
subprocess.run(command, cwd=work, env=env, check=True)
print((output / 'search_progress.json').read_text(), flush=True)
"""


def main():
    import shutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=EXPERIMENT)
    parser.add_argument("--staging", type=Path, default=STAGING)
    parser.add_argument("--notebook-dir", type=Path, default=NOTEBOOK)
    args = parser.parse_args()
    experiment = args.manifest.resolve()
    staging = args.staging.resolve()
    notebook_dir = args.notebook_dir.resolve()
    staging.mkdir(parents=True, exist_ok=True)
    notebook_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(experiment.read_text())
    assert sha256_file(FEATURES) == manifest["features_sha256"]
    assert manifest["folds"] == 5
    assert manifest["max_epochs"] == 200 and manifest["patience"] == 30
    assert manifest["window_temporal_encoders"] == 0
    assert manifest["visual_temporal_encoder"] == "none"
    assert manifest["final_training_mode"] == "fresh"
    files = [p for p in (ROOT / "src/cuhkx").rglob("*.py")]
    files += [ROOT / "LICENSE"]
    # Public original weights and license allow offline reproduction as well.
    installed = ROOT / "third_party/limu_bert_original"
    installation = json.loads((installed / "installation.json").read_text())
    files += [installed / name for name in [*installation["sha256"], "installation.json"]]
    source_hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in files}
    archive_path = staging / "cuhkx_limu_source.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for path in files:
            archive.add(path, arcname="project/" + path.relative_to(ROOT).as_posix())
    for source, target_name in (
        (FEATURES, FEATURES.name),
        (experiment, experiment.name),
    ):
        target = staging / target_name
        if not target.exists():
            target.hardlink_to(source)
        elif not target.samefile(source):
            raise ValueError(f"Unexpected staging file: {target}")
    publication = {
        "experiment_id": manifest["experiment_id"],
        "source_files": source_hashes,
        "archive_sha256": sha256_file(archive_path),
    }
    publication_path = staging / "publication_manifest.json"
    publication_path.write_text(json.dumps(publication, indent=2))
    (staging / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": DATASET,
                "title": "CUHKX LIMU9 Training Assets",
                "licenses": [{"name": "other"}],
                "description": "Private computation assets for this account's CUHK-X training. "
                "Derived training features, experiment manifest, source, and public "
                "LIMU-BERT weights. No raw "
                "recordings, credentials, or test answers. "
                "Competition-derived features are not licensed for redistribution.",
            },
            indent=2,
        )
    )
    code = (
        f"EXPERIMENT_SHA256 = {sha256_file(experiment)!r}\n"
        f"PUBLICATION_SHA256 = {sha256_file(publication_path)!r}\n\n" + CODE
    )
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "id": "description",
                "source": [
                    "# Nine-axis LIMU-BERT distributed search\n",
                    "Private GPU worker for the Kaggle-assigned trials in the attached manifest. "
                    "Five subject-disjoint folds per point, at most 200 epochs per fold with "
                    "patience 30; identical feature hashes, folds, and batch size. "
                    "All epoch state is saved for continuation across Kaggle sessions.\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "id": "train",
                "execution_count": None,
                "outputs": [],
                "source": code.splitlines(keepends=True),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (notebook_dir / "limu9-training.ipynb").write_text(json.dumps(notebook, indent=1))
    metadata_path = notebook_dir / "kernel-metadata.json"
    previous = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    metadata_path.write_text(
        json.dumps(
            {
                "id": KERNEL,
                "title": "CUHKX LIMU9 Distributed Search",
                "code_file": "limu9-training.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_internet": "false",
                "dataset_sources": previous.get("dataset_sources", [DATASET]),
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=2,
        )
    )
    shutil.copy2(experiment, notebook_dir / "experiment-reference.json")
    print(
        json.dumps(
            {
                "dataset": DATASET,
                "kernel": KERNEL,
                "experiment_id": manifest["experiment_id"],
                "staged_bytes": sum(p.stat().st_size for p in staging.iterdir()),
            }
        )
    )


if __name__ == "__main__":
    main()
