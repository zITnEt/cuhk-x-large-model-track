"""Stage ONLY public original LIMU-BERT files and a standalone Kaggle smoke test.

No competition features, media, project source archive, or credentials are included.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

from cuhkx.limu_bert import DEFAULT_ROOT, UPSTREAM_REVISION, verify_files

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS = PROJECT_ROOT / "artifacts/kaggle-limu-upload"
NOTEBOOK_DIR = PROJECT_ROOT / "kaggle/limu-bert-setup"
DATASET_REF = "zafarnematov/original-limu-bert-encoders"
KERNEL_REF = "zafarnematov/cuhk-x-original-limu-bert-setup"

CODE = '''from pathlib import Path
import hashlib
import json
import shutil
import sys
import tarfile
import torch

# Kaggle can unpack uploaded archives when preparing a dataset.
install_parent = Path('/kaggle/working/original-limu-bert')
install_parent.mkdir(parents=True, exist_ok=True)
root = install_parent / 'limu_bert_original'
expanded = [p for p in Path('/kaggle/input').rglob('installation.json')
            if p.parent.name == 'limu_bert_original']
if expanded:
    assert len(expanded) == 1, f'Expected one LIMU-BERT package, found {expanded}'
    source_manifest = expanded[0]
    assert hashlib.sha256(source_manifest.read_bytes()).hexdigest() == MANIFEST_SHA256
    shutil.copytree(source_manifest.parent, root, dirs_exist_ok=True)
else:
    candidates = list(Path('/kaggle/input').rglob('limu_bert_original.tar.gz'))
    assert len(candidates) == 1, f'Expected one LIMU-BERT archive, found {candidates}'
    archive_path = candidates[0]
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == ARCHIVE_SHA256
    with tarfile.open(archive_path, 'r:gz') as archive:
        archive.extractall(install_parent, filter='data')
assert hashlib.sha256((root / 'installation.json').read_bytes()).hexdigest() == MANIFEST_SHA256
manifest = json.loads((root / 'installation.json').read_text())
assert manifest['revision'] == REVISION
for relative, expected in manifest['sha256'].items():
    path = (root / relative).resolve()
    assert path.is_relative_to(root.resolve())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative

sys.path.insert(0, str(install_parent))
from limu_bert_original import LIMUBertModel4Pretrain, PretrainModelConfig

config_data = json.loads((root / 'config/limu_bert.json').read_text())['base_v1']
config = PretrainModelConfig.from_json(config_data)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
generator = torch.Generator().manual_seed(42)
windows = torch.randn(2, 120, 6, generator=generator) * 0.1
windows[:, :, 2] += 1.0
results = {}
for checkpoint in ('uci', 'hhar', 'motion', 'shoaib'):
    path = root / f'saved/pretrain_base_{checkpoint}_20_120/{checkpoint}.pt'
    model = LIMUBertModel4Pretrain(config, output_embed=True)
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    encoder = model.transformer.eval().requires_grad_(False)
    with torch.inference_mode():
        reference = encoder(windows)
        assert reference.shape == (2, 120, 72)
        assert torch.isfinite(reference).all()
        assert not torch.allclose(reference[0], reference[1])
        torch.testing.assert_close(reference[:1], encoder(windows[:1]))
        encoder.to(device)
        actual = encoder(windows.to(device)).cpu()
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)
    results[checkpoint] = {
        'output_shape': list(actual.shape),
        'encoder_parameters': sum(p.numel() for p in encoder.parameters()),
        'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'strict_load': True,
        'finite_outputs': True,
        'max_cpu_device_difference': float((actual - reference).abs().max()),
    }

report = {
    'model': 'original LIMU-BERT (SenSys 2021)',
    'revision': REVISION,
    'torch': torch.__version__,
    'device': device,
    'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
    'training_started': False,
    'competition_data_used': False,
    'checkpoints': results,
}
Path('/kaggle/working/limu_bert_verification.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
'''


def main() -> None:
    manifest = verify_files()
    ASSETS.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = ASSETS / "limu_bert_original.tar.gz"
    # An explicit manifest whitelist excludes every unrelated project file.
    with tarfile.open(archive_path, "w:gz") as archive:
        for relative in sorted([*manifest["sha256"], "installation.json"]):
            archive.add(DEFAULT_ROOT / relative, arcname=f"limu_bert_original/{relative}")
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    dataset_metadata = {
        "title": "Original LIMU-BERT Encoders",
        "id": DATASET_REF,
        "subtitle": "Original SenSys 2021 inference code and four pretrained IMU encoders",
        "description": (
            "Pinned original LIMU-BERT from https://github.com/dapowan/LIMU-BERT-Public "
            f"at revision {UPSTREAM_REVISION}. Includes UCI, HHAR, MotionSense and Shoaib "
            "encoder checkpoints, inference code, upstream MIT license and hash manifest. "
            "Only two package-relative import fixes; model computations and weights are unchanged. "
            "Contains no CUHK-X competition data, derived features, project source or credentials."
        ),
        "licenses": [{"name": "other"}],
    }
    (ASSETS / "dataset-metadata.json").write_text(json.dumps(dataset_metadata, indent=2))
    manifest_digest = hashlib.sha256((DEFAULT_ROOT / "installation.json").read_bytes()).hexdigest()
    code = (
        f"ARCHIVE_SHA256 = {digest!r}\nMANIFEST_SHA256 = {manifest_digest!r}\n"
        f"REVISION = {UPSTREAM_REVISION!r}\n\n" + CODE
    )
    notebook = {
        "cells": [
            {
                "cell_type": "markdown", "metadata": {}, "id": "description",
                "source": [
                    "# Original LIMU-BERT installation and verification\n",
                    "\n",
                    "Loads all four official pretrained encoders offline. No training or "
                    "competition data is used. Inputs are synthetic normalized six-axis "
                    "windows; real sensor preprocessing must be adapted separately.\n",
                ],
            },
            {
                "cell_type": "code", "execution_count": None, "metadata": {},
                "outputs": [], "id": "verify", "source": code.splitlines(keepends=True),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    (NOTEBOOK_DIR / "limu-bert-setup.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
    kernel_metadata = {
        "id": KERNEL_REF,
        "title": "CUHK-X Original LIMU-BERT Setup",
        "code_file": "limu-bert-setup.ipynb",
        "language": "python", "kernel_type": "notebook",
        "is_private": "true", "enable_gpu": "false", "enable_internet": "false",
        "dataset_sources": [DATASET_REF], "competition_sources": [],
        "kernel_sources": [], "model_sources": [],
    }
    (NOTEBOOK_DIR / "kernel-metadata.json").write_text(json.dumps(kernel_metadata, indent=2))
    print(json.dumps({
        "archive": str(archive_path), "bytes": archive_path.stat().st_size,
        "sha256": digest, "private_dataset": DATASET_REF, "private_notebook": KERNEL_REF,
        "competition_data_included": False,
    }, indent=2))


if __name__ == "__main__":
    main()
