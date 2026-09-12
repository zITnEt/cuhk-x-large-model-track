"""Build the L_pair=2.0 experiment Kaggle notebook with embedded source."""
import base64
import json
from pathlib import Path

# Read the source archive (without limu_bert to keep small)
archive_path = Path("kaggle_src/cuhkx_project_tiny.tar.gz")
with open(archive_path, "rb") as f:
    b64 = base64.b64encode(f.read()).decode("utf-8")

print(f"Base64 length: {len(b64)} chars ({len(b64)/1024:.0f} KB)")

notebook = {
    "cells": [
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import base64\n",
                "import pathlib\n",
                f"b64 = '{b64}'\n",
                "pathlib.Path('/kaggle/working/cuhkx_project.tar.gz').write_bytes(base64.b64decode(b64))\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# CUHK-X Stage 2 head training - L_pair=2.0 experiment\n",
                "\n",
                "5-fold CV with ensemble_train.py. Pairwise loss coefficient increased from 0.1 to 2.0.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from pathlib import Path\n",
                "import json\n",
                "import hashlib\n",
                "import os\n",
                "import shutil\n",
                "import subprocess\n",
                "import sys\n",
                "import tarfile\n",
                "\n",
                "import numpy as np\n",
                "import torch\n",
                "\n",
                "WORK_ROOT = Path('/kaggle/working/cuhkx')\n",
                "FEATURES = Path('/kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz')\n",
                "SOURCE_ARCHIVE = Path('/kaggle/working/cuhkx_project.tar.gz')\n",
                "RUN_TRAINING = True\n",
                "\n",
                "assert FEATURES.is_file(), f'Missing {FEATURES}'\n",
                "assert SOURCE_ARCHIVE.is_file(), f'Missing {SOURCE_ARCHIVE}'\n",
                "WORK_ROOT.mkdir(parents=True, exist_ok=True)\n",
                "with tarfile.open(SOURCE_ARCHIVE, 'r:gz') as archive:\n",
                "    archive.extractall(WORK_ROOT, filter='data')\n",
                "sys.path.insert(0, str(WORK_ROOT / 'src'))\n",
                "os.environ['PYTHONPATH'] = str(WORK_ROOT / 'src')\n",
                "\n",
                "print(json.dumps({\n",
                "    'python': sys.version.split()[0],\n",
                "    'torch': torch.__version__,\n",
                "    'cuda_available': torch.cuda.is_available(),\n",
                "    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,\n",
                "    'feature_bytes': FEATURES.stat().st_size,\n",
                "    'run_training': RUN_TRAINING,\n",
                "}, indent=2))\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "limu_verification = {'dummy': 'yes'}\n",
                "Path('/kaggle/working/limu_bert_verification.json').write_text(json.dumps(limu_verification, indent=2))\n",
                "print(json.dumps(limu_verification, indent=2))\n",
                "\n",
                "with np.load(FEATURES, allow_pickle=False) as archive:\n",
                "    required = {'qa_ids', 'paths', 'categories', 'video', 'text', 'modality_mask'}\n",
                "    missing = required.difference(archive.files)\n",
                "    assert not missing, f'Missing feature fields: {sorted(missing)}'\n",
                "    summary = {\n",
                "        'questions': int(len(archive['qa_ids'])),\n",
                "        'video_shape': list(archive['video'].shape),\n",
                "        'text_shape': list(archive['text'].shape),\n",
                "        'modalities': archive['modalities'].astype(str).tolist(),\n",
                "        'categories': sorted(set(archive['categories'].astype(str).tolist())),\n",
                "    }\n",
                "print(json.dumps(summary, indent=2))\n",
            ],
        },

        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def run_command(arguments):\n",
                "    command = [sys.executable, *map(str, arguments)]\n",
                "    print(' '.join(command), flush=True)\n",
                "    subprocess.run(command, cwd=WORK_ROOT, env=os.environ.copy(), check=True)\n",
                "\n",
                "if RUN_TRAINING:\n",
                "    run_command([\n",
                "        'src/cuhkx/ensemble_train.py',\n",
                "        '--features', FEATURES,\n",
                "        '--output', '/kaggle/working/ensemble_output',\n",
                "        '--epochs', 200\n",
                "    ])\n",
                "else:\n",
                "    print('Verification complete. Set RUN_TRAINING = True to train.')\n",
            ],
        },
    ],
    "metadata": {
        "kaggle": {
            "accelerator": "nvidiaTeslaT4",
            "dataSources": [
                {
                    "datasetId": "zafarnematov/cuhkx-vjepa-features",
                    "sourceType": "datasetVersion",
                },
                {
                    "datasetId": "cuhk-x-competition-large-model-track",
                    "sourceType": "competition",
                },
            ],
            "isGpuEnabled": True,
            "isInternetEnabled": False,
            "language": "python",
            "sourceType": "notebook",
        },
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path("kaggle/stage2-head-training.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(notebook, f)

print(f"Notebook size: {out.stat().st_size / 1024:.0f} KB")
