import base64
import json

with open('artifacts/code.tar.gz', 'rb') as f:
    b64_data = base64.b64encode(f.read()).decode('utf-8')

chunk_size = 500 * 1024
chunks = [b64_data[i:i+chunk_size] for i in range(0, len(b64_data), chunk_size)]

notebook = json.load(open('kaggle_notebook/train_vjepa.ipynb', 'r', encoding='utf-8'))

# Keep the original structure but clear cells
notebook['cells'] = []

# Cell 1: Initialization
notebook['cells'].append({
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        'import base64\n',
        'import tarfile\n',
        'import sys\n',
        'import os\n',
        'from pathlib import Path\n',
        'import shutil\n\n',
        'install_dir = Path("/kaggle/working/project")\n',
        'install_dir.mkdir(exist_ok=True)\n',
        'archive = Path("/kaggle/working/cuhkx_project.tar.gz")\n',
        'b64_data = ""\n'
    ]
})

# Add chunk cells
for i, chunk in enumerate(chunks):
    notebook['cells'].append({
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [f'b64_data += "{chunk}"\n']
    })

# Final extraction cell
notebook['cells'].append({
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        'with open(archive, "wb") as f:\n',
        '    f.write(base64.b64decode(b64_data.encode("utf-8")))\n',
        'with tarfile.open(archive, "r:gz") as tar:\n',
        '    tar.extractall(install_dir)\n',
        'sys.path.insert(0, str(install_dir / "src"))\n',
        'sys.path.insert(0, str(install_dir / "third_party/limu_bert_original"))\n'
    ]
})

# Run training
notebook['cells'].append({
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        'import torch\n',
        'print("CUDA:", torch.cuda.is_available())\n',
        'import sys\n',
        'print("SYS PATH:", sys.path)\n',
        '!cd /kaggle/working/project && PYTHONPATH=src:third_party/limu_bert_original python -m cuhkx.limu_search prepare --features /kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz --output /kaggle/working/search_manifest\n',
        '!cd /kaggle/working/project && PYTHONPATH=src:third_party/limu_bert_original python -m cuhkx.limu_search run --features /kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz --manifest /kaggle/working/search_manifest/manifest.json --output /kaggle/working/search_output --worker kaggle --session-hours 11.5\n'
    ]
})

json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))

# Remove the code dataset from metadata, just rely on the features
notebook_meta = json.load(open('kaggle_notebook/kernel-metadata.json', 'r', encoding='utf-8'))
notebook_meta['dataset_sources'] = ['zafarnematov/cuhkx-vjepa-features']
json.dump(notebook_meta, open('kaggle_notebook/kernel-metadata.json', 'w', encoding='utf-8'))
