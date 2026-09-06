import json

notebook = json.load(open('kaggle_notebook/train_vjepa.ipynb', 'r', encoding='utf-8'))

source = [
    'import tarfile\n',
    'import sys\n',
    'import os\n',
    'from pathlib import Path\n',
    'import shutil\n\n',
    'install_dir = Path("/kaggle/working/project")\n',
    'install_dir.mkdir(exist_ok=True)\n',
    'archive = Path("/kaggle/input/cuhkx-code-snapshot/cuhkx_project.tar.gz")\n',
    'if archive.exists():\n',
    '    with tarfile.open(archive, "r:gz") as tar:\n',
    '        tar.extractall(install_dir)\n',
    'sys.path.insert(0, str(install_dir / "src"))\n',
    'else:\n',
    '    print("ARCHIVE NOT FOUND")\n'
]

notebook['cells'][0]['source'] = source
notebook['cells'][1]['source'] = [
    'import torch\n',
    'print(torch.cuda.is_available())\n',
    '!cd /kaggle/working/project && PYTHONPATH=src python -m cuhkx.limu_search prepare --features /kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz --output /kaggle/working/search_manifest\n',
    '!cd /kaggle/working/project && PYTHONPATH=src python -m cuhkx.limu_search run --features /kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz --manifest /kaggle/working/search_manifest/manifest.json --output /kaggle/working/search_output --worker kaggle --session-hours 11.5\n'
]

json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))

notebook_meta = json.load(open('kaggle_notebook/kernel-metadata.json', 'r', encoding='utf-8'))
notebook_meta['dataset_sources'] = ['zafarnematov/cuhkx-code-snapshot', 'zafarnematov/cuhkx-vjepa-features']
json.dump(notebook_meta, open('kaggle_notebook/kernel-metadata.json', 'w', encoding='utf-8'))
