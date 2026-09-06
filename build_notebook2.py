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
    'sys.path.insert(0, str(install_dir / "src"))\n'
]
notebook['cells'][0]['source'] = source
json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))
