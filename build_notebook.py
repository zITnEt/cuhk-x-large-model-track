import base64
import json
with open('artifacts/kaggle-code/cuhkx_project.tar.gz', 'rb') as f:
    b64_data = base64.b64encode(f.read()).decode('utf-8')
notebook = json.load(open('kaggle_notebook/train_vjepa.ipynb', 'r', encoding='utf-8'))
notebook_meta = json.load(open('kaggle_notebook/kernel-metadata.json', 'r', encoding='utf-8'))
notebook_meta['dataset_sources'] = ['zafarnematov/cuhkx-vjepa-features']
json.dump(notebook_meta, open('kaggle_notebook/kernel-metadata.json', 'w', encoding='utf-8'))
source = [
    'import base64\n',
    'import tarfile\n',
    'import sys\n',
    'import os\n',
    'from pathlib import Path\n',
    'import shutil\n\n',
    'install_dir = Path("/kaggle/working/project")\n',
    'install_dir.mkdir(exist_ok=True)\n',
    'archive = Path("/kaggle/working/cuhkx_project.tar.gz")\n',
    'with open(archive, "wb") as f:\n',
    f'    f.write(base64.b64decode(b"{b64_data}"))\n',
    'with tarfile.open(archive, "r:gz") as tar:\n',
    '    tar.extractall(install_dir)\n',
    'sys.path.insert(0, str(install_dir / "src"))\n'
]
notebook['cells'][0]['source'] = source
json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))
