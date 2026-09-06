import base64
import json

with open('artifacts/kaggle-code/cuhkx_project.tar.gz', 'rb') as f:
    b64_data = base64.b64encode(f.read()).decode('utf-8')

chunk_size = 100 * 1024
chunks = [b64_data[i:i+chunk_size] for i in range(0, len(b64_data), chunk_size)]

notebook = json.load(open('kaggle_notebook/train_vjepa.ipynb', 'r', encoding='utf-8'))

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
    'b64_data = ""\n'
]
for chunk in chunks:
    source.append(f'b64_data += "{chunk}"\n')

source.extend([
    'with open(archive, "wb") as f:\n',
    '    f.write(base64.b64decode(b64_data.encode("utf-8")))\n',
    'with tarfile.open(archive, "r:gz") as tar:\n',
    '    tar.extractall(install_dir)\n',
    'sys.path.insert(0, str(install_dir / "src"))\n'
])

notebook['cells'][0]['source'] = source
notebook['cells'][1]['source'] = [
    'import torch\n',
    'print(torch.cuda.is_available())\n',
    '!cd /kaggle/working/project && PYTHONPATH=src python -m cuhkx.limu_search prepare --features /kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz --output /kaggle/working/search_manifest\n',
    '!cd /kaggle/working/project && PYTHONPATH=src python -m cuhkx.limu_search run --features /kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz --manifest /kaggle/working/search_manifest/manifest.json --output /kaggle/working/search_output --worker kaggle --session-hours 11.5\n'
]
notebook['metadata'] = {
  'kernelspec': {
   'display_name': 'Python 3',
   'language': 'python',
   'name': 'python3'
  },
  'language_info': {
   'name': 'python',
   'version': '3.10.12'
  }
}
json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))

notebook_meta = json.load(open('kaggle_notebook/kernel-metadata.json', 'r', encoding='utf-8'))
notebook_meta['dataset_sources'] = ['zafarnematov/cuhkx-vjepa-features']
json.dump(notebook_meta, open('kaggle_notebook/kernel-metadata.json', 'w', encoding='utf-8'))
