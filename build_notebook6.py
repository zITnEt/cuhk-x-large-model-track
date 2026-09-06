import json

notebook = json.load(open('kaggle_notebook/train_vjepa.ipynb', 'r', encoding='utf-8'))
notebook['cells'][0]['source'] = [
    'import os\n',
    'print(os.listdir("/kaggle/input/cuhkx-limu9-training-assets"))\n'
]
notebook['cells'][1]['source'] = [
    'import torch\n',
    'print(torch.cuda.is_available())\n',
    '!PYTHONPATH=/kaggle/input/cuhkx-limu9-training-assets/src python -m cuhkx.limu_search prepare --features /kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz --output /kaggle/working/search_manifest\n',
    '!PYTHONPATH=/kaggle/input/cuhkx-limu9-training-assets/src python -m cuhkx.limu_search run --features /kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz --manifest /kaggle/working/search_manifest/manifest.json --output /kaggle/working/search_output --worker kaggle --session-hours 11.5\n'
]
json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))
