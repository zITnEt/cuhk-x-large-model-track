import json

notebook = json.load(open('kaggle_notebook/train_vjepa.ipynb', 'r', encoding='utf-8'))

notebook['cells'] = []
notebook['cells'].append({
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        'import os\n',
        'print("INPUT DIR:", os.listdir("/kaggle/input"))\n',
        'print("SNAPSHOT DIR:", os.listdir("/kaggle/input/cuhkx-code-snapshot"))\n'
    ]
})

notebook['cells'].append({
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        'import torch\n',
        'print("CUDA:", torch.cuda.is_available())\n',
        '!mkdir -p /kaggle/working/project\n',
        '!cd /kaggle/working/project && PYTHONPATH=/kaggle/input/cuhkx-code-snapshot/src:/kaggle/input/cuhkx-code-snapshot/third_party/limu_bert_original python -m cuhkx.limu_search prepare --features /kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz --output /kaggle/working/search_manifest\n',
        '!cd /kaggle/working/project && PYTHONPATH=/kaggle/input/cuhkx-code-snapshot/src:/kaggle/input/cuhkx-code-snapshot/third_party/limu_bert_original python -m cuhkx.limu_search run --features /kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa.npz --manifest /kaggle/working/search_manifest/manifest.json --output /kaggle/working/search_output --worker kaggle --session-hours 11.5\n'
    ]
})

json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))
