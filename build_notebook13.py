import json
notebook = json.load(open('kaggle_notebook/train_vjepa.ipynb', 'r', encoding='utf-8'))
notebook['cells'] = [{
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        'import os\n',
        'print("FEATURES DIR:", os.listdir("/kaggle/input/cuhkx-vjepa-features"))\n',
        'if os.path.exists("/kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa"):\n',
        '    print("INSIDE DIR:", os.listdir("/kaggle/input/cuhkx-vjepa-features/stage2_train_vjepa")[:5])\n'
    ]
}]
json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))
