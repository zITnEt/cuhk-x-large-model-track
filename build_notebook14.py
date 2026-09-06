import json
notebook = json.load(open('kaggle_notebook/train_vjepa.ipynb', 'r', encoding='utf-8'))
notebook['cells'] = [{
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        'import os\n',
        'print("INPUT ROOT:", os.listdir("/kaggle/input"))\n'
    ]
}]
json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))
