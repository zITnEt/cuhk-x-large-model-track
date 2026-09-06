import json
notebook = json.load(open('kaggle_notebook/train_vjepa.ipynb', 'r', encoding='utf-8'))
notebook['cells'] = [{
    'cell_type': 'code',
    'execution_count': None,
    'metadata': {},
    'outputs': [],
    'source': [
        'import os\n',
        'print("INPUT ROOT:", os.listdir("/kaggle/input"))\n',
        'if "datasets" in os.listdir("/kaggle/input"):\n',
        '    print("DATASETS DIR:", os.listdir("/kaggle/input/datasets"))\n'
    ]
}]
json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))
