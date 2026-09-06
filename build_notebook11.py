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
        '!find /kaggle/input/cuhkx-limu9-training-assets -name "limu_search.py"\n'
    ]
})

json.dump(notebook, open('kaggle_notebook/train_vjepa.ipynb', 'w', encoding='utf-8'))

notebook_meta = json.load(open('kaggle_notebook/kernel-metadata.json', 'r', encoding='utf-8'))
notebook_meta['dataset_sources'] = ['zafarnematov/cuhkx-limu9-training-assets', 'zafarnematov/cuhkx-vjepa-features']
json.dump(notebook_meta, open('kaggle_notebook/kernel-metadata.json', 'w', encoding='utf-8'))
