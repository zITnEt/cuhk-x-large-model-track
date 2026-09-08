import glob, json
results = []
for f in glob.glob(r'C:\Users\User\Desktop\cuhk-x-large-model-track\artifacts\models\format31_holdout_20260907\*\trial_*\result.json'):
    try:
        d=json.load(open(f))
        v=d.get('metrics',{}).get('macro_accuracy', d.get('metrics',{}).get('accuracy', 0))
        results.append((f, v))
    except: pass
results.sort(key=lambda x: x[1], reverse=True)
for k,v in results[:10]: print(f'{k}: {v}')
