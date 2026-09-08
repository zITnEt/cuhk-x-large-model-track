import json
with open(r'C:\Users\User\Desktop\cuhk-x-large-model-track\artifacts\models\format31_holdout_20260907\laptop\trial_36\selected.predictions.jsonl') as f:
    for line in f:
        d=json.loads(line)
        if d.get('category') == 'sequence':
            print('correct:', d['correct_answer'], 'predicted:', d['predicted_answer'])
            break
