"""Evaluate the exact historical checkpoint with sensor availability interventions."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/diagnostics/sensor_masks_20260905'
REV = 'c3b0d7b4e21b27647c4d6400ea1d821214a65667'
CHECKPOINT = ROOT / 'artifacts/models/vjepa_ctc_local_continuation/final_200e.pt'
FEATURES = ROOT / 'artifacts/features/stage2_train_vjepa.npz'


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    started = time.monotonic()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=False)
    # Reconstruct an isolated source snapshot, without changing the working tree.
    files = subprocess.check_output(
        ['git', 'ls-tree', '-r', '--name-only', REV, 'src/cuhkx'], cwd=ROOT
    ).decode().splitlines()
    for filename in files:
        if filename.endswith('.py'):
            target = OUT / 'source' / Path(filename).relative_to('src')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(subprocess.check_output(['git', 'show', REV + ':' + filename], cwd=ROOT))
    sys.path.insert(0, str(OUT / 'source'))
    from cuhkx import stage2_head as head
    from cuhkx.multi_calibration import temperature_pair
    from cuhkx.sequence_ctc import sequence_ctc_permutation_scores

    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    manifest = json.loads((ROOT / 'local_manifest.json').read_text())
    assert checkpoint['experiment_id'] == manifest['experiment_id']
    source_checks = {}
    for filename, expected in checkpoint['source_sha256'].items():
        data = (OUT / 'source/cuhkx' / filename).read_bytes()
        canonical = data.replace(b'\r\n', b'\n')
        source_checks[filename] = expected in {
            hashlib.sha256(data).hexdigest(), hashlib.sha256(canonical).hexdigest(),
            hashlib.sha256(canonical.replace(b'\n', b'\r\n')).hexdigest(),
        }
    assert all(source_checks.values()), source_checks
    print('Historical source verified; loading features', flush=True)
    features = head.FeatureSet.load(FEATURES)
    valid = np.isin(features.qa_ids, manifest['validation_qa_ids'])
    assert valid.sum() == len(manifest['validation_qa_ids'])
    subjects = np.array([head.subject_from_path(p) for p in features.paths])
    assert not set(subjects[valid]) & set(subjects[~valid])
    assert set(subjects[valid]) == set(manifest['validation_subjects'])
    assert features.imu_contract == checkpoint['imu_contract']
    assert features.skeleton_encoder == checkpoint['skeleton_encoder']
    assert list(features.modalities) == checkpoint['modalities']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = head._load_saved_shared_head(checkpoint['heads']['shared']).to(device).eval()
    print(json.dumps({'device': device, 'rows': len(valid), 'validation_rows': int(valid.sum())}), flush=True)
    provenance = {
        'checkpoint': str(CHECKPOINT), 'checkpoint_sha256': file_hash(CHECKPOINT),
        'source_revision': REV, 'source_hash_matches': source_checks,
        'features': str(FEATURES), 'features_sha256': file_hash(FEATURES),
        'checkpoint_features_sha256': checkpoint['features_sha256'],
        'manifest': 'local_manifest.json', 'training_subjects': sorted(set(subjects[~valid])),
        'validation_subjects': sorted(set(subjects[valid])),
        'evaluation_mode': True, 'dropout': False, 'training_performed': False,
        'batch_size': 32, 'device': device,
    }
    # The historical training manifest may fingerprint the original archive before
    # V-JEPA was added. Baseline reproduction is checked explicitly below.
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    reports = {}
    all_rows = {}
    for arm, removed in [('baseline', None), ('no_imu', 'IMU'), ('no_skeleton', 'Skeleton')]:
        rows = []
        arm_start = time.monotonic()
        with (OUT / f'{arm}.predictions.jsonl').open('w', encoding='utf-8') as stream:
            for split, selected in [('validation', valid), ('train', ~valid)]:
                for category in head.TRAINABLE_CATEGORIES:
                    selection = np.flatnonzero(selected & (features.categories == category))
                    for start in range(0, len(selection), 32):
                        ix = selection[start:start + 32]
                        video = head._normalized_feature_tensor(
                            features.video[ix], device=device, imu_encoder=features.imu_encoder)
                        text = head._normalized_feature_tensor(features.text[ix], device=device)
                        vj = head._normalized_feature_tensor(features.vjepa_video[ix], device=device)
                        mask = torch.tensor(features.modality_mask[ix], device=device).bool()
                        if removed:
                            mask[:, features.modalities.index(removed)] = False
                        assert mask.any(1).all()
                        extras = [{} for _ in ix]
                        with torch.inference_mode():
                            if category == 'multi':
                                options, count = model.forward_multi(video, text, mask, vjepa_video=vj)
                                ot, ct = temperature_pair(model.multi_calibration)
                                scores = head._multi_set_log_probabilities(options / ot, count / ct)
                                probabilities = scores.exp()
                                labels = list(head.MULTI_COMBINATION_LABELS)
                                counts = (count / ct).softmax(-1).cpu().numpy()
                                option_values = options.cpu().numpy()
                                # Marginal membership probabilities come from the set distribution.
                                marginals = probabilities @ torch.tensor(
                                    head.MULTI_SUBSET_MASK, device=device, dtype=probabilities.dtype)
                                for j in range(len(ix)):
                                    extras[j] = {'option_labels': list('ABCD'),
                                        'option_logits': option_values[j].tolist(),
                                        'option_membership_probabilities': marginals[j].cpu().tolist(),
                                        'cardinality_probabilities': counts[j].tolist(),
                                        'predicted_cardinality': int(counts[j].argmax() + 1)}
                            elif category == 'sequence':
                                windows = model.forward_sequence(video, text, mask, vjepa_video=vj)
                                scores = sequence_ctc_permutation_scores(windows)
                                probabilities = scores.softmax(-1)
                                labels = list(head.SEQUENCE_PERMUTATION_LABELS)
                                for j in range(len(ix)):
                                    extras[j] = {'window_labels': list('ABCD') + ['blank'],
                                        'window_action_blank_scores': windows[j].cpu().tolist(),
                                        'window_action_blank_probabilities': windows[j].softmax(-1).cpu().tolist(),
                                        'permutation_scores': scores[j].cpu().tolist()}
                            else:
                                scores = model.forward_classification(category, video, text, mask, vjepa_video=vj)
                                scores = scores.masked_fill(~torch.tensor(features.option_mask[ix], device=device), -torch.inf)
                                probabilities = scores.softmax(-1)
                                labels = list('ABCD')
                            probs = probabilities.cpu().numpy()
                        for j, i in enumerate(ix):
                            prediction = labels[int(probs[j].argmax())]
                            row = {'arm': arm, 'split': split, 'qa_id': str(features.qa_ids[i]),
                                'recording_id': str(features.paths[i]), 'subject': str(subjects[i]),
                                'category': category, 'correct_answer': str(features.answers[i]),
                                'predicted_answer': prediction, 'correct': prediction == str(features.answers[i]),
                                'answer_labels': labels, 'answer_probabilities': probs[j].tolist(),
                                'available_modalities': [m for m, ok in zip(features.modalities, features.modality_mask[i]) if ok],
                                'effective_modalities': [m for m, ok in zip(features.modalities, mask[j].cpu().tolist()) if ok],
                                **extras[j]}
                            if category == 'multi':
                                row['decoded_set_cardinality'] = len(prediction)
                            stream.write(json.dumps(row, allow_nan=False) + '\n')
                            rows.append(row)
                    print(f'{arm} {split} {category}: {len(selection)} rows; elapsed {time.monotonic()-arm_start:.1f}s', flush=True)
            # Reproduce original report before interpreting interventions.
        all_rows[arm] = rows
        report = {}
        for split in ['train', 'validation']:
            report[split] = {}
            for category in ['overall', *head.TRAINABLE_CATEGORIES]:
                subset = [r for r in rows if r['split'] == split and (category == 'overall' or r['category'] == category)]
                report[split][category] = {'rows': len(subset), 'correct': sum(r['correct'] for r in subset),
                    'accuracy': sum(r['correct'] for r in subset) / len(subset)}
        reports[arm] = report
        (OUT / 'results.json').write_text(json.dumps(reports, indent=2))
        if arm == 'baseline':
            for cat, expected in checkpoint['report'].items():
                actual = report['validation'][cat]['accuracy']
                assert abs(actual - expected['validation_exact_accuracy']) < 1e-6, (cat, actual, expected)
            print('Baseline exactly reproduces checkpoint category accuracies', flush=True)
    baseline = {r['qa_id']: r for r in all_rows['baseline'] if r['split'] == 'validation'}
    comparisons = {}
    for arm in ['no_imu', 'no_skeleton']:
        comparisons[arm] = {}
        for category in ['overall', *head.TRAINABLE_CATEGORIES]:
            rows = [r for r in all_rows[arm] if r['split'] == 'validation' and (category == 'overall' or r['category'] == category)]
            comparisons[arm][category] = {
                'changed_predictions': sum(r['predicted_answer'] != baseline[r['qa_id']]['predicted_answer'] for r in rows),
                'rescued': sum(r['correct'] and not baseline[r['qa_id']]['correct'] for r in rows),
                'damaged': sum(not r['correct'] and baseline[r['qa_id']]['correct'] for r in rows),
                'mean_probability_l1_change': float(np.mean([np.abs(np.array(r['answer_probabilities']) - baseline[r['qa_id']]['answer_probabilities']).sum() for r in rows])),
            }
    (OUT / 'comparisons.json').write_text(json.dumps(comparisons, indent=2))
    print(json.dumps({'validation': {a: r['validation'] for a, r in reports.items()},
        'comparisons': comparisons, 'elapsed_seconds': time.monotonic()-started}, indent=2), flush=True)


if __name__ == '__main__':
    main()
