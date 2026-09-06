"""Generate test predictions using the source snapshot verified in sensor evaluation."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'artifacts/diagnostics/sensor_masks_20260905/source'))
from cuhkx import stage2_head as head
from cuhkx.data import discover_dataset, load_tables
from cuhkx.multi_calibration import temperature_pair
from cuhkx.sequence_ctc import sequence_ctc_permutation_scores
from cuhkx.submission import build_submission, validate_frame


def main():
    torch.set_num_threads(4)
    checkpoint = torch.load(
        ROOT / 'artifacts/models/vjepa_ctc_local_continuation/final_200e.pt',
        map_location='cpu', weights_only=True,
    )
    features = head.FeatureSet.load(ROOT / 'artifacts/features/stage2_test_vjepa.npz')
    assert list(features.modalities) == checkpoint['modalities']
    assert features.imu_contract == checkpoint['imu_contract']
    assert features.skeleton_contract == checkpoint['skeleton_contract']
    assert features.video.shape[-1] == checkpoint['dimension']
    _, test, sample = load_tables(discover_dataset(ROOT / 'data'))
    assert len(features.qa_ids) == len(sample) == 682
    assert set(features.qa_ids) == set(sample.qa_id)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = head._load_saved_shared_head(checkpoint['heads']['shared']).to(device).eval()
    predictions = {}
    records = []
    with torch.inference_mode():
        for category in head.TRAINABLE_CATEGORIES:
            selected = np.flatnonzero(features.categories == category)
            for start in range(0, len(selected), 32):
                ix = selected[start:start + 32]
                video = head._normalized_feature_tensor(
                    features.video[ix], device=device, imu_encoder=features.imu_encoder)
                text = head._normalized_feature_tensor(features.text[ix], device=device)
                vjepa = head._normalized_feature_tensor(features.vjepa_video[ix], device=device)
                mask = torch.tensor(features.modality_mask[ix], device=device).bool()
                if category == 'multi':
                    option, count = model.forward_multi(video, text, mask, vjepa_video=vjepa)
                    ot, ct = temperature_pair(model.multi_calibration)
                    scores = head._multi_set_log_probabilities(option / ot, count / ct)
                    labels = list(head.MULTI_COMBINATION_LABELS)
                elif category == 'sequence':
                    windows = model.forward_sequence(video, text, mask, vjepa_video=vjepa)
                    scores = sequence_ctc_permutation_scores(windows)
                    labels = list(head.SEQUENCE_PERMUTATION_LABELS)
                else:
                    scores = model.forward_classification(
                        category, video, text, mask, vjepa_video=vjepa)
                    scores = scores.masked_fill(
                        ~torch.tensor(features.option_mask[ix], device=device), -torch.inf)
                    labels = list('ABCD')
                probabilities = scores.softmax(-1).cpu().numpy()
                for j, i in enumerate(ix):
                    answer = labels[int(probabilities[j].argmax())]
                    predictions[str(features.qa_ids[i])] = answer
                    records.append({'qa_id': str(features.qa_ids[i]), 'category': category,
                                    'answer': answer, 'answer_labels': labels,
                                    'answer_probabilities': probabilities[j].tolist()})
            print(f'{category}: {len(selected)} test predictions', flush=True)
    submission = build_submission(test, sample, predictions)
    errors = validate_frame(submission, test, sample)
    assert not errors, errors
    output = ROOT / 'artifacts/submissions/submission_vjepa_base_verified_682.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False)
    output.with_suffix('.predictions.json').write_text(json.dumps(records), encoding='utf-8')
    print(json.dumps({'output': str(output), 'rows': len(submission),
                      'columns': list(submission.columns), 'validation_errors': errors}))


if __name__ == '__main__':
    main()
