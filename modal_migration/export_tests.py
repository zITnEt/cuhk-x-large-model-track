"""Inference-only exports from the stopped refit's latest complete checkpoint."""
from pathlib import Path
import modal

app = modal.App('cuhkx-refit136-test-exports')
volume = modal.Volume.from_name('cuhkx-motionbert-vrex')
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.5.1', extra_index_url='https://download.pytorch.org/whl/cu121')
         .pip_install('numpy==1.26.4', 'pandas==2.3.3', 'python-dotenv', 'tqdm', 'pyyaml', 'einops', 'pytest', 'pillow', 'scipy', 'psutil'))


@app.function(image=image, volumes={'/vol': volume}, gpu='L40S', cpu=4, memory=16384, timeout=1800)
def export():
    import gzip
    import json
    import sys
    import numpy as np
    import pandas as pd
    import torch

    campaign = Path('/vol/campaigns/single-answer-mlp64-v1')
    sys.path[:0] = [str(campaign / 'repo/scripts'), str(campaign / 'repo/src')]
    import run_motionbert_vrex as runner
    from cuhkx.clip_graph import ClipGraphReranker, MULTI_COMBINATIONS, SEQUENCE_PERMUTATIONS
    from cuhkx.limu_search import atomic_checkpoint
    root = Path('/vol/refits/trial003-full150')
    progress = json.loads((root / 'progress.json').read_text())
    checkpoint_path = root / 'final_150/latest.pt'
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    epoch = state['epochs_trained']
    assert epoch == progress['epoch'] == 136
    hp = state['provenance']['trial']['hyperparameters']
    assert state['provenance']['trial']['id'] == 2 and state['provenance']['full_data']
    output = Path('/vol/exports/trial003-epoch136')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.8)
    source_tests = json.loads((campaign / 'experiment/tests.json').read_text())
    assert runner.source_hashes() == source_tests['source_sha256']
    test_features = runner.load_features(Path('/vol/run/project'), root, 'test')
    runner.install_for(test_features)
    saved = dict(decoder='shared_category_mist', architecture=state['architecture'],
                 state_dict=state['model_state'], epochs_trained=epoch,
                 skeleton_contract=test_features.skeleton_contract, hyperparameters=hp,
                 provenance=state['provenance'])
    atomic_checkpoint(output / 'weights.pt', saved)
    runner.atomic_json(output / 'hyperparameters.json', hp)
    model = runner.stage._load_saved_shared_head(saved).cuda().eval()
    del state
    rows = runner.detailed_predictions(model, test_features, output / 'model_predictions',
                                       np.zeros(len(test_features.qa_ids), dtype=bool), labeled=False)
    train, test, sample = runner.load_tables(runner.discover_dataset(Path('/vol/run/dataset')))
    assert len(rows) == len(test) == len(sample) == 682
    labels = dict(multi=list(runner.stage.MULTI_COMBINATION_LABELS),
                  sequence=list(runner.stage.SEQUENCE_PERMUTATION_LABELS))
    assert labels['multi'] == [''.join('ABCD'[i] for i in subset) for subset in MULTI_COMBINATIONS]
    assert labels['sequence'] == [''.join('ABCD'[i] for i in order) for order in SEQUENCE_PERMUTATIONS]

    def evidence(predictions):
        result = {}
        for row in predictions:
            if row['category'] == 'multi':
                result[row['qa_id']] = dict(parent_calibrated_opt=np.array(row['membership_logits']),
                                             parent_set_scores=np.array(row['exact_set_scores']))
            elif row['category'] == 'sequence':
                result[row['qa_id']] = dict(parent_perm_scores=np.array(row['permutation_scores']))
            else:
                result[row['qa_id']] = dict(parent_logits=np.array(row['candidate_logits']),
                                             parent_probs=np.array(row['probabilities']))
        return result

    def decode(category, index):
        return labels.get(category, list('ABCD'))[int(index)]

    # Use only the original validation predictions of the selected trial; the
    # full-data model's training predictions must not tune the graph strength.
    heldout_path = campaign / 'experiment/trial_002/selected_diagnostics/predictions.jsonl.gz'
    with gzip.open(heldout_path, 'rt') as stream:
        heldout = [json.loads(line) for line in stream if line.strip()]
    heldout = [row for row in heldout if row['split'] == 'validation']
    assert len(heldout) == 817
    validation = train.set_index('qa_id').loc[[row['qa_id'] for row in heldout]]
    graph = ClipGraphReranker(validation, evidence(heldout))
    grid = []
    for strength in (0., .1, .25, .5, 1., 2., 5., 10.):
        adjusted = graph.rerank(lam=strength)
        correct = [decode(validation.at[q, 'category'], ev['prediction']) == validation.at[q, 'answer']
                   for q, ev in adjusted.items()]
        grid.append(dict(lambda_value=strength, exact_accuracy=float(np.mean(correct)), rows=len(correct)))
    best = max(grid, key=lambda item: (item['exact_accuracy'], -item['lambda_value']))
    runner.atomic_json(output / 'clip_graph_selection.json', dict(grid=grid, selected=best,
        source='trial_002 validation-selected checkpoint predictions, 817 held-out questions',
        caveat='Postprocessing tuning score, not an independent held-out estimate.',
        validation_predictions_sha256=runner.sha256(heldout_path)))
    no_graph = {row['qa_id']: row['predicted_answer'] for row in rows}
    test_evidence = evidence(rows)
    graph = ClipGraphReranker(test.set_index('qa_id'), test_evidence)
    zero = graph.rerank(lam=0.)
    assert all(decode(test.set_index('qa_id').at[q, 'category'], ev['prediction']) == no_graph[q]
               for q, ev in zero.items()), 'Zero-strength graph must preserve base decoding'
    adjusted = graph.rerank(lam=best['lambda_value'])
    with_graph = {q: decode(test.set_index('qa_id').at[q, 'category'], ev['prediction'])
                  for q, ev in adjusted.items()}
    files = {}
    for name, predictions in [('without_clip_graph', no_graph), ('with_clip_graph', with_graph)]:
        destination = output / name
        destination.mkdir(exist_ok=True)
        frame = runner.build_submission(test, sample, predictions)
        errors = runner.validate_frame(frame, test, sample)
        assert not errors, errors
        frame.to_csv(destination / 'test.csv', index=False)
        reread = pd.read_csv(destination / 'test.csv', dtype=str, keep_default_na=False)
        assert not runner.validate_frame(reread, test, sample)
        files[name] = dict(path=str(destination / 'test.csv'), sha256=runner.sha256(destination / 'test.csv'), rows=len(frame))
    changes = [dict(qa_id=q, without_clip_graph=no_graph[q], with_clip_graph=with_graph[q])
               for q in no_graph if no_graph[q] != with_graph[q]]
    pd.DataFrame(changes, columns=['qa_id', 'without_clip_graph', 'with_clip_graph']).to_csv(output / 'changed_predictions.csv', index=False)
    history = [json.loads(line) for line in (root / 'final_150/epoch_metrics.jsonl').read_text().splitlines()]
    runner.atomic_json(output / 'training_statistics_epoch136.json', next(row for row in history if row['epoch'] == epoch))
    summary = dict(epoch=epoch, training_examples=4087, trial=2, hyperparameters=hp,
                   source_checkpoint=str(checkpoint_path), source_checkpoint_sha256=runner.sha256(checkpoint_path),
                   weights_sha256=runner.sha256(output / 'weights.pt'), clip_graph_lambda=best['lambda_value'],
                   graph_validation_tuning_accuracy=best['exact_accuracy'], changed_predictions=len(changes), files=files,
                   note='Inference only; no training or Kaggle upload performed.')
    runner.atomic_json(output / 'manifest.json', summary)
    volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main():
    export.remote()
