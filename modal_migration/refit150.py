"""Fresh full-data 150-epoch refit of human trial 3, preserving the stopped search."""
from pathlib import Path
import modal

volume = modal.Volume.from_name('cuhkx-motionbert-vrex')
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.5.1', extra_index_url='https://download.pytorch.org/whl/cu121')
         .pip_install('numpy==1.26.4', 'pandas==2.3.3', 'python-dotenv', 'tqdm', 'pyyaml', 'einops', 'pytest', 'pillow', 'scipy', 'psutil'))

app = modal.App('cuhkx-motionbert-trial3-refit150')
DEADLINE = '2026-09-09T20:58:41+00:00'


@app.function(image=image, volumes={'/vol': volume}, gpu='L40S', cpu=4, memory=16384,
              timeout=10800, retries=2, max_containers=1)
def train():
    import gc
    import json
    import os
    import sys
    import threading
    import types
    from datetime import datetime
    import numpy as np
    import torch

    cutoff = datetime.fromisoformat(DEADLINE)
    if datetime.now(cutoff.tzinfo) >= cutoff:
        return {'status': 'stopped_at_user_deadline'}
    # Enforce the existing spending cutoff even if the desktop is disconnected.
    timer = threading.Timer((cutoff - datetime.now(cutoff.tzinfo)).total_seconds(), lambda: os._exit(0))
    timer.daemon = True
    timer.start()
    original = Path('/vol/run')
    campaign = Path('/vol/campaigns/single-answer-mlp64-v1')
    search = campaign / 'experiment'
    repo = campaign / 'repo'
    output = Path('/vol/refits/trial003-full150')
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(repo)
    sys.path[:0] = [str(repo / 'scripts'), str(repo / 'src')]
    import run_motionbert_vrex as runner
    tests = json.loads((search / 'tests.json').read_text())
    assert runner.source_hashes() == tests['source_sha256']
    assert json.loads((campaign / 'linux-tests-passed.json').read_text())['passed']
    selected = json.loads((search / 'trial_002/result.json').read_text())
    assert selected['trial']['id'] == 2
    manifest = json.loads((campaign / 'transfer_verified.json').read_text())
    runner.git = lambda *args: manifest['implementation_commit'] if args == ('rev-parse', 'HEAD') else (_ for _ in ()).throw(ValueError(args))
    config = json.loads((search / 'experiment.json').read_text())
    config.update(final_epochs=150, initialization='fresh', selected_trial=2,
                  training_questions=4087, validation_questions=0, shutdown_deadline=DEADLINE)
    atomic_json = runner.atomic_json
    def persist(path, value):
        atomic_json(path, value)
        if Path(path).name == 'progress.json':
            volume.commit()
    runner.atomic_json = persist
    if (output / 'experiment.json').exists():
        assert json.loads((output / 'experiment.json').read_text()) == config
    else:
        atomic_json(output / 'experiment.json', config)
        atomic_json(output / 'selected_search_result.json', selected)
        # Same tested source, inputs and preflight. The refit epoch count belongs
        # to this separate experiment/provenance, not the original search.
        (output / 'preflight.json').write_bytes((search / 'preflight.json').read_bytes())
        (output / 'motionbert').symlink_to(search / 'motionbert', target_is_directory=True)
        (output / 'final_150').mkdir()
        # Compatibility alias for the immutable runner's full-data output name.
        (output / 'final_200').symlink_to(output / 'final_150', target_is_directory=True)
        volume.commit()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.8)
    args = types.SimpleNamespace(output=output, data_project=original / 'project', data_root=original / 'dataset')
    features = runner.load_features(args.data_project, output)
    runner.install_for(features)
    features = runner.attach_labels(features, args)
    assert len(features.qa_ids) == 4087
    print('Full-data refit: trial_002 hyperparameters, 4087 examples, 150 epochs; fresh unless resuming this refit.', flush=True)
    final = runner.run_trial(args, config, features, np.zeros(len(features.qa_ids), dtype=bool), selected['trial'], full=True)
    final['label'] = 'final full-data epoch-150 checkpoint'
    atomic_json(output / 'final_150/result.json', final)
    history = [json.loads(line) for line in (output / 'final_150/epoch_metrics.jsonl').read_text().splitlines()]
    final_stats = history[-1]
    statistics = dict(
        status='complete', epochs=150, training_examples=4087, validation_examples=0,
        hyperparameters=selected['trial']['hyperparameters'],
        original_holdout_validation=selected['validation'],
        original_holdout_category_report=selected['report'],
        final_training_metrics=final_stats['train'],
        final_training_category_report=final_stats['train_eval_report'],
        final_emotion_statistics=final_stats['emotion'],
        total_epoch_seconds=sum(x['epoch_seconds'] for x in history),
        checkpoint=final['checkpoint'], checkpoint_sha256=final['checkpoint_sha256'],
        caveat='Full-data refit metrics are training-set metrics, not a new held-out evaluation.')
    atomic_json(output / 'statistics.json', statistics)
    summary = ['# Trial 3: 150-epoch full-data refit', '',
               'Training examples: 4,087. Epochs: 150. Initialization: fresh.', '',
               statistics['caveat'], '',
               '| Category | Final training accuracy |', '|---|---|']
    summary += [f"| {k} | {v['validation_exact_accuracy']:.2%} |" for k,v in final_stats['train_eval_report'].items()]
    summary += ['', 'Full statistics and hyperparameters: statistics.json.',
                'Per-epoch metrics: final_150/epoch_metrics.jsonl.',
                'Confusions, per-subject Emotion statistics and predictions: final_150/selected_diagnostics/.']
    (output / 'statistics.md').write_text('\n'.join(summary))
    del features
    gc.collect()
    torch.cuda.empty_cache()
    test = runner.load_features(args.data_project, output, 'test')
    runner.install_for(test)
    model = runner.stage._load_saved_shared_head(torch.load(final['checkpoint'], map_location='cpu', weights_only=True)).cuda()
    rows = runner.detailed_predictions(model, test, output / 'submission', np.zeros(len(test.qa_ids), dtype=bool), labeled=False)
    _, table, sample = runner.load_tables(runner.discover_dataset(args.data_root))
    submission = runner.build_submission(table, sample, {row['qa_id']: row['predicted_answer'] for row in rows})
    assert not runner.validate_frame(submission, table, sample)
    submission.to_csv(output / 'submission/submission.csv', index=False)
    persist(output / 'progress.json', dict(phase='complete', epochs=150, statistics=str(output / 'statistics.json'),
            submission=str(output / 'submission/submission.csv'), updated_at=runner.timestamp()))
    timer.cancel()
    return statistics
