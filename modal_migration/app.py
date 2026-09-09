"""Linux execution adapter around byte-identical tested Windows training sources."""
from pathlib import Path
import modal

CAMPAIGN = 'single-answer-mlp64-v1'
app = modal.App('cuhkx-motionbert-vrex-mlp64')
volume = modal.Volume.from_name('cuhkx-motionbert-vrex', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.5.1', extra_index_url='https://download.pytorch.org/whl/cu121')
         .pip_install('numpy==1.26.4', 'pandas==2.3.3', 'python-dotenv', 'tqdm', 'pyyaml', 'einops', 'pytest', 'pillow', 'scipy', 'psutil'))


@app.function(image=image, volumes={'/vol': volume}, cpu=4, memory=16384, timeout=86400,
              gpu='L40S', retries=3, max_containers=1)
def train():
    import ctypes
    import fcntl
    import hashlib
    import json
    import os
    import subprocess
    import sys
    import tarfile
    import types
    import torch

    original = Path('/vol/run')
    assert (original / 'transfer_verified.json').exists(), 'Verified cached inputs are required'
    root = Path('/vol/campaigns') / CAMPAIGN
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(f'/vol/{CAMPAIGN}-manifest.json').read_text())
    if not (root / 'transfer_verified.json').exists():
        with tarfile.open(f'/vol/{CAMPAIGN}.tar') as archive:
            archive.extractall(root, filter='data')
        for name, expected in manifest['files'].items():
            with (root / name).open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != expected:
                raise ValueError(f'Transfer hash mismatch: {name}')
        (root / 'transfer_verified.json').write_text(json.dumps(manifest))
        volume.commit()
    repo = root / 'repo'
    output = root / 'experiment'
    if not (output / 'motionbert').exists():
        (output / 'motionbert').symlink_to(original / 'experiment/motionbert', target_is_directory=True)
    os.chdir(repo)
    checkpoint_alias = repo / 'D:/cuhkx-experiments/joint_set_motionbert_vrex'
    checkpoint_alias.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint_alias.exists():
        checkpoint_alias.symlink_to(output, target_is_directory=True)
    sys.path[:0] = [str(repo / 'scripts'), str(repo / 'src')]
    import run_motionbert_vrex as runner
    tests = json.loads((output / 'tests.json').read_text())
    assert runner.source_hashes() == tests['source_sha256']
    assert tests['passed'] and not tests['new_failures']
    assert json.loads((output / 'test_gate_authorization.json').read_text())['allow_verified_inherited_failures']
    # A transferred source snapshot has no live Git checkout. Its commit identity
    # is supplied only after the full source and input checksums are verified.
    def snapshot_git(*args):
        if args == ('branch', '--show-current'):
            return runner.BRANCH
        if args == ('status', '--porcelain'):
            assert runner.source_hashes() == tests['source_sha256']
            return ''
        if args == ('rev-parse', 'HEAD'):
            return manifest['implementation_commit']
        raise ValueError(f'Unsupported snapshot git query: {args}')
    runner.git = snapshot_git
    # Replace only OS process controls; all tensor/training operations are intact.
    sys.modules['msvcrt'] = types.SimpleNamespace(
        LK_NBLCK=1, locking=lambda fd, mode, size: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB))
    ctypes.windll = types.SimpleNamespace(kernel32=types.SimpleNamespace(SetThreadExecutionState=lambda flags: None))
    atomic_json = runner.atomic_json
    def durable_json(path, value):
        atomic_json(path, value)
        if Path(path).name == 'progress.json':
            volume.commit()
    runner.atomic_json = durable_json
    if not (root / 'linux-tests-passed.json').exists():
        suite = ['test_single_answer_scorers.py', 'test_motionbert_vrex.py', 'test_joint_multi.py', 'test_hierarchical_head.py',
                 'test_holdout_search.py', 'test_holdout_streaming.py', 'test_holdout_supervision.py', 'test_submission.py']
        # Run before installing the Windows compatibility module in the subprocess.
        subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                        *['tests/' + name for name in suite]], check=True,
                       env={**os.environ, 'PYTHONPATH': str(repo / 'src')})
        atomic_json(root / 'linux-tests-passed.json', {'passed': True, 'suite': suite})
        volume.commit()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.8)
    args = types.SimpleNamespace(output=output, data_project=original / 'project', data_root=original / 'dataset')
    if not (output / 'preflight.json').exists():
        import numpy as np
        with np.load(output / 'motionbert/train_features.npz') as cache:
            recorded_path = json.loads(str(cache['contract'].item()))['checkpoint']
        original_contract = runner.contract
        # The cache records its original Windows location. Verify every semantic
        # field and checksum, while retaining that historical path during relocation.
        runner.contract = lambda checkpoint: {**original_contract(checkpoint), 'checkpoint': recorded_path}
        runner.preflight(args)
        volume.commit()
    latest = output / 'trial_000/latest.pt'
    if latest.exists():
        checkpoint = torch.load(latest, map_location='cpu', weights_only=True)
        print('Resuming this campaign at epoch', checkpoint['epochs_trained'], flush=True)
        del checkpoint
    else:
        print('Starting fresh MLP64 scorer search from epoch 1 on', torch.cuda.get_device_name(), flush=True)
    try:
        runner.run(args)
    finally:
        volume.commit()


@app.local_entrypoint()
def main():
    train.remote()
