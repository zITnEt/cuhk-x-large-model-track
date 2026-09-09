"""Package only the immutable tested sources, cached inputs and saved experiment."""
import hashlib
import json
import tarfile
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
project = repo.parents[1]
output = Path('D:/cuhkx-experiments/joint_set_motionbert_vrex')
files = {}
for folder in ('src', 'scripts', 'tests'):
    for p in (repo / folder).rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:
            files['repo/' + p.relative_to(repo).as_posix()] = p
for name in ('pyproject.toml', 'README.md'):
    files['repo/' + name] = repo / name
for split in ('train', 'test'):
    name = f'artifacts/features/stage2_{split}_hierarchical_aux12_v2.npz'
    files['project/' + name] = project / name
campaign = project / 'artifacts/models/format31_holdout_20260907'
files['project/artifacts/models/format31_holdout_20260907/manifest.json'] = campaign / 'manifest.json'
# Preserve the exact normalized training banks as well as original archives.
for p in (campaign / 'streaming_cache').rglob('*.npy'):
    files['project/' + p.relative_to(project).as_posix()] = p
for p in output.glob('*.json'):
    files['experiment/' + p.name] = p
for p in output.glob('*.csv'):
    files['experiment/' + p.name] = p
for p in (output / 'motionbert').glob('*'):
    if p.is_file():
        files['experiment/motionbert/' + p.name] = p
files['experiment/motionbert/checkpoint/latest_epoch.bin'] = output / 'motionbert/checkpoint/latest_epoch.bin'
for p in (output / 'trial_000').rglob('*'):
    if p.is_file() and '.tmp' not in p.name:
        files['experiment/' + p.relative_to(output).as_posix()] = p
for relative in ('raw/Training/training_qa.csv', 'raw/Testing/test_qa.csv', 'raw/Testing/sample_submission.csv'):
    files['dataset/' + relative] = Path('D:/datasets/cuhk-x-large-model-track') / relative
manifest = {'implementation_commit': '7045176bbe959e7b50b8a8dc0c75738467996e24', 'files': {}}
destination = output / 'modal-transfer.tar'
with tarfile.open(destination, 'w') as archive:
    for name, p in files.items():
        with p.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        manifest['files'][name] = digest
        archive.add(p, arcname=name, recursive=False)
manifest_path = output / 'modal-transfer-manifest.json'
manifest_path.write_text(json.dumps(manifest, indent=2))
print(json.dumps({'archive': str(destination), 'bytes': destination.stat().st_size, 'files': len(files)}))
