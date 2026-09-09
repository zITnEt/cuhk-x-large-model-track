"""Small source/config bundle for a fresh scorer campaign using verified remote inputs."""
import hashlib
import json
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
original = Path('D:/cuhkx-experiments/joint_set_motionbert_vrex')
campaign = 'single-answer-mlp64-v1'
stage = original / campaign
stage.mkdir(exist_ok=True)
experiment = stage / 'experiment'
experiment.mkdir(exist_ok=True)
report = ET.parse(original / 'tests/mlp64-child.xml').getroot()
assert not any(int(s.get('failures', 0)) or int(s.get('errors', 0)) for s in report.iter('testsuite'))
sources = list((repo / 'src').rglob('*.py')) + list((repo / 'scripts').glob('*.py'))
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
tests = json.loads((original / 'tests.json').read_text())
comparison = ET.parse(original / 'tests/mlp64-collectable.xml').getroot()
failures = {f"{case.get('classname')}::{case.get('name')}" for case in comparison.iter('testcase')
            if case.find('failure') is not None or case.find('error') is not None}
new_failures = sorted(failures - set(tests['child_collectable']['failures']))
assert not new_failures, new_failures
tests.update(source_sha256={p.relative_to(repo).as_posix(): sha(p) for p in sorted(sources)},
             passed=True, active_suite_tests=71,
             new_failures=new_failures, scorer_collectable_failures=sorted(failures),
             scorer_test_report='tests/mlp64-child.xml',
             training_gate='User authorized restart with the new scorer; inherited-failure exception remains authorized')
(experiment / 'tests.json').write_text(json.dumps(tests, indent=2))
for name in ('experiment.json', 'search_space.json', 'split_manifest.csv', 'subject_counts.json', 'test_gate_authorization.json'):
    (experiment / name).write_bytes((original / name).read_bytes())
config = json.loads((experiment / 'experiment.json').read_text())
config.update(campaign=campaign, single_choice_scorer='layernorm_mlp64_v1', initialization='fresh_all_trials')
(experiment / 'experiment.json').write_text(json.dumps(config, indent=2))
files = {}
for folder in ('src', 'scripts', 'tests'):
    for p in (repo / folder).rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:
            files['repo/' + p.relative_to(repo).as_posix()] = p
for name in ('pyproject.toml', 'README.md'):
    files['repo/' + name] = repo / name
for p in experiment.iterdir():
    files['experiment/' + p.name] = p
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True).strip()
manifest = {'implementation_commit': commit, 'campaign': campaign, 'files': {}}
with tarfile.open(original / f'{campaign}.tar', 'w') as archive:
    for name, path in files.items():
        manifest['files'][name] = sha(path)
        archive.add(path, arcname=name, recursive=False)
(original / f'{campaign}-manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps({'campaign': campaign, 'commit': commit, 'files': len(files),
                  'bytes': (original / f'{campaign}.tar').stat().st_size}))
