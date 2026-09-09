"""Append-only content-addressed checkpoint archive and searchable JSON catalog."""
import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path('C:/Users/User/Desktop/cuhk-x-large-model-track')
DEST = Path('D:/cuhkx-model-registry')
ROOTS = [PROJECT / 'artifacts', PROJECT / 'scratch',
         Path('C:/Users/User/Desktop/cuhkx-clip-graph/artifacts'),
         Path('C:/Users/User/.codex/worktrees/b142/cuhk-x-large-model-track/artifacts'),
         Path('D:/cuhkx-experiments'), DEST / 'modal-downloads']
WEIGHTS = {'.pt', '.pth', '.ckpt', '.safetensors', '.bin', '.pkl', '.joblib'}
EXCLUDE = {'.git', '.venv', 'modal_sdk', '__pycache__', 'node_modules', 'parent-test-baseline', 'recordings'}


def discover():
    found = {}
    errors = []
    for root in ROOTS:
        if not root.exists():
            continue
        for base, dirs, names in os.walk(root, onerror=lambda e: errors.append(str(e))):
            dirs[:] = [d for d in dirs if d not in EXCLUDE and 'pytest' not in d
                       and 'tests' not in d and not d.startswith('test_')]
            for name in names:
                p = Path(base) / name
                is_weight = p.suffix.lower() in WEIGHTS
                is_metadata = p.suffix.lower() in {'.json', '.yaml', '.yml', '.toml'} and any(
                    word in name.lower() for word in ('config', 'manifest', 'result', 'hyperparam', 'experiment', 'search_space', 'provenance'))
                if is_weight or is_metadata:
                    found[str(p.resolve())] = 'weights' if is_weight else 'metadata'
    return found, errors


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def plain(value, depth=0):
    if depth > 12:
        return '<nested metadata>'
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): plain(v, depth + 1) for k, v in value.items()
                if str(k) not in {'state_dict', 'model_state', 'best_state', 'optimizer_state',
                                  'rng_state', 'cuda_rng_states', 'action_change_state', 'best_action_change_state'}
                and not hasattr(v, 'shape')}
    if isinstance(value, (list, tuple)) and len(value) <= 100:
        return [plain(v, depth + 1) for v in value if not hasattr(v, 'shape')]
    return str(type(value).__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scan-only', action='store_true')
    args = parser.parse_args()
    found, errors = discover()
    total = sum(Path(p).stat().st_size for p in found)
    print(json.dumps({'files': len(found), 'weights': sum(v == 'weights' for v in found.values()),
                      'source_gb': round(total / 1e9, 2), 'scan_errors': errors}), flush=True)
    if args.scan_only:
        return
    DEST.mkdir(exist_ok=True)
    blobs = DEST / 'blobs'
    blobs.mkdir(exist_ok=True)
    snapshots = DEST / 'snapshots'
    snapshots.mkdir(exist_ok=True)
    current = DEST / 'registry.json'
    previous = json.loads(current.read_text())['files'] if current.exists() else []
    lookup = {v['source']: v for v in previous}
    records = []
    import torch
    for index, (name, kind) in enumerate(sorted(found.items())):
        source = Path(name)
        stat = source.stat()
        old = lookup.get(name)
        if old and old['size'] == stat.st_size and old['mtime_ns'] == stat.st_mtime_ns and Path(old['archive']).exists():
            records.append(old)
            continue
        sha = digest(source)
        archived = blobs / (sha + source.suffix.lower())
        if not archived.exists():
            if shutil.disk_usage(DEST).free < stat.st_size + 5 * 1024**3:
                raise OSError('Insufficient space to preserve remaining models safely')
            temporary = archived.with_suffix(archived.suffix + '.tmp')
            shutil.copyfile(source, temporary)
            if digest(temporary) != sha:
                temporary.unlink()
                raise ValueError(f'Source changed during copy: {source}')
            temporary.replace(archived)
        record = dict(source=name, kind=kind, size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                      sha256=sha, archive=str(archived))
        try:
            if kind == 'metadata' and source.suffix == '.json':
                record['metadata'] = json.loads(archived.read_text(encoding='utf-8-sig'))
            elif kind == 'weights' and source.suffix in {'.pt', '.pth', '.ckpt'}:
                # Restricted loading only; never enable arbitrary pickle execution.
                data = torch.load(archived, map_location='cpu', weights_only=True)
                if isinstance(data, dict):
                    keys = ('format_version', 'architecture', 'hyperparameters', 'provenance', 'config',
                            'args', 'hparams', 'epochs_trained', 'best_epoch', 'heads', 'vrex',
                            'imu_encoder', 'skeleton_encoder', 'decoder')
                    record['embedded_metadata'] = plain({k: data[k] for k in keys if k in data})
                del data
        except Exception as e:
            record['metadata_extraction_note'] = str(e)[:500]
        records.append(record)
        if index % 25 == 0:
            print(f'Preserved {index + 1}/{len(found)} files', flush=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    catalog = dict(created_at=stamp, roots=[str(p) for p in ROOTS], scan_errors=errors,
                   policy='Never delete archived blobs or prior snapshots. Refresh to retain new checkpoint versions.',
                   exclusions='Synthetic pytest fixtures, packages, datasets and feature arrays are excluded.',
                   files=records)
    serialized = json.dumps(catalog, indent=2, ensure_ascii=False)
    (snapshots / f'{stamp}.json').write_text(serialized, encoding='utf-8')
    temp = current.with_suffix('.tmp')
    temp.write_text(serialized, encoding='utf-8')
    temp.replace(current)
    weights = [r for r in records if r['kind'] == 'weights']
    lines = ['# Preserved model registry', '', f'Updated: {stamp}', '',
             f'{len(weights)} checkpoint paths, {len(records)} total files. Full metadata: [registry.json](registry.json).', '',
             'Weights are stored in `blobs/`, deduplicated by SHA-256. Prior catalog snapshots and blobs are retained.', '',
             '| Original checkpoint | Archived weights |', '|---|---|']
    lines += [f'| {r["source"]} | [weights](blobs/{Path(r["archive"]).name}) |' for r in weights]
    (DEST / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'registry': str(current), 'weights': len(weights), 'files': len(records),
                      'unique_weight_blobs': len({r['sha256'] for r in weights})}), flush=True)


if __name__ == '__main__':
    main()
