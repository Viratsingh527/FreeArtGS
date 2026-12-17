"""Shared paths and selection for our eleven FreeArtGS examples."""
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

REPO = Path(__file__).resolve().parents[1]
METHOD = REPO.parent
ROOT = METHOD.parents[1]
INPUT_ROOT = ROOT / 'datasets/our/freeartgs'
CONFIG_ROOT = Path(__file__).resolve().parent / 'configs/our'
STAGES = ('prepare', 'preprocess', 'tracking', 'icp', 'parts', 'blend', 'train', 'export')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def samples():
    with (INPUT_ROOT / 'samples.tsv').open(newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    if len(rows) != 11 or len({row['sample_id'] for row in rows}) != 11:
        raise ValueError('Expected eleven distinct prepared assets in FreeArtGS samples.tsv')
    for row in rows:
        expected = INPUT_ROOT / 'examples' / row['object_name']
        if Path(row['example_dir']).resolve() != expected.resolve() or not expected.is_dir():
            raise ValueError('Invalid example path: ' + row['sample_id'])
        if not (CONFIG_ROOT / (row['object_name'] + '.yaml')).is_file():
            raise ValueError('Missing runner config: ' + row['object_name'])
    return rows


def select_samples(names=''):
    rows = samples()
    if not names or names == 'all':
        return rows
    selected = []
    for name in names.split(','):
        matches = [row for row in rows if name in (row['sample_id'], row['object_name'])]
        if len(matches) != 1:
            raise ValueError(f'Unknown selected asset {name!r}; use one of the eleven FreeArtGS samples')
        if matches[0] not in selected:
            selected.append(matches[0])
    return selected
