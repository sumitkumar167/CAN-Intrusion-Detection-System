"""Validate each recording and save counts and timestamp coverage."""
import argparse
import csv
import json
from pathlib import Path
from data import FILES, validate

parser = argparse.ArgumentParser()
parser.add_argument('--data-dir', required=True, type=Path)
parser.add_argument('--output-dir', type=Path, default=Path('results'))
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
rows = []
for name, filename in FILES.items():
    path = args.data_dir / filename
    counts, times = validate(path)
    row = {'recording': name, **counts, **times}
    rows.append(row)
    print(name, json.dumps(row, sort_keys=True))
keys = sorted(set().union(*(r.keys() for r in rows)))
with (args.output_dir / 'validation.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader(); writer.writerows(rows)
print('Saved', args.output_dir / 'validation.csv')
