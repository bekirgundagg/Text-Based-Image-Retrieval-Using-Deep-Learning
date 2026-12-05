"""Validate final C galleries, recall arithmetic and collected row counts (no GPU)."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    files = list((ROOT/'person_c/results').glob('*.json'))
    assert len(files) == 10, f'Expected 10 C results, got {len(files)}'
    by_dataset = {}
    for path in files:
        r = json.loads(path.read_text())
        ds = r['dataset']
        expected = {'cub200': 5794, 'flowers102': 1228}[ds]
        assert r['n_images'] == r['n_captions'] == expected, path
        by_dataset.setdefault(ds, []).append(r['model'])
        m = r['metrics']
        recalls = []
        for direction in ['t2i', 'i2t']:
            values = [m[f'{direction}_r{k}'] for k in [1,5,10]]
            assert all(math.isfinite(x) and 0 <= x <= 100 for x in values), path
            assert values == sorted(values), path
            recalls.extend(values)
        assert math.isclose(sum(recalls), m['rsum'], abs_tol=1e-6), path
        if 'best_epoch' in r:
            assert r['best_epoch'] > 0, path
    for models in by_dataset.values():
        assert len(models) == len(set(models)) == 5
    with (ROOT/'results/unified_results.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 22
    assert {p: sum(r['part'] == p for r in rows) for p in 'ABC'} == {'A':8,'B':4,'C':10}
    assert (ROOT/'results/unified_results.md').read_text().strip() in (ROOT/'README.md').read_text()
    for path in ROOT.rglob('*.py'):
        compile(path.read_bytes(), str(path), 'exec')
    nb = json.loads((ROOT/'person_c_demo.ipynb').read_text())
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'notebook cell {i}', 'exec')
    print('PASS: 10 final C results, full galleries, valid recalls/rSum, 22 unified rows, README and Python/notebook syntax.')

if __name__ == '__main__':
    main()
