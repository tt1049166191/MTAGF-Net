"""Prepare Mask30, refit MTAGF-Net or check the released forecasts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .forecast import MAIN, MODELS, ROOT, Forecast
from .mask30 import prepare

INDEX = MODELS / 'common/index'
PEOPLE = json.loads((MAIN / 'src/config.json').read_text(encoding='utf8'))['participants']


def table(filename):
    with (INDEX / filename).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check_counts(cache, test):
    expected = {(r['patient'], int(r['horizon_min'])): r for r in table('ohiot1dm.csv')}
    counts = {}
    for part in (['train', 'test'] if test else ['train']):
        for patient in PEOPLE:
            with np.load(cache / f'{patient}-{part}.npz') as data:
                mask = data['valid']
                for h in [30, 60]:
                    if mask[:, h//5-1].sum() != int(expected[patient, h][part+'_windows']):
                        raise ValueError(f'Unexpected {part} count: {patient}, {h} min')
                for key in (['initial', 'validation', 'fit', 'calibration', 'sensitivity', 'valid']
                            if part == 'train' else ['valid']):
                    counts[part, key] = counts.get((part, key), 0) + data[key][:, [5, 11]].sum(0)
    for r in table('mask30_splits.csv'):
        if r['file'] == 'test' and not test:
            continue
        np.testing.assert_array_equal(counts[r['file'], r['mask']], [int(r['n30']), int(r['n60'])])
    print('Verified Mask30 window counts.')


@torch.inference_mode()
def evaluate(cache, names, seeds, replay, fitted):
    if replay and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for --replay. Omit it for CPU inference.')
    refs = {(r['experiment'], int(r['horizon_min']), int(r['seed'])): float(r['rmse_mg_dl'])
            for r in table('experiments.csv')}
    worst = 0.
    for name in names:
        for h in (30, 60):
            step = h//5 - 1
            result = {s: [] for s in seeds}
            for patient in PEOPLE:
                with np.load(cache / f'{patient}-test.npz') as d:
                    use = d['valid'][:, step]
                    target = d['y'][use, step].astype(np.float64)
                    def get(k):
                        return torch.from_numpy(d[k][use])
                    x = (get('last'), tuple(get(k) for k in 'GIM'),
                         tuple(get('cp'+k) for k in 'GIM'), get('trajectory'))
                for seed in seeds:
                    model = Forecast(patient, h, seed, name=name, fitted=fitted)
                    pred = model(*x, replay=replay).numpy()
                    if not np.isfinite(pred).all() or pred.shape != target.shape:
                        raise ValueError('Invalid forecasts')
                    result[seed].append(np.sqrt(np.mean((pred-target)**2)))
            for seed in seeds:
                score = np.mean(result[seed])
                gap = score - refs[name, h, seed]
                worst = max(worst, abs(gap))
                print(f'{name} {h} min seed {seed} RMSE {score:.8f} difference {gap:+.8f}', flush=True)
    if replay and fitted is None and worst > 1e-4:
        raise ValueError(f'Check feature generation, software and precision. Max difference {worst:.8f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for cmd in ('prepare', 'train', 'evaluate'):
        p = sub.add_parser(cmd)
        p.add_argument('--cache', type=Path, required=True)
        if cmd == 'prepare':
            p.add_argument('--xml', type=Path, required=True)
            p.add_argument('--include-test', action='store_true')
            continue
        p.add_argument('--seeds', type=int, nargs='+', choices=[42, 43, 44], default=[42, 43, 44])
        p.add_argument('--fitted', type=Path, required=cmd == 'train')
        if cmd == 'train':
            p.add_argument('--smoke', action='store_true', help='One batch per module, for testing only')
        else:
            p.add_argument('--replay', action='store_true')
            p.add_argument('--model', choices=['MTAGF-Net', 'MTAGF-Net-P', 'table10', 'table9'], default='MTAGF-Net')
    a = parser.parse_args()
    for arg in ('cache', 'fitted', 'xml'):
        directory = getattr(a, arg, None)
        if directory is not None and directory.resolve().is_relative_to(ROOT):
            parser.error('Use directories outside the repository for data, caches and local fits.')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    if a.command == 'prepare':
        for pid in PEOPLE:
            prepare(a.xml, a.cache, pid, a.include_test)
        check_counts(a.cache, a.include_test)
    elif a.command == 'train':
        from .train import fit
        check_counts(a.cache, False)
        fit(a.cache, a.fitted, a.seeds, a.smoke, PEOPLE, table('training_schedule.csv'))
    else:
        check_counts(a.cache, True)
        names = ([a.model] if a.model not in ('table10', 'table9') else
                 list(dict.fromkeys(r['experiment'] for r in table('table10_directions.csv'))))
        evaluate(a.cache, names, a.seeds, a.replay, a.fitted)


if __name__ == '__main__':
    main()
