"""Train a synthetic scan and grouped K-fold; optionally retain artifacts."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import uproot

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.disco_scan import run_scan
from utils.scan_plots import plot_scan
from utils.supervised_kfold import run_grouped_kfold


def run(base):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(43)
    for role, offset in [('train', 0), ('validation', 1000)]:
        n = 400
        label = np.tile([0, 1], n // 2).astype('i4')
        mass = rng.normal(.8 * label, 1, n).astype('f4')
        angle = rng.uniform(-1, 1, n).astype('f4')
        data = dict(label=label, event=np.repeat(np.arange(n // 2), 2) + offset,
                    period=np.repeat(np.arange(n // 2) % 3, 2).astype('i4'),
                    mass_proxy=(mass + rng.normal(0, .35, n)).astype('f4'),
                    discriminant=rng.normal(.8 * label, 1, n).astype('f4'), mass=mass, angle=angle)
        with uproot.recreate(base / f'{role}.root') as root:
            root.mktree('Tree1', data)
    training = dict(data=dict(train=[str(base / 'train.root')], validation=[str(base / 'validation.root')]),
                    features=['mass_proxy', 'discriminant'], target='label', group_by=['period', 'event'],
                    seeds=[11, 12], epochs=8, batch_size=32,
                    disco={'protected': ['mass', 'angle'], 'mode': 'per_variable', 'weights': [2, 1]})
    config = dict(training=training, run_dir=str(base / 'scan'), lambdas=[0, 1, 10], efficiency=.8,
                  regions={'central': 'abs(mass) < 1', 'forward': 'angle > 0'},
                  strata=['period'], bootstrap_reps=30, bootstrap_seed=7)
    result = run_scan(config)
    saved = json.loads((base / 'scan' / 'scan.json').read_text())
    assert saved == result and len(saved['points']) == 3
    selections = []
    for point in saved['points']:
        path = Path(point['run_dir'])
        with np.load(path / 'splits.npz') as split, np.load(path / 'predictions.npz') as prediction:
            selections.append(prediction['selected'][split['role'] == 'validation'].tobytes())
    assert len(set(selections)) >= 2
    assert len({(p['metrics']['background_retention'], p['worst_abs_R_minus_1']) for p in saved['points']}) >= 2
    for point in saved['points']:
        print('lambda', point['lambda_value'], 'Dmax', point['worst_abs_R_minus_1'],
              'paired bootstrap', point['comparison']['worst']['bootstrap'],
              'seed summary', point['seed_summary']['worst_abs_R_minus_1'], 'KS', point['ks'])
    assert all((base / 'scan' / f'{name}.{ext}').is_file()
               for name in ('pareto', 'ks_by_variable') for ext in ('png', 'pdf'))
    legacy = deepcopy(saved)
    for point in legacy['points']:
        point['comparison'].pop('worst', None)
    plot_scan(legacy, base / 'legacy_plots')
    fold_config = deepcopy(training)
    fold_config['data'].pop('validation')
    fold_config.update(run_dir=str(base / 'kfold'), seeds=[11], working_point={'efficiency': .8})
    fold_config['disco']['lambda'] = .1
    folds = run_grouped_kfold(fold_config, folds=3)
    with np.load(base / 'kfold' / 'oof_predictions.npz') as oof:
        assert np.all(oof['fold'] >= 0) and len(oof['fold']) == folds['eligible_rows']
    print('K-fold OOF:', folds['eligible_rows'], 'rows;', len(folds['folds']), 'folds; metrics:', folds['metrics'])
    print('PASS: synthetic scan, seed stability, paired CI, automatic and legacy plots, grouped K-fold:', base)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', help='new directory to retain the synthetic artifacts')
    args = parser.parse_args()
    if args.output:
        run(args.output)
    else:
        with tempfile.TemporaryDirectory(prefix='deeplpa-report-') as temp:
            run(Path(temp) / 'demo')
