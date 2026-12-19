"""Run a synthetic validation-only DisCo scan on CPU."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import uproot

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.disco_scan import run_scan


def run():
    with tempfile.TemporaryDirectory(prefix='deeplpa-scan-') as tmp:
        base = Path(tmp)
        rng = np.random.default_rng(43)
        for role, offset in [('train', 0), ('validation', 1000)]:
            n = 160
            labels = np.arange(n) % 2
            values = {'label': labels, 'event': np.arange(n) + offset,
                      'period': np.arange(n) % 3, 'feature': rng.normal(labels, 1).astype('f4'),
                      'mass': rng.normal(0, 1, n).astype('f4')}
            with uproot.recreate(base/f'{role}.root') as root:
                root.mktree('Tree1', values)
        config = dict(training=dict(data=dict(train=[str(base/'train.root')], validation=[str(base/'validation.root')]),
                                    features=['feature'], target='label', group_by=['event'], seeds=[11, 12],
                                    epochs=2, batch_size=32, disco={'protected': ['mass']}),
                      run_dir=str(base/'scan'), lambdas=[0, .1], efficiency=.8,
                      regions={'central': 'abs(mass) < 1'}, strata=['period'], bootstrap_reps=10, bootstrap_seed=7)
        result = run_scan(config)
        assert len(result['points']) == 2 and (base/'scan'/'scan.csv').is_file()
        print('PASS: validation-only DisCo scan, two lambdas and two seeds')


if __name__ == '__main__':
    run()
