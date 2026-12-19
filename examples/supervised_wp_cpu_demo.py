"""Run `python examples/supervised_wp_cpu_demo.py` from the project root.

The demo creates temporary labeled inputs and a feature-only replay sample.
Use --workdir NEW_PATH to keep outputs. Inside that directory, training is
`python /path/to/main.py --config config.json`; replay from the project root:
`python -m utils.supervised --run_dir DIR/run --files DIR/blind.root --output DIR/new.root`.
For an external labeled reference set working_point.files to a file list;
otherwise the validation targets define the inclusive threshold. For a fixed
cut replace working_point with threshold (default 0.5).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import uproot

PROJECT = Path(__file__).resolve().parents[1]


def sample(start=0, n=256):
    rng = np.random.default_rng(17+start)
    group = np.arange(n)//2
    label = group%2
    return dict(x=rng.normal(size=n)+label, y=rng.normal(size=n), label=label, event=2**55+start+group,
                period=(group//2)%2, mass=rng.random(n), weight=np.where(group%5==0,-.5,1.), scale=np.ones(n))


def write_root(path, fields):
    with uproot.create(path) as out:
        out.mktree('Events', fields)
    return str(path)


def demo(base):
    write_root(base/'training.root', sample())
    test = sample(500,128)
    write_root(base/'test.root', test)
    write_root(base/'blind.root', {k:test[k] for k in ('x','y')})
    (base/'config.json').write_text((PROJECT/'examples/supervised_wp.example.json').read_text())
    subprocess.run([sys.executable,str(PROJECT/'main.py'),'--config','config.json'],cwd=base,check=True)
    subprocess.run([sys.executable,'-m','utils.supervised','--run_dir',str(base/'run'),
                    '--files',str(base/'blind.root'),'--output',str(base/'replay.root')],cwd=PROJECT,check=True)
    with np.load(base/'run/predictions.npz') as pred, uproot.open(base/'replay.root') as replay:
        for key in ('score','selected'):
            np.testing.assert_array_equal(pred[key][-128:],replay['Events']['supervised_'+key].array(library='np'))
    report = json.loads((base/'run/diagnostics.json').read_text())
    assert len(report['rows'])==4
    print('PASS: 2 seeds, validation WP, 128 unlabeled replay rows, 4 diagnostic groups')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir',type=Path)
    args = parser.parse_args()
    if args.workdir:
        args.workdir.mkdir(parents=True)
        demo(args.workdir.resolve())
    else:
        with TemporaryDirectory() as d: demo(Path(d))
