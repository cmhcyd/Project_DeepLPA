"""Exercise both CLI entry points on synthetic TTrees, without truth labels."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import awkward as ak
import numpy as np
import uproot

PROJECT = Path(__file__).resolve().parents[1]


def sample(path, offset, selected=True):
    i = np.arange(48, dtype=np.int64)
    fields = {
        'run_id': np.full(len(i), 7, dtype=np.int32),
        'evt_id': i + offset + 2**54,
        'feat_0': (np.cos(i) + offset / 40).astype('f4'),
        'tracks': ak.Array([[float(j + k) for k in range(j % 4)] for j in range(len(i))]),
    }
    if selected:
        fields.update(mass_a=np.resize([1.5, 0.25, 1.5, 2.75, 0.75, 2.25], len(i)),
                      mass_b=np.full(len(i), 1.5))
    with uproot.recreate(path) as root:
        root.mktree('Tree1', fields)
        root.mktree('meta', {'offset': np.array([offset])})
    return str(path)


def fixture(base):
    cfg = json.loads((PROJECT/'examples/cwola_config.example.json').read_text())
    cfg['data']['train_files'] = [sample(base/'a.root', 0), sample(base/'b.root', 24)]
    cfg['data']['eval_sets'] = {'external': [sample(base/'external.root', 120)]}
    cfg['output'] = {'run_dir': str(base/'run'), 'output_root': str(base/'oof.root')}
    return cfg


def main():
    with TemporaryDirectory() as temp:
        base = Path(temp)
        cfg = fixture(base)
        path = base/'config.json'
        path.write_text(json.dumps(cfg))
        cli = [sys.executable, '-m', 'cwola.cli']
        env = dict(os.environ, OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
        subprocess.run(cli + ['train', '--config', str(path)], cwd=PROJECT, env=env, check=True)
        run = base/'run'
        external = cfg['data']['eval_sets']['external'][0]
        subprocess.run(cli + ['infer', '--run_dir', str(run), '--files', external,
                              '--output_root', str(base/'independent.root')], cwd=PROJECT, env=env, check=True)
        with uproot.open(base/'oof.root') as output, uproot.open(base/'a.root') as original:
            tree = output['Tree1']
            assert tree.classname == 'TTree'
            assert set(tree.keys()) - set(original['Tree1'].keys()) == {'cwola_score', 'mixture_id', 'cwola_fold'}
            scores, folds, mixtures = [tree[k].array(library='np') for k in ('cwola_score', 'cwola_fold', 'mixture_id')]
            assert scores.dtype == np.float32 and folds.dtype == mixtures.dtype == np.int32
            assert np.all((scores >= 0) & (scores <= 1))
            np.testing.assert_array_equal(mixtures, np.tile([1, 0, 1, 0, -1, -1], 16))
            np.testing.assert_array_equal(folds[24:48], folds[48:72])
            np.testing.assert_array_equal(folds == -1, mixtures == -1)
            assert set(folds) == {-1, 0, 1}
            for branch in original['Tree1'].keys():
                expected = uproot.concatenate({p: 'Tree1' for p in cfg['data']['train_files']}, [branch])[branch]
                assert ak.to_list(tree[branch].array()) == ak.to_list(expected)
        with uproot.open(run/'eval_external.root') as automatic, uproot.open(base/'independent.root') as independent:
            for k in ('cwola_score', 'mixture_id', 'cwola_fold'):
                np.testing.assert_array_equal(automatic['Tree1'][k].array(library='np'), independent['Tree1'][k].array(library='np'))
            assert np.all(independent['Tree1']['cwola_fold'].array(library='np') == -1)
        assert json.loads((run/'eval_external.json').read_text())['mixture_auc'] is not None
        print('PASS: 96 ordered entries, 64 OOF, 32 ensemble, 48 external')


if __name__ == '__main__':
    main()
