import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import uproot

from examples.supervised_wp_cpu_demo import sample, write_root
from main import train_supervised
from utils.supervised import infer_supervised, verify_supervised_run


class SupervisedRoles(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)

    def fixture(self, base, with_tags=False):
        mapping = base/'map.json'
        mapping.write_text(json.dumps([dict(source=1,tag=1,role='train'),dict(source=1,tag=2,role='eval_only')]))
        paths = {}
        for i, name in enumerate(('train','validation','test','reference')):
            d = sample(i*500, 32)
            d['keep'] = np.arange(32)<24
            if i == 0 or with_tags:
                d['tag'] = 1 + (np.arange(32)>=16).astype(int)
                d['source'] = np.ones(32,dtype=int)
            if name=='reference': d['label'][:] = 1
            paths[name] = [write_root(base/f'{name}.root',d)]
        wp = dict(efficiency=.9,files=paths.pop('reference'))
        return dict(data=paths,tree_name='Events',target='label',features=['x','y'],group_by=['event'],
                    run_dir=str(self.base/'run'),epochs=1,working_point=wp,seeds=[3,5],
                    selection=dict(train='tag == 1',eval_only='tag == 2',exclude='tag == 0'),
                    audit=dict(group_by=['tag'],forbid=['tag == 2'],mapping=dict(file=str(mapping),source='source',tag='tag')),
                    diagnostics=dict(roles=['eval_only'],variable='tag',bins=[0,3],regions={'held':'tag == 2'}))

    def test_external_tags_ignored(self):
        result = train_supervised(self.fixture(self.base,True))
        self.assertEqual(result['counts'],dict(train=16,eval_only=16,validation=32,test=32,calibrate=32))
        self.assertEqual(result['working_point']['reference_count'],32)

    def test_common_is_final_gate(self):
        cfg = self.fixture(self.base)
        cfg['selection']['common']='keep == 1'
        result = train_supervised(cfg)
        self.assertEqual(result['counts'],dict(train=16,eval_only=8,validation=24,test=24,calibrate=24,exclude=32))
        report = json.loads((self.base/'run/audit.json').read_text())
        self.assertEqual(sum(r['count'] for r in report['before']),32)

    def test_fingerprints_and_offline(self):
        run = self.base/'run'
        with TemporaryDirectory() as d:
            cfg = self.fixture(Path(d))
            result = train_supervised(cfg)
            self.assertEqual(result['working_point']['reference_count'],32)
            info = verify_supervised_run(run)
            self.assertEqual([r['role'] for r in info['input_fingerprints']],['train','validation','test','calibrate','mapping'])
            original = (run/'splits.npz').read_bytes()
            path = Path(cfg['data']['test'][0])
            with uproot.open(path) as root: fields = root['Events'].arrays(library='np',how=dict)
            fields['x'][0] += .25
            with uproot.recreate(path) as root: root.mktree('Events',fields)
            self.assertEqual(original,(run/'splits.npz').read_bytes())
            with self.assertRaisesRegex(ValueError,'test fingerprint.*test.root'): verify_supervised_run(run)
        fields = sample(600,32)
        new = write_root(self.base/'new.root',{k:fields[k] for k in ('x','y')})
        infer_supervised(run,[new],self.base/'new_output.root')
        for relative in ['seed_5/model.pt','scaler.npz']:
            asset = run/relative
            original = asset.read_bytes()
            asset.write_bytes(b'bad artifact')
            with self.assertRaisesRegex(ValueError,relative): infer_supervised(run,[new],self.base/'reject.root')
            asset.write_bytes(original)
