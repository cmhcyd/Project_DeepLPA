"""Synthetic, massless three-body coordinates with a hidden selection pattern."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import uproot


def sample(path, start):
    # Keep complete 2x2 blocks inside s12 + s23 < 1, so both marginals stay flat.
    i,j,label = np.indices((8,8,2,96))[:3].reshape(3,-1)
    keep = i//2 + j//2 < 4
    i,j,label = (a[keep] for a in (i,j,label))
    # Independent Bernoulli trials avoid anticorrelated train/test cell counts.
    rng = np.random.default_rng(42+start)
    flat = rng.integers(2,size=len(i))
    weak = rng.random(len(i)) < np.where((i+j)%2, .55, .45)
    with uproot.create(path) as f:
        f.mktree('Events',dict(event=np.arange(len(i))+start,label=label,
            m12=np.sqrt((i+.5)/10),m23=np.sqrt((j+.5)/10),
            flat=flat,weak=np.where(label==1,weak,flat),score=np.where(label==1,(i+j)%2,flat)))
    return str(path)


def demo(base):
    base.mkdir(parents=True,exist_ok=False)
    edges = [v/10 for v in range(11)]
    axes = ['s12','s23']
    config = dict(run_dir=str(base/'results'),target='label',group_by=['event'],evaluation_unit='event',
        development=[sample(base/'development.root',0)],samples={'Held out':[sample(base/'held.root',10000)]},
        cuts={'Flat control':'flat > 0'},
        models={name:dict(score=branch,working_point=dict(objective='fixed',threshold=.5))
                for name,branch in [('Weak pattern','weak'),('Checkerboard','score')]},
        observables={k:dict(expr=f'm{k[1:]} ** 2',bins=edges) for k in axes},
        joint_observables={'Dalitz plane':axes},seed=17,
        shape_probe=dict(axes=axes,selections=['Flat control','Weak pattern','Checkerboard'],folds=4,
                         bootstrap_reps=1000,permutation_reps=1999))
    path = base/'config.json'
    path.write_text(json.dumps(config,indent=2))
    subprocess.run([sys.executable,'-m','utils.evaluate','--config',str(path)],
                   cwd=Path(__file__).resolve().parents[1],check=True)
    report = json.loads((base/'results/report.json').read_text())
    for axis in axes:
        bins = report['details'][-1]['distributions'][axis]['signal']['bins']
        assert all(b['retention']==.5 for b in bins if b['before']['entries'])
    probe = report['shape_probe']
    for dev,row in zip(probe['development'],probe['samples']['Held out'],strict=True):
        assert row['bootstrap_valid']==1000
        if row['category']=='background' or row['selection']=='Flat control':
            assert abs(dev['mean_fold_auc']-.5)<.05 and abs(row['auc']-.5)<.05, row
        elif row['selection']=='Weak pattern':
            assert .5 < row['ci95_low'] and row['auc'] < .65 and row['permutation_p'] < .05, row
        else:
            assert min(dev['mean_fold_auc'],row['auc'])>.99, row
        print(row['selection'],row['category'],row['auc'],row['ci95_low'],row['ci95_high'],row['permutation_p'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    demo(parser.parse_args().directory.resolve())
