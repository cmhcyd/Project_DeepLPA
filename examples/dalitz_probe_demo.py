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
    flat = np.random.default_rng(42+start).integers(2,size=len(i))
    with uproot.create(path) as f:
        f.mktree('Events',dict(event=np.arange(len(i))+start,label=label,
            m12=np.sqrt((i+.5)/10),m23=np.sqrt((j+.5)/10),
            flat=flat,score=np.where(label==1,(i+j)%2,flat)))
    return str(path)


def demo(base):
    base.mkdir(parents=True,exist_ok=False)
    edges = [v/10 for v in range(11)]
    axes = ['s12','s23']
    config = dict(run_dir=str(base/'results'),target='label',group_by=['event'],evaluation_unit='event',
        development=[sample(base/'development.root',0)],samples={'Held out':[sample(base/'held.root',10000)]},
        cuts={'Flat control':'flat > 0'},
        models={'Checkerboard':dict(score='score',working_point=dict(objective='fixed',threshold=.5))},
        observables={k:dict(expr=f'm{k[1:]} ** 2',bins=edges) for k in axes},
        joint_observables={'Dalitz plane':axes},seed=17,
        shape_probe=dict(axes=axes,selections=['Flat control','Checkerboard'],folds=4))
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
        distorted = row['selection']=='Checkerboard' and row['category']=='signal'
        for auc in (dev['mean_fold_auc'],row['auc']):
            assert auc > .99 if distorted else abs(auc-.5)<.05, row
        print(row['selection'],row['category'],'fold mean / held out:',dev['mean_fold_auc'],row['auc'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    demo(parser.parse_args().directory.resolve())
