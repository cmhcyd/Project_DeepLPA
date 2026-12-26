"""Generate scored synthetic ROOT samples and evaluate them without training."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import uproot


def sample(path, start):
    rng = np.random.default_rng(start + 42)
    ids = np.repeat(np.arange(400), 2)
    label = ids % 2
    x = rng.normal(label, 1.)
    y = rng.normal(.8 * label, 1.)
    with uproot.create(path) as f:
        f.mktree('Events', dict(event=ids + start, label=label, x=x, y=y,
            bdt=np.round(x + .35*y, 1), nn=1/(1+np.exp(-(.8*x + y))),
            mass=np.repeat(rng.uniform(size=400),2), angle=np.repeat(rng.uniform(-1,1,400),2),
            weight=1.+.2*(ids%3),
            scale=np.where(ids%7==0,-.5,1.)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    folder = parser.parse_args().directory.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    sample(folder/'development.root',0)
    sample(folder/'held_out.root',1000)
    config = dict(run_dir=str(folder/'results'),target='label',group_by=['event'],evaluation_unit='event',
        development=[str(folder/'development.root')], samples={'Held out':[str(folder/'held_out.root')]},
        cuts={'Loose cut':'x > 0', 'Conventional cuts':'y > 0.5'},
        models={'BDT':dict(score='bdt',working_point=dict(objective='signal_efficiency',target=.7)),
                'Neural network':dict(score='nn',working_point=dict(objective='asimov_sys',
                                                        background_relative_uncertainty=.1,
                                                        min_background_neff=5))},
        weights={'nominal':'weight','signed':'weight * scale'},
        observables={'Mass':dict(column='mass',bins=[0,.2,.4,.6,.8,1.]),
                     'Cosine':dict(column='angle',bins=[-1,-.5,0,.5,1])},
        joint_observables={'Joint efficiency':['Mass','Cosine']},
        regions={'Mass window':'(mass >= 0.2) & (mass < 0.6)'},
        expected_yields={'signal':100, 'background':1000},bootstrap_reps=100,seed=42)
    (folder/'config.json').write_text(json.dumps(config,indent=2))
    subprocess.run([sys.executable,'-m','utils.evaluate','--config',str(folder/'config.json')],
                   cwd=Path(__file__).resolve().parents[1],check=True)
