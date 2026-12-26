"""Additional objectives on a single supervised forward pass."""
import numpy as np
import torch

from strategy import build_strategy, validate_strategy_config
from .event_weights import group_ids
from .preprocessing import valid_values


def _strategy(term):
    return {k:v for k,v in term.items() if k not in ('coefficient','auxiliary_columns')}


def auxiliary_names(terms):
    if not isinstance(terms, dict) or not terms:
        raise ValueError('physics_losses requires named terms')
    names = set()
    for name, term in terms.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(term,dict):
            raise ValueError('invalid physics loss term')
        coefficient = term.get('coefficient')
        if type(coefficient) not in (int,float) or not np.isfinite(coefficient) or coefficient <= 0:
            raise ValueError(f'{name}: expected a positive coefficient')
        columns = term.get('auxiliary_columns', [])
        if (not isinstance(columns,list) or any(not isinstance(k,str) or not k.strip() for k in columns)
                or len(set(columns)) != len(columns)):
            raise ValueError(f'{name}: invalid auxiliary_columns')
        spec = validate_strategy_config(_strategy(term))
        if spec['strategy'] in ('supervised','cwola','masked_pretrain'):
            raise ValueError(f'{name}: not an additive physics strategy')
        if spec['strategy']=='background_moment' and len(columns)!=1:
            raise ValueError(f'{name}: background_moment needs one auxiliary column')
        names.update(columns)
    return names


class PhysicsLosses:
    def __init__(self, cfg, cols, train):
        self.terms = cfg['physics_losses']
        self.pos_class = cfg['pos_class']
        self.groups = group_ids(cfg, cols, train)
        self.columns = {}
        for key in auxiliary_names(self.terms):
            values = cols[key][train]
            if np.ma.is_masked(values) or not valid_values(values,cfg['missing_sentinels']).all():
                raise ValueError(f'invalid training auxiliary column: {key}')
            self.columns[key] = np.asarray(values)
        self.strategies = {k:build_strategy(_strategy(term)) for k,term in self.terms.items()}
        self.generator = torch.Generator(device=cfg['device']).manual_seed(cfg['seed'])
        self.reset()

    def reset(self):
        self.classification_sum = 0.
        self.sums = dict.fromkeys(self.terms,0.)

    def __call__(self, classification, logits, features, labels, indices, weights):
        def cached_model(x):
            if x is not features:
                raise ValueError('a physics loss must use the original batch features')
            return logits

        self.classification_sum += classification.item() * len(labels)
        rows = indices.numpy()
        aux = {k:torch.as_tensor(v[rows],device=logits.device) for k,v in self.columns.items()}
        batch = dict(features=features, targets=labels, logits=logits, predictions=logits.softmax(1),
                     pos_class=self.pos_class, group_ids=torch.as_tensor(self.groups[rows],device=logits.device),
                     event_weights=weights if weights is not None else torch.ones_like(labels,dtype=torch.float64))
        extra = 0.
        for name, strategy in self.strategies.items():
            term = self.terms[name]
            batch['auxiliary_columns'] = {k:aux[k] for k in term.get('auxiliary_columns',[])}
            value = strategy.compute_loss(cached_model, batch, generator=self.generator)
            if (not isinstance(value, torch.Tensor) or value.ndim or not value.is_floating_point()
                    or value.device != logits.device or not value.requires_grad or not torch.isfinite(value)):
                raise ValueError(f'{name}: expected a finite differentiable scalar on the logits device')
            self.sums[name] += value.item() * len(labels)
            extra = extra + term['coefficient'] * value
        return extra


def plot_losses(history, cfg, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7,4),layout='constrained')
    epochs = [row['epoch'] for row in history]
    ax.plot(epochs,[row['loss'] for row in history],label='Total',color='black',marker='o')
    ax.plot(epochs,[row['classification_loss'] for row in history],label='Classification',ls='--')
    if cfg['disco']['lambda']:
        ax.plot(epochs,[cfg['disco']['lambda']*row['penalty_loss'] for row in history],label='DisCo')
    for name,term in cfg['physics_losses'].items():
        ax.plot(epochs,[term['coefficient']*row['physics_losses'][name] for row in history],label=name,marker='.')
    ax.set(xlabel='Epoch',ylabel='Training loss contribution')
    ax.legend(frameon=False)
    fig.savefig(path, dpi=140)
    plt.close(fig)
