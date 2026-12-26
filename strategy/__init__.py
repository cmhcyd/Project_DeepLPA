"""Explicitly registered, opt-in training objectives."""
import inspect

import torch
from torch import nn
from torch.nn import functional as F

from .base import Strategy


def _valid_task(value):
    return type(value) is str and value in ("classification", "regression")


def _valid_ratio(value):
    return type(value) in (int, float) and 0 < value < 1


def _features(batch):
    x = batch.get("features")
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or not x.is_floating_point() or not x.numel():
        raise ValueError("features must be a nonempty floating [B, F] tensor")
    return x


def _classes(value, batch_size, device, classes):
    if not isinstance(value, torch.Tensor) or value.device != device:
        raise ValueError("class targets must be a tensor on the features device")
    if value.ndim == 2 and value.shape == (batch_size, classes):
        if not torch.all((value == 0) | (value == 1)) or not torch.all(value.sum(1) == 1):
            raise ValueError("one-hot targets must contain exactly one 1 per row")
        value = value.to(torch.long).argmax(1)
    if value.ndim != 1 or value.shape[0] != batch_size or value.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("class targets must be integer indices or one-hot rows")
    value = value.long()
    if not torch.all((value >= 0) & (value < classes)):
        raise ValueError("class index out of range")
    return value


class SupervisedStrategy(Strategy):
    def __init__(self, criterion, task="classification"):
        if not callable(criterion) or not _valid_task(task):
            raise ValueError("criterion must be callable and task classification or regression")
        self.criterion, self.task = criterion, task

    def compute_loss(self, model, batch, *, generator=None):
        x = _features(batch)
        target = batch.get("targets")
        prediction = model(x)
        if self.task == "classification":
            if prediction.ndim != 2 or prediction.shape[0] != len(x) or prediction.shape[1] < 2:
                raise ValueError("classification model must return [B, C] logits")
            target = _classes(target, len(x), x.device, prediction.shape[1])
        elif not isinstance(target, torch.Tensor) or target.device != x.device or target.shape != prediction.shape or prediction.shape[0] != len(x):
            raise ValueError("regression targets must match prediction shape and device")
        return self.criterion(prediction, target)


class CWoLaStrategy(Strategy):
    def compute_loss(self, model, batch, *, generator=None):
        x = _features(batch)
        mixture = batch.get("mixture")
        if not isinstance(mixture, torch.Tensor) or mixture.ndim != 1:
            raise ValueError("mixture must be an integer [B] vector")
        target = _classes(mixture, len(x), x.device, 2)
        if torch.unique(target).numel() != 2:
            raise ValueError("CWoLa batch must contain both mixtures")
        logits = model(x)
        if logits.shape != (len(x), 2):
            raise ValueError("CWoLa model must return [B, 2] logits")
        return F.cross_entropy(logits, target)


class BackgroundMoment(Strategy):
    """Penalize the weighted linear dependence of signal score on one observable."""

    def compute_loss(self, model, batch, *, generator=None):
        columns = batch['auxiliary_columns']
        if len(columns) != 1:
            raise ValueError('background_moment needs exactly one auxiliary column')
        pos = batch['pos_class']
        keep = (batch['targets'] != pos) & (batch['event_weights'] > 0)
        score = batch['predictions'][keep, pos].double()
        if len(score) < 2:
            return score.sum() * 0
        w = batch['event_weights'][keep].double()
        w = w / w.sum()
        x = next(iter(columns.values()))[keep].double()
        x = x - (w*x).sum()
        variance = (w*x.square()).sum()
        if variance == 0:
            return score.sum() * 0
        return (w*x*(score - (w*score).sum())).sum().square() / variance


class MaskedPretrainStrategy(Strategy):
    def __init__(self, mask_ratio=0.25):
        if not _valid_ratio(mask_ratio):
            raise ValueError("mask_ratio must be finite and strictly between 0 and 1")
        self.mask_ratio = mask_ratio

    def compute_loss(self, model, batch, *, generator=None):
        x = _features(batch)
        valid = batch.get("valid_mask")
        if not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool or valid.shape != x.shape or valid.device != x.device:
            raise ValueError("valid_mask must be boolean and match features shape and device")
        if not valid.any():
            raise ValueError("valid_mask has no valid values")
        if not torch.isfinite(x[valid]).all():
            raise ValueError("valid features must be finite")
        selected = (torch.rand(x.shape, device=x.device, generator=generator) < self.mask_ratio) & valid
        if not selected.any():
            indices = valid.flatten().nonzero().flatten()
            choice = torch.randint(indices.numel(), (), device=x.device, generator=generator)
            selected.flatten()[indices[choice]] = True
        corrupted = torch.where(valid & ~selected, x, torch.zeros_like(x))
        reconstruction = model(corrupted)
        if reconstruction.shape != x.shape:
            raise ValueError("reconstruction must match features shape")
        return F.mse_loss(reconstruction[selected], x[selected])


_REGISTRY = {
    "background_moment": (BackgroundMoment, {}),
    "supervised": (SupervisedStrategy, {"task": _valid_task}),
    "cwola": (CWoLaStrategy, {}),
    "masked_pretrain": (MaskedPretrainStrategy, {"mask_ratio": _valid_ratio}),
}


def register_strategy(name, cls, *, schema=None):
    """Register a constructor and strict predicates for its JSON options."""
    if not isinstance(name, str) or not name.strip() or name in _REGISTRY:
        raise ValueError("strategy name must be nonempty and unique")
    if not inspect.isclass(cls) or not issubclass(cls, Strategy) or inspect.isabstract(cls):
        raise TypeError("strategy must be a concrete Strategy subclass")
    schema = {} if schema is None else schema
    if not isinstance(schema, dict) or not all(isinstance(k, str) and callable(v) for k, v in schema.items()):
        raise TypeError("strategy schema must map argument names to predicates")
    _REGISTRY[name] = cls, dict(schema)


def validate_strategy_config(config):
    """Check serialized options without constructing the strategy or its runtime objects."""
    if not isinstance(config, dict) or set(config) - {"strategy", "strategy_args"}:
        raise ValueError("config must contain only strategy and strategy_args")
    name = config.get("strategy")
    if not isinstance(name, str) or name not in _REGISTRY:
        raise ValueError("unknown strategy")
    args = config.get("strategy_args", {})
    if not isinstance(args, dict) or not all(isinstance(k, str) for k in args):
        raise ValueError("strategy_args must be an object with string keys")
    _, schema = _REGISTRY[name]
    for k, value in args.items():
        if k not in schema:
            raise ValueError(f"strategy_args.{k}: unknown JSON option for {name}")
        if not schema[k](value):
            raise ValueError(f"strategy_args.{k}: invalid value for {name}")
    return {"strategy": name, "strategy_args": dict(args)}


def build_strategy(config, **runtime_args):
    cfg = validate_strategy_config(config)
    name, args = cfg["strategy"], cfg["strategy_args"]
    if args.keys() & runtime_args.keys():
        raise ValueError("strategy_args collide with runtime arguments")
    try:
        return _REGISTRY[name][0](**args, **runtime_args)
    except TypeError as exc:
        raise ValueError(f"invalid strategy arguments: {exc}") from exc
