"""Loss-only extension point for the opt-in strategy runner."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from torch import Generator, Tensor, nn


class StrategyMetadata(TypedDict, total=False):
    valid_mask: Tensor
    targets: Tensor
    mixture: Tensor
    logits: Tensor
    predictions: Tensor
    event_weights: Tensor
    auxiliary_columns: dict[str, Tensor]
    group_ids: Tensor
    pos_class: int


class StrategyBatch(StrategyMetadata):
    features: Tensor


class Strategy(ABC):
    """Own the training objective, not data loading, optimization, or export."""

    @abstractmethod
    def compute_loss(
        self, model: nn.Module, batch: StrategyBatch, *, generator: Generator | None = None
    ) -> Tensor:
        """Return a differentiable scalar loss without mutating the input batch."""
        raise NotImplementedError
