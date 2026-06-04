"""Common interface for every contextual bandit in this project."""

from abc import ABC, abstractmethod
from typing import List, Sequence

import numpy as np


class ContextualBandit(ABC):
    """Each algorithm picks an arm from a list of context vectors and
    learns from observed rewards.

    The action set may change every round (items come and go), so we use a
    shared-parameter formulation: a single model scores every candidate
    context, and the chosen action's context is fed to `update`.
    """

    name: str = "bandit"
    d: int = 0

    @abstractmethod
    def select(self, contexts: Sequence[np.ndarray]) -> int:
        """Pick an arm index given a list of context vectors."""

    @abstractmethod
    def scores(self, contexts: Sequence[np.ndarray]) -> np.ndarray:
        """Return a score for every context (used for top-k and viz)."""

    @abstractmethod
    def update(self, context: np.ndarray, reward: float) -> None:
        """Observe (context, reward) for the arm that was chosen."""

    def top_k(self, contexts: Sequence[np.ndarray], k: int) -> List[int]:
        """Top-k arms without replacement. Default: rank by `scores`."""
        s = self.scores(contexts)
        k = min(k, len(s))
        return list(np.argsort(-s)[:k])

    def beliefs(self) -> dict:
        """Current belief state for the frontend viz. Override per algorithm."""
        return {"name": self.name}

    def explain(self, contexts: Sequence[np.ndarray]) -> List[dict]:
        """Per-arm score breakdown for the 'why this pick?' panel."""
        return [{"score": float(s)} for s in self.scores(contexts)]
