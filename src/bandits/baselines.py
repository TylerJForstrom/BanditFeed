"""Baselines for the regret comparison: epsilon-greedy and uniform random."""

from typing import List, Sequence

import numpy as np

from src.bandits.base import ContextualBandit


class EpsilonGreedy(ContextualBandit):
    """Ridge-regression point estimate + epsilon-uniform exploration."""

    name = "epsilon_greedy"

    def __init__(self, d: int, epsilon: float = 0.1, lambda_reg: float = 1.0,
                 seed: int = 0, **_):
        self.d = int(d)
        self.epsilon = float(epsilon)
        self.lambda_reg = float(lambda_reg)
        self.A_inv = np.eye(self.d) / self.lambda_reg
        self.b = np.zeros(self.d)
        self.theta = np.zeros(self.d)
        self.n_updates = 0
        self.rng = np.random.default_rng(int(seed))

    def select(self, contexts: Sequence[np.ndarray]) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(contexts)))
        return int(np.argmax(self.scores(contexts)))

    def scores(self, contexts: Sequence[np.ndarray]) -> np.ndarray:
        return np.asarray(contexts, dtype=np.float64) @ self.theta

    def update(self, context: np.ndarray, reward: float) -> None:
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        Ax = self.A_inv @ x
        denom = 1.0 + float(x @ Ax)
        self.A_inv -= np.outer(Ax, Ax) / denom
        self.b += float(reward) * x
        self.theta = self.A_inv @ self.b
        self.n_updates += 1

    def beliefs(self) -> dict:
        return {
            "name": self.name,
            "theta": self.theta.tolist(),
            "theta_std": np.sqrt(np.diag(self.A_inv)).tolist(),
            "epsilon": self.epsilon,
            "n_updates": self.n_updates,
        }

    def explain(self, contexts: Sequence[np.ndarray]) -> List[dict]:
        s = self.scores(contexts)
        return [{"score": float(v), "epsilon": self.epsilon} for v in s]


class Random(ContextualBandit):
    """Uniform random arm selection. Reference floor for the regret plot."""

    name = "random"

    def __init__(self, d: int, seed: int = 0, **_):
        self.d = int(d)
        self.rng = np.random.default_rng(int(seed))
        self.n_updates = 0

    def select(self, contexts: Sequence[np.ndarray]) -> int:
        return int(self.rng.integers(len(contexts)))

    def scores(self, contexts: Sequence[np.ndarray]) -> np.ndarray:
        return self.rng.random(len(contexts))

    def update(self, context: np.ndarray, reward: float) -> None:
        self.n_updates += 1

    def beliefs(self) -> dict:
        return {"name": self.name, "n_updates": self.n_updates}

    def explain(self, contexts: Sequence[np.ndarray]) -> List[dict]:
        return [{"score": 0.0, "note": "random"} for _ in contexts]
