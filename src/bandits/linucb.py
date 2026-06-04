"""LinUCB with shared parameters (Li et al. 2010).

Each step:
    score(x) = x^T theta_hat + alpha * sqrt(x^T A^-1 x)

A and b are maintained via Sherman-Morrison rank-1 updates so per-step cost
stays O(d^2) instead of O(d^3).
"""

from typing import List, Sequence

import numpy as np

from src.bandits.base import ContextualBandit


class LinUCB(ContextualBandit):
    name = "linucb"

    def __init__(self, d: int, alpha: float = 1.0, lambda_reg: float = 1.0, **_):
        self.d = int(d)
        self.alpha = float(alpha)
        self.lambda_reg = float(lambda_reg)
        # A starts as lambda * I, so A^-1 starts as (1/lambda) * I
        self.A_inv = np.eye(self.d) / self.lambda_reg
        self.b = np.zeros(self.d)
        self.theta = np.zeros(self.d)
        self.n_updates = 0

    def _refresh_theta(self) -> None:
        self.theta = self.A_inv @ self.b

    def select(self, contexts: Sequence[np.ndarray]) -> int:
        return int(np.argmax(self.scores(contexts)))

    def scores(self, contexts: Sequence[np.ndarray]) -> np.ndarray:
        X = np.asarray(contexts, dtype=np.float64)
        exploit = X @ self.theta
        v = X @ self.A_inv
        widths = self.alpha * np.sqrt(np.einsum("kd,kd->k", v, X).clip(min=0.0))
        return exploit + widths

    def update(self, context: np.ndarray, reward: float) -> None:
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        Ax = self.A_inv @ x
        denom = 1.0 + float(x @ Ax)
        # Sherman-Morrison: (A + x x^T)^-1 = A^-1 - (A^-1 x)(A^-1 x)^T / (1 + x^T A^-1 x)
        self.A_inv -= np.outer(Ax, Ax) / denom
        self.b += float(reward) * x
        self._refresh_theta()
        self.n_updates += 1

    def beliefs(self) -> dict:
        return {
            "name": self.name,
            "theta": self.theta.tolist(),
            "theta_std": np.sqrt(np.diag(self.A_inv)).tolist(),
            "n_updates": self.n_updates,
            "alpha": self.alpha,
        }

    def explain(self, contexts: Sequence[np.ndarray]) -> List[dict]:
        X = np.asarray(contexts, dtype=np.float64)
        exploit = X @ self.theta
        v = X @ self.A_inv
        widths = self.alpha * np.sqrt(np.einsum("kd,kd->k", v, X).clip(min=0.0))
        return [
            {"exploit": float(e), "explore": float(w), "score": float(e + w)}
            for e, w in zip(exploit, widths)
        ]
