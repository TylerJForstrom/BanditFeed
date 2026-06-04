"""Synthetic user with a hidden preference vector.

Used for the offline regret simulation (`scripts/simulate_regret.py`).

Click model:
    p(click | x) = sigmoid(theta_user . x - bias)
    reward = Bernoulli(p)

The simulated user does not look at the displayed text; preference is purely
in topic / length / recency space.
"""

from typing import Sequence

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class SimulatedUser:
    def __init__(
        self,
        d: int,
        seed: int = 0,
        scale: float = 1.5,
        bias: float = 0.0,
    ):
        self.d = int(d)
        self.rng = np.random.default_rng(int(seed))
        # Hidden preference: a sparse-ish weight vector
        theta = self.rng.normal(loc=0.0, scale=1.0, size=self.d)
        mask = self.rng.random(self.d) < 0.6  # ~60% of dims active
        theta = theta * mask
        # Scale so click probabilities span a useful range
        self.theta = scale * theta
        self.bias = float(bias)

    def click_prob(self, features) -> np.ndarray:
        X = np.asarray(features, dtype=np.float64)
        if X.ndim == 1:
            return _sigmoid(X @ self.theta - self.bias)
        return _sigmoid(X @ self.theta - self.bias)

    def reward(self, feature_vector) -> float:
        p = float(self.click_prob(np.asarray(feature_vector)))
        return float(self.rng.binomial(1, p))

    def best_index(self, candidates: Sequence[np.ndarray]) -> int:
        return int(np.argmax(self.click_prob(np.asarray(candidates))))

    def expected_best_reward(self, candidates: Sequence[np.ndarray]) -> float:
        return float(np.max(self.click_prob(np.asarray(candidates))))

    def expected_reward(self, feature_vector) -> float:
        return float(self.click_prob(np.asarray(feature_vector)))
