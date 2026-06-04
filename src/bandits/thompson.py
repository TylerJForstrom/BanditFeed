"""Thompson Sampling on a Bayesian linear model (Agrawal & Goyal 2013).

Model:
    r = x^T theta + noise,  noise ~ N(0, noise_sigma^2)
    theta ~ N(0, prior_sigma^2 I)

Posterior is Gaussian; we maintain Sigma (posterior covariance) directly via
Sherman-Morrison rank-1 updates and sample theta ~ N(mu, Sigma) each step.
"""

from typing import List, Sequence

import numpy as np

from src.bandits.base import ContextualBandit


class ThompsonLinear(ContextualBandit):
    name = "thompson"

    def __init__(self, d: int, noise_sigma: float = 0.25,
                 prior_sigma: float = 1.0, seed: int = 0, **_):
        self.d = int(d)
        self.noise_var = float(noise_sigma) ** 2
        self.prior_var = float(prior_sigma) ** 2
        # Sigma starts at prior_var * I (posterior == prior with no data)
        self.Sigma = self.prior_var * np.eye(self.d)
        # Accumulator for mu = Sigma @ (1/noise_var) sum r x
        self._scaled_b = np.zeros(self.d)
        self.mu = np.zeros(self.d)
        self.n_updates = 0
        self.rng = np.random.default_rng(int(seed))

    def _refresh_mu(self) -> None:
        self.mu = self.Sigma @ self._scaled_b

    def _sample_theta(self) -> np.ndarray:
        # Use Cholesky for stability
        try:
            return self.rng.multivariate_normal(self.mu, self.Sigma, method="cholesky")
        except np.linalg.LinAlgError:
            # Tiny jitter if Sigma drifts non-PSD numerically
            jitter = 1e-8 * np.eye(self.d)
            return self.rng.multivariate_normal(self.mu, self.Sigma + jitter)

    def select(self, contexts: Sequence[np.ndarray]) -> int:
        theta_tilde = self._sample_theta()
        return int(np.argmax(np.asarray(contexts, dtype=np.float64) @ theta_tilde))

    def scores(self, contexts: Sequence[np.ndarray]) -> np.ndarray:
        # For top-k / viz: posterior mean + 1-sigma upper bound
        X = np.asarray(contexts, dtype=np.float64)
        mean = X @ self.mu
        v = X @ self.Sigma
        std = np.sqrt(np.einsum("kd,kd->k", v, X).clip(min=0.0))
        return mean + std

    def update(self, context: np.ndarray, reward: float) -> None:
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        # Sigma_new = Sigma - (Sigma x)(Sigma x)^T / (noise_var + x^T Sigma x)
        Sx = self.Sigma @ x
        denom = self.noise_var + float(x @ Sx)
        self.Sigma -= np.outer(Sx, Sx) / denom
        self._scaled_b += (float(reward) / self.noise_var) * x
        self._refresh_mu()
        self.n_updates += 1

    def beliefs(self) -> dict:
        return {
            "name": self.name,
            "theta": self.mu.tolist(),
            "theta_std": np.sqrt(np.diag(self.Sigma)).tolist(),
            "n_updates": self.n_updates,
        }

    def explain(self, contexts: Sequence[np.ndarray]) -> List[dict]:
        X = np.asarray(contexts, dtype=np.float64)
        mean = X @ self.mu
        v = X @ self.Sigma
        std = np.sqrt(np.einsum("kd,kd->k", v, X).clip(min=0.0))
        return [
            {"mean": float(m), "std": float(s), "score": float(m + s)}
            for m, s in zip(mean, std)
        ]
