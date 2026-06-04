"""Neural-LinUCB: a neural feature extractor with a LinUCB head on embeddings.

Reference: Zhou, Li, Gu, "Neural Contextual Bandits with UCB-based Exploration"
(ICML 2020).

The extractor is pre-trained against a small synthetic dataset on startup and
frozen during a user session. Online retraining is a worthwhile extension but
left as a TODO so the demo logic stays simple.
"""

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.bandits.base import ContextualBandit
from src.bandits.linucb import LinUCB


class _FeatureNet(nn.Module):
    def __init__(self, d_in: int, hidden_dim: int, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuralLinUCB(ContextualBandit):
    name = "neural_linucb"

    def __init__(
        self,
        d: int,
        hidden_dim: int = 64,
        embed_dim: int = 16,
        alpha: float = 1.0,
        lambda_reg: float = 1.0,
        net_state_dict: Optional[dict] = None,
        **_,
    ):
        self.d_raw = int(d)
        self.d = int(embed_dim)
        self.net = _FeatureNet(self.d_raw, int(hidden_dim), int(embed_dim))
        if net_state_dict is not None:
            self.net.load_state_dict(net_state_dict)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.head = LinUCB(self.d, alpha=alpha, lambda_reg=lambda_reg)

    def _embed(self, contexts: Sequence[np.ndarray]) -> np.ndarray:
        X = torch.as_tensor(np.asarray(contexts, dtype=np.float32))
        with torch.no_grad():
            Z = self.net(X).cpu().numpy().astype(np.float64)
        return Z

    def select(self, contexts: Sequence[np.ndarray]) -> int:
        return self.head.select(self._embed(contexts))

    def scores(self, contexts: Sequence[np.ndarray]) -> np.ndarray:
        return self.head.scores(self._embed(contexts))

    def update(self, context: np.ndarray, reward: float) -> None:
        z = self._embed([context])[0]
        self.head.update(z, reward)

    def beliefs(self) -> dict:
        b = self.head.beliefs()
        b["name"] = self.name
        b["raw_dim"] = self.d_raw
        b["embed_dim"] = self.d
        return b

    def explain(self, contexts: Sequence[np.ndarray]) -> List[dict]:
        return self.head.explain(self._embed(contexts))


def pretrain_feature_net(
    d_in: int,
    hidden_dim: int,
    embed_dim: int,
    samples: np.ndarray,
    rewards: np.ndarray,
    steps: int = 2000,
    lr: float = 1e-3,
    seed: int = 0,
) -> _FeatureNet:
    """Lightweight pre-training: regress reward from raw features through the net.

    `samples`: (N, d_in) float, `rewards`: (N,) float in [0, 1].
    Returns the trained `_FeatureNet`. Its weights (state_dict) can be passed
    to `NeuralLinUCB(net_state_dict=...)`.
    """
    torch.manual_seed(int(seed))
    net = _FeatureNet(d_in, hidden_dim, embed_dim)
    head = nn.Linear(embed_dim, 1)
    opt = torch.optim.Adam(list(net.parameters()) + list(head.parameters()), lr=lr)
    X = torch.as_tensor(samples, dtype=torch.float32)
    y = torch.as_tensor(rewards, dtype=torch.float32).reshape(-1, 1)
    loss_fn = nn.MSELoss()
    batch = min(256, len(X))
    rng = np.random.default_rng(int(seed))
    for _step in range(int(steps)):
        idx = rng.integers(0, len(X), size=batch)
        xb, yb = X[idx], y[idx]
        pred = head(net(xb))
        loss = loss_fn(pred, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return net
