"""Regret + CTR helpers for the offline simulator and live stats."""

from typing import List, Sequence

import numpy as np


def cumulative_regret(
    expected_rewards_chosen: Sequence[float],
    expected_rewards_best: Sequence[float],
) -> List[float]:
    """Per-step regret = best_arm_expected_reward - chosen_arm_expected_reward."""
    chosen = np.asarray(expected_rewards_chosen, dtype=np.float64)
    best = np.asarray(expected_rewards_best, dtype=np.float64)
    return np.cumsum(np.maximum(best - chosen, 0.0)).tolist()


def cumulative_reward(rewards: Sequence[float]) -> List[float]:
    return np.cumsum(np.asarray(rewards, dtype=np.float64)).tolist()


def running_ctr(rewards: Sequence[float], window: int = 20) -> List[float]:
    r = np.asarray(rewards, dtype=np.float64)
    if len(r) == 0:
        return []
    out = np.zeros_like(r)
    s = 0.0
    for i, v in enumerate(r):
        s += v
        if i >= window:
            s -= r[i - window]
            out[i] = s / window
        else:
            out[i] = s / (i + 1)
    return out.tolist()
