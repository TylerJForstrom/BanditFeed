"""Per-session bandit manager.

One `SessionManager` instance lives in the FastAPI app; each visitor session
gets its own bandit so the live demo shows the algorithm learning *that
visitor's* preferences from scratch.
"""

import time
import uuid
from threading import Lock
from typing import Dict, List, Optional

import numpy as np

from src.bandits import ALGORITHMS
from src.bandits.neural_linucb import pretrain_feature_net
from src.data.simulated_user import SimulatedUser


class SessionManager:
    def __init__(self, items: List[dict], feature_dim: int, config: dict):
        self.items = items
        self.feature_matrix = np.array(
            [it["feature_vector"] for it in items], dtype=np.float64
        )
        self.feature_dim = int(feature_dim)
        self.config = config or {}
        self.sessions: Dict[str, dict] = {}
        self.lock = Lock()
        self._fresh_start_rng = np.random.default_rng(int(time.time() * 1000) % (2**32))
        self._fresh_start_order = self._fresh_start_rng.permutation(len(self.items)).tolist()
        self._fresh_start_cursor = 0
        self._pretrained_state = self._pretrain_neural_extractor()

    def _pretrain_neural_extractor(self) -> dict:
        """Train the Neural-LinUCB feature net once at startup against the
        simulated user. The trained weights are reused for every session that
        picks the neural_linucb algorithm.
        """
        ncfg = self.config.get("neural", {})
        user = SimulatedUser(self.feature_dim, seed=42)
        # Replicate each item N times with stochastic Bernoulli rewards
        repeats = 20
        big_X = np.tile(self.feature_matrix, (repeats, 1)).astype(np.float32)
        rewards = np.array(
            [user.reward(x) for x in big_X], dtype=np.float32
        )
        net = pretrain_feature_net(
            d_in=self.feature_dim,
            hidden_dim=int(ncfg.get("hidden_dim", 64)),
            embed_dim=int(ncfg.get("embed_dim", 16)),
            samples=big_X,
            rewards=rewards,
            steps=int(ncfg.get("pretrain_steps", 2000)),
            lr=float(ncfg.get("pretrain_lr", 1e-3)),
        )
        return net.state_dict()

    def _build_bandit(self, algorithm: str):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        cls = ALGORITHMS[algorithm]
        bcfg = self.config.get("bandit", {})
        ncfg = self.config.get("neural", {})
        common = dict(
            d=self.feature_dim,
            alpha=bcfg.get("alpha", 1.0),
            lambda_reg=bcfg.get("lambda_reg", 1.0),
            noise_sigma=bcfg.get("noise_sigma", 0.25),
            prior_sigma=bcfg.get("prior_sigma", 1.0),
            epsilon=bcfg.get("epsilon", 0.1),
        )
        if algorithm == "neural_linucb":
            return cls(
                **common,
                hidden_dim=int(ncfg.get("hidden_dim", 64)),
                embed_dim=int(ncfg.get("embed_dim", 16)),
                net_state_dict=self._pretrained_state,
            )
        return cls(**common)

    def _next_fresh_start_order(self) -> List[int]:
        """Rotate each new session onto a different initial article slice."""
        n_items = len(self.items)
        if n_items == 0:
            return []
        if self._fresh_start_cursor >= n_items:
            self._fresh_start_order = self._fresh_start_rng.permutation(n_items).tolist()
            self._fresh_start_cursor = 0
        offset = self._fresh_start_cursor
        step = int(self.config.get("server", {}).get("batch_size", 5))
        self._fresh_start_cursor += max(1, min(step, n_items))
        return self._fresh_start_order[offset:] + self._fresh_start_order[:offset]

    def create_session(self, algorithm: str) -> dict:
        bandit = self._build_bandit(algorithm)
        sid = uuid.uuid4().hex
        created_at = int(time.time())
        with self.lock:
            self.sessions[sid] = {
                "algorithm": algorithm,
                "bandit": bandit,
                "displayed": set(),
                "fresh_start_order": self._next_fresh_start_order(),
                "seen": set(),
                "rewards": [],
                "item_ids": [],
                "scores": [],
                "created_at": created_at,
            }
        return {"session_id": sid, "algorithm": algorithm, "created_at": created_at}

    def _get(self, sid: str) -> dict:
        s = self.sessions.get(sid)
        if s is None:
            raise KeyError(sid)
        return s

    def get_feed(self, sid: str, k: int) -> List[dict]:
        s = self._get(sid)
        displayed = s["displayed"]
        candidate_idx = [i for i in range(len(self.items)) if i not in displayed]
        if not candidate_idx:
            return []
        contexts = self.feature_matrix[candidate_idx]
        if not s["rewards"] and not displayed:
            fresh_order = [i for i in s["fresh_start_order"] if i in candidate_idx]
            top_items = fresh_order[:int(k)]
            topk_local = [candidate_idx.index(i) for i in top_items]
        else:
            topk_local = s["bandit"].top_k(contexts, k=int(k))
        breakdown = s["bandit"].explain(contexts)
        out = []
        for rank, local_i in enumerate(topk_local):
            item_idx = candidate_idx[local_i]
            displayed.add(int(item_idx))
            item = dict(self.items[item_idx])
            item["rank"] = int(rank)
            item["score_breakdown"] = breakdown[local_i]
            out.append(item)
        return out

    def record_event(self, sid: str, item_id: int, reward: int) -> dict:
        s = self._get(sid)
        if item_id < 0 or item_id >= len(self.items):
            raise ValueError(f"item_id out of range: {item_id}")
        x = self.feature_matrix[item_id]
        s["bandit"].update(x, float(reward))
        s["seen"].add(int(item_id))
        s["rewards"].append(int(reward))
        s["item_ids"].append(int(item_id))
        return {"n_updates": len(s["rewards"])}

    def stats(self, sid: str) -> dict:
        s = self._get(sid)
        beliefs = s["bandit"].beliefs()
        rewards = s["rewards"]
        n = len(rewards)
        n_clicks = int(sum(rewards))
        return {
            "algorithm": s["algorithm"],
            "n_impressions": n,
            "n_clicks": n_clicks,
            "ctr": (n_clicks / n) if n else 0.0,
            "rewards": rewards,
            "item_ids": s["item_ids"],
            "beliefs": beliefs,
        }
