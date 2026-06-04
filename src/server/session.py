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

    def _score_values(self, breakdown: List[dict]) -> np.ndarray:
        return np.array(
            [float(row.get("score", row.get("mean", 0.0))) for row in breakdown],
            dtype=np.float64,
        )

    def _match_score(self, score: float, all_scores: np.ndarray, rank: int, k: int,
                     has_feedback: bool) -> int:
        if not has_feedback:
            return int(round(58 + 10 * (1 - rank / max(1, k - 1))))
        low = float(np.min(all_scores))
        high = float(np.max(all_scores))
        if high <= low + 1e-9:
            scaled = 1 - rank / max(1, k - 1)
        else:
            scaled = (float(score) - low) / (high - low)
        return int(round(55 + 44 * float(np.clip(scaled, 0.0, 1.0))))

    def _decision_label(self, row: dict, has_feedback: bool) -> str:
        if not has_feedback:
            return "Taste probe"
        if "exploit" in row and "explore" in row:
            return (
                "Exploring"
                if float(row["explore"]) > abs(float(row["exploit"])) * 1.25
                else "Recommended"
            )
        if "mean" in row and "std" in row:
            return (
                "Exploring"
                if float(row["std"]) > max(0.12, abs(float(row["mean"])) * 1.25)
                else "Recommended"
            )
        if row.get("note") == "random":
            return "Random baseline"
        return "Recommended"

    def _ranking_reason(self, item: dict, row: dict, has_feedback: bool) -> str:
        topic = item.get("dominant_topic", "this topic")
        length = item.get("length_bucket", "this length")
        if not has_feedback:
            return f"Learning whether you like {topic} and {length} articles."
        if "exploit" in row and "explore" in row:
            if self._decision_label(row, has_feedback) == "Exploring":
                return f"Testing uncertain ground around {topic} articles."
            return f"Ranked high from learned {topic} and {length} signals."
        if "mean" in row and "std" in row:
            if self._decision_label(row, has_feedback) == "Exploring":
                return f"Sampling {topic} because uncertainty is still useful."
            return f"Posterior mean favors this {topic} article."
        if row.get("note") == "random":
            return "Shown by the random baseline for comparison."
        return f"Ranked high by the current {topic} score."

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
        is_fresh_start = not s["rewards"] and not displayed
        if is_fresh_start:
            fresh_order = [i for i in s["fresh_start_order"] if i in candidate_idx]
            top_items = fresh_order[:int(k)]
            topk_local = [candidate_idx.index(i) for i in top_items]
        else:
            topk_local = s["bandit"].top_k(contexts, k=int(k))
        breakdown = s["bandit"].explain(contexts)
        scores = self._score_values(breakdown)
        out = []
        for rank, local_i in enumerate(topk_local):
            item_idx = candidate_idx[local_i]
            displayed.add(int(item_idx))
            item = dict(self.items[item_idx])
            item["rank"] = int(rank)
            item["article_url"] = item.get("url") or f"/article/{item['id']}"
            item["score_breakdown"] = breakdown[local_i]
            item["match_score"] = self._match_score(
                scores[local_i], scores, rank, len(topk_local), not is_fresh_start,
            )
            item["decision_label"] = self._decision_label(
                breakdown[local_i], not is_fresh_start,
            )
            item["rank_label"] = (
                f"Taste probe #{rank + 1}"
                if is_fresh_start
                else f"Predicted #{rank + 1} for you"
            )
            item["ranking_reason"] = self._ranking_reason(
                item, breakdown[local_i], not is_fresh_start,
            )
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
