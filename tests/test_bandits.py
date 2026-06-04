"""Smoke tests for every bandit + the FastAPI wiring.

    python tests/test_bandits.py
"""

import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.bandits import ALGORITHMS, LinUCB, NeuralLinUCB, ThompsonLinear, EpsilonGreedy, Random
from src.data.items import generate_items, feature_dim
from src.server.session import SessionManager


D = feature_dim()


def _build(alg):
    common = dict(
        d=D, alpha=1.0, lambda_reg=1.0,
        noise_sigma=0.25, prior_sigma=1.0, epsilon=0.1,
    )
    if alg is NeuralLinUCB:
        return alg(**common, hidden_dim=16, embed_dim=8)
    return alg(**common)


def _smoke(bandit, contexts):
    pick = bandit.select(contexts)
    assert 0 <= pick < len(contexts), pick
    scores = bandit.scores(contexts)
    assert scores.shape == (len(contexts),), scores.shape
    top3 = bandit.top_k(contexts, 3)
    assert len(top3) == 3 and len(set(top3)) == 3
    beliefs = bandit.beliefs()
    assert "name" in beliefs
    explain = bandit.explain(contexts)
    assert len(explain) == len(contexts)


def test_all_algorithms_select_and_update():
    items = generate_items(n_items=10, seed=1)
    X = np.array([it.feature_vector for it in items])
    for name, cls in ALGORITHMS.items():
        bandit = _build(cls)
        _smoke(bandit, X)
        # 5 fake updates
        for i in range(5):
            bandit.update(X[i % len(X)], float(i % 2))
        _smoke(bandit, X)
        beliefs = bandit.beliefs()
        assert beliefs.get("n_updates", 0) >= 0
        print(f"  {name:18s} OK")
    print("test_all_algorithms_select_and_update OK")


def test_linucb_exploration_shrinks():
    bandit = LinUCB(d=D, alpha=1.0)
    items = generate_items(n_items=20, seed=2)
    X = np.array([it.feature_vector for it in items])
    initial = bandit.explain(X)
    initial_widths = [b["explore"] for b in initial]
    # Hit the same arm with rewards
    for _ in range(50):
        bandit.update(X[0], 1.0)
    after = bandit.explain(X)
    after_widths = [b["explore"] for b in after]
    # Width on arm 0 should have shrunk substantially
    assert after_widths[0] < initial_widths[0] - 1e-3, (
        f"explore width didn't shrink: {initial_widths[0]} -> {after_widths[0]}"
    )
    print("test_linucb_exploration_shrinks OK")


def test_thompson_posterior_concentrates():
    bandit = ThompsonLinear(d=D, noise_sigma=0.25, prior_sigma=1.0)
    items = generate_items(n_items=20, seed=3)
    X = np.array([it.feature_vector for it in items])
    initial_std = np.mean(bandit.beliefs()["theta_std"])
    for _ in range(100):
        for i in range(len(X)):
            bandit.update(X[i], float(i % 2))
    final_std = np.mean(bandit.beliefs()["theta_std"])
    assert final_std < initial_std, (initial_std, final_std)
    print(f"test_thompson_posterior_concentrates OK  (avg std {initial_std:.3f} -> {final_std:.3f})")


def test_neural_linucb_dimensions():
    bandit = NeuralLinUCB(d=D, hidden_dim=16, embed_dim=8, alpha=1.0)
    items = generate_items(n_items=5, seed=4)
    X = np.array([it.feature_vector for it in items])
    pick = bandit.select(X)
    bandit.update(X[pick], 1.0)
    beliefs = bandit.beliefs()
    assert beliefs["raw_dim"] == D
    assert beliefs["embed_dim"] == 8
    assert len(beliefs["theta"]) == 8
    print("test_neural_linucb_dimensions OK")


def test_new_sessions_start_with_fresh_article_sets():
    items = [asdict(it) for it in generate_items(n_items=24, seed=8)]
    manager = SessionManager(items, D, {
        "server": {"batch_size": 6},
        "neural": {"pretrain_steps": 1, "hidden_dim": 16, "embed_dim": 8},
    })
    first_session = manager.create_session("linucb")
    second_session = manager.create_session("linucb")
    first_feed = manager.get_feed(first_session["session_id"], k=6)
    second_feed = manager.get_feed(second_session["session_id"], k=6)
    first_ids = {it["id"] for it in first_feed}
    second_ids = {it["id"] for it in second_feed}
    assert len(first_ids) == 6
    assert len(second_ids) == 6
    assert first_ids.isdisjoint(second_ids), (first_ids, second_ids)
    print("test_new_sessions_start_with_fresh_article_sets OK")


def test_feed_items_include_demo_ranking_metadata():
    items = [asdict(it) for it in generate_items(n_items=12, seed=9)]
    manager = SessionManager(items, D, {
        "server": {"batch_size": 6},
        "neural": {"pretrain_steps": 1, "hidden_dim": 16, "embed_dim": 8},
    })
    session = manager.create_session("linucb")
    feed = manager.get_feed(session["session_id"], k=6)
    first = feed[0]
    assert first["rank_label"].startswith("Taste probe #")
    assert 0 <= first["match_score"] <= 99
    assert first["decision_label"] == "Taste probe"
    assert first["ranking_reason"]
    assert first["article_url"] == f"/article/{first['id']}"

    manager.record_event(session["session_id"], first["id"], 1)
    next_item = manager.get_feed(session["session_id"], k=1)[0]
    assert next_item["rank_label"] == "Predicted #1 for you"
    assert next_item["decision_label"] in {
        "Recommended",
        "Exploring",
        "Random baseline",
    }
    assert next_item["ranking_reason"]
    print("test_feed_items_include_demo_ranking_metadata OK")


if __name__ == "__main__":
    test_all_algorithms_select_and_update()
    test_linucb_exploration_shrinks()
    test_thompson_posterior_concentrates()
    test_neural_linucb_dimensions()
    test_new_sessions_start_with_fresh_article_sets()
    test_feed_items_include_demo_ranking_metadata()
    print("\nAll smoke tests passed.")
