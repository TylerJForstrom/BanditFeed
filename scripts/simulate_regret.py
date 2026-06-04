"""Offline regret simulation.

Runs each algorithm against a population of synthetic users and writes a JSON
the frontend can render as a side-by-side comparison.

    python scripts/simulate_regret.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.bandits import ALGORITHMS  # noqa: E402
from src.bandits.neural_linucb import pretrain_feature_net  # noqa: E402
from src.data.items import feature_dim, generate_items  # noqa: E402
from src.data.simulated_user import SimulatedUser  # noqa: E402
from src.utils.metrics import cumulative_regret  # noqa: E402


def _build(algorithm, d, bandit_cfg, neural_cfg, neural_state):
    common = dict(
        d=d,
        alpha=bandit_cfg.get("alpha", 1.0),
        lambda_reg=bandit_cfg.get("lambda_reg", 1.0),
        noise_sigma=bandit_cfg.get("noise_sigma", 0.25),
        prior_sigma=bandit_cfg.get("prior_sigma", 1.0),
        epsilon=bandit_cfg.get("epsilon", 0.1),
    )
    if algorithm == "neural_linucb":
        return ALGORITHMS[algorithm](
            **common,
            hidden_dim=int(neural_cfg.get("hidden_dim", 64)),
            embed_dim=int(neural_cfg.get("embed_dim", 16)),
            net_state_dict=neural_state,
        )
    return ALGORITHMS[algorithm](**common)


def simulate_one_user(algorithm, feature_matrix, user, n_steps, candidate_k, builder):
    bandit = builder(algorithm)
    rng = np.random.default_rng(0)
    n_items = len(feature_matrix)
    expected_chosen = []
    expected_best = []
    for _ in range(n_steps):
        # Each round: random subset of candidates so the action set varies
        cand_idx = rng.choice(n_items, size=min(candidate_k, n_items), replace=False)
        contexts = feature_matrix[cand_idx]
        chosen_local = bandit.select(contexts)
        x_chosen = contexts[chosen_local]
        r = user.reward(x_chosen)
        bandit.update(x_chosen, r)
        expected_chosen.append(user.expected_reward(x_chosen))
        expected_best.append(user.expected_best_reward(contexts))
    return cumulative_regret(expected_chosen, expected_best)


def main():
    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    sim_cfg = cfg.get("simulation", {})
    items_cfg = cfg.get("items", {})
    bandit_cfg = cfg.get("bandit", {})
    neural_cfg = cfg.get("neural", {})

    n_steps = int(sim_cfg.get("n_steps", 500))
    n_users = int(sim_cfg.get("n_users", 50))
    seed = int(sim_cfg.get("seed", 0))
    candidate_k = int(cfg.get("server", {}).get("batch_size", 5)) * 4  # bigger action set for sim
    output_path = Path(sim_cfg.get("regret_output", "data/generated/regret.json"))

    d = feature_dim()
    items = generate_items(
        n_items=int(items_cfg.get("n_items", 80)),
        seed=int(items_cfg.get("seed", 0)),
    )
    feature_matrix = np.array([it.feature_vector for it in items], dtype=np.float64)

    # Pretrain neural extractor on synthetic interactions from a held-out user
    pretrain_user = SimulatedUser(d, seed=999)
    repeats = 20
    big_X = np.tile(feature_matrix, (repeats, 1)).astype(np.float32)
    rewards = np.array([pretrain_user.reward(x) for x in big_X], dtype=np.float32)
    pretrained = pretrain_feature_net(
        d_in=d,
        hidden_dim=int(neural_cfg.get("hidden_dim", 64)),
        embed_dim=int(neural_cfg.get("embed_dim", 16)),
        samples=big_X,
        rewards=rewards,
        steps=int(neural_cfg.get("pretrain_steps", 2000)),
        lr=float(neural_cfg.get("pretrain_lr", 1e-3)),
    ).state_dict()

    def builder(alg):
        return _build(alg, d, bandit_cfg, neural_cfg, pretrained)

    print(f"Running {n_users} users x {n_steps} steps for {len(ALGORITHMS)} algorithms...")
    results = {alg: np.zeros(n_steps) for alg in ALGORITHMS}
    for user_idx in range(n_users):
        user = SimulatedUser(d, seed=seed + user_idx)
        for alg in ALGORITHMS:
            regret = simulate_one_user(alg, feature_matrix, user, n_steps, candidate_k, builder)
            results[alg] += np.asarray(regret)
        if (user_idx + 1) % max(1, n_users // 10) == 0:
            print(f"  user {user_idx + 1}/{n_users}")

    averaged = {alg: (results[alg] / n_users).tolist() for alg in ALGORITHMS}

    payload = {
        "n_steps": n_steps,
        "n_users": n_users,
        "candidate_k": candidate_k,
        "algorithms": list(ALGORITHMS.keys()),
        "cumulative_regret": averaged,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote regret data to {output_path}")
    for alg, curve in averaged.items():
        print(f"  {alg:18s} final regret = {curve[-1]:.3f}")


if __name__ == "__main__":
    main()
