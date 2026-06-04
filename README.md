# BanditFeed

A live personalized feed driven by contextual bandits, with the bandit's beliefs visualized in real time. Visitors browse a feed, click items they like, and watch the algorithm learn their preferences — posterior weights shifting, confidence intervals tightening, regret curves flattening.

## Algorithms

Implemented in `src/bandits/`. All share a common interface (`ContextualBandit` in `base.py`):

| Algorithm | File | Reference |
|---|---|---|
| LinUCB | `linucb.py` | Li et al. 2010 — *A Contextual-Bandit Approach to Personalized News Article Recommendation* |
| Thompson Sampling (Bayesian linear) | `thompson.py` | Agrawal & Goyal 2013 — *Thompson Sampling for Contextual Bandits with Linear Payoffs* |
| Neural-LinUCB | `neural_linucb.py` | Zhou et al. 2020 — *Neural Contextual Bandits with UCB-based Exploration* |
| ε-greedy + uniform random | `baselines.py` | Baselines for the regret comparison |

## Layout

```
src/
  bandits/
    base.py            # ContextualBandit interface (select / update / beliefs / explain)
    linucb.py          # LinUCB with shared parameters (Sherman-Morrison rank-1 updates)
    thompson.py        # Posterior sampling over a Bayesian linear model
    neural_linucb.py   # Neural feature extractor + LinUCB head
    baselines.py       # Random, epsilon-greedy
  data/
    items.py           # Procedural seed item generator with topic vectors
    simulated_user.py  # Synthetic user preference model for offline regret
  server/
    app.py             # FastAPI: /api/session, /api/feed, /api/event, /api/stats
    session.py         # Per-session bandit instances, in-memory
    store.py           # SQLite event log (sessions, impressions, clicks)
  utils/
    metrics.py         # Cumulative regret, CTR, etc.

static/
  index.html           # Card feed on the left, viz on the right
  app.js               # Polls /api/stats, redraws Chart.js panels
  style.css

scripts/
  run_server.py        # uvicorn entry
  generate_seed_items.py
  fetch_real_articles.py
  simulate_regret.py   # Offline: all algorithms vs synthetic user, dump JSON

config.yaml            # Feature dimension, exploration alpha, neural hidden size, etc.
```

## Quickstart

```powershell
cd C:\Users\tforstrom\Desktop\BanditFeed
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts\fetch_real_articles.py     # writes real RSS articles to data/generated/items.json
python scripts\simulate_regret.py         # writes data/generated/regret.json
python scripts\run_server.py              # starts http://localhost:8000
```

Open `http://localhost:8000` and click items. The right-hand panel updates after every action.

## Netlify Deploy

This repo is configured for a static Netlify demo with `netlify.toml`.
Netlify should publish the repo root and run the no-op build command from the
config file, not Hugo. The static page loads the committed real article catalog
from `data/generated/items.json` and falls back to an in-browser bandit session
when the FastAPI `/api/...` routes are not available.

In the Netlify UI, leave the build command and publish directory unset or let
`netlify.toml` control them. If an old UI setting still says `hugo`, clear it
and redeploy.

The demo ships with a 240-article catalog fetched from real RSS/Atom feeds in
`data/generated/items.json`. To refresh the article database or make it larger,
edit `real_feeds` / `items.n_items` in `config.yaml`, then rerun:

```powershell
.\.venv\Scripts\python.exe scripts\fetch_real_articles.py
```

## What's wired up vs what's a stub

Wired:
- Four bandit algorithms (LinUCB, Thompson, Neural-LinUCB, ε-greedy) + random baseline, all implementing the same interface
- 240-item real article catalog with source URLs, inferred topic vectors, length, and recency features
- Per-session bandit instances behind a FastAPI server
- SQLite event log so you can replay sessions
- Offline regret simulator against a synthetic user with a hidden preference vector
- Frontend with feed, posterior visualization, cumulative regret chart, and "why this pick" panel

Stubs / TODO:
- Full article-body ingestion; the current real-article path stores RSS metadata and links out to source pages
- User auth / persistent sessions across visits
- Off-policy evaluation (IPS / Doubly Robust) on logged data
- Neural-LinUCB *online* feature retraining (current implementation uses a frozen extractor)
- Diversity / novelty objectives layered on top of relevance

## Design notes

- **One bandit per session.** Each visitor gets a fresh instance. The compelling demo is "watch it learn *your* preferences in 20 clicks", not "watch it converge over millions of users."
- **Shared-parameter LinUCB.** Items come and go; a per-arm formulation would be wrong. Instead, action features `x(item) ∈ R^d` are passed to a single shared linear model and the bandit picks `argmax_i x_i^T θ̂ + α √(x_i^T A^{-1} x_i)`.
- **Sherman-Morrison updates.** Both LinUCB and Thompson maintain `A^{-1}` directly via rank-1 updates, so per-step cost is O(d²), not O(d³).
- **Neural-LinUCB uses a pre-trained extractor.** The neural net is initialized with a synthetic pretraining pass against the simulated user, then frozen. Online retraining is the obvious extension but adds complexity that distracts from the bandit math.
