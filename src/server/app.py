"""FastAPI app."""

import html
import json
import time
from pathlib import Path
from typing import Optional

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.bandits import ALGORITHMS
from src.data.items import feature_dim, generate_items, load_items, write_items
from src.server.session import SessionManager
from src.server.store import EventStore


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"
STATIC_DIR = ROOT / "static"


def _load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _ensure_items(server_cfg: dict, items_cfg: dict) -> dict:
    items_path = Path(server_cfg.get("items_path", "data/generated/items.json"))
    if not items_path.exists():
        items = generate_items(
            n_items=int(items_cfg.get("n_items", 80)),
            seed=int(items_cfg.get("seed", 0)),
        )
        write_items(items, items_path)
    return load_items(items_path)


class SessionRequest(BaseModel):
    algorithm: str = "linucb"


class EventRequest(BaseModel):
    session_id: str
    item_id: int
    reward: int


def _article_page(item: dict) -> str:
    raw_title = str(item.get("title", "Untitled article"))
    raw_source = str(item.get("source", "BanditFeed"))
    raw_topic = str(item.get("dominant_topic", "article"))
    raw_length = str(item.get("length_bucket", "medium"))
    raw_snippet = str(item.get("snippet", ""))
    title = html.escape(raw_title)
    source = html.escape(raw_source)
    topic = html.escape(raw_topic)
    length = html.escape(raw_length)
    snippet = html.escape(raw_snippet)
    body = [
        raw_snippet,
        (
            f"This generated demo article represents the kind of {raw_topic} content "
            "BanditFeed can rank while it learns from a reader's clicks."
        ),
        (
            "The recommendation engine does not need the article text itself; it "
            "uses compact article features such as topic, length, and recency to "
            "estimate what the current reader is most likely to click next."
        ),
    ]
    paragraphs = "\n".join(f"<p>{html.escape(text)}</p>" for text in body)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <link rel="icon" href="/static/favicon.svg" type="image/svg+xml">
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      margin: 0;
      background: #0d1117;
      color: #c9d1d9;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.65;
    }}
    main {{
      width: min(760px, calc(100% - 32px));
      margin: 0 auto;
      padding: 48px 0 64px;
    }}
    a {{ color: #58a6ff; text-decoration: none; }}
    .meta {{
      color: #8b949e;
      font-size: 0.85rem;
      letter-spacing: 0.02em;
      text-transform: uppercase;
    }}
    h1 {{ color: #f0f6fc; line-height: 1.12; margin: 14px 0 18px; }}
    .lede {{
      color: #a9b6c4;
      border-left: 3px solid #58a6ff;
      padding-left: 16px;
      margin: 24px 0;
    }}
  </style>
</head>
<body>
  <main>
    <a href="/">Back to BanditFeed</a>
    <div class="meta">{source} · {topic} · {length}</div>
    <h1>{title}</h1>
    <div class="lede">{snippet}</div>
    {paragraphs}
  </main>
</body>
</html>"""


def create_app() -> FastAPI:
    config = _load_config()
    server_cfg = config.get("server", {})
    items_cfg = config.get("items", {})
    items_data = _ensure_items(server_cfg, items_cfg)
    feat_dim = int(items_data.get("feature_dim", feature_dim()))

    manager = SessionManager(items_data["items"], feat_dim, config)
    store = EventStore(server_cfg.get("db_path", "data/generated/events.sqlite3"))

    app = FastAPI(title="BanditFeed")

    @app.get("/api/algorithms")
    def list_algorithms():
        return {
            "algorithms": list(ALGORITHMS.keys()),
            "default": server_cfg.get("default_algorithm", "linucb"),
        }

    @app.get("/api/items_meta")
    def items_meta():
        return {
            "topics": items_data["topics"],
            "length_buckets": items_data["length_buckets"],
            "feature_dim": feat_dim,
            "n_items": len(items_data["items"]),
        }

    @app.post("/api/session")
    def create_session(req: SessionRequest):
        try:
            s = manager.create_session(req.algorithm)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        store.add_session(s["session_id"], s["algorithm"], s["created_at"])
        return s

    @app.get("/api/feed/{session_id}")
    def feed(session_id: str, k: Optional[int] = None):
        k = int(k) if k is not None else int(server_cfg.get("batch_size", 5))
        try:
            return {"items": manager.get_feed(session_id, k=k)}
        except KeyError:
            raise HTTPException(status_code=404, detail="session not found")

    @app.post("/api/event")
    def event(req: EventRequest):
        try:
            res = manager.record_event(req.session_id, req.item_id, req.reward)
        except KeyError:
            raise HTTPException(status_code=404, detail="session not found")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        store.add_event(
            req.session_id, int(time.time()), req.item_id, req.reward, 0.0,
        )
        return res

    @app.get("/api/stats/{session_id}")
    def stats(session_id: str):
        try:
            return manager.stats(session_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="session not found")

    @app.get("/api/regret")
    def regret():
        sim_cfg = config.get("simulation", {})
        path = Path(sim_cfg.get("regret_output", "data/generated/regret.json"))
        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail="no regret data; run scripts/simulate_regret.py first",
            )
        with open(path) as f:
            return json.load(f)

    @app.get("/article/{item_id}", response_class=HTMLResponse)
    def article(item_id: int):
        items = items_data["items"]
        if item_id < 0 or item_id >= len(items):
            raise HTTPException(status_code=404, detail="article not found")
        return HTMLResponse(_article_page(items[item_id]))

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
