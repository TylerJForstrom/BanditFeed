"""Fetch real RSS/Atom articles into the BanditFeed item catalog.

    python scripts/fetch_real_articles.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.data.items import generate_real_items, write_items  # noqa: E402


def main():
    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    items_cfg = cfg.get("items", {})
    feeds = cfg.get("real_feeds", [])
    out_path = Path(items_cfg.get("output", "data/generated/items.json"))
    n_items = int(items_cfg.get("n_items", 240))
    seed = int(items_cfg.get("seed", 0))

    items = generate_real_items(feeds=feeds, n_items=n_items, seed=seed)
    if not items:
        raise RuntimeError("No real articles fetched from configured feeds.")

    write_items(items, out_path)
    n_sources = len({item.source for item in items})
    print(f"Wrote {len(items)} real articles from {n_sources} sources to {out_path}")


if __name__ == "__main__":
    main()
