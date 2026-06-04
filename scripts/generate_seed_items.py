"""Generate the seed item catalog used by the demo.

    python scripts/generate_seed_items.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.data.items import generate_items, write_items  # noqa: E402


def main():
    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    items_cfg = cfg.get("items", {})
    out_path = Path(items_cfg.get("output", "data/generated/items.json"))
    n_items = int(items_cfg.get("n_items", 80))
    seed = int(items_cfg.get("seed", 0))

    items = generate_items(n_items=n_items, seed=seed)
    write_items(items, out_path)
    print(f"Wrote {len(items)} items to {out_path}")


if __name__ == "__main__":
    main()
