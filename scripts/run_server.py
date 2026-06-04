"""Entry point: run the FastAPI app with uvicorn.

    python scripts/run_server.py
or:
    python scripts/run_server.py --host 0.0.0.0 --port 8000 --reload
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402
import yaml  # noqa: E402


def main():
    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    server_cfg = cfg.get("server", {})

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=server_cfg.get("host", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=server_cfg.get("port", 8000))
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    uvicorn.run(
        "src.server.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
