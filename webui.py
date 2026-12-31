"""Starts the ML-SHARP Desktop backend.

The Electron app runs this file. For a browser instead, run `uv run python webui.py`.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from sharp_desktop.engines.sharp import SharpEngine
from sharp_desktop.web import create_app

LOGGER = logging.getLogger(__name__)

# Next to this file, so that the working directory does not decide where results go.
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def main() -> None:
    """Parse the command line and serve until the process is stopped."""
    parser = argparse.ArgumentParser(description="ML-SHARP Desktop backend")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind to")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--preload", action="store_true", help="Preload model on startup")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logging.getLogger("werkzeug").setLevel(logging.ERROR)

    engine = SharpEngine()
    if args.preload:
        engine.load()

    LOGGER.info("Starting WebUI at http://%s:%s", args.host, args.port)
    create_app(engine, OUTPUT_DIR).run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
