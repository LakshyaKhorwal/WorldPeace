"""CLI server entrypoint for `python -m worldpeace`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import uvicorn

from worldpeace.app import create_app
from worldpeace.config import get_settings


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI options and start the WorldPeace Uvicorn server."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        prog="python -m worldpeace",
        description="Run the WorldPeace authoritative multiplayer game host server.",
    )
    parser.add_argument(
        "--host",
        default=settings.host,
        help=f"Bind host address (default: {settings.host})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=settings.port,
        help=f"Bind TCP port (default: {settings.port})",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    app = create_app(settings)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
