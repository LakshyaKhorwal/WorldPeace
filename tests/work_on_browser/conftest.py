"""Fixtures for the GitHub Pages (browser-hosted) version in web/.

The site is served as plain static files, exactly as GitHub Pages serves it.
Browser launching and the axe-core audit reuse the helpers of the Python
server's test suite in install/tests/e2e/helpers/browser.py.
"""

from __future__ import annotations

import functools
import http.server
import importlib.util
import socket
import sys
import threading
from pathlib import Path
from typing import Any, Iterator

import pytest

TOP = Path(__file__).resolve().parents[2]
WEB_DIR = TOP / "web"

_spec = importlib.util.spec_from_file_location(
    "worldpeace_browser_helpers", TOP / "install" / "tests" / "e2e" / "helpers" / "browser.py"
)
browser_helpers = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
sys.modules[_spec.name] = browser_helpers  # needed by its dataclasses
_spec.loader.exec_module(browser_helpers)  # type: ignore[union-attr]


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:  # keep test output clean
        pass


@pytest.fixture(scope="session")
def site_url() -> Iterator[str]:
    """Serve web/ on a free localhost port for the whole test session."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    handler = functools.partial(_QuietHandler, directory=str(WEB_DIR))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def browser() -> Iterator[Any]:
    sync_playwright = browser_helpers.require_playwright()
    with sync_playwright() as pw:
        b = browser_helpers.launch_browser(pw)
        try:
            yield b
        finally:
            b.close()


@pytest.fixture
def run_axe() -> Any:
    return browser_helpers.run_axe_audit
