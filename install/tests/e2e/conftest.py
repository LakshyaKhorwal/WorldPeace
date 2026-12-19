"""Pytest fixtures and marker registration for WorldPeace opaque-box E2E tests."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.e2e.helpers.browser import launch_browser, require_playwright  # noqa: E402
from tests.e2e.helpers.client import ApiClient  # noqa: E402
from tests.e2e.helpers.server import LiveServer, start_live_server  # noqa: E402

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E tier and capability markers."""
    markers = (
        "tier1: Tier 1 Category-Partition functional E2E tests",
        "tier2: Tier 2 Boundary Value Analysis & error-path E2E tests",
        "tier3: Tier 3 Pairwise combinatorial cross-feature E2E tests",
        "tier4: Tier 4 Real-world wargame, concurrency, UI, A11y, and clean-checkout scenarios",
        "ui: Playwright browser UI tests",
        "a11y: axe-core WCAG accessibility compliance tests",
        "concurrency: Concurrent session-start and WebSocket burst tests",
        "smoke: E2E-1 infrastructure and opaque-box boundary smoke checks",
    )
    for marker in markers:
        config.addinivalue_line("markers", marker)


@pytest.fixture
def live_server(tmp_path: Path) -> Iterator[LiveServer]:
    """Start an isolated ``python -m worldpeace`` subprocess server for a test."""
    server = start_live_server(tmp_path)
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def api_client(live_server: LiveServer) -> Iterator[ApiClient]:
    """Opaque-box HTTP REST client bound to ``live_server``."""
    with ApiClient(live_server.base_url) as client:
        yield client


@pytest.fixture
def test_clock_enabled(live_server: LiveServer) -> bool:
    """Indicate that ``live_server`` was launched with ``WORLDPEACE_ENABLE_TEST_CLOCK=1``."""
    if live_server.process.poll() is not None:
        pytest.fail(
            f"live_server is not running (returncode={live_server.process.returncode})",
            pytrace=False,
        )
    return True


@pytest.fixture
def playwright_browser() -> Iterator[Browser]:
    """Per-test Chromium/Chrome/Edge browser; fails loudly if unavailable.

    Function-scoped on purpose: Playwright's sync API keeps an asyncio loop
    running on the main thread while it is active, which would make every
    later ``asyncio.run()`` (WebSocket, load and unit tests) fail if the
    browser outlived the test that needed it.
    """
    try:
        sync_playwright = require_playwright()
        with sync_playwright() as playwright:
            browser = launch_browser(playwright, headless=True)
            try:
                yield browser
            finally:
                browser.close()
    except (ImportError, RuntimeError) as exc:
        pytest.fail(str(exc), pytrace=False)


@pytest.fixture
def browser_page(
    playwright_browser: Browser,
    live_server: LiveServer,
) -> Iterator[Page]:
    """Isolated browser context + page navigated to ``live_server.base_url``."""
    context = playwright_browser.new_context()
    page = context.new_page()
    page_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))

    try:
        response = page.goto(live_server.base_url, wait_until="domcontentloaded")
        if response is None or response.status >= 400:
            status = response.status if response is not None else "no-response"
            pytest.fail(
                f"GET {live_server.base_url}/ failed with status {status}",
                pytrace=False,
            )
        yield page
        assert not page_errors, f"Uncaught browser page errors: {page_errors}"
    finally:
        context.close()
