"""Tier 4 Playwright + axe-core WCAG 2.0 AA Accessibility Audit Tests (Scenarios S7 & S8).

Strictly opaque-box: ZERO imports from ``worldpeace.*``.
Collection-safe: ZERO top-level runtime imports from ``playwright`` or ``axe_playwright_python``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
import contextlib
import re
import time
from typing import TYPE_CHECKING, Any

import pytest

from tests.e2e.helpers.browser import run_axe_audit
from tests.e2e.helpers.client import (
    ApiClient,
    expected_grid_size,
    in_euclidean_vicinity,
)
from tests.e2e.helpers.server import LiveServer

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Locator, Page


# ---------------------------------------------------------------------------
# Local Collection-Safe Opaque-Box UI, State & BFS Helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _open_player_context(browser: Browser, base_url: str) -> Iterator[Page]:
    """Open an isolated browser context + page, enforcing zero uncaught page errors."""
    context = browser.new_context()
    page = context.new_page()
    page_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    try:
        response = page.goto(base_url, wait_until="domcontentloaded")
        assert response is not None and response.status < 400, (
            f"Failed to load {base_url}: status={response.status if response else None}"
        )
        yield page
        assert not page_errors, f"Uncaught browser page errors: {page_errors}"
    finally:
        context.close()


def _extract_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the PlayerGameView dictionary from REST or WebSocket payloads."""
    if isinstance(payload.get("self_view"), dict):
        return payload["self_view"]
    if isinstance(payload.get("view"), dict):
        return payload["view"]
    return payload


def _players_list(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the public player list from a REST game payload."""
    view = _extract_view(payload)
    players = view.get("players")
    if isinstance(players, list):
        return players
    public_players = payload.get("players_public")
    if isinstance(public_players, list):
        return public_players
    return []


def _is_alive(player: dict[str, Any]) -> bool:
    """Return True when a PublicPlayerView dict represents an alive player."""
    return player.get("status") == "alive" or player.get("alive") is True


def _player_pos(payload: dict[str, Any], player_id: str) -> tuple[int, int]:
    """Return the integer ``(x, y)`` board position of a living player."""
    for entry in _players_list(payload):
        if entry.get("player_id") == player_id:
            x, y = entry.get("x"), entry.get("y")
            assert x is not None and y is not None, (
                f"Player {player_id!r} has no coordinates: {entry}"
            )
            return (int(x), int(y))
    raise AssertionError(f"Player {player_id!r} not found in payload players list.")


def _occupied_tiles(
    payload: dict[str, Any],
    *,
    exclude_id: str | None = None,
) -> set[tuple[int, int]]:
    """Return all coordinates currently occupied by alive players."""
    occupied: set[tuple[int, int]] = set()
    for entry in _players_list(payload):
        if not _is_alive(entry):
            continue
        if exclude_id is not None and entry.get("player_id") == exclude_id:
            continue
        x, y = entry.get("x"), entry.get("y")
        if x is not None and y is not None:
            occupied.add((int(x), int(y)))
    return occupied


def _bfs_path(
    start: tuple[int, int],
    goal_fn: Callable[[tuple[int, int]], bool],
    grid_size: int,
    blocked: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Compute shortest orthogonal path from *start* to any cell matching *goal_fn*."""
    if goal_fn(start):
        return []

    queue: deque[tuple[tuple[int, int], list[tuple[int, int]]]] = deque([(start, [])])
    visited: set[tuple[int, int]] = {start}
    deltas = ((1, 0), (-1, 0), (0, 1), (0, -1))

    while queue:
        (cx, cy), path = queue.popleft()
        for dx, dy in deltas:
            nx, ny = cx + dx, cy + dy
            nxt = (nx, ny)
            if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                continue
            if nxt in visited or nxt in blocked:
                continue
            next_path = [*path, nxt]
            if goal_fn(nxt):
                return next_path
            visited.add(nxt)
            queue.append((nxt, next_path))

    raise AssertionError(
        f"No orthogonal path found from {start} on {grid_size}x{grid_size} grid "
        f"(blocked={len(blocked)} tiles)."
    )


def _select_country_option(
    select_loc: Locator,
    country_code: str,
    *,
    timeout_s: float = 5.0,
) -> None:
    """Wait for country ``<option>``s to populate and select *country_code*."""
    deadline = time.monotonic() + timeout_s
    upper_code = country_code.strip().upper()
    options: list[dict[str, str]] = []
    while True:
        options = select_loc.evaluate(
            """(el) => Array.from(el.options).map(o => ({value: o.value, text: o.textContent || ''}))"""
        )
        for opt in options:
            if opt["value"].strip().upper() == upper_code:
                select_loc.select_option(value=opt["value"])
                return
        for opt in options:
            if upper_code in opt["text"].upper() and opt["value"]:
                select_loc.select_option(value=opt["value"])
                return
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    raise AssertionError(
        f"Country {country_code!r} not found in <select>: {options[:10]}"
    )


def _create_scope(page: Page) -> Locator:
    """Locate the Create Game form/section without colliding with Join Game."""
    return (
        page.locator("section, form")
        .filter(has=page.get_by_role("button", name=re.compile(r"create\s*game", re.I)))
        .first
    )


def _join_scope(page: Page) -> Locator:
    """Locate the Join Game form/section without colliding with Create Game."""
    return (
        page.locator("section, form")
        .filter(has=page.get_by_role("button", name=re.compile(r"join", re.I)))
        .first
    )


def _create_game_via_ui(
    host_page: Page,
    *,
    host_name: str,
    country_code: str,
    max_players: int,
    starting_points: int,
    session_time_utc: str = "22:00",
) -> tuple[str, str | None]:
    """Create a game through the Lobby Create Game form and return ``(game_id, host_token)``."""
    from playwright.sync_api import expect

    scope = _create_scope(host_page)
    scope.get_by_label(re.compile(r"host\s*name|your\s*name|name", re.I)).first.fill(
        host_name
    )
    country_select = scope.get_by_label(re.compile(r"country|avatar", re.I)).first
    _select_country_option(country_select, country_code)

    max_input = scope.get_by_label(re.compile(r"max.*player|player\s*count", re.I))
    if max_input.count() > 0:
        max_input.first.fill(str(max_players))

    sp_input = scope.get_by_label(
        re.compile(r"starting.*point|starting.*ap|initial.*point", re.I)
    )
    if sp_input.count() > 0:
        sp_input.first.fill(str(starting_points))

    time_input = scope.get_by_label(re.compile(r"session.*time|utc", re.I))
    if time_input.count() > 0:
        time_input.first.fill(session_time_utc)

    with host_page.expect_response(
        lambda resp: "/api/games" in resp.url
        and resp.request.method == "POST"
        and not resp.url.endswith("/join")
    ) as resp_info:
        scope.get_by_role("button", name=re.compile(r"create\s*game", re.I)).first.click()

    resp = resp_info.value
    assert resp.status == 201, f"Create game via UI failed ({resp.status}): {resp.text()}"
    body = resp.json()
    game_id = str(body["game_id"])
    host_token = body.get("host_token")

    expect(host_page.locator("body")).to_contain_text(game_id)
    return game_id, str(host_token) if host_token is not None else None


def _join_game_via_ui(
    player_page: Page,
    *,
    game_id: str,
    player_name: str,
    country_code: str,
) -> str:
    """Join an existing lobby through the Join Game form and return ``player_id``."""
    scope = _join_scope(player_page)
    scope.get_by_label(re.compile(r"game\s*id|invite", re.I)).first.fill(game_id)
    scope.get_by_label(re.compile(r"player\s*name|your\s*name|name", re.I)).first.fill(
        player_name
    )
    country_select = scope.get_by_label(re.compile(r"country|avatar", re.I)).first
    _select_country_option(country_select, country_code)

    with player_page.expect_response(
        lambda resp: f"/api/games/{game_id}/join" in resp.url and resp.request.method == "POST"
    ) as resp_info:
        scope.get_by_role("button", name=re.compile(r"join", re.I)).first.click()

    resp = resp_info.value
    assert resp.status == 202, f"Join game via UI failed ({resp.status}): {resp.text()}"
    return str(resp.json()["player_id"])


def _approve_player_via_ui(host_page: Page, player_name: str) -> None:
    """Approve a pending player in the Host Approval queue."""
    row = (
        host_page.locator("li, tr, div, article")
        .filter(has_text=player_name)
        .filter(has=host_page.get_by_role("button", name=re.compile(r"approve", re.I)))
        .first
    )
    row.get_by_role("button", name=re.compile(r"approve", re.I)).first.click()


def _grid_cell(page: Page, x: int, y: int) -> Locator:
    """Locate ``<button role="gridcell">`` at 0-indexed coordinates ``(x, y)``."""
    return page.get_by_role("grid").get_by_role("row").nth(y).get_by_role("gridcell").nth(x)


def _action_button(page: Page, label_pattern: str) -> Locator:
    """Locate one of the 4 core action mode buttons by accessible name."""
    return page.get_by_role("button", name=re.compile(label_pattern, re.I)).first


def _status_panel(page: Page) -> Locator:
    """Locate the player's self-status panel displaying hearts and AP."""
    return (
        page.locator("section, aside, div")
        .filter(has_text=re.compile(r"\bhearts?\b", re.I))
        .filter(has_text=re.compile(r"\b(ap|action\s*points?)\b", re.I))
        .first
    )


def _read_dom_ap(page: Page) -> int:
    """Parse current AP integer from the player's self-status panel."""
    panel_text = _status_panel(page).inner_text()
    match = re.search(
        r"(?:action\s*points?|ap)\D*(\d+)|\b(\d+)\s*(?:ap|action\s*points?)",
        panel_text,
        re.I,
    )
    assert match is not None, f"Could not parse AP from status panel: {panel_text!r}"
    return int(match.group(1) or match.group(2))


def _assert_stat_value(page: Page, stat_name: str, value: int, *, timeout_ms: int = 5000) -> None:
    """Assert the self-status panel displays the expected numeric stat."""
    from playwright.sync_api import expect

    if stat_name == "ap":
        pat = re.compile(
            rf"(?:action\s*points?|ap)\s*:?\s*{value}\b|\b{value}\s*(?:ap|action\s*points?)",
            re.I,
        )
    elif stat_name == "hearts":
        pat = re.compile(rf"hearts?\s*:?\s*{value}\b|\b{value}\s*hearts?", re.I)
    elif stat_name == "range":
        pat = re.compile(rf"range\s*:?\s*{value}\b|\b{value}\s*range", re.I)
    else:
        raise ValueError(f"Unsupported stat_name: {stat_name}")
    expect(_status_panel(page)).to_contain_text(pat, timeout=timeout_ms)


def _assert_button_disabled(btn: Locator, expected: bool, *, timeout_ms: int = 5000) -> None:
    """Wait until *btn* disabled/aria-disabled state matches *expected*."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while True:
        is_dis = btn.is_disabled() or btn.get_attribute("aria-disabled") == "true"
        if is_dis is expected:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"Expected button disabled={expected}, got disabled={btn.is_disabled()}, "
                f"aria-disabled={btn.get_attribute('aria-disabled')!r}"
            )
        time.sleep(0.05)


def _ensure_ui_ap(
    page: Page,
    api_client: ApiClient,
    game_id: str,
    host_token: str | None,
    min_ap: int,
) -> int:
    """Advance 24h session ticks via test clock until DOM shows >= *min_ap*."""
    cur_ap = _read_dom_ap(page)
    while cur_ap < min_ap:
        tick_resp = api_client.advance_session(game_id, host_token=host_token)
        assert tick_resp.status_code == 200, tick_resp.text
        cur_ap += 1
        _assert_stat_value(page, "ap", cur_ap)
    return cur_ap


def _ui_move_into_vicinity_and_eliminate(
    attacker_page: Page,
    api_client: ApiClient,
    game_id: str,
    host_token: str | None,
    attacker_id: str,
    attacker_name: str,
    target_id: str,
    *,
    attacker_range: int = 3,
) -> None:
    """Drive BFS UI ``Move`` clicks into Euclidean vicinity of *target_id* and click ``Attack`` 3 times."""
    from playwright.sync_api import expect

    pub = api_client.get_game(game_id).json()
    grid_size = int(pub["grid_size"])
    start = _player_pos(pub, attacker_id)
    target_pos = _player_pos(pub, target_id)
    blocked = _occupied_tiles(pub, exclude_id=attacker_id)
    path = _bfs_path(
        start,
        lambda pos: in_euclidean_vicinity(pos, target_pos, attacker_range),
        grid_size,
        blocked,
    )

    cur_ap = _ensure_ui_ap(
        attacker_page,
        api_client,
        game_id,
        host_token,
        len(path) + 3,
    )

    for nx, ny in path:
        _action_button(attacker_page, r"\bmove\b").click()
        target_cell = _grid_cell(attacker_page, nx, ny)
        target_cell.click()
        expect(target_cell).to_have_attribute(
            "aria-label", re.compile(re.escape(attacker_name), re.I)
        )
        cur_ap -= 1
        _assert_stat_value(attacker_page, "ap", cur_ap)

    for _ in range(3):
        now_pub = api_client.get_game(game_id).json()
        target_rec = next(
            p for p in _players_list(now_pub) if p.get("player_id") == target_id
        )
        if not _is_alive(target_rec):
            break
        _action_button(attacker_page, r"\battack\b").click()
        _grid_cell(attacker_page, target_pos[0], target_pos[1]).click()
        cur_ap -= 1
        _assert_stat_value(attacker_page, "ap", cur_ap)


# ---------------------------------------------------------------------------
# Tier 4 Accessibility Audit Tests (S7 & S8)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
@pytest.mark.ui
@pytest.mark.a11y
def test_f16_t4_axe_wcag_aa_lobby_and_registration(
    playwright_browser: Browser,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[S7] Playwright + axe-core WCAG 2.0 AA audit across Lobby, Error Banner, and Approval Queue.

    - Scenario: S7
    - Feature IDs: F2, F3, F16, F18
    - Tier: Tier 4 (Playwright + axe-core Accessibility Audit)
    - Technique: Accessibility Audit / Workload (WCAG 2.0 A & AA across multi-state Lobby UI)
    - ORIGINAL_REQUEST.md: R4, AC9
    """
    from playwright.sync_api import expect

    countries_resp = api_client.countries()
    assert countries_resp.status_code == 200, countries_resp.text
    codes = [str(c["code"]) for c in countries_resp.json()["countries"]]
    assert len(codes) >= 2

    with _open_player_context(playwright_browser, live_server.base_url) as host_page:
        # State 1: Initial Lobby (Create Game & Join Game forms)
        assert host_page.locator("header").count() >= 1, "Expected <header> landmark"
        assert host_page.locator("main").count() >= 1, "Expected <main> landmark"
        assert host_page.locator("section").count() >= 1, "Expected <section> landmarks"
        assert host_page.get_by_role("heading", level=1).count() >= 1, "Expected <h1> heading"

        create_scope = _create_scope(host_page)
        join_scope = _join_scope(host_page)
        expect(create_scope).to_be_visible()
        expect(join_scope).to_be_visible()

        assert create_scope.get_by_label(re.compile(r"host\s*name|your\s*name|name", re.I)).count() >= 1
        assert create_scope.get_by_label(re.compile(r"country|avatar", re.I)).count() >= 1
        assert join_scope.get_by_label(re.compile(r"game\s*id|invite", re.I)).count() >= 1
        assert join_scope.get_by_label(re.compile(r"player\s*name|your\s*name|name", re.I)).count() >= 1
        assert join_scope.get_by_label(re.compile(r"country|avatar", re.I)).count() >= 1

        # Wait for country options to populate before auditing initial lobby
        _select_country_option(
            join_scope.get_by_label(re.compile(r"country|avatar", re.I)).first,
            codes[0],
        )

        audit_initial = run_axe_audit(host_page, tags=["wcag2a", "wcag2aa"])
        assert not audit_initial.critical_and_serious, audit_initial.format_violations(
            only_critical_serious=True
        )

        # State 2: Lobby Error Banner (submit Join Game with nonexistent game_id)
        join_scope.get_by_label(re.compile(r"game\s*id|invite", re.I)).first.fill(
            "nonexistent-e2e-game"
        )
        join_scope.get_by_label(re.compile(r"player\s*name|your\s*name|name", re.I)).first.fill(
            "ErrorCheckPlayer"
        )
        _select_country_option(
            join_scope.get_by_label(re.compile(r"country|avatar", re.I)).first,
            codes[0],
        )
        join_scope.get_by_role("button", name=re.compile(r"join", re.I)).first.click()

        error_banner = (
            host_page.locator('[role="alert"], [aria-live="assertive"], [aria-live="polite"]')
            .filter(has_text=re.compile(r"\S"))
            .first
        )
        expect(error_banner).to_be_visible()

        audit_error = run_axe_audit(host_page, tags=["wcag2a", "wcag2aa"])
        assert not audit_error.critical_and_serious, audit_error.format_violations(
            only_critical_serious=True
        )

        # State 3: Host Pending Approval Queue
        host_page.reload(wait_until="domcontentloaded")
        game_id, _ = _create_game_via_ui(
            host_page,
            host_name="A11yLobbyHost",
            country_code=codes[0],
            max_players=3,
            starting_points=14,
        )
        join_resp = api_client.join_game(game_id, "PendingAlly", codes[1])
        assert join_resp.status_code == 202, join_resp.text

        pending_row = (
            host_page.locator("li, tr, div, article")
            .filter(has_text="PendingAlly")
            .filter(has=host_page.get_by_role("button", name=re.compile(r"approve", re.I)))
            .first
        )
        expect(pending_row).to_be_visible()
        expect(
            pending_row.get_by_role("button", name=re.compile(r"approve", re.I)).first
        ).to_be_visible()
        expect(
            pending_row.get_by_role("button", name=re.compile(r"reject", re.I)).first
        ).to_be_visible()

        audit_queue = run_axe_audit(host_page, tags=["wcag2a", "wcag2aa"])
        assert not audit_queue.critical_and_serious, audit_queue.format_violations(
            only_critical_serious=True
        )


@pytest.mark.tier4
@pytest.mark.ui
@pytest.mark.a11y
def test_f16_t4_axe_wcag_aa_active_board_jury_and_victory(
    playwright_browser: Browser,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[S8] Playwright + axe-core WCAG 2.0 AA audit across Active Board, 0-AP, Jury, and Victory views.

    - Scenario: S8
    - Feature IDs: F6, F7, F8, F9, F10, F11, F16, F18
    - Tier: Tier 4 (Playwright + axe-core Accessibility Audit)
    - Technique: Accessibility Audit / Workload (WCAG 2.0 A & AA across live multi-player gameplay states)
    - ORIGINAL_REQUEST.md: R4, AC9
    """
    from playwright.sync_api import expect

    countries_resp = api_client.countries()
    assert countries_resp.status_code == 200, countries_resp.text
    codes = [str(c["code"]) for c in countries_resp.json()["countries"]]
    assert len(codes) >= 3

    with (
        _open_player_context(playwright_browser, live_server.base_url) as host_page,
        _open_player_context(playwright_browser, live_server.base_url) as p2_page,
        _open_player_context(playwright_browser, live_server.base_url) as p3_page,
    ):
        game_id, host_token = _create_game_via_ui(
            host_page,
            host_name="A11yHost",
            country_code=codes[0],
            max_players=3,
            starting_points=14,
        )
        _ = _join_game_via_ui(
            p2_page,
            game_id=game_id,
            player_name="A11yVictim",
            country_code=codes[1],
        )
        _ = _join_game_via_ui(
            p3_page,
            game_id=game_id,
            player_name="A11yZero",
            country_code=codes[2],
        )

        _approve_player_via_ui(host_page, "A11yVictim")
        _approve_player_via_ui(host_page, "A11yZero")
        host_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

        for page in (host_page, p2_page, p3_page):
            expect(page.get_by_role("grid")).to_be_visible()

        pub = api_client.get_game(game_id).json()
        expected_n = expected_grid_size(3)
        assert int(pub["grid_size"]) == expected_n == 7

        players_by_name = {p["name"]: p for p in _players_list(pub)}
        host_id = str(players_by_name["A11yHost"]["player_id"])
        p2_id = str(players_by_name["A11yVictim"]["player_id"])
        p3_id = str(players_by_name["A11yZero"]["player_id"])

        # State 1: Active n x n Grid & Descriptive aria-label Audit
        assert host_page.locator("header").count() >= 1
        assert host_page.locator("main").count() >= 1
        assert host_page.locator("section").count() >= 1
        assert host_page.get_by_role("heading", level=1).count() >= 1

        grid = host_page.get_by_role("grid")
        expect(grid.get_by_role("row")).to_have_count(expected_n)
        expect(grid.get_by_role("gridcell")).to_have_count(expected_n * expected_n)

        cells_snapshot: list[list[dict[str, str]]] = grid.evaluate(
            """(el) => Array.from(el.querySelectorAll('[role="row"]')).map((row) =>
                Array.from(row.querySelectorAll('[role="gridcell"]')).map((cell) => ({
                    tagName: cell.tagName,
                    ariaLabel: cell.getAttribute('aria-label') || '',
                }))
            )"""
        )
        assert len(cells_snapshot) == expected_n
        occupied_by_coord = {
            (int(p["x"]), int(p["y"])): p
            for p in _players_list(pub)
            if _is_alive(p)
        }
        for y, row_cells in enumerate(cells_snapshot):
            assert len(row_cells) == expected_n
            for x, cell_info in enumerate(row_cells):
                assert cell_info["tagName"] == "BUTTON", (
                    f"Gridcell ({x}, {y}) must be <button>, got {cell_info['tagName']}"
                )
                label = cell_info["ariaLabel"].strip()
                assert label, f"Gridcell ({x}, {y}) has empty aria-label"
                if (x, y) in occupied_by_coord:
                    occ = occupied_by_coord[(x, y)]
                    occ_name = str(occ.get("name", ""))
                    occ_country = str(occ.get("country_name", ""))
                    assert occ_name in label or occ_country in label, (
                        f"Occupied cell ({x}, {y}) aria-label {label!r} missing "
                        f"{occ_name!r} / {occ_country!r}"
                    )
                else:
                    assert re.search(r"empty|vacant|open|row|col", label, re.I), (
                        f"Empty cell ({x}, {y}) aria-label {label!r} lacks descriptive text"
                    )

        for action_pat in (r"\bmove\b", r"\battack\b", r"\bgive\s*ap\b", r"\bextend\s*range\b"):
            btn = _action_button(host_page, action_pat)
            expect(btn).to_be_visible()
            acc_name = (btn.get_attribute("aria-label") or btn.inner_text() or "").strip()
            assert acc_name, f"Action button matching {action_pat!r} lacks accessible name"

        audit_board = run_axe_audit(host_page, tags=["wcag2a", "wcag2aa"])
        assert not audit_board.critical_and_serious, audit_board.format_violations(
            only_critical_serious=True
        )

        # State 2: 0-AP Disabled Controls on p3_page (14 AP -> 7 Extend Range clicks -> 0 AP)
        for remaining_ap in range(12, -1, -2):
            _action_button(p3_page, r"\bextend\s*range\b").click()
            _assert_stat_value(p3_page, "ap", remaining_ap)

        for action_pat in (r"\bmove\b", r"\battack\b", r"\bgive\s*ap\b", r"\bextend\s*range\b"):
            _assert_button_disabled(_action_button(p3_page, action_pat), True)

        p3_pos = _player_pos(pub, p3_id)
        expect(_grid_cell(p3_page, p3_pos[0], p3_pos[1])).to_have_attribute(
            "aria-label", re.compile(r"A11yZero", re.I)
        )

        audit_zero_ap = run_axe_audit(p3_page, tags=["wcag2a", "wcag2aa"])
        assert not audit_zero_ap.critical_and_serious, audit_zero_ap.format_violations(
            only_critical_serious=True
        )

        # State 3: Eliminated / Jury Panel on p2_page
        _ui_move_into_vicinity_and_eliminate(
            host_page,
            api_client,
            game_id,
            host_token,
            host_id,
            "A11yHost",
            p2_id,
        )

        expect(_status_panel(p2_page)).to_contain_text(
            re.compile(r"eliminat|dead|0\s*hearts?", re.I)
        )
        expect(p2_page.locator("body")).to_contain_text("A11yHost")

        jury_panel = (
            p2_page.locator("section, div, aside")
            .filter(has=p2_page.get_by_role("heading", name=re.compile(r"jury", re.I)))
            .first
        )
        expect(jury_panel).to_be_visible()
        expect(jury_panel.locator("select").first).to_be_visible()
        expect(jury_panel.get_by_role("button", name=re.compile(r"vote", re.I)).first).to_be_visible()

        audit_jury = run_axe_audit(p2_page, tags=["wcag2a", "wcag2aa"])
        assert not audit_jury.critical_and_serious, audit_jury.format_violations(
            only_critical_serious=True
        )

        # State 4: Victory Banner on host_page after eliminating p3
        _ui_move_into_vicinity_and_eliminate(
            host_page,
            api_client,
            game_id,
            host_token,
            host_id,
            "A11yHost",
            p3_id,
        )

        victory_banner = (
            host_page.locator('[role="status"], [role="alert"], section, div')
            .filter(has_text=re.compile(r"victory|winner|wins|finished", re.I))
            .filter(has_text="A11yHost")
            .first
        )
        expect(victory_banner).to_be_visible()

        audit_victory = run_axe_audit(host_page, tags=["wcag2a", "wcag2aa"])
        assert not audit_victory.critical_and_serious, audit_victory.format_violations(
            only_critical_serious=True
        )
