"""Tier 1 Category-Partition opaque-box E2E tests for Features F15–F17.

Features covered:
- F15: Real-Time Concurrent Broadcast (WebSocket ``/api/games/{id}/ws``)
- F16: Accessible Clickable UI & WCAG 2.0 AA Compliance
- F17: Hosting Docs, Rules Spec & R5 Attribution

All tests are strictly opaque-box (zero ``worldpeace.*`` imports), collection-safe
(zero top-level runtime ``playwright`` or ``axe_playwright_python`` imports), and
fail-loud (zero ``pytest.skip`` calls).
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Iterator
import contextlib
from pathlib import Path
import re
import time
import tomllib
from typing import TYPE_CHECKING, Any

import pytest

from tests.e2e.helpers.browser import run_axe_audit
from tests.e2e.helpers.client import (
    ActiveGameSetup,
    ApiClient,
    PlayerCreds,
    WsSession,
    assert_fog_of_war_redacted,
    expected_grid_size,
    in_euclidean_vicinity,
    setup_active_game,
)
from tests.e2e.helpers.server import LiveServer

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Locator, Page

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Repository top level: LICENSE, ATTRIBUTIONS.md and docs/ live one level above install/.
_TOP_ROOT = _REPO_ROOT.parent
_ORTHOGONAL_DELTAS = ((1, 0), (-1, 0), (0, 1), (0, -1))


# ---------------------------------------------------------------------------
# Opaque-box REST / WS payload & pathing helpers
# ---------------------------------------------------------------------------


def _extract_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract a ``PlayerGameView`` dict from REST or WebSocket JSON payloads."""
    if isinstance(payload.get("view"), dict):
        return payload["view"]
    if isinstance(payload.get("self_view"), dict):
        return payload["self_view"]
    if "self_state" in payload or "self" in payload:
        return payload
    raise AssertionError(
        f"Expected view/self_view/self_state in payload, got keys: {sorted(payload)}"
    )


def _extract_self_state(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract the viewer's private ``self_state`` dict from a payload."""
    view = _extract_view(payload)
    state = view.get("self_state")
    if isinstance(state, dict):
        return state
    alt = view.get("self")
    if isinstance(alt, dict):
        return alt
    raise AssertionError(f"Missing self_state in payload: {sorted(view.keys())}")


def _extract_players(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the public player roster list from a REST or WS payload."""
    if isinstance(payload.get("players_public"), list):
        return payload["players_public"]
    if isinstance(payload.get("players"), list):
        return payload["players"]
    view = _extract_view(payload)
    if isinstance(view.get("players"), list):
        return view["players"]
    if isinstance(view.get("players_public"), list):
        return view["players_public"]
    raise AssertionError(f"Could not locate public players list in payload: {sorted(payload)}")


def _extract_seq(payload: dict[str, Any]) -> int:
    """Extract monotonic ``state_seq`` from a WS frame or view payload."""
    if payload.get("state_seq") is not None:
        return int(payload["state_seq"])
    view = _extract_view(payload)
    if view.get("state_seq") is not None:
        return int(view["state_seq"])
    raise AssertionError(f"Missing state_seq in payload: {sorted(payload.keys())}")


def _find_player(players: list[dict[str, Any]], player_id: str) -> dict[str, Any]:
    """Return the public player entry matching *player_id*."""
    for entry in players:
        if entry.get("player_id") == player_id:
            return entry
    raise AssertionError(f"Player {player_id!r} not found in players list")


def _is_alive(entry: dict[str, Any]) -> bool:
    """Return True when a public player entry represents a living player."""
    status = entry.get("status")
    if status is not None:
        if "alive" in entry:
            assert entry["alive"] is (status == "alive")
        return status == "alive"
    if "alive" in entry:
        return bool(entry["alive"])
    raise AssertionError(f"Public player entry lacks status/alive fields: {entry}")


def _occupied_tiles(payload: dict[str, Any], *, exclude_id: str | None = None) -> set[tuple[int, int]]:
    """Return coordinates occupied by alive players in *payload*."""
    occupied: set[tuple[int, int]] = set()
    for entry in _extract_players(payload):
        if not _is_alive(entry):
            continue
        if exclude_id is not None and entry.get("player_id") == exclude_id:
            continue
        x, y = entry.get("x"), entry.get("y")
        if x is not None and y is not None:
            occupied.add((int(x), int(y)))
    return occupied


def _player_pos(payload: dict[str, Any], player_id: str) -> tuple[int, int]:
    """Return integer ``(x, y)`` coordinates for an alive player."""
    entry = _find_player(_extract_players(payload), player_id)
    x, y = entry.get("x"), entry.get("y")
    assert x is not None and y is not None, f"Player {player_id!r} has no coordinates: {entry}"
    return (int(x), int(y))


def _first_empty_neighbor(
    grid_size: int,
    pos: tuple[int, int],
    occupied: set[tuple[int, int]],
) -> tuple[int, int]:
    """Find an in-bounds orthogonal neighbor of *pos* not in *occupied*."""
    px, py = pos
    for dx, dy in _ORTHOGONAL_DELTAS:
        nx, ny = px + dx, py + dy
        if 0 <= nx < grid_size and 0 <= ny < grid_size and (nx, ny) not in occupied:
            return (nx, ny)
    raise AssertionError(f"No empty orthogonal neighbor around {pos} on {grid_size}x{grid_size}")


def _bfs_path(
    grid_size: int,
    start: tuple[int, int],
    goals: set[tuple[int, int]],
    occupied: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Compute shortest orthogonal path from *start* to any cell in *goals*."""
    if start in goals:
        return []
    queue: deque[tuple[int, int]] = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while queue:
        cx, cy = queue.popleft()
        for dx, dy in _ORTHOGONAL_DELTAS:
            nx, ny = cx + dx, cy + dy
            nxt = (nx, ny)
            if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                continue
            if nxt in occupied or nxt in parent:
                continue
            parent[nxt] = (cx, cy)
            if nxt in goals:
                path: list[tuple[int, int]] = []
                cur: tuple[int, int] | None = nxt
                while cur is not None and cur != start:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            queue.append(nxt)
    raise AssertionError(f"No orthogonal path from {start} on {grid_size}x{grid_size}")


def _move_into_vicinity_rest(
    client: ApiClient,
    game_id: str,
    mover_id: str,
    mover_token: str,
    target_id: str,
    host_token: str,
    *,
    reserve_ap: int = 3,
) -> None:
    """Move *mover_id* via REST until *target_id* is within Euclidean range."""
    resp = client.get_game(game_id, token=mover_token)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    grid_size = int(data["grid_size"])
    self_state = _extract_self_state(data)
    mover_pos = (int(self_state["x"]), int(self_state["y"]))
    mover_range = int(self_state["range"])
    target_pos = _player_pos(data, target_id)

    if not in_euclidean_vicinity(mover_pos, target_pos, mover_range):
        occupied = _occupied_tiles(data, exclude_id=mover_id)
        goals = {
            (gx, gy)
            for gx in range(grid_size)
            for gy in range(grid_size)
            if (gx, gy) not in occupied and in_euclidean_vicinity((gx, gy), target_pos, mover_range)
        }
        path = _bfs_path(grid_size, mover_pos, goals, occupied)
        needed_ap = len(path) + reserve_ap
        cur_ap = int(self_state["ap"])
        while cur_ap < needed_ap:
            tick = client.advance_session(game_id, host_token=host_token)
            assert tick.status_code == 200, tick.text
            cur_ap += 1
        for nx, ny in path:
            mv = client.act(game_id, mover_token, "move", target_x=nx, target_y=ny)
            assert mv.status_code == 200, mv.text
    else:
        cur_ap = int(self_state["ap"])
        while cur_ap < reserve_ap:
            tick = client.advance_session(game_id, host_token=host_token)
            assert tick.status_code == 200, tick.text
            cur_ap += 1


# ---------------------------------------------------------------------------
# Collection-safe Playwright UI helpers (zero top-level runtime imports)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _open_player_context(browser: Browser, base_url: str) -> Iterator[Page]:
    """Open an isolated Playwright context + page and fail on uncaught page errors."""
    context = browser.new_context()
    page = context.new_page()
    page_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    try:
        response = page.goto(base_url, wait_until="domcontentloaded")
        assert response is not None and response.status < 400, (
            f"GET {base_url} failed: status={response.status if response else None}"
        )
        yield page
        assert not page_errors, f"Uncaught browser page errors: {page_errors}"
    finally:
        context.close()


def _select_option_by_code_or_text(select_loc: Locator, target: str) -> None:
    """Select an ``<option>`` whose value or visible text matches *target*."""
    options = select_loc.evaluate(
        "(el) => Array.from(el.options).map(o => ({value: o.value, text: o.textContent || ''}))"
    )
    needle = target.strip().casefold()
    for opt in options:
        if opt["value"].strip().casefold() == needle:
            select_loc.select_option(value=opt["value"])
            return
    for opt in options:
        if opt["value"] and needle in opt["text"].casefold():
            select_loc.select_option(value=opt["value"])
            return
    raise AssertionError(f"Option {target!r} not found in <select>: {options[:12]}")


def _create_game_via_ui(
    host_page: Page,
    *,
    host_name: str,
    country_code: str,
    max_players: int,
    starting_points: int,
    session_time_utc: str = "22:00",
) -> tuple[str, str]:
    """Submit Create Game form via UI and return ``(game_id, host_token)``."""
    from playwright.sync_api import expect

    create_scope = host_page.locator("section, form").filter(
        has=host_page.get_by_role("button", name=re.compile(r"create\s*game", re.I))
    ).first

    create_scope.get_by_label(re.compile(r"host\s*name|your\s*name|name", re.I)).first.fill(
        host_name
    )
    _select_option_by_code_or_text(
        create_scope.get_by_label(re.compile(r"country|avatar", re.I)).first,
        country_code,
    )

    max_input = create_scope.get_by_label(re.compile(r"max.*player|player\s*count", re.I))
    if max_input.count() > 0:
        max_input.first.fill(str(max_players))

    sp_input = create_scope.get_by_label(
        re.compile(r"starting.*point|starting.*ap|initial.*point", re.I)
    )
    if sp_input.count() > 0:
        sp_input.first.fill(str(starting_points))

    time_input = create_scope.get_by_label(re.compile(r"session.*time|utc", re.I))
    if time_input.count() > 0:
        time_input.first.fill(session_time_utc)

    with host_page.expect_response(
        lambda resp: "/api/games" in resp.url
        and resp.request.method == "POST"
        and not resp.url.endswith("/join")
    ) as resp_info:
        create_scope.get_by_role("button", name=re.compile(r"create\s*game", re.I)).first.click()

    resp = resp_info.value
    assert resp.status == 201, f"Create game via UI failed ({resp.status}): {resp.text()}"
    body = resp.json()
    game_id = str(body["game_id"])
    host_token = str(body["host_token"])
    expect(host_page.locator("body")).to_contain_text(game_id)
    return game_id, host_token


def _join_game_via_ui(
    player_page: Page,
    *,
    game_id: str,
    player_name: str,
    country_code: str,
) -> tuple[str, str]:
    """Submit Join Game form via UI and return ``(player_id, player_token)``."""
    join_scope = player_page.locator("section, form").filter(
        has=player_page.get_by_role("button", name=re.compile(r"join", re.I))
    ).first

    join_scope.get_by_label(re.compile(r"game\s*id|invite", re.I)).first.fill(game_id)
    join_scope.get_by_label(re.compile(r"player\s*name|your\s*name|name", re.I)).first.fill(
        player_name
    )
    _select_option_by_code_or_text(
        join_scope.get_by_label(re.compile(r"country|avatar", re.I)).first,
        country_code,
    )

    with player_page.expect_response(
        lambda resp: f"/api/games/{game_id}/join" in resp.url and resp.request.method == "POST"
    ) as resp_info:
        join_scope.get_by_role("button", name=re.compile(r"join", re.I)).first.click()

    resp = resp_info.value
    assert resp.status == 202, f"Join game via UI failed ({resp.status}): {resp.text()}"
    body = resp.json()
    return str(body["player_id"]), str(body["player_token"])


def _approve_player_via_ui(host_page: Page, player_name: str) -> None:
    """Click Approve for *player_name* in the Host Approval queue."""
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
    """Locate one of the core action buttons by accessible name."""
    return page.get_by_role("button", name=re.compile(label_pattern, re.I)).first


def _status_panel(page: Page) -> Locator:
    """Locate the self-status panel displaying hearts, AP, and range."""
    return (
        page.locator("section, aside, div")
        .filter(has_text=re.compile(r"\bhearts?\b", re.I))
        .filter(has_text=re.compile(r"\b(ap|action\s*points?)\b", re.I))
        .first
    )


def _assert_stat_value(page: Page, stat_name: str, value: int, *, timeout_ms: int = 5000) -> None:
    """Assert the self status panel shows the expected numeric stat value."""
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


def _tab_until(
    page: Page,
    predicate_js: str,
    *,
    description: str,
    max_tabs: int = 90,
) -> None:
    """Press Tab (then Shift+Tab fallback) until *predicate_js* is truthy on activeElement."""
    for _ in range(max_tabs):
        if page.evaluate(predicate_js):
            return
        page.keyboard.press("Tab")
    for _ in range(max_tabs):
        if page.evaluate(predicate_js):
            return
        page.keyboard.press("Shift+Tab")
    raise AssertionError(f"Keyboard Tab navigation failed to reach {description}")


def _focused_gridcell_coords(page: Page) -> tuple[int, int]:
    """Return ``(x, y)`` of the currently focused ``role="gridcell"`` element."""
    coords = page.evaluate(
        """() => {
            const cell = document.activeElement;
            if (!cell || cell.getAttribute('role') !== 'gridcell') return null;
            const row = cell.closest('[role="row"]');
            const grid = cell.closest('[role="grid"]');
            if (!row || !grid) return null;
            const rows = Array.from(grid.querySelectorAll('[role="row"]'));
            const y = rows.indexOf(row);
            const cells = Array.from(row.querySelectorAll('[role="gridcell"]'));
            const x = cells.indexOf(cell);
            return (x >= 0 && y >= 0) ? [x, y] : null;
        }"""
    )
    assert coords is not None, "Active element is not a gridcell inside a role=grid row"
    return (int(coords[0]), int(coords[1]))


# ===========================================================================
# F15 — Real-Time Concurrent Broadcast (WebSocket) [5 Tier 1 Tests]
# ===========================================================================


@pytest.mark.tier1
def test_f15_t1_ws_connect_pushes_personalized_state_sync(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F15][Tier 1][Category-Partition] Initial WS connect pushes personalized state_sync.

    - Feature ID: F15
    - Tier: Tier 1
    - Technique: Category-Partition (Initial WS handshake & per-token FoW projection)
    - ORIGINAL_REQUEST.md: R4, AC6
    """
    setup: ActiveGameSetup = setup_active_game(api_client, player_count=2, starting_points=3)
    host, p2 = setup.players[0], setup.players[1]
    all_ids = [p.player_id for p in setup.players]

    async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
        async with (
            WsSession(live_server.ws_base_url, setup.game_id, host.token) as ws_host,
            WsSession(live_server.ws_base_url, setup.game_id, p2.token) as ws_p2,
        ):
            msg_host = await ws_host.recv_until(lambda m: m.get("type") == "state_sync")
            msg_p2 = await ws_p2.recv_until(lambda m: m.get("type") == "state_sync")
            return msg_host, msg_p2

    msg_host, msg_p2 = asyncio.run(_run())

    assert msg_host.get("type") == "state_sync"
    assert msg_p2.get("type") == "state_sync"
    assert _extract_seq(msg_host) == _extract_seq(msg_p2)
    assert _extract_self_state(msg_host)["player_id"] == host.player_id
    assert _extract_self_state(msg_p2)["player_id"] == p2.player_id
    assert_fog_of_war_redacted(msg_host, viewer_id=host.player_id, known_opponent_ids=all_ids)
    assert_fog_of_war_redacted(msg_p2, viewer_id=p2.player_id, known_opponent_ids=all_ids)


@pytest.mark.tier1
def test_f15_t1_ws_action_broadcasts_monotonic_seq_to_all_clients(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F15][Tier 1][Category-Partition] WS send_action fans out monotonic state_seq to all peers.

    - Feature ID: F15
    - Tier: Tier 1
    - Technique: Category-Partition (WS action fan-out & monotonic state_seq)
    - ORIGINAL_REQUEST.md: R4, AC6, AC7
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=3)
    p1, p2, p3 = setup.players[0], setup.players[1], setup.players[2]
    all_ids = [p.player_id for p in setup.players]

    pub = api_client.get_game(setup.game_id).json()
    p1_pos = _player_pos(pub, p1.player_id)
    nx, ny = _first_empty_neighbor(setup.grid_size, p1_pos, _occupied_tiles(pub))

    async def _run() -> dict[str, Any]:
        async with (
            WsSession(live_server.ws_base_url, setup.game_id, p1.token) as ws1,
            WsSession(live_server.ws_base_url, setup.game_id, p2.token) as ws2,
            WsSession(live_server.ws_base_url, setup.game_id, p3.token) as ws3,
        ):
            init1, init2, init3 = await asyncio.gather(
                ws1.recv_until(lambda m: m.get("type") == "state_sync"),
                ws2.recv_until(lambda m: m.get("type") == "state_sync"),
                ws3.recv_until(lambda m: m.get("type") == "state_sync"),
            )
            init_seq = _extract_seq(init1)
            assert _extract_seq(init2) == init_seq
            assert _extract_seq(init3) == init_seq

            await ws1.send_action("move", target_x=nx, target_y=ny)
            b1, b2, b3 = await asyncio.gather(
                ws1.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > init_seq),
                ws2.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > init_seq),
                ws3.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > init_seq),
            )
            return {"init_seq": init_seq, "b1": b1, "b2": b2, "b3": b3}

    res = asyncio.run(_run())
    seq1 = _extract_seq(res["b1"])
    assert seq1 > res["init_seq"]
    assert _extract_seq(res["b2"]) == seq1
    assert _extract_seq(res["b3"]) == seq1

    for player, msg in ((p1, res["b1"]), (p2, res["b2"]), (p3, res["b3"])):
        assert _player_pos(msg, p1.player_id) == (nx, ny)
        assert_fog_of_war_redacted(msg, viewer_id=player.player_id, known_opponent_ids=all_ids)
    assert _extract_self_state(res["b1"])["ap"] == 2
    assert _extract_self_state(res["b2"])["ap"] == 3


@pytest.mark.tier1
def test_f15_t1_ws_jury_vote_updates_juror_and_broadcasts(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F15][Tier 1][Category-Partition] WS send_jury_vote updates juror privately and broadcasts seq.

    - Feature ID: F15
    - Tier: Tier 1
    - Technique: Category-Partition (WS jury_vote flow & ballot privacy)
    - ORIGINAL_REQUEST.md: R2, R4, AC6
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=16)
    host, p2, p3 = setup.players[0], setup.players[1], setup.players[2]
    all_ids = [p.player_id for p in setup.players]

    _move_into_vicinity_rest(
        api_client, setup.game_id, host.player_id, host.token, p3.player_id, host.token, reserve_ap=3
    )
    for _ in range(3):
        atk = api_client.act(setup.game_id, host.token, "attack", target_player_id=p3.player_id)
        assert atk.status_code == 200, atk.text

    async def _run() -> dict[str, Any]:
        async with (
            WsSession(live_server.ws_base_url, setup.game_id, host.token) as ws_h,
            WsSession(live_server.ws_base_url, setup.game_id, p2.token) as ws_2,
            WsSession(live_server.ws_base_url, setup.game_id, p3.token) as ws_3,
        ):
            ih, i2, i3 = await asyncio.gather(
                ws_h.recv_until(lambda m: m.get("type") == "state_sync"),
                ws_2.recv_until(lambda m: m.get("type") == "state_sync"),
                ws_3.recv_until(lambda m: m.get("type") == "state_sync"),
            )
            init_seq = _extract_seq(i3)
            assert _extract_seq(ih) == init_seq and _extract_seq(i2) == init_seq

            await ws_3.send_jury_vote(p2.player_id)
            bh, b2, b3 = await asyncio.gather(
                ws_h.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > init_seq),
                ws_2.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > init_seq),
                ws_3.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > init_seq),
            )
            return {"init_seq": init_seq, "bh": bh, "b2": b2, "b3": b3}

    res = asyncio.run(_run())
    assert _extract_seq(res["b3"]) > res["init_seq"]
    assert _extract_self_state(res["b3"]).get("jury_vote_target_id") == p2.player_id

    for viewer, msg in ((host, res["bh"]), (p2, res["b2"]), (p3, res["b3"])):
        assert_fog_of_war_redacted(msg, viewer_id=viewer.player_id, known_opponent_ids=all_ids)
    # Peers must not see P3's ballot target
    assert _extract_self_state(res["bh"]).get("jury_vote_target_id") is None
    assert _extract_self_state(res["b2"]).get("jury_vote_target_id") is None


@pytest.mark.tier1
def test_f15_t1_ws_invalid_action_returns_action_error_without_crash(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F15][Tier 1][Category-Partition] Illegal WS action yields action_error and keeps socket alive.

    - Feature ID: F15
    - Tier: Tier 1
    - Technique: Category-Partition (WS error path & connection resilience)
    - ORIGINAL_REQUEST.md: R4, AC6
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=0)
    host, p2 = setup.players[0], setup.players[1]

    pub = api_client.get_game(setup.game_id).json()
    nx, ny = _first_empty_neighbor(
        setup.grid_size, _player_pos(pub, host.player_id), _occupied_tiles(pub)
    )

    async def _run() -> dict[str, Any]:
        async with (
            WsSession(live_server.ws_base_url, setup.game_id, host.token) as ws_h,
            WsSession(live_server.ws_base_url, setup.game_id, p2.token) as ws_2,
        ):
            ih, _i2 = await asyncio.gather(
                ws_h.recv_until(lambda m: m.get("type") == "state_sync"),
                ws_2.recv_until(lambda m: m.get("type") == "state_sync"),
            )
            init_seq = _extract_seq(ih)

            await ws_h.send_action("extend_range")
            err_msg = await ws_h.recv_until(lambda m: m.get("type") == "action_error")
            peer_drained = await ws_2.drain(timeout_s=0.3)

            # Recover via session tick and send a valid move on the SAME open WS connection
            tick_resp = await asyncio.to_thread(
                api_client.advance_session, setup.game_id, host.token
            )
            assert tick_resp.status_code == 200, tick_resp.text

            tick_h, tick_2 = await asyncio.gather(
                ws_h.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > init_seq),
                ws_2.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > init_seq),
            )
            tick_seq = _extract_seq(tick_h)
            assert _extract_seq(tick_2) == tick_seq

            await ws_h.send_action("move", target_x=nx, target_y=ny)
            mv_h, mv_2 = await asyncio.gather(
                ws_h.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > tick_seq),
                ws_2.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > tick_seq),
            )
            return {
                "init_seq": init_seq,
                "err_msg": err_msg,
                "peer_drained": peer_drained,
                "mv_h": mv_h,
                "mv_2": mv_2,
            }

    res = asyncio.run(_run())
    err_msg = res["err_msg"]
    assert isinstance(err_msg.get("code"), str) and err_msg["code"]
    assert isinstance(err_msg.get("detail"), str) and err_msg["detail"]
    assert not [
        m for m in res["peer_drained"]
        if m.get("type") == "state_sync" and _extract_seq(m) > res["init_seq"]
    ]
    assert _player_pos(res["mv_h"], host.player_id) == (nx, ny)
    assert _player_pos(res["mv_2"], host.player_id) == (nx, ny)
    assert _extract_self_state(res["mv_h"])["ap"] == 0
    assert live_server.process.poll() is None


@pytest.mark.tier1
def test_f15_t1_ws_session_tick_and_rest_actions_broadcast_to_ws_peers(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F15][Tier 1][Category-Partition] REST session ticks and actions broadcast to WS peers.

    - Feature ID: F15
    - Tier: Tier 1
    - Technique: Category-Partition (REST-to-WS broadcast fan-out)
    - ORIGINAL_REQUEST.md: R3, R4, AC4, AC7
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=1)
    host, p2 = setup.players[0], setup.players[1]
    all_ids = [p.player_id for p in setup.players]

    pub = api_client.get_game(setup.game_id).json()
    nx, ny = _first_empty_neighbor(
        setup.grid_size, _player_pos(pub, host.player_id), _occupied_tiles(pub)
    )

    async def _run() -> dict[str, Any]:
        async with (
            WsSession(live_server.ws_base_url, setup.game_id, host.token) as ws_h,
            WsSession(live_server.ws_base_url, setup.game_id, p2.token) as ws_2,
        ):
            ih, _i2 = await asyncio.gather(
                ws_h.recv_until(lambda m: m.get("type") == "state_sync"),
                ws_2.recv_until(lambda m: m.get("type") == "state_sync"),
            )
            seq0 = _extract_seq(ih)

            tick_resp = await asyncio.to_thread(
                api_client.advance_session, setup.game_id, host.token
            )
            assert tick_resp.status_code == 200, tick_resp.text
            th, t2 = await asyncio.gather(
                ws_h.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > seq0),
                ws_2.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > seq0),
            )
            seq1 = _extract_seq(th)

            act_resp = await asyncio.to_thread(
                lambda: api_client.act(
                    setup.game_id, host.token, "move", target_x=nx, target_y=ny
                )
            )
            assert act_resp.status_code == 200, act_resp.text
            mh, m2 = await asyncio.gather(
                ws_h.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > seq1),
                ws_2.recv_until(lambda m: m.get("type") == "state_sync" and _extract_seq(m) > seq1),
            )
            return {"seq0": seq0, "seq1": seq1, "th": th, "t2": t2, "mh": mh, "m2": m2}

    res = asyncio.run(_run())
    assert res["seq1"] > res["seq0"]
    assert _extract_seq(res["mh"]) > res["seq1"]
    assert _extract_seq(res["m2"]) == _extract_seq(res["mh"])

    for tick_msg, p in ((res["th"], host), (res["t2"], p2)):
        assert _extract_view(tick_msg).get("session_number") == 1
        assert _extract_self_state(tick_msg)["ap"] == 2
        assert_fog_of_war_redacted(tick_msg, viewer_id=p.player_id, known_opponent_ids=all_ids)

    assert _player_pos(res["mh"], host.player_id) == (nx, ny)
    assert _player_pos(res["m2"], host.player_id) == (nx, ny)
    assert _extract_self_state(res["mh"])["ap"] == 1
    assert _extract_self_state(res["m2"])["ap"] == 2
    assert_fog_of_war_redacted(res["mh"], viewer_id=host.player_id, known_opponent_ids=all_ids)
    assert_fog_of_war_redacted(res["m2"], viewer_id=p2.player_id, known_opponent_ids=all_ids)


# ===========================================================================
# F16 — Accessible Clickable UI & A11y [5 Tier 1 Tests]
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.ui
def test_f16_t1_lobby_ui_create_join_approve_and_start_clickable(
    playwright_browser: Browser,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F16][Tier 1][Category-Partition] Clickable Lobby UI creates, joins, approves, and starts.

    - Feature ID: F16
    - Tier: Tier 1
    - Technique: Category-Partition (Clickable Lobby UI lifecycle)
    - ORIGINAL_REQUEST.md: R2, R4, AC8
    """
    from playwright.sync_api import expect

    with (
        _open_player_context(playwright_browser, live_server.base_url) as host_page,
        _open_player_context(playwright_browser, live_server.base_url) as p2_page,
    ):
        assert host_page.locator("main").count() >= 1
        assert host_page.locator("h1").count() >= 1

        game_id, _host_token = _create_game_via_ui(
            host_page,
            host_name="UiLobbyHost",
            country_code="NO",
            max_players=2,
            starting_points=2,
        )
        _join_game_via_ui(
            p2_page,
            game_id=game_id,
            player_name="UiLobbyGuest",
            country_code="SE",
        )

        _approve_player_via_ui(host_page, "UiLobbyGuest")
        host_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

        expected_n = expected_grid_size(2)
        for page in (host_page, p2_page):
            grid = page.get_by_role("grid")
            expect(grid).to_be_visible()
            expect(grid.get_by_role("row")).to_have_count(expected_n)
            expect(grid.get_by_role("gridcell")).to_have_count(expected_n * expected_n)

        pub = api_client.get_game(game_id).json()
        assert pub["status"] == "active"
        assert int(pub["grid_size"]) == expected_n


@pytest.mark.tier1
@pytest.mark.ui
def test_f16_t1_board_ui_gridcells_and_action_buttons_clickable(
    playwright_browser: Browser,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F16][Tier 1][Category-Partition] Clickable gridcells and action buttons mutate & reject cleanly.

    - Feature ID: F16
    - Tier: Tier 1
    - Technique: Category-Partition (Clickable Board ARIA gridcells & 4 action buttons)
    - ORIGINAL_REQUEST.md: R2, R4, AC8
    """
    from playwright.sync_api import expect

    with (
        _open_player_context(playwright_browser, live_server.base_url) as host_page,
        _open_player_context(playwright_browser, live_server.base_url) as p2_page,
    ):
        game_id, _ = _create_game_via_ui(
            host_page,
            host_name="BoardHost",
            country_code="NO",
            max_players=2,
            starting_points=4,
        )
        _join_game_via_ui(
            p2_page,
            game_id=game_id,
            player_name="BoardPeer",
            country_code="SE",
        )
        _approve_player_via_ui(host_page, "BoardPeer")
        host_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

        for page in (host_page, p2_page):
            expect(page.get_by_role("grid")).to_be_visible()

        for pat in (r"\bmove\b", r"\battack\b", r"\bgive\s*ap\b", r"\bextend\s*range\b"):
            expect(_action_button(host_page, pat)).to_be_visible()

        # Click Extend Range (-2 AP): 4 -> 2 AP, 3 -> 4 range
        _action_button(host_page, r"\bextend\s*range\b").click()
        _assert_stat_value(host_page, "ap", 2)
        _assert_stat_value(host_page, "range", 4)

        pub = api_client.get_game(game_id).json()
        grid_size = int(pub["grid_size"])
        host_id = next(p["player_id"] for p in _extract_players(pub) if p["name"] == "BoardHost")
        hx, hy = _player_pos(pub, host_id)
        occ = _occupied_tiles(pub)

        host_cell = _grid_cell(host_page, hx, hy)
        assert host_cell.evaluate("el => el.tagName") == "BUTTON"
        assert "BoardHost" in (host_cell.get_attribute("aria-label") or "")

        # Click Move (-1 AP) + adjacent empty gridcell
        nx, ny = _first_empty_neighbor(grid_size, (hx, hy), occ)
        _action_button(host_page, r"\bmove\b").click()
        _grid_cell(host_page, nx, ny).click()

        _assert_stat_value(host_page, "ap", 1)
        expect(_grid_cell(host_page, nx, ny)).to_have_attribute(
            "aria-label", re.compile(r"BoardHost", re.I)
        )
        expect(_grid_cell(p2_page, nx, ny)).to_have_attribute(
            "aria-label", re.compile(r"BoardHost", re.I)
        )

        # Invalid non-adjacent Move click surfaces message in aria-live="polite" without losing AP
        bad_tile = next(
            (tx, ty)
            for tx in range(grid_size)
            for ty in range(grid_size)
            if (tx, ty) not in occ and abs(tx - nx) + abs(ty - ny) >= 2
        )
        _action_button(host_page, r"\bmove\b").click()
        _grid_cell(host_page, bad_tile[0], bad_tile[1]).click()
        live_region = host_page.locator('[aria-live="polite"], [role="alert"], [aria-live="assertive"]')
        expect(live_region.first).not_to_be_empty()
        _assert_stat_value(host_page, "ap", 1)


@pytest.mark.tier1
@pytest.mark.ui
def test_f16_t1_board_ui_keyboard_navigation_arrow_keys_and_action(
    playwright_browser: Browser,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F16][Tier 1][Category-Partition] Keyboard arrow keys traverse gridcells and trigger actions.

    - Feature ID: F16
    - Tier: Tier 1
    - Technique: Category-Partition (Keyboard-only grid navigation & Enter/Space activation)
    - ORIGINAL_REQUEST.md: R4, AC8, AC9
    """
    from playwright.sync_api import expect

    with _open_player_context(playwright_browser, live_server.base_url) as host_page:
        # Navigate Create Game form purely with Tab + keyboard
        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                if (!el || el.tagName !== 'INPUT') return false;
                const txt = ((el.labels && el.labels[0]?.textContent) || el.getAttribute('aria-label') || el.name || el.id || '').toLowerCase();
                return txt.includes('host') || txt.includes('name');
            }""",
            description="Create Game host name input",
        )
        host_page.keyboard.press("Control+a")
        host_page.keyboard.type("KeyT1Host")

        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                if (!el || el.tagName !== 'SELECT') return false;
                const txt = ((el.labels && el.labels[0]?.textContent) || el.getAttribute('aria-label') || el.name || el.id || '').toLowerCase();
                return txt.includes('country') || txt.includes('avatar');
            }""",
            description="Create Game country select",
        )
        for _ in range(5):
            if host_page.evaluate("() => document.activeElement.value"):
                break
            host_page.keyboard.press("ArrowDown")
        chosen_country = str(host_page.evaluate("() => document.activeElement.value"))
        assert chosen_country, "Failed to choose country via keyboard"

        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                if (!el || el.tagName !== 'INPUT') return false;
                const txt = ((el.labels && el.labels[0]?.textContent) || el.getAttribute('aria-label') || el.name || el.id || '').toLowerCase();
                return txt.includes('starting') || txt.includes('initial');
            }""",
            description="Create Game starting_points input",
        )
        host_page.keyboard.press("Control+a")
        host_page.keyboard.type("3")

        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                if (!el || el.tagName !== 'BUTTON') return false;
                const txt = (el.textContent || el.getAttribute('aria-label') || '').toLowerCase();
                return txt.includes('create') && txt.includes('game');
            }""",
            description="Create Game submit button",
        )
        with host_page.expect_response(
            lambda resp: "/api/games" in resp.url
            and resp.request.method == "POST"
            and not resp.url.endswith("/join")
        ) as create_resp_info:
            host_page.keyboard.press("Enter")
        game_id = str(create_resp_info.value.json()["game_id"])

        countries = api_client.countries().json()["countries"]
        p2_country = next(
            c["code"]
            for c in countries
            if c["code"].upper() != chosen_country.upper()
            and c["name"].casefold() != chosen_country.casefold()
        )
        assert api_client.join_game(game_id, "KeyT1Peer", p2_country).status_code == 202

        expect(host_page.get_by_role("button", name=re.compile(r"approve", re.I)).first).to_be_visible()
        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                if (!el || el.tagName !== 'BUTTON') return false;
                const txt = (el.textContent || el.getAttribute('aria-label') || '').toLowerCase();
                return txt.includes('approve');
            }""",
            description="Approve button",
        )
        host_page.keyboard.press(" ")

        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                if (!el || el.tagName !== 'BUTTON' || el.disabled) return false;
                const txt = (el.textContent || el.getAttribute('aria-label') || '').toLowerCase();
                return txt.includes('start') && txt.includes('game');
            }""",
            description="Start Game button",
        )
        host_page.keyboard.press("Enter")
        expect(host_page.get_by_role("grid")).to_be_visible()

        pub = api_client.get_game(game_id).json()
        host_id = next(p["player_id"] for p in _extract_players(pub) if p["name"] == "KeyT1Host")
        hx, hy = _player_pos(pub, host_id)
        nx, ny = _first_empty_neighbor(int(pub["grid_size"]), (hx, hy), _occupied_tiles(pub))

        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                if (!el || el.tagName !== 'BUTTON') return false;
                const txt = (el.textContent || el.getAttribute('aria-label') || '').toLowerCase();
                return /\\bmove\\b/.test(txt);
            }""",
            description="Move action button",
        )
        host_page.keyboard.press("Enter")

        _tab_until(
            host_page,
            "() => Boolean(document.activeElement && document.activeElement.getAttribute('role') === 'gridcell')",
            description="gridcell in role=grid",
        )
        cx, cy = _focused_gridcell_coords(host_page)

        while cx != nx:
            key = "ArrowRight" if nx > cx else "ArrowLeft"
            expected_x = cx + (1 if nx > cx else -1)
            host_page.keyboard.press(key)
            cx, cy = _focused_gridcell_coords(host_page)
            assert cx == expected_x

        while cy != ny:
            key = "ArrowDown" if ny > cy else "ArrowUp"
            expected_y = cy + (1 if ny > cy else -1)
            host_page.keyboard.press(key)
            cx, cy = _focused_gridcell_coords(host_page)
            assert cy == expected_y

        host_page.keyboard.press(" ")
        expect(_grid_cell(host_page, nx, ny)).to_have_attribute(
            "aria-label", re.compile(r"KeyT1Host", re.I)
        )
        _assert_stat_value(host_page, "ap", 2)


@pytest.mark.tier1
@pytest.mark.ui
def test_f16_t1_board_ui_eliminated_jury_panel_and_aria_live(
    playwright_browser: Browser,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F16][Tier 1][Category-Partition] Eliminated player sees killer, aria-live, and Jury controls.

    - Feature ID: F16
    - Tier: Tier 1
    - Technique: Category-Partition (Eliminated UI state & Jury voting controls)
    - ORIGINAL_REQUEST.md: R2, R4, AC8
    """
    from playwright.sync_api import expect

    with (
        _open_player_context(playwright_browser, live_server.base_url) as host_page,
        _open_player_context(playwright_browser, live_server.base_url) as p3_page,
    ):
        game_id, host_token = _create_game_via_ui(
            host_page,
            host_name="KillerHost",
            country_code="NO",
            max_players=3,
            starting_points=16,
        )
        p2_resp = api_client.join_game(game_id, "AliveAlly", "SE")
        assert p2_resp.status_code == 202, p2_resp.text
        p2_id = str(p2_resp.json()["player_id"])

        p3_id, p3_token = _join_game_via_ui(
            p3_page,
            game_id=game_id,
            player_name="ElimVictim",
            country_code="DK",
        )

        assert api_client.decide_player(game_id, host_token, p2_id, approved=True).status_code == 200
        assert api_client.decide_player(game_id, host_token, p3_id, approved=True).status_code == 200
        assert api_client.start_game(game_id, host_token).status_code == 200

        expect(p3_page.get_by_role("grid")).to_be_visible()
        expect(p3_page.locator('[aria-live="polite"]')).to_have_count(1)

        pub = api_client.get_game(game_id).json()
        host_id = next(p["player_id"] for p in _extract_players(pub) if p["name"] == "KillerHost")
        _move_into_vicinity_rest(
            api_client, game_id, host_id, host_token, p3_id, host_token, reserve_ap=3
        )
        for _ in range(3):
            atk = api_client.act(game_id, host_token, "attack", target_player_id=p3_id)
            assert atk.status_code == 200, atk.text

        expect(_status_panel(p3_page)).to_contain_text(
            re.compile(r"eliminat|dead|0\s*hearts?", re.I)
        )
        expect(p3_page.locator("body")).to_contain_text("KillerHost")

        jury_panel = p3_page.locator("section, div, aside").filter(
            has=p3_page.get_by_role("heading", name=re.compile(r"jury", re.I))
        ).first
        expect(jury_panel).to_be_visible()
        cand_select = jury_panel.locator("select").first
        expect(cand_select).to_be_visible()

        _select_option_by_code_or_text(cand_select, "AliveAlly")
        jury_panel.get_by_role("button", name=re.compile(r"vote", re.I)).first.click()
        expect(jury_panel).to_contain_text(re.compile(r"AliveAlly", re.I))

        p3_view = api_client.get_game(game_id, token=p3_token).json()
        assert _extract_self_state(p3_view).get("jury_vote_target_id") == p2_id


@pytest.mark.tier1
@pytest.mark.ui
@pytest.mark.a11y
def test_f16_t1_ui_axe_wcag_aa_lobby_and_active_board(
    browser_page: Page,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F16][Tier 1][Category-Partition] axe-core WCAG 2.0 AA audit passes on Lobby and Active Board.

    - Feature ID: F16
    - Tier: Tier 1
    - Technique: Category-Partition (axe-core wcag2a/wcag2aa compliance across views)
    - ORIGINAL_REQUEST.md: R4, AC9
    """
    from playwright.sync_api import expect

    assert browser_page.url.startswith(live_server.base_url)
    assert browser_page.locator("main").count() >= 1
    assert browser_page.locator("h1").count() >= 1

    lobby_audit = run_axe_audit(browser_page, tags=["wcag2a", "wcag2aa"])
    assert lobby_audit.passes_count > 0
    assert not lobby_audit.critical_and_serious, lobby_audit.format_violations(
        only_critical_serious=True
    )

    game_id, _ = _create_game_via_ui(
        browser_page,
        host_name="AxeHost",
        country_code="NO",
        max_players=2,
        starting_points=3,
    )
    assert api_client.join_game(game_id, "AxeGuest", "SE").status_code == 202
    _approve_player_via_ui(browser_page, "AxeGuest")
    browser_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()
    expect(browser_page.get_by_role("grid")).to_be_visible()

    board_audit = run_axe_audit(browser_page, tags=["wcag2a", "wcag2aa"])
    assert board_audit.passes_count > 0
    assert not board_audit.critical_and_serious, board_audit.format_violations(
        only_critical_serious=True
    )


# ===========================================================================
# F17 — Hosting Docs, Rules Spec & R5 Attribution [5 Tier 1 Tests]
# ===========================================================================


@pytest.mark.tier1
def test_f17_t1_rules_spec_covers_both_videos_and_all_mechanics() -> None:
    """[F17][Tier 1][Category-Partition] docs/RULES_SPEC.md covers both reference videos & mechanics.

    - Feature ID: F17
    - Tier: Tier 1
    - Technique: Category-Partition (Rules specification completeness)
    - ORIGINAL_REQUEST.md: R2, R5, AC1
    """
    rules_path = _TOP_ROOT / "docs" / "RULES_SPEC.md"
    assert rules_path.is_file(), f"Missing rules specification: {rules_path}"
    text = rules_path.read_text(encoding="utf-8")
    assert text.strip(), "docs/RULES_SPEC.md must not be empty"

    for token in (
        "MMjpej5Bcpo",
        "z3s3cQkxaTo",
        "16",
        "dx^2 + dy^2",
        "Move",
        "Attack",
        "Give AP",
        "Extend Range",
        "Jury",
        "3",
        "24",
        "Fog of War",
    ):
        assert token in text, f"docs/RULES_SPEC.md missing expected rule topic: {token!r}"


@pytest.mark.tier1
def test_f17_t1_readme_documents_clean_hosting_and_setup() -> None:
    """[F17][Tier 1][Category-Partition] README.md documents clean setup, hosting, and env config.

    - Feature ID: F17
    - Tier: Tier 1
    - Technique: Category-Partition (Hosting documentation completeness)
    - ORIGINAL_REQUEST.md: R1, AC8
    """
    readme_path = _REPO_ROOT / "README.md"
    assert readme_path.is_file(), f"Missing hosting documentation: {readme_path}"
    text = readme_path.read_text(encoding="utf-8")
    assert text.strip(), "README.md must not be empty"

    lower = text.lower()
    assert "requirements.txt" in lower or "pip" in lower, (
        "README.md must document dependency installation"
    )
    assert "python -m worldpeace" in lower or "worldpeace" in lower, (
        "README.md must document running `python -m worldpeace`"
    )
    assert "WORLDPEACE_" in text, "README.md must document WORLDPEACE_ environment configuration"


@pytest.mark.tier1
def test_f17_t1_env_example_and_dockerfile_hosting_contracts() -> None:
    """[F17][Tier 1][Category-Partition] .env.example and Dockerfile match server hosting contracts.

    - Feature ID: F17
    - Tier: Tier 1
    - Technique: Category-Partition (Deployment artifact verification)
    - ORIGINAL_REQUEST.md: R1, AC8
    """
    env_path = _REPO_ROOT / ".env.example"
    docker_path = _REPO_ROOT / "Dockerfile"
    assert env_path.is_file(), f"Missing .env.example: {env_path}"
    assert docker_path.is_file(), f"Missing Dockerfile: {docker_path}"

    env_text = env_path.read_text(encoding="utf-8")
    for var in (
        "WORLDPEACE_HOST",
        "WORLDPEACE_PORT",
        "WORLDPEACE_DB_PATH",
        "WORLDPEACE_ENABLE_TEST_CLOCK",
        "WORLDPEACE_EMAIL_MODE",
    ):
        assert var in env_text, f".env.example missing documented variable: {var}"

    docker_text = docker_path.read_text(encoding="utf-8")
    assert "3.13" in docker_text, "Dockerfile must target Python 3.13"
    assert "requirements.txt" in docker_text or "pip" in docker_text, (
        "Dockerfile must install project dependencies"
    )
    assert "worldpeace" in docker_text, "Dockerfile must launch worldpeace"


@pytest.mark.tier1
def test_f17_t1_attributions_r5_compliance_and_no_permission_seeking() -> None:
    """[F17][Tier 1][Category-Partition] ATTRIBUTIONS.md records origins/licenses without outreach.

    - Feature ID: F17
    - Tier: Tier 1
    - Technique: Category-Partition (R5 Attribution & Integrity check)
    - ORIGINAL_REQUEST.md: R5, AC10
    """
    attr_path = _TOP_ROOT / "ATTRIBUTIONS.md"
    assert attr_path.is_file(), f"Missing R5 attribution ledger: {attr_path}"
    attr_text = attr_path.read_text(encoding="utf-8")
    assert attr_text.strip(), "ATTRIBUTIONS.md must not be empty"

    lower = attr_text.lower()
    for dep in (
        "fastapi",
        "uvicorn",
        "websockets",
        "pydantic",
        "apscheduler",
        "pytest",
        "httpx",
        "playwright",
        "axe",
    ):
        assert dep in lower, f"ATTRIBUTIONS.md missing dependency attribution: {dep!r}"

    assert "MMjpej5Bcpo" in attr_text and "z3s3cQkxaTo" in attr_text, (
        "ATTRIBUTIONS.md must attribute both reference videos"
    )
    assert "mit" in lower or "bsd" in lower or "apache" in lower, (
        "ATTRIBUTIONS.md must explicitly record dependency licenses"
    )

    forbidden_phrases = (
        "request permission",
        "asked permission",
        "seek permission",
        "awaiting approval",
    )
    for phrase in forbidden_phrases:
        assert phrase not in lower, f"R5 violation: permission-seeking language found ({phrase!r})"


@pytest.mark.tier1
def test_f17_t1_license_and_pyproject_packaging_metadata() -> None:
    """[F17][Tier 1][Category-Partition] LICENSE and pyproject.toml metadata are consistent.

    - Feature ID: F17
    - Tier: Tier 1
    - Technique: Category-Partition (Packaging & license consistency)
    - ORIGINAL_REQUEST.md: R1, R5, AC8, AC10
    """
    license_path = _TOP_ROOT / "LICENSE"
    pyproject_path = _REPO_ROOT / "pyproject.toml"
    assert license_path.is_file(), f"Missing LICENSE file: {license_path}"
    assert pyproject_path.is_file(), f"Missing pyproject.toml: {pyproject_path}"

    license_text = license_path.read_text(encoding="utf-8")
    assert license_text.strip(), "LICENSE must not be empty"
    assert "mit" in license_text.lower() or "permission is hereby granted" in license_text.lower(), (
        "LICENSE must match MIT license declared in pyproject.toml"
    )

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == "worldpeace"
    assert "3.13" in project["requires-python"]
    assert project["license"]["text"] == "MIT"
    assert data["tool"]["pytest"]["ini_options"]["pythonpath"] == ["src"]
    assert "static/*" in data["tool"]["setuptools"]["package-data"]["worldpeace"]
