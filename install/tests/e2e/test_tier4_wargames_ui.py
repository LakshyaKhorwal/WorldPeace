"""Tier 4 Real-World E2E Wargame, Concurrency, Email-Bot, and Browser UI Tests.

Strictly opaque-box: ZERO imports from ``worldpeace.*``.
Collection-safe: ZERO top-level imports from ``playwright`` or ``axe_playwright_python``.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterator, Sequence
import contextlib
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Any

import pytest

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
from tests.e2e.helpers.server import LiveServer, start_live_server

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Locator, Page


# ---------------------------------------------------------------------------
# Local Opaque-Box View, BFS Pathing & API Helpers
# ---------------------------------------------------------------------------


def _extract_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the PlayerGameView dictionary from either REST GET or action/WS payloads."""
    if isinstance(payload.get("self_view"), dict):
        return payload["self_view"]
    if isinstance(payload.get("view"), dict):
        return payload["view"]
    return payload


def _players_list(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the public player list from any REST or WebSocket game payload."""
    view = _extract_view(payload)
    players = view.get("players")
    if isinstance(players, list):
        return players
    public_players = payload.get("players_public")
    if isinstance(public_players, list):
        return public_players
    return []


def _self_state(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract ``self_state`` from a REST or WebSocket game payload."""
    view = _extract_view(payload)
    state = view.get("self_state")
    if isinstance(state, dict):
        return state
    alt = view.get("self")
    if isinstance(alt, dict):
        return alt
    raise AssertionError(f"Missing self_state in payload: {sorted(payload.keys())}")


def _is_alive(player: dict[str, Any]) -> bool:
    """Return True when a PublicPlayerView dict represents an alive player."""
    return player.get("status") == "alive" or player.get("alive") is True


def _player_record(payload: dict[str, Any], player_id: str) -> dict[str, Any]:
    """Find a player record by ``player_id`` in ``payload``."""
    for entry in _players_list(payload):
        if entry.get("player_id") == player_id:
            return entry
    raise AssertionError(f"Player {player_id!r} not found in payload players list.")


def _player_pos(payload: dict[str, Any], player_id: str) -> tuple[int, int]:
    """Return the integer ``(x, y)`` board position of a living player."""
    rec = _player_record(payload, player_id)
    x, y = rec.get("x"), rec.get("y")
    assert x is not None and y is not None, f"Player {player_id!r} has no coordinates: {rec}"
    return (int(x), int(y))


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


def _try_bfs_path(
    start: tuple[int, int],
    goal_fn: Callable[[tuple[int, int]], bool],
    grid_size: int,
    blocked: set[tuple[int, int]],
) -> list[tuple[int, int]] | None:
    """Compute shortest orthogonal path from *start* to any cell matching *goal_fn*, or ``None``."""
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

    return None


def _bfs_path(
    start: tuple[int, int],
    goal_fn: Callable[[tuple[int, int]], bool],
    grid_size: int,
    blocked: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Compute shortest orthogonal path from *start* to any cell matching *goal_fn*."""
    path = _try_bfs_path(start, goal_fn, grid_size, blocked)
    if path is None:
        raise AssertionError(
            f"No orthogonal path found from {start} on {grid_size}x{grid_size} grid "
            f"(blocked={len(blocked)} tiles)."
        )
    return path


def _find_empty_neighbor(
    pos: tuple[int, int],
    grid_size: int,
    occupied: set[tuple[int, int]],
    predicate: Callable[[tuple[int, int]], bool] | None = None,
) -> tuple[int, int]:
    """Return an unoccupied orthogonal neighbor of *pos* matching *predicate*."""
    px, py = pos
    for nx, ny in ((px + 1, py), (px - 1, py), (px, py + 1), (px, py - 1)):
        cand = (nx, ny)
        if 0 <= nx < grid_size and 0 <= ny < grid_size and cand not in occupied:
            if predicate is None or predicate(cand):
                return cand
    raise AssertionError(f"No matching empty orthogonal neighbor around {pos} on {grid_size}x{grid_size}.")


def _bipartite_neighbor_matching(
    positions: Sequence[tuple[str, tuple[int, int]]],
    grid_size: int,
    occupied: set[tuple[int, int]],
) -> dict[str, tuple[int, int]]:
    """Compute maximum bipartite matching from player IDs to disjoint empty orthogonal neighbors."""
    adj: dict[str, list[tuple[int, int]]] = {}
    for pid, (px, py) in positions:
        adj[pid] = [
            (nx, ny)
            for nx, ny in ((px + 1, py), (px - 1, py), (px, py + 1), (px, py - 1))
            if 0 <= nx < grid_size and 0 <= ny < grid_size and (nx, ny) not in occupied
        ]
    tile_owner: dict[tuple[int, int], str] = {}

    def _augment(pid: str, seen: set[tuple[int, int]]) -> bool:
        for tile in adj[pid]:
            if tile in seen:
                continue
            seen.add(tile)
            if tile not in tile_owner or _augment(tile_owner[tile], seen):
                tile_owner[tile] = pid
                return True
        return False

    for pid, _pos in positions:
        _augment(pid, set())
    return {pid: tile for tile, pid in tile_owner.items()}


def _ensure_ap(
    client: ApiClient,
    game_id: str,
    host_token: str,
    player: PlayerCreds,
    min_ap: int,
) -> int:
    """Advance 24h session ticks via test clock until *player* holds >= *min_ap*."""
    while True:
        resp = client.get_game(game_id, token=player.token)
        assert resp.status_code == 200, resp.text
        ap = int(_self_state(resp.json())["ap"])
        if ap >= min_ap:
            return ap
        tick_resp = client.advance_session(game_id, host_token=host_token)
        assert tick_resp.status_code == 200, tick_resp.text


def _unblock_path_if_needed(
    client: ApiClient,
    game_id: str,
    host_token: str,
    player: PlayerCreds,
    goal_fn: Callable[[tuple[int, int]], bool],
    known_opponent_ids: list[str],
    *,
    peers: Sequence[PlayerCreds] = (),
    allow_tick: bool = True,
) -> tuple[dict[str, Any], list[tuple[int, int]]]:
    """Compute BFS path for *player*, nudging a blocking peer 1 step aside if corner-pinned."""
    resp = client.get_game(game_id, token=player.token)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert_fog_of_war_redacted(
        data,
        viewer_id=player.player_id,
        known_opponent_ids=known_opponent_ids,
    )
    grid_size = int(data["grid_size"])
    start = _player_pos(data, player.player_id)
    blocked = _occupied_tiles(data, exclude_id=player.player_id)
    path = _try_bfs_path(start, goal_fn, grid_size, blocked)
    if path is not None or not peers:
        return data, (_bfs_path(start, goal_fn, grid_size, blocked) if path is None else path)

    for _ in range(len(peers) * 2):
        comp_q: deque[tuple[int, int]] = deque([start])
        comp: set[tuple[int, int]] = {start}
        boundary_blockers: set[tuple[int, int]] = set()
        while comp_q:
            cx, cy = comp_q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                nxt = (nx, ny)
                if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                    continue
                if nxt in blocked:
                    boundary_blockers.add(nxt)
                elif nxt not in comp:
                    comp.add(nxt)
                    comp_q.append(nxt)

        all_occ = blocked | {start}
        candidates: list[tuple[int, PlayerCreds, tuple[int, int]]] = []
        for peer in peers:
            if peer.player_id == player.player_id:
                continue
            p_resp = client.get_game(game_id, token=peer.token)
            if p_resp.status_code != 200:
                continue
            p_data = p_resp.json()
            if not _is_alive(_player_record(p_data, peer.player_id)):
                continue
            p_pos = _player_pos(p_data, peer.player_id)
            p_ap = int(_self_state(p_data)["ap"])
            if p_ap < 1 and not allow_tick:
                continue
            nbrs = [
                (p_pos[0] + dx, p_pos[1] + dy)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= p_pos[0] + dx < grid_size
                and 0 <= p_pos[1] + dy < grid_size
                and (p_pos[0] + dx, p_pos[1] + dy) not in all_occ
            ]
            if not nbrs:
                continue
            nbrs.sort(key=lambda c: 1 if goal_fn(c) else 0)
            priority = (0 if p_pos in boundary_blockers else 2) + (0 if p_ap >= 1 else 1)
            candidates.append((priority, peer, nbrs[0]))

        if not candidates:
            break
        candidates.sort(key=lambda item: item[0])
        _prio, chosen_peer, (nx, ny) = candidates[0]
        if allow_tick:
            _ensure_ap(client, game_id, host_token, chosen_peer, 1)
        mv = client.act(game_id, chosen_peer.token, "move", target_x=nx, target_y=ny)
        assert mv.status_code == 200, mv.text

        resp = client.get_game(game_id, token=player.token)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        start = _player_pos(data, player.player_id)
        blocked = _occupied_tiles(data, exclude_id=player.player_id)
        path = _try_bfs_path(start, goal_fn, grid_size, blocked)
        if path is not None:
            return data, path

    return data, _bfs_path(start, goal_fn, grid_size, blocked)


def _move_player_until(
    client: ApiClient,
    game_id: str,
    host_token: str,
    player: PlayerCreds,
    goal_fn: Callable[[tuple[int, int]], bool],
    known_opponent_ids: list[str],
    *,
    reserve_ap: int = 0,
    peers: Sequence[PlayerCreds] = (),
    allow_tick: bool = True,
) -> dict[str, Any]:
    """Walk *player* along shortest orthogonal BFS path until *goal_fn* is satisfied."""
    data, path = _unblock_path_if_needed(
        client,
        game_id,
        host_token,
        player,
        goal_fn,
        known_opponent_ids,
        peers=peers,
        allow_tick=allow_tick,
    )

    if allow_tick:
        _ensure_ap(client, game_id, host_token, player, len(path) + reserve_ap)
    else:
        cur_ap = int(_self_state(data)["ap"])
        assert cur_ap >= len(path) + reserve_ap, (
            f"Insufficient AP without session tick: need {len(path) + reserve_ap}, have {cur_ap}"
        )

    for nx, ny in path:
        act_resp = client.act(game_id, player.token, "move", target_x=nx, target_y=ny)
        assert act_resp.status_code == 200, act_resp.text
        data = act_resp.json()
        assert_fog_of_war_redacted(
            data,
            viewer_id=player.player_id,
            known_opponent_ids=known_opponent_ids,
        )

    return _extract_view(data)


def _approach_and_eliminate(
    client: ApiClient,
    game_id: str,
    host_token: str,
    attacker: PlayerCreds,
    victim: PlayerCreds,
    known_opponent_ids: list[str],
    *,
    peers: Sequence[PlayerCreds] = (),
    allow_tick: bool = True,
) -> dict[str, Any]:
    """Move *attacker* into Euclidean vicinity of *victim* and attack until eliminated."""
    attacker_resp = client.get_game(game_id, token=attacker.token)
    assert attacker_resp.status_code == 200, attacker_resp.text
    attacker_data = attacker_resp.json()
    attacker_range = int(_self_state(attacker_data)["range"])
    victim_pos = _player_pos(attacker_data, victim.player_id)

    _move_player_until(
        client,
        game_id,
        host_token,
        attacker,
        lambda pos: in_euclidean_vicinity(pos, victim_pos, attacker_range),
        known_opponent_ids,
        reserve_ap=3,
        peers=peers,
        allow_tick=allow_tick,
    )

    last_payload: dict[str, Any] = {}
    for _ in range(3):
        victim_state = client.get_game(game_id, token=victim.token).json()
        if not _is_alive(_player_record(victim_state, victim.player_id)):
            break
        if allow_tick:
            _ensure_ap(client, game_id, host_token, attacker, 1)
        atk_resp = client.act(
            game_id,
            attacker.token,
            "attack",
            target_player_id=victim.player_id,
        )
        assert atk_resp.status_code == 200, atk_resp.text
        last_payload = atk_resp.json()
        assert_fog_of_war_redacted(
            last_payload,
            viewer_id=attacker.player_id,
            known_opponent_ids=known_opponent_ids,
        )
    return _extract_view(last_payload)


def _assert_single_line_email_text(text: str, label: str) -> None:
    """Assert an email subject/body is non-empty and strictly single-line."""
    assert text and text.strip(), f"{label} must be non-empty"
    assert "\n" not in text and "\r" not in text, f"{label} must be single-line: {text!r}"


# ---------------------------------------------------------------------------
# Local Collection-Safe Playwright UI & Keyboard Helpers (S4, S5, S6)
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


def _select_country_option(select_loc: Locator, country_code: str) -> None:
    """Select a country option by code or matching option text."""
    options = select_loc.evaluate(
        """(el) => Array.from(el.options).map(o => ({value: o.value, text: o.textContent || ''}))"""
    )
    target_val: str | None = None
    upper_code = country_code.strip().upper()
    for opt in options:
        if opt["value"].strip().upper() == upper_code:
            target_val = opt["value"]
            break
    if target_val is None:
        for opt in options:
            if upper_code in opt["text"].upper() and opt["value"]:
                target_val = opt["value"]
                break
    assert target_val is not None, f"Country {country_code!r} not found in <select>: {options[:10]}"
    select_loc.select_option(value=target_val)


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

    create_scope = host_page.locator("section, form").filter(
        has=host_page.get_by_role("button", name=re.compile(r"create\s*game", re.I))
    ).first

    create_scope.get_by_label(re.compile(r"host\s*name|your\s*name|name", re.I)).first.fill(
        host_name
    )
    country_select = create_scope.get_by_label(re.compile(r"country|avatar", re.I)).first
    _select_country_option(country_select, country_code)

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
    join_scope = player_page.locator("section, form").filter(
        has=player_page.get_by_role("button", name=re.compile(r"join", re.I))
    ).first

    join_scope.get_by_label(re.compile(r"game\s*id|invite", re.I)).first.fill(game_id)
    join_scope.get_by_label(re.compile(r"player\s*name|your\s*name|name", re.I)).first.fill(
        player_name
    )
    country_select = join_scope.get_by_label(re.compile(r"country|avatar", re.I)).first
    _select_country_option(country_select, country_code)

    with player_page.expect_response(
        lambda resp: f"/api/games/{game_id}/join" in resp.url and resp.request.method == "POST"
    ) as resp_info:
        join_scope.get_by_role("button", name=re.compile(r"join", re.I)).first.click()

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
    """Locate `<button role="gridcell">` at 0-indexed coordinates ``(x, y)``."""
    return page.get_by_role("grid").get_by_role("row").nth(y).get_by_role("gridcell").nth(x)


def _action_button(page: Page, label_pattern: str) -> Locator:
    """Locate one of the 4 core action mode buttons by accessible name."""
    return page.get_by_role("button", name=re.compile(label_pattern, re.I)).first


def _status_panel(page: Page) -> Locator:
    """Locate the player's self-status panel displaying hearts, AP, and range."""
    return (
        page.locator("section, aside, div")
        .filter(has_text=re.compile(r"\bhearts?\b", re.I))
        .filter(has_text=re.compile(r"\b(ap|action\s*points?)\b", re.I))
        .first
    )


def _assert_stat_value(page: Page, stat_name: str, value: int, *, timeout_ms: int = 5000) -> None:
    """Assert the self status panel shows the expected numeric stat."""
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


def _verify_grid_and_orientation(
    page: Page,
    game_payload: dict[str, Any],
    expected_n: int,
) -> None:
    """Verify n x n ARIA grid structure and that every player's spawn matches (x, y)."""
    from playwright.sync_api import expect

    grid = page.get_by_role("grid")
    expect(grid).to_be_visible()
    rows = grid.get_by_role("row")
    expect(rows).to_have_count(expected_n)
    cells = grid.get_by_role("gridcell")
    expect(cells).to_have_count(expected_n * expected_n)

    for player in _players_list(game_payload):
        if _is_alive(player):
            px, py = int(player["x"]), int(player["y"])
            cell = _grid_cell(page, px, py)
            assert cell.evaluate("el => el.tagName") == "BUTTON"
            label = cell.get_attribute("aria-label") or ""
            assert label.strip(), f"Empty aria-label on occupied cell ({px}, {py})"
            name = str(player.get("name", ""))
            country_name = str(player.get("country_name", ""))
            assert name in label or country_name in label, (
                f"Cell ({px}, {py}) aria-label {label!r} does not match occupant {name!r} / {country_name!r}"
            )


def _ui_move_player_until(
    page: Page,
    api_client: ApiClient,
    game_id: str,
    player_id: str,
    player_name: str,
    goal_fn: Callable[[tuple[int, int]], bool],
) -> tuple[int, int]:
    """Drive UI clicks on ``Move (-1 AP)`` and orthogonal ``gridcell``s along BFS path."""
    from playwright.sync_api import expect

    data = api_client.get_game(game_id).json()
    grid_size = int(data["grid_size"])
    start = _player_pos(data, player_id)
    blocked = _occupied_tiles(data, exclude_id=player_id)
    path = _bfs_path(start, goal_fn, grid_size, blocked)

    for nx, ny in path:
        _action_button(page, r"\bmove\b").click()
        target_cell = _grid_cell(page, nx, ny)
        target_cell.click()
        expect(target_cell).to_have_attribute("aria-label", re.compile(re.escape(player_name), re.I))

    updated = api_client.get_game(game_id).json()
    return _player_pos(updated, player_id)


def _tab_until(
    page: Page,
    predicate_js: str,
    *,
    description: str,
    max_tabs: int = 90,
) -> None:
    """Press Tab (falling back to Shift+Tab) until *predicate_js* evaluates truthy on activeElement.

    Contains ZERO mouse click calls.
    """
    for _ in range(max_tabs):
        if page.evaluate(predicate_js):
            return
        page.keyboard.press("Tab")
    for _ in range(max_tabs):
        if page.evaluate(predicate_js):
            return
        page.keyboard.press("Shift+Tab")
    active_desc = page.evaluate(
        """() => {
            const el = document.activeElement;
            if (!el) return 'null';
            return `${el.tagName}#${el.id}[role=${el.getAttribute('role')}]` +
                   ` aria=${el.getAttribute('aria-label')} text=${(el.textContent||'').trim().slice(0,40)}`;
        }"""
    )
    raise AssertionError(f"Keyboard Tab navigation failed to reach {description}; last={active_desc}")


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


# ---------------------------------------------------------------------------
# Tier 4 Scenario Tests (S1, S2, S3, S4, S5, S6, S9)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
def test_f01_t4_s1_six_player_multiday_alliance_wargame_to_lps(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[S1] Full 6-player multi-day alliance wargame to Last Player Standing.

    - Scenario: S1
    - Feature IDs: F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, F13, F14
    - Tier: Tier 4 (Real-World Multi-Day Wargame Simulation)
    - Technique: End-to-End Multi-Session Lifecycle + Independent Oracles
    - ORIGINAL_REQUEST.md: R1, R2, R3, AC1, AC2, AC3, AC4, AC5, AC6
    """
    emails = [
        "host@wp.test",
        "p2@wp.test",
        "p3@wp.test",
        "p4@wp.test",
        "p5@wp.test",
        "p6@wp.test",
    ]
    setup = setup_active_game(
        api_client,
        player_count=6,
        starting_points=1,
        max_players=6,
        session_time_utc="22:00",
        host_email=emails[0],
        player_emails=emails[1:],
    )
    game_id = setup.game_id
    host = setup.host
    p2, p3, p4, p5, p6 = setup.players[1:]
    all_ids = [p.player_id for p in setup.players]

    # Verify 10x10 dynamic grid scaling and unique initial spawns
    assert setup.grid_size == expected_grid_size(6) == 10
    spawns: set[tuple[int, int]] = set()
    for p in setup.players:
        view = setup.views[p.player_id]
        assert_fog_of_war_redacted(view, viewer_id=p.player_id, known_opponent_ids=all_ids)
        state = _self_state(view)
        assert state["hearts"] == 3
        assert state["range"] == 3
        assert state["ap"] == 1
        assert state["status"] == "alive"
        spawns.add((int(state["x"]), int(state["y"])))
    assert len(spawns) == 6
    assert len(live_server.read_outbox()) == 0

    # Day 1: Host & P2 spend their 1 AP moving; 0 AP players remain active and blocked
    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: pos != _player_pos(setup.views[host.player_id], host.player_id),
        all_ids,
        peers=[p2, p3, p4, p5],
        allow_tick=False,
    )
    blocked_resp = api_client.get_game(game_id, token=host.token).json()
    assert _self_state(blocked_resp)["ap"] == 0
    assert _self_state(blocked_resp)["status"] == "alive"

    hx, hy = _player_pos(blocked_resp, host.player_id)
    occupied = _occupied_tiles(blocked_resp)
    neighbor = next(
        (nx, ny)
        for nx, ny in ((hx + 1, hy), (hx - 1, hy), (hx, hy + 1), (hx, hy - 1))
        if 0 <= nx < 10 and 0 <= ny < 10 and (nx, ny) not in occupied
    )
    zero_err = api_client.act(
        game_id, host.token, "move", target_x=neighbor[0], target_y=neighbor[1]
    )
    assert zero_err.status_code in {400, 409}

    # Day 2..6: Advance 5 sessions; verify single-line outbox email cadence per tick
    for tick_idx in range(1, 6):
        tick_resp = api_client.advance_session(game_id, host_token=host.token)
        assert tick_resp.status_code == 200, tick_resp.text
        outbox = live_server.read_outbox()
        assert len(outbox) == 6 * tick_idx
        for rec in outbox[-6:]:
            _assert_single_line_email_text(rec["subject"], "subject")
            _assert_single_line_email_text(rec["body"], "body")

    # Host recovered from 0 AP and now has 5 AP; P6 stayed idle and holds 6 AP
    p6_before_kill = int(_self_state(api_client.get_game(game_id, token=p6.token).json())["ap"])
    assert p6_before_kill >= 6

    # Alliance: P4 approaches R=3 of P5, P3 approaches R=3 of P4 -> daisy-chain Give AP
    p5_pos = _player_pos(api_client.get_game(game_id).json(), p5.player_id)
    _move_player_until(
        api_client,
        game_id,
        host.token,
        p4,
        lambda pos: in_euclidean_vicinity(pos, p5_pos, 3),
        all_ids,
        reserve_ap=1,
        peers=[host, p2, p3],
    )
    p4_pos = _player_pos(api_client.get_game(game_id).json(), p4.player_id)
    _move_player_until(
        api_client,
        game_id,
        host.token,
        p3,
        lambda pos: in_euclidean_vicinity(pos, p4_pos, 3),
        all_ids,
        reserve_ap=1,
        peers=[host, p2],
    )

    p5_ap_before = int(_self_state(api_client.get_game(game_id, token=p5.token).json())["ap"])
    g1 = api_client.act(game_id, p3.token, "give_ap", target_player_id=p4.player_id)
    assert g1.status_code == 200, g1.text
    g2 = api_client.act(game_id, p4.token, "give_ap", target_player_id=p5.player_id)
    assert g2.status_code == 200, g2.text
    p5_view = api_client.get_game(game_id, token=p5.token).json()
    assert int(_self_state(p5_view)["ap"]) == p5_ap_before + 1
    assert any(
        n.get("kind") == "ap_received" and n.get("from_player_id") == p4.player_id
        for n in _extract_view(p5_view).get("private_notices", [])
    )
    assert_fog_of_war_redacted(
        api_client.get_game(game_id, token=host.token).json(),
        viewer_id=host.player_id,
        known_opponent_ids=all_ids,
    )

    # P2 uses Extend Range (-2 AP -> R=4)
    _ensure_ap(api_client, game_id, host.token, p2, 2)
    ext_resp = api_client.act(game_id, p2.token, "extend_range")
    assert ext_resp.status_code == 200, ext_resp.text
    assert _self_state(ext_resp.json())["range"] == 4

    # Betrayal: Host eliminates P6 (holding >= 6 AP); verify AP stockpile destroyed (no looting)
    p6_tile = _player_pos(api_client.get_game(game_id).json(), p6.player_id)
    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: in_euclidean_vicinity(pos, p6_tile, 3),
        all_ids,
        reserve_ap=3,
        peers=[p2, p3, p4, p5],
    )
    host_ap_pre_kill = int(_self_state(api_client.get_game(game_id, token=host.token).json())["ap"])
    for _ in range(3):
        atk = api_client.act(game_id, host.token, "attack", target_player_id=p6.player_id)
        assert atk.status_code == 200, atk.text
    host_ap_post_kill = int(
        _self_state(api_client.get_game(game_id, token=host.token).json())["ap"]
    )
    assert host_ap_post_kill == host_ap_pre_kill - 3

    p6_dead_view = api_client.get_game(game_id, token=p6.token).json()
    p6_dead_self = _self_state(p6_dead_view)
    assert p6_dead_self["status"] == "eliminated"
    assert p6_dead_self["ap"] == 0
    assert p6_dead_self["x"] is None and p6_dead_self["y"] is None
    assert p6_dead_self["killed_by_id"] == host.player_id
    assert p6_dead_self["killed_by_name"] == host.name

    # Vacated tile p6_tile is now walkable
    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: pos == p6_tile,
        all_ids,
        peers=[p2, p3, p4, p5],
    )
    assert _player_pos(api_client.get_game(game_id).json(), host.player_id) == p6_tile

    # Eliminate P5 and P4 to form a 3-member Jury (P6, P5, P4)
    _approach_and_eliminate(api_client, game_id, host.token, host, p5, all_ids, peers=[p2, p3, p4])
    _approach_and_eliminate(api_client, game_id, host.token, host, p4, all_ids, peers=[p2, p3])

    # All 3 jurors vote for P2 -> tick awards P2 +2 AP (+1 base +1 jury bonus), others +1 AP
    for juror in (p6, p5, p4):
        jv = api_client.jury_vote(game_id, juror.token, p2.player_id)
        assert jv.status_code == 200, jv.text
        assert_fog_of_war_redacted(
            api_client.get_game(game_id, token=host.token).json(),
            viewer_id=host.player_id,
            known_opponent_ids=all_ids,
        )

    ap_before_jury_tick = {
        pl.player_id: int(_self_state(api_client.get_game(game_id, token=pl.token).json())["ap"])
        for pl in (host, p2, p3)
    }
    outbox_before = len(live_server.read_outbox())
    jury_tick = api_client.advance_session(game_id, host_token=host.token)
    assert jury_tick.status_code == 200, jury_tick.text
    assert len(live_server.read_outbox()) == outbox_before + 3  # Only 3 alive players notified

    assert (
        int(_self_state(api_client.get_game(game_id, token=p2.token).json())["ap"])
        == ap_before_jury_tick[p2.player_id] + 2
    )
    assert (
        int(_self_state(api_client.get_game(game_id, token=host.token).json())["ap"])
        == ap_before_jury_tick[host.player_id] + 1
    )
    assert (
        int(_self_state(api_client.get_game(game_id, token=p3.token).json())["ap"])
        == ap_before_jury_tick[p3.player_id] + 1
    )
    assert _self_state(api_client.get_game(game_id, token=p6.token).json())["jury_vote_target_id"] is None

    # P2 eliminates P3 and Host -> Last Player Standing victory
    _approach_and_eliminate(api_client, game_id, host.token, p2, p3, all_ids, peers=[host])
    final_view = _approach_and_eliminate(api_client, game_id, host.token, p2, host, all_ids)
    assert final_view["status"] == "finished"
    assert final_view["winner_id"] == p2.player_id

    # Post-victory actions & jury votes rejected
    assert api_client.act(game_id, p2.token, "extend_range").status_code in {400, 409}
    assert api_client.jury_vote(game_id, p6.token, p2.player_id).status_code in {400, 409}


@pytest.mark.tier4
def test_f04_t4_s2_school_scale_14_player_15x15_simulation(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[S2] School-scale 14-player 15x15 simulation with Jury cycles & 0-AP recovery.

    - Scenario: S2
    - Feature IDs: F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, F13
    - Tier: Tier 4 (School-Scale Wargame Simulation)
    - Technique: Large-Grid Dynamic Pathing + Jury Threshold Boundary Cycles
    - ORIGINAL_REQUEST.md: R1, R2, R3, AC2, AC3, AC4, AC6
    """
    countries_resp = api_client.countries()
    assert countries_resp.status_code == 200
    countries = countries_resp.json()["countries"]
    assert len(countries) >= 14

    video_codes = ["GG", "MN", "KG", "LK", "AZ", "NO", "IS", "MU", "CH", "SA", "GB", "VU", "RO", "BN"]
    available_codes = {c["code"] for c in countries}
    if all(code in available_codes for code in video_codes):
        chosen = video_codes
    else:
        chosen = [c["code"] for c in countries[:14]]

    create_resp = api_client.create_game(
        host_name="HostSchool",
        host_country=chosen[0],
        max_players=14,
        starting_points=0,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host = PlayerCreds(
        player_id=created["host_id"],
        token=created["host_token"],
        name="HostSchool",
        country_code=chosen[0],
        is_host=True,
    )
    players: list[PlayerCreds] = [host]
    for idx in range(1, 14):
        name = f"SchoolP{idx + 1}"
        jr = api_client.join_game(game_id, name, chosen[idx])
        assert jr.status_code == 202, jr.text
        jd = jr.json()
        dec = api_client.decide_player(game_id, host.token, jd["player_id"], approved=True)
        assert dec.status_code == 200, dec.text
        players.append(
            PlayerCreds(
                player_id=jd["player_id"],
                token=jd["player_token"],
                name=name,
                country_code=chosen[idx],
                is_host=False,
            )
        )

    start_resp = api_client.start_game(game_id, host.token)
    assert start_resp.status_code == 200, start_resp.text

    pub = api_client.get_game(game_id).json()
    assert int(pub["grid_size"]) == expected_grid_size(14) == 15
    assert len(_occupied_tiles(pub)) == 14
    all_ids = [p.player_id for p in players]

    # Verify 0 AP starting state & persistence
    p5 = players[4]
    p5_view = api_client.get_game(game_id, token=p5.token).json()
    p5_self = _self_state(p5_view)
    assert p5_self["ap"] == 0
    assert p5_self["hearts"] == 3
    assert p5_self["range"] == 3
    assert p5_self["status"] == "alive"
    assert api_client.act(game_id, p5.token, "extend_range").status_code in {400, 409}

    # Eliminate P11..P14 using Host & P2 -> 4-member Jury
    _approach_and_eliminate(
        api_client,
        game_id,
        host.token,
        host,
        players[10],
        all_ids,
        peers=[p for p in players if p.player_id not in {host.player_id, players[10].player_id}],
    )
    _approach_and_eliminate(
        api_client,
        game_id,
        host.token,
        host,
        players[11],
        all_ids,
        peers=[p for p in players if p.player_id not in {host.player_id, players[11].player_id}],
    )
    _approach_and_eliminate(
        api_client,
        game_id,
        host.token,
        players[1],
        players[12],
        all_ids,
        peers=[p for p in players if p.player_id not in {players[1].player_id, players[12].player_id}],
    )
    _approach_and_eliminate(
        api_client,
        game_id,
        host.token,
        players[1],
        players[13],
        all_ids,
        peers=[p for p in players if p.player_id not in {players[1].player_id, players[13].player_id}],
    )

    jurors = players[10:14]

    # Deadlocked Jury cycle (2-2): P1 & P2 get 2 votes each -> 0 Jury bonus AP
    for idx, cand in enumerate((players[0], players[0], players[1], players[1])):
        assert api_client.jury_vote(game_id, jurors[idx].token, cand.player_id).status_code == 200

    pre_deadlock = {
        p.player_id: int(_self_state(api_client.get_game(game_id, token=p.token).json())["ap"])
        for p in players[:4]
    }
    assert api_client.advance_session(game_id, host_token=host.token).status_code == 200
    for p in players[:4]:
        post_ap = int(_self_state(api_client.get_game(game_id, token=p.token).json())["ap"])
        assert post_ap == pre_deadlock[p.player_id] + 1
    for j in jurors:
        assert _self_state(api_client.get_game(game_id, token=j.token).json())["jury_vote_target_id"] is None

    # Resolved Jury cycle (3-1): P3 gets 3 votes -> +2 AP; P4 gets 1 vote -> +1 AP
    for idx, cand in enumerate((players[2], players[2], players[2], players[3])):
        assert api_client.jury_vote(game_id, jurors[idx].token, cand.player_id).status_code == 200

    pre_resolved = {
        p.player_id: int(_self_state(api_client.get_game(game_id, token=p.token).json())["ap"])
        for p in players[:10]
    }
    assert api_client.advance_session(game_id, host_token=host.token).status_code == 200
    for p in players[:10]:
        expected_gain = 2 if p.player_id == players[2].player_id else 1
        post_ap = int(_self_state(api_client.get_game(game_id, token=p.token).json())["ap"])
        assert post_ap == pre_resolved[p.player_id] + expected_gain
    for j in jurors:
        assert _self_state(api_client.get_game(game_id, token=j.token).json())["ap"] == 0

    # Drain P5 to 0 AP and verify gift recovery from P1
    p5_cur = api_client.get_game(game_id, token=p5.token).json()
    p5_ap = int(_self_state(p5_cur)["ap"])
    if p5_ap % 2 == 1:
        px, py = _player_pos(p5_cur, p5.player_id)
        occ = _occupied_tiles(p5_cur)
        try:
            step = _find_empty_neighbor((px, py), 15, occ)
        except AssertionError:
            _unblock_path_if_needed(
                api_client,
                game_id,
                host.token,
                p5,
                lambda pos: pos != (px, py),
                all_ids,
                peers=[p for p in players[:10] if p.player_id != p5.player_id],
            )
            p5_cur = api_client.get_game(game_id, token=p5.token).json()
            px, py = _player_pos(p5_cur, p5.player_id)
            step = _find_empty_neighbor((px, py), 15, _occupied_tiles(p5_cur))
        assert api_client.act(game_id, p5.token, "move", target_x=step[0], target_y=step[1]).status_code == 200
        p5_ap -= 1
    while p5_ap >= 2:
        assert api_client.act(game_id, p5.token, "extend_range").status_code == 200
        p5_ap -= 2

    p5_zero = api_client.get_game(game_id, token=p5.token).json()
    assert _self_state(p5_zero)["ap"] == 0
    assert _self_state(p5_zero)["status"] == "alive"
    assert api_client.act(game_id, p5.token, "extend_range").status_code in {400, 409}

    # P1 BFS-approaches P5 and gifts 1 AP; P5 immediately moves
    p5_pos = _player_pos(p5_zero, p5.player_id)
    host_range = int(_self_state(api_client.get_game(game_id, token=host.token).json())["range"])
    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: in_euclidean_vicinity(pos, p5_pos, host_range),
        all_ids,
        reserve_ap=1,
        peers=[p for p in players[:10] if p.player_id not in {host.player_id, p5.player_id}],
    )
    # The approach above may have advanced 24h sessions (+1 AP each to P5),
    # so drain P5 back to exactly 0 AP while keeping it inside the host's range.
    while True:
        p5_now = api_client.get_game(game_id, token=p5.token).json()
        p5_left = int(_self_state(p5_now)["ap"])
        if p5_left == 0:
            break
        if p5_left >= 2:
            assert api_client.act(game_id, p5.token, "extend_range").status_code == 200
            continue
        if api_client.act(game_id, p5.token, "give_ap", target_player_id=host.player_id).status_code == 200:
            continue
        # Host is out of P5's (smaller) range: spend the last AP stepping
        # toward the host, which keeps P5 inside the host's range.
        px, py = _player_pos(p5_now, p5.player_id)
        hx, hy = _player_pos(p5_now, host.player_id)
        occ = _occupied_tiles(p5_now)
        here = (px - hx) ** 2 + (py - hy) ** 2
        options = [
            (px + dx, py + dy)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= px + dx < 15 and 0 <= py + dy < 15 and (px + dx, py + dy) not in occ
            and (px + dx - hx) ** 2 + (py + dy - hy) ** 2 < here
        ]
        assert options, "P5 has no free step toward the host"
        assert api_client.act(game_id, p5.token, "move", target_x=options[0][0], target_y=options[0][1]).status_code == 200
    p5_zero = api_client.get_game(game_id, token=p5.token).json()
    assert _self_state(p5_zero)["ap"] == 0
    assert _self_state(p5_zero)["status"] == "alive"
    p5_pos = _player_pos(p5_zero, p5.player_id)
    assert api_client.act(game_id, host.token, "give_ap", target_player_id=p5.player_id).status_code == 200
    p5_revived = api_client.get_game(game_id, token=p5.token).json()
    assert _self_state(p5_revived)["ap"] == 1
    assert_fog_of_war_redacted(p5_revived, viewer_id=p5.player_id, known_opponent_ids=all_ids)

    occ2 = _occupied_tiles(p5_revived)
    try:
        move_target = _find_empty_neighbor(p5_pos, 15, occ2)
    except AssertionError:
        hnx, hny = _find_empty_neighbor(
            _player_pos(p5_revived, host.player_id),
            15,
            occ2,
        )
        assert api_client.act(game_id, host.token, "move", target_x=hnx, target_y=hny).status_code == 200
        occ2 = _occupied_tiles(api_client.get_game(game_id, token=p5.token).json())
        move_target = _find_empty_neighbor(p5_pos, 15, occ2)
    mv = api_client.act(
        game_id, p5.token, "move", target_x=move_target[0], target_y=move_target[1]
    )
    assert mv.status_code == 200, mv.text
    assert _self_state(mv.json())["ap"] == 0


@pytest.mark.tier4
@pytest.mark.concurrency
def test_f15_t4_s3_concurrent_16_ws_session_start_burst(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[S3] Concurrent 16-player WebSocket session-start burst & double-spend race.

    - Scenario: S3
    - Feature IDs: F1, F12, F15
    - Tier: Tier 4 (Real-Time Concurrency & Burst Verification)
    - Technique: Concurrent Async WebSocket Fan-Out + Lock Serialization Check
    - ORIGINAL_REQUEST.md: R1, R3, R4, AC6, AC7
    """
    setup: ActiveGameSetup = setup_active_game(
        api_client,
        player_count=16,
        starting_points=1,
        max_players=16,
    )
    game_id = setup.game_id
    grid_size = setup.grid_size
    assert grid_size == expected_grid_size(16) == 16
    all_ids = [p.player_id for p in setup.players]

    pub = api_client.get_game(game_id).json()
    occupied = _occupied_tiles(pub)

    # Pre-assign mutually disjoint orthogonal empty move targets via maximum bipartite matching
    # (and concurrency-safe non-lethal attack fallback for any player boxed in at spawn)
    b1_positions = [(p.player_id, _player_pos(pub, p.player_id)) for p in setup.players]
    burst1_moves = _bipartite_neighbor_matching(b1_positions, grid_size, occupied)
    after_b1_pos = {pid: burst1_moves.get(pid, pos) for pid, pos in b1_positions}
    fallback_hits: dict[str, int] = {pid: 0 for pid, _ in b1_positions}
    burst1_actions: dict[str, tuple[str, Any]] = {}
    for pid, pos in b1_positions:
        if pid in burst1_moves:
            burst1_actions[pid] = ("move", burst1_moves[pid])
        else:
            cands = [
                opid
                for opid, opos in b1_positions
                if opid != pid
                and in_euclidean_vicinity(pos, opos, 3)
                and in_euclidean_vicinity(pos, after_b1_pos[opid], 3)
            ]
            assert cands, f"Boxed-in player {pid} has no concurrency-safe attack target in R=3"
            target_id = min(cands, key=lambda opid: fallback_hits[opid])
            fallback_hits[target_id] += 1
            assert fallback_hits[target_id] < 3
            burst1_actions[pid] = ("attack", target_id)

    async def _run_concurrent_burst() -> dict[str, Any]:
        sessions = [
            WsSession(live_server.ws_base_url, game_id, p.token) for p in setup.players
        ]
        try:
            await asyncio.gather(*(s.__aenter__() for s in sessions))

            # Initial state_sync on all 16 sockets
            init_frames = await asyncio.gather(
                *(
                    s.recv_until(lambda m: m.get("type") == "state_sync", timeout_s=5.0)
                    for s in sessions
                )
            )
            for p, frame in zip(setup.players, init_frames):
                assert_fog_of_war_redacted(frame, viewer_id=p.player_id, known_opponent_ids=all_ids)

            # Trigger 24h session tick (ap: 1 -> 2 for all 16 players)
            tick_resp = await asyncio.to_thread(
                api_client.advance_session,
                game_id,
                setup.host.token,
            )
            assert tick_resp.status_code == 200, tick_resp.text

            tick_frames = await asyncio.gather(
                *(
                    s.recv_until(
                        lambda m: m.get("type") == "state_sync"
                        and _extract_view(m).get("session_number", 0) >= 1,
                        timeout_s=5.0,
                    )
                    for s in sessions
                )
            )
            for p, frame in zip(setup.players, tick_frames):
                assert int(_self_state(frame)["ap"]) == 2
                assert_fog_of_war_redacted(frame, viewer_id=p.player_id, known_opponent_ids=all_ids)

            # Burst 1: all 16 connected WS clients fire simultaneous 1-AP actions
            def _send_b1(p: PlayerCreds, s: WsSession) -> Any:
                act_kind, target = burst1_actions[p.player_id]
                if act_kind == "move":
                    return s.send_action("move", target_x=target[0], target_y=target[1])
                return s.send_action("attack", target_player_id=target)

            t0 = time.monotonic()
            await asyncio.gather(*(_send_b1(p, s) for p, s in zip(setup.players, sessions)))
            # Wait until every socket observes all 16 actions (state_seq advances by 16)
            expected_seq_after_b1 = int(tick_frames[0]["state_seq"]) + 16
            await asyncio.gather(
                *(
                    s.recv_until(
                        lambda m, target=expected_seq_after_b1: (
                            m.get("type") == "state_sync" and int(m.get("state_seq", 0)) >= target
                        ),
                        timeout_s=10.0,
                    )
                    for s in sessions
                )
            )
            burst_elapsed = time.monotonic() - t0

            # Burst 2: double-spend race — 4 players with matched empty neighbors fire 2 simultaneous actions
            after_b1_pub = await asyncio.to_thread(lambda: api_client.get_game(game_id).json())
            occ_b1 = _occupied_tiles(after_b1_pub)
            b2_positions = [
                (p.player_id, _player_pos(after_b1_pub, p.player_id)) for p in setup.players
            ]
            b2_match = _bipartite_neighbor_matching(b2_positions, grid_size, occ_b1)
            racer_indices = [
                idx for idx, p in enumerate(setup.players) if p.player_id in b2_match
            ][:4]
            assert len(racer_indices) == 4, (
                f"Expected at least 4 players with disjoint neighbors after Burst 1, got {len(racer_indices)}"
            )
            racer_pairs: list[tuple[PlayerCreds, WsSession, tuple[int, int]]] = [
                (setup.players[idx], sessions[idx], b2_match[setup.players[idx].player_id])
                for idx in racer_indices
            ]

            race_coros = []
            for _rp, rs, (tx, ty) in racer_pairs:
                race_coros.append(rs.send_action("move", target_x=tx, target_y=ty))
                race_coros.append(rs.send_action("extend_range"))
            await asyncio.gather(*race_coros)

            drained = await asyncio.gather(*(s.drain(timeout_s=0.6) for s in sessions))
            return {
                "burst_elapsed": burst_elapsed,
                "racer_indices": racer_indices,
                "messages": [list(s.messages) for s in sessions],
                "drained": drained,
            }
        finally:
            await asyncio.gather(*(s.close() for s in sessions), return_exceptions=True)

    result = asyncio.run(_run_concurrent_burst())
    assert result["burst_elapsed"] < 10.0, f"16-WS burst took too long: {result['burst_elapsed']:.2f}s"
    assert live_server.process.poll() is None, "Server crashed during 16-WS concurrent burst"

    # Verify REST state convergence, monotonic state_seq, FoW, and zero double-spends
    final_aps: list[int] = []
    rest_seqs: set[int] = set()
    for idx, p in enumerate(setup.players):
        rest_data = api_client.get_game(game_id, token=p.token).json()
        assert_fog_of_war_redacted(rest_data, viewer_id=p.player_id, known_opponent_ids=all_ids)
        view = _extract_view(rest_data)
        rest_seq = int(view["state_seq"])
        rest_seqs.add(rest_seq)
        ap_val = int(_self_state(rest_data)["ap"])
        assert ap_val >= 0
        final_aps.append(ap_val)

        # Verify monotonic state_seq and FoW across every WS state_sync received by this socket
        last_seq = -1
        for msg in result["messages"][idx]:
            if msg.get("type") == "state_sync":
                seq = int(msg["state_seq"])
                assert seq >= last_seq, f"Non-monotonic state_seq on socket {idx}: {last_seq} -> {seq}"
                last_seq = seq
                assert_fog_of_war_redacted(msg, viewer_id=p.player_id, known_opponent_ids=all_ids)
        assert last_seq == rest_seq, f"Socket {idx} state_seq {last_seq} != REST {rest_seq}"

    assert len(rest_seqs) == 1
    # 4 racers fired 1-AP move + 2-AP extend_range while holding 1 AP -> all 4 end at 0 AP (never -1)
    racer_idx_set = set(result["racer_indices"])
    for idx in range(16):
        if idx in racer_idx_set:
            assert final_aps[idx] == 0
            errors = [m for m in result["messages"][idx] if m.get("type") == "action_error"]
            assert errors, f"Expected action_error for double-spend racer {idx}"
        else:
            # Remaining 12 players acted once in Burst 1 (2 -> 1 AP)
            assert final_aps[idx] == 1


@pytest.mark.tier4
@pytest.mark.ui
def test_f16_t4_s4_browser_clickable_multiplayer_gameplay(
    playwright_browser: Browser,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[S4] 3-browser clickable multiplayer gameplay with host rejections & live WS sync.

    - Scenario: S4
    - Feature IDs: F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F13, F16
    - Tier: Tier 4 (Multi-Browser End-to-End Clickable UI)
    - Technique: 3 Isolated Playwright Contexts + Dynamic BFS Clicks
    - ORIGINAL_REQUEST.md: R1, R2, R4, AC6, AC8
    """
    from playwright.sync_api import expect

    with (
        _open_player_context(playwright_browser, live_server.base_url) as host_page,
        _open_player_context(playwright_browser, live_server.base_url) as p2_page,
        _open_player_context(playwright_browser, live_server.base_url) as p3_page,
    ):
        game_id, _ = _create_game_via_ui(
            host_page,
            host_name="UiHost",
            country_code="NO",
            max_players=3,
            starting_points=14,
        )
        _ = _join_game_via_ui(p2_page, game_id=game_id, player_name="UiAlly", country_code="SE")
        _ = _join_game_via_ui(p3_page, game_id=game_id, player_name="UiFoe", country_code="DK")

        _approve_player_via_ui(host_page, "UiAlly")
        _approve_player_via_ui(host_page, "UiFoe")
        host_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

        for page in (host_page, p2_page, p3_page):
            expect(page.get_by_role("grid")).to_be_visible()

        pub = api_client.get_game(game_id).json()
        assert int(pub["grid_size"]) == 7
        for page in (host_page, p2_page, p3_page):
            _verify_grid_and_orientation(page, pub, 7)

        players_by_name = {p["name"]: p for p in _players_list(pub)}
        host_id = players_by_name["UiHost"]["player_id"]
        p2_id = players_by_name["UiAlly"]["player_id"]
        p3_id = players_by_name["UiFoe"]["player_id"]

        # Ensure UiHost and UiFoe are outside R=3 before testing out-of-range Attack rejection
        host_pos = _player_pos(pub, host_id)
        p3_pos = _player_pos(pub, p3_id)
        if in_euclidean_vicinity(host_pos, p3_pos, 3):
            p3_pos = _ui_move_player_until(
                p3_page,
                api_client,
                game_id,
                p3_id,
                "UiFoe",
                lambda pos: not in_euclidean_vicinity(host_pos, pos, 3),
            )

        # Out-of-range Attack rejection on host_page
        _action_button(host_page, r"\battack\b").click()
        _grid_cell(host_page, p3_pos[0], p3_pos[1]).click()
        live_notice = host_page.locator('[aria-live="polite"], [role="alert"], [aria-live="assertive"]')
        expect(live_notice.first).to_contain_text(re.compile(r"range|vicinity|far|error|cannot", re.I))
        _assert_stat_value(host_page, "ap", 14)
        _assert_stat_value(p3_page, "hearts", 3)

        # Invalid non-adjacent Move rejection on host_page
        bad_x = (host_pos[0] + 2) % 7
        bad_y = (host_pos[1] + 2) % 7
        _action_button(host_page, r"\bmove\b").click()
        _grid_cell(host_page, bad_x, bad_y).click()
        expect(live_notice.first).not_to_be_empty()
        _assert_stat_value(host_page, "ap", 14)

        # Walk host_page into R=3 of UiAlly and verify passive p3_page updates live via WS
        pub_now = api_client.get_game(game_id).json()
        p2_pos = _player_pos(pub_now, p2_id)
        new_host_pos = _ui_move_player_until(
            host_page,
            api_client,
            game_id,
            host_id,
            "UiHost",
            lambda pos: in_euclidean_vicinity(pos, p2_pos, 3),
        )
        expect(_grid_cell(p3_page, new_host_pos[0], new_host_pos[1])).to_have_attribute(
            "aria-label", re.compile(r"UiHost", re.I)
        )

        # Give AP (-1 AP) from UiHost -> UiAlly & Fog-of-War check on UiFoe
        _action_button(host_page, r"\bgive\s*ap\b").click()
        _grid_cell(host_page, p2_pos[0], p2_pos[1]).click()
        _assert_stat_value(p2_page, "ap", 15)
        p3_body_text = p3_page.locator("body").inner_text()
        assert "15 AP" not in p3_body_text and "AP: 15" not in p3_body_text

        # Extend Range (-2 AP) on p2_page -> ap 15 -> 13, range 3 -> 4
        _action_button(p2_page, r"\bextend\s*range\b").click()
        _assert_stat_value(p2_page, "ap", 13)
        _assert_stat_value(p2_page, "range", 4)

        # Attack (-1 AP) from p2_page -> UiHost -> p2 ap 13 -> 12, host hearts 3 -> 2
        _action_button(p2_page, r"\battack\b").click()
        _grid_cell(p2_page, new_host_pos[0], new_host_pos[1]).click()
        _assert_stat_value(p2_page, "ap", 12)
        _assert_stat_value(host_page, "hearts", 2)


@pytest.mark.tier4
@pytest.mark.ui
def test_f11_t4_s5_browser_jury_and_zero_point_recovery(
    playwright_browser: Browser,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[S5] Browser Jury voting lifecycle and 0-AP persistence + in-browser gift recovery.

    - Scenario: S5
    - Feature IDs: F9, F10, F11, F12, F16
    - Tier: Tier 4 (Browser Jury & Zero-Point Recovery Lifecycle)
    - Technique: 3 Isolated Playwright Contexts + State Transition Verification
    - ORIGINAL_REQUEST.md: R2, R3, R4, AC3, AC4, AC8
    """
    from playwright.sync_api import expect

    with (
        _open_player_context(playwright_browser, live_server.base_url) as host_page,
        _open_player_context(playwright_browser, live_server.base_url) as victim_page,
        _open_player_context(playwright_browser, live_server.base_url) as zero_ap_page,
    ):
        game_id, _ = _create_game_via_ui(
            host_page,
            host_name="JuryHost",
            country_code="NO",
            max_players=3,
            starting_points=14,
        )
        _ = _join_game_via_ui(victim_page, game_id=game_id, player_name="JuryVictim", country_code="SE")
        _ = _join_game_via_ui(zero_ap_page, game_id=game_id, player_name="ZeroPlayer", country_code="DK")

        _approve_player_via_ui(host_page, "JuryVictim")
        _approve_player_via_ui(host_page, "ZeroPlayer")
        host_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

        for page in (host_page, victim_page, zero_ap_page):
            expect(page.get_by_role("grid")).to_be_visible()

        pub = api_client.get_game(game_id).json()
        by_name = {p["name"]: p for p in _players_list(pub)}
        host_id = by_name["JuryHost"]["player_id"]
        victim_id = by_name["JuryVictim"]["player_id"]
        zero_id = by_name["ZeroPlayer"]["player_id"]

        # Move JuryVictim and ZeroPlayer near center (3, 3) so host can reach both in R=3
        victim_pos = _ui_move_player_until(
            victim_page,
            api_client,
            game_id,
            victim_id,
            "JuryVictim",
            lambda pos: in_euclidean_vicinity(pos, (3, 3), 2),
        )
        zero_pos = _ui_move_player_until(
            zero_ap_page,
            api_client,
            game_id,
            zero_id,
            "ZeroPlayer",
            lambda pos: in_euclidean_vicinity(pos, (3, 3), 2),
        )

        # Drain ZeroPlayer's remaining AP to exact 0 in-browser
        # Read actual remaining AP safely from DOM by stepping/extending until 0 AP disabled
        # Perform at most 1 move if current panel shows an odd AP number
        panel_text = _status_panel(zero_ap_page).inner_text()
        ap_match = re.search(r"(?:action\s*points?|ap)\D*(\d+)|\b(\d+)\s*(?:ap|action\s*points?)", panel_text, re.I)
        assert ap_match is not None, f"Could not parse AP from status panel: {panel_text!r}"
        cur_ap = int(ap_match.group(1) or ap_match.group(2))
        if cur_ap % 2 == 1:
            occ_now = _occupied_tiles(api_client.get_game(game_id).json())
            step = next(
                (nx, ny)
                for nx, ny in (
                    (zero_pos[0] + 1, zero_pos[1]),
                    (zero_pos[0] - 1, zero_pos[1]),
                    (zero_pos[0], zero_pos[1] + 1),
                    (zero_pos[0], zero_pos[1] - 1),
                )
                if 0 <= nx < 7 and 0 <= ny < 7 and (nx, ny) not in occ_now
            )
            _action_button(zero_ap_page, r"\bmove\b").click()
            _grid_cell(zero_ap_page, step[0], step[1]).click()
            expect(_grid_cell(zero_ap_page, step[0], step[1])).to_have_attribute(
                "aria-label", re.compile(r"ZeroPlayer", re.I)
            )
            zero_pos = step
            cur_ap -= 1
        while cur_ap >= 2:
            _action_button(zero_ap_page, r"\bextend\s*range\b").click()
            cur_ap -= 2
            _assert_stat_value(zero_ap_page, "ap", cur_ap)

        _assert_stat_value(zero_ap_page, "ap", 0)
        for pat in (r"\bmove\b", r"\battack\b", r"\bgive\s*ap\b", r"\bextend\s*range\b"):
            _assert_button_disabled(_action_button(zero_ap_page, pat), True)
        # ZeroPlayer remains active on the board across all 3 views
        for page in (host_page, victim_page, zero_ap_page):
            expect(_grid_cell(page, zero_pos[0], zero_pos[1])).to_have_attribute(
                "aria-label", re.compile(r"ZeroPlayer", re.I)
            )

        # JuryHost walks within R=3 of both JuryVictim and ZeroPlayer, then eliminates JuryVictim
        _ui_move_player_until(
            host_page,
            api_client,
            game_id,
            host_id,
            "JuryHost",
            lambda pos: (
                in_euclidean_vicinity(pos, victim_pos, 3)
                and in_euclidean_vicinity(pos, zero_pos, 3)
            ),
        )
        for _ in range(3):
            _action_button(host_page, r"\battack\b").click()
            _grid_cell(host_page, victim_pos[0], victim_pos[1]).click()
            time.sleep(0.1)

        # Victim sees elimination, killer name, vacated tile, and Jury panel
        expect(_status_panel(victim_page)).to_contain_text(re.compile(r"eliminat|dead|0\s*hearts?", re.I))
        expect(victim_page.locator("body")).to_contain_text("JuryHost")
        expect(_grid_cell(host_page, victim_pos[0], victim_pos[1])).not_to_have_attribute(
            "aria-label", re.compile(r"JuryVictim", re.I)
        )

        jury_panel = victim_page.locator("section, div, aside").filter(
            has=victim_page.get_by_role("heading", name=re.compile(r"jury", re.I))
        ).first
        expect(jury_panel).to_be_visible()
        cand_select = jury_panel.locator("select").first
        expect(cand_select).to_be_visible()

        # Cast vote for JuryHost, then update vote to ZeroPlayer (or Abstain)
        _select_country_option_or_text(cand_select, "JuryHost")
        jury_panel.get_by_role("button", name=re.compile(r"vote", re.I)).first.click()
        expect(jury_panel).to_contain_text(re.compile(r"JuryHost", re.I))

        abstain_btn = jury_panel.get_by_role("button", name=re.compile(r"abstain", re.I))
        if abstain_btn.count() > 0:
            abstain_btn.first.click()
        else:
            _select_country_option_or_text(cand_select, "ZeroPlayer")
            jury_panel.get_by_role("button", name=re.compile(r"vote", re.I)).first.click()

        # Game remains active with 2 alive players
        mid_pub = api_client.get_game(game_id).json()
        assert mid_pub["status"] == "active"
        assert sum(1 for p in _players_list(mid_pub) if _is_alive(p)) == 2

        # JuryHost gifts 1 AP to ZeroPlayer -> ZeroPlayer recovers and moves in-browser
        _action_button(host_page, r"\bgive\s*ap\b").click()
        _grid_cell(host_page, zero_pos[0], zero_pos[1]).click()

        _assert_stat_value(zero_ap_page, "ap", 1)
        _assert_button_disabled(_action_button(zero_ap_page, r"\bmove\b"), False)
        _assert_button_disabled(_action_button(zero_ap_page, r"\battack\b"), False)
        _assert_button_disabled(_action_button(zero_ap_page, r"\bgive\s*ap\b"), False)
        _assert_button_disabled(_action_button(zero_ap_page, r"\bextend\s*range\b"), True)

        occ_final = _occupied_tiles(api_client.get_game(game_id).json())
        recover_step = next(
            (nx, ny)
            for nx, ny in (
                (zero_pos[0] + 1, zero_pos[1]),
                (zero_pos[0] - 1, zero_pos[1]),
                (zero_pos[0], zero_pos[1] + 1),
                (zero_pos[0], zero_pos[1] - 1),
            )
            if 0 <= nx < 7 and 0 <= ny < 7 and (nx, ny) not in occ_final
        )
        _action_button(zero_ap_page, r"\bmove\b").click()
        _grid_cell(zero_ap_page, recover_step[0], recover_step[1]).click()
        expect(_grid_cell(zero_ap_page, recover_step[0], recover_step[1])).to_have_attribute(
            "aria-label", re.compile(r"ZeroPlayer", re.I)
        )
        _assert_stat_value(zero_ap_page, "ap", 0)


def _select_country_option_or_text(select_loc: Locator, target_text: str) -> None:
    """Select an ``<option>`` whose value or visible text matches *target_text*."""
    options = select_loc.evaluate(
        """(el) => Array.from(el.options).map(o => ({value: o.value, text: o.textContent || ''}))"""
    )
    for opt in options:
        if target_text.casefold() in opt["text"].casefold() or opt["value"] == target_text:
            select_loc.select_option(value=opt["value"])
            return
    raise AssertionError(f"Option matching {target_text!r} not found in <select>: {options}")


@pytest.mark.tier4
@pytest.mark.ui
def test_f16_t4_s6_keyboard_only_navigation_and_screen_reader_audit(
    playwright_browser: Browser,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[S6] Keyboard-only lobby, arrow-key grid traversal, action execution & screen-reader audit.

    - Scenario: S6
    - Feature IDs: F6, F7, F8, F9, F16
    - Tier: Tier 4 (Keyboard-Only & Screen-Reader Semantic Audit)
    - Technique: Zero-Mouse Keyboard Traversal (Tab / Shift+Tab / Arrow* / Enter / Space)
    - ORIGINAL_REQUEST.md: R4, AC8, AC9

    IMPORTANT: This test MUST contain ZERO mouse click calls.
    """
    from playwright.sync_api import expect

    with _open_player_context(playwright_browser, live_server.base_url) as host_page:
        # Focus Create Game host name field via Tab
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
        host_page.keyboard.type("KeyHost")

        # Tab to Create Game country <select> and choose a valid option via ArrowDown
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
            val = host_page.evaluate("() => document.activeElement.value")
            if val:
                break
            host_page.keyboard.press("ArrowDown")
        chosen_host_country = str(host_page.evaluate("() => document.activeElement.value"))
        assert chosen_host_country, "Failed to select host country via keyboard"

        # Tab to starting_points input and enter 4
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
        host_page.keyboard.type("4")

        # Tab to Create Game submit button and press Enter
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
        created_body = create_resp_info.value.json()
        game_id = str(created_body["game_id"])
        expect(host_page.locator("body")).to_contain_text(game_id)

        # Pick a distinct country from /api/countries and join P2 via API
        countries = api_client.countries().json()["countries"]
        p2_country = next(
            c["code"]
            for c in countries
            if c["code"].upper() != chosen_host_country.upper()
            and c["name"].casefold() != chosen_host_country.casefold()
        )
        join_resp = api_client.join_game(game_id, "KeyAlly", p2_country)
        assert join_resp.status_code == 202, join_resp.text

        # Wait for Approve button in Host queue, Tab to it, press Space
        expect(host_page.get_by_role("button", name=re.compile(r"approve", re.I)).first).to_be_visible()
        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                if (!el || el.tagName !== 'BUTTON') return false;
                const txt = (el.textContent || el.getAttribute('aria-label') || '').toLowerCase();
                return txt.includes('approve');
            }""",
            description="Approve pending player button",
        )
        host_page.keyboard.press(" ")

        # Tab to Start Game button and press Enter
        start_btn = host_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first
        _assert_button_disabled(start_btn, False)
        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                if (!el || el.tagName !== 'BUTTON') return false;
                const txt = (el.textContent || el.getAttribute('aria-label') || '').toLowerCase();
                return txt.includes('start') && txt.includes('game');
            }""",
            description="Start Game button",
        )
        host_page.keyboard.press("Enter")

        # Wait for 6x6 grid
        expect(host_page.get_by_role("grid")).to_be_visible()
        expect(host_page.get_by_role("grid").get_by_role("gridcell")).to_have_count(36)

        pub = api_client.get_game(game_id).json()
        host_id = next(p["player_id"] for p in _players_list(pub) if p["name"] == "KeyHost")
        hx, hy = _player_pos(pub, host_id)
        occ = _occupied_tiles(pub)
        nx, ny = next(
            (tx, ty)
            for tx, ty in ((hx + 1, hy), (hx - 1, hy), (hx, hy + 1), (hx, hy - 1))
            if 0 <= tx < 6 and 0 <= ty < 6 and (tx, ty) not in occ
        )

        # Tab to Move (-1 AP) button and activate with Enter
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

        # Tab into role="grid" onto a gridcell and traverse to (nx, ny) using Arrow keys only
        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                return Boolean(el && el.getAttribute('role') === 'gridcell');
            }""",
            description="Gridcell inside role=grid",
        )
        cx, cy = _focused_gridcell_coords(host_page)

        while cx != nx:
            key = "ArrowRight" if nx > cx else "ArrowLeft"
            expected_x = cx + (1 if nx > cx else -1)
            host_page.keyboard.press(key)
            cx, cy = _focused_gridcell_coords(host_page)
            assert cx == expected_x, f"Expected x={expected_x} after {key}, got ({cx}, {cy})"
            label = str(host_page.evaluate("() => document.activeElement.getAttribute('aria-label') || ''"))
            assert label.strip(), f"Empty aria-label on gridcell ({cx}, {cy})"

        while cy != ny:
            key = "ArrowDown" if ny > cy else "ArrowUp"
            expected_y = cy + (1 if ny > cy else -1)
            host_page.keyboard.press(key)
            cx, cy = _focused_gridcell_coords(host_page)
            assert cy == expected_y, f"Expected y={expected_y} after {key}, got ({cx}, {cy})"
            label = str(host_page.evaluate("() => document.activeElement.getAttribute('aria-label') || ''"))
            assert label.strip(), f"Empty aria-label on gridcell ({cx}, {cy})"

        assert (cx, cy) == (nx, ny)
        host_page.keyboard.press(" ")

        # Verify Move executed, AP 4 -> 3, and aria-live="polite" updated
        expect(_grid_cell(host_page, nx, ny)).to_have_attribute(
            "aria-label", re.compile(r"KeyHost", re.I)
        )
        _assert_stat_value(host_page, "ap", 3)
        live_polite = host_page.locator('[aria-live="polite"]').first
        expect(live_polite).not_to_be_empty()
        assert _player_pos(api_client.get_game(game_id).json(), host_id) == (nx, ny)

        # Keyboard-only Extend Range (-2 AP): Tab to Extend Range and press Enter
        _tab_until(
            host_page,
            """() => {
                const el = document.activeElement;
                if (!el || el.tagName !== 'BUTTON') return false;
                const txt = (el.textContent || el.getAttribute('aria-label') || '').toLowerCase();
                return txt.includes('extend') && txt.includes('range');
            }""",
            description="Extend Range action button",
        )
        host_page.keyboard.press("Enter")
        _assert_stat_value(host_page, "ap", 1)
        _assert_stat_value(host_page, "range", 4)
        expect(live_polite).not_to_be_empty()


@pytest.mark.tier4
@pytest.mark.parametrize("email_mode", ["outbox", "smtp"])
def test_f14_t4_s9_email_bot_session_discipline_outbox_and_smtp(
    tmp_path: Path,
    email_mode: str,
) -> None:
    """[S9] Email notification bot emits 1-line summaries ONLY at session-start AP acquisition.

    - Scenario: S9
    - Feature IDs: F1, F12, F14
    - Tier: Tier 4 (End-to-End Notification Bot Discipline)
    - Technique: Dual-Mode Sink Verification (JSONL Outbox & Local SMTP Capture)
    - ORIGINAL_REQUEST.md: R1, R3, AC4, AC5
    """
    server = start_live_server(
        tmp_path / email_mode,
        extra_env={"WORLDPEACE_EMAIL_MODE": email_mode},
    )
    try:
        with ApiClient(server.base_url) as client:
            countries = client.countries().json()["countries"]
            codes = [c["code"] for c in countries[:5]]

            def _read_messages() -> list[tuple[str, str, str]]:
                if email_mode == "outbox":
                    return [
                        (str(r["to"]), str(r["subject"]), str(r["body"]))
                        for r in server.read_outbox()
                    ]
                return [
                    (m.rcpt_to[0] if m.rcpt_to else "", m.subject, m.body)
                    for m in server.read_captured_emails()
                ]

            create_resp = client.create_game(
                host_name="MailHost",
                host_country=codes[0],
                host_email="host@wp.test",
                max_players=5,
                starting_points=30,
            )
            assert create_resp.status_code == 201, create_resp.text
            created = create_resp.json()
            game_id = created["game_id"]
            host = PlayerCreds(
                player_id=created["host_id"],
                token=created["host_token"],
                name="MailHost",
                country_code=codes[0],
                is_host=True,
                email="host@wp.test",
            )

            p2_j = client.join_game(game_id, "MailAlly", codes[1], email="ally@wp.test").json()
            p3_j = client.join_game(game_id, "MailTarget", codes[2], email="target@wp.test").json()
            p4_j = client.join_game(game_id, "NoEmailAlive", codes[3], email=None).json()
            _p5_j = client.join_game(
                game_id, "PendingEmail", codes[4], email="pending@wp.test"
            ).json()

            for pid in (p2_j["player_id"], p3_j["player_id"], p4_j["player_id"]):
                assert client.decide_player(game_id, host.token, pid, approved=True).status_code == 200
            # Intentionally leave PendingEmail unapproved
            assert client.start_game(game_id, host.token).status_code == 200

            p2 = PlayerCreds(p2_j["player_id"], p2_j["player_token"], "MailAlly", codes[1], False, "ally@wp.test")
            p3 = PlayerCreds(p3_j["player_id"], p3_j["player_token"], "MailTarget", codes[2], False, "target@wp.test")
            p4 = PlayerCreds(p4_j["player_id"], p4_j["player_token"], "NoEmailAlive", codes[3], False, None)
            all_ids = [host.player_id, p2.player_id, p3.player_id, p4.player_id]

            # Perform move, extend_range, give_ap, 0-AP error, non-lethal & lethal attack
            assert client.act(game_id, p2.token, "extend_range").status_code == 200
            p4_ap = int(_self_state(client.get_game(game_id, token=p4.token).json())["ap"])
            while p4_ap >= 2:
                r = client.act(game_id, p4.token, "extend_range")
                assert r.status_code == 200, r.text
                p4_ap = int(_self_state(r.json())["ap"])
            if p4_ap == 1:
                p4_view = client.get_game(game_id, token=p4.token).json()
                nx, ny = _find_empty_neighbor(
                    _player_pos(p4_view, p4.player_id),
                    8,
                    _occupied_tiles(p4_view),
                )
                mv = client.act(game_id, p4.token, "move", target_x=nx, target_y=ny)
                assert mv.status_code == 200, mv.text
                p4_ap = int(_self_state(mv.json())["ap"])
            assert p4_ap == 0
            assert client.act(game_id, p4.token, "extend_range").status_code in {400, 409}

            p2_pos = _player_pos(client.get_game(game_id).json(), p2.player_id)
            _move_player_until(
                client,
                game_id,
                host.token,
                host,
                lambda pos: in_euclidean_vicinity(pos, p2_pos, 3),
                all_ids,
                reserve_ap=1,
                peers=[p3],
                allow_tick=False,
            )
            assert client.act(game_id, host.token, "give_ap", target_player_id=p2.player_id).status_code == 200
            _approach_and_eliminate(
                client,
                game_id,
                host.token,
                host,
                p3,
                all_ids,
                peers=[p2],
                allow_tick=False,
            )

            # Assert ZERO emails sent before first 24h session tick
            pre_tick_view = _extract_view(client.get_game(game_id, token=host.token).json())
            assert int(pre_tick_view.get("session_number", 0)) == 0
            assert _read_messages() == []

            # Tick 1 & Tick 2: exactly 2 emails per tick (host@wp.test & ally@wp.test only)
            for expected_count in (2, 4):
                tick = client.advance_session(game_id, host_token=host.token)
                assert tick.status_code == 200, tick.text
                deadline = time.monotonic() + 3.0
                while len(_read_messages()) < expected_count and time.monotonic() < deadline:
                    time.sleep(0.05)

                msgs = _read_messages()
                assert len(msgs) == expected_count
                batch = msgs[-2:]
                assert {m[0] for m in batch} == {"host@wp.test", "ally@wp.test"}
                for _to, subj, body in batch:
                    _assert_single_line_email_text(subj, "subject")
                    _assert_single_line_email_text(body, "body")
    finally:
        server.stop()
