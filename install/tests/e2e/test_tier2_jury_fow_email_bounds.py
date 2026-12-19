"""Tier 2 Boundary Value Analysis & Error-Path opaque-box E2E tests for Features F10–F17.

Features covered:
- F10: Elimination, AP Destruction & Killer Reveal (5 tests)
- F11: Dead-Player Jury Voting (`3 votes = +1 AP`) (6 tests)
- F12: 24h Session Scheduler & Zero-Point Rule (5 tests)
- F13: Fog of War State Projection & Host Equality (5 tests)
- F14: Optional One-Line Session Email Bot (5 tests)
- F15: Real-Time Concurrent Broadcast (WebSockets) (5 tests)
- F16: Accessible Clickable UI & Error/Disabled Boundaries (6 tests)
- F17: Hosting Docs, Rules Spec & R5 Attribution Compliance (6 tests)

Total: 43 Tier 2 tests.
Strictly opaque-box: ZERO ``worldpeace.*`` imports.
Collection-safe: ZERO top-level runtime ``playwright`` or ``axe_playwright_python`` imports.
Fail-loud: ZERO ``pytest.skip()`` or ``pytest.importorskip()`` calls.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterator
import contextlib
import json
from pathlib import Path
import re
import time
import tomllib
from typing import TYPE_CHECKING, Any

import pytest
import websockets
import websockets.exceptions

from tests.e2e.helpers.client import (
    ActiveGameSetup,
    ApiClient,
    PlayerCreds,
    WsSession,
    assert_fog_of_war_redacted,
    in_euclidean_vicinity,
    setup_active_game,
)
from tests.e2e.helpers.server import LiveServer, start_live_server

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Locator, Page

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Repository top level: LICENSE, ATTRIBUTIONS.md and docs/ live one level above install/.
_TOP_ROOT = _REPO_ROOT.parent
_LINE_BREAK_CHARS = ("\n", "\r", "\x85", "\u2028", "\u2029")
_ORTHOGONAL_DELTAS = ((1, 0), (-1, 0), (0, 1), (0, -1))


# ---------------------------------------------------------------------------
# Local Opaque-Box View, Error, BFS Positioning & AP Helpers
# ---------------------------------------------------------------------------


def _extract_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract a ``PlayerGameView`` dict from REST GET, POST action/jury, or WS payload."""
    if isinstance(payload.get("view"), dict):
        return payload["view"]
    if isinstance(payload.get("self_view"), dict):
        return payload["self_view"]
    if "self_state" in payload or "players" in payload:
        return payload
    raise AssertionError(
        f"Expected view/self_view/self_state in payload, got keys: {sorted(payload)}"
    )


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


def _find_player(players: list[dict[str, Any]], player_id: str) -> dict[str, Any]:
    """Return the public player entry matching *player_id*."""
    for entry in players:
        if entry.get("player_id") == player_id:
            return entry
    raise AssertionError(f"Player {player_id!r} not found in players list")


def _is_alive(entry: dict[str, Any]) -> bool:
    """Return True when a PublicPlayerView entry represents a living player."""
    status = entry.get("status")
    if status is not None:
        if "alive" in entry:
            assert entry["alive"] is (status == "alive")
        return status == "alive"
    if "alive" in entry:
        return bool(entry["alive"])
    raise AssertionError(f"Public player entry lacks status/alive fields: {entry}")


def _is_eliminated(entry: dict[str, Any]) -> bool:
    """Return True when a PublicPlayerView entry represents an eliminated player."""
    status = entry.get("status")
    if status is not None:
        if "alive" in entry:
            assert entry["alive"] is (status == "alive")
        return status == "eliminated"
    if "alive" in entry:
        return entry["alive"] is False
    raise AssertionError(f"Public player entry lacks status/alive fields: {entry}")


def _extract_error_code(resp_json: dict[str, Any]) -> str:
    """Extract RuleViolation error code from FastAPI error JSON shapes."""
    if isinstance(resp_json.get("code"), str):
        return resp_json["code"]
    detail = resp_json.get("detail")
    if isinstance(detail, dict) and isinstance(detail.get("code"), str):
        return detail["code"]
    return ""


def _get_self_view(client: ApiClient, game_id: str, creds: PlayerCreds) -> dict[str, Any]:
    """Fetch ``PlayerGameView`` for *creds* via ``GET /api/games/{id}``."""
    resp = client.get_game(game_id, token=creds.token)
    assert resp.status_code == 200, f"GET game failed ({resp.status_code}): {resp.text}"
    return _extract_view(resp.json())


def _occupied_tiles(
    payload: dict[str, Any],
    *,
    exclude_id: str | None = None,
) -> set[tuple[int, int]]:
    """Return coordinates currently occupied by living players."""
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

    raise AssertionError(
        f"No orthogonal path from {start} to {len(goals)} goals on {grid_size}x{grid_size} "
        f"avoiding {occupied}"
    )


def _move_into_vicinity(
    client: ApiClient,
    setup: ActiveGameSetup,
    mover: PlayerCreds,
    target: PlayerCreds,
) -> dict[str, Any]:
    """Move *mover* orthogonally until *target* is within *mover*'s Euclidean range."""
    view = _get_self_view(client, setup.game_id, mover)
    self_state = view["self_state"]
    mover_pos = (int(self_state["x"]), int(self_state["y"]))
    mover_range = int(self_state["range"])

    players = _extract_players(view)
    target_entry = _find_player(players, target.player_id)
    target_pos = (int(target_entry["x"]), int(target_entry["y"]))

    if in_euclidean_vicinity(mover_pos, target_pos, mover_range):
        return view

    occupied = _occupied_tiles(view, exclude_id=mover.player_id)
    goals = {
        (gx, gy)
        for gx in range(setup.grid_size)
        for gy in range(setup.grid_size)
        if (gx, gy) not in occupied and in_euclidean_vicinity((gx, gy), target_pos, mover_range)
    }
    path = _bfs_path(setup.grid_size, mover_pos, goals, occupied)
    for nx, ny in path:
        move_resp = client.act(
            setup.game_id, mover.token, "move", target_x=nx, target_y=ny
        )
        assert move_resp.status_code == 200, (
            f"Positioning move failed ({move_resp.status_code}): {move_resp.text}"
        )
        view = _extract_view(move_resp.json())
    return view


def _move_adjacent_to(
    client: ApiClient,
    setup: ActiveGameSetup,
    mover: PlayerCreds,
    target: PlayerCreds,
) -> dict[str, Any]:
    """Move *mover* orthogonally to an empty tile at Manhattan distance 1 from *target*."""
    view = _get_self_view(client, setup.game_id, mover)
    self_state = view["self_state"]
    mover_pos = (int(self_state["x"]), int(self_state["y"]))

    players = _extract_players(view)
    target_entry = _find_player(players, target.player_id)
    tx, ty = int(target_entry["x"]), int(target_entry["y"])

    if abs(mover_pos[0] - tx) + abs(mover_pos[1] - ty) == 1:
        return view

    occupied = _occupied_tiles(view, exclude_id=mover.player_id)
    goals = {
        (tx + dx, ty + dy)
        for dx, dy in _ORTHOGONAL_DELTAS
        if 0 <= tx + dx < setup.grid_size
        and 0 <= ty + dy < setup.grid_size
        and (tx + dx, ty + dy) not in occupied
    }
    path = _bfs_path(setup.grid_size, mover_pos, goals, occupied)
    for nx, ny in path:
        move_resp = client.act(
            setup.game_id, mover.token, "move", target_x=nx, target_y=ny
        )
        assert move_resp.status_code == 200, (
            f"Adjacent positioning move failed ({move_resp.status_code}): {move_resp.text}"
        )
        view = _extract_view(move_resp.json())
    return view


def _drain_ap_to_exact(
    client: ApiClient,
    setup: ActiveGameSetup,
    player: PlayerCreds,
    desired_ap: int,
    *,
    stay_in_range_of: tuple[tuple[int, int], int] | None = None,
) -> dict[str, Any]:
    """Spend AP via orthogonal moves (preserving optional range) until ``ap == desired_ap``."""
    view = _get_self_view(client, setup.game_id, player)
    cur_ap = int(view["self_state"]["ap"])
    assert cur_ap >= desired_ap, f"Cannot drain from {cur_ap} AP to {desired_ap} AP"

    def _valid_neighbors(v: dict[str, Any]) -> list[tuple[int, int]]:
        px = int(v["self_state"]["x"])
        py = int(v["self_state"]["y"])
        occ = _occupied_tiles(v)
        candidates: list[tuple[int, int]] = []
        for dx, dy in _ORTHOGONAL_DELTAS:
            nx, ny = px + dx, py + dy
            if not (0 <= nx < setup.grid_size and 0 <= ny < setup.grid_size):
                continue
            if (nx, ny) in occ:
                continue
            if stay_in_range_of is not None:
                anchor, rng = stay_in_range_of
                if not in_euclidean_vicinity((nx, ny), anchor, rng):
                    continue
            candidates.append((nx, ny))
        return candidates

    if (cur_ap - desired_ap) % 2 == 1:
        nbrs = _valid_neighbors(view)
        assert nbrs, f"No valid empty orthogonal neighbor around ({view['self_state']['x']}, {view['self_state']['y']})"
        resp = client.act(
            setup.game_id, player.token, "move", target_x=nbrs[0][0], target_y=nbrs[0][1]
        )
        assert resp.status_code == 200, resp.text
        view = _extract_view(resp.json())
        cur_ap = int(view["self_state"]["ap"])

    while cur_ap > desired_ap:
        orig_x = int(view["self_state"]["x"])
        orig_y = int(view["self_state"]["y"])
        nbrs = _valid_neighbors(view)
        assert nbrs, f"No valid empty orthogonal neighbor for oscillation at ({orig_x}, {orig_y})"
        step1 = client.act(
            setup.game_id, player.token, "move", target_x=nbrs[0][0], target_y=nbrs[0][1]
        )
        assert step1.status_code == 200, step1.text
        step2 = client.act(
            setup.game_id, player.token, "move", target_x=orig_x, target_y=orig_y
        )
        assert step2.status_code == 200, step2.text
        view = _extract_view(step2.json())
        cur_ap = int(view["self_state"]["ap"])

    assert int(view["self_state"]["ap"]) == desired_ap
    return view


def _eliminate_target(
    client: ApiClient,
    setup: ActiveGameSetup,
    attacker: PlayerCreds,
    victim: PlayerCreds,
    *,
    move_victim_to_attacker: bool = True,
) -> dict[str, Any]:
    """Bring *attacker* and *victim* into range and deliver 3 attacks to eliminate *victim*."""
    if move_victim_to_attacker:
        _move_into_vicinity(client, setup, victim, attacker)
    else:
        _move_into_vicinity(client, setup, attacker, victim)

    last_payload: dict[str, Any] = {}
    for _ in range(3):
        resp = client.act(
            setup.game_id,
            attacker.token,
            "attack",
            target_player_id=victim.player_id,
        )
        assert resp.status_code == 200, f"Attack failed ({resp.status_code}): {resp.text}"
        last_payload = resp.json()
    return last_payload


def _empty_neighbor(view: dict[str, Any], grid_size: int) -> tuple[int, int]:
    """Return an empty in-bounds orthogonal neighbor of the viewer's current tile."""
    px = int(view["self_state"]["x"])
    py = int(view["self_state"]["y"])
    occupied = _occupied_tiles(view)
    for dx, dy in _ORTHOGONAL_DELTAS:
        nx, ny = px + dx, py + dy
        if 0 <= nx < grid_size and 0 <= ny < grid_size and (nx, ny) not in occupied:
            return (nx, ny)
    raise AssertionError(f"No empty neighbor around ({px}, {py}) on {grid_size}x{grid_size}")


def _assert_single_line(text: str, *, field_name: str = "text") -> None:
    """Assert *text* is non-empty and free of newlines, CR, or Unicode line separators."""
    assert isinstance(text, str) and text.strip(), f"Expected non-empty {field_name}, got {text!r}"
    for ch in _LINE_BREAK_CHARS:
        assert ch not in text, f"{field_name} must be single-line, found {ch!r} in {text!r}"


# ---------------------------------------------------------------------------
# Local Collection-Safe Playwright UI Helpers (F16)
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
    """Select a country option in a ``<select>`` by code or matching option text."""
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
) -> tuple[str, str, str]:
    """Create a game through the Lobby Create Game form; return ``(game_id, host_id, host_token)``."""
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
    host_id = str(body["host_id"])
    host_token = str(body["host_token"])

    expect(host_page.locator("body")).to_contain_text(game_id)
    return game_id, host_id, host_token


def _join_game_via_ui(
    player_page: Page,
    *,
    game_id: str,
    player_name: str,
    country_code: str,
) -> tuple[str, str]:
    """Join an existing lobby via the Join Game form; return ``(player_id, player_token)``."""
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
    body = resp.json()
    return str(body["player_id"]), str(body["player_token"])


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
    """Locate the player's self-status panel displaying hearts, AP, and range."""
    return (
        page.locator("section, aside, div")
        .filter(has_text=re.compile(r"\bhearts?\b", re.I))
        .filter(has_text=re.compile(r"\b(ap|action\s*points?)\b", re.I))
        .first
    )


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


def _is_control_disabled(btn: Locator) -> bool:
    """Return True if *btn* is disabled via HTML ``disabled`` or ``aria-disabled='true'``."""
    return btn.is_disabled() or btn.get_attribute("aria-disabled") == "true"


def _assert_button_disabled(btn: Locator, expected: bool, *, timeout_ms: int = 5000) -> None:
    """Wait until *btn* disabled/aria-disabled state matches *expected*."""
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while True:
        if _is_control_disabled(btn) is expected:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"Expected button disabled={expected}, got disabled={btn.is_disabled()}, "
                f"aria-disabled={btn.get_attribute('aria-disabled')!r}"
            )
        time.sleep(0.05)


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
# F10: Elimination, AP Destruction & Killer Reveal (5 BVA & Error-Path tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f10_t2_hearts_2_to_1_survives_vs_1_to_0_eliminates(
    api_client: ApiClient,
) -> None:
    """[F10 | Tier 2 | BVA: Hearts survival (1) vs elimination (0)] (R2, AC3).

    After 2 attacks (hearts 3 -> 1), victim stays alive on their tile with
    jury_member_count=0; the 3rd attack (hearts 1 -> 0) eliminates them, vacates
    coordinates, and increments jury_member_count to 1.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=14)
    attacker = setup.host
    victim = setup.players[1]

    _move_into_vicinity(api_client, setup, attacker, victim)

    for expected_hearts in (2, 1):
        resp = api_client.act(
            setup.game_id, attacker.token, "attack", target_player_id=victim.player_id
        )
        assert resp.status_code == 200, resp.text
        v_view = _get_self_view(api_client, setup.game_id, victim)
        assert int(v_view["self_state"]["hearts"]) == expected_hearts
        assert _is_alive(v_view["self_state"])
        assert v_view["self_state"]["x"] is not None
        assert v_view["self_state"]["y"] is not None
        assert v_view["jury_member_count"] == 0
        assert v_view["status"] == "active"

    lethal = api_client.act(
        setup.game_id, attacker.token, "attack", target_player_id=victim.player_id
    )
    assert lethal.status_code == 200, lethal.text

    v_dead = _get_self_view(api_client, setup.game_id, victim)
    assert int(v_dead["self_state"]["hearts"]) == 0
    assert _is_eliminated(v_dead["self_state"])
    assert v_dead["self_state"]["x"] is None
    assert v_dead["self_state"]["y"] is None
    assert v_dead["jury_member_count"] == 1
    assert v_dead["status"] == "active"


@pytest.mark.tier2
def test_f10_t2_unspent_ap_5_destroyed_to_0_not_looted(
    api_client: ApiClient,
) -> None:
    """[F10 | Tier 2 | BVA: Victim AP stockpile 5 -> 0 destroyed, killer 4 -> 1] (R2, AC1, AC3).

    When a victim holding exactly 5 AP is eliminated by a killer holding 4 AP
    via 3 lethal hits, the killer ends at 1 AP (never 6) and victim AP is 0.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=18)
    killer = setup.host
    victim = setup.players[1]

    _drain_ap_to_exact(api_client, setup, victim, 5)
    victim_pos_view = _get_self_view(api_client, setup.game_id, victim)
    victim_pos = (
        int(victim_pos_view["self_state"]["x"]),
        int(victim_pos_view["self_state"]["y"]),
    )

    _move_into_vicinity(api_client, setup, killer, victim)
    _drain_ap_to_exact(
        api_client,
        setup,
        killer,
        4,
        stay_in_range_of=(victim_pos, 3),
    )

    for _ in range(3):
        resp = api_client.act(
            setup.game_id, killer.token, "attack", target_player_id=victim.player_id
        )
        assert resp.status_code == 200, resp.text

    killer_after = _get_self_view(api_client, setup.game_id, killer)
    victim_after = _get_self_view(api_client, setup.game_id, victim)
    assert int(killer_after["self_state"]["ap"]) == 1
    assert _is_eliminated(victim_after["self_state"])
    assert int(victim_after["self_state"]["ap"]) == 0


@pytest.mark.tier2
def test_f10_t2_vacated_tile_becomes_movable_onto(
    api_client: ApiClient,
) -> None:
    """[F10 | Tier 2 | BVA: Occupied tile rejection -> vacated tile acceptance] (R2, AC3).

    Moving onto an occupied adjacent tile is rejected with ``INVALID_MOVE``,
    and immediately succeeds once the occupant is eliminated and the tile vacated.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=16)
    attacker = setup.host
    victim = setup.players[1]

    _move_adjacent_to(api_client, setup, attacker, victim)
    victim_view = _get_self_view(api_client, setup.game_id, victim)
    vx, vy = int(victim_view["self_state"]["x"]), int(victim_view["self_state"]["y"])
    ap_before = int(_get_self_view(api_client, setup.game_id, attacker)["self_state"]["ap"])

    blocked = api_client.act(
        setup.game_id, attacker.token, "move", target_x=vx, target_y=vy
    )
    assert blocked.status_code in {400, 409}, blocked.text
    assert _extract_error_code(blocked.json()) == "INVALID_MOVE"
    assert int(_get_self_view(api_client, setup.game_id, attacker)["self_state"]["ap"]) == ap_before

    for _ in range(3):
        atk = api_client.act(
            setup.game_id, attacker.token, "attack", target_player_id=victim.player_id
        )
        assert atk.status_code == 200, atk.text

    reoccupy = api_client.act(
        setup.game_id, attacker.token, "move", target_x=vx, target_y=vy
    )
    assert reoccupy.status_code == 200, reoccupy.text
    moved_view = _extract_view(reoccupy.json())
    assert (moved_view["self_state"]["x"], moved_view["self_state"]["y"]) == (vx, vy)


@pytest.mark.tier2
def test_f10_t2_final_blow_killer_revealed_in_public_and_victim_view(
    api_client: ApiClient,
) -> None:
    """[F10 | Tier 2 | BVA: Final-blow killer attribution vs earlier non-lethal hits] (R2, AC1).

    When P1 deals 2 non-lethal hits and P3 strikes the lethal 3rd hit, only P3
    is disclosed as ``killed_by_id`` across public roster, eliminations, and victim view.
    """
    setup = setup_active_game(api_client, player_count=4, starting_points=16)
    p1 = setup.host
    observer = setup.players[1]
    p3 = setup.players[2]
    victim = setup.players[3]

    _move_into_vicinity(api_client, setup, p1, victim)
    _move_into_vicinity(api_client, setup, p3, victim)

    for _ in range(2):
        hit = api_client.act(
            setup.game_id, p1.token, "attack", target_player_id=victim.player_id
        )
        assert hit.status_code == 200, hit.text

    lethal = api_client.act(
        setup.game_id, p3.token, "attack", target_player_id=victim.player_id
    )
    assert lethal.status_code == 200, lethal.text

    obs_view = _get_self_view(api_client, setup.game_id, observer)
    victim_pub = _find_player(_extract_players(obs_view), victim.player_id)
    assert _is_eliminated(victim_pub)
    assert victim_pub.get("killed_by_id") == p3.player_id
    assert victim_pub.get("killed_by_name") == p3.name

    elims = obs_view.get("eliminations", [])
    assert len(elims) == 1
    assert elims[0]["victim_id"] == victim.player_id
    assert elims[0]["killer_id"] == p3.player_id
    assert elims[0]["killer_name"] == p3.name

    v_view = _get_self_view(api_client, setup.game_id, victim)
    assert v_view["self_state"].get("killed_by_id") == p3.player_id
    assert v_view["self_state"].get("killed_by_name") == p3.name
    notices = v_view.get("private_notices", [])
    dmg = [n for n in notices if n.get("kind") == "damage_received"]
    elim = [n for n in notices if n.get("kind") == "eliminated"]
    assert len(dmg) == 2 and all(n.get("from_player_id") is None for n in dmg)
    assert len(elim) == 1 and elim[0].get("from_player_id") == p3.player_id


@pytest.mark.tier2
def test_f10_t2_dead_player_blocked_from_all_4_actions_and_2_to_1_ends_game(
    api_client: ApiClient,
) -> None:
    """[F10 | Tier 2 | Error-Path & BVA: Dead actor lockout + 2->1 finish] (R2, AC3).

    An eliminated player is rejected with ``ACTOR_DEAD`` on all 4 actions;
    reducing alive count from 2 to 1 finishes the game and blocks further actions.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=16)
    p1 = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]

    _eliminate_target(api_client, setup, p1, p2)

    p1_view = _get_self_view(api_client, setup.game_id, p1)
    free_tile = _empty_neighbor(p1_view, setup.grid_size)
    dead_attempts = [
        api_client.act(
            setup.game_id, p2.token, "move", target_x=free_tile[0], target_y=free_tile[1]
        ),
        api_client.act(setup.game_id, p2.token, "attack", target_player_id=p1.player_id),
        api_client.act(setup.game_id, p2.token, "give_ap", target_player_id=p1.player_id),
        api_client.act(setup.game_id, p2.token, "extend_range"),
    ]
    for resp in dead_attempts:
        assert resp.status_code in {400, 409}, resp.text
        assert _extract_error_code(resp.json()) == "ACTOR_DEAD"

    lethal = _eliminate_target(api_client, setup, p1, p3)
    final_view = _extract_view(lethal)
    assert final_view["status"] == "finished"
    assert final_view["winner_id"] == p1.player_id

    for resp in (
        api_client.act(setup.game_id, p1.token, "extend_range"),
        api_client.act(
            setup.game_id, p1.token, "move", target_x=free_tile[0], target_y=free_tile[1]
        ),
    ):
        assert resp.status_code in {400, 409}, resp.text
        assert _extract_error_code(resp.json()) == "GAME_NOT_ACTIVE"


# ---------------------------------------------------------------------------
# F11: Dead-Player Jury Voting (`3 votes = +1 AP`) (6 BVA & Error-Path tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f11_t2_alive_and_pending_players_blocked_from_jury_vote(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 2 | Error-Path: Non-eliminated juror rejection] (R2, AC3).

    Living players (Host and P2) and unapproved (pending/rejected) players are
    rejected when calling ``POST /jury-vote``.
    """
    countries = api_client.countries().json()["countries"]
    c_codes = [c["code"] for c in countries[:4]]

    create_resp = api_client.create_game(
        host_name="JuryHost",
        host_country=c_codes[0],
        max_players=4,
        starting_points=2,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_id = created["host_id"]
    host_token = created["host_token"]

    p2_j = api_client.join_game(game_id, "AliveP2", c_codes[1]).json()
    pending_j = api_client.join_game(game_id, "PendingP3", c_codes[2]).json()
    rejected_j = api_client.join_game(game_id, "RejectedP4", c_codes[3]).json()

    assert api_client.decide_player(game_id, host_token, p2_j["player_id"], True).status_code == 200
    assert (
        api_client.decide_player(game_id, host_token, rejected_j["player_id"], False).status_code
        == 200
    )
    assert api_client.start_game(game_id, host_token).status_code == 200

    host_vote = api_client.jury_vote(game_id, host_token, p2_j["player_id"])
    assert host_vote.status_code in {400, 403, 409}, host_vote.text
    assert _extract_error_code(host_vote.json()) == "JUROR_NOT_ELIMINATED"

    p2_vote = api_client.jury_vote(game_id, p2_j["player_token"], host_id)
    assert p2_vote.status_code in {400, 403, 409}, p2_vote.text
    assert _extract_error_code(p2_vote.json()) == "JUROR_NOT_ELIMINATED"

    for unapproved_tok in (pending_j["player_token"], rejected_j["player_token"]):
        resp = api_client.jury_vote(game_id, unapproved_tok, host_id)
        assert resp.status_code in {400, 403, 409}, resp.text
        assert _extract_error_code(resp.json()) == "PLAYER_NOT_APPROVED"


@pytest.mark.tier2
def test_f11_t2_jury_threshold_2_votes_zero_bonus_vs_3_votes_plus_1_ap(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 2 | BVA: Jury threshold 2 (below) vs 3 (exact met)] (R2, AC1, AC3).

    In Cycle 1 with 2 votes, candidate earns +1 AP base only (0 bonus); in
    Cycle 2 with 3 votes, candidate earns +2 AP (+1 base + +1 jury bonus).
    """
    setup = setup_active_game(api_client, player_count=5, starting_points=16)
    host = setup.host
    cand = setup.players[1]
    j1, j2, j3 = setup.players[2], setup.players[3], setup.players[4]

    for juror in (j1, j2, j3):
        _eliminate_target(api_client, setup, host, juror)

    # Cycle 1: 2 votes + 1 abstain -> 0 bonus
    assert api_client.jury_vote(setup.game_id, j1.token, cand.player_id).status_code == 200
    assert api_client.jury_vote(setup.game_id, j2.token, cand.player_id).status_code == 200
    assert api_client.jury_vote(setup.game_id, j3.token, None).status_code == 200

    ap_c1_before = int(_get_self_view(api_client, setup.game_id, cand)["self_state"]["ap"])
    assert api_client.advance_session(setup.game_id, host_token=host.token).status_code == 200
    c1_after = _get_self_view(api_client, setup.game_id, cand)
    assert int(c1_after["self_state"]["ap"]) == ap_c1_before + 1
    assert not any(n.get("kind") == "jury_bonus" for n in c1_after.get("private_notices", []))

    # Cycle 2: 3 votes -> +1 bonus (+2 total)
    for juror in (j1, j2, j3):
        assert api_client.jury_vote(setup.game_id, juror.token, cand.player_id).status_code == 200

    assert api_client.advance_session(setup.game_id, host_token=host.token).status_code == 200
    c2_after = _get_self_view(api_client, setup.game_id, cand)
    assert int(c2_after["self_state"]["ap"]) == ap_c1_before + 3
    assert any(n.get("kind") == "jury_bonus" for n in c2_after.get("private_notices", []))


@pytest.mark.tier2
def test_f11_t2_jury_4_votes_capped_at_plus_1_ap_bonus(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 2 | BVA: 4 votes (>=3) capped at binary +1 AP bonus] (R2, AC1, AC3).

    Receiving 4 Jury votes in one cycle awards +1 AP bonus (+2 AP total with
    session drop), never stacking linearly to +2 bonus.
    """
    setup = setup_active_game(api_client, player_count=6, starting_points=18)
    host = setup.host
    cand = setup.players[1]
    jurors = setup.players[2:]  # 4 jurors

    for idx, juror in enumerate(jurors):
        killer = host if idx < 2 else cand
        _eliminate_target(api_client, setup, killer, juror)

    for juror in jurors:
        assert api_client.jury_vote(setup.game_id, juror.token, cand.player_id).status_code == 200

    cand_before = int(_get_self_view(api_client, setup.game_id, cand)["self_state"]["ap"])
    host_before = int(_get_self_view(api_client, setup.game_id, host)["self_state"]["ap"])

    assert api_client.advance_session(setup.game_id, host_token=host.token).status_code == 200

    cand_after = int(_get_self_view(api_client, setup.game_id, cand)["self_state"]["ap"])
    host_after = int(_get_self_view(api_client, setup.game_id, host)["self_state"]["ap"])
    assert cand_after == cand_before + 2
    assert host_after == host_before + 1


@pytest.mark.tier2
def test_f11_t2_jury_vote_dead_candidate_self_or_unknown_rejected(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 2 | Error-Path: Dead, self, pending, or unknown Jury candidate] (R2, AC3).

    Voting for another eliminated player, self (eliminated), an unapproved pending
    player, or an unknown candidate ID is rejected cleanly.
    """
    countries = api_client.countries().json()["countries"]
    c_codes = [c["code"] for c in countries[:5]]
    create_resp = api_client.create_game(
        host_name="HostJ", host_country=c_codes[0], max_players=5, starting_points=16
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    game_id = created["game_id"]
    host = PlayerCreds(
        created["host_id"], created["host_token"], "HostJ", c_codes[0], True
    )
    players = [host]
    for idx in range(1, 4):
        jr = api_client.join_game(game_id, f"P{idx + 1}", c_codes[idx]).json()
        assert (
            api_client.decide_player(game_id, host.token, jr["player_id"], True).status_code == 200
        )
        players.append(
            PlayerCreds(jr["player_id"], jr["player_token"], f"P{idx + 1}", c_codes[idx], False)
        )
    pending_j = api_client.join_game(game_id, "PendingP5", c_codes[4]).json()
    assert api_client.start_game(game_id, host.token).status_code == 200

    pub = api_client.get_game(game_id).json()
    setup = ActiveGameSetup(
        game_id=game_id,
        invite_code=created.get("invite_code", game_id),
        grid_size=int(pub["grid_size"]),
        host=host,
        players=players,
    )
    j1, j2 = players[2], players[3]
    _eliminate_target(api_client, setup, host, j1)
    _eliminate_target(api_client, setup, host, j2)

    dead_vote = api_client.jury_vote(game_id, j1.token, j2.player_id)
    assert dead_vote.status_code in {400, 409}, dead_vote.text
    assert _extract_error_code(dead_vote.json()) == "TARGET_DEAD"

    self_vote = api_client.jury_vote(game_id, j1.token, j1.player_id)
    assert self_vote.status_code in {400, 409}, self_vote.text
    assert _extract_error_code(self_vote.json()) == "TARGET_DEAD"

    unknown_vote = api_client.jury_vote(game_id, j1.token, "nonexistent-candidate-id")
    assert unknown_vote.status_code in {400, 404, 409}, unknown_vote.text
    assert _extract_error_code(unknown_vote.json()) in {
        "INVALID_JURY_CANDIDATE",
        "UNKNOWN_TARGET",
    }

    pending_vote = api_client.jury_vote(game_id, j1.token, pending_j["player_id"])
    assert pending_vote.status_code in {400, 409}, pending_vote.text
    assert _extract_error_code(pending_vote.json()) in {
        "INVALID_JURY_CANDIDATE",
        "UNKNOWN_TARGET",
    }


@pytest.mark.tier2
def test_f11_t2_jury_change_and_retract_vote_before_tick(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 2 | BVA: Dropping below 3 votes via switch & abstain] (R2, AC3).

    Starting with 3 votes for A, switching 1 juror to B and retracting 1 juror
    to ``None`` drops A from 3 to 1 vote before tick, awarding 0 Jury bonus.
    """
    setup = setup_active_game(api_client, player_count=5, starting_points=16)
    a = setup.host
    b = setup.players[1]
    j1, j2, j3 = setup.players[2], setup.players[3], setup.players[4]

    for juror in (j1, j2, j3):
        _eliminate_target(api_client, setup, a, juror)
        assert api_client.jury_vote(setup.game_id, juror.token, a.player_id).status_code == 200

    assert api_client.jury_vote(setup.game_id, j1.token, b.player_id).status_code == 200
    assert api_client.jury_vote(setup.game_id, j2.token, None).status_code == 200

    a_before = int(_get_self_view(api_client, setup.game_id, a)["self_state"]["ap"])
    b_before = int(_get_self_view(api_client, setup.game_id, b)["self_state"]["ap"])

    assert api_client.advance_session(setup.game_id, host_token=a.token).status_code == 200

    a_after = _get_self_view(api_client, setup.game_id, a)
    b_after = _get_self_view(api_client, setup.game_id, b)
    assert int(a_after["self_state"]["ap"]) == a_before + 1
    assert int(b_after["self_state"]["ap"]) == b_before + 1
    assert not any(n.get("kind") == "jury_bonus" for n in a_after.get("private_notices", []))
    assert not any(n.get("kind") == "jury_bonus" for n in b_after.get("private_notices", []))


@pytest.mark.tier2
def test_f11_t2_jury_votes_reset_after_tick_no_double_bonus(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 2 | BVA: Ballot reset across consecutive session ticks] (R2, AC3).

    After Tick 1 grants +1 Jury bonus for 3 votes, ballots reset to ``None``
    and Tick 2 without new votes grants only +1 base AP.
    """
    setup = setup_active_game(api_client, player_count=5, starting_points=16)
    host = setup.host
    cand = setup.players[1]
    jurors = setup.players[2:]

    for juror in jurors:
        _eliminate_target(api_client, setup, host, juror)
        assert api_client.jury_vote(setup.game_id, juror.token, cand.player_id).status_code == 200

    cand_before = int(_get_self_view(api_client, setup.game_id, cand)["self_state"]["ap"])

    assert api_client.advance_session(setup.game_id, host_token=host.token).status_code == 200
    after_t1 = _get_self_view(api_client, setup.game_id, cand)
    assert int(after_t1["self_state"]["ap"]) == cand_before + 2
    for juror in jurors:
        assert _get_self_view(api_client, setup.game_id, juror)["self_state"]["jury_vote_target_id"] is None

    assert api_client.advance_session(setup.game_id, host_token=host.token).status_code == 200
    after_t2 = _get_self_view(api_client, setup.game_id, cand)
    assert int(after_t2["self_state"]["ap"]) == cand_before + 3


# ---------------------------------------------------------------------------
# F12: 24h Session Scheduler & Zero-Point Rule (5 BVA & Error-Path tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f12_t2_starting_points_0_keeps_players_active_on_board(
    api_client: ApiClient,
) -> None:
    """[F12 | Tier 2 | BVA: Lower boundary starting_points=0 keeps players active] (R3, AC4).

    Starting a game with ``starting_points=0`` spawns all approved players alive
    on the grid with 0 AP, 3 hearts, range 3, and active game status.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=0)
    for player in setup.players:
        view = _get_self_view(api_client, setup.game_id, player)
        state = view["self_state"]
        assert view["status"] == "active"
        assert _is_alive(state)
        assert int(state["ap"]) == 0
        assert int(state["hearts"]) == 3
        assert int(state["range"]) == 3
        assert 0 <= int(state["x"]) < setup.grid_size
        assert 0 <= int(state["y"]) < setup.grid_size
    assert _get_self_view(api_client, setup.game_id, setup.host)["jury_member_count"] == 0


@pytest.mark.tier2
def test_f12_t2_zero_ap_player_blocked_from_actions_yet_targetable_and_alive(
    api_client: ApiClient,
) -> None:
    """[F12 | Tier 2 | BVA & Error-Path: 0 AP lockout, targetability & recovery] (R3, AC4).

    A 0 AP player fails all 4 actions with ``INSUFFICIENT_AP``, remains alive
    and attackable by opponents, and recovers actionability immediately upon
    receiving a 1 AP gift.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=12)
    a = setup.host
    b = setup.players[1]

    a_zero = _drain_ap_to_exact(api_client, setup, a, 0)
    _move_into_vicinity(api_client, setup, b, a)
    a_zero = _get_self_view(api_client, setup.game_id, a)
    neighbor = _empty_neighbor(a_zero, setup.grid_size)

    for resp in (
        api_client.act(
            setup.game_id, a.token, "move", target_x=neighbor[0], target_y=neighbor[1]
        ),
        api_client.act(setup.game_id, a.token, "attack", target_player_id=b.player_id),
        api_client.act(setup.game_id, a.token, "give_ap", target_player_id=b.player_id),
        api_client.act(setup.game_id, a.token, "extend_range"),
    ):
        assert resp.status_code in {400, 409}, resp.text
        assert _extract_error_code(resp.json()) == "INSUFFICIENT_AP"

    atk_resp = api_client.act(setup.game_id, b.token, "attack", target_player_id=a.player_id)
    assert atk_resp.status_code == 200, atk_resp.text
    a_hit = _get_self_view(api_client, setup.game_id, a)
    assert int(a_hit["self_state"]["hearts"]) == 2
    assert _is_alive(a_hit["self_state"])

    gift_resp = api_client.act(setup.game_id, b.token, "give_ap", target_player_id=a.player_id)
    assert gift_resp.status_code == 200, gift_resp.text
    assert int(_get_self_view(api_client, setup.game_id, a)["self_state"]["ap"]) == 1

    move_resp = api_client.act(
        setup.game_id, a.token, "move", target_x=neighbor[0], target_y=neighbor[1]
    )
    assert move_resp.status_code == 200, move_resp.text
    assert int(_extract_view(move_resp.json())["self_state"]["ap"]) == 0


@pytest.mark.tier2
def test_f12_t2_test_clock_disabled_locks_out_advance_session(
    tmp_path: Path,
) -> None:
    """[F12 | Tier 2 | Error-Path: Production test-clock lockout] (R3, AC4).

    With ``WORLDPEACE_ENABLE_TEST_CLOCK=0``, calling
    ``POST /api/games/{id}/_test/advance-session`` returns 403 or 404 with zero AP change.
    """
    server = start_live_server(
        tmp_path / "clock_disabled",
        extra_env={"WORLDPEACE_ENABLE_TEST_CLOCK": "0"},
    )
    try:
        with ApiClient(server.base_url) as client:
            setup = setup_active_game(client, player_count=2, starting_points=1)
            rejected = client.advance_session(setup.game_id, host_token=setup.host.token)
            assert rejected.status_code in {403, 404}, rejected.text

            for player in setup.players:
                view = _get_self_view(client, setup.game_id, player)
                assert int(view["self_state"]["ap"]) == 1
                assert view["session_number"] == 0
    finally:
        server.stop()


@pytest.mark.tier2
def test_f12_t2_session_tick_grants_plus_1_to_alive_and_0_to_dead(
    api_client: ApiClient,
) -> None:
    """[F12 | Tier 2 | BVA: Heterogeneous AP 0/2/dead across session tick] (R3, AC4).

    On a 24h session tick, a 2 AP living player becomes 3 AP, a 0 AP living
    player becomes 1 AP, and an eliminated player stays at 0 AP.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=14)
    p1 = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]

    _eliminate_target(api_client, setup, p1, p3)
    _drain_ap_to_exact(api_client, setup, p2, 0)
    _drain_ap_to_exact(api_client, setup, p1, 2)

    tick_resp = api_client.advance_session(setup.game_id, host_token=p1.token)
    assert tick_resp.status_code == 200, tick_resp.text

    assert int(_get_self_view(api_client, setup.game_id, p1)["self_state"]["ap"]) == 3
    assert int(_get_self_view(api_client, setup.game_id, p2)["self_state"]["ap"]) == 1
    p3_after = _get_self_view(api_client, setup.game_id, p3)
    assert int(p3_after["self_state"]["ap"]) == 0
    assert _is_eliminated(p3_after["self_state"])


@pytest.mark.tier2
def test_f12_t2_session_tick_on_lobby_or_finished_game_rejected_or_noop(
    api_client: ApiClient,
) -> None:
    """[F12 | Tier 2 | Error-Path & BVA: Session tick outside active state] (R3, AC4).

    Calling ``advance_session`` while a game is in ``lobby`` or ``finished``
    either returns 400/409 or ``tick_applied=False`` with zero AP/session mutation.
    """
    # (a) Lobby game
    countries = api_client.countries().json()["countries"]
    c1, c2 = countries[0]["code"], countries[1]["code"]
    create_resp = api_client.create_game("LobbyHost", c1, max_players=2, starting_points=2)
    assert create_resp.status_code == 201
    created = create_resp.json()
    lobby_gid = created["game_id"]
    lobby_host_tok = created["host_token"]
    p2_j = api_client.join_game(lobby_gid, "LobbyP2", c2).json()
    assert api_client.decide_player(lobby_gid, lobby_host_tok, p2_j["player_id"], True).status_code == 200

    lobby_tick = api_client.advance_session(lobby_gid, host_token=lobby_host_tok)
    if lobby_tick.status_code == 200:
        assert lobby_tick.json().get("tick_applied") is False
    else:
        assert lobby_tick.status_code in {400, 409}, lobby_tick.text

    lobby_state = api_client.get_game(lobby_gid, token=lobby_host_tok).json()
    assert lobby_state["status"] == "lobby"
    assert _extract_view(lobby_state).get("session_number", 0) == 0

    # (b) Finished game
    setup = setup_active_game(api_client, player_count=2, starting_points=12)
    _eliminate_target(api_client, setup, setup.host, setup.players[1])
    pre_fin = _get_self_view(api_client, setup.game_id, setup.host)
    assert pre_fin["status"] == "finished"
    pre_ap = int(pre_fin["self_state"]["ap"])
    pre_session = int(pre_fin["session_number"])

    fin_tick = api_client.advance_session(setup.game_id, host_token=setup.host.token)
    if fin_tick.status_code == 200:
        assert fin_tick.json().get("tick_applied") is False
    else:
        assert fin_tick.status_code in {400, 409}, fin_tick.text

    post_fin = _get_self_view(api_client, setup.game_id, setup.host)
    assert int(post_fin["self_state"]["ap"]) == pre_ap
    assert int(post_fin["session_number"]) == pre_session


# ---------------------------------------------------------------------------
# F13: Fog of War State Projection (5 BVA & Error-Path tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f13_t2_opponent_stats_redacted_across_rest_and_ws(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F13 | Tier 2 | Boundary: Redaction across REST and WebSocket views] (R1, R2, AC6).

    With heterogeneous AP, hearts, and range values, ``assert_fog_of_war_redacted``
    passes across every REST ``GET``/``POST`` and WebSocket ``state_sync`` payload.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=12)
    p1, p2, p3 = setup.host, setup.players[1], setup.players[2]
    all_ids = [p.player_id for p in setup.players]

    _move_into_vicinity(api_client, setup, p2, p3)
    ext_resp = api_client.act(setup.game_id, p2.token, "extend_range")
    assert ext_resp.status_code == 200
    assert_fog_of_war_redacted(ext_resp.json(), viewer_id=p2.player_id, known_opponent_ids=all_ids)

    atk_resp = api_client.act(setup.game_id, p2.token, "attack", target_player_id=p3.player_id)
    assert atk_resp.status_code == 200
    assert_fog_of_war_redacted(atk_resp.json(), viewer_id=p2.player_id, known_opponent_ids=all_ids)

    for viewer in setup.players:
        g_resp = api_client.get_game(setup.game_id, token=viewer.token)
        assert g_resp.status_code == 200
        assert_fog_of_war_redacted(g_resp.json(), viewer_id=viewer.player_id, known_opponent_ids=all_ids)

    async def _check_ws() -> None:
        sessions = [WsSession(live_server.ws_base_url, setup.game_id, p.token) for p in setup.players]
        try:
            await asyncio.gather(*(s.__aenter__() for s in sessions))
            init_frames = await asyncio.gather(
                *(s.recv_until(lambda m: m.get("type") == "state_sync") for s in sessions)
            )
            for p, frame in zip(setup.players, init_frames):
                assert_fog_of_war_redacted(frame, viewer_id=p.player_id, known_opponent_ids=all_ids)

            await sessions[0].send_action("extend_range")
            syncs = await asyncio.gather(
                *(
                    s.recv_until(
                        lambda m, prev=int(init_frames[0]["state_seq"]): (
                            m.get("type") == "state_sync" and int(m.get("state_seq", 0)) > prev
                        )
                    )
                    for s in sessions
                )
            )
            for p, frame in zip(setup.players, syncs):
                assert_fog_of_war_redacted(frame, viewer_id=p.player_id, known_opponent_ids=all_ids)
        finally:
            await asyncio.gather(*(s.close() for s in sessions), return_exceptions=True)

    asyncio.run(_check_ws())


@pytest.mark.tier2
def test_f13_t2_non_lethal_attack_hides_attacker_from_victim_and_third_party(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F13 | Tier 2 | Boundary: Non-lethal attacker anonymity over REST & WS] (R1, R2, AC1).

    On a non-lethal attack, both victim and third-party REST and WS views hide
    the attacker's identity and expose ``from_player_id=None`` on the damage notice.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=12)
    p1, p2, p3 = setup.host, setup.players[1], setup.players[2]
    all_ids = [p.player_id for p in setup.players]

    _move_into_vicinity(api_client, setup, p1, p2)

    async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
        async with (
            WsSession(live_server.ws_base_url, setup.game_id, p2.token) as s2,
            WsSession(live_server.ws_base_url, setup.game_id, p3.token) as s3,
        ):
            init2 = await s2.recv_until(lambda m: m.get("type") == "state_sync")
            await s3.recv_until(lambda m: m.get("type") == "state_sync")
            base_seq = int(init2["state_seq"])

            atk = await asyncio.to_thread(
                api_client.act, setup.game_id, p1.token, "attack", target_player_id=p2.player_id
            )
            assert atk.status_code == 200, atk.text
            assert_fog_of_war_redacted(atk.json(), viewer_id=p1.player_id, known_opponent_ids=all_ids)

            ws2 = await s2.recv_until(
                lambda m: m.get("type") == "state_sync" and int(m.get("state_seq", 0)) > base_seq
            )
            ws3 = await s3.recv_until(
                lambda m: m.get("type") == "state_sync" and int(m.get("state_seq", 0)) > base_seq
            )
            return ws2, ws3

    ws2_frame, ws3_frame = asyncio.run(_run())
    assert_fog_of_war_redacted(ws2_frame, viewer_id=p2.player_id, known_opponent_ids=all_ids)
    assert_fog_of_war_redacted(ws3_frame, viewer_id=p3.player_id, known_opponent_ids=all_ids)

    p2_rest = _get_self_view(api_client, setup.game_id, p2)
    p3_rest = _get_self_view(api_client, setup.game_id, p3)
    assert int(p2_rest["self_state"]["hearts"]) == 2
    dmg_notices = [n for n in p2_rest.get("private_notices", []) if n.get("kind") == "damage_received"]
    assert len(dmg_notices) == 1
    assert dmg_notices[0].get("from_player_id") is None
    assert p1.player_id not in str(dmg_notices[0])
    assert p1.name not in str(dmg_notices[0])
    assert p3_rest.get("private_notices", []) == []


@pytest.mark.tier2
def test_f13_t2_private_give_ap_hidden_from_third_party_observers(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F13 | Tier 2 | Boundary: Give AP secrecy from 3rd-party observers] (R1, R2).

    A ``give_ap`` transfer between P1 and P2 produces zero notices or AP leaks
    in P3's REST and WebSocket views.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=12)
    p1, p2, p3 = setup.host, setup.players[1], setup.players[2]
    all_ids = [p.player_id for p in setup.players]

    _move_into_vicinity(api_client, setup, p1, p2)

    async def _run() -> dict[str, Any]:
        async with WsSession(live_server.ws_base_url, setup.game_id, p3.token) as s3:
            init3 = await s3.recv_until(lambda m: m.get("type") == "state_sync")
            base_seq = int(init3["state_seq"])
            gift = await asyncio.to_thread(
                api_client.act, setup.game_id, p1.token, "give_ap", target_player_id=p2.player_id
            )
            assert gift.status_code == 200, gift.text
            return await s3.recv_until(
                lambda m: m.get("type") == "state_sync" and int(m.get("state_seq", 0)) > base_seq
            )

    ws3_frame = asyncio.run(_run())
    assert_fog_of_war_redacted(ws3_frame, viewer_id=p3.player_id, known_opponent_ids=all_ids)
    assert _extract_view(ws3_frame).get("private_notices", []) == []

    p3_rest = api_client.get_game(setup.game_id, token=p3.token).json()
    assert_fog_of_war_redacted(p3_rest, viewer_id=p3.player_id, known_opponent_ids=all_ids)
    assert _extract_view(p3_rest).get("private_notices", []) == []


@pytest.mark.tier2
def test_f13_t2_host_player_view_obeys_identical_fow_redaction(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F13 | Tier 2 | Boundary: Host equality under Fog of War] (R1, AC6).

    When P2 extends range, gifts AP to P3, and attacks P3 non-lethally, the Host's
    REST and WebSocket views obey full Fog-of-War redaction with no extra visibility.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=14)
    host, p2, p3 = setup.host, setup.players[1], setup.players[2]
    all_ids = [p.player_id for p in setup.players]

    _move_into_vicinity(api_client, setup, p2, p3)
    assert api_client.act(setup.game_id, p2.token, "extend_range").status_code == 200
    assert (
        api_client.act(setup.game_id, p2.token, "give_ap", target_player_id=p3.player_id).status_code
        == 200
    )
    assert (
        api_client.act(setup.game_id, p2.token, "attack", target_player_id=p3.player_id).status_code
        == 200
    )

    host_rest = api_client.get_game(setup.game_id, token=host.token).json()
    assert_fog_of_war_redacted(host_rest, viewer_id=host.player_id, known_opponent_ids=all_ids)
    host_view = _extract_view(host_rest)
    assert host_view.get("private_notices", []) == []
    assert host_view.get("pending_requests", []) == []

    async def _host_ws() -> dict[str, Any]:
        async with WsSession(live_server.ws_base_url, setup.game_id, host.token) as sh:
            return await sh.recv_until(lambda m: m.get("type") == "state_sync")

    host_ws = asyncio.run(_host_ws())
    assert_fog_of_war_redacted(host_ws, viewer_id=host.player_id, known_opponent_ids=all_ids)


@pytest.mark.tier2
def test_f13_t2_unauthenticated_and_lobby_get_game_no_self_view_or_token_leak(
    api_client: ApiClient,
) -> None:
    """[F13 | Tier 2 | Boundary: Anonymous observer in lobby and active game] (R1, AC6).

    Unauthenticated ``GET /api/games/{id}`` omits ``self_view``, ``pending_requests``,
    credentials, emails, and private stats in both ``lobby`` and ``active`` states.
    """
    countries = api_client.countries().json()["countries"]
    c_codes = [c["code"] for c in countries[:3]]
    create_resp = api_client.create_game(
        host_name="AnonTestHost",
        host_country=c_codes[0],
        host_email="secret-host@worldpeace.test",
        max_players=3,
        starting_points=3,
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    gid = created["game_id"]
    host_id = created["host_id"]
    host_tok = created["host_token"]

    p2 = api_client.join_game(gid, "ApprovedP2", c_codes[1], email="p2@worldpeace.test").json()
    p3 = api_client.join_game(gid, "PendingP3", c_codes[2], email="p3@worldpeace.test").json()
    assert api_client.decide_player(gid, host_tok, p2["player_id"], True).status_code == 200
    all_ids = [host_id, p2["player_id"], p3["player_id"]]

    anon_lobby = api_client.get_game(gid, token=None)
    assert anon_lobby.status_code == 200
    lobby_body = anon_lobby.json()
    assert_fog_of_war_redacted(lobby_body, viewer_id="__anon__", known_opponent_ids=all_ids)
    assert lobby_body.get("self_view") is None
    assert "pending_requests" not in lobby_body

    assert api_client.start_game(gid, host_tok).status_code == 200
    anon_active = api_client.get_game(gid, token=None)
    assert anon_active.status_code == 200
    active_body = anon_active.json()
    assert_fog_of_war_redacted(active_body, viewer_id="__anon__", known_opponent_ids=all_ids)
    assert active_body.get("self_view") is None
    assert "pending_requests" not in active_body


# ---------------------------------------------------------------------------
# F14: Optional One-Line Session Email Bot (5 BVA & Error-Path tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f14_t2_outbox_email_summary_strictly_single_line(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F14 | Tier 2 | BVA: Strict single-line outbox subject and body] (R1, AC5).

    Every outbox JSONL notification emitted on session ticks has non-empty
    ``subject`` and ``body`` free of ``\\n``, ``\\r``, ``\\x85``, ``\\u2028``, ``\\u2029``.
    """
    setup = setup_active_game(
        api_client,
        player_count=2,
        starting_points=2,
        host_email="host-line@worldpeace.test",
        player_emails=["p2-line@worldpeace.test"],
    )
    assert api_client.advance_session(setup.game_id, host_token=setup.host.token).status_code == 200
    assert api_client.advance_session(setup.game_id, host_token=setup.host.token).status_code == 200

    records = live_server.read_outbox()
    assert len(records) == 4
    for rec in records:
        _assert_single_line(rec["subject"], field_name="subject")
        _assert_single_line(rec["body"], field_name="body")


@pytest.mark.tier2
def test_f14_t2_players_without_email_skipped_cleanly(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F14 | Tier 2 | Boundary: Missing email omitted without failing AP grant] (R1, AC5).

    When P2 has ``email=None`` and Host/P3 have valid emails, ``advance_session``
    emits exactly 2 emails while P2 still receives +1 AP.
    """
    setup = setup_active_game(
        api_client,
        player_count=3,
        starting_points=2,
        host_email="host-opt@worldpeace.test",
        player_emails=[None, "p3-opt@worldpeace.test"],
    )
    p2 = setup.players[1]

    assert api_client.advance_session(setup.game_id, host_token=setup.host.token).status_code == 200
    records = live_server.read_outbox()
    assert len(records) == 2
    assert {r["to"] for r in records} == {"host-opt@worldpeace.test", "p3-opt@worldpeace.test"}
    assert int(_get_self_view(api_client, setup.game_id, p2)["self_state"]["ap"]) == 3


@pytest.mark.tier2
def test_f14_t2_dead_players_never_trigger_session_email(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F14 | Tier 2 | Boundary: Eliminated emailed player excluded] (R1, AC5).

    Eliminated players acquire 0 AP on session ticks and never receive session emails.
    """
    setup = setup_active_game(
        api_client,
        player_count=3,
        starting_points=14,
        host_email="host-alive@worldpeace.test",
        player_emails=["dead-p2@worldpeace.test", "alive-p3@worldpeace.test"],
    )
    p2 = setup.players[1]
    _eliminate_target(api_client, setup, setup.host, p2)

    assert api_client.advance_session(setup.game_id, host_token=setup.host.token).status_code == 200
    records = live_server.read_outbox()
    assert len(records) == 2
    assert {r["to"] for r in records} == {"host-alive@worldpeace.test", "alive-p3@worldpeace.test"}


@pytest.mark.tier2
def test_f14_t2_lobby_and_gameplay_actions_never_trigger_emails(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F14 | Tier 2 | Boundary: Zero emails outside 24h session-start tick] (R1, AC5).

    Lobby setup, start, move, extend_range, give_ap, non-lethal/lethal attack,
    and jury_vote must emit zero emails until ``advance_session`` fires.
    """
    setup = setup_active_game(
        api_client,
        player_count=3,
        starting_points=16,
        host_email="h-act@worldpeace.test",
        player_emails=["p2-act@worldpeace.test", "p3-act@worldpeace.test"],
    )
    host, p2, p3 = setup.host, setup.players[1], setup.players[2]

    _move_into_vicinity(api_client, setup, host, p2)
    assert api_client.act(setup.game_id, host.token, "extend_range").status_code == 200
    assert (
        api_client.act(setup.game_id, host.token, "give_ap", target_player_id=p2.player_id).status_code
        == 200
    )
    assert (
        api_client.act(setup.game_id, host.token, "attack", target_player_id=p2.player_id).status_code
        == 200
    )
    _eliminate_target(api_client, setup, host, p3)
    assert api_client.jury_vote(setup.game_id, p3.token, p2.player_id).status_code == 200

    assert live_server.read_outbox() == []


@pytest.mark.tier2
def test_f14_t2_smtp_mode_and_disabled_mode_email_boundaries(
    tmp_path: Path,
) -> None:
    """[F14 | Tier 2 | BVA: Email mode switching (smtp vs disabled)] (R1, AC5).

    ``WORLDPEACE_EMAIL_MODE=smtp`` delivers single-line emails to the SMTP sink
    with empty outbox; ``disabled`` emits 0 emails to both sinks while granting +1 AP.
    """
    smtp_server = start_live_server(
        tmp_path / "smtp", extra_env={"WORLDPEACE_EMAIL_MODE": "smtp"}
    )
    try:
        with ApiClient(smtp_server.base_url) as client:
            setup = setup_active_game(
                client,
                player_count=2,
                starting_points=1,
                host_email="h-smtp@worldpeace.test",
                player_emails=["p2-smtp@worldpeace.test"],
            )
            assert client.advance_session(setup.game_id, host_token=setup.host.token).status_code == 200
            captured = smtp_server.read_captured_emails()
            assert len(captured) == 2
            assert {addr for m in captured for addr in m.rcpt_to} == {
                "h-smtp@worldpeace.test",
                "p2-smtp@worldpeace.test",
            }
            for mail in captured:
                _assert_single_line(mail.subject, field_name="smtp subject")
                _assert_single_line(mail.body, field_name="smtp body")
            assert smtp_server.read_outbox() == []
    finally:
        smtp_server.stop()

    disabled_server = start_live_server(
        tmp_path / "disabled", extra_env={"WORLDPEACE_EMAIL_MODE": "disabled"}
    )
    try:
        with ApiClient(disabled_server.base_url) as client:
            setup = setup_active_game(
                client,
                player_count=2,
                starting_points=1,
                host_email="h-off@worldpeace.test",
                player_emails=["p2-off@worldpeace.test"],
            )
            assert client.advance_session(setup.game_id, host_token=setup.host.token).status_code == 200
            assert disabled_server.read_outbox() == []
            assert disabled_server.read_captured_emails() == []
            for p in setup.players:
                assert int(_get_self_view(client, setup.game_id, p)["self_state"]["ap"]) == 2
    finally:
        disabled_server.stop()


# ---------------------------------------------------------------------------
# F15: Real-Time Concurrent Broadcast (WS) (5 BVA & Error-Path tests)
# ---------------------------------------------------------------------------


async def _assert_ws_rejected(ws_url: str) -> None:
    """Assert a WebSocket URL is rejected at handshake or closes without active state_sync."""
    try:
        async with websockets.connect(ws_url) as conn:
            try:
                raw = await asyncio.wait_for(conn.recv(), timeout=2.0)
            except websockets.exceptions.ConnectionClosed:
                return
            msg = json.loads(raw)
            assert msg.get("type") != "state_sync", (
                f"Expected unauthorized WS rejection, got state_sync: {msg}"
            )
    except (
        websockets.exceptions.InvalidStatus,
        websockets.exceptions.InvalidHandshake,
        websockets.exceptions.ConnectionClosed,
        OSError,
    ):
        return


@pytest.mark.tier2
def test_f15_t2_ws_rejects_missing_invalid_rejected_and_pending_tokens(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F15 | Tier 2 | Error-Path: WS auth token boundaries] (R4, AC6, AC7).

    WebSocket connections with missing token, invalid forged token, rejected
    player token, or pending unapproved token are rejected without active sync.
    """
    countries = api_client.countries().json()["countries"]
    c_codes = [c["code"] for c in countries[:4]]
    created = api_client.create_game("WsHost", c_codes[0], max_players=4, starting_points=2).json()
    gid = created["game_id"]
    host_tok = created["host_token"]

    p2 = api_client.join_game(gid, "WsApproved", c_codes[1]).json()
    p_pending = api_client.join_game(gid, "WsPending", c_codes[2]).json()
    p_rejected = api_client.join_game(gid, "WsRejected", c_codes[3]).json()

    assert api_client.decide_player(gid, host_tok, p2["player_id"], True).status_code == 200
    assert api_client.decide_player(gid, host_tok, p_rejected["player_id"], False).status_code == 200
    assert api_client.start_game(gid, host_tok).status_code == 200

    base_ws = f"{live_server.ws_base_url}/api/games/{gid}/ws"
    bad_urls = [
        base_ws,
        f"{base_ws}?token=",
        f"{base_ws}?token=forged-invalid-token",
        f"{base_ws}?token={p_rejected['player_token']}",
        f"{base_ws}?token={p_pending['player_token']}",
    ]

    async def _check_all() -> None:
        for url in bad_urls:
            await _assert_ws_rejected(url)

    asyncio.run(_check_all())


@pytest.mark.tier2
def test_f15_t2_ws_unknown_game_id_rejected(
    live_server: LiveServer,
) -> None:
    """[F15 | Tier 2 | Error-Path: WS unknown game_id rejection] (R4, AC7).

    Connecting a WebSocket to a nonexistent ``game_id`` is rejected/closed cleanly.
    """
    url = f"{live_server.ws_base_url}/api/games/nonexistent-game-id/ws?token=abc"
    asyncio.run(_assert_ws_rejected(url))


@pytest.mark.tier2
def test_f15_t2_ws_malformed_json_and_illegal_action_return_action_error_without_drop(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F15 | Tier 2 | Error-Path: WS malformed JSON & illegal action resilience] (R4, AC7).

    Sending malformed JSON, an unknown message type, or an out-of-bounds move
    returns ``action_error`` without dropping the WebSocket; a subsequent valid
    ``extend_range`` succeeds and broadcasts ``state_sync``.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=6)
    host = setup.host

    async def _run() -> dict[str, Any]:
        async with WsSession(live_server.ws_base_url, setup.game_id, host.token) as ws:
            init = await ws.recv_until(lambda m: m.get("type") == "state_sync")
            init_seq = int(init["state_seq"])

            await ws._conn.send("{bad-json")
            err1 = await ws.recv_until(lambda m: m.get("type") in {"action_error", "error"})
            assert err1.get("type") in {"action_error", "error"}

            await ws.send_json({"type": "bogus", "foo": "bar"})
            err2 = await ws.recv_until(lambda m: m.get("type") in {"action_error", "error"})
            assert err2.get("type") in {"action_error", "error"}

            await ws.send_action("move", target_x=-1, target_y=-1)
            err3 = await ws.recv_until(lambda m: m.get("type") in {"action_error", "error"})
            assert err3.get("type") in {"action_error", "error"}

            await ws.send_action("extend_range")
            sync = await ws.recv_until(
                lambda m: m.get("type") == "state_sync" and int(m.get("state_seq", 0)) > init_seq
            )
            return sync

    final_sync = asyncio.run(_run())
    view = _extract_view(final_sync)
    assert int(view["self_state"]["range"]) == 4
    assert int(view["self_state"]["ap"]) == 4


@pytest.mark.tier2
def test_f15_t2_ws_state_seq_strictly_monotonic_across_rapid_mutations(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F15 | Tier 2 | BVA: Strictly monotonic state_seq across 6 rapid mutations] (R4, AC7).

    Two connected WebSocket clients observe strictly increasing ``state_seq``
    values across 6 rapid mutations, converging to the final REST ``state_seq``.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=10)
    host, p2 = setup.host, setup.players[1]

    host_view = _get_self_view(api_client, setup.game_id, host)
    hx, hy = int(host_view["self_state"]["x"]), int(host_view["self_state"]["y"])
    nx, ny = _empty_neighbor(host_view, setup.grid_size)

    async def _run() -> tuple[list[int], list[int]]:
        async with (
            WsSession(live_server.ws_base_url, setup.game_id, host.token) as s1,
            WsSession(live_server.ws_base_url, setup.game_id, p2.token) as s2,
        ):
            init1 = await s1.recv_until(lambda m: m.get("type") == "state_sync")
            await s2.recv_until(lambda m: m.get("type") == "state_sync")
            base_seq = int(init1["state_seq"])
            target_seq = base_seq + 6

            for idx in range(6):
                tx, ty = (nx, ny) if idx % 2 == 0 else (hx, hy)
                await s1.send_action("move", target_x=tx, target_y=ty)

            await asyncio.gather(
                s1.recv_until(
                    lambda m: m.get("type") == "state_sync"
                    and int(m.get("state_seq", 0)) >= target_seq
                ),
                s2.recv_until(
                    lambda m: m.get("type") == "state_sync"
                    and int(m.get("state_seq", 0)) >= target_seq
                ),
            )
            seqs1 = [int(m["state_seq"]) for m in s1.messages if m.get("type") == "state_sync"]
            seqs2 = [int(m["state_seq"]) for m in s2.messages if m.get("type") == "state_sync"]
            return seqs1, seqs2

    seqs1, seqs2 = asyncio.run(_run())
    for seq_list in (seqs1, seqs2):
        assert len(seq_list) >= 7
        for i in range(1, len(seq_list)):
            assert seq_list[i] > seq_list[i - 1], f"Non-monotonic state_seq: {seq_list}"

    rest_seq = int(_get_self_view(api_client, setup.game_id, host)["state_seq"])
    assert seqs1[-1] == rest_seq
    assert seqs2[-1] == rest_seq


@pytest.mark.tier2
def test_f15_t2_ws_disconnected_client_does_not_crash_remaining_broadcast(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F15 | Tier 2 | Error-Path: Abrupt WS disconnect resilience] (R4, AC7).

    After P3 disconnects from a 3-client WebSocket session, P1's action still
    broadcasts ``state_sync`` promptly to P2 without crashing the server.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=6)
    p1, p2, p3 = setup.host, setup.players[1], setup.players[2]

    async def _run() -> dict[str, Any]:
        s1 = WsSession(live_server.ws_base_url, setup.game_id, p1.token)
        s2 = WsSession(live_server.ws_base_url, setup.game_id, p2.token)
        s3 = WsSession(live_server.ws_base_url, setup.game_id, p3.token)
        await asyncio.gather(s1.__aenter__(), s2.__aenter__(), s3.__aenter__())
        try:
            init_frames = await asyncio.gather(
                s1.recv_until(lambda m: m.get("type") == "state_sync"),
                s2.recv_until(lambda m: m.get("type") == "state_sync"),
                s3.recv_until(lambda m: m.get("type") == "state_sync"),
            )
            base_seq = int(init_frames[0]["state_seq"])

            transport = getattr(s3._conn, "transport", None)
            if transport is not None:
                transport.abort()
            else:
                await s3.close()
            s3._conn = None

            await s1.send_action("extend_range")
            p2_update = await s2.recv_until(
                lambda m: m.get("type") == "state_sync" and int(m.get("state_seq", 0)) > base_seq,
                timeout_s=5.0,
            )
            return p2_update
        finally:
            await asyncio.gather(s1.close(), s2.close(), return_exceptions=True)

    p2_msg = asyncio.run(_run())
    assert int(p2_msg["state_seq"]) > 0
    assert live_server.process.poll() is None


# ---------------------------------------------------------------------------
# F16: Accessible Clickable UI & Error/Disabled Boundaries (6 UI tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.ui
def test_f16_t2_ui_illegal_move_shows_aria_live_error_banner(
    browser_page: Page,
    api_client: ApiClient,
) -> None:
    """[F16 | Tier 2 | UI Error-Path: Illegal diagonal move announces aria-live error] (R2, R4, AC8, AC9).

    Clicking ``Move`` then clicking a diagonal tile triggers a host rejection
    announced in ``aria-live`` without spending AP or moving the player.
    """
    from playwright.sync_api import expect

    game_id, host_id, host_token = _create_game_via_ui(
        browser_page,
        host_name="UiMoveHost",
        country_code="NO",
        max_players=2,
        starting_points=4,
    )
    countries = api_client.countries().json()["countries"]
    p2_code = next(c["code"] for c in countries if c["code"] != "NO")
    api_client.join_game(game_id, "UiMoveP2", p2_code)
    _approve_player_via_ui(browser_page, "UiMoveP2")
    browser_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

    expect(browser_page.get_by_role("grid")).to_be_visible()

    host_view = _get_self_view(
        api_client, game_id, PlayerCreds(host_id, host_token, "UiMoveHost", "NO", True)
    )
    n = int(host_view["grid_size"])
    hx, hy = int(host_view["self_state"]["x"]), int(host_view["self_state"]["y"])
    diag_x = hx + 1 if hx + 1 < n else hx - 1
    diag_y = hy + 1 if hy + 1 < n else hy - 1

    _action_button(browser_page, r"\bmove\b").click()
    _grid_cell(browser_page, diag_x, diag_y).click()

    live_notice = browser_page.locator(
        '[aria-live="polite"], [role="alert"], [aria-live="assertive"]'
    )
    expect(live_notice.first).not_to_be_empty()
    _assert_stat_value(browser_page, "ap", 4)

    after_view = _get_self_view(
        api_client, game_id, PlayerCreds(host_id, host_token, "UiMoveHost", "NO", True)
    )
    assert (int(after_view["self_state"]["x"]), int(after_view["self_state"]["y"])) == (hx, hy)
    assert int(after_view["self_state"]["ap"]) == 4


@pytest.mark.tier2
@pytest.mark.ui
def test_f16_t2_ui_zero_ap_disables_or_blocks_action_controls(
    browser_page: Page,
    api_client: ApiClient,
) -> None:
    """[F16 | Tier 2 | UI BVA: 0 AP disables all 4 action buttons] (R3, R4, AC8).

    When a player starts at 0 AP, Move, Attack, Give AP, and Extend Range controls
    are disabled (``disabled`` or ``aria-disabled='true'``) while the board remains visible.
    """
    from playwright.sync_api import expect

    game_id, _host_id, _host_token = _create_game_via_ui(
        browser_page,
        host_name="ZeroUiHost",
        country_code="NO",
        max_players=2,
        starting_points=0,
    )
    countries = api_client.countries().json()["countries"]
    p2_code = next(c["code"] for c in countries if c["code"] != "NO")
    api_client.join_game(game_id, "ZeroUiP2", p2_code)
    _approve_player_via_ui(browser_page, "ZeroUiP2")
    browser_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

    expect(browser_page.get_by_role("grid")).to_be_visible()
    _assert_stat_value(browser_page, "ap", 0)

    for pat in (r"\bmove\b", r"\battack\b", r"\bgive\s*ap\b", r"\bextend\s*range\b"):
        _assert_button_disabled(_action_button(browser_page, pat), True)


@pytest.mark.tier2
@pytest.mark.ui
def test_f16_t2_ui_1_ap_blocks_extend_range_while_move_enabled(
    browser_page: Page,
    api_client: ApiClient,
) -> None:
    """[F16 | Tier 2 | UI BVA: 1 AP disables Extend Range (-2 AP) while Move (-1 AP) works] (R2, R4, AC8).

    At 1 AP, ``Extend Range`` is disabled while ``Move`` is enabled and clickable,
    transitioning the player 1 -> 0 AP cleanly.
    """
    from playwright.sync_api import expect

    game_id, host_id, host_token = _create_game_via_ui(
        browser_page,
        host_name="OneApHost",
        country_code="NO",
        max_players=2,
        starting_points=1,
    )
    countries = api_client.countries().json()["countries"]
    p2_code = next(c["code"] for c in countries if c["code"] != "NO")
    api_client.join_game(game_id, "OneApP2", p2_code)
    _approve_player_via_ui(browser_page, "OneApP2")
    browser_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

    expect(browser_page.get_by_role("grid")).to_be_visible()
    _assert_stat_value(browser_page, "ap", 1)

    _assert_button_disabled(_action_button(browser_page, r"\bextend\s*range\b"), True)
    move_btn = _action_button(browser_page, r"\bmove\b")
    _assert_button_disabled(move_btn, False)

    host_view = _get_self_view(
        api_client, game_id, PlayerCreds(host_id, host_token, "OneApHost", "NO", True)
    )
    nx, ny = _empty_neighbor(host_view, int(host_view["grid_size"]))

    move_btn.click()
    _grid_cell(browser_page, nx, ny).click()

    expect(_grid_cell(browser_page, nx, ny)).to_have_attribute(
        "aria-label", re.compile(r"OneApHost", re.I)
    )
    _assert_stat_value(browser_page, "ap", 0)
    _assert_button_disabled(move_btn, True)


@pytest.mark.tier2
@pytest.mark.ui
def test_f16_t2_ui_pending_unapproved_player_cannot_invoke_board_actions(
    browser_page: Page,
    api_client: ApiClient,
) -> None:
    """[F16 | Tier 2 | UI Error-Path: Pending player cannot invoke board actions] (R1, R4, AC8).

    A player whose join request remains ``pending`` cannot access enabled
    gameplay action controls even after the host starts the game.
    """
    countries = api_client.countries().json()["countries"]
    c1, c2, c3 = countries[0]["code"], countries[1]["code"], countries[2]["code"]

    created = api_client.create_game("UiPendHost", c1, max_players=3, starting_points=4).json()
    game_id = created["game_id"]
    host_tok = created["host_token"]
    p2_j = api_client.join_game(game_id, "UiPendApproved", c2).json()
    assert api_client.decide_player(game_id, host_tok, p2_j["player_id"], True).status_code == 200

    _join_game_via_ui(
        browser_page, game_id=game_id, player_name="UiStillPending", country_code=c3
    )

    assert api_client.start_game(game_id, host_tok).status_code == 200
    browser_page.wait_for_timeout(300)

    for pat in (r"\bmove\b", r"\battack\b", r"\bgive\s*ap\b", r"\bextend\s*range\b"):
        btn = browser_page.get_by_role("button", name=re.compile(pat, re.I))
        if btn.count() > 0 and btn.first.is_visible():
            assert _is_control_disabled(btn.first), (
                f"Pending player must not have enabled action button matching {pat!r}"
            )


@pytest.mark.tier2
@pytest.mark.ui
def test_f16_t2_ui_eliminated_player_disables_combat_and_exposes_jury_controls(
    playwright_browser: Browser,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F16 | Tier 2 | UI State Boundary: Eliminated player disables combat & shows Jury] (R2, R4, AC8).

    Upon elimination, combat/move buttons are disabled or hidden, the killer is
    disclosed, and the Jury voting panel controls become visible and enabled.
    """
    from playwright.sync_api import expect

    with (
        _open_player_context(playwright_browser, live_server.base_url) as host_page,
        _open_player_context(playwright_browser, live_server.base_url) as victim_page,
    ):
        game_id, host_id, host_token = _create_game_via_ui(
            host_page,
            host_name="UiKillHost",
            country_code="NO",
            max_players=3,
            starting_points=14,
        )
        victim_id, victim_token = _join_game_via_ui(
            victim_page, game_id=game_id, player_name="UiVictim", country_code="SE"
        )
        api_client.join_game(game_id, "UiSurvivor", "DK")

        _approve_player_via_ui(host_page, "UiVictim")
        _approve_player_via_ui(host_page, "UiSurvivor")
        host_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

        expect(host_page.get_by_role("grid")).to_be_visible()
        expect(victim_page.get_by_role("grid")).to_be_visible()

        pub = api_client.get_game(game_id).json()
        host_creds = PlayerCreds(host_id, host_token, "UiKillHost", "NO", True)
        victim_creds = PlayerCreds(victim_id, victim_token, "UiVictim", "SE", False)
        setup = ActiveGameSetup(
            game_id=game_id,
            invite_code=game_id,
            grid_size=int(pub["grid_size"]),
            host=host_creds,
            players=[host_creds, victim_creds],
        )
        _eliminate_target(api_client, setup, host_creds, victim_creds)

        expect(_status_panel(victim_page)).to_contain_text(
            re.compile(r"eliminat|dead|0\s*hearts?", re.I)
        )
        expect(victim_page.locator("body")).to_contain_text("UiKillHost")

        for pat in (r"\bmove\b", r"\battack\b", r"\bgive\s*ap\b", r"\bextend\s*range\b"):
            btn = victim_page.get_by_role("button", name=re.compile(pat, re.I))
            if btn.count() > 0 and btn.first.is_visible():
                _assert_button_disabled(btn.first, True)

        jury_panel = (
            victim_page.locator("section, div, aside")
            .filter(has=victim_page.get_by_role("heading", name=re.compile(r"jury", re.I)))
            .first
        )
        expect(jury_panel).to_be_visible()
        cand_select = jury_panel.locator("select").first
        expect(cand_select).to_be_visible()
        expect(cand_select).to_be_enabled()
        vote_btn = jury_panel.get_by_role("button", name=re.compile(r"vote", re.I)).first
        expect(vote_btn).to_be_visible()
        expect(vote_btn).to_be_enabled()


@pytest.mark.tier2
@pytest.mark.ui
def test_f16_t2_ui_keyboard_arrow_navigation_clamped_at_grid_edges(
    browser_page: Page,
    api_client: ApiClient,
) -> None:
    """[F16 | Tier 2 | UI BVA: Arrow-key navigation clamped at (0,0) and (n-1,n-1)] (R4, AC8, AC9).

    Pressing ``ArrowUp``/``ArrowLeft`` at ``(0, 0)`` and ``ArrowDown``/``ArrowRight``
    at ``(n-1, n-1)`` keeps focus clamped inside valid ``role="gridcell"`` tiles.
    """
    from playwright.sync_api import expect

    game_id, _host_id, _host_token = _create_game_via_ui(
        browser_page,
        host_name="EdgeKeyHost",
        country_code="NO",
        max_players=2,
        starting_points=2,
    )
    countries = api_client.countries().json()["countries"]
    p2_code = next(c["code"] for c in countries if c["code"] != "NO")
    api_client.join_game(game_id, "EdgeKeyP2", p2_code)
    _approve_player_via_ui(browser_page, "EdgeKeyP2")
    browser_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

    expect(browser_page.get_by_role("grid")).to_be_visible()
    n = int(api_client.get_game(game_id).json()["grid_size"])

    top_left = _grid_cell(browser_page, 0, 0)
    top_left.focus()
    assert _focused_gridcell_coords(browser_page) == (0, 0)
    browser_page.keyboard.press("ArrowUp")
    assert _focused_gridcell_coords(browser_page) == (0, 0)
    browser_page.keyboard.press("ArrowLeft")
    assert _focused_gridcell_coords(browser_page) == (0, 0)

    bottom_right = _grid_cell(browser_page, n - 1, n - 1)
    bottom_right.focus()
    assert _focused_gridcell_coords(browser_page) == (n - 1, n - 1)
    browser_page.keyboard.press("ArrowDown")
    assert _focused_gridcell_coords(browser_page) == (n - 1, n - 1)
    browser_page.keyboard.press("ArrowRight")
    assert _focused_gridcell_coords(browser_page) == (n - 1, n - 1)


# ---------------------------------------------------------------------------
# F17: Hosting Docs, Rules Spec & R5 Attribution (6 BVA & Error-Path tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f17_t2_rules_spec_captures_canonical_formulas_and_videos() -> None:
    """[F17 | Tier 2 | Boundary: RULES_SPEC.md completeness against videos & R2] (R2, AC1).

    ``docs/RULES_SPEC.md`` exists, is non-empty, cites both reference videos,
    and documents scaling, range=3, hearts=3, 4 actions + costs, Jury=3, 24h/+1 AP,
    0 AP persistence, and Fog of War.
    """
    spec_path = _TOP_ROOT / "docs" / "RULES_SPEC.md"
    assert spec_path.is_file(), f"Missing rules specification: {spec_path}"
    text = spec_path.read_text(encoding="utf-8")
    assert text.strip()
    lower = text.lower()

    assert "MMjpej5Bcpo" in text
    assert "z3s3cQkxaTo" in text
    assert "16" in text and "max" in lower and "5" in text
    assert "range" in lower and "3" in text
    assert "hearts" in lower
    for action_kw in ("move", "attack", "give", "extend"):
        assert action_kw in lower
    assert "2 ap" in lower or "`2` ap" in lower or "**2 ap**" in lower
    assert "jury" in lower and "3" in text
    assert "24" in text and "+1 ap" in lower
    assert "0 ap" in lower
    assert "fog of war" in lower


@pytest.mark.tier2
def test_f17_t2_attributions_zero_placeholders_or_tbd() -> None:
    """[F17 | Tier 2 | Error-Path: Zero TBD/TODO/placeholder markers in ATTRIBUTIONS.md] (R5, AC10).

    ``ATTRIBUTIONS.md`` exists, is non-empty, and contains no unresolved
    placeholder markers (``TBD``, ``TODO``, ``FIXME``, ``XXX``, ``<placeholder>``, ``[insert``).
    """
    attr_path = _TOP_ROOT / "ATTRIBUTIONS.md"
    assert attr_path.is_file(), f"Missing R5 attribution ledger: {attr_path}"
    text = attr_path.read_text(encoding="utf-8")
    assert text.strip()

    forbidden = re.compile(r"\b(?:TBD|TODO|FIXME|XXX)\b|<placeholder|\[insert", re.I)
    matches = forbidden.findall(text)
    assert not matches, f"Found unresolved placeholders in ATTRIBUTIONS.md: {matches}"


@pytest.mark.tier2
def test_f17_t2_attributions_zero_permission_seeking_language_r5() -> None:
    """[F17 | Tier 2 | Error-Path: R5 compliance — zero permission-seeking outreach] (R5, AC10).

    ``ATTRIBUTIONS.md`` and ``docs/RULES_SPEC.md`` contain zero language
    indicating permission-seeking or contacting external authors.
    """
    attr_path = _TOP_ROOT / "ATTRIBUTIONS.md"
    spec_path = _TOP_ROOT / "docs" / "RULES_SPEC.md"
    assert attr_path.is_file(), f"Missing R5 attribution ledger: {attr_path}"
    assert spec_path.is_file(), f"Missing rules specification: {spec_path}"

    outreach_pattern = re.compile(
        r"ask\s+permission|seek\s+permission|request\s+permission|"
        r"contacted\s+the\s+author|emailed\s+the\s+author|reached\s+out\s+to\s+the\s+author",
        re.I,
    )
    for doc_path in (attr_path, spec_path):
        text = doc_path.read_text(encoding="utf-8")
        hits = outreach_pattern.findall(text)
        assert not hits, f"Disallowed R5 permission-seeking phrase in {doc_path.name}: {hits}"


@pytest.mark.tier2
def test_f17_t2_all_declared_dependencies_accounted_for_in_attributions() -> None:
    """[F17 | Tier 2 | Boundary: 100% dependency coverage in ATTRIBUTIONS.md] (R5, AC10).

    Every third-party package declared in ``pyproject.toml``, ``requirements.txt``,
    and ``requirements-dev.txt`` is documented with attribution/license in ``ATTRIBUTIONS.md``.
    """
    attr_path = _TOP_ROOT / "ATTRIBUTIONS.md"
    assert attr_path.is_file(), f"Missing R5 attribution ledger: {attr_path}"
    attr_text = attr_path.read_text(encoding="utf-8").lower()

    def _pkg_name(req_line: str) -> str:
        match = re.match(r"^\s*([A-Za-z0-9_.-]+)", req_line)
        return match.group(1).lower() if match else ""

    declared: set[str] = set()
    pyproj = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for dep in pyproj.get("project", {}).get("dependencies", []):
        name = _pkg_name(dep)
        if name:
            declared.add(name)
    for dep in pyproj.get("project", {}).get("optional-dependencies", {}).get("dev", []):
        name = _pkg_name(dep)
        if name:
            declared.add(name)

    for req_file in (_REPO_ROOT / "requirements.txt", _REPO_ROOT / "requirements-dev.txt"):
        assert req_file.is_file(), f"Missing dependency file: {req_file}"
        for raw in req_file.read_text(encoding="utf-8").splitlines():
            stripped = raw.split("#", 1)[0].strip()
            if not stripped or stripped.startswith("-r"):
                continue
            name = _pkg_name(stripped)
            if name:
                declared.add(name)

    assert declared, "Expected non-empty declared dependencies"
    missing = sorted(pkg for pkg in declared if pkg not in attr_text)
    assert not missing, f"Dependencies missing from ATTRIBUTIONS.md: {missing}"
    assert any(
        lic in attr_text for lic in ("mit", "bsd", "apache", "isc", "mpl", "license")
    ), "ATTRIBUTIONS.md must document dependency licenses"


@pytest.mark.tier2
def test_f17_t2_readme_env_example_dockerfile_exist_with_startup_docs() -> None:
    """[F17 | Tier 2 | Boundary: Hosting docs & startup config completeness] (R1, AC8).

    ``README.md``, ``.env.example``, and ``Dockerfile`` all exist, are non-empty,
    and document ``python -m worldpeace`` plus ``WORLDPEACE_{HOST,PORT,DB_PATH}``.
    """
    readme_path = _REPO_ROOT / "README.md"
    env_path = _REPO_ROOT / ".env.example"
    docker_path = _REPO_ROOT / "Dockerfile"

    for path in (readme_path, env_path, docker_path):
        assert path.is_file(), f"Missing hosting artifact: {path}"
        assert path.read_text(encoding="utf-8").strip(), f"Empty hosting artifact: {path}"

    readme_text = readme_path.read_text(encoding="utf-8")
    env_text = env_path.read_text(encoding="utf-8")
    docker_text = docker_path.read_text(encoding="utf-8")

    assert "python -m worldpeace" in readme_text or "python3 -m worldpeace" in readme_text
    for var_name in ("WORLDPEACE_HOST", "WORLDPEACE_PORT", "WORLDPEACE_DB_PATH"):
        assert var_name in readme_text, f"{var_name} missing from README.md"
        assert var_name in env_text, f"{var_name} missing from .env.example"
    assert "worldpeace" in docker_text


@pytest.mark.tier2
def test_f17_t2_docs_and_env_example_contain_no_hardcoded_secrets() -> None:
    """[F17 | Tier 2 | Error-Path: Zero hardcoded credentials in docs/.env.example] (R1, R5).

    Documentation, ``.env.example``, and ``Dockerfile`` must not contain leaked
    API keys, personal access tokens, AWS keys, or PEM private keys.
    """
    doc_files = (
        _REPO_ROOT / "README.md",
        _REPO_ROOT / ".env.example",
        _REPO_ROOT / "Dockerfile",
        _TOP_ROOT / "ATTRIBUTIONS.md",
        _TOP_ROOT / "docs" / "RULES_SPEC.md",
    )
    secret_pattern = re.compile(
        r"sk-[A-Za-z0-9]{16,}|"
        r"ghp_[A-Za-z0-9]{20,}|"
        r"AKIA[0-9A-Z]{16}|"
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
        r"AIza[0-9A-Za-z_-]{35}"
    )
    for path in doc_files:
        assert path.is_file(), f"Missing expected doc/config file: {path}"
        text = path.read_text(encoding="utf-8")
        hits = secret_pattern.findall(text)
        assert not hits, f"Potential hardcoded secret found in {path.name}: {hits}"
