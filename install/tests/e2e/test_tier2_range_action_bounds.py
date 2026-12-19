"""Tier 2 Boundary Value Analysis (BVA) & Error-Path E2E tests for Features F4-F9.

Covers:
- F4: Dynamic n x n Tilespace & Random Spawn (R2, AC2)
- F5: Euclidean Range / Vicinity Calculator (R2, AC3)
- F6: Move Action (-1 AP) (R2, R4, AC3, AC8)
- F7: Extend Range Action (-2 AP) (R2, AC3, AC8)
- F8: Attack Action (-1 AP) (R2, AC3, AC8)
- F9: Give AP Action (-1 AP) (R2, R3, AC3, AC8)

Strictly opaque-box: zero ``worldpeace.*`` imports.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import pytest

from tests.e2e.helpers.client import (
    ActiveGameSetup,
    ApiClient,
    PlayerCreds,
    assert_fog_of_war_redacted,
    euclidean_distance_sq,
    expected_grid_size,
    in_euclidean_vicinity,
    setup_active_game,
)


# =============================================================================
# File-Local Opaque-Box View, BFS Positioning & Parity-Aware AP Helpers
# =============================================================================


def _extract_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract the PlayerGameView dictionary from GET /games/{id} or POST /actions."""
    self_view = payload.get("self_view")
    if isinstance(self_view, dict):
        return self_view
    view = payload.get("view")
    if isinstance(view, dict):
        return view
    return payload


def _extract_players(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the public player list from either GET /games/{id} or POST /actions."""
    view = _extract_view(payload)
    for container in (payload, view):
        for key in ("players_public", "players"):
            players = container.get(key)
            if isinstance(players, list):
                return players
    return []


def _extract_self_state(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract the viewer's private self_state dictionary."""
    view = _extract_view(payload)
    self_state = view.get("self_state")
    if isinstance(self_state, dict):
        return self_state
    top_self = payload.get("self_state")
    if isinstance(top_self, dict):
        return top_self
    return {}


def _is_alive(player_dict: dict[str, Any]) -> bool:
    """Return True if a public or self_state player record represents an alive player."""
    status = player_dict.get("status")
    if isinstance(status, str):
        return status == "alive"
    return bool(player_dict.get("alive", False))


def _player_pos(payload: dict[str, Any], player_id: str) -> tuple[int, int] | None:
    """Return (x, y) coordinates of player_id from a game/action payload, or None."""
    for player in _extract_players(payload):
        if player.get("player_id") == player_id:
            x, y = player.get("x"), player.get("y")
            if x is None or y is None:
                return None
            return (int(x), int(y))
    self_state = _extract_self_state(payload)
    if self_state.get("player_id") == player_id:
        x, y = self_state.get("x"), self_state.get("y")
        if x is None or y is None:
            return None
        return (int(x), int(y))
    raise AssertionError(f"Player {player_id!r} missing from payload.")


def _get_self_state(client: ApiClient, game_id: str, player: PlayerCreds) -> dict[str, Any]:
    """Fetch GET /api/games/{id} as player and return their private self_state."""
    resp = client.get_game(game_id, token=player.token)
    assert resp.status_code == 200, (
        f"GET /api/games/{game_id} failed ({resp.status_code}): {resp.text}"
    )
    return _extract_self_state(resp.json())


def _extract_error_code(resp: Any) -> str:
    """Safely extract RuleViolation error code from top-level or nested detail payloads."""
    try:
        body = resp.json()
    except Exception:
        return ""
    if not isinstance(body, dict):
        return ""
    code = body.get("code")
    if isinstance(code, str):
        return code
    detail = body.get("detail")
    if isinstance(detail, dict):
        nested_code = detail.get("code")
        if isinstance(nested_code, str):
            return nested_code
    return ""


def _assert_rule_error(
    resp: Any,
    expected_code: str | tuple[str, ...],
    allowed_statuses: tuple[int, ...] = (400, 409),
) -> dict[str, Any]:
    """Assert HTTP 400/409 rule rejection with canonical RuleViolation error code."""
    expected = (expected_code,) if isinstance(expected_code, str) else expected_code
    assert resp.status_code in allowed_statuses, (
        f"Expected status in {allowed_statuses} with code in {expected!r}, "
        f"got {resp.status_code}: {resp.text}"
    )
    actual_code = _extract_error_code(resp)
    assert actual_code in expected, (
        f"Expected error code in {expected!r}, got {actual_code!r} from body {resp.text}"
    )
    return resp.json()


def _bfs_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    grid_size: int,
    blocked: set[tuple[int, int]],
) -> list[tuple[int, int]] | None:
    """Compute a shortest orthogonal path on [0, grid_size-1]^2 avoiding blocked cells."""
    if start == goal:
        return []
    if goal in blocked:
        return None
    if not (0 <= goal[0] < grid_size and 0 <= goal[1] < grid_size):
        return None

    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    queue: deque[tuple[int, int]] = deque([start])

    while queue:
        cx, cy = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            nxt = (nx, ny)
            if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                continue
            if nxt in blocked or nxt in parent:
                continue
            parent[nxt] = (cx, cy)
            if nxt == goal:
                path: list[tuple[int, int]] = []
                cur: tuple[int, int] | None = goal
                while cur is not None and cur != start:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            queue.append(nxt)

    return None


def _find_reachable_free_cell(
    start: tuple[int, int],
    grid_size: int,
    occupied: set[tuple[int, int]],
    reserved: set[tuple[int, int]],
) -> list[tuple[int, int]] | None:
    """Find a shortest path from start to any empty non-reserved cell (preferring corners)."""
    blocked = occupied - {start}
    corner_candidates = [
        (grid_size - 1, grid_size - 1),
        (grid_size - 1, 0),
        (0, grid_size - 1),
        (0, 0),
    ]
    for candidate in corner_candidates:
        if candidate not in occupied and candidate not in reserved:
            path = _bfs_path(start, candidate, grid_size, blocked)
            if path:
                return path

    for x in range(grid_size - 1, -1, -1):
        for y in range(grid_size - 1, -1, -1):
            candidate = (x, y)
            if candidate not in occupied and candidate not in reserved:
                path = _bfs_path(start, candidate, grid_size, blocked)
                if path:
                    return path
    return None


def _walk_path(
    client: ApiClient,
    game_id: str,
    player: PlayerCreds,
    path: list[tuple[int, int]],
) -> None:
    """Execute sequential orthogonal move actions along path."""
    for nx, ny in path:
        resp = client.act(game_id, player.token, "move", target_x=nx, target_y=ny)
        assert resp.status_code == 200, (
            f"BFS move for {player.name} to {(nx, ny)} failed ({resp.status_code}): {resp.text}"
        )


def _move_player_to(
    client: ApiClient,
    game_id: str,
    player_creds: PlayerCreds,
    goal: tuple[int, int],
) -> dict[str, Any]:
    """Fetch current board positions, BFS-navigate player_creds to goal, and return view JSON."""
    state_resp = client.get_game(game_id, token=player_creds.token)
    assert state_resp.status_code == 200, (
        f"GET game failed ({state_resp.status_code}): {state_resp.text}"
    )
    body = state_resp.json()
    grid_size = int(body["grid_size"])
    start = _player_pos(body, player_creds.player_id)
    assert start is not None, f"Player {player_creds.player_id!r} has no board coordinates."

    blocked: set[tuple[int, int]] = set()
    for p in _extract_players(body):
        if p.get("player_id") == player_creds.player_id:
            continue
        if _is_alive(p) and p.get("x") is not None and p.get("y") is not None:
            blocked.add((int(p["x"]), int(p["y"])))

    path = _bfs_path(start, goal, grid_size, blocked)
    assert path is not None, f"No BFS path from {start} to {goal} avoiding {blocked}"
    _walk_path(client, game_id, player_creds, path)

    final_resp = client.get_game(game_id, token=player_creds.token)
    assert final_resp.status_code == 200
    return final_resp.json()


def _unbox_player(
    client: ApiClient,
    game_id: str,
    creds_by_id: dict[str, PlayerCreds],
    positions: dict[str, tuple[int, int]],
    boxed_id: str,
    grid_size: int,
    reserved: set[tuple[int, int]],
) -> None:
    """Move an adjacent blocking player aside if boxed_id has no free adjacent tile."""
    cx, cy = positions[boxed_id]
    adj = {(cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)}
    blocker_id = next(
        (pid for pid, pos in positions.items() if pid != boxed_id and pos in adj),
        None,
    )
    assert blocker_id is not None, f"Player {boxed_id} stuck at {(cx, cy)} with {positions}"
    blk_path = _find_reachable_free_cell(
        positions[blocker_id],
        grid_size,
        occupied=set(positions.values()),
        reserved=reserved,
    )
    assert blk_path is not None, f"Blocker {blocker_id} cannot move aside from {positions}"
    _walk_path(client, game_id, creds_by_id[blocker_id], blk_path)
    positions[blocker_id] = blk_path[-1]


def _position_players(
    client: ApiClient,
    setup: ActiveGameSetup,
    assignments: list[tuple[PlayerCreds, tuple[int, int]]],
) -> dict[str, tuple[int, int]]:
    """Deterministically walk assigned players from random spawns to canonical coordinates."""
    game_id = setup.game_id
    grid_size = setup.grid_size
    creds_by_id = {p.player_id: p for p in setup.players}

    state_resp = client.get_game(game_id, token=setup.host.token)
    assert state_resp.status_code == 200
    body = state_resp.json()
    positions: dict[str, tuple[int, int]] = {}
    for p in _extract_players(body):
        if _is_alive(p) and p.get("x") is not None and p.get("y") is not None:
            positions[str(p["player_id"])] = (int(p["x"]), int(p["y"]))

    goal_cells = {goal for _, goal in assignments}

    for _ in range(len(assignments) * 4 + 4):
        if all(positions.get(player.player_id) == goal for player, goal in assignments):
            return positions

        for player, goal in assignments:
            cur = positions[player.player_id]
            if cur == goal:
                continue

            occupant_id = next(
                (pid for pid, pos in positions.items() if pid != player.player_id and pos == goal),
                None,
            )
            if occupant_id is not None:
                temp_path = _find_reachable_free_cell(
                    positions[occupant_id],
                    grid_size,
                    occupied=set(positions.values()),
                    reserved=goal_cells,
                )
                if temp_path is None:
                    _unbox_player(
                        client,
                        game_id,
                        creds_by_id,
                        positions,
                        occupant_id,
                        grid_size,
                        goal_cells,
                    )
                    temp_path = _find_reachable_free_cell(
                        positions[occupant_id],
                        grid_size,
                        occupied=set(positions.values()),
                        reserved=goal_cells,
                    )
                assert temp_path is not None, (
                    f"Unable to vacate {goal} occupied by {occupant_id}; positions={positions}"
                )
                _walk_path(client, game_id, creds_by_id[occupant_id], temp_path)
                positions[occupant_id] = temp_path[-1]

            blocked = {pos for pid, pos in positions.items() if pid != player.player_id}
            path = _bfs_path(cur, goal, grid_size, blocked)
            if path is None:
                _unbox_player(
                    client,
                    game_id,
                    creds_by_id,
                    positions,
                    player.player_id,
                    grid_size,
                    goal_cells,
                )
                blocked = {pos for pid, pos in positions.items() if pid != player.player_id}
                path = _bfs_path(cur, goal, grid_size, blocked)

            assert path is not None, f"No path for {player.name} from {cur} to {goal} ({positions})"
            _walk_path(client, game_id, player, path)
            positions[player.player_id] = goal

    raise AssertionError(f"Failed to converge positions to {assignments}; current={positions}")


def _place_pair_at_offset(
    client: ApiClient,
    setup: ActiveGameSetup,
    actor: PlayerCreds,
    target: PlayerCreds,
    dx: int,
    dy: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Place target at (0, 0) (or unobstructed corner) and actor at relative (dx, dy)."""
    n = setup.grid_size
    corner_offsets = [
        ((0, 0), (dx, dy)),
        ((n - 1, 0), (n - 1 - dx, dy)),
        ((0, n - 1), (dx, n - 1 - dy)),
        ((n - 1, n - 1), (n - 1 - dx, n - 1 - dy)),
    ]
    for target_pos, actor_pos in corner_offsets:
        if (
            0 <= actor_pos[0] < n
            and 0 <= actor_pos[1] < n
            and actor_pos != target_pos
        ):
            _position_players(
                client,
                setup,
                [(target, target_pos), (actor, actor_pos)],
            )
            return actor_pos, target_pos
    raise AssertionError(
        f"Offset {(dx, dy)} cannot fit on {n}x{n} grid from any corner."
    )


def _find_empty_orthogonal_neighbor(
    client: ApiClient,
    game_id: str,
    player: PlayerCreds,
) -> tuple[int, int]:
    """Return an empty in-bounds orthogonal neighbor tile for player."""
    resp = client.get_game(game_id, token=player.token)
    assert resp.status_code == 200
    body = resp.json()
    grid_size = int(body["grid_size"])
    self_state = _extract_self_state(body)
    px, py = int(self_state["x"]), int(self_state["y"])
    occupied = {
        (int(p["x"]), int(p["y"]))
        for p in _extract_players(body)
        if _is_alive(p) and p.get("x") is not None and p.get("y") is not None
    }
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = px + dx, py + dy
        if 0 <= nx < grid_size and 0 <= ny < grid_size and (nx, ny) not in occupied:
            return (nx, ny)
    raise AssertionError(
        f"No empty orthogonal neighbor around {(px, py)} on {grid_size}x{grid_size}"
    )


def _drain_ap_to_exact(
    client: ApiClient,
    setup: ActiveGameSetup,
    player: PlayerCreds,
    desired_ap: int,
    *,
    parity_partner: PlayerCreds | None = None,
) -> dict[str, Any]:
    """Drain player's AP down to exact desired_ap while preserving final (x, y) coordinates.

    Uses parity-aware round-trip walks on the bipartite grid; if (cur_ap - desired_ap)
    is odd, either gifts 1 AP to ``parity_partner`` (leaving other players' AP intact)
    or triggers one 24h session tick via advance_session (+1 AP) to flip parity.
    """
    self_state = _get_self_state(client, setup.game_id, player)
    cur_ap = int(self_state["ap"])
    px, py = int(self_state["x"]), int(self_state["y"])
    assert cur_ap >= desired_ap, f"{player.name} has {cur_ap} AP < desired {desired_ap} AP"

    if (cur_ap - desired_ap) % 2 == 1:
        if parity_partner is not None:
            give_resp = client.act(
                setup.game_id,
                player.token,
                "give_ap",
                target_player_id=parity_partner.player_id,
            )
            assert give_resp.status_code == 200, (
                f"Parity give_ap failed ({give_resp.status_code}): {give_resp.text}"
            )
            cur_ap -= 1
        else:
            tick_resp = client.advance_session(setup.game_id, host_token=setup.host.token)
            assert tick_resp.status_code == 200, (
                f"Parity advance_session failed ({tick_resp.status_code}): {tick_resp.text}"
            )
            cur_ap += 1

    if cur_ap > desired_ap:
        nx, ny = _find_empty_orthogonal_neighbor(client, setup.game_id, player)
        cycles = (cur_ap - desired_ap) // 2
        for _ in range(cycles):
            r1 = client.act(setup.game_id, player.token, "move", target_x=nx, target_y=ny)
            assert r1.status_code == 200, f"Drain step out failed: {r1.text}"
            r2 = client.act(setup.game_id, player.token, "move", target_x=px, target_y=py)
            assert r2.status_code == 200, f"Drain step back failed: {r2.text}"

    final_state = _get_self_state(client, setup.game_id, player)
    assert int(final_state["ap"]) == desired_ap
    assert (int(final_state["x"]), int(final_state["y"])) == (px, py)
    return final_state


# =============================================================================
# Feature F4: Dynamic n x n Tilespace & Random Spawn (R2, AC2) — 6 Tests
# =============================================================================


@pytest.mark.tier2
@pytest.mark.parametrize(
    ("player_count", "expected_n"),
    [
        (2, 6),
        (3, 7),
        (4, 8),
        (5, 9),
        (6, 10),
        (9, 12),
    ],
)
def test_f04_t2_grid_scaling_exact_thresholds_p2_to_p9(
    api_client: ApiClient,
    player_count: int,
    expected_n: int,
) -> None:
    """F4 | Tier 2 | Boundary Value Analysis (exact ceiling thresholds P=2..9) | R2, AC2."""
    setup = setup_active_game(api_client, player_count=player_count, starting_points=1)
    assert expected_grid_size(player_count) == expected_n
    assert setup.grid_size == expected_n

    players = _extract_players(setup.views[setup.host.player_id])
    assert len(players) == player_count
    coords = {(int(p["x"]), int(p["y"])) for p in players}
    assert len(coords) == player_count
    assert all(0 <= x < expected_n and 0 <= y < expected_n for x, y in coords)


@pytest.mark.tier2
@pytest.mark.parametrize(
    ("player_count", "expected_n"),
    [
        (14, 15),
        (25, 20),
    ],
)
def test_f04_t2_grid_scaling_school_and_large_thresholds_p14_p25(
    api_client: ApiClient,
    player_count: int,
    expected_n: int,
) -> None:
    """F4 | Tier 2 | Boundary Value Analysis (school scale P=14->15 and exact square P=25->20) | R2, AC2."""
    setup = setup_active_game(api_client, player_count=player_count, starting_points=0)
    assert expected_grid_size(player_count) == expected_n
    assert setup.grid_size == expected_n

    players = _extract_players(setup.views[setup.host.player_id])
    assert len(players) == player_count
    countries = {p["country_code"] for p in players}
    coords = {(int(p["x"]), int(p["y"])) for p in players}
    assert len(countries) == player_count
    assert len(coords) == player_count
    assert all(0 <= x < expected_n and 0 <= y < expected_n for x, y in coords)


@pytest.mark.tier2
def test_f04_t2_grid_scaling_p1_rejected_on_start(api_client: ApiClient) -> None:
    """F4 | Tier 2 | Boundary Value Analysis (below-min P=1 rejected on start) | R2, AC2."""
    countries = api_client.countries().json()["countries"]
    create_resp = api_client.create_game(
        host_name="SoloHost",
        host_country=countries[0]["code"],
        max_players=4,
        starting_points=2,
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    start_resp = api_client.start_game(game_id, host_token=host_token)
    _assert_rule_error(start_resp, "NOT_ENOUGH_PLAYERS")

    lobby_resp = api_client.get_game(game_id, token=host_token)
    assert lobby_resp.status_code == 200
    lobby_body = lobby_resp.json()
    assert lobby_body.get("status") == "lobby"
    assert lobby_body.get("grid_size") is None


@pytest.mark.tier2
def test_f04_t2_spawn_coordinates_unique_and_within_bounds(api_client: ApiClient) -> None:
    """F4 | Tier 2 | Boundary Value Analysis (P=9 & P=14 spawns ignore pending/rejected) | R2, AC2."""
    countries = api_client.countries().json()["countries"]
    assert len(countries) >= 16

    for approved_count in (9, 14):
        expected_n = expected_grid_size(approved_count)
        create_resp = api_client.create_game(
            host_name="SpawnHost",
            host_country=countries[0]["code"],
            max_players=approved_count + 2,
            starting_points=1,
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        game_id = created["game_id"]
        host_token = created["host_token"]

        for idx in range(1, approved_count):
            j = api_client.join_game(
                game_id,
                player_name=f"Approved{idx}",
                country_code=countries[idx]["code"],
            )
            assert j.status_code == 202
            d = api_client.decide_player(
                game_id, host_token, j.json()["player_id"], approved=True
            )
            assert d.status_code == 200

        pending_join = api_client.join_game(
            game_id,
            player_name="PendingExtra",
            country_code=countries[approved_count]["code"],
        )
        assert pending_join.status_code == 202
        pending_id = pending_join.json()["player_id"]

        rejected_join = api_client.join_game(
            game_id,
            player_name="RejectedExtra",
            country_code=countries[approved_count + 1]["code"],
        )
        assert rejected_join.status_code == 202
        rejected_id = rejected_join.json()["player_id"]
        rej_decide = api_client.decide_player(game_id, host_token, rejected_id, approved=False)
        assert rej_decide.status_code == 200

        start_resp = api_client.start_game(game_id, host_token=host_token)
        assert start_resp.status_code == 200

        game_body = api_client.get_game(game_id, token=host_token).json()
        assert int(game_body["grid_size"]) == expected_n

        players = _extract_players(game_body)
        alive_players = [p for p in players if _is_alive(p)]
        assert len(alive_players) == approved_count

        coords = {(int(p["x"]), int(p["y"])) for p in alive_players}
        assert len(coords) == approved_count
        assert all(0 <= x < expected_n and 0 <= y < expected_n for x, y in coords)

        for non_spawn_id in (pending_id, rejected_id):
            matching = [p for p in players if p.get("player_id") == non_spawn_id]
            for entry in matching:
                assert not _is_alive(entry)
                assert entry.get("x") is None and entry.get("y") is None


@pytest.mark.tier2
def test_f04_t2_grid_size_null_in_lobby_and_immutable_after_start(api_client: ApiClient) -> None:
    """F4 | Tier 2 | Boundary Value Analysis (grid_size None in lobby, immutable across active/finished) | R2, AC2."""
    countries = api_client.countries().json()["countries"]
    c_resp = api_client.create_game(
        host_name="HostImm",
        host_country=countries[0]["code"],
        max_players=4,
        starting_points=50,
    )
    assert c_resp.status_code == 201
    created = c_resp.json()
    game_id = created["game_id"]
    host = PlayerCreds(
        player_id=created["host_id"],
        token=created["host_token"],
        name="HostImm",
        country_code=countries[0]["code"],
        is_host=True,
    )

    j_resp = api_client.join_game(game_id, "Player2Imm", countries[1]["code"])
    assert j_resp.status_code == 202
    p2 = PlayerCreds(
        player_id=j_resp.json()["player_id"],
        token=j_resp.json()["player_token"],
        name="Player2Imm",
        country_code=countries[1]["code"],
        is_host=False,
    )
    assert api_client.decide_player(game_id, host.token, p2.player_id, approved=True).status_code == 200

    lobby_body = api_client.get_game(game_id, token=host.token).json()
    assert lobby_body["status"] == "lobby"
    assert lobby_body["grid_size"] is None

    start_resp = api_client.start_game(game_id, host_token=host.token)
    assert start_resp.status_code == 200

    active_body = api_client.get_game(game_id, token=host.token).json()
    assert active_body["status"] == "active"
    assert active_body["grid_size"] == 6

    setup = ActiveGameSetup(
        game_id=game_id,
        invite_code=created.get("invite_code", game_id),
        grid_size=6,
        host=host,
        players=[host, p2],
        views={host.player_id: active_body},
    )
    _place_pair_at_offset(api_client, setup, host, p2, dx=1, dy=0)

    after_move_body = api_client.get_game(game_id, token=host.token).json()
    assert after_move_body["grid_size"] == 6

    for _ in range(3):
        assert api_client.act(game_id, host.token, "attack", target_player_id=p2.player_id).status_code == 200

    finished_body = api_client.get_game(game_id, token=host.token).json()
    assert finished_body["status"] == "finished"
    assert finished_body["grid_size"] == 6


@pytest.mark.tier2
def test_f04_t2_grid_corners_0_0_and_n_minus_1_playable(api_client: ApiClient) -> None:
    """F4 | Tier 2 | Boundary Value Analysis (exact min (0,0) and max (n-1,n-1) coordinates playable) | R2, AC2."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    assert setup.grid_size == 6
    actor = setup.host
    other = setup.players[1]

    _position_players(api_client, setup, [(other, (2, 2)), (actor, (0, 0))])
    s0 = _get_self_state(api_client, setup.game_id, actor)
    assert (int(s0["x"]), int(s0["y"])) == (0, 0)

    view_end = _move_player_to(
        api_client,
        setup.game_id,
        actor,
        (setup.grid_size - 1, setup.grid_size - 1),
    )
    s_end = _extract_self_state(view_end)
    assert (int(s_end["x"]), int(s_end["y"])) == (5, 5)
    assert _player_pos(view_end, actor.player_id) == (5, 5)


# =============================================================================
# Feature F5: Euclidean Range / Vicinity Calculator (R2, AC3) — 6 Tests
# =============================================================================


@pytest.mark.tier2
def test_f05_t2_r3_axis_boundary_3_0_in_vs_3_1_out(api_client: ApiClient) -> None:
    """F5 | Tier 2 | Boundary Value Analysis (R=3 axis d^2=9 included vs d^2=10 excluded) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    actor = setup.host
    target = setup.players[1]
    _place_pair_at_offset(api_client, setup, actor, target, dx=3, dy=0)

    assert euclidean_distance_sq((3, 0), (0, 0)) == 9
    assert in_euclidean_vicinity((3, 0), (0, 0), 3) is True

    atk_in = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert atk_in.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2

    _move_player_to(api_client, setup.game_id, actor, (3, 1))
    assert euclidean_distance_sq((3, 1), (0, 0)) == 10
    assert in_euclidean_vicinity((3, 1), (0, 0), 3) is False

    ap_before = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    atk_out = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    _assert_rule_error(atk_out, "OUT_OF_RANGE")
    assert int(_get_self_state(api_client, setup.game_id, actor)["ap"]) == ap_before
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2


@pytest.mark.tier2
def test_f05_t2_r3_diagonal_boundary_2_2_in_vs_2_3_out(api_client: ApiClient) -> None:
    """F5 | Tier 2 | Boundary Value Analysis (R=3 diagonal d^2=8 included vs d^2=13 excluded) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    actor = setup.host
    target = setup.players[1]
    _place_pair_at_offset(api_client, setup, actor, target, dx=2, dy=2)

    assert euclidean_distance_sq((2, 2), (0, 0)) == 8
    assert in_euclidean_vicinity((2, 2), (0, 0), 3) is True

    atk_in = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert atk_in.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2

    _move_player_to(api_client, setup.game_id, actor, (2, 3))
    assert euclidean_distance_sq((2, 3), (0, 0)) == 13
    assert in_euclidean_vicinity((2, 3), (0, 0), 3) is False

    ap_before = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    atk_out = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    _assert_rule_error(atk_out, "OUT_OF_RANGE")
    assert int(_get_self_state(api_client, setup.game_id, actor)["ap"]) == ap_before
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2


@pytest.mark.tier2
def test_f05_t2_r3_square_corner_3_3_excluded_proving_euclidean_disk(
    api_client: ApiClient,
) -> None:
    """F5 | Tier 2 | Boundary Value Analysis (Chebyshev corner (3,3) d^2=18 excluded at R=3) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    actor = setup.host
    target = setup.players[1]
    _place_pair_at_offset(api_client, setup, actor, target, dx=3, dy=3)

    assert euclidean_distance_sq((3, 3), (0, 0)) == 18
    assert in_euclidean_vicinity((3, 3), (0, 0), 3) is False

    actor_before = _get_self_state(api_client, setup.game_id, actor)
    target_before = _get_self_state(api_client, setup.game_id, target)

    _assert_rule_error(
        api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id),
        "OUT_OF_RANGE",
    )
    _assert_rule_error(
        api_client.act(setup.game_id, actor.token, "give_ap", target_player_id=target.player_id),
        "OUT_OF_RANGE",
    )

    actor_after = _get_self_state(api_client, setup.game_id, actor)
    target_after = _get_self_state(api_client, setup.game_id, target)
    assert actor_after["ap"] == actor_before["ap"]
    assert target_after["hearts"] == target_before["hearts"]
    assert target_after["ap"] == target_before["ap"]


@pytest.mark.tier2
def test_f05_t2_r4_boundaries_4_0_3_2_and_2_3_included(api_client: ApiClient) -> None:
    """F5 | Tier 2 | Boundary Value Analysis (extended R=4 includes (4,0)=16, (3,2)=13, (2,3)=13) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=3, starting_points=50)
    actor = setup.host
    target = setup.players[1]
    bystander = setup.players[2]

    _position_players(
        api_client,
        setup,
        [(target, (0, 0)), (actor, (4, 0)), (bystander, (6, 6))],
    )

    ext_resp = api_client.act(setup.game_id, actor.token, "extend_range")
    assert ext_resp.status_code == 200
    assert int(_extract_self_state(ext_resp.json())["range"]) == 4

    assert euclidean_distance_sq((4, 0), (0, 0)) == 16
    assert in_euclidean_vicinity((4, 0), (0, 0), 4) is True
    r_4_0 = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert r_4_0.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2

    _move_player_to(api_client, setup.game_id, actor, (3, 2))
    assert euclidean_distance_sq((3, 2), (0, 0)) == 13
    assert in_euclidean_vicinity((3, 2), (0, 0), 4) is True
    r_3_2 = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert r_3_2.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 1

    _move_player_to(api_client, setup.game_id, actor, (2, 3))
    assert euclidean_distance_sq((2, 3), (0, 0)) == 13
    assert in_euclidean_vicinity((2, 3), (0, 0), 4) is True
    target_ap_before = int(_get_self_state(api_client, setup.game_id, target)["ap"])
    r_2_3 = api_client.act(setup.game_id, actor.token, "give_ap", target_player_id=target.player_id)
    assert r_2_3.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["ap"]) == target_ap_before + 1


@pytest.mark.tier2
def test_f05_t2_r4_boundaries_4_1_and_3_3_excluded(api_client: ApiClient) -> None:
    """F5 | Tier 2 | Boundary Value Analysis (extended R=4 excludes (4,1)=17 and (3,3)=18) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    actor = setup.host
    target = setup.players[1]
    _place_pair_at_offset(api_client, setup, actor, target, dx=4, dy=1)

    ext_resp = api_client.act(setup.game_id, actor.token, "extend_range")
    assert ext_resp.status_code == 200
    assert int(_extract_self_state(ext_resp.json())["range"]) == 4

    assert euclidean_distance_sq((4, 1), (0, 0)) == 17
    assert in_euclidean_vicinity((4, 1), (0, 0), 4) is False
    ap_before_1 = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    _assert_rule_error(
        api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id),
        "OUT_OF_RANGE",
    )
    _assert_rule_error(
        api_client.act(setup.game_id, actor.token, "give_ap", target_player_id=target.player_id),
        "OUT_OF_RANGE",
    )
    assert int(_get_self_state(api_client, setup.game_id, actor)["ap"]) == ap_before_1

    _move_player_to(api_client, setup.game_id, actor, (3, 3))
    assert euclidean_distance_sq((3, 3), (0, 0)) == 18
    assert in_euclidean_vicinity((3, 3), (0, 0), 4) is False
    ap_before_2 = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    _assert_rule_error(
        api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id),
        "OUT_OF_RANGE",
    )
    _assert_rule_error(
        api_client.act(setup.game_id, actor.token, "give_ap", target_player_id=target.player_id),
        "OUT_OF_RANGE",
    )
    assert int(_get_self_state(api_client, setup.game_id, actor)["ap"]) == ap_before_2


@pytest.mark.tier2
def test_f05_t2_give_ap_enforces_identical_r3_euclidean_boundary(api_client: ApiClient) -> None:
    """F5 | Tier 2 | Boundary Value Analysis (give_ap R=3 boundary (3,0) in vs (3,1) out) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    giver = setup.host
    receiver = setup.players[1]
    _place_pair_at_offset(api_client, setup, giver, receiver, dx=3, dy=0)

    recv_ap_before = int(_get_self_state(api_client, setup.game_id, receiver)["ap"])
    give_in = api_client.act(setup.game_id, giver.token, "give_ap", target_player_id=receiver.player_id)
    assert give_in.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, receiver)["ap"]) == recv_ap_before + 1

    _move_player_to(api_client, setup.game_id, giver, (3, 1))
    giver_ap_before = int(_get_self_state(api_client, setup.game_id, giver)["ap"])
    recv_ap_mid = int(_get_self_state(api_client, setup.game_id, receiver)["ap"])

    give_out = api_client.act(setup.game_id, giver.token, "give_ap", target_player_id=receiver.player_id)
    _assert_rule_error(give_out, "OUT_OF_RANGE")
    assert int(_get_self_state(api_client, setup.game_id, giver)["ap"]) == giver_ap_before
    assert int(_get_self_state(api_client, setup.game_id, receiver)["ap"]) == recv_ap_mid


# =============================================================================
# Feature F6: Move Action (-1 AP) (R2, R4, AC3, AC8) — 6 Tests
# =============================================================================


@pytest.mark.tier2
def test_f06_t2_move_1_ap_to_0_ap_succeeds_and_0_ap_rejected(api_client: ApiClient) -> None:
    """F6 | Tier 2 | Boundary Value Analysis (exact 1->0 AP move succeeds; 0 AP rejected) | R2, R3, AC3, AC4."""
    setup = setup_active_game(api_client, player_count=2, starting_points=1)
    actor = setup.host

    nx, ny = _find_empty_orthogonal_neighbor(api_client, setup.game_id, actor)
    move_1 = api_client.act(setup.game_id, actor.token, "move", target_x=nx, target_y=ny)
    assert move_1.status_code == 200
    state_0 = _extract_self_state(move_1.json())
    assert int(state_0["ap"]) == 0
    assert (int(state_0["x"]), int(state_0["y"])) == (nx, ny)
    assert state_0.get("status") == "alive"

    nx2, ny2 = _find_empty_orthogonal_neighbor(api_client, setup.game_id, actor)
    move_0 = api_client.act(setup.game_id, actor.token, "move", target_x=nx2, target_y=ny2)
    _assert_rule_error(move_0, "INSUFFICIENT_AP")

    after = _get_self_state(api_client, setup.game_id, actor)
    assert int(after["ap"]) == 0
    assert (int(after["x"]), int(after["y"])) == (nx, ny)
    assert after.get("status") == "alive"


@pytest.mark.tier2
def test_f06_t2_move_diagonal_and_noop_self_tile_rejected(api_client: ApiClient) -> None:
    """F6 | Tier 2 | Boundary Value Analysis (diagonal steps and 0-step self-tile rejected) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    actor = setup.host
    other = setup.players[1]
    _position_players(api_client, setup, [(other, (0, 0)), (actor, (2, 2))])

    before = _get_self_state(api_client, setup.game_id, actor)
    invalid_targets = [(3, 3), (3, 1), (1, 3), (1, 1), (2, 2)]
    for tx, ty in invalid_targets:
        resp = api_client.act(setup.game_id, actor.token, "move", target_x=tx, target_y=ty)
        _assert_rule_error(resp, "INVALID_MOVE")

    after = _get_self_state(api_client, setup.game_id, actor)
    assert (int(after["x"]), int(after["y"])) == (2, 2)
    assert int(after["ap"]) == int(before["ap"])


@pytest.mark.tier2
def test_f06_t2_move_multistep_orthogonal_rejected(api_client: ApiClient) -> None:
    """F6 | Tier 2 | Boundary Value Analysis (multi-step orthogonal distance >= 2 rejected) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    actor = setup.host
    other = setup.players[1]
    _position_players(api_client, setup, [(other, (5, 5)), (actor, (0, 0))])

    before = _get_self_state(api_client, setup.game_id, actor)
    for tx, ty in ((2, 0), (0, 2), (3, 0)):
        resp = api_client.act(setup.game_id, actor.token, "move", target_x=tx, target_y=ty)
        _assert_rule_error(resp, "INVALID_MOVE")

    after = _get_self_state(api_client, setup.game_id, actor)
    assert (int(after["x"]), int(after["y"])) == (0, 0)
    assert int(after["ap"]) == int(before["ap"])


@pytest.mark.tier2
def test_f06_t2_move_out_of_bounds_all_four_walls_rejected(api_client: ApiClient) -> None:
    """F6 | Tier 2 | Boundary Value Analysis (out-of-bounds moves across all 4 walls) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    n = setup.grid_size
    actor = setup.host
    other = setup.players[1]
    _position_players(api_client, setup, [(other, (2, 2)), (actor, (0, 0))])

    ap_tl = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    for wx, wy in ((-1, 0), (0, -1)):
        resp = api_client.act(setup.game_id, actor.token, "move", target_x=wx, target_y=wy)
        _assert_rule_error(resp, "INVALID_MOVE")
    tl_after = _get_self_state(api_client, setup.game_id, actor)
    assert (int(tl_after["x"]), int(tl_after["y"])) == (0, 0)
    assert int(tl_after["ap"]) == ap_tl

    _move_player_to(api_client, setup.game_id, actor, (n - 1, n - 1))
    ap_br = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    for wx, wy in ((n, n - 1), (n - 1, n)):
        resp = api_client.act(setup.game_id, actor.token, "move", target_x=wx, target_y=wy)
        _assert_rule_error(resp, "INVALID_MOVE")
    br_after = _get_self_state(api_client, setup.game_id, actor)
    assert (int(br_after["x"]), int(br_after["y"])) == (n - 1, n - 1)
    assert int(br_after["ap"]) == ap_br


@pytest.mark.tier2
def test_f06_t2_move_onto_occupied_tile_rejected(api_client: ApiClient) -> None:
    """F6 | Tier 2 | Boundary Value Analysis (orthogonal step into occupied alive tile rejected) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    actor = setup.host
    occupant = setup.players[1]
    _position_players(api_client, setup, [(occupant, (0, 0)), (actor, (1, 0))])

    ap_before = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    resp = api_client.act(setup.game_id, actor.token, "move", target_x=0, target_y=0)
    _assert_rule_error(resp, "INVALID_MOVE")

    actor_after = _get_self_state(api_client, setup.game_id, actor)
    occ_after = _get_self_state(api_client, setup.game_id, occupant)
    assert (int(actor_after["x"]), int(actor_after["y"])) == (1, 0)
    assert (int(occ_after["x"]), int(occ_after["y"])) == (0, 0)
    assert int(actor_after["ap"]) == ap_before


@pytest.mark.tier2
def test_f06_t2_move_dead_actor_and_missing_coords_rejected(api_client: ApiClient) -> None:
    """F6 | Tier 2 | Boundary Value Analysis (eliminated actor move & missing target coords) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=3, starting_points=50)
    p1 = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]
    _position_players(
        api_client,
        setup,
        [(p2, (0, 0)), (p1, (1, 0)), (p3, (6, 6))],
    )

    for _ in range(3):
        assert api_client.act(setup.game_id, p1.token, "attack", target_player_id=p2.player_id).status_code == 200

    dead_move = api_client.act(setup.game_id, p2.token, "move", target_x=0, target_y=1)
    _assert_rule_error(dead_move, "ACTOR_DEAD")

    p1_before = _get_self_state(api_client, setup.game_id, p1)
    missing_both = api_client.act(setup.game_id, p1.token, "move")
    assert missing_both.status_code in (400, 409, 422)
    if missing_both.status_code in (400, 409):
        assert _extract_error_code(missing_both) == "INVALID_ACTION"

    missing_y = api_client.act(setup.game_id, p1.token, "move", target_x=2)
    assert missing_y.status_code in (400, 409, 422)
    if missing_y.status_code in (400, 409):
        assert _extract_error_code(missing_y) == "INVALID_ACTION"

    p1_after = _get_self_state(api_client, setup.game_id, p1)
    assert (int(p1_after["x"]), int(p1_after["y"])) == (1, 0)
    assert int(p1_after["ap"]) == int(p1_before["ap"])


# =============================================================================
# Feature F7: Extend Range Action (-2 AP) (R2, AC3, AC8) — 6 Tests
# =============================================================================


@pytest.mark.tier2
def test_f07_t2_extend_range_at_0_ap_rejected(api_client: ApiClient) -> None:
    """F7 | Tier 2 | Boundary Value Analysis (extend_range at 0 AP rejected) | R2, R3, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=0)
    actor = setup.host

    resp = api_client.act(setup.game_id, actor.token, "extend_range")
    _assert_rule_error(resp, "INSUFFICIENT_AP")

    state = _get_self_state(api_client, setup.game_id, actor)
    assert int(state["range"]) == 3
    assert int(state["ap"]) == 0


@pytest.mark.tier2
def test_f07_t2_extend_range_at_1_ap_off_by_one_rejected(api_client: ApiClient) -> None:
    """F7 | Tier 2 | Boundary Value Analysis (extend_range at 1 AP off-by-one below cost 2) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=1)
    actor = setup.host

    resp = api_client.act(setup.game_id, actor.token, "extend_range")
    _assert_rule_error(resp, "INSUFFICIENT_AP")

    state = _get_self_state(api_client, setup.game_id, actor)
    assert int(state["range"]) == 3
    assert int(state["ap"]) == 1


@pytest.mark.tier2
def test_f07_t2_extend_range_at_exact_2_ap_to_0_ap_succeeds(api_client: ApiClient) -> None:
    """F7 | Tier 2 | Boundary Value Analysis (exact 2 AP -> 0 AP upgrade 3 -> 4 succeeds) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=2)
    actor = setup.host

    resp = api_client.act(setup.game_id, actor.token, "extend_range")
    assert resp.status_code == 200
    state = _extract_self_state(resp.json())
    assert int(state["range"]) == 4
    assert int(state["ap"]) == 0


@pytest.mark.tier2
def test_f07_t2_consecutive_extend_range_r3_to_r5_unlocks_4_0_and_3_4(
    api_client: ApiClient,
) -> None:
    """F7 | Tier 2 | Boundary Value Analysis (stacked R=3->4->5 unlocks d^2=25 (3,4) while d^2=32 (4,4) stays out) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=3, starting_points=60)
    actor = setup.host
    target = setup.players[1]
    bystander = setup.players[2]

    _position_players(
        api_client,
        setup,
        [(target, (0, 0)), (actor, (3, 4)), (bystander, (6, 6))],
    )

    _assert_rule_error(
        api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id),
        "OUT_OF_RANGE",
    )

    ext1 = api_client.act(setup.game_id, actor.token, "extend_range")
    assert ext1.status_code == 200
    assert int(_extract_self_state(ext1.json())["range"]) == 4
    _assert_rule_error(
        api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id),
        "OUT_OF_RANGE",
    )

    ext2 = api_client.act(setup.game_id, actor.token, "extend_range")
    assert ext2.status_code == 200
    assert int(_extract_self_state(ext2.json())["range"]) == 5

    assert euclidean_distance_sq((3, 4), (0, 0)) == 25
    assert in_euclidean_vicinity((3, 4), (0, 0), 5) is True
    atk_3_4 = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert atk_3_4.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2

    _move_player_to(api_client, setup.game_id, actor, (4, 0))
    assert euclidean_distance_sq((4, 0), (0, 0)) == 16
    atk_4_0 = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert atk_4_0.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 1

    _move_player_to(api_client, setup.game_id, actor, (4, 4))
    assert euclidean_distance_sq((4, 4), (0, 0)) == 32
    assert in_euclidean_vicinity((4, 4), (0, 0), 5) is False
    _assert_rule_error(
        api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id),
        "OUT_OF_RANGE",
    )


@pytest.mark.tier2
def test_f07_t2_extend_range_dead_actor_rejected(api_client: ApiClient) -> None:
    """F7 | Tier 2 | Boundary Value Analysis (eliminated actor extend_range rejected ACTOR_DEAD) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=3, starting_points=50)
    p1 = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]
    _position_players(
        api_client,
        setup,
        [(p2, (0, 0)), (p1, (1, 0)), (p3, (6, 6))],
    )

    for _ in range(3):
        assert api_client.act(setup.game_id, p1.token, "attack", target_player_id=p2.player_id).status_code == 200

    resp = api_client.act(setup.game_id, p2.token, "extend_range")
    _assert_rule_error(resp, "ACTOR_DEAD")


@pytest.mark.tier2
def test_f07_t2_extend_range_pre_start_and_post_win_rejected(api_client: ApiClient) -> None:
    """F7 | Tier 2 | Boundary Value Analysis (extend_range in lobby and finished states rejected) | R2, AC3."""
    countries = api_client.countries().json()["countries"]
    c_resp = api_client.create_game(
        host_name="HostLifecycle",
        host_country=countries[0]["code"],
        max_players=4,
        starting_points=50,
    )
    assert c_resp.status_code == 201
    created = c_resp.json()
    game_id = created["game_id"]
    host = PlayerCreds(
        player_id=created["host_id"],
        token=created["host_token"],
        name="HostLifecycle",
        country_code=countries[0]["code"],
        is_host=True,
    )
    j_resp = api_client.join_game(game_id, "GuestLifecycle", countries[1]["code"])
    assert j_resp.status_code == 202
    guest = PlayerCreds(
        player_id=j_resp.json()["player_id"],
        token=j_resp.json()["player_token"],
        name="GuestLifecycle",
        country_code=countries[1]["code"],
        is_host=False,
    )
    assert api_client.decide_player(game_id, host.token, guest.player_id, approved=True).status_code == 200

    pre_start = api_client.act(game_id, host.token, "extend_range")
    _assert_rule_error(pre_start, "GAME_NOT_ACTIVE")

    assert api_client.start_game(game_id, host_token=host.token).status_code == 200
    active_body = api_client.get_game(game_id, token=host.token).json()
    setup = ActiveGameSetup(
        game_id=game_id,
        invite_code=created.get("invite_code", game_id),
        grid_size=int(active_body["grid_size"]),
        host=host,
        players=[host, guest],
        views={host.player_id: active_body},
    )
    _place_pair_at_offset(api_client, setup, host, guest, dx=1, dy=0)

    for _ in range(3):
        assert api_client.act(game_id, host.token, "attack", target_player_id=guest.player_id).status_code == 200

    finished_body = api_client.get_game(game_id, token=host.token).json()
    assert finished_body["status"] == "finished"

    post_win = api_client.act(game_id, host.token, "extend_range")
    _assert_rule_error(post_win, "GAME_NOT_ACTIVE")


# =============================================================================
# Feature F8: Attack Action (-1 AP) (R2, AC3, AC8) — 6 Tests
# =============================================================================


@pytest.mark.tier2
def test_f08_t2_attack_at_0_ap_rejected_and_1_ap_succeeds(
    api_client: ApiClient,
    test_clock_enabled: bool,
) -> None:
    """F8 | Tier 2 | Boundary Value Analysis (attack at 0 AP rejected vs 1 AP session tick succeeds) | R2, R3, AC3."""
    assert test_clock_enabled is True
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    actor = setup.host
    target = setup.players[1]
    _place_pair_at_offset(api_client, setup, actor, target, dx=1, dy=0)

    _drain_ap_to_exact(api_client, setup, actor, desired_ap=0)
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 3

    atk_0 = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    _assert_rule_error(atk_0, "INSUFFICIENT_AP")
    assert int(_get_self_state(api_client, setup.game_id, actor)["ap"]) == 0
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 3

    tick = api_client.advance_session(setup.game_id, host_token=setup.host.token)
    assert tick.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, actor)["ap"]) == 1

    atk_1 = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert atk_1.status_code == 200
    assert int(_extract_self_state(atk_1.json())["ap"]) == 0
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2


@pytest.mark.tier2
def test_f08_t2_attack_exact_r_sq_vs_r_sq_plus_1_boundary(api_client: ApiClient) -> None:
    """F8 | Tier 2 | Boundary Value Analysis (attack at d^2=R^2=9 succeeds vs d^2=R^2+1=10 rejected) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    actor = setup.host
    target = setup.players[1]
    _place_pair_at_offset(api_client, setup, actor, target, dx=3, dy=0)

    atk_in = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert atk_in.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2

    _move_player_to(api_client, setup.game_id, actor, (3, 1))
    ap_before = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    atk_out = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    _assert_rule_error(atk_out, "OUT_OF_RANGE")
    assert int(_get_self_state(api_client, setup.game_id, actor)["ap"]) == ap_before
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2


@pytest.mark.tier2
def test_f08_t2_attack_self_target_rejected(api_client: ApiClient) -> None:
    """F8 | Tier 2 | Boundary Value Analysis (self-attack via ID or own coords rejected SELF_TARGET) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=10)
    actor = setup.host
    state_before = _get_self_state(api_client, setup.game_id, actor)
    ax, ay = int(state_before["x"]), int(state_before["y"])

    by_id = api_client.act(setup.game_id, actor.token, "attack", target_player_id=actor.player_id)
    _assert_rule_error(by_id, "SELF_TARGET")

    by_coords = api_client.act(setup.game_id, actor.token, "attack", target_x=ax, target_y=ay)
    _assert_rule_error(by_coords, "SELF_TARGET")

    state_after = _get_self_state(api_client, setup.game_id, actor)
    assert int(state_after["hearts"]) == 3
    assert int(state_after["ap"]) == 10


@pytest.mark.tier2
def test_f08_t2_attack_already_dead_target_rejected(api_client: ApiClient) -> None:
    """F8 | Tier 2 | Boundary Value Analysis (attacking already-eliminated player rejected TARGET_DEAD) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=3, starting_points=50)
    p1 = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]
    _position_players(
        api_client,
        setup,
        [(p2, (0, 0)), (p1, (1, 0)), (p3, (6, 6))],
    )

    for _ in range(3):
        assert api_client.act(setup.game_id, p1.token, "attack", target_player_id=p2.player_id).status_code == 200

    ap_before = int(_get_self_state(api_client, setup.game_id, p1)["ap"])
    overkill = api_client.act(setup.game_id, p1.token, "attack", target_player_id=p2.player_id)
    _assert_rule_error(overkill, "TARGET_DEAD")
    assert int(_get_self_state(api_client, setup.game_id, p1)["ap"]) == ap_before


@pytest.mark.tier2
def test_f08_t2_attack_empty_cell_unknown_id_and_mismatched_target_rejected(
    api_client: ApiClient,
) -> None:
    """F8 | Tier 2 | Boundary Value Analysis (attack empty tile, unknown ID, and ID/coord mismatch) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=3, starting_points=50)
    p1 = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]
    _position_players(
        api_client,
        setup,
        [(p2, (0, 0)), (p1, (1, 0)), (p3, (6, 6))],
    )

    ap_before = int(_get_self_state(api_client, setup.game_id, p1)["ap"])

    empty_resp = api_client.act(setup.game_id, p1.token, "attack", target_x=2, target_y=0)
    _assert_rule_error(empty_resp, "UNKNOWN_TARGET")

    unknown_resp = api_client.act(
        setup.game_id, p1.token, "attack", target_player_id="nonexistent-target-id"
    )
    _assert_rule_error(unknown_resp, "UNKNOWN_TARGET")

    mismatch_other = api_client.act(
        setup.game_id,
        p1.token,
        "attack",
        target_player_id=p2.player_id,
        target_x=6,
        target_y=6,
    )
    _assert_rule_error(mismatch_other, "INVALID_ACTION")

    mismatch_empty = api_client.act(
        setup.game_id,
        p1.token,
        "attack",
        target_player_id=p2.player_id,
        target_x=2,
        target_y=0,
    )
    _assert_rule_error(mismatch_empty, "INVALID_ACTION")

    assert int(_get_self_state(api_client, setup.game_id, p1)["ap"]) == ap_before
    assert int(_get_self_state(api_client, setup.game_id, p2)["hearts"]) == 3
    assert int(_get_self_state(api_client, setup.game_id, p3)["hearts"]) == 3


@pytest.mark.tier2
def test_f08_t2_attack_hearts_3_to_2_to_1_to_0_transition(api_client: ApiClient) -> None:
    """F8 | Tier 2 | Boundary Value Analysis (heart depletion boundary 3 -> 2 -> 1 -> 0) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=3, starting_points=50)
    p1 = setup.host
    victim = setup.players[1]
    p3 = setup.players[2]
    _position_players(
        api_client,
        setup,
        [(victim, (0, 0)), (p1, (1, 0)), (p3, (6, 6))],
    )

    s3 = _get_self_state(api_client, setup.game_id, victim)
    assert int(s3["hearts"]) == 3 and s3["status"] == "alive"

    assert api_client.act(setup.game_id, p1.token, "attack", target_player_id=victim.player_id).status_code == 200
    s2 = _get_self_state(api_client, setup.game_id, victim)
    assert int(s2["hearts"]) == 2
    assert s2["status"] == "alive"
    assert (int(s2["x"]), int(s2["y"])) == (0, 0)

    assert api_client.act(setup.game_id, p1.token, "attack", target_player_id=victim.player_id).status_code == 200
    s1 = _get_self_state(api_client, setup.game_id, victim)
    assert int(s1["hearts"]) == 1
    assert s1["status"] == "alive"
    assert (int(s1["x"]), int(s1["y"])) == (0, 0)

    assert api_client.act(setup.game_id, p1.token, "attack", target_player_id=victim.player_id).status_code == 200
    s0 = _get_self_state(api_client, setup.game_id, victim)
    assert int(s0["hearts"]) == 0
    assert s0["status"] == "eliminated"
    assert s0.get("x") is None and s0.get("y") is None
    assert s0.get("killed_by_id") == p1.player_id


# =============================================================================
# Feature F9: Give AP Action (-1 AP) (R2, R3, AC3, AC8) — 6 Tests
# =============================================================================


@pytest.mark.tier2
def test_f09_t2_give_ap_at_0_ap_rejected(api_client: ApiClient) -> None:
    """F9 | Tier 2 | Boundary Value Analysis (give_ap at 0 AP rejected INSUFFICIENT_AP) | R2, R3, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    giver = setup.host
    receiver = setup.players[1]
    _place_pair_at_offset(api_client, setup, giver, receiver, dx=1, dy=0)

    _drain_ap_to_exact(api_client, setup, giver, desired_ap=0)
    recv_ap_before = int(_get_self_state(api_client, setup.game_id, receiver)["ap"])

    resp = api_client.act(setup.game_id, giver.token, "give_ap", target_player_id=receiver.player_id)
    _assert_rule_error(resp, "INSUFFICIENT_AP")
    assert int(_get_self_state(api_client, setup.game_id, giver)["ap"]) == 0
    assert int(_get_self_state(api_client, setup.game_id, receiver)["ap"]) == recv_ap_before


@pytest.mark.tier2
def test_f09_t2_give_ap_exact_r_sq_vs_r_sq_plus_1_boundary(api_client: ApiClient) -> None:
    """F9 | Tier 2 | Boundary Value Analysis (give_ap (2,2) d^2=8<=9 succeeds vs (2,3) d^2=13>9 rejected) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    giver = setup.host
    receiver = setup.players[1]
    _place_pair_at_offset(api_client, setup, giver, receiver, dx=2, dy=2)

    recv_ap_before = int(_get_self_state(api_client, setup.game_id, receiver)["ap"])
    give_in = api_client.act(setup.game_id, giver.token, "give_ap", target_player_id=receiver.player_id)
    assert give_in.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, receiver)["ap"]) == recv_ap_before + 1

    _move_player_to(api_client, setup.game_id, giver, (2, 3))
    giver_ap_before = int(_get_self_state(api_client, setup.game_id, giver)["ap"])
    recv_ap_mid = int(_get_self_state(api_client, setup.game_id, receiver)["ap"])

    give_out = api_client.act(setup.game_id, giver.token, "give_ap", target_player_id=receiver.player_id)
    _assert_rule_error(give_out, "OUT_OF_RANGE")
    assert int(_get_self_state(api_client, setup.game_id, giver)["ap"]) == giver_ap_before
    assert int(_get_self_state(api_client, setup.game_id, receiver)["ap"]) == recv_ap_mid


@pytest.mark.tier2
def test_f09_t2_give_ap_self_gift_rejected(api_client: ApiClient) -> None:
    """F9 | Tier 2 | Boundary Value Analysis (self-gifting via ID or own coords rejected SELF_TARGET) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=10)
    actor = setup.host
    state_before = _get_self_state(api_client, setup.game_id, actor)
    ax, ay = int(state_before["x"]), int(state_before["y"])

    by_id = api_client.act(setup.game_id, actor.token, "give_ap", target_player_id=actor.player_id)
    _assert_rule_error(by_id, "SELF_TARGET")

    by_coords = api_client.act(setup.game_id, actor.token, "give_ap", target_x=ax, target_y=ay)
    _assert_rule_error(by_coords, "SELF_TARGET")

    assert int(_get_self_state(api_client, setup.game_id, actor)["ap"]) == 10


@pytest.mark.tier2
def test_f09_t2_give_ap_to_dead_target_rejected(api_client: ApiClient) -> None:
    """F9 | Tier 2 | Boundary Value Analysis (gifting AP to eliminated player rejected TARGET_DEAD) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=3, starting_points=50)
    p1 = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]
    _position_players(
        api_client,
        setup,
        [(p2, (0, 0)), (p1, (1, 0)), (p3, (6, 6))],
    )

    for _ in range(3):
        assert api_client.act(setup.game_id, p1.token, "attack", target_player_id=p2.player_id).status_code == 200

    p1_ap_before = int(_get_self_state(api_client, setup.game_id, p1)["ap"])
    resp = api_client.act(setup.game_id, p1.token, "give_ap", target_player_id=p2.player_id)
    _assert_rule_error(resp, "TARGET_DEAD")

    assert int(_get_self_state(api_client, setup.game_id, p1)["ap"]) == p1_ap_before
    assert int(_get_self_state(api_client, setup.game_id, p2)["ap"]) == 0


@pytest.mark.tier2
def test_f09_t2_give_ap_unknown_target_and_empty_cell_rejected(api_client: ApiClient) -> None:
    """F9 | Tier 2 | Boundary Value Analysis (give_ap to unknown ID, OOB coords, empty cell rejected) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=50)
    giver = setup.host
    target = setup.players[1]
    _place_pair_at_offset(api_client, setup, giver, target, dx=1, dy=0)

    giver_ap_before = int(_get_self_state(api_client, setup.game_id, giver)["ap"])
    target_ap_before = int(_get_self_state(api_client, setup.game_id, target)["ap"])

    unknown_id = api_client.act(
        setup.game_id, giver.token, "give_ap", target_player_id="nonexistent-recipient"
    )
    _assert_rule_error(unknown_id, "UNKNOWN_TARGET")

    for oob_x, oob_y in ((-1, 0), (setup.grid_size, 0), (0, -1), (0, setup.grid_size)):
        oob_resp = api_client.act(
            setup.game_id, giver.token, "give_ap", target_x=oob_x, target_y=oob_y
        )
        _assert_rule_error(oob_resp, "UNKNOWN_TARGET")

    empty_resp = api_client.act(setup.game_id, giver.token, "give_ap", target_x=2, target_y=0)
    _assert_rule_error(empty_resp, "UNKNOWN_TARGET")

    assert int(_get_self_state(api_client, setup.game_id, giver)["ap"]) == giver_ap_before
    assert int(_get_self_state(api_client, setup.game_id, target)["ap"]) == target_ap_before


@pytest.mark.tier2
def test_f09_t2_give_ap_1_to_0_boundary_and_0_ap_recipient_recovery(
    api_client: ApiClient,
) -> None:
    """F9 | Tier 2 | Boundary Value Analysis (giver 1->0 AP boundary & 0 AP recipient recovery) | R2, R3, AC3, AC4."""
    setup = setup_active_game(api_client, player_count=3, starting_points=50)
    giver = setup.host
    recipient = setup.players[1]
    bystander = setup.players[2]
    _position_players(
        api_client,
        setup,
        [(recipient, (0, 0)), (giver, (2, 2)), (bystander, (5, 2))],
    )

    _drain_ap_to_exact(api_client, setup, recipient, desired_ap=0)
    _drain_ap_to_exact(api_client, setup, giver, desired_ap=1, parity_partner=bystander)

    blocked_move = api_client.act(setup.game_id, recipient.token, "move", target_x=0, target_y=1)
    _assert_rule_error(blocked_move, "INSUFFICIENT_AP")
    rec_pre = _get_self_state(api_client, setup.game_id, recipient)
    assert rec_pre["status"] == "alive"
    assert int(rec_pre["ap"]) == 0
    assert (int(rec_pre["x"]), int(rec_pre["y"])) == (0, 0)

    gift_resp = api_client.act(
        setup.game_id, giver.token, "give_ap", target_player_id=recipient.player_id
    )
    assert gift_resp.status_code == 200
    assert int(_extract_self_state(gift_resp.json())["ap"]) == 0
    assert int(_get_self_state(api_client, setup.game_id, recipient)["ap"]) == 1

    giver_blocked = api_client.act(setup.game_id, giver.token, "move", target_x=2, target_y=1)
    _assert_rule_error(giver_blocked, "INSUFFICIENT_AP")

    rec_move = api_client.act(setup.game_id, recipient.token, "move", target_x=0, target_y=1)
    assert rec_move.status_code == 200
    rec_post = _extract_self_state(rec_move.json())
    assert int(rec_post["ap"]) == 0
    assert (int(rec_post["x"]), int(rec_post["y"])) == (0, 1)

    rec_view = api_client.get_game(setup.game_id, token=recipient.token).json()
    assert_fog_of_war_redacted(
        rec_view,
        viewer_id=recipient.player_id,
        known_opponent_ids=[giver.player_id, bystander.player_id],
    )
