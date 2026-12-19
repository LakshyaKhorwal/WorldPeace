"""Tier 1 Category-Partition opaque-box E2E tests for Features F4-F9.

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


def _find_player(players: list[dict[str, Any]], player_id: str) -> dict[str, Any]:
    """Find a player entry by player_id in a public player list."""
    for player in players:
        if player.get("player_id") == player_id:
            return player
    raise AssertionError(f"Player {player_id!r} not found in players list: {players!r}")


def _player_pos(payload: dict[str, Any], player_id: str) -> tuple[int, int] | None:
    """Return (x, y) coordinates of player_id from a game/action payload, or None."""
    players = _extract_players(payload)
    for player in players:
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
    assert resp.status_code == 200, f"GET /api/games/{game_id} failed: {resp.status_code} {resp.text}"
    return _extract_self_state(resp.json())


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
    all_player_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch current board positions, BFS-navigate player_creds to goal, and return view JSON."""
    state_resp = client.get_game(game_id, token=player_creds.token)
    assert state_resp.status_code == 200, f"GET game failed: {state_resp.status_code} {state_resp.text}"
    body = state_resp.json()
    grid_size = int(body["grid_size"])
    players = _extract_players(body)
    start = _player_pos(body, player_creds.player_id)
    assert start is not None, f"Player {player_creds.player_id!r} has no board coordinates."

    relevant_ids = set(all_player_ids) if all_player_ids is not None else None
    blocked: set[tuple[int, int]] = set()
    for p in players:
        pid = p.get("player_id")
        if pid == player_creds.player_id:
            continue
        if relevant_ids is not None and pid not in relevant_ids:
            continue
        if _is_alive(p) and p.get("x") is not None and p.get("y") is not None:
            blocked.add((int(p["x"]), int(p["y"])))

    path = _bfs_path(start, goal, grid_size, blocked)
    assert path is not None, f"No BFS path from {start} to {goal} avoiding {blocked}"
    _walk_path(client, game_id, player_creds, path)

    final_resp = client.get_game(game_id, token=player_creds.token)
    assert final_resp.status_code == 200
    return final_resp.json()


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

            # If another player currently sits on goal, vacate goal to a safe temp cell first.
            occupant_id = next(
                (pid for pid, pos in positions.items() if pid != player.player_id and pos == goal),
                None,
            )
            if occupant_id is not None:
                occ_creds = creds_by_id[occupant_id]
                temp_path = _find_reachable_free_cell(
                    positions[occupant_id],
                    grid_size,
                    occupied=set(positions.values()),
                    reserved=goal_cells,
                )
                assert temp_path is not None, (
                    f"Unable to vacate {goal} occupied by {occupant_id}; positions={positions}"
                )
                _walk_path(client, game_id, occ_creds, temp_path)
                positions[occupant_id] = temp_path[-1]

            blocked = {pos for pid, pos in positions.items() if pid != player.player_id}
            path = _bfs_path(cur, goal, grid_size, blocked)
            if path is None:
                # Unbox by moving an adjacent blocking player aside.
                cx, cy = cur
                adj = {(cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)}
                blocker_id = next(
                    (pid for pid, pos in positions.items() if pid != player.player_id and pos in adj),
                    None,
                )
                assert blocker_id is not None, f"Player {player.name} stuck at {cur} with {positions}"
                blk_path = _find_reachable_free_cell(
                    positions[blocker_id],
                    grid_size,
                    occupied=set(positions.values()),
                    reserved=goal_cells,
                )
                assert blk_path is not None, f"Blocker {blocker_id} cannot move aside from {positions}"
                _walk_path(client, game_id, creds_by_id[blocker_id], blk_path)
                positions[blocker_id] = blk_path[-1]
                blocked = {pos for pid, pos in positions.items() if pid != player.player_id}
                path = _bfs_path(cur, goal, grid_size, blocked)

            assert path is not None, f"No path for {player.name} from {cur} to {goal} ({positions})"
            _walk_path(client, game_id, player, path)
            positions[player.player_id] = goal

    raise AssertionError(f"Failed to converge positions to {assignments}; current={positions}")


def _position_pair(
    client: ApiClient,
    setup: ActiveGameSetup,
    actor: PlayerCreds,
    target: PlayerCreds,
    actor_pos: tuple[int, int],
    target_pos: tuple[int, int] = (0, 0),
) -> dict[str, tuple[int, int]]:
    """Position target at target_pos and actor at actor_pos via opaque-box BFS."""
    return _position_players(client, setup, [(target, target_pos), (actor, actor_pos)])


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
    raise AssertionError(f"No empty orthogonal neighbor around {(px, py)} on {grid_size}x{grid_size}")


def _spend_down_ap(
    client: ApiClient,
    setup: ActiveGameSetup,
    player: PlayerCreds,
    target_ap: int,
    *,
    parity_partner: PlayerCreds | None = None,
) -> dict[str, Any]:
    """Spend player's AP down to exact target_ap without changing their final coordinates."""
    self_state = _get_self_state(client, setup.game_id, player)
    cur_ap = int(self_state["ap"])
    px, py = int(self_state["x"]), int(self_state["y"])
    assert cur_ap >= target_ap, f"{player.name} has {cur_ap} AP < target {target_ap} AP"

    if (cur_ap - target_ap) % 2 == 1:
        assert parity_partner is not None, (
            f"Odd AP delta ({cur_ap} -> {target_ap}) requires an in-range parity_partner"
        )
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

    if cur_ap > target_ap:
        nx, ny = _find_empty_orthogonal_neighbor(client, setup.game_id, player)
        cycles = (cur_ap - target_ap) // 2
        for _ in range(cycles):
            r1 = client.act(setup.game_id, player.token, "move", target_x=nx, target_y=ny)
            assert r1.status_code == 200, f"Spend-down step out failed: {r1.text}"
            r2 = client.act(setup.game_id, player.token, "move", target_x=px, target_y=py)
            assert r2.status_code == 200, f"Spend-down step back failed: {r2.text}"

    final_state = _get_self_state(client, setup.game_id, player)
    assert int(final_state["ap"]) == target_ap
    assert (int(final_state["x"]), int(final_state["y"])) == (px, py)
    return final_state


def _assert_rule_error(
    resp: Any,
    expected_code: str,
    allowed_statuses: tuple[int, ...] = (400, 409),
) -> dict[str, Any]:
    """Assert HTTP 400/409 rule rejection with canonical RuleViolation error code."""
    assert resp.status_code in allowed_statuses, (
        f"Expected status in {allowed_statuses} with code {expected_code!r}, "
        f"got {resp.status_code}: {resp.text}"
    )
    body = resp.json()
    assert body.get("code") == expected_code, f"Expected code {expected_code!r}, got {body!r}"
    return body


# =============================================================================
# Feature F4: Dynamic n x n Tilespace & Random Spawn (R2, AC2)
# =============================================================================


@pytest.mark.tier1
def test_f04_t1_grid_scales_2_players_to_6x6(api_client: ApiClient) -> None:
    """F4 | Tier 1 | Category-Partition (P=2 min active players) | R2, AC2."""
    setup = setup_active_game(api_client, player_count=2)
    expected_n = expected_grid_size(2)
    assert expected_n == 6
    assert setup.grid_size == expected_n

    for player in setup.players:
        resp = api_client.get_game(setup.game_id, token=player.token)
        assert resp.status_code == 200
        body = resp.json()
        assert body["grid_size"] == 6
        players = _extract_players(body)
        assert len(players) == 2
        for entry in players:
            assert _is_alive(entry)
            assert 0 <= int(entry["x"]) < 6
            assert 0 <= int(entry["y"]) < 6


@pytest.mark.tier1
def test_f04_t1_grid_scales_exact_squares_4_and_9_players(api_client: ApiClient) -> None:
    """F4 | Tier 1 | Category-Partition (exact square roots P=4, P=9) | R2, AC2."""
    setup_4 = setup_active_game(api_client, player_count=4)
    assert setup_4.grid_size == expected_grid_size(4) == 8
    for p in _extract_players(setup_4.views[setup_4.host.player_id]):
        assert 0 <= int(p["x"]) < 8 and 0 <= int(p["y"]) < 8

    setup_9 = setup_active_game(api_client, player_count=9)
    assert setup_9.grid_size == expected_grid_size(9) == 12
    players_9 = _extract_players(setup_9.views[setup_9.host.player_id])
    assert len(players_9) == 9
    for p in players_9:
        assert 0 <= int(p["x"]) < 12 and 0 <= int(p["y"]) < 12


@pytest.mark.tier1
def test_f04_t1_grid_scales_14_players_to_15x15(api_client: ApiClient) -> None:
    """F4 | Tier 1 | Category-Partition (video scale P=14 -> 15x15) | R2, AC2."""
    setup = setup_active_game(api_client, player_count=14)
    assert setup.grid_size == expected_grid_size(14) == 15

    players = _extract_players(setup.views[setup.host.player_id])
    assert len(players) == 14
    countries = {p["country_code"] for p in players}
    coords = {(int(p["x"]), int(p["y"])) for p in players}
    assert len(countries) == 14
    assert len(coords) == 14
    assert all(0 <= x < 15 and 0 <= y < 15 for x, y in coords)


@pytest.mark.tier1
def test_f04_t1_spawns_are_unique_in_bounds_with_initial_stats(api_client: ApiClient) -> None:
    """F4 | Tier 1 | Category-Partition (unique spawn coords & initial stats P=6) | R2, AC2."""
    setup = setup_active_game(api_client, player_count=6, starting_points=4)
    assert setup.grid_size == expected_grid_size(6) == 10

    public_players = _extract_players(setup.views[setup.host.player_id])
    assert len(public_players) == 6
    coords = {(int(p["x"]), int(p["y"])) for p in public_players}
    assert len(coords) == 6
    assert all(0 <= x < 10 and 0 <= y < 10 for x, y in coords)

    for player in setup.players:
        self_state = _extract_self_state(setup.views[player.player_id])
        assert int(self_state["hearts"]) == 3
        assert int(self_state["range"]) == 3
        assert int(self_state["ap"]) == 4
        assert _is_alive(self_state)


@pytest.mark.tier1
def test_f04_t1_spawns_are_randomly_distributed_across_games(api_client: ApiClient) -> None:
    """F4 | Tier 1 | Category-Partition (random spawn distribution across games) | R2, AC2."""
    observed_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    for _ in range(5):
        setup = setup_active_game(api_client, player_count=2, starting_points=1)
        assert setup.grid_size == 6
        host_pos = _player_pos(setup.views[setup.host.player_id], setup.host.player_id)
        p2_pos = _player_pos(setup.views[setup.host.player_id], setup.players[1].player_id)
        assert host_pos is not None and p2_pos is not None
        assert host_pos != p2_pos
        assert 0 <= host_pos[0] < 6 and 0 <= host_pos[1] < 6
        assert 0 <= p2_pos[0] < 6 and 0 <= p2_pos[1] < 6
        observed_pairs.add((host_pos, p2_pos))

    assert len(observed_pairs) >= 2


# =============================================================================
# Feature F5: Euclidean Range / Vicinity Calculator (R2, AC3)
# =============================================================================


@pytest.mark.tier1
def test_f05_t1_default_range_cardinal_radius_3_in_vicinity(api_client: ApiClient) -> None:
    """F5 | Tier 1 | Category-Partition (cardinal boundary d^2=9 <= 9 at R=3) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    target = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=target, actor_pos=(3, 0))

    assert euclidean_distance_sq((3, 0), (0, 0)) == 9
    assert in_euclidean_vicinity((3, 0), (0, 0), 3) is True

    target_before = _get_self_state(api_client, setup.game_id, target)
    atk_resp = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert atk_resp.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == int(target_before["hearts"]) - 1

    give_resp = api_client.act(setup.game_id, actor.token, "give_ap", target_player_id=target.player_id)
    assert give_resp.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["ap"]) == int(target_before["ap"]) + 1


@pytest.mark.tier1
def test_f05_t1_default_range_diagonal_2_2_in_vicinity(api_client: ApiClient) -> None:
    """F5 | Tier 1 | Category-Partition (diagonal boundary d^2=8 <= 9 at R=3) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    target = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=target, actor_pos=(2, 2))

    assert euclidean_distance_sq((2, 2), (0, 0)) == 8
    assert in_euclidean_vicinity((2, 2), (0, 0), 3) is True

    target_before = _get_self_state(api_client, setup.game_id, target)
    atk_resp = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert atk_resp.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2

    give_resp = api_client.act(setup.game_id, actor.token, "give_ap", target_player_id=target.player_id)
    assert give_resp.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["ap"]) == int(target_before["ap"]) + 1


@pytest.mark.tier1
def test_f05_t1_default_range_excludes_3_1_knight_plus_tile(api_client: ApiClient) -> None:
    """F5 | Tier 1 | Category-Partition (outside disk d^2=10 > 9 at R=3) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    target = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=target, actor_pos=(3, 1))

    assert euclidean_distance_sq((3, 1), (0, 0)) == 10
    assert in_euclidean_vicinity((3, 1), (0, 0), 3) is False

    actor_before = _get_self_state(api_client, setup.game_id, actor)
    target_before = _get_self_state(api_client, setup.game_id, target)

    atk_resp = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    _assert_rule_error(atk_resp, "OUT_OF_RANGE")

    give_resp = api_client.act(setup.game_id, actor.token, "give_ap", target_player_id=target.player_id)
    _assert_rule_error(give_resp, "OUT_OF_RANGE")

    actor_after = _get_self_state(api_client, setup.game_id, actor)
    target_after = _get_self_state(api_client, setup.game_id, target)
    assert actor_after["ap"] == actor_before["ap"]
    assert target_after["hearts"] == target_before["hearts"]
    assert target_after["ap"] == target_before["ap"]


@pytest.mark.tier1
def test_f05_t1_extended_range_4_includes_3_1_and_4_0(api_client: ApiClient) -> None:
    """F5 | Tier 1 | Category-Partition (extended range R=4 includes d^2=10, 16) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    target = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=target, actor_pos=(4, 0))

    assert euclidean_distance_sq((4, 0), (0, 0)) == 16
    assert in_euclidean_vicinity((4, 0), (0, 0), 3) is False
    assert in_euclidean_vicinity((4, 0), (0, 0), 4) is True

    _assert_rule_error(
        api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id),
        "OUT_OF_RANGE",
    )

    ext_resp = api_client.act(setup.game_id, actor.token, "extend_range")
    assert ext_resp.status_code == 200
    assert int(_extract_self_state(ext_resp.json())["range"]) == 4

    atk_resp = api_client.act(setup.game_id, actor.token, "attack", target_player_id=target.player_id)
    assert atk_resp.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["hearts"]) == 2

    target_ap_before = int(_get_self_state(api_client, setup.game_id, target)["ap"])
    _move_player_to(api_client, setup.game_id, actor, (3, 1))
    assert in_euclidean_vicinity((3, 1), (0, 0), 4) is True
    give_resp = api_client.act(setup.game_id, actor.token, "give_ap", target_player_id=target.player_id)
    assert give_resp.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, target)["ap"]) == target_ap_before + 1


@pytest.mark.tier1
def test_f05_t1_vicinity_check_uses_actors_own_range_asymmetrically(api_client: ApiClient) -> None:
    """F5 | Tier 1 | Category-Partition (asymmetric radii R_A=4 vs R_B=3 at d^2=10) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor_a = setup.host
    actor_b = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor_a, target=actor_b, actor_pos=(3, 1))

    ext_resp = api_client.act(setup.game_id, actor_a.token, "extend_range")
    assert ext_resp.status_code == 200

    a_hits_b = api_client.act(setup.game_id, actor_a.token, "attack", target_player_id=actor_b.player_id)
    assert a_hits_b.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, actor_b)["hearts"]) == 2

    b_hits_a = api_client.act(setup.game_id, actor_b.token, "attack", target_player_id=actor_a.player_id)
    _assert_rule_error(b_hits_a, "OUT_OF_RANGE")
    assert int(_get_self_state(api_client, setup.game_id, actor_a)["hearts"]) == 3


# =============================================================================
# Feature F6: Move Action (-1 AP) (R2, R4, AC3, AC8)
# =============================================================================


@pytest.mark.tier1
def test_f06_t1_move_four_orthogonal_directions_updates_coords_and_ap(api_client: ApiClient) -> None:
    """F6 | Tier 1 | Category-Partition (4 cardinal steps (+-1,0),(0,+-1)) | R2, R4, AC3, AC8."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    other = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=other, actor_pos=(2, 2))

    ap_before = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    steps = [(2, 1), (3, 1), (3, 2), (2, 2)]

    for idx, (nx, ny) in enumerate(steps, start=1):
        resp = api_client.act(setup.game_id, actor.token, "move", target_x=nx, target_y=ny)
        assert resp.status_code == 200
        body = resp.json()
        event = body.get("event", {})
        assert event.get("type") == "move"
        assert event.get("player_id") == actor.player_id
        assert event.get("x") == nx
        assert event.get("y") == ny

        self_state = _extract_self_state(body)
        assert int(self_state["x"]) == nx
        assert int(self_state["y"]) == ny
        assert int(self_state["ap"]) == ap_before - idx


@pytest.mark.tier1
def test_f06_t1_move_onto_grid_corners_and_edges_succeeds(api_client: ApiClient) -> None:
    """F6 | Tier 1 | Category-Partition (grid boundary corners and edges) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    other = setup.players[1]
    _position_players(client=api_client, setup=setup, assignments=[(other, (2, 2)), (actor, (0, 0))])

    body_tl = api_client.get_game(setup.game_id, token=actor.token).json()
    assert (int(_extract_self_state(body_tl)["x"]), int(_extract_self_state(body_tl)["y"])) == (0, 0)
    assert _player_pos(body_tl, actor.player_id) == (0, 0)

    _move_player_to(api_client, setup.game_id, actor, (5, 5))
    body_br = api_client.get_game(setup.game_id, token=actor.token).json()
    assert (int(_extract_self_state(body_br)["x"]), int(_extract_self_state(body_br)["y"])) == (5, 5)
    assert _player_pos(body_br, actor.player_id) == (5, 5)


@pytest.mark.tier1
def test_f06_t1_move_onto_vacated_eliminated_player_tile(api_client: ApiClient) -> None:
    """F6 | Tier 1 | Category-Partition (tile vacated by eliminated player) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=3, starting_points=40)
    p1 = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]
    _position_players(
        client=api_client,
        setup=setup,
        assignments=[(p2, (2, 2)), (p1, (2, 1)), (p3, (5, 5))],
    )

    for _ in range(3):
        hit = api_client.act(setup.game_id, p1.token, "attack", target_player_id=p2.player_id)
        assert hit.status_code == 200

    move_resp = api_client.act(setup.game_id, p1.token, "move", target_x=2, target_y=2)
    assert move_resp.status_code == 200
    self_state = _extract_self_state(move_resp.json())
    assert (int(self_state["x"]), int(self_state["y"])) == (2, 2)


@pytest.mark.tier1
def test_f06_t1_move_rejects_diagonal_multistep_and_stationary(api_client: ApiClient) -> None:
    """F6 | Tier 1 | Category-Partition (diagonal, multi-step, zero-step moves) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    other = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=other, actor_pos=(2, 2))

    before = _get_self_state(api_client, setup.game_id, actor)
    for tx, ty in ((3, 3), (4, 2), (2, 2)):
        resp = api_client.act(setup.game_id, actor.token, "move", target_x=tx, target_y=ty)
        _assert_rule_error(resp, "INVALID_MOVE")

    after = _get_self_state(api_client, setup.game_id, actor)
    assert (int(after["x"]), int(after["y"])) == (2, 2)
    assert int(after["ap"]) == int(before["ap"])


@pytest.mark.tier1
def test_f06_t1_move_rejects_occupied_alive_tile(api_client: ApiClient) -> None:
    """F6 | Tier 1 | Category-Partition (collision with alive occupant) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    other = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=other, actor_pos=(1, 0))

    before = _get_self_state(api_client, setup.game_id, actor)
    resp = api_client.act(setup.game_id, actor.token, "move", target_x=0, target_y=0)
    _assert_rule_error(resp, "INVALID_MOVE")

    after = _get_self_state(api_client, setup.game_id, actor)
    assert (int(after["x"]), int(after["y"])) == (1, 0)
    assert int(after["ap"]) == int(before["ap"])


# =============================================================================
# Feature F7: Extend Range Action (-2 AP) (R2, AC3, AC8)
# =============================================================================


@pytest.mark.tier1
def test_f07_t1_extend_range_increments_3_to_4_costs_2_ap(api_client: ApiClient) -> None:
    """F7 | Tier 1 | Category-Partition (single upgrade 3 -> 4 costing 2 AP) | R2, AC3, AC8."""
    setup = setup_active_game(api_client, player_count=2, starting_points=2)
    resp = api_client.act(setup.game_id, setup.host.token, "extend_range")
    assert resp.status_code == 200

    body = resp.json()
    assert body.get("event", {}).get("type") == "state_updated"
    self_state = _extract_self_state(body)
    assert int(self_state["range"]) == 4
    assert int(self_state["ap"]) == 0


@pytest.mark.tier1
def test_f07_t1_extend_range_stacks_consecutively(api_client: ApiClient) -> None:
    """F7 | Tier 1 | Category-Partition (stackable upgrades 3 -> 4 -> 5) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=4)

    r1 = api_client.act(setup.game_id, setup.host.token, "extend_range")
    assert r1.status_code == 200
    s1 = _extract_self_state(r1.json())
    assert int(s1["range"]) == 4 and int(s1["ap"]) == 2

    r2 = api_client.act(setup.game_id, setup.host.token, "extend_range")
    assert r2.status_code == 200
    s2 = _extract_self_state(r2.json())
    assert int(s2["range"]) == 5 and int(s2["ap"]) == 0


@pytest.mark.tier1
def test_f07_t1_extend_range_persists_across_moves_and_session_tick(api_client: ApiClient) -> None:
    """F7 | Tier 1 | Category-Partition (permanence across moves and 24h session tick) | R2, R3, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=3)
    actor = setup.host

    ext_resp = api_client.act(setup.game_id, actor.token, "extend_range")
    assert ext_resp.status_code == 200
    assert int(_extract_self_state(ext_resp.json())["range"]) == 4

    nx, ny = _find_empty_orthogonal_neighbor(api_client, setup.game_id, actor)
    move_resp = api_client.act(setup.game_id, actor.token, "move", target_x=nx, target_y=ny)
    assert move_resp.status_code == 200
    assert int(_extract_self_state(move_resp.json())["ap"]) == 0

    tick_resp = api_client.advance_session(setup.game_id, host_token=setup.host.token)
    assert tick_resp.status_code == 200

    after = _get_self_state(api_client, setup.game_id, actor)
    assert int(after["range"]) == 4
    assert int(after["ap"]) == 1


@pytest.mark.tier1
def test_f07_t1_extend_range_hidden_from_opponents_by_fog_of_war(api_client: ApiClient) -> None:
    """F7 | Tier 1 | Category-Partition (Fog-of-War opacity of extend_range) | R1, R2, AC6."""
    setup = setup_active_game(api_client, player_count=2, starting_points=2)
    host = setup.host
    opponent = setup.players[1]

    ext_resp = api_client.act(setup.game_id, host.token, "extend_range")
    assert ext_resp.status_code == 200
    assert ext_resp.json().get("event", {}).get("type") == "state_updated"

    opp_body = api_client.get_game(setup.game_id, token=opponent.token).json()
    assert_fog_of_war_redacted(
        opp_body,
        viewer_id=opponent.player_id,
        known_opponent_ids=[host.player_id],
    )
    host_pub = _find_player(_extract_players(opp_body), host.player_id)
    assert "range" not in host_pub
    assert int(_extract_self_state(opp_body)["range"]) == 3


@pytest.mark.tier1
def test_f07_t1_extend_range_rejected_with_insufficient_ap(api_client: ApiClient) -> None:
    """F7 | Tier 1 | Category-Partition (insufficient AP: 1 AP and 0 AP) | R2, R3, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=1)
    actor = setup.host

    r1 = api_client.act(setup.game_id, actor.token, "extend_range")
    _assert_rule_error(r1, "INSUFFICIENT_AP")
    s1 = _get_self_state(api_client, setup.game_id, actor)
    assert int(s1["ap"]) == 1 and int(s1["range"]) == 3

    nx, ny = _find_empty_orthogonal_neighbor(api_client, setup.game_id, actor)
    mv = api_client.act(setup.game_id, actor.token, "move", target_x=nx, target_y=ny)
    assert mv.status_code == 200

    r0 = api_client.act(setup.game_id, actor.token, "extend_range")
    _assert_rule_error(r0, "INSUFFICIENT_AP")
    s0 = _get_self_state(api_client, setup.game_id, actor)
    assert int(s0["ap"]) == 0 and int(s0["range"]) == 3


# =============================================================================
# Feature F8: Attack Action (-1 AP) (R2, AC3, AC8)
# =============================================================================


@pytest.mark.tier1
def test_f08_t1_attack_by_player_id_reduces_hearts_and_hides_attacker(api_client: ApiClient) -> None:
    """F8 | Tier 1 | Category-Partition (non-lethal attack by ID + FoW anonymity) | R2, AC3, AC8."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    victim = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=victim, actor_pos=(2, 0))

    ap_before = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    resp = api_client.act(setup.game_id, actor.token, "attack", target_player_id=victim.player_id)
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("event", {}).get("type") == "state_updated"
    assert int(_extract_self_state(body)["ap"]) == ap_before - 1

    victim_resp = api_client.get_game(setup.game_id, token=victim.token)
    assert victim_resp.status_code == 200
    victim_body = victim_resp.json()
    assert_fog_of_war_redacted(
        victim_body,
        viewer_id=victim.player_id,
        known_opponent_ids=[actor.player_id],
    )
    victim_view = _extract_view(victim_body)
    victim_self = _extract_self_state(victim_body)
    assert int(victim_self["hearts"]) == 2

    notices = victim_view.get("private_notices") or []
    damage_notices = [n for n in notices if n.get("kind") in {"damage_received", "damage_taken"}]
    assert len(damage_notices) >= 1
    assert all(n.get("from_player_id") is None for n in damage_notices)


@pytest.mark.tier1
def test_f08_t1_attack_by_coordinates_resolves_occupant(api_client: ApiClient) -> None:
    """F8 | Tier 1 | Category-Partition (non-lethal attack by (target_x, target_y)) | R2, AC3, AC8."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    victim = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=victim, actor_pos=(1, 1))

    ap_before = int(_get_self_state(api_client, setup.game_id, actor)["ap"])
    resp = api_client.act(setup.game_id, actor.token, "attack", target_x=0, target_y=0)
    assert resp.status_code == 200
    assert int(_extract_self_state(resp.json())["ap"]) == ap_before - 1
    assert int(_get_self_state(api_client, setup.game_id, victim)["hearts"]) == 2


@pytest.mark.tier1
def test_f08_t1_attack_with_matching_id_and_coordinates_succeeds(api_client: ApiClient) -> None:
    """F8 | Tier 1 | Category-Partition (attack with matching ID and coords) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    victim = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=victim, actor_pos=(0, 3))

    resp = api_client.act(
        setup.game_id,
        actor.token,
        "attack",
        target_player_id=victim.player_id,
        target_x=0,
        target_y=0,
    )
    assert resp.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, victim)["hearts"]) == 2


@pytest.mark.tier1
def test_f08_t1_attack_allows_betrayal_after_ap_gift(api_client: ApiClient) -> None:
    """F8 | Tier 1 | Category-Partition (informal alliances / no friendly-fire lock) | R2, AC1, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    ally = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=ally, actor_pos=(2, 1))

    ally_ap_before = int(_get_self_state(api_client, setup.game_id, ally)["ap"])
    gift = api_client.act(setup.game_id, actor.token, "give_ap", target_player_id=ally.player_id)
    assert gift.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, ally)["ap"]) == ally_ap_before + 1

    betray = api_client.act(setup.game_id, actor.token, "attack", target_player_id=ally.player_id)
    assert betray.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, ally)["hearts"]) == 2


@pytest.mark.tier1
def test_f08_t1_attack_third_hit_eliminates_and_finishes_two_player_game(api_client: ApiClient) -> None:
    """F8 | Tier 1 | Category-Partition (lethal 3rd hit -> elimination & victory) | R2, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    actor = setup.host
    victim = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=actor, target=victim, actor_pos=(1, 0))

    h1 = api_client.act(setup.game_id, actor.token, "attack", target_player_id=victim.player_id)
    assert h1.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, victim)["hearts"]) == 2

    h2 = api_client.act(setup.game_id, actor.token, "attack", target_player_id=victim.player_id)
    assert h2.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, victim)["hearts"]) == 1

    h3 = api_client.act(setup.game_id, actor.token, "attack", target_player_id=victim.player_id)
    assert h3.status_code == 200
    h3_body = h3.json()
    event = h3_body.get("event", {})
    assert event.get("type") == "elimination"
    assert event.get("victim_id") == victim.player_id
    assert event.get("killer_id") == actor.player_id
    assert event.get("winner_id") == actor.player_id

    victim_resp = api_client.get_game(setup.game_id, token=victim.token)
    assert victim_resp.status_code == 200
    victim_body = victim_resp.json()
    victim_view = _extract_view(victim_body)
    victim_self = _extract_self_state(victim_body)
    assert (victim_body.get("status") or victim_view.get("status")) == "finished"
    assert victim_view.get("winner_id") == actor.player_id
    assert victim_self.get("status") == "eliminated"
    assert int(victim_self["hearts"]) == 0
    assert victim_self.get("x") is None and victim_self.get("y") is None
    assert victim_self.get("killed_by_id") == actor.player_id


# =============================================================================
# Feature F9: Give AP Action (-1 AP) (R2, R3, AC3, AC8)
# =============================================================================


@pytest.mark.tier1
def test_f09_t1_give_ap_transfers_1_to_1_with_private_notice(api_client: ApiClient) -> None:
    """F9 | Tier 1 | Category-Partition (1:1 transfer by ID + private notice + FoW) | R2, R3, AC3, AC8."""
    setup = setup_active_game(api_client, player_count=3, starting_points=40)
    giver = setup.host
    receiver = setup.players[1]
    observer = setup.players[2]
    _position_players(
        client=api_client,
        setup=setup,
        assignments=[(receiver, (0, 0)), (giver, (2, 2)), (observer, (6, 6))],
    )

    giver_ap_before = int(_get_self_state(api_client, setup.game_id, giver)["ap"])
    recv_ap_before = int(_get_self_state(api_client, setup.game_id, receiver)["ap"])

    resp = api_client.act(setup.game_id, giver.token, "give_ap", target_player_id=receiver.player_id)
    assert resp.status_code == 200
    assert int(_extract_self_state(resp.json())["ap"]) == giver_ap_before - 1

    recv_body = api_client.get_game(setup.game_id, token=receiver.token).json()
    recv_view = _extract_view(recv_body)
    recv_self = _extract_self_state(recv_body)
    assert int(recv_self["ap"]) == recv_ap_before + 1
    notices = recv_view.get("private_notices") or []
    assert any(
        n.get("kind") == "ap_received" and n.get("from_player_id") == giver.player_id
        for n in notices
    )

    obs_body = api_client.get_game(setup.game_id, token=observer.token).json()
    assert_fog_of_war_redacted(
        obs_body,
        viewer_id=observer.player_id,
        known_opponent_ids=[giver.player_id, receiver.player_id],
    )
    assert (_extract_view(obs_body).get("private_notices") or []) == []


@pytest.mark.tier1
def test_f09_t1_give_ap_by_coordinates_resolves_occupant(api_client: ApiClient) -> None:
    """F9 | Tier 1 | Category-Partition (1:1 transfer by (target_x, target_y)) | R2, R3, AC3."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    giver = setup.host
    receiver = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=giver, target=receiver, actor_pos=(3, 0))

    giver_ap_before = int(_get_self_state(api_client, setup.game_id, giver)["ap"])
    recv_ap_before = int(_get_self_state(api_client, setup.game_id, receiver)["ap"])

    resp = api_client.act(setup.game_id, giver.token, "give_ap", target_x=0, target_y=0)
    assert resp.status_code == 200
    assert int(_extract_self_state(resp.json())["ap"]) == giver_ap_before - 1
    assert int(_get_self_state(api_client, setup.game_id, receiver)["ap"]) == recv_ap_before + 1


@pytest.mark.tier1
def test_f09_t1_give_ap_supports_multi_hop_daisy_chain(api_client: ApiClient) -> None:
    """F9 | Tier 1 | Category-Partition (multi-hop daisy-chain A -> B -> C) | R2, R3, AC3."""
    setup = setup_active_game(api_client, player_count=3, starting_points=50)
    player_a = setup.host
    player_b = setup.players[1]
    player_c = setup.players[2]
    _position_players(
        client=api_client,
        setup=setup,
        assignments=[(player_a, (0, 0)), (player_b, (3, 0)), (player_c, (6, 0))],
    )

    _spend_down_ap(api_client, setup, player_c, 0, parity_partner=player_b)
    _spend_down_ap(api_client, setup, player_b, 0, parity_partner=player_a)
    assert int(_get_self_state(api_client, setup.game_id, player_a)["ap"]) >= 1

    hop1 = api_client.act(setup.game_id, player_a.token, "give_ap", target_player_id=player_b.player_id)
    assert hop1.status_code == 200
    assert int(_get_self_state(api_client, setup.game_id, player_b)["ap"]) == 1

    hop2 = api_client.act(setup.game_id, player_b.token, "give_ap", target_player_id=player_c.player_id)
    assert hop2.status_code == 200
    assert int(_extract_self_state(hop2.json())["ap"]) == 0
    assert int(_get_self_state(api_client, setup.game_id, player_c)["ap"]) == 1

    move_c = api_client.act(setup.game_id, player_c.token, "move", target_x=6, target_y=1)
    assert move_c.status_code == 200
    c_state = _extract_self_state(move_c.json())
    assert (int(c_state["x"]), int(c_state["y"])) == (6, 1)
    assert int(c_state["ap"]) == 0


@pytest.mark.tier1
def test_f09_t1_give_ap_revives_zero_ap_player_immediately(api_client: ApiClient) -> None:
    """F9 | Tier 1 | Category-Partition (zero-point persistence & immediate revival) | R2, R3, AC3, AC4."""
    setup = setup_active_game(api_client, player_count=2, starting_points=40)
    giver = setup.host
    zero_player = setup.players[1]
    _position_pair(client=api_client, setup=setup, actor=giver, target=zero_player, actor_pos=(3, 0))

    _spend_down_ap(api_client, setup, zero_player, 0, parity_partner=giver)
    zero_state = _get_self_state(api_client, setup.game_id, zero_player)
    assert int(zero_state["ap"]) == 0
    assert _is_alive(zero_state)

    blocked = api_client.act(setup.game_id, zero_player.token, "move", target_x=0, target_y=1)
    _assert_rule_error(blocked, "INSUFFICIENT_AP")
    still_alive = _get_self_state(api_client, setup.game_id, zero_player)
    assert _is_alive(still_alive)
    assert (int(still_alive["x"]), int(still_alive["y"])) == (0, 0)

    gift = api_client.act(setup.game_id, giver.token, "give_ap", target_player_id=zero_player.player_id)
    assert gift.status_code == 200

    revived_move = api_client.act(api_client_id := setup.game_id, zero_player.token, "move", target_x=0, target_y=1)
    assert revived_move.status_code == 200
    revived_state = _extract_self_state(revived_move.json())
    assert (int(revived_state["x"]), int(revived_state["y"])) == (0, 1)
    assert int(revived_state["ap"]) == 0


@pytest.mark.tier1
def test_f09_t1_give_ap_multiple_transfers_remain_fog_of_war_private(api_client: ApiClient) -> None:
    """F9 | Tier 1 | Category-Partition (multiple transfers + FoW opacity) | R1, R2, R3, AC6."""
    setup = setup_active_game(api_client, player_count=3, starting_points=40)
    giver = setup.host
    receiver = setup.players[1]
    observer = setup.players[2]
    _position_players(
        client=api_client,
        setup=setup,
        assignments=[(receiver, (0, 0)), (giver, (2, 0)), (observer, (6, 6))],
    )

    giver_ap_before = int(_get_self_state(api_client, setup.game_id, giver)["ap"])
    recv_ap_before = int(_get_self_state(api_client, setup.game_id, receiver)["ap"])

    for _ in range(3):
        resp = api_client.act(setup.game_id, giver.token, "give_ap", target_player_id=receiver.player_id)
        assert resp.status_code == 200

    assert int(_get_self_state(api_client, setup.game_id, giver)["ap"]) == giver_ap_before - 3
    assert int(_get_self_state(api_client, setup.game_id, receiver)["ap"]) == recv_ap_before + 3

    obs_body = api_client.get_game(setup.game_id, token=observer.token).json()
    assert_fog_of_war_redacted(
        obs_body,
        viewer_id=observer.player_id,
        known_opponent_ids=[giver.player_id, receiver.player_id],
    )
    assert (_extract_view(obs_body).get("private_notices") or []) == []
