"""Tier 3 Pairwise Combinatorial Cross-Feature E2E Tests (F1–F17).

Strictly opaque-box: ZERO imports from ``worldpeace.*``.
Collection-safe: ZERO top-level runtime imports from ``playwright``.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

import pytest

from tests.e2e.helpers.client import (
    ApiClient,
    PlayerCreds,
    WsSession,
    assert_fog_of_war_redacted,
    euclidean_distance_sq,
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
_VIDEO_COUNTRY_CODES = (
    "GG",
    "MN",
    "KG",
    "LK",
    "AZ",
    "NO",
    "IS",
    "MU",
    "CH",
    "SA",
    "GB",
    "VU",
    "RO",
    "BN",
    "KM",
    "LV",
    "TD",
)


# ---------------------------------------------------------------------------
# Local Opaque-Box View, BFS Pathing & UI Helpers
# ---------------------------------------------------------------------------


def _extract_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the PlayerGameView dictionary from REST or WebSocket payloads."""
    if isinstance(payload.get("self_view"), dict):
        return payload["self_view"]
    if isinstance(payload.get("view"), dict):
        return payload["view"]
    return payload


def _players_list(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract public player records from REST or WebSocket payloads."""
    view = _extract_view(payload)
    players = view.get("players")
    if isinstance(players, list):
        return players
    public_players = payload.get("players_public")
    if isinstance(public_players, list):
        return public_players
    return []


def _self_state(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract viewer's private ``self_state`` dictionary."""
    view = _extract_view(payload)
    state = view.get("self_state")
    if isinstance(state, dict):
        return state
    alt = view.get("self")
    if isinstance(alt, dict):
        return alt
    raise AssertionError(f"Missing self_state in payload: {sorted(payload.keys())}")


def _is_alive(player: dict[str, Any]) -> bool:
    """Return True when a public player record represents a living player."""
    return player.get("status") == "alive" or player.get("alive") is True


def _player_record(payload: dict[str, Any], player_id: str) -> dict[str, Any]:
    """Find a player entry by ``player_id``."""
    for entry in _players_list(payload):
        if entry.get("player_id") == player_id:
            return entry
    raise AssertionError(f"Player {player_id!r} not found in players list.")


def _player_pos(payload: dict[str, Any], player_id: str) -> tuple[int, int]:
    """Return integer ``(x, y)`` board coordinates of a living player."""
    rec = _player_record(payload, player_id)
    x, y = rec.get("x"), rec.get("y")
    assert x is not None and y is not None, f"Player {player_id!r} has no coordinates: {rec}"
    return (int(x), int(y))


def _occupied_tiles(
    payload: dict[str, Any],
    *,
    exclude_id: str | None = None,
) -> set[tuple[int, int]]:
    """Return all coordinates currently occupied by living players."""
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


def _ensure_ap(
    client: ApiClient,
    game_id: str,
    host_token: str,
    player: PlayerCreds,
    min_ap: int,
) -> int:
    """Advance session ticks via test clock until *player* holds at least *min_ap*."""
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
    """Walk *player* along shortest orthogonal BFS path until *goal_fn* holds."""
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
    """Move *attacker* into Euclidean range of *victim* and attack until eliminated."""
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


def _select_country_option(select_loc: Locator, country_code: str) -> None:
    """Select a country option by value code or label text."""
    options = select_loc.evaluate(
        """(el) => Array.from(el.options).map(o => ({value: o.value, text: o.textContent || ''}))"""
    )
    upper_code = country_code.strip().upper()
    for opt in options:
        if opt["value"].strip().upper() == upper_code:
            select_loc.select_option(value=opt["value"])
            return
    for opt in options:
        if upper_code in opt["text"].upper() and opt["value"]:
            select_loc.select_option(value=opt["value"])
            return
    raise AssertionError(f"Country {country_code!r} not found in <select>: {options[:10]}")


# ---------------------------------------------------------------------------
# Tier 3 Pairwise Combinatorial Tests (F1–F17)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
def test_f01_t3_auth_token_enforcement_with_actions_and_fow(
    api_client: ApiClient,
) -> None:
    """[F1 x F8 x F13] Enforce token authentication across REST actions and Fog of War.

    - Feature IDs: F1, F8, F13
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R1, R2, AC3, AC6
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=6)
    game_id = setup.game_id
    host, p2, p3 = setup.players
    all_ids = [p.player_id for p in setup.players]

    # Unauthenticated GET returns public board without self_view and passes FoW
    unauth_resp = api_client.get_game(game_id)
    assert unauth_resp.status_code == 200, unauth_resp.text
    unauth_json = unauth_resp.json()
    assert unauth_json.get("self_view") is None
    assert_fog_of_war_redacted(unauth_json, viewer_id="", known_opponent_ids=all_ids)
    seq_before = int(unauth_json["state_seq"])

    # Invalid / missing X-Player-Token rejected without mutating state_seq
    bad_tok_resp = api_client.act(game_id, "invalid-token-xyz", "extend_range")
    assert bad_tok_resp.status_code in {401, 403}
    missing_tok_resp = api_client._client.post(
        f"/api/games/{game_id}/actions",
        json={"action_type": "extend_range"},
    )
    assert missing_tok_resp.status_code in {401, 403}

    # P2 token supplying mismatched target_player_id (P3) + target coords (Host) rejected
    host_pos = _player_pos(unauth_json, host.player_id)
    mismatch_resp = api_client.act(
        game_id,
        p2.token,
        "attack",
        target_player_id=p3.player_id,
        target_x=host_pos[0],
        target_y=host_pos[1],
    )
    assert mismatch_resp.status_code in {400, 409}
    assert int(api_client.get_game(game_id).json()["state_seq"]) == seq_before

    # P2 BFS-moves into R=3 of P3 and performs 1 non-lethal attack
    p3_pos = _player_pos(unauth_json, p3.player_id)
    _move_player_until(
        api_client,
        game_id,
        host.token,
        p2,
        lambda pos: in_euclidean_vicinity(pos, p3_pos, 3),
        all_ids,
        reserve_ap=1,
        peers=[host],
    )
    atk_resp = api_client.act(game_id, p2.token, "attack", target_player_id=p3.player_id)
    assert atk_resp.status_code == 200, atk_resp.text

    p3_view = api_client.get_game(game_id, token=p3.token).json()
    assert _self_state(p3_view)["hearts"] == 2
    dmg_notices = [
        n
        for n in _extract_view(p3_view).get("private_notices", [])
        if n.get("kind") == "damage_received"
    ]
    assert dmg_notices, "Victim did not receive damage_received notice"
    assert all(n.get("from_player_id") is None for n in dmg_notices)

    for viewer in (host, p2, p3):
        viewer_json = api_client.get_game(game_id, token=viewer.token).json()
        assert_fog_of_war_redacted(
            viewer_json,
            viewer_id=viewer.player_id,
            known_opponent_ids=all_ids,
        )
    assert_fog_of_war_redacted(
        api_client.get_game(game_id).json(),
        viewer_id="",
        known_opponent_ids=all_ids,
    )


@pytest.mark.tier3
def test_f02_t3_host_controls_equal_player_rules_and_post_start_lock(
    api_client: ApiClient,
) -> None:
    """[F2 x F1 x F6 x F13] Verify 5-control host exclusivity, post-start lock & equal rules.

    - Feature IDs: F2, F1, F6, F13
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R1, R2, AC3, AC5, AC6
    """
    codes = [c["code"] for c in api_client.countries().json()["countries"][:5]]

    create_resp = api_client.create_game(
        host_name="HostLead",
        host_country=codes[0],
        max_players=3,
        starting_points=0,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_id = created["host_id"]
    host_token = created["host_token"]

    p2_join = api_client.join_game(game_id, "GuestTwo", codes[1])
    assert p2_join.status_code == 202, p2_join.text
    p2_id = p2_join.json()["player_id"]
    p2_token = p2_join.json()["player_token"]

    # Non-host P2 cannot exercise any host control
    assert api_client.update_config(game_id, p2_token, max_players=4).status_code == 403
    assert api_client.decide_player(game_id, p2_token, p2_id, approved=True).status_code == 403
    assert api_client.start_game(game_id, p2_token).status_code == 403

    # Host updates config (controls 1, 3, 4), approves P2 & P3 (control 2), starts (control 5)
    cfg_resp = api_client.update_config(
        game_id,
        host_token,
        max_players=4,
        starting_points=2,
        session_time_utc="14:30",
    )
    assert cfg_resp.status_code == 200, cfg_resp.text

    p3_join = api_client.join_game(game_id, "GuestThree", codes[2])
    assert p3_join.status_code == 202, p3_join.text
    p3_id = p3_join.json()["player_id"]

    assert api_client.decide_player(game_id, host_token, p2_id, approved=True).status_code == 200
    assert api_client.decide_player(game_id, host_token, p3_id, approved=True).status_code == 200
    assert api_client.start_game(game_id, host_token).status_code == 200

    # Post-start lobby mutations locked
    assert api_client.update_config(game_id, host_token, starting_points=99).status_code in {400, 409}
    assert api_client.decide_player(game_id, host_token, p2_id, approved=False).status_code in {400, 409}
    assert api_client.join_game(game_id, "LatePlayer", codes[3]).status_code in {400, 409}

    # Host plays as an equal player under identical rules & Fog of War
    host_view = api_client.get_game(game_id, token=host_token).json()
    host_self = _self_state(host_view)
    assert host_self["ap"] == 2
    assert host_self["hearts"] == 3
    assert host_self["range"] == 3

    hx, hy = int(host_self["x"]), int(host_self["y"])
    grid_size = int(host_view["grid_size"])
    illegal_x = hx + 2 if hx + 2 < grid_size else hx - 2
    bad_move = api_client.act(game_id, host_token, "move", target_x=illegal_x, target_y=hy)
    assert bad_move.status_code in {400, 409}
    assert _self_state(api_client.get_game(game_id, token=host_token).json())["ap"] == 2

    occupied = _occupied_tiles(host_view)
    nx, ny = _find_empty_neighbor((hx, hy), grid_size, occupied)
    good_move = api_client.act(game_id, host_token, "move", target_x=nx, target_y=ny)
    assert good_move.status_code == 200, good_move.text
    assert _self_state(good_move.json())["ap"] == 1
    assert_fog_of_war_redacted(
        api_client.get_game(game_id, token=host_token).json(),
        viewer_id=host_id,
        known_opponent_ids=[p2_id, p3_id],
    )


@pytest.mark.tier3
def test_f03_t3_rejected_country_reuse_and_distinct_avatar_propagation(
    api_client: ApiClient,
) -> None:
    """[F3 x F2 x F4] Verify rejected name/country reuse and distinct avatar propagation.

    - Feature IDs: F3, F2, F4
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R1, R2, AC2, AC6
    """
    all_countries = api_client.countries().json()["countries"]
    avail = {c["code"] for c in all_countries}
    host_code = "GB" if "GB" in avail else all_countries[0]["code"]
    viking_code = "NO" if "NO" in avail and host_code != "NO" else next(
        c["code"] for c in all_countries if c["code"] != host_code
    )
    bard_code = "SE" if "SE" in avail and "SE" not in {host_code, viking_code} else next(
        c["code"] for c in all_countries if c["code"] not in {host_code, viking_code}
    )

    create_resp = api_client.create_game("AnchorHost", host_code, max_players=4)
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    # Duplicate active name or country rejected
    assert api_client.join_game(game_id, "AnchorHost", viking_code).status_code in {400, 409}
    assert api_client.join_game(game_id, "DistinctName", host_code).status_code in {400, 409}

    # P2 joins as Viking/NO and is rejected -> name & country become free again
    p2_resp = api_client.join_game(game_id, "Viking", viking_code)
    assert p2_resp.status_code == 202, p2_resp.text
    p2_id = p2_resp.json()["player_id"]
    p2_token = p2_resp.json()["player_token"]
    assert api_client.decide_player(game_id, host_token, p2_id, approved=False).status_code == 200

    p3_resp = api_client.join_game(game_id, "Viking", viking_code)
    assert p3_resp.status_code == 202, p3_resp.text
    p3_id = p3_resp.json()["player_id"]

    p4_resp = api_client.join_game(game_id, "Bard", bard_code)
    assert p4_resp.status_code == 202, p4_resp.text
    p4_id = p4_resp.json()["player_id"]

    assert api_client.decide_player(game_id, host_token, p3_id, approved=True).status_code == 200
    assert api_client.decide_player(game_id, host_token, p4_id, approved=True).status_code == 200
    assert api_client.start_game(game_id, host_token).status_code == 200

    pub = api_client.get_game(game_id).json()
    assert int(pub["grid_size"]) == expected_grid_size(3) == 7
    players = _players_list(pub)
    assert len(players) == 3
    assert {p["player_id"] for p in players} == {created["host_id"], p3_id, p4_id}
    assert p2_id not in {p["player_id"] for p in players}
    assert len({p["country_code"] for p in players}) == 3
    assert all(p.get("flag") and p.get("country_name") for p in players)

    # Rejected player cannot act
    assert api_client.act(game_id, p2_token, "extend_range").status_code in {403, 409}


@pytest.mark.tier3
def test_f04_t3_dynamic_scaling_and_move_across_vacated_elimination_tile(
    api_client: ApiClient,
) -> None:
    """[F4 x F6 x F10] Verify dynamic 8x8 scaling and walking onto an eliminated player's tile.

    - Feature IDs: F4, F6, F10
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R2, AC2, AC3
    """
    setup = setup_active_game(api_client, player_count=4, starting_points=20)
    game_id = setup.game_id
    host, p2, _p3, _p4 = setup.players
    all_ids = [p.player_id for p in setup.players]

    assert setup.grid_size == expected_grid_size(4) == 8
    pub = api_client.get_game(game_id).json()
    assert len(_occupied_tiles(pub)) == 4
    vacated_tile = _player_pos(pub, p2.player_id)

    _approach_and_eliminate(api_client, game_id, host.token, host, p2, all_ids, peers=[])

    p2_after = api_client.get_game(game_id, token=p2.token).json()
    p2_self = _self_state(p2_after)
    assert p2_self["status"] == "eliminated"
    assert p2_self["x"] is None and p2_self["y"] is None
    p2_pub = _player_record(p2_after, p2.player_id)
    assert p2_pub.get("x") is None and p2_pub.get("y") is None

    # Moving onto previously occupied (vx, vy) succeeds cleanly
    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: pos == vacated_tile,
        all_ids,
        peers=[_p3, _p4],
    )
    assert _player_pos(api_client.get_game(game_id).json(), host.player_id) == vacated_tile


@pytest.mark.tier3
def test_f05_t3_euclidean_boundary_flip_via_extend_range(
    api_client: ApiClient,
) -> None:
    """[F5 x F7 x F8 x F9] Verify dist_sq=10 fails at R=3 and succeeds after extend_range (R=4).

    - Feature IDs: F5, F7, F8, F9
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R2, AC3, AC8
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=25)
    game_id = setup.game_id
    host, p2, p3 = setup.players
    all_ids = [p.player_id for p in setup.players]
    assert setup.grid_size == expected_grid_size(3) == 7

    pub = api_client.get_game(game_id).json()
    p2_pos = _player_pos(pub, p2.player_id)
    blocked_others = _occupied_tiles(pub, exclude_id=host.player_id)

    # Pick an in-bounds unoccupied tile at exact offset (+-3, +-1) or (+-1, +-3) -> dist_sq == 10
    ring_offsets = ((3, 1), (3, -1), (-3, 1), (-3, -1), (1, 3), (1, -3), (-1, 3), (-1, -3))
    ring_targets = {
        (p2_pos[0] + dx, p2_pos[1] + dy)
        for dx, dy in ring_offsets
        if 0 <= p2_pos[0] + dx < 7 and 0 <= p2_pos[1] + dy < 7
        and (p2_pos[0] + dx, p2_pos[1] + dy) not in blocked_others
    }
    assert ring_targets, f"No free (3,1)-ring tile around {p2_pos} on 7x7 grid"

    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: pos in ring_targets,
        all_ids,
        reserve_ap=4,
        peers=[p3],
    )
    host_pos = _player_pos(api_client.get_game(game_id).json(), host.player_id)
    assert euclidean_distance_sq(host_pos, p2_pos) == 10
    assert not in_euclidean_vicinity(host_pos, p2_pos, 3)
    assert in_euclidean_vicinity(host_pos, p2_pos, 4)

    # At R=3, attack and give_ap both rejected
    assert api_client.act(game_id, host.token, "attack", target_player_id=p2.player_id).status_code in {400, 409}
    assert api_client.act(game_id, host.token, "give_ap", target_player_id=p2.player_id).status_code in {400, 409}

    # Extend range: 3 -> 4 (-2 AP)
    ext = api_client.act(game_id, host.token, "extend_range")
    assert ext.status_code == 200, ext.text
    assert _self_state(ext.json())["range"] == 4

    p2_ap_before = int(_self_state(api_client.get_game(game_id, token=p2.token).json())["ap"])
    assert api_client.act(game_id, host.token, "attack", target_player_id=p2.player_id).status_code == 200
    assert api_client.act(game_id, host.token, "give_ap", target_player_id=p2.player_id).status_code == 200

    p2_after = api_client.get_game(game_id, token=p2.token).json()
    assert _self_state(p2_after)["hearts"] == 2
    assert _self_state(p2_after)["ap"] == p2_ap_before + 1
    assert_fog_of_war_redacted(p2_after, viewer_id=p2.player_id, known_opponent_ids=all_ids)


@pytest.mark.tier3
def test_f06_t3_move_into_range_attack_and_obstacle_blocking(
    api_client: ApiClient,
) -> None:
    """[F6 x F5 x F8] Verify diagonal/occupied move rejections and stepping into attack range.

    - Feature IDs: F6, F5, F8
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R2, R4, AC3, AC8
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=20)
    game_id = setup.game_id
    host, p2, p3 = setup.players
    all_ids = [p.player_id for p in setup.players]

    view0 = api_client.get_game(game_id, token=host.token).json()
    hx, hy = _player_pos(view0, host.player_id)
    ap_start = int(_self_state(view0)["ap"])

    # 1. Diagonal move rejected with zero AP/position change
    diag_x = hx + 1 if hx + 1 < 7 else hx - 1
    diag_y = hy + 1 if hy + 1 < 7 else hy - 1
    diag_resp = api_client.act(game_id, host.token, "move", target_x=diag_x, target_y=diag_y)
    assert diag_resp.status_code in {400, 409}
    view_diag = api_client.get_game(game_id, token=host.token).json()
    assert _player_pos(view_diag, host.player_id) == (hx, hy)
    assert _self_state(view_diag)["ap"] == ap_start

    # 2. Move onto occupied tile rejected with zero AP/position change
    p2_pos = _player_pos(view_diag, p2.player_id)
    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: abs(pos[0] - p2_pos[0]) + abs(pos[1] - p2_pos[1]) == 1,
        all_ids,
        reserve_ap=2,
        peers=[p3],
    )
    before_occ = api_client.get_game(game_id, token=host.token).json()
    pos_before_occ = _player_pos(before_occ, host.player_id)
    ap_before_occ = int(_self_state(before_occ)["ap"])

    occ_resp = api_client.act(game_id, host.token, "move", target_x=p2_pos[0], target_y=p2_pos[1])
    assert occ_resp.status_code in {400, 409}
    after_occ = api_client.get_game(game_id, token=host.token).json()
    assert _player_pos(after_occ, host.player_id) == pos_before_occ
    assert _self_state(after_occ)["ap"] == ap_before_occ

    # 3. Ensure out-of-range first, then BFS-move into R=3 of P3 and attack
    p3_pos = _player_pos(after_occ, p3.player_id)
    if in_euclidean_vicinity(pos_before_occ, p3_pos, 3):
        _move_player_until(
            api_client,
            game_id,
            host.token,
            host,
            lambda pos: not in_euclidean_vicinity(pos, p3_pos, 3),
            all_ids,
            reserve_ap=4,
            peers=[p2],
        )
    assert api_client.act(game_id, host.token, "attack", target_player_id=p3.player_id).status_code in {400, 409}

    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: in_euclidean_vicinity(pos, p3_pos, 3),
        all_ids,
        reserve_ap=1,
        peers=[p2],
    )
    ap_before_atk = int(_self_state(api_client.get_game(game_id, token=host.token).json())["ap"])
    atk_resp = api_client.act(game_id, host.token, "attack", target_player_id=p3.player_id)
    assert atk_resp.status_code == 200, atk_resp.text
    assert _self_state(atk_resp.json())["ap"] == ap_before_atk - 1
    assert _self_state(api_client.get_game(game_id, token=p3.token).json())["hearts"] == 2


@pytest.mark.tier3
def test_f07_t3_stacked_extend_range_long_distance_gift_and_zero_ap_check(
    api_client: ApiClient,
) -> None:
    """[F7 x F9 x F12] Stack extend_range (3->5), fail at 1 AP, long-range give_ap, stay alive at 0 AP.

    - Feature IDs: F7, F9, F12
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R2, R3, AC3, AC4
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=20)
    game_id = setup.game_id
    host, p2 = setup.players
    all_ids = [p.player_id for p in setup.players]
    assert setup.grid_size == expected_grid_size(2) == 6

    pub = api_client.get_game(game_id).json()
    p2_pos = _player_pos(pub, p2.player_id)

    # Move Host to a tile with 16 < dist_sq <= 25 (requires R >= 5)
    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: 16 < euclidean_distance_sq(pos, p2_pos) <= 25,
        all_ids,
        reserve_ap=5,
    )
    host_pos = _player_pos(api_client.get_game(game_id).json(), host.player_id)
    dist_sq = euclidean_distance_sq(host_pos, p2_pos)
    assert 17 <= dist_sq <= 25

    # Stack extend_range twice: 3 -> 4 -> 5
    ext1 = api_client.act(game_id, host.token, "extend_range")
    assert ext1.status_code == 200, ext1.text
    assert _self_state(ext1.json())["range"] == 4
    ext2 = api_client.act(game_id, host.token, "extend_range")
    assert ext2.status_code == 200, ext2.text
    assert _self_state(ext2.json())["range"] == 5

    # Drain down to exact 1 AP (advancing 1 session tick if remaining AP is even)
    cur_ap = int(_self_state(ext2.json())["ap"])
    if cur_ap % 2 == 0:
        assert api_client.advance_session(game_id, host_token=host.token).status_code == 200
        cur_ap += 1
    while cur_ap > 1:
        r = api_client.act(game_id, host.token, "extend_range")
        assert r.status_code == 200, r.text
        cur_ap = int(_self_state(r.json())["ap"])
    assert cur_ap == 1

    # extend_range fails at 1 AP
    assert api_client.act(game_id, host.token, "extend_range").status_code in {400, 409}

    # give_ap succeeds across R >= 5, leaving Host at 0 AP and still alive
    p2_ap_before = int(_self_state(api_client.get_game(game_id, token=p2.token).json())["ap"])
    gift = api_client.act(game_id, host.token, "give_ap", target_player_id=p2.player_id)
    assert gift.status_code == 200, gift.text
    host_zero = _self_state(gift.json())
    assert host_zero["ap"] == 0
    assert host_zero["status"] == "alive"
    assert _self_state(api_client.get_game(game_id, token=p2.token).json())["ap"] == p2_ap_before + 1

    # Host at 0 AP is blocked from moving
    occ = _occupied_tiles(api_client.get_game(game_id).json())
    nx, ny = _find_empty_neighbor(host_pos, 6, occ)
    assert api_client.act(game_id, host.token, "move", target_x=nx, target_y=ny).status_code in {400, 409}


@pytest.mark.tier3
def test_f08_t3_multi_attacker_non_lethal_anonymity_then_lethal_killer_reveal(
    api_client: ApiClient,
) -> None:
    """[F8 x F10 x F13] Verify non-lethal attacker anonymity and final-blow killer reveal.

    - Feature IDs: F8, F10, F13
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R2, AC1, AC3, AC6
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=20)
    game_id = setup.game_id
    p1, p2, p3 = setup.players
    all_ids = [p.player_id for p in setup.players]

    p3_pos = _player_pos(setup.views[p3.player_id], p3.player_id)
    _move_player_until(
        api_client,
        game_id,
        p1.token,
        p1,
        lambda pos: in_euclidean_vicinity(pos, p3_pos, 3),
        all_ids,
        reserve_ap=2,
        peers=[p2],
    )
    _move_player_until(
        api_client,
        game_id,
        p1.token,
        p2,
        lambda pos: in_euclidean_vicinity(pos, p3_pos, 3),
        all_ids,
        reserve_ap=1,
        peers=[p1],
    )

    # P1 strikes two non-lethal hits (hearts 3 -> 1)
    assert api_client.act(game_id, p1.token, "attack", target_player_id=p3.player_id).status_code == 200
    assert api_client.act(game_id, p1.token, "attack", target_player_id=p3.player_id).status_code == 200

    p3_mid = api_client.get_game(game_id, token=p3.token).json()
    assert _self_state(p3_mid)["hearts"] == 1
    dmg_notices = [
        n
        for n in _extract_view(p3_mid).get("private_notices", [])
        if n.get("kind") == "damage_received"
    ]
    assert len(dmg_notices) == 2
    assert all(n.get("from_player_id") is None for n in dmg_notices)
    assert_fog_of_war_redacted(p3_mid, viewer_id=p3.player_id, known_opponent_ids=all_ids)

    # P2 strikes the 3rd lethal blow
    lethal = api_client.act(game_id, p2.token, "attack", target_player_id=p3.player_id)
    assert lethal.status_code == 200, lethal.text

    p3_final = api_client.get_game(game_id, token=p3.token).json()
    p3_self = _self_state(p3_final)
    assert p3_self["status"] == "eliminated"
    assert p3_self["killed_by_id"] == p2.player_id
    assert p3_self["killed_by_name"] == p2.name

    elims = _extract_view(p3_final).get("eliminations", [])
    assert len(elims) == 1
    assert elims[0]["victim_id"] == p3.player_id
    assert elims[0]["killer_id"] == p2.player_id
    assert elims[0]["killer_name"] == p2.name

    for viewer in (p1, p2, p3):
        assert_fog_of_war_redacted(
            api_client.get_game(game_id, token=viewer.token).json(),
            viewer_id=viewer.player_id,
            known_opponent_ids=all_ids,
        )


@pytest.mark.tier3
def test_f09_t3_give_ap_daisy_chain_and_zero_point_revival(
    api_client: ApiClient,
) -> None:
    """[F9 x F12 x F13] Verify 1:1 give_ap daisy-chain reviving 0-AP players under FoW.

    - Feature IDs: F9, F12, F13
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R2, R3, AC3, AC4, AC6
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=10)
    game_id = setup.game_id
    p1, p2, p3 = setup.players
    all_ids = [p.player_id for p in setup.players]

    # Ensure P3 has at least one empty orthogonal neighbor before draining to 0 AP
    init_pub = api_client.get_game(game_id).json()
    p1_pos = _player_pos(init_pub, p1.player_id)
    p2_pos_init = _player_pos(init_pub, p2.player_id)
    p3_pos = _player_pos(init_pub, p3.player_id)
    init_occ = {p1_pos, p2_pos_init, p3_pos}
    if not any(
        0 <= p3_pos[0] + dx < 7 and 0 <= p3_pos[1] + dy < 7 and (p3_pos[0] + dx, p3_pos[1] + dy) not in init_occ
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
    ):
        for mover in (p1, p2):
            m_pos = _player_pos(api_client.get_game(game_id).json(), mover.player_id)
            try:
                nx, ny = _find_empty_neighbor(m_pos, 7, init_occ)
                assert api_client.act(game_id, mover.token, "move", target_x=nx, target_y=ny).status_code == 200
                break
            except AssertionError:
                continue

    # Drain P3 to 0 AP first
    p3_ap = int(_self_state(api_client.get_game(game_id, token=p3.token).json())["ap"])
    while p3_ap >= 2:
        r = api_client.act(game_id, p3.token, "extend_range")
        assert r.status_code == 200, r.text
        p3_ap = int(_self_state(r.json())["ap"])
    if p3_ap == 1:
        p3_view = api_client.get_game(game_id, token=p3.token).json()
        nx, ny = _find_empty_neighbor(_player_pos(p3_view, p3.player_id), 7, _occupied_tiles(p3_view))
        assert api_client.act(game_id, p3.token, "move", target_x=nx, target_y=ny).status_code == 200

    # Move P2 into R=3 of P3 on a tile that has an empty orthogonal neighbor inside R=3 of P3
    pub_mid = api_client.get_game(game_id).json()
    p1_pos_mid = _player_pos(pub_mid, p1.player_id)
    p2_pos_mid = _player_pos(pub_mid, p2.player_id)
    p3_pos = _player_pos(pub_mid, p3.player_id)
    blocked_for_p2 = {p1_pos_mid, p3_pos}

    def _p2_goal(pos: tuple[int, int], blk: set[tuple[int, int]] = blocked_for_p2) -> bool:
        if not in_euclidean_vicinity(pos, p3_pos, 3):
            return False
        occ_with_pos = blk | {pos}
        return any(
            0 <= pos[0] + dx < 7
            and 0 <= pos[1] + dy < 7
            and (pos[0] + dx, pos[1] + dy) not in occ_with_pos
            and in_euclidean_vicinity((pos[0] + dx, pos[1] + dy), p3_pos, 3)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        )

    if _try_bfs_path(p2_pos_mid, _p2_goal, 7, blocked_for_p2) is None:
        nx, ny = _find_empty_neighbor(p1_pos_mid, 7, blocked_for_p2 | {p2_pos_mid})
        assert api_client.act(game_id, p1.token, "move", target_x=nx, target_y=ny).status_code == 200
        p1_pos_mid = (nx, ny)
        blocked_for_p2 = {p1_pos_mid, p3_pos}

    p2_view = _move_player_until(
        api_client,
        game_id,
        p1.token,
        p2,
        lambda pos: _p2_goal(pos, blocked_for_p2),
        all_ids,
    )
    p2_ap = int(_self_state(p2_view)["ap"])
    if p2_ap % 2 == 1:
        p2_pos_cur = _player_pos(p2_view, p2.player_id)
        occ = _occupied_tiles(p2_view)
        nx, ny = _find_empty_neighbor(
            p2_pos_cur,
            7,
            occ,
            predicate=lambda cand: in_euclidean_vicinity(cand, p3_pos, 3),
        )
        mv = api_client.act(game_id, p2.token, "move", target_x=nx, target_y=ny)
        assert mv.status_code == 200, mv.text
        p2_ap = int(_self_state(mv.json())["ap"])
    while p2_ap >= 2:
        r = api_client.act(game_id, p2.token, "extend_range")
        assert r.status_code == 200, r.text
        p2_ap = int(_self_state(r.json())["ap"])

    # Move P1 into R=3 of P2 (reserving >= 1 AP) without pinning P2 or P3's last empty neighbor
    p2_pos = _player_pos(api_client.get_game(game_id).json(), p2.player_id)
    _move_player_until(
        api_client,
        game_id,
        p1.token,
        p1,
        lambda pos: (
            in_euclidean_vicinity(pos, p2_pos, 3)
            and any(
                0 <= p2_pos[0] + dx < 7
                and 0 <= p2_pos[1] + dy < 7
                and (p2_pos[0] + dx, p2_pos[1] + dy) not in {pos, p2_pos, p3_pos}
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
            and any(
                0 <= p3_pos[0] + dx < 7
                and 0 <= p3_pos[1] + dy < 7
                and (p3_pos[0] + dx, p3_pos[1] + dy) not in {pos, p2_pos, p3_pos}
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
        ),
        all_ids,
        reserve_ap=1,
    )

    # Confirm P2 & P3 at 0 AP are alive and blocked from moving
    for zero_p in (p2, p3):
        zv = api_client.get_game(game_id, token=zero_p.token).json()
        assert _self_state(zv)["ap"] == 0
        assert _self_state(zv)["status"] == "alive"
        nx, ny = _find_empty_neighbor(_player_pos(zv, zero_p.player_id), 7, _occupied_tiles(zv))
        assert api_client.act(game_id, zero_p.token, "move", target_x=nx, target_y=ny).status_code in {400, 409}

    # Daisy-chain: P1 -> P2 (0->1), P2 -> P3 (0->1), P3 moves 1 step (1->0)
    assert api_client.act(game_id, p1.token, "give_ap", target_player_id=p2.player_id).status_code == 200
    assert api_client.act(game_id, p2.token, "give_ap", target_player_id=p3.player_id).status_code == 200

    p3_revived = api_client.get_game(game_id, token=p3.token).json()
    assert _self_state(p3_revived)["ap"] == 1
    assert any(
        n.get("kind") == "ap_received" and n.get("from_player_id") == p2.player_id
        for n in _extract_view(p3_revived).get("private_notices", [])
    )

    nx, ny = _find_empty_neighbor(p3_pos, 7, _occupied_tiles(p3_revived))
    p3_mv = api_client.act(game_id, p3.token, "move", target_x=nx, target_y=ny)
    assert p3_mv.status_code == 200, p3_mv.text
    assert _self_state(p3_mv.json())["ap"] == 0
    assert _player_pos(p3_mv.json(), p3.player_id) == (nx, ny)

    # P1's view must never leak P2 -> P3 transfer
    assert_fog_of_war_redacted(
        api_client.get_game(game_id, token=p1.token).json(),
        viewer_id=p1.player_id,
        known_opponent_ids=all_ids,
    )


@pytest.mark.tier3
def test_f10_t3_elimination_destroys_ap_stockpile_and_triggers_lps_victory(
    api_client: ApiClient,
) -> None:
    """[F10 x F8 x F11] Verify elimination destroys victim AP, creates juror & triggers LPS win.

    - Feature IDs: F10, F8, F11
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R2, AC1, AC3
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=20)
    game_id = setup.game_id
    p1, p2, p3 = setup.players
    all_ids = [p.player_id for p in setup.players]

    assert _self_state(setup.views[p2.player_id])["ap"] == 20

    # P1 eliminates P2 holding 20 AP
    p2_pos = _player_pos(setup.views[p2.player_id], p2.player_id)
    _move_player_until(
        api_client,
        game_id,
        p1.token,
        p1,
        lambda pos: in_euclidean_vicinity(pos, p2_pos, 3),
        all_ids,
        reserve_ap=3,
        peers=[p3],
    )
    p1_ap_before = int(_self_state(api_client.get_game(game_id, token=p1.token).json())["ap"])
    for _ in range(3):
        assert api_client.act(game_id, p1.token, "attack", target_player_id=p2.player_id).status_code == 200

    p1_after_p2 = api_client.get_game(game_id, token=p1.token).json()
    assert _self_state(p1_after_p2)["ap"] == p1_ap_before - 3  # 0 looted AP
    assert _extract_view(p1_after_p2)["jury_member_count"] == 1
    assert p1_after_p2["status"] == "active"

    p2_dead = api_client.get_game(game_id, token=p2.token).json()
    assert _self_state(p2_dead)["ap"] == 0
    assert _self_state(p2_dead)["status"] == "eliminated"

    # P1 eliminates P3 -> Last Player Standing victory
    final_view = _approach_and_eliminate(api_client, game_id, p1.token, p1, p3, all_ids)
    assert final_view["status"] == "finished"
    assert final_view["winner_id"] == p1.player_id

    # Post-finish actions & jury votes rejected
    assert api_client.jury_vote(game_id, p2.token, p1.player_id).status_code in {400, 409}
    assert api_client.act(game_id, p1.token, "extend_range").status_code in {400, 409}


@pytest.mark.tier3
def test_f11_t3_jury_threshold_vote_update_reset_and_dead_candidate_exclusion(
    api_client: ApiClient,
) -> None:
    """[F11 x F12 x F10 x F13] Verify Jury 3-vote bonus, vote update, reset & dead-candidate exclusion.

    - Feature IDs: F11, F12, F10, F13
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R2, R3, AC1, AC3, AC4, AC6
    """
    setup = setup_active_game(api_client, player_count=6, starting_points=80)
    game_id = setup.game_id
    p1, p2, p3, p4, p5, p6 = setup.players
    all_ids = [p.player_id for p in setup.players]

    # Form 3-member Jury (P4, P5, P6)
    _approach_and_eliminate(api_client, game_id, p1.token, p1, p4, all_ids, peers=[p2, p3, p5, p6])
    _approach_and_eliminate(api_client, game_id, p1.token, p1, p5, all_ids, peers=[p2, p3, p6])
    _approach_and_eliminate(api_client, game_id, p1.token, p1, p6, all_ids, peers=[p2, p3])

    # P4 & P5 vote P2; P6 votes P3 then updates vote to P2 -> 3 votes on P2
    assert api_client.jury_vote(game_id, p4.token, p2.player_id).status_code == 200
    assert api_client.jury_vote(game_id, p5.token, p2.player_id).status_code == 200
    assert api_client.jury_vote(game_id, p6.token, p3.player_id).status_code == 200
    assert api_client.jury_vote(game_id, p6.token, p2.player_id).status_code == 200

    pre_tick1 = {
        pl.player_id: int(_self_state(api_client.get_game(game_id, token=pl.token).json())["ap"])
        for pl in (p1, p2, p3)
    }
    assert api_client.advance_session(game_id, host_token=p1.token).status_code == 200

    assert _self_state(api_client.get_game(game_id, token=p2.token).json())["ap"] == pre_tick1[p2.player_id] + 2
    assert _self_state(api_client.get_game(game_id, token=p1.token).json())["ap"] == pre_tick1[p1.player_id] + 1
    assert _self_state(api_client.get_game(game_id, token=p3.token).json())["ap"] == pre_tick1[p3.player_id] + 1
    for juror in (p4, p5, p6):
        jv = api_client.get_game(game_id, token=juror.token).json()
        assert _self_state(jv)["ap"] == 0
        assert _self_state(jv)["jury_vote_target_id"] is None

    # Cycle 2: all 3 jurors vote P3, then P1 eliminates P3 before Tick 2
    for juror in (p4, p5, p6):
        assert api_client.jury_vote(game_id, juror.token, p3.player_id).status_code == 200
    _approach_and_eliminate(api_client, game_id, p1.token, p1, p3, all_ids, peers=[p2])

    p1_pre_t2 = int(_self_state(api_client.get_game(game_id, token=p1.token).json())["ap"])
    assert api_client.advance_session(game_id, host_token=p1.token).status_code == 200

    assert _self_state(api_client.get_game(game_id, token=p3.token).json())["ap"] == 0
    assert _self_state(api_client.get_game(game_id, token=p1.token).json())["ap"] == p1_pre_t2 + 1

    for living in (p1, p2):
        assert_fog_of_war_redacted(
            api_client.get_game(game_id, token=living.token).json(),
            viewer_id=living.player_id,
            known_opponent_ids=all_ids,
        )


@pytest.mark.tier3
def test_f12_t3_session_cadence_zero_point_recovery_and_host_tick_equality(
    api_client: ApiClient,
) -> None:
    """[F12 x F2 x F6] Verify 0-AP persistence, session recovery & uncapped tick accumulation.

    - Feature IDs: F12, F2, F6
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R1, R3, AC4
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=1)
    game_id = setup.game_id
    host, p2 = setup.players

    # Both Host and P2 move once (ap: 1 -> 0)
    for pl in (host, p2):
        view = api_client.get_game(game_id, token=pl.token).json()
        pos = _player_pos(view, pl.player_id)
        nx, ny = _find_empty_neighbor(pos, 6, _occupied_tiles(view))
        mv = api_client.act(game_id, pl.token, "move", target_x=nx, target_y=ny)
        assert mv.status_code == 200, mv.text
        assert _self_state(mv.json())["ap"] == 0
        assert _self_state(mv.json())["status"] == "alive"

        # Confirm 0-AP move rejection
        view2 = api_client.get_game(game_id, token=pl.token).json()
        nx2, ny2 = _find_empty_neighbor(_player_pos(view2, pl.player_id), 6, _occupied_tiles(view2))
        assert api_client.act(game_id, pl.token, "move", target_x=nx2, target_y=ny2).status_code in {400, 409}

    # Tick 1: both recover to ap == 1
    assert api_client.advance_session(game_id, host_token=host.token).status_code == 200
    for pl in (host, p2):
        assert _self_state(api_client.get_game(game_id, token=pl.token).json())["ap"] == 1

    # Spend 0 and advance twice more -> uncapped accumulation ap == 3
    assert api_client.advance_session(game_id, host_token=host.token).status_code == 200
    assert api_client.advance_session(game_id, host_token=host.token).status_code == 200
    for pl in (host, p2):
        view = api_client.get_game(game_id, token=pl.token).json()
        assert _self_state(view)["ap"] == 3
        nx, ny = _find_empty_neighbor(_player_pos(view, pl.player_id), 6, _occupied_tiles(view))
        mv = api_client.act(game_id, pl.token, "move", target_x=nx, target_y=ny)
        assert mv.status_code == 200, mv.text
        assert _self_state(mv.json())["ap"] == 2


@pytest.mark.tier3
def test_f13_t3_fow_symmetry_host_vs_player_across_rest_and_ws(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F13 x F1 x F15] Verify symmetrical Fog of War for Host and players over REST & WS.

    - Feature IDs: F13, F1, F15
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R1, R2, AC1, AC6
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=10)
    game_id = setup.game_id
    host, p2, p3 = setup.players
    all_ids = [p.player_id for p in setup.players]

    # Ensure P3 is in R=3 of P2 and Host is in R=3 of P3 before the WS observation phase
    p2_pos = _player_pos(api_client.get_game(game_id).json(), p2.player_id)
    _move_player_until(
        api_client,
        game_id,
        host.token,
        p3,
        lambda pos: in_euclidean_vicinity(pos, p2_pos, 3),
        all_ids,
        reserve_ap=1,
        peers=[host],
    )
    p3_pos = _player_pos(api_client.get_game(game_id).json(), p3.player_id)
    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: in_euclidean_vicinity(pos, p3_pos, 3),
        all_ids,
        reserve_ap=1,
        peers=[p2],
    )

    async def _run_ws_actions() -> list[list[dict[str, Any]]]:
        sessions = [
            WsSession(live_server.ws_base_url, game_id, pl.token)
            for pl in (host, p2, p3)
        ]
        try:
            await asyncio.gather(*(s.__aenter__() for s in sessions))
            await asyncio.gather(
                *(s.recv_until(lambda m: m.get("type") == "state_sync", timeout_s=5.0) for s in sessions)
            )

            # P2 extends range, P3 gives AP to P2, Host attacks P3 (non-lethal)
            await sessions[1].send_action("extend_range")
            await sessions[2].send_action("give_ap", target_player_id=p2.player_id)
            await sessions[0].send_action("attack", target_player_id=p3.player_id)

            await asyncio.gather(*(s.drain(timeout_s=0.4) for s in sessions))
            return [list(s.messages) for s in sessions]
        finally:
            await asyncio.gather(*(s.close() for s in sessions), return_exceptions=True)

    socket_batches = asyncio.run(_run_ws_actions())

    for pl, frames in zip((host, p2, p3), socket_batches):
        last_seq = -1
        sync_frames = [f for f in frames if f.get("type") == "state_sync"]
        assert len(sync_frames) >= 4
        for frame in sync_frames:
            seq = int(frame["state_seq"])
            assert seq > last_seq
            last_seq = seq
            assert_fog_of_war_redacted(frame, viewer_id=pl.player_id, known_opponent_ids=all_ids)

        rest_view = api_client.get_game(game_id, token=pl.token).json()
        assert_fog_of_war_redacted(rest_view, viewer_id=pl.player_id, known_opponent_ids=all_ids)


@pytest.mark.tier3
def test_f14_t3_email_bot_triggers_only_on_session_ap_acquisition(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F14 x F12 x F8 x F10] Verify email bot fires 1-line summary only on session AP gain.

    - Feature IDs: F14, F12, F8, F10
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R1, R3, AC4, AC5
    """
    setup = setup_active_game(
        api_client,
        player_count=3,
        starting_points=20,
        host_email="host@wp.test",
        player_emails=["p2@wp.test", None],
    )
    game_id = setup.game_id
    host, p2, p3 = setup.players
    all_ids = [p.player_id for p in setup.players]

    # Move, extend_range, give_ap, non-lethal attack, lethal attack eliminating P2
    assert api_client.act(game_id, p3.token, "extend_range").status_code == 200
    p2_pos = _player_pos(api_client.get_game(game_id).json(), p2.player_id)
    _move_player_until(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: in_euclidean_vicinity(pos, p2_pos, 3),
        all_ids,
        reserve_ap=4,
        peers=[p3],
        allow_tick=False,
    )
    assert api_client.act(game_id, host.token, "give_ap", target_player_id=p2.player_id).status_code == 200
    # 3 attacks eliminate P2 (first 2 non-lethal, 3rd lethal)
    for _ in range(3):
        assert api_client.act(game_id, host.token, "attack", target_player_id=p2.player_id).status_code == 200

    pre_tick_view = _extract_view(api_client.get_game(game_id, token=host.token).json())
    assert int(pre_tick_view.get("session_number", 0)) == 0
    assert live_server.read_outbox() == []

    # Advance session tick: only alive Host with email receives 1-line summary
    assert api_client.advance_session(game_id, host_token=host.token).status_code == 200
    outbox = live_server.read_outbox()
    assert len(outbox) == 1
    rec = outbox[0]
    assert rec["to"] == "host@wp.test"
    assert rec["subject"] and "\n" not in rec["subject"] and "\r" not in rec["subject"]
    assert rec["body"] and "\n" not in rec["body"] and "\r" not in rec["body"]


@pytest.mark.tier3
def test_f15_t3_ws_realtime_action_and_jury_broadcast_convergence(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F15 x F6 x F8 x F11 x F13] Drive move, lethal attack, error & jury vote over WebSocket.

    - Feature IDs: F15, F6, F8, F11, F13
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R2, R4, AC6, AC7
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=15)
    game_id = setup.game_id
    host, p2, p3 = setup.players
    all_ids = [p.player_id for p in setup.players]

    pub = api_client.get_game(game_id).json()
    p3_pos = _player_pos(pub, p3.player_id)
    pub, path = _unblock_path_if_needed(
        api_client,
        game_id,
        host.token,
        host,
        lambda pos: in_euclidean_vicinity(pos, p3_pos, 3),
        all_ids,
        peers=[p2],
        allow_tick=False,
    )

    async def _drive_ws_lifecycle() -> list[list[dict[str, Any]]]:
        sessions = [
            WsSession(live_server.ws_base_url, game_id, pl.token)
            for pl in (host, p2, p3)
        ]
        try:
            await asyncio.gather(*(s.__aenter__() for s in sessions))
            init_frames = await asyncio.gather(
                *(s.recv_until(lambda m: m.get("type") == "state_sync", timeout_s=5.0) for s in sessions)
            )
            cur_seq = int(init_frames[0]["state_seq"])

            # Move Host into R=3 of P3 over WS
            for nx, ny in path:
                await sessions[0].send_action("move", target_x=nx, target_y=ny)
                cur_seq += 1
                await asyncio.gather(
                    *(
                        s.recv_until(
                            lambda m, t=cur_seq: m.get("type") == "state_sync" and int(m.get("state_seq", 0)) >= t,
                            timeout_s=5.0,
                        )
                        for s in sessions
                    )
                )

            # 3 lethal attacks over WS eliminating P3
            for _ in range(3):
                await sessions[0].send_action("attack", target_player_id=p3.player_id)
                cur_seq += 1
                await asyncio.gather(
                    *(
                        s.recv_until(
                            lambda m, t=cur_seq: m.get("type") == "state_sync" and int(m.get("state_seq", 0)) >= t,
                            timeout_s=5.0,
                        )
                        for s in sessions
                    )
                )

            # Eliminated P3 sends illegal move -> receives action_error without WS disconnect
            await sessions[2].send_action("move", target_x=0, target_y=0)
            err = await sessions[2].recv_until(lambda m: m.get("type") == "action_error", timeout_s=5.0)
            assert err.get("code")

            # Eliminated P3 still casts jury vote for Host over WS -> converges across all sockets
            await sessions[2].send_jury_vote(host.player_id)
            cur_seq += 1
            await asyncio.gather(
                *(
                    s.recv_until(
                        lambda m, t=cur_seq: m.get("type") == "state_sync" and int(m.get("state_seq", 0)) >= t,
                        timeout_s=5.0,
                    )
                    for s in sessions
                )
            )
            return [list(s.messages) for s in sessions]
        finally:
            await asyncio.gather(*(s.close() for s in sessions), return_exceptions=True)

    batches = asyncio.run(_drive_ws_lifecycle())
    rest_seq = int(_extract_view(api_client.get_game(game_id, token=host.token).json())["state_seq"])

    for pl, msgs in zip((host, p2, p3), batches):
        syncs = [m for m in msgs if m.get("type") == "state_sync"]
        seqs = [int(m["state_seq"]) for m in syncs]
        assert seqs == sorted(seqs)
        assert seqs[-1] == rest_seq
        for m in syncs:
            assert_fog_of_war_redacted(m, viewer_id=pl.player_id, known_opponent_ids=all_ids)


@pytest.mark.tier3
@pytest.mark.ui
def test_f16_t3_ui_lobby_board_sync_with_backend_session_tick(
    playwright_browser: Browser,
    browser_page: Page,
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F16 x F12 x F15] Verify UI lobby, live WS tick AP recovery & clickable tile move.

    - Feature IDs: F16, F12, F15
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R2, R3, R4, AC4, AC8
    """
    from playwright.sync_api import expect

    host_page = browser_page
    p2_context = playwright_browser.new_context()
    p2_page = p2_context.new_page()
    p2_errors: list[str] = []
    p2_page.on("pageerror", lambda err: p2_errors.append(str(err)))

    try:
        p2_resp = p2_page.goto(live_server.base_url, wait_until="domcontentloaded")
        assert p2_resp is not None and p2_resp.status < 400

        # Host creates game (starting_points=0) via UI
        create_scope = host_page.locator("section, form").filter(
            has=host_page.get_by_role("button", name=re.compile(r"create\s*game", re.I))
        ).first
        create_scope.get_by_label(re.compile(r"host\s*name|your\s*name|name", re.I)).first.fill("SyncHost")
        _select_country_option(create_scope.get_by_label(re.compile(r"country|avatar", re.I)).first, "NO")

        max_inp = create_scope.get_by_label(re.compile(r"max.*player|player\s*count", re.I))
        if max_inp.count() > 0:
            max_inp.first.fill("2")
        sp_inp = create_scope.get_by_label(re.compile(r"starting.*point|starting.*ap|initial.*point", re.I))
        if sp_inp.count() > 0:
            sp_inp.first.fill("0")

        with host_page.expect_response(
            lambda r: "/api/games" in r.url and r.request.method == "POST" and not r.url.endswith("/join")
        ) as create_info:
            create_scope.get_by_role("button", name=re.compile(r"create\s*game", re.I)).first.click()
        created = create_info.value.json()
        game_id = str(created["game_id"])
        host_token = str(created["host_token"])

        # P2 joins via UI
        join_scope = p2_page.locator("section, form").filter(
            has=p2_page.get_by_role("button", name=re.compile(r"join", re.I))
        ).first
        join_scope.get_by_label(re.compile(r"game\s*id|invite", re.I)).first.fill(game_id)
        join_scope.get_by_label(re.compile(r"player\s*name|your\s*name|name", re.I)).first.fill("SyncP2")
        _select_country_option(join_scope.get_by_label(re.compile(r"country|avatar", re.I)).first, "SE")
        with p2_page.expect_response(
            lambda r: f"/api/games/{game_id}/join" in r.url and r.request.method == "POST"
        ):
            join_scope.get_by_role("button", name=re.compile(r"join", re.I)).first.click()

        # Host approves P2 and starts game
        approve_row = (
            host_page.locator("li, tr, div, article")
            .filter(has_text="SyncP2")
            .filter(has=host_page.get_by_role("button", name=re.compile(r"approve", re.I)))
            .first
        )
        approve_row.get_by_role("button", name=re.compile(r"approve", re.I)).first.click()
        host_page.get_by_role("button", name=re.compile(r"start\s*game", re.I)).first.click()

        for pg in (host_page, p2_page):
            expect(pg.get_by_role("grid")).to_be_visible()

        status_panel = (
            host_page.locator("section, aside, div")
            .filter(has_text=re.compile(r"\bhearts?\b", re.I))
            .filter(has_text=re.compile(r"\b(ap|action\s*points?)\b", re.I))
            .first
        )
        expect(status_panel).to_contain_text(re.compile(r"(?:action\s*points?|ap)\s*:?\s*0\b|\b0\s*(?:ap|action\s*points?)", re.I))

        # Trigger backend 24h session tick -> live WS update to 1 AP without reload
        assert api_client.advance_session(game_id, host_token=host_token).status_code == 200
        expect(status_panel).to_contain_text(
            re.compile(r"(?:action\s*points?|ap)\s*:?\s*1\b|\b1\s*(?:ap|action\s*points?)", re.I),
            timeout=5000,
        )

        # Click Move (-1 AP) and an orthogonal adjacent empty gridcell
        pub = api_client.get_game(game_id).json()
        host_id = next(p["player_id"] for p in _players_list(pub) if p["name"] == "SyncHost")
        hx, hy = _player_pos(pub, host_id)
        nx, ny = _find_empty_neighbor((hx, hy), int(pub["grid_size"]), _occupied_tiles(pub))

        host_page.get_by_role("button", name=re.compile(r"\bmove\b", re.I)).first.click()
        target_cell = host_page.get_by_role("grid").get_by_role("row").nth(ny).get_by_role("gridcell").nth(nx)
        target_cell.click()

        expect(target_cell).to_have_attribute("aria-label", re.compile(r"SyncHost", re.I))
        expect(status_panel).to_contain_text(
            re.compile(r"(?:action\s*points?|ap)\s*:?\s*0\b|\b0\s*(?:ap|action\s*points?)", re.I)
        )
        assert not p2_errors, f"Uncaught P2 browser page errors: {p2_errors}"
    finally:
        p2_context.close()


@pytest.mark.tier3
def test_f17_t3_docs_rules_spec_matches_live_api_behavior(
    api_client: ApiClient,
) -> None:
    """[F17 x F4 x F5] Verify RULES_SPEC.md, README.md, ATTRIBUTIONS.md & live API consistency.

    - Feature IDs: F17, F4, F5
    - Tier: Tier 3 (Cross-Feature Pairwise Combinatorial)
    - Technique: Pairwise Combinatorial
    - ORIGINAL_REQUEST.md: R1, R2, R3, R5, AC1, AC2, AC10
    """
    rules_path = _TOP_ROOT / "docs" / "RULES_SPEC.md"
    readme_path = _REPO_ROOT / "README.md"
    attributions_path = _TOP_ROOT / "ATTRIBUTIONS.md"
    reqs_path = _REPO_ROOT / "requirements.txt"

    for required in (rules_path, readme_path, attributions_path, reqs_path):
        assert required.is_file(), f"Missing required repository file: {required}"

    rules_text = rules_path.read_text(encoding="utf-8")
    for token in (
        "MMjpej5Bcpo",
        "z3s3cQkxaTo",
        "t9WMNuyjm4w",
        "16",
        "dx^2 + dy^2",
        "move",
        "attack",
        "give_ap",
        "extend_range",
        "Jury",
        "Zero-Point",
    ):
        assert token.casefold() in rules_text.casefold(), f"RULES_SPEC.md missing {token!r}"

    readme_text = readme_path.read_text(encoding="utf-8")
    assert "python -m worldpeace" in readme_text
    assert "WORLDPEACE_" in readme_text

    attr_text = attributions_path.read_text(encoding="utf-8")
    attr_lower = attr_text.casefold()
    assert "license" in attr_lower
    assert "http" in attr_lower
    for forbidden in (
        "permission requested",
        "awaiting permission",
        "asked for permission",
        "contacted author for permission",
    ):
        assert forbidden not in attr_lower, f"R5 violation phrase found in ATTRIBUTIONS.md: {forbidden!r}"

    for raw_line in reqs_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        pkg = re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0].strip()
        if pkg:
            assert pkg.casefold() in attr_lower, f"Dependency {pkg!r} missing from ATTRIBUTIONS.md"

    # Cross-check live /api/countries and P=2 grid scaling
    countries_resp = api_client.countries()
    assert countries_resp.status_code == 200
    live_codes = {c["code"] for c in countries_resp.json()["countries"]}
    assert set(_VIDEO_COUNTRY_CODES).issubset(live_codes)

    setup = setup_active_game(api_client, player_count=2)
    assert setup.grid_size == expected_grid_size(2) == 6
