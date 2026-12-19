"""Tier 1 Category-Partition opaque-box E2E tests for Features F10–F14.

Features covered:
- F10: Elimination, AP Destruction & Killer Reveal
- F11: Dead-Player Jury Voting (`3 votes = +1 AP`)
- F12: 24h Session Scheduler & Zero-Point Rule
- F13: Fog of War State Projection & Host Equality
- F14: Optional One-Line Session Email Bot

All tests are strictly opaque-box (zero ``worldpeace.*`` imports) and interact
solely via HTTP REST, ``LiveServer`` subprocesses, and outbox/SMTP capture.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.helpers.client import (
    ActiveGameSetup,
    ApiClient,
    PlayerCreds,
    assert_fog_of_war_redacted,
    in_euclidean_vicinity,
    setup_active_game,
)
from tests.e2e.helpers.server import LiveServer, start_live_server

_LINE_BREAK_CHARS = ("\n", "\r", "\x85", "\u2028", "\u2029")
_ORTHOGONAL_DELTAS = ((1, 0), (-1, 0), (0, 1), (0, -1))


# ---------------------------------------------------------------------------
# Opaque-box payload & positioning helpers
# ---------------------------------------------------------------------------


def _extract_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract a ``PlayerGameView`` dict from GET, POST /actions, or /jury-vote JSON."""
    if isinstance(payload.get("view"), dict):
        return payload["view"]
    if isinstance(payload.get("self_view"), dict):
        return payload["self_view"]
    if "self_state" in payload:
        return payload
    raise AssertionError(f"Expected view/self_view/self_state in payload, got keys: {sorted(payload)}")


def _extract_players(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the public player roster list from a GET or action/jury payload."""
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
    """Return True when a PublicPlayerView entry represents an active living player."""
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


def _extract_event(action_payload: dict[str, Any]) -> dict[str, Any]:
    """Extract the public event dict from a POST /actions response."""
    for key in ("event", "public_event"):
        val = action_payload.get(key)
        if isinstance(val, dict):
            return val
    return {}


def _extract_error_code(resp_json: dict[str, Any]) -> str:
    """Extract error code from a rejected HTTP response body."""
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
        f"No orthogonal path from {start} to {len(goals)} goals on {grid_size}x{grid_size} avoiding {occupied}"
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

    occupied = {
        (int(p["x"]), int(p["y"]))
        for p in players
        if p.get("player_id") != mover.player_id
        and _is_alive(p)
        and p.get("x") is not None
        and p.get("y") is not None
    }
    goals = {
        (gx, gy)
        for gx in range(setup.grid_size)
        for gy in range(setup.grid_size)
        if (gx, gy) not in occupied and in_euclidean_vicinity((gx, gy), target_pos, mover_range)
    }
    path = _bfs_path(setup.grid_size, mover_pos, goals, occupied)
    for nx, ny in path:
        move_resp = client.act(
            setup.game_id,
            mover.token,
            "move",
            target_x=nx,
            target_y=ny,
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

    occupied = {
        (int(p["x"]), int(p["y"]))
        for p in players
        if p.get("player_id") != mover.player_id
        and _is_alive(p)
        and p.get("x") is not None
        and p.get("y") is not None
    }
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
            setup.game_id,
            mover.token,
            "move",
            target_x=nx,
            target_y=ny,
        )
        assert move_resp.status_code == 200, (
            f"Adjacent positioning move failed ({move_resp.status_code}): {move_resp.text}"
        )
        view = _extract_view(move_resp.json())
    return view


def _drain_ap_via_moves(
    client: ApiClient,
    setup: ActiveGameSetup,
    player: PlayerCreds,
    *,
    stay_in_range_of: tuple[tuple[int, int], int] | None = None,
) -> dict[str, Any]:
    """Spend all remaining AP of *player* via valid orthogonal moves until ``ap == 0``."""
    view = _get_self_view(client, setup.game_id, player)
    while int(view["self_state"]["ap"]) > 0:
        px = int(view["self_state"]["x"])
        py = int(view["self_state"]["y"])
        occupied = {
            (int(p["x"]), int(p["y"]))
            for p in _extract_players(view)
            if _is_alive(p) and p.get("x") is not None and p.get("y") is not None
        }
        chosen: tuple[int, int] | None = None
        for dx, dy in _ORTHOGONAL_DELTAS:
            nx, ny = px + dx, py + dy
            if not (0 <= nx < setup.grid_size and 0 <= ny < setup.grid_size):
                continue
            if (nx, ny) in occupied:
                continue
            if stay_in_range_of is not None:
                anchor, rng = stay_in_range_of
                if not in_euclidean_vicinity((nx, ny), anchor, rng):
                    continue
            chosen = (nx, ny)
            break
        assert chosen is not None, f"No valid empty orthogonal neighbor around ({px}, {py})"
        resp = client.act(
            setup.game_id,
            player.token,
            "move",
            target_x=chosen[0],
            target_y=chosen[1],
        )
        assert resp.status_code == 200, f"Drain move failed ({resp.status_code}): {resp.text}"
        view = _extract_view(resp.json())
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


def _assert_single_line(text: str, *, field_name: str = "text") -> None:
    """Verify *text* is non-empty and strictly single-line (no CR/LF/Unicode line separators)."""
    assert isinstance(text, str) and text.strip(), f"Expected non-empty {field_name}, got {text!r}"
    for ch in _LINE_BREAK_CHARS:
        assert ch not in text, f"{field_name} must be single-line, found {ch!r} in {text!r}"


# ---------------------------------------------------------------------------
# F10: Elimination, AP Destruction & Killer Reveal (5 Category-Partition tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f10_t1_lethal_blow_vacates_tile_and_allows_reoccupation(
    api_client: ApiClient,
) -> None:
    """[F10 | Tier 1 | Category-Partition: Elimination tile lifecycle] (R2, AC3).

    Eliminating a player vacates their coordinates (x=None, y=None, status='eliminated')
    so another living player can immediately move onto the vacated tile.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=14)
    attacker = setup.host
    victim = setup.players[1]

    # Bring victim adjacent to attacker so attacker can step onto (vx, vy) after killing.
    _move_adjacent_to(api_client, setup, victim, attacker)
    victim_view = _get_self_view(api_client, setup.game_id, victim)
    vx = int(victim_view["self_state"]["x"])
    vy = int(victim_view["self_state"]["y"])

    for _ in range(3):
        atk_resp = api_client.act(
            setup.game_id,
            attacker.token,
            "attack",
            target_player_id=victim.player_id,
        )
        assert atk_resp.status_code == 200, atk_resp.text

    post_kill_view = _get_self_view(api_client, setup.game_id, attacker)
    victim_public = _find_player(_extract_players(post_kill_view), victim.player_id)
    assert _is_eliminated(victim_public)
    assert victim_public.get("x") is None
    assert victim_public.get("y") is None

    reoccupy_resp = api_client.act(
        setup.game_id,
        attacker.token,
        "move",
        target_x=vx,
        target_y=vy,
    )
    assert reoccupy_resp.status_code == 200, reoccupy_resp.text
    moved_view = _extract_view(reoccupy_resp.json())
    assert moved_view["self_state"]["x"] == vx
    assert moved_view["self_state"]["y"] == vy


@pytest.mark.tier1
def test_f10_t1_elimination_destroys_unspent_ap_no_looting(
    api_client: ApiClient,
) -> None:
    """[F10 | Tier 1 | Category-Partition: Victim AP stockpile destruction] (R2, AC1, AC3).

    When a victim holding unspent AP is eliminated, their AP is destroyed (zeroed)
    and the killer receives zero looted AP.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=14)
    attacker = setup.host
    victim = setup.players[1]

    # Move attacker into range while victim holds all 14 starting AP untouched.
    _move_into_vicinity(client=api_client, setup=setup, mover=attacker, target=victim)
    attacker_before = _get_self_view(api_client, setup.game_id, attacker)
    ap_before = int(attacker_before["self_state"]["ap"])

    victim_before = _get_self_view(api_client, setup.game_id, victim)
    assert int(victim_before["self_state"]["ap"]) == 14

    for _ in range(3):
        resp = api_client.act(
            setup.game_id,
            attacker.token,
            "attack",
            target_player_id=victim.player_id,
        )
        assert resp.status_code == 200, resp.text

    attacker_after = _get_self_view(api_client, setup.game_id, attacker)
    assert int(attacker_after["self_state"]["ap"]) == ap_before - 3

    victim_after = _get_self_view(api_client, setup.game_id, victim)
    assert _is_eliminated(victim_after["self_state"])
    assert int(victim_after["self_state"]["hearts"]) == 0
    assert int(victim_after["self_state"]["ap"]) == 0


@pytest.mark.tier1
def test_f10_t1_final_blow_killer_revealed_to_victim_and_public_feed(
    api_client: ApiClient,
) -> None:
    """[F10 | Tier 1 | Category-Partition: Multi-attacker final-blow attribution] (R2, AC1, AC3).

    Only the player delivering the lethal final blow is revealed as killer to the
    victim and public elimination feed; earlier non-lethal hits stay anonymous.
    """
    setup = setup_active_game(api_client, player_count=4, starting_points=16)
    p1 = setup.host
    p2 = setup.players[1]
    victim = setup.players[2]
    observer = setup.players[3]

    _move_into_vicinity(api_client, setup, p1, victim)
    _move_into_vicinity(api_client, setup, p2, victim)

    for _ in range(2):
        hit = api_client.act(setup.game_id, p1.token, "attack", target_player_id=victim.player_id)
        assert hit.status_code == 200, hit.text

    lethal = api_client.act(setup.game_id, p2.token, "attack", target_player_id=victim.player_id)
    assert lethal.status_code == 200, lethal.text

    observer_view = _get_self_view(api_client, setup.game_id, observer)
    victim_public = _find_player(_extract_players(observer_view), victim.player_id)
    assert _is_eliminated(victim_public)
    assert victim_public.get("killed_by_id") == p2.player_id
    assert victim_public.get("killed_by_name") == p2.name

    eliminations = observer_view.get("eliminations", [])
    assert len(eliminations) == 1
    assert eliminations[0]["victim_id"] == victim.player_id
    assert eliminations[0]["killer_id"] == p2.player_id
    assert eliminations[0]["killer_name"] == p2.name

    victim_view = _get_self_view(api_client, setup.game_id, victim)
    assert victim_view["self_state"].get("killed_by_id") == p2.player_id
    assert victim_view["self_state"].get("killed_by_name") == p2.name

    notices = victim_view.get("private_notices", [])
    dmg_notices = [n for n in notices if n.get("kind") == "damage_received"]
    elim_notices = [n for n in notices if n.get("kind") == "eliminated"]
    assert len(dmg_notices) == 2
    assert all(n.get("from_player_id") is None for n in dmg_notices)
    assert len(elim_notices) == 1
    assert elim_notices[0].get("from_player_id") == p2.player_id


@pytest.mark.tier1
def test_f10_t1_elimination_increments_jury_count(
    api_client: ApiClient,
) -> None:
    """[F10 | Tier 1 | Category-Partition: Jury membership transition on death] (R2, AC1).

    Each elimination increments ``jury_member_count`` while at least two living
    players remain and keeps the game status ``active``.
    """
    setup = setup_active_game(api_client, player_count=4, starting_points=16)
    host = setup.host
    p3 = setup.players[2]
    p4 = setup.players[3]

    initial_view = _get_self_view(api_client, setup.game_id, host)
    assert initial_view["jury_member_count"] == 0
    assert initial_view["status"] == "active"

    _eliminate_target(api_client, setup, host, p3)
    after_first = _get_self_view(api_client, setup.game_id, host)
    assert after_first["jury_member_count"] == 1
    assert after_first["status"] == "active"

    _eliminate_target(api_client, setup, host, p4)
    after_second = _get_self_view(api_client, setup.game_id, host)
    assert after_second["jury_member_count"] == 2
    assert after_second["status"] == "active"


@pytest.mark.tier1
def test_f10_t1_last_player_standing_finishes_game_and_sets_winner(
    api_client: ApiClient,
) -> None:
    """[F10 | Tier 1 | Category-Partition: Last Player Standing victory] (R2, AC1, AC3).

    Reducing the board to 1 living player transitions the game to ``finished``,
    sets ``winner_id``, and rejects further gameplay actions with ``GAME_NOT_ACTIVE``.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=12)
    host = setup.host
    opponent = setup.players[1]

    lethal_payload = _eliminate_target(api_client, setup, host, opponent)
    lethal_view = _extract_view(lethal_payload)
    event = _extract_event(lethal_payload)

    assert (lethal_payload.get("winner_id") or lethal_view.get("winner_id")) == host.player_id
    assert lethal_view["status"] == "finished"
    if event:
        assert event.get("type") == "elimination"
        assert event.get("victim_id") == opponent.player_id
        assert event.get("killer_id") == host.player_id
        assert event.get("winner_id") == host.player_id

    game_resp = api_client.get_game(setup.game_id, token=host.token)
    assert game_resp.status_code == 200
    game_body = game_resp.json()
    final_view = _extract_view(game_body)
    assert (game_body.get("status") or final_view.get("status")) == "finished"
    assert final_view.get("winner_id") == host.player_id

    post_win_act = api_client.act(setup.game_id, host.token, "extend_range")
    assert post_win_act.status_code in {400, 409}
    assert _extract_error_code(post_win_act.json()) == "GAME_NOT_ACTIVE"


# ---------------------------------------------------------------------------
# F11: Dead-Player Jury Voting (`3 votes = +1 AP`) (5 Category-Partition tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f11_t1_jury_three_votes_grants_plus_one_bonus_ap(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 1 | Category-Partition: Jury threshold met (3 votes -> +1 AP)] (R2, AC1, AC3).

    Three eliminated jurors voting for an alive candidate grant that candidate
    +1 AP Jury bonus (+2 AP total with the +1 AP session grant) at the next tick.
    """
    setup = setup_active_game(api_client, player_count=5, starting_points=16)
    host = setup.host
    candidate = setup.players[1]
    jurors = setup.players[2:]

    for juror in jurors:
        _eliminate_target(api_client, setup, host, juror)

    for juror in jurors:
        vote_resp = api_client.jury_vote(setup.game_id, juror.token, candidate.player_id)
        assert vote_resp.status_code == 200, vote_resp.text
        vote_view = _extract_view(vote_resp.json())
        assert vote_view["self_state"]["jury_vote_target_id"] == candidate.player_id

    host_ap_before = int(_get_self_view(api_client, setup.game_id, host)["self_state"]["ap"])
    cand_ap_before = int(_get_self_view(api_client, setup.game_id, candidate)["self_state"]["ap"])

    tick_resp = api_client.advance_session(setup.game_id, host_token=host.token)
    assert tick_resp.status_code == 200, tick_resp.text

    cand_after = _get_self_view(api_client, setup.game_id, candidate)
    host_after = _get_self_view(api_client, setup.game_id, host)

    assert int(cand_after["self_state"]["ap"]) == cand_ap_before + 2
    assert int(host_after["self_state"]["ap"]) == host_ap_before + 1

    cand_notice_kinds = {n.get("kind") for n in cand_after.get("private_notices", [])}
    assert "jury_bonus" in cand_notice_kinds
    assert "session_ap" in cand_notice_kinds
    host_notice_kinds = {n.get("kind") for n in host_after.get("private_notices", [])}
    assert "jury_bonus" not in host_notice_kinds


@pytest.mark.tier1
def test_f11_t1_jury_vote_update_and_retraction_abstain(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 1 | Category-Partition: Vote update & abstention] (R2, AC1, AC3).

    Jurors may switch their ballot to another alive candidate or pass ``null`` to
    abstain prior to the session tick; only the final ballot tally applies.
    """
    setup = setup_active_game(api_client, player_count=5, starting_points=16)
    host = setup.host
    p2 = setup.players[1]
    j1, j2, j3 = setup.players[2], setup.players[3], setup.players[4]

    for juror in (j1, j2, j3):
        _eliminate_target(api_client, setup, host, juror)

    # j1 votes P2 then switches to Host
    assert api_client.jury_vote(setup.game_id, j1.token, p2.player_id).status_code == 200
    j1_upd = api_client.jury_vote(setup.game_id, j1.token, host.player_id)
    assert j1_upd.status_code == 200
    assert _extract_view(j1_upd.json())["self_state"]["jury_vote_target_id"] == host.player_id

    # j2 votes Host
    assert api_client.jury_vote(setup.game_id, j2.token, host.player_id).status_code == 200

    # j3 votes P2 then retracts (abstains)
    assert api_client.jury_vote(setup.game_id, j3.token, p2.player_id).status_code == 200
    j3_abstain = api_client.jury_vote(setup.game_id, j3.token, None)
    assert j3_abstain.status_code == 200
    assert _extract_view(j3_abstain.json())["self_state"]["jury_vote_target_id"] is None

    host_ap_before = int(_get_self_view(api_client, setup.game_id, host)["self_state"]["ap"])
    p2_ap_before = int(_get_self_view(api_client, setup.game_id, p2)["self_state"]["ap"])

    tick_resp = api_client.advance_session(setup.game_id, host_token=host.token)
    assert tick_resp.status_code == 200

    # Host ended with 2 votes (< 3), P2 with 0 votes (< 3): base +1 AP only.
    assert int(_get_self_view(api_client, setup.game_id, host)["self_state"]["ap"]) == host_ap_before + 1
    assert int(_get_self_view(api_client, setup.game_id, p2)["self_state"]["ap"]) == p2_ap_before + 1


@pytest.mark.tier1
def test_f11_t1_jury_votes_reset_after_session_tick(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 1 | Category-Partition: Post-tick Jury ballot reset] (R2, AC1, AC3).

    After resolving a session tick, all Jury ballots clear so a second tick
    without re-voting grants no repeat Jury bonus.
    """
    setup = setup_active_game(api_client, player_count=5, starting_points=16)
    host = setup.host
    candidate = setup.players[1]
    jurors = setup.players[2:]

    for juror in jurors:
        _eliminate_target(api_client, setup, host, juror)
        assert api_client.jury_vote(setup.game_id, juror.token, candidate.player_id).status_code == 200

    cand_ap_before = int(_get_self_view(api_client, setup.game_id, candidate)["self_state"]["ap"])

    # Tick 1 awards +1 session + +1 jury bonus
    assert api_client.advance_session(setup.game_id, host_token=host.token).status_code == 200
    cand_after_t1 = _get_self_view(api_client, setup.game_id, candidate)
    assert int(cand_after_t1["self_state"]["ap"]) == cand_ap_before + 2

    for juror in jurors:
        juror_view = _get_self_view(api_client, setup.game_id, juror)
        assert juror_view["self_state"]["jury_vote_target_id"] is None

    # Tick 2 without new votes awards +1 base session AP only
    assert api_client.advance_session(setup.game_id, host_token=host.token).status_code == 200
    cand_after_t2 = _get_self_view(api_client, setup.game_id, candidate)
    assert int(cand_after_t2["self_state"]["ap"]) == cand_ap_before + 3


@pytest.mark.tier1
def test_f11_t1_jury_split_votes_under_threshold_award_no_bonus(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 1 | Category-Partition: Sub-threshold split vote deadlock] (R2, AC1).

    When 3 jurors split their ballots (2-1) so no candidate reaches 3 votes,
    neither candidate receives a Jury bonus.
    """
    setup = setup_active_game(api_client, player_count=5, starting_points=16)
    host = setup.host
    p2 = setup.players[1]
    j1, j2, j3 = setup.players[2], setup.players[3], setup.players[4]

    for juror in (j1, j2, j3):
        _eliminate_target(api_client, setup, host, juror)

    assert api_client.jury_vote(setup.game_id, j1.token, p2.player_id).status_code == 200
    assert api_client.jury_vote(setup.game_id, j2.token, p2.player_id).status_code == 200
    assert api_client.jury_vote(setup.game_id, j3.token, host.player_id).status_code == 200

    host_ap_before = int(_get_self_view(api_client, setup.game_id, host)["self_state"]["ap"])
    p2_ap_before = int(_get_self_view(api_client, setup.game_id, p2)["self_state"]["ap"])

    assert api_client.advance_session(setup.game_id, host_token=host.token).status_code == 200

    host_after = _get_self_view(api_client, setup.game_id, host)
    p2_after = _get_self_view(api_client, setup.game_id, p2)
    assert int(host_after["self_state"]["ap"]) == host_ap_before + 1
    assert int(p2_after["self_state"]["ap"]) == p2_ap_before + 1
    assert not any(n.get("kind") == "jury_bonus" for n in host_after.get("private_notices", []))
    assert not any(n.get("kind") == "jury_bonus" for n in p2_after.get("private_notices", []))


@pytest.mark.tier1
def test_f11_t1_jury_multiple_candidates_and_four_vote_cap(
    api_client: ApiClient,
) -> None:
    """[F11 | Tier 1 | Category-Partition: Binary >=3 cap & multi-winner cycle] (R2, AC1, AC3).

    In a single session cycle, 4 votes for one alive candidate still cap at +1 bonus
    (not +2), while a second alive candidate reaching 3 votes also earns +1 bonus.
    """
    setup = setup_active_game(api_client, player_count=9, starting_points=22)
    host = setup.host
    p2 = setup.players[1]
    jurors = setup.players[2:]  # 7 jurors

    for juror in jurors:
        _eliminate_target(api_client, setup, host, juror)

    # 4 jurors vote for P2; 3 jurors vote for Host
    for juror in jurors[:4]:
        assert api_client.jury_vote(setup.game_id, juror.token, p2.player_id).status_code == 200
    for juror in jurors[4:]:
        assert api_client.jury_vote(setup.game_id, juror.token, host.player_id).status_code == 200

    host_ap_before = int(_get_self_view(api_client, setup.game_id, host)["self_state"]["ap"])
    p2_ap_before = int(_get_self_view(api_client, setup.game_id, p2)["self_state"]["ap"])

    assert api_client.advance_session(setup.game_id, host_token=host.token).status_code == 200

    host_after = _get_self_view(api_client, setup.game_id, host)
    p2_after = _get_self_view(api_client, setup.game_id, p2)
    assert int(p2_after["self_state"]["ap"]) == p2_ap_before + 2
    assert int(host_after["self_state"]["ap"]) == host_ap_before + 2


# ---------------------------------------------------------------------------
# F12: 24h Session Scheduler & Zero-Point Rule (5 Category-Partition tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f12_t1_session_tick_grants_one_ap_to_alive_only(
    api_client: ApiClient,
) -> None:
    """[F12 | Tier 1 | Category-Partition: Living vs eliminated session grant] (R3, AC4).

    Advancing a 24h session increments ``session_number`` and grants +1 AP
    (plus a ``session_ap`` notice) to living players only, leaving eliminated players at 0 AP.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=14)
    host = setup.host
    p2 = setup.players[1]
    eliminated = setup.players[2]

    _eliminate_target(api_client, setup, host, eliminated)

    host_before = _get_self_view(api_client, setup.game_id, host)
    p2_before = _get_self_view(api_client, setup.game_id, p2)
    assert host_before["session_number"] == 0
    host_ap_before = int(host_before["self_state"]["ap"])
    p2_ap_before = int(p2_before["self_state"]["ap"])

    tick_resp = api_client.advance_session(setup.game_id, host_token=host.token)
    assert tick_resp.status_code == 200, tick_resp.text

    host_after = _get_self_view(api_client, setup.game_id, host)
    p2_after = _get_self_view(api_client, setup.game_id, p2)
    elim_after = _get_self_view(api_client, setup.game_id, eliminated)

    assert host_after["session_number"] == 1
    assert int(host_after["self_state"]["ap"]) == host_ap_before + 1
    assert int(p2_after["self_state"]["ap"]) == p2_ap_before + 1
    assert int(elim_after["self_state"]["ap"]) == 0
    assert _is_eliminated(elim_after["self_state"])
    assert any(n.get("kind") == "session_ap" for n in host_after.get("private_notices", []))
    assert any(n.get("kind") == "session_ap" for n in p2_after.get("private_notices", []))


@pytest.mark.tier1
def test_f12_t1_zero_ap_player_remains_active_and_on_grid(
    api_client: ApiClient,
) -> None:
    """[F12 | Tier 1 | Category-Partition: Zero-Point active persistence] (R3, AC4).

    Spending down to 0 AP keeps the player alive on their grid tile, never kicking
    or eliminating them.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=1)
    host = setup.host

    view = _drain_ap_via_moves(api_client, setup, host)
    assert int(view["self_state"]["ap"]) == 0
    assert _is_alive(view["self_state"])
    hx, hy = view["self_state"]["x"], view["self_state"]["y"]
    assert hx is not None and hy is not None

    public_view = _get_self_view(api_client, setup.game_id, setup.players[1])
    host_pub = _find_player(_extract_players(public_view), host.player_id)
    assert _is_alive(host_pub)
    assert (host_pub["x"], host_pub["y"]) == (hx, hy)
    assert public_view["jury_member_count"] == 0
    assert public_view.get("eliminations", []) == []
    assert public_view["status"] == "active"


@pytest.mark.tier1
def test_f12_t1_zero_ap_player_blocked_from_all_actions(
    api_client: ApiClient,
) -> None:
    """[F12 | Tier 1 | Category-Partition: Zero-Point action lockout] (R3, AC4).

    A living player at 0 AP is rejected with ``INSUFFICIENT_AP`` across all 4 core
    actions (move, attack, give_ap, extend_range) with zero state mutation.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=10)
    host = setup.host
    p2 = setup.players[1]

    # Bring P2 within range R=3 of Host, then drain Host to 0 AP
    _move_into_vicinity(api_client, setup, p2, host)
    host_view = _drain_ap_via_moves(api_client, setup, host)
    hx, hy = int(host_view["self_state"]["x"]), int(host_view["self_state"]["y"])

    p2_entry = _find_player(_extract_players(host_view), p2.player_id)
    p2_pos = (int(p2_entry["x"]), int(p2_entry["y"]))
    empty_neighbor = next(
        (hx + dx, hy + dy)
        for dx, dy in _ORTHOGONAL_DELTAS
        if 0 <= hx + dx < setup.grid_size
        and 0 <= hy + dy < setup.grid_size
        and (hx + dx, hy + dy) != p2_pos
    )

    attempts = [
        api_client.act(
            setup.game_id,
            host.token,
            "move",
            target_x=empty_neighbor[0],
            target_y=empty_neighbor[1],
        ),
        api_client.act(setup.game_id, host.token, "attack", target_player_id=p2.player_id),
        api_client.act(setup.game_id, host.token, "give_ap", target_player_id=p2.player_id),
        api_client.act(setup.game_id, host.token, "extend_range"),
    ]
    for resp in attempts:
        assert resp.status_code in {400, 409}, f"Expected 400/409, got {resp.status_code}: {resp.text}"
        assert _extract_error_code(resp.json()) == "INSUFFICIENT_AP"

    host_after = _get_self_view(api_client, setup.game_id, host)
    p2_after = _get_self_view(api_client, setup.game_id, p2)
    assert int(host_after["self_state"]["ap"]) == 0
    assert (host_after["self_state"]["x"], host_after["self_state"]["y"]) == (hx, hy)
    assert int(host_after["self_state"]["range"]) == 3
    assert int(p2_after["self_state"]["hearts"]) == 3


@pytest.mark.tier1
def test_f12_t1_zero_ap_player_unblocked_by_session_tick(
    api_client: ApiClient,
) -> None:
    """[F12 | Tier 1 | Category-Partition: Recovery via 24h session tick] (R3, AC4).

    A player starting at 0 AP is blocked from moving until a session tick grants
    +1 AP, after which they can execute a move normally.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=0)
    host = setup.host

    view = _get_self_view(api_client, setup.game_id, host)
    hx, hy = int(view["self_state"]["x"]), int(view["self_state"]["y"])
    p2_entry = _find_player(_extract_players(view), setup.players[1].player_id)
    p2_pos = (int(p2_entry["x"]), int(p2_entry["y"]))
    dest = next(
        (hx + dx, hy + dy)
        for dx, dy in _ORTHOGONAL_DELTAS
        if 0 <= hx + dx < setup.grid_size
        and 0 <= hy + dy < setup.grid_size
        and (hx + dx, hy + dy) != p2_pos
    )

    blocked = api_client.act(
        setup.game_id, host.token, "move", target_x=dest[0], target_y=dest[1]
    )
    assert blocked.status_code in {400, 409}
    assert _extract_error_code(blocked.json()) == "INSUFFICIENT_AP"

    assert api_client.advance_session(setup.game_id, host_token=host.token).status_code == 200
    unlocked = _get_self_view(api_client, setup.game_id, host)
    assert int(unlocked["self_state"]["ap"]) == 1
    assert unlocked["session_number"] == 1

    moved = api_client.act(
        setup.game_id, host.token, "move", target_x=dest[0], target_y=dest[1]
    )
    assert moved.status_code == 200, moved.text
    moved_view = _extract_view(moved.json())
    assert (moved_view["self_state"]["x"], moved_view["self_state"]["y"]) == dest
    assert int(moved_view["self_state"]["ap"]) == 0


@pytest.mark.tier1
def test_f12_t1_zero_ap_player_unblocked_by_give_ap_anytime(
    api_client: ApiClient,
) -> None:
    """[F12 | Tier 1 | Category-Partition: Recovery via give_ap & 24/7 spending] (R3, AC4).

    A 0 AP player receiving an in-range ``give_ap`` transfer mid-session (without a
    session tick) immediately recovers actionability and may spend AP anytime.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=10)
    host = setup.host
    p2 = setup.players[1]

    # Drain P2 to 0 AP, then bring Host into range R=3 of P2
    p2_zero = _drain_ap_via_moves(api_client, setup, p2)
    assert int(p2_zero["self_state"]["ap"]) == 0
    _move_into_vicinity(api_client, setup, host, p2)

    p2x, p2y = int(p2_zero["self_state"]["x"]), int(p2_zero["self_state"]["y"])
    host_view = _get_self_view(api_client, setup.game_id, host)
    host_pos = (int(host_view["self_state"]["x"]), int(host_view["self_state"]["y"]))
    p2_dest = next(
        (p2x + dx, p2y + dy)
        for dx, dy in _ORTHOGONAL_DELTAS
        if 0 <= p2x + dx < setup.grid_size
        and 0 <= p2y + dy < setup.grid_size
        and (p2x + dx, p2y + dy) != host_pos
    )

    blocked = api_client.act(
        setup.game_id, p2.token, "move", target_x=p2_dest[0], target_y=p2_dest[1]
    )
    assert blocked.status_code in {400, 409}
    assert _extract_error_code(blocked.json()) == "INSUFFICIENT_AP"

    gift_resp = api_client.act(
        setup.game_id, host.token, "give_ap", target_player_id=p2.player_id
    )
    assert gift_resp.status_code == 200, gift_resp.text

    p2_recovered = _get_self_view(api_client, setup.game_id, p2)
    assert p2_recovered["session_number"] == 0
    assert int(p2_recovered["self_state"]["ap"]) == 1

    moved = api_client.act(
        setup.game_id, p2.token, "move", target_x=p2_dest[0], target_y=p2_dest[1]
    )
    assert moved.status_code == 200, moved.text
    moved_view = _extract_view(moved.json())
    assert (moved_view["self_state"]["x"], moved_view["self_state"]["y"]) == p2_dest
    assert int(moved_view["self_state"]["ap"]) == 0


# ---------------------------------------------------------------------------
# F13: Fog of War State Projection & Host Equality (5 Category-Partition tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f13_t1_public_view_redacts_all_opponent_private_stats(
    api_client: ApiClient,
) -> None:
    """[F13 | Tier 1 | Category-Partition: Public vs private stat projection] (R1, R2, AC6).

    Authenticated ``GET /api/games/{id}`` exposes each viewer's own AP, hearts, and
    range in ``self_state`` while stripping private stats and credentials from all opponents.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=12)
    p2 = setup.players[1]
    p3 = setup.players[2]

    _move_into_vicinity(api_client, setup, p2, p3)
    assert api_client.act(setup.game_id, p2.token, "extend_range").status_code == 200
    assert (
        api_client.act(setup.game_id, p2.token, "attack", target_player_id=p3.player_id).status_code
        == 200
    )

    all_ids = [p.player_id for p in setup.players]
    forbidden_public_keys = {"ap", "hearts", "range", "email", "token", "jury_vote_target_id"}

    for player in setup.players:
        resp = api_client.get_game(setup.game_id, token=player.token)
        assert resp.status_code == 200
        body = resp.json()
        assert_fog_of_war_redacted(body, viewer_id=player.player_id, known_opponent_ids=all_ids)
        for pub_entry in _extract_players(body):
            assert not (forbidden_public_keys & set(pub_entry.keys()))

    p2_self = _get_self_view(api_client, setup.game_id, p2)["self_state"]
    p3_self = _get_self_view(api_client, setup.game_id, p3)["self_state"]
    assert int(p2_self["range"]) == 4
    assert int(p3_self["hearts"]) == 2


@pytest.mark.tier1
def test_f13_t1_host_equal_visibility_no_admin_leaks(
    api_client: ApiClient,
) -> None:
    """[F13 | Tier 1 | Category-Partition: Host equality under Fog of War] (R1, AC5, AC6).

    Once active, the Host sees the exact same redacted public board and Fog of War
    constraints as any ordinary player, with zero visibility into opponent stats or events.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=14)
    host = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]

    _move_into_vicinity(api_client, setup, p2, p3)
    assert api_client.act(setup.game_id, p2.token, "extend_range").status_code == 200
    assert (
        api_client.act(setup.game_id, p2.token, "give_ap", target_player_id=p3.player_id).status_code
        == 200
    )
    assert (
        api_client.act(setup.game_id, p3.token, "attack", target_player_id=p2.player_id).status_code
        == 200
    )

    host_resp = api_client.get_game(setup.game_id, token=host.token)
    p3_resp = api_client.get_game(setup.game_id, token=p3.token)
    assert host_resp.status_code == 200 and p3_resp.status_code == 200

    host_body = host_resp.json()
    p3_body = p3_resp.json()
    all_ids = [p.player_id for p in setup.players]
    assert_fog_of_war_redacted(host_body, viewer_id=host.player_id, known_opponent_ids=all_ids)

    assert _extract_players(host_body) == _extract_players(p3_body)
    host_view = _extract_view(host_body)
    assert host_view["self_state"]["player_id"] == host.player_id
    assert host_view.get("pending_requests", []) == []
    assert host_view.get("private_notices", []) == []


@pytest.mark.tier1
def test_f13_t1_non_lethal_attack_hides_attacker_from_victim_and_peers(
    api_client: ApiClient,
) -> None:
    """[F13 | Tier 1 | Category-Partition: Non-lethal combat anonymity] (R2, AC1, AC6).

    A non-lethal attack reduces the victim's hearts and sends a ``damage_received``
    notice with ``from_player_id=None``, hiding the attacker from victim and peers.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=12)
    p1 = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]

    _move_into_vicinity(api_client, setup, p1, p2)
    atk_resp = api_client.act(setup.game_id, p1.token, "attack", target_player_id=p2.player_id)
    assert atk_resp.status_code == 200, atk_resp.text

    all_ids = [p.player_id for p in setup.players]
    assert_fog_of_war_redacted(atk_resp.json(), viewer_id=p1.player_id, known_opponent_ids=all_ids)

    for viewer in setup.players:
        resp = api_client.get_game(setup.game_id, token=viewer.token)
        assert resp.status_code == 200
        assert_fog_of_war_redacted(resp.json(), viewer_id=viewer.player_id, known_opponent_ids=all_ids)

    p2_view = _get_self_view(api_client, setup.game_id, p2)
    assert int(p2_view["self_state"]["hearts"]) == 2
    dmg_notices = [n for n in p2_view.get("private_notices", []) if n.get("kind") == "damage_received"]
    assert len(dmg_notices) == 1
    assert dmg_notices[0].get("from_player_id") is None

    p3_view = _get_self_view(api_client, setup.game_id, p3)
    assert p3_view.get("private_notices", []) == []


@pytest.mark.tier1
def test_f13_t1_give_ap_private_to_giver_and_receiver_only(
    api_client: ApiClient,
) -> None:
    """[F13 | Tier 1 | Category-Partition: Private give_ap & extend_range visibility] (R2, AC6).

    AP gifts notify only the receiver (with giver ID) and remain completely invisible
    to third-party observers under Fog of War.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=12)
    p1 = setup.host
    p2 = setup.players[1]
    p3 = setup.players[2]

    _move_into_vicinity(api_client, setup, p1, p2)
    gift_resp = api_client.act(setup.game_id, p1.token, "give_ap", target_player_id=p2.player_id)
    assert gift_resp.status_code == 200, gift_resp.text

    all_ids = [p.player_id for p in setup.players]
    assert_fog_of_war_redacted(gift_resp.json(), viewer_id=p1.player_id, known_opponent_ids=all_ids)

    for viewer in setup.players:
        resp = api_client.get_game(setup.game_id, token=viewer.token)
        assert resp.status_code == 200
        assert_fog_of_war_redacted(resp.json(), viewer_id=viewer.player_id, known_opponent_ids=all_ids)

    p2_view = _get_self_view(api_client, setup.game_id, p2)
    assert int(p2_view["self_state"]["ap"]) == 13
    ap_notices = [n for n in p2_view.get("private_notices", []) if n.get("kind") == "ap_received"]
    assert len(ap_notices) == 1
    assert ap_notices[0].get("from_player_id") == p1.player_id

    p3_view = _get_self_view(api_client, setup.game_id, p3)
    assert p3_view.get("private_notices", []) == []


@pytest.mark.tier1
def test_f13_t1_unauthenticated_get_game_omits_self_view_and_pending(
    api_client: ApiClient,
) -> None:
    """[F13 | Tier 1 | Category-Partition: Unauthenticated observer projection] (R1, AC6).

    Calling ``GET /api/games/{id}`` without ``X-Player-Token`` returns public grid/roster
    metadata only, omitting ``self_view`` and all private stats or credentials.
    """
    setup = setup_active_game(api_client, player_count=3, starting_points=3)
    resp = api_client.get_game(setup.game_id, token=None)
    assert resp.status_code == 200, resp.text
    body = resp.json()

    all_ids = [p.player_id for p in setup.players]
    assert_fog_of_war_redacted(body, viewer_id="__anon__", known_opponent_ids=all_ids)
    assert body.get("self_view") is None
    assert int(body["grid_size"]) == setup.grid_size
    assert len(_extract_players(body)) == 3
    assert "pending_requests" not in body


# ---------------------------------------------------------------------------
# F14: Optional One-Line Session Email Bot (5 Category-Partition tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f14_t1_outbox_emits_single_line_only_on_session_tick(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F14 | Tier 1 | Category-Partition: Outbox mode & trigger discipline] (R1, AC5).

    Outbox notifications emit zero emails during lobby/start/move/extend/gift/attack
    and emit one strictly single-line summary per living emailed player on session tick.
    """
    setup = setup_active_game(
        api_client,
        player_count=2,
        starting_points=10,
        host_email="host@worldpeace.test",
        player_emails=["p2@worldpeace.test"],
    )
    host = setup.host
    p2 = setup.players[1]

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

    assert live_server.read_outbox() == []

    tick_resp = api_client.advance_session(setup.game_id, host_token=host.token)
    assert tick_resp.status_code == 200, tick_resp.text

    records = live_server.read_outbox()
    assert len(records) == 2
    assert {r["to"] for r in records} == {"host@worldpeace.test", "p2@worldpeace.test"}

    expected_keys = {
        "to",
        "subject",
        "body",
        "game_id",
        "player_id",
        "session_number",
        "boundary_ts",
        "sent_at",
    }
    for rec in records:
        assert expected_keys <= set(rec.keys())
        assert rec["game_id"] == setup.game_id
        assert rec["session_number"] == 1
        _assert_single_line(rec["subject"], field_name="subject")
        _assert_single_line(rec["body"], field_name="body")


@pytest.mark.tier1
def test_f14_t1_smtp_mode_captures_single_line_emails(
    tmp_path: Path,
) -> None:
    """[F14 | Tier 1 | Category-Partition: SMTP delivery mode] (R1, AC5).

    With ``WORLDPEACE_EMAIL_MODE=smtp``, the server delivers strictly single-line
    emails to the configured SMTP server solely upon session-start point acquisition.
    """
    server = start_live_server(
        tmp_path / "smtp_mode",
        extra_env={"WORLDPEACE_EMAIL_MODE": "smtp"},
    )
    try:
        with ApiClient(server.base_url) as client:
            setup = setup_active_game(
                client,
                player_count=2,
                starting_points=2,
                host_email="host-smtp@worldpeace.test",
                player_emails=["p2-smtp@worldpeace.test"],
            )
            assert server.read_captured_emails() == []

            tick_resp = client.advance_session(setup.game_id, host_token=setup.host.token)
            assert tick_resp.status_code == 200, tick_resp.text

            captured = server.read_captured_emails()
            assert len(captured) == 2
            recipients = {addr for email_msg in captured for addr in email_msg.rcpt_to}
            assert recipients == {"host-smtp@worldpeace.test", "p2-smtp@worldpeace.test"}

            for email_msg in captured:
                _assert_single_line(email_msg.subject, field_name="smtp subject")
                _assert_single_line(email_msg.body, field_name="smtp body")
                assert "1 AP" in email_msg.body
    finally:
        server.stop()


@pytest.mark.tier1
def test_f14_t1_email_excludes_eliminated_and_no_email_players(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F14 | Tier 1 | Category-Partition: Recipient eligibility filtering] (R1, AC5).

    Session emails are sent only to living players who provided an email address,
    excluding both email-less living players and eliminated players.
    """
    setup = setup_active_game(
        api_client,
        player_count=4,
        starting_points=14,
        host_email="host@worldpeace.test",
        player_emails=[None, "p3@worldpeace.test", "p4@worldpeace.test"],
    )
    host = setup.host
    p3 = setup.players[2]

    _eliminate_target(api_client, setup, host, p3)
    assert live_server.read_outbox() == []

    tick_resp = api_client.advance_session(setup.game_id, host_token=host.token)
    assert tick_resp.status_code == 200, tick_resp.text

    records = live_server.read_outbox()
    assert len(records) == 2
    assert {r["to"] for r in records} == {"host@worldpeace.test", "p4@worldpeace.test"}
    for rec in records:
        _assert_single_line(rec["body"], field_name="body")


@pytest.mark.tier1
def test_f14_t1_email_disabled_mode_emits_zero_emails(
    tmp_path: Path,
) -> None:
    """[F14 | Tier 1 | Category-Partition: Disabled notification mode] (R1, AC5).

    With ``WORLDPEACE_EMAIL_MODE=disabled``, advancing a session grants +1 AP as usual
    while emitting zero outbox records and zero SMTP emails.
    """
    server = start_live_server(
        tmp_path / "disabled_email",
        extra_env={"WORLDPEACE_EMAIL_MODE": "disabled"},
    )
    try:
        with ApiClient(server.base_url) as client:
            setup = setup_active_game(
                client,
                player_count=2,
                starting_points=1,
                host_email="host-off@worldpeace.test",
                player_emails=["p2-off@worldpeace.test"],
            )
            tick_resp = client.advance_session(setup.game_id, host_token=setup.host.token)
            assert tick_resp.status_code == 200, tick_resp.text

            assert server.read_outbox() == []
            assert server.read_captured_emails() == []

            for player in setup.players:
                view = _get_self_view(client, setup.game_id, player)
                assert int(view["self_state"]["ap"]) == 2
    finally:
        server.stop()


@pytest.mark.tier1
def test_f14_t1_email_includes_jury_bonus_in_single_line_summary(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """[F14 | Tier 1 | Category-Partition: Jury bonus single-line summary] (R1, R2, AC5).

    When a living player earns a Jury bonus alongside the session drop, their single
    session email reflects ``+2 AP`` in one newline-free summary line.
    """
    setup = setup_active_game(
        api_client,
        player_count=5,
        starting_points=16,
        host_email="host@worldpeace.test",
        player_emails=[
            "p2@worldpeace.test",
            "p3@worldpeace.test",
            "p4@worldpeace.test",
            "p5@worldpeace.test",
        ],
    )
    host = setup.host
    p2 = setup.players[1]
    jurors = setup.players[2:]

    for juror in jurors:
        _eliminate_target(api_client, setup, host, juror)
        assert api_client.jury_vote(setup.game_id, juror.token, p2.player_id).status_code == 200

    assert live_server.read_outbox() == []

    tick_resp = api_client.advance_session(setup.game_id, host_token=host.token)
    assert tick_resp.status_code == 200, tick_resp.text

    records = live_server.read_outbox()
    assert len(records) == 2
    by_recipient = {r["to"]: r for r in records}
    assert set(by_recipient.keys()) == {"host@worldpeace.test", "p2@worldpeace.test"}

    p2_mail = by_recipient["p2@worldpeace.test"]
    _assert_single_line(p2_mail["subject"], field_name="subject")
    _assert_single_line(p2_mail["body"], field_name="body")
    assert "+2 AP" in p2_mail["body"] or "2 AP" in p2_mail["body"]
