"""Tier 2 Boundary Value Analysis & Error-Path E2E tests for Features F1–F3.

Covers Central Host Auth (F1), Host 5-Control Lobby Boundaries (F2), and
Player Registration & Country Avatar Bounds (F3).

All tests are strictly opaque-box: they interact exclusively through HTTP REST
endpoints using ``tests.e2e.helpers`` / ``httpx`` and never import ``worldpeace.*``.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import httpx
import pytest

from tests.e2e.helpers.client import (
    ApiClient,
    assert_fog_of_war_redacted,
    expected_grid_size,
    in_euclidean_vicinity,
    setup_active_game,
)


# ---------------------------------------------------------------------------
# Local opaque-box response extractors & dynamic positioning helpers
# ---------------------------------------------------------------------------


def _extract_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the PlayerGameView dictionary from GET /games/{id} or POST /actions."""
    if isinstance(payload.get("self_view"), dict):
        return payload["self_view"]
    if isinstance(payload.get("view"), dict):
        return payload["view"]
    return payload


def _extract_players(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the public player list across GET /games/{id} and POST /actions shapes."""
    if isinstance(payload.get("players_public"), list):
        return payload["players_public"]
    view = _extract_view(payload)
    if isinstance(view.get("players"), list):
        return view["players"]
    if isinstance(view.get("players_public"), list):
        return view["players_public"]
    return []


def _extract_self_state(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the viewer's private self_state dictionary."""
    view = _extract_view(payload)
    self_state = view.get("self_state") or view.get("self")
    assert isinstance(self_state, dict), f"Missing self_state in payload: {payload!r}"
    return self_state


def _find_player(players: list[dict[str, Any]], player_id: str) -> dict[str, Any]:
    """Find a PublicPlayerView entry by player_id."""
    for player in players:
        if player.get("player_id") == player_id or player.get("id") == player_id:
            return player
    raise AssertionError(f"Player {player_id!r} not found in players list: {players!r}")


def _is_player_alive(player: dict[str, Any]) -> bool:
    """Determine alive state from PublicPlayerView.status and optional alive bool."""
    if isinstance(player.get("alive"), bool):
        return player["alive"]
    return str(player.get("status", "")).lower() == "alive"


def _extract_error_code(resp: httpx.Response) -> str | None:
    """Safely extract canonical error code from JSON error shapes (code or detail.code)."""
    try:
        data = resp.json()
    except ValueError:
        return None
    if isinstance(data, dict):
        code = data.get("code")
        if code is not None:
            return str(code)
        detail = data.get("detail")
        if isinstance(detail, dict) and detail.get("code") is not None:
            return str(detail["code"])
    return None


def _bfs_path_into_range(
    start: tuple[int, int],
    target: tuple[int, int],
    grid_size: int,
    blocked: set[tuple[int, int]],
    rng: int = 3,
) -> list[tuple[int, int]]:
    """Find shortest orthogonal path from ``start`` to any free cell within ``rng`` of ``target``."""
    if in_euclidean_vicinity(start, target, rng):
        return []
    queue: deque[tuple[tuple[int, int], list[tuple[int, int]]]] = deque([(start, [])])
    visited: set[tuple[int, int]] = {start}
    while queue:
        (cx, cy), path = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            nxt = (nx, ny)
            if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                continue
            if nxt in visited or nxt in blocked:
                continue
            new_path = [*path, nxt]
            if in_euclidean_vicinity(nxt, target, rng):
                return new_path
            visited.add(nxt)
            queue.append((nxt, new_path))
    raise AssertionError(
        f"No path from {start} into range {rng} of {target} on {grid_size}x{grid_size}"
    )


def _finish_two_player_game(
    api_client: ApiClient,
    game_id: str,
    host_id: str,
    host_token: str,
    target_id: str,
) -> dict[str, Any]:
    """Move host into Euclidean range 3 of target and eliminate target to finish game."""
    body = api_client.get_game(game_id, token=host_token).json()
    grid_size = int(body["grid_size"])
    players = _extract_players(body)
    host_pub = _find_player(players, host_id)
    target_pub = _find_player(players, target_id)
    start = (int(host_pub["x"]), int(host_pub["y"]))
    target_pos = (int(target_pub["x"]), int(target_pub["y"]))

    path = _bfs_path_into_range(start, target_pos, grid_size, blocked={target_pos}, rng=3)
    for step_x, step_y in path:
        mv = api_client.act(
            game_id,
            host_token,
            "move",
            target_x=step_x,
            target_y=step_y,
        )
        assert mv.status_code == 200, mv.text

    for _ in range(3):
        atk = api_client.act(
            game_id,
            host_token,
            "attack",
            target_player_id=target_id,
        )
        assert atk.status_code == 200, atk.text

    finished_body = api_client.get_game(game_id, token=host_token).json()
    assert finished_body["status"] == "finished"
    assert finished_body["winner_id"] == host_id
    return finished_body


# ---------------------------------------------------------------------------
# Feature F1 — Central Host Game Engine & Auth (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f01_t2_missing_token_rejected_on_protected_endpoints(
    api_client: ApiClient,
) -> None:
    """Feature F1 | Tier 2 | Boundary Value Analysis: Missing X-Player-Token rejected on all 5 protected endpoints.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    create_resp = api_client.create_game(
        host_name="AuthHost",
        host_country="NO",
        max_players=4,
        starting_points=2,
    )
    assert create_resp.status_code == 201, create_resp.text
    lobby_created = create_resp.json()
    lobby_id = lobby_created["game_id"]
    host_token = lobby_created["host_token"]

    pending_join = api_client.join_game(lobby_id, player_name="PendingOne", country_code="SA")
    assert pending_join.status_code == 202, pending_join.text
    pending_id = pending_join.json()["player_id"]

    lobby_seq_before = api_client.get_game(lobby_id, token=host_token).json()["state_seq"]

    active_setup = setup_active_game(api_client, player_count=2, starting_points=2)
    active_seq_before = active_setup.views[active_setup.host.player_id]["state_seq"]

    with httpx.Client(base_url=api_client.base_url, timeout=10.0) as raw:
        cfg_resp = raw.patch(f"/api/games/{lobby_id}/config", json={"max_players": 6})
        dec_resp = raw.post(
            f"/api/games/{lobby_id}/players/{pending_id}/decision",
            json={"approved": True},
        )
        start_resp = raw.post(f"/api/games/{lobby_id}/start")
        act_resp = raw.post(
            f"/api/games/{active_setup.game_id}/actions",
            json={"action_type": "extend_range"},
        )
        vote_resp = raw.post(
            f"/api/games/{active_setup.game_id}/jury-vote",
            json={"candidate_id": active_setup.host.player_id},
        )

    for label, resp in (
        ("PATCH /config", cfg_resp),
        ("POST /decision", dec_resp),
        ("POST /start", start_resp),
        ("POST /actions", act_resp),
        ("POST /jury-vote", vote_resp),
    ):
        assert resp.status_code in {401, 403}, f"{label} expected 401/403, got {resp.status_code}: {resp.text}"

    lobby_after = api_client.get_game(lobby_id, token=host_token).json()
    assert lobby_after["state_seq"] == lobby_seq_before
    assert lobby_after["status"] == "lobby"
    assert lobby_after["config"]["max_players"] == 4
    assert lobby_after["pending_requests_count"] == 1

    active_after = api_client.get_game(
        active_setup.game_id, token=active_setup.host.token
    ).json()
    assert active_after["state_seq"] == active_seq_before
    assert active_after["status"] == "active"


@pytest.mark.tier2
def test_f01_t2_empty_whitespace_and_malformed_tokens_rejected(
    api_client: ApiClient,
) -> None:
    """Feature F1 | Tier 2 | Boundary Value Analysis: Empty, whitespace, and forged tokens rejected.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=2)
    lobby_resp = api_client.create_game(host_name="LobbyOwner", host_country="NO")
    assert lobby_resp.status_code == 201, lobby_resp.text
    lobby_id = lobby_resp.json()["game_id"]
    lobby_host_token = lobby_resp.json()["host_token"]

    pending = api_client.join_game(lobby_id, player_name="Waiter", country_code="SA")
    assert pending.status_code == 202, pending.text
    pending_id = pending.json()["player_id"]

    active_seq_before = setup.views[setup.host.player_id]["state_seq"]
    lobby_seq_before = api_client.get_game(lobby_id, token=lobby_host_token).json()["state_seq"]

    for bad_token in ("", "   ", "invalid-forged-xyz"):
        cfg = api_client.update_config(lobby_id, bad_token, starting_points=5)
        dec = api_client.decide_player(lobby_id, bad_token, pending_id, approved=True)
        start = api_client.start_game(lobby_id, bad_token)
        act = api_client.act(setup.game_id, bad_token, "extend_range")
        vote = api_client.jury_vote(setup.game_id, bad_token, setup.host.player_id)

        for label, resp in (
            ("PATCH /config", cfg),
            ("POST /decision", dec),
            ("POST /start", start),
            ("POST /actions", act),
            ("POST /jury-vote", vote),
        ):
            assert resp.status_code in {401, 403}, (
                f"{label} with token={bad_token!r} expected 401/403, got {resp.status_code}: {resp.text}"
            )

        get_resp = api_client.get_game(setup.game_id, token=bad_token)
        assert get_resp.status_code in {200, 401, 403}, get_resp.text
        if get_resp.status_code == 200:
            body = get_resp.json()
            assert body.get("self_view") is None
            assert _extract_view(body).get("self_state") is None
            assert_fog_of_war_redacted(
                body,
                viewer_id="__anonymous__",
                known_opponent_ids=[p.player_id for p in setup.players],
            )

    assert api_client.get_game(lobby_id, token=lobby_host_token).json()["state_seq"] == lobby_seq_before
    assert api_client.get_game(setup.game_id, token=setup.host.token).json()["state_seq"] == active_seq_before


@pytest.mark.tier2
def test_f01_t2_pending_and_rejected_tokens_blocked_from_actions(
    api_client: ApiClient,
) -> None:
    """Feature F1 | Tier 2 | Boundary Value Analysis: Pending and rejected player tokens blocked in lobby and active game.

    Maps to ORIGINAL_REQUEST.md R1, AC3, AC6.
    """
    create_resp = api_client.create_game(
        host_name="HostGate",
        host_country="NO",
        max_players=4,
        starting_points=3,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_id = created["host_id"]
    host_token = created["host_token"]

    p2_join = api_client.join_game(game_id, player_name="ApprovedP2", country_code="SA")
    assert p2_join.status_code == 202, p2_join.text
    p2_id = p2_join.json()["player_id"]
    assert (
        api_client.decide_player(game_id, host_token, p2_id, approved=True).status_code == 200
    )

    p3_join = api_client.join_game(game_id, player_name="StillPending", country_code="GB")
    assert p3_join.status_code == 202, p3_join.text
    p3_token = p3_join.json()["player_token"]

    p4_join = api_client.join_game(game_id, player_name="DeniedP4", country_code="BN")
    assert p4_join.status_code == 202, p4_join.text
    p4_id = p4_join.json()["player_id"]
    p4_token = p4_join.json()["player_token"]
    assert (
        api_client.decide_player(game_id, host_token, p4_id, approved=False).status_code == 200
    )

    # Phase 1: Lobby state rejections
    seq_lobby = api_client.get_game(game_id, token=host_token).json()["state_seq"]
    for label, tok in (("pending", p3_token), ("rejected", p4_token)):
        act_resp = api_client.act(game_id, tok, "extend_range")
        vote_resp = api_client.jury_vote(game_id, tok, host_id)
        assert act_resp.status_code in {400, 403, 409}, f"lobby {label} act: {act_resp.text}"
        assert vote_resp.status_code in {400, 403, 409}, f"lobby {label} vote: {vote_resp.text}"
    assert api_client.get_game(game_id, token=host_token).json()["state_seq"] == seq_lobby

    # Phase 2: Active game rejections
    assert api_client.start_game(game_id, host_token).status_code == 200
    seq_active = api_client.get_game(game_id, token=host_token).json()["state_seq"]
    for label, tok in (("pending", p3_token), ("rejected", p4_token)):
        act_resp = api_client.act(game_id, tok, "extend_range")
        vote_resp = api_client.jury_vote(game_id, tok, p2_id)
        assert act_resp.status_code in {400, 403, 409}, f"active {label} act: {act_resp.text}"
        assert vote_resp.status_code in {400, 403, 409}, f"active {label} vote: {vote_resp.text}"
    assert api_client.get_game(game_id, token=host_token).json()["state_seq"] == seq_active


@pytest.mark.tier2
def test_f01_t2_cross_game_token_isolation(api_client: ApiClient) -> None:
    """Feature F1 | Tier 2 | Boundary Value Analysis: Tokens from Game A have zero authority or private visibility in Game B.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    game_a = setup_active_game(api_client, player_count=2, starting_points=3)
    host_a_tok = game_a.host.token
    p2_a_tok = game_a.players[1].token

    b_create = api_client.create_game(
        host_name="HostB",
        host_country="NO",
        max_players=4,
        starting_points=2,
    )
    assert b_create.status_code == 201, b_create.text
    b_data = b_create.json()
    game_b_id = b_data["game_id"]
    host_b_id = b_data["host_id"]
    host_b_tok = b_data["host_token"]

    b_join = api_client.join_game(game_b_id, player_name="JoinerB", country_code="SA")
    assert b_join.status_code == 202, b_join.text
    p2_b_id = b_join.json()["player_id"]

    b_lobby_seq = api_client.get_game(game_b_id, token=host_b_tok).json()["state_seq"]

    # Game A host/player tokens rejected on Game B lobby admin & gameplay routes
    for tok in (host_a_tok, p2_a_tok):
        assert api_client.update_config(game_b_id, tok, starting_points=9).status_code in {401, 403, 404}
        assert api_client.decide_player(game_b_id, tok, p2_b_id, approved=True).status_code in {401, 403, 404}
        assert api_client.start_game(game_b_id, tok).status_code in {401, 403, 404}
        assert api_client.act(game_b_id, tok, "extend_range").status_code in {401, 403, 404}
        assert api_client.jury_vote(game_b_id, tok, host_b_id).status_code in {401, 403, 404}

        get_b = api_client.get_game(game_b_id, token=tok)
        assert get_b.status_code in {200, 401, 403, 404}
        if get_b.status_code == 200:
            b_view = get_b.json()
            assert b_view.get("self_view") is None
            assert _extract_view(b_view).get("self_state") is None
            assert _extract_view(b_view).get("pending_requests") in (None, [])
            assert_fog_of_war_redacted(
                b_view,
                viewer_id="__cross_game__",
                known_opponent_ids=[host_b_id, p2_b_id],
            )

    b_lobby_after = api_client.get_game(game_b_id, token=host_b_tok).json()
    assert b_lobby_after["state_seq"] == b_lobby_seq
    assert b_lobby_after["status"] == "lobby"
    assert b_lobby_after["config"]["starting_points"] == 2

    # Approve & start Game B, then verify cross-game tokens remain isolated on active Game B
    assert api_client.decide_player(game_b_id, host_b_tok, p2_b_id, approved=True).status_code == 200
    assert api_client.start_game(game_b_id, host_b_tok).status_code == 200
    b_active_seq = api_client.get_game(game_b_id, token=host_b_tok).json()["state_seq"]

    for tok in (host_a_tok, p2_a_tok):
        assert api_client.act(game_b_id, tok, "extend_range").status_code in {401, 403, 404}
        assert api_client.jury_vote(game_b_id, tok, p2_b_id).status_code in {401, 403, 404}

    assert api_client.get_game(game_b_id, token=host_b_tok).json()["state_seq"] == b_active_seq


@pytest.mark.tier2
def test_f01_t2_unknown_game_id_returns_404(api_client: ApiClient) -> None:
    """Feature F1 | Tier 2 | Boundary Value Analysis: Nonexistent game_id returns 404 across all 7 game endpoints.

    Maps to ORIGINAL_REQUEST.md R1.
    """
    missing_game = "nonexistent-game-id-999999"
    dummy_token = "nonexistent-token-placeholder"

    responses = [
        ("GET /games/{id}", api_client.get_game(missing_game)),
        ("POST /join", api_client.join_game(missing_game, player_name="Ghost", country_code="NO")),
        ("PATCH /config", api_client.update_config(missing_game, dummy_token, max_players=4)),
        ("POST /decision", api_client.decide_player(missing_game, dummy_token, "p1", approved=True)),
        ("POST /start", api_client.start_game(missing_game, dummy_token)),
        ("POST /actions", api_client.act(missing_game, dummy_token, "extend_range")),
        ("POST /jury-vote", api_client.jury_vote(missing_game, dummy_token, None)),
    ]

    for label, resp in responses:
        assert resp.status_code == 404, f"{label} expected 404, got {resp.status_code}: {resp.text}"


@pytest.mark.tier2
def test_f01_t2_host_vs_non_host_auth_boundaries(api_client: ApiClient) -> None:
    """Feature F1 | Tier 2 | Boundary Value Analysis: Non-host gets 403 on admin controls; Host gets identical rule rejections in gameplay.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    create_resp = api_client.create_game(
        host_name="EqualHost",
        host_country="NO",
        max_players=4,
        starting_points=0,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_id = created["host_id"]
    host_token = created["host_token"]

    p2_join = api_client.join_game(game_id, player_name="PlayerTwo", country_code="SA")
    assert p2_join.status_code == 202, p2_join.text
    p2_id = p2_join.json()["player_id"]
    p2_token = p2_join.json()["player_token"]
    assert api_client.decide_player(game_id, host_token, p2_id, approved=True).status_code == 200

    p3_join = api_client.join_game(game_id, player_name="PendingThree", country_code="GB")
    assert p3_join.status_code == 202, p3_join.text
    p3_id = p3_join.json()["player_id"]

    # Non-host player has zero admin access
    for resp in (
        api_client.update_config(game_id, p2_token, starting_points=5),
        api_client.decide_player(game_id, p2_token, p3_id, approved=True),
        api_client.start_game(game_id, p2_token),
    ):
        assert resp.status_code == 403, resp.text
        code = _extract_error_code(resp)
        if code is not None:
            assert code == "UNAUTHORIZED_HOST"

    # Host starts game at 0 AP -> Host & non-host receive identical rule rejections
    assert api_client.start_game(game_id, host_token).status_code == 200

    for actor_id, actor_tok in ((host_id, host_token), (p2_id, p2_token)):
        no_ap = api_client.act(game_id, actor_tok, "extend_range")
        assert no_ap.status_code in {400, 409}, no_ap.text
        assert _extract_error_code(no_ap) == "INSUFFICIENT_AP"

        oob_move = api_client.act(game_id, actor_tok, "move", target_x=-1, target_y=0)
        assert oob_move.status_code in {400, 409}, oob_move.text
        assert _extract_error_code(oob_move) in {"INSUFFICIENT_AP", "INVALID_MOVE"}

    # Advance session (+1 AP to both) and verify SELF_TARGET rejection applies identically to Host
    assert api_client.advance_session(game_id, host_token).status_code == 200
    for actor_id, actor_tok in ((host_id, host_token), (p2_id, p2_token)):
        self_atk = api_client.act(game_id, actor_tok, "attack", target_player_id=actor_id)
        assert self_atk.status_code in {400, 409}, self_atk.text
        assert _extract_error_code(self_atk) == "SELF_TARGET"


# ---------------------------------------------------------------------------
# Feature F2 — Host Lobby Controls (5-Control Cap) (7 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f02_t2_max_players_bounds_min_below_approved_and_catalog(
    api_client: ApiClient,
) -> None:
    """Feature F2 | Tier 2 | Boundary Value Analysis: max_players min (1/0/-1 vs 2), below approved count, and > catalog length.

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    countries_resp = api_client.countries()
    assert countries_resp.status_code == 200, countries_resp.text
    countries = countries_resp.json()["countries"]
    catalog_count = len(countries)
    assert catalog_count >= 17

    # Below minimum (< 2) rejected at game creation
    for bad_max in (1, 0, -1):
        bad_create = api_client.create_game(
            host_name="MinBoundHost",
            host_country=countries[0]["code"],
            max_players=bad_max,
        )
        assert bad_create.status_code in {400, 409, 422}, (
            f"create max_players={bad_max} returned {bad_create.status_code}: {bad_create.text}"
        )

    # Exact minimum (2) accepted at creation
    min_create = api_client.create_game(
        host_name="ExactMinHost",
        host_country=countries[0]["code"],
        max_players=2,
    )
    assert min_create.status_code == 201, min_create.text
    min_game_id = min_create.json()["game_id"]
    min_host_tok = min_create.json()["host_token"]

    # Below minimum (< 2) rejected at PATCH /config
    for bad_max in (1, 0, -1):
        bad_patch = api_client.update_config(min_game_id, min_host_tok, max_players=bad_max)
        assert bad_patch.status_code in {400, 409, 422}, (
            f"patch max_players={bad_max} returned {bad_patch.status_code}: {bad_patch.text}"
        )

    # Expand to 4, approve 2 more players (3 approved total), then verify max_players=2 rejected (<3) and 3 accepted (==3)
    assert api_client.update_config(min_game_id, min_host_tok, max_players=4).status_code == 200
    for idx in (1, 2):
        j = api_client.join_game(
            min_game_id, player_name=f"Approved{idx}", country_code=countries[idx]["code"]
        )
        assert j.status_code == 202, j.text
        assert (
            api_client.decide_player(
                min_game_id, min_host_tok, j.json()["player_id"], approved=True
            ).status_code
            == 200
        )

    below_approved = api_client.update_config(min_game_id, min_host_tok, max_players=2)
    assert below_approved.status_code in {400, 409, 422}, below_approved.text
    err_code = _extract_error_code(below_approved)
    if err_code is not None:
        assert err_code == "INVALID_CONFIG"

    exact_approved = api_client.update_config(min_game_id, min_host_tok, max_players=3)
    assert exact_approved.status_code == 200, exact_approved.text
    assert api_client.get_game(min_game_id, token=min_host_tok).json()["config"]["max_players"] == 3

    # max_players = len(countries) + 1: handled cleanly (rejected at config or bounded by distinct country exhaustion, never 500)
    over_catalog = api_client.create_game(
        host_name="OverCatalogHost",
        host_country=countries[0]["code"],
        max_players=catalog_count + 1,
    )
    assert over_catalog.status_code != 500, over_catalog.text
    assert over_catalog.status_code in {201, 400, 409, 422}, over_catalog.text
    if over_catalog.status_code == 201:
        oc_game_id = over_catalog.json()["game_id"]
        # Re-using any already-claimed country or unknown code for player catalog_count+1 cannot succeed
        exhausted = api_client.join_game(
            oc_game_id,
            player_name="ExhaustedExtra",
            country_code=countries[0]["code"],
        )
        assert exhausted.status_code in {400, 409}, exhausted.text


@pytest.mark.tier2
def test_f02_t2_starting_points_zero_and_negative_bounds(
    api_client: ApiClient,
) -> None:
    """Feature F2 | Tier 2 | Boundary Value Analysis: starting_points negative rejected vs exact 0 accepted.

    Maps to ORIGINAL_REQUEST.md R1, R3, AC4, AC5.
    """
    for neg_sp in (-1, -50):
        bad_create = api_client.create_game(
            host_name="NegSpHost",
            host_country="NO",
            starting_points=neg_sp,
        )
        assert bad_create.status_code in {400, 422}, (
            f"create starting_points={neg_sp} returned {bad_create.status_code}: {bad_create.text}"
        )

    create_resp = api_client.create_game(
        host_name="ZeroSpHost",
        host_country="NO",
        starting_points=3,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    for neg_sp in (-1, -50):
        bad_patch = api_client.update_config(game_id, host_token, starting_points=neg_sp)
        assert bad_patch.status_code in {400, 422}, (
            f"patch starting_points={neg_sp} returned {bad_patch.status_code}: {bad_patch.text}"
        )

    # Exact lower boundary 0 accepted via PATCH /config
    zero_patch = api_client.update_config(game_id, host_token, starting_points=0)
    assert zero_patch.status_code == 200, zero_patch.text

    join_resp = api_client.join_game(game_id, player_name="ZeroJoiner", country_code="SA")
    assert join_resp.status_code == 202, join_resp.text
    p2_id = join_resp.json()["player_id"]
    p2_tok = join_resp.json()["player_token"]
    assert api_client.decide_player(game_id, host_token, p2_id, approved=True).status_code == 200
    assert api_client.start_game(game_id, host_token).status_code == 200

    assert _extract_self_state(api_client.get_game(game_id, token=host_token).json())["ap"] == 0
    assert _extract_self_state(api_client.get_game(game_id, token=p2_tok).json())["ap"] == 0


@pytest.mark.tier2
def test_f02_t2_non_host_blocked_from_all_three_host_endpoints(
    api_client: ApiClient,
) -> None:
    """Feature F2 | Tier 2 | Boundary Value Analysis: Approved non-host player receives 403 on all 3 host endpoints.

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    create_resp = api_client.create_game(
        host_name="HostAdmin",
        host_country="NO",
        max_players=5,
        starting_points=2,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    p2_join = api_client.join_game(game_id, player_name="ApprovedNonHost", country_code="SA")
    assert p2_join.status_code == 202, p2_join.text
    p2_id = p2_join.json()["player_id"]
    p2_token = p2_join.json()["player_token"]
    assert api_client.decide_player(game_id, host_token, p2_id, approved=True).status_code == 200

    p3_join = api_client.join_game(game_id, player_name="PendingApplicant", country_code="GB")
    assert p3_join.status_code == 202, p3_join.text
    p3_id = p3_join.json()["player_id"]

    before = api_client.get_game(game_id, token=host_token).json()

    r_cfg = api_client.update_config(game_id, p2_token, max_players=8, starting_points=10)
    r_dec = api_client.decide_player(game_id, p2_token, p3_id, approved=True)
    r_start = api_client.start_game(game_id, p2_token)

    for label, resp in (("PATCH /config", r_cfg), ("POST /decision", r_dec), ("POST /start", r_start)):
        assert resp.status_code == 403, f"{label} expected 403, got {resp.status_code}: {resp.text}"
        err = _extract_error_code(resp)
        if err is not None:
            assert err == "UNAUTHORIZED_HOST"

    after = api_client.get_game(game_id, token=host_token).json()
    assert after["status"] == "lobby"
    assert after["state_seq"] == before["state_seq"]
    assert after["config"] == before["config"]
    assert after["pending_requests_count"] == 1


@pytest.mark.tier2
def test_f02_t2_start_game_requires_at_least_two_approved_players(
    api_client: ApiClient,
) -> None:
    """Feature F2 | Tier 2 | Boundary Value Analysis: Start blocked at 1 approved (even with pending/rejected), succeeds at exact 2.

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    create_resp = api_client.create_game(host_name="SoloHost", host_country="NO")
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    # 1 approved (host only), 0 pending
    fail_solo = api_client.start_game(game_id, host_token)
    assert fail_solo.status_code in {400, 409}, fail_solo.text
    assert _extract_error_code(fail_solo) == "NOT_ENOUGH_PLAYERS"

    # Add 1 pending + 1 rejected -> still only 1 approved
    p_pend = api_client.join_game(game_id, player_name="PendingP", country_code="SA")
    assert p_pend.status_code == 202, p_pend.text
    p_pend_id = p_pend.json()["player_id"]

    p_rej = api_client.join_game(game_id, player_name="RejectedP", country_code="GB")
    assert p_rej.status_code == 202, p_rej.text
    p_rej_id = p_rej.json()["player_id"]
    assert api_client.decide_player(game_id, host_token, p_rej_id, approved=False).status_code == 200

    fail_with_pending_rejected = api_client.start_game(game_id, host_token)
    assert fail_with_pending_rejected.status_code in {400, 409}, fail_with_pending_rejected.text
    assert _extract_error_code(fail_with_pending_rejected) == "NOT_ENOUGH_PLAYERS"
    assert api_client.get_game(game_id, token=host_token).json()["status"] == "lobby"

    # Approve 2nd player -> exact minimum 2 approved -> start succeeds
    assert api_client.decide_player(game_id, host_token, p_pend_id, approved=True).status_code == 200
    ok_start = api_client.start_game(game_id, host_token)
    assert ok_start.status_code == 200, ok_start.text
    active = api_client.get_game(game_id, token=host_token).json()
    assert active["status"] == "active"
    assert active["grid_size"] == expected_grid_size(2) == 6


@pytest.mark.tier2
def test_f02_t2_post_start_config_lock_and_restart_rejected(
    api_client: ApiClient,
) -> None:
    """Feature F2 | Tier 2 | Boundary Value Analysis: Config mutations and duplicate start rejected in active and finished states.

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=20, max_players=4)
    game_id = setup.game_id
    host_id = setup.host.player_id
    host_tok = setup.host.token
    p2_id = setup.players[1].player_id

    active_before = api_client.get_game(game_id, token=host_tok).json()

    cfg_active = api_client.update_config(
        game_id,
        host_tok,
        max_players=8,
        starting_points=99,
        session_time_utc="04:00",
    )
    assert cfg_active.status_code in {400, 409}, cfg_active.text
    assert _extract_error_code(cfg_active) == "GAME_ALREADY_STARTED"

    restart_active = api_client.start_game(game_id, host_tok)
    assert restart_active.status_code in {400, 409}, restart_active.text
    assert _extract_error_code(restart_active) == "GAME_ALREADY_STARTED"

    active_after = api_client.get_game(game_id, token=host_tok).json()
    assert active_after["state_seq"] == active_before["state_seq"]
    assert active_after["config"] == active_before["config"]

    # Play to finished state, then verify config & start remain locked
    finished_before = _finish_two_player_game(api_client, game_id, host_id, host_tok, p2_id)

    cfg_finished = api_client.update_config(game_id, host_tok, max_players=6)
    assert cfg_finished.status_code in {400, 409}, cfg_finished.text
    assert _extract_error_code(cfg_finished) == "GAME_ALREADY_STARTED"

    restart_finished = api_client.start_game(game_id, host_tok)
    assert restart_finished.status_code in {400, 409}, restart_finished.text
    assert _extract_error_code(restart_finished) == "GAME_ALREADY_STARTED"

    finished_after = api_client.get_game(game_id, token=host_tok).json()
    assert finished_after["state_seq"] == finished_before["state_seq"]
    assert finished_after["config"] == finished_before["config"]


@pytest.mark.tier2
def test_f02_t2_double_decision_and_post_start_decision_rejected(
    api_client: ApiClient,
) -> None:
    """Feature F2 | Tier 2 | Boundary Value Analysis: Re-deciding decided players, deciding post-start, and unknown player_id rejected.

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    create_resp = api_client.create_game(
        host_name="DeciderHost",
        host_country="NO",
        max_players=5,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    p_app = api_client.join_game(game_id, player_name="WillApprove", country_code="SA")
    assert p_app.status_code == 202, p_app.text
    p_app_id = p_app.json()["player_id"]

    p_rej = api_client.join_game(game_id, player_name="WillReject", country_code="GB")
    assert p_rej.status_code == 202, p_rej.text
    p_rej_id = p_rej.json()["player_id"]

    p_late = api_client.join_game(game_id, player_name="StillPendingLate", country_code="BN")
    assert p_late.status_code == 202, p_late.text
    p_late_id = p_late.json()["player_id"]

    assert api_client.decide_player(game_id, host_token, p_app_id, approved=True).status_code == 200
    assert api_client.decide_player(game_id, host_token, p_rej_id, approved=False).status_code == 200

    # Double decision on already approved / already rejected player
    for pid in (p_app_id, p_rej_id):
        for flag in (True, False):
            dup = api_client.decide_player(game_id, host_token, pid, approved=flag)
            assert dup.status_code in {400, 409}, dup.text
            err = _extract_error_code(dup)
            if err is not None:
                assert err == "INVALID_ACTION"

    # Unknown player_id
    unknown = api_client.decide_player(game_id, host_token, "unknown-player-999", approved=True)
    assert unknown.status_code in {400, 404}, unknown.text
    unknown_err = _extract_error_code(unknown)
    if unknown_err is not None:
        assert unknown_err == "UNKNOWN_PLAYER"

    # Start game, then attempt decision on remaining pending player
    assert api_client.start_game(game_id, host_token).status_code == 200
    post_start = api_client.decide_player(game_id, host_token, p_late_id, approved=True)
    assert post_start.status_code in {400, 409}, post_start.text
    post_err = _extract_error_code(post_start)
    if post_err is not None:
        assert post_err == "GAME_ALREADY_STARTED"


@pytest.mark.tier2
def test_f02_t2_invalid_session_time_and_disallowed_control_lockout(
    api_client: ApiClient,
) -> None:
    """Feature F2 | Tier 2 | Boundary Value Analysis: Invalid session_time_utc rejected & extra unpermitted fields cannot bypass 5-control cap.

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    for bad_time in ("25:00", "12:60", "bad", ""):
        bad_create = api_client.create_game(
            host_name="BadTimeHost",
            host_country="NO",
            session_time_utc=bad_time,
        )
        assert bad_create.status_code in {400, 422}, (
            f"create session_time_utc={bad_time!r} returned {bad_create.status_code}: {bad_create.text}"
        )

    create_resp = api_client.create_game(
        host_name="ValidTimeHost",
        host_country="NO",
        session_time_utc="00:00",
        starting_points=1,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_id = created["host_id"]
    host_token = created["host_token"]

    for bad_time in ("25:00", "12:60", "bad", ""):
        bad_patch = api_client.update_config(game_id, host_token, session_time_utc=bad_time)
        assert bad_patch.status_code in {400, 422}, (
            f"patch session_time_utc={bad_time!r} returned {bad_patch.status_code}: {bad_patch.text}"
        )

    # Valid upper boundary 23:59 accepted
    ok_patch = api_client.update_config(game_id, host_token, session_time_utc="23:59")
    assert ok_patch.status_code == 200, ok_patch.text

    # Unpermitted extra fields in PATCH /config must never mutate disallowed game/player state
    with httpx.Client(base_url=api_client.base_url, timeout=10.0) as raw:
        extra_resp = raw.patch(
            f"/api/games/{game_id}/config",
            headers={"X-Player-Token": host_token},
            json={
                "starting_points": 2,
                "ap": 999,
                "hearts": 99,
                "range": 50,
                "winner_id": host_id,
                "status": "active",
                "grid_size": 99,
                "players": [],
            },
        )
    assert extra_resp.status_code in {200, 400, 422}, extra_resp.text

    lobby_after = api_client.get_game(game_id, token=host_token).json()
    assert lobby_after["status"] == "lobby"
    assert lobby_after["grid_size"] is None
    assert lobby_after.get("winner_id") is None

    # Complete setup and verify stats follow canonical rules, never injected values
    p2 = api_client.join_game(game_id, player_name="P2Control", country_code="SA")
    assert p2.status_code == 202, p2.text
    assert api_client.decide_player(game_id, host_token, p2.json()["player_id"], approved=True).status_code == 200
    assert api_client.start_game(game_id, host_token).status_code == 200

    active = api_client.get_game(game_id, token=host_token).json()
    host_self = _extract_self_state(active)
    assert active["grid_size"] == 6
    assert host_self["hearts"] == 3
    assert host_self["range"] == 3
    assert host_self["ap"] in {1, 2}


# ---------------------------------------------------------------------------
# Feature F3 — Player Registration & Country Avatars (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_f03_t2_duplicate_player_name_exact_whitespace_and_case(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 2 | Boundary Value Analysis: Duplicate name blocked across exact, case-folded, and whitespace-padded forms.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    create_resp = api_client.create_game(host_name="HostPlayer", host_country="NO")
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    for dup_name in ("HostPlayer", "HOSTPLAYER", "  hostplayer  "):
        dup_resp = api_client.join_game(game_id, player_name=dup_name, country_code="SA")
        assert dup_resp.status_code in {400, 409}, f"name={dup_name!r}: {dup_resp.text}"
        assert _extract_error_code(dup_resp) == "DUPLICATE_NAME"

    pending_resp = api_client.join_game(game_id, player_name="Alice", country_code="SA")
    assert pending_resp.status_code == 202, pending_resp.text
    alice_id = pending_resp.json()["player_id"]

    dup_pending = api_client.join_game(game_id, player_name="  aLiCe\t", country_code="GB")
    assert dup_pending.status_code in {400, 409}, dup_pending.text
    assert _extract_error_code(dup_pending) == "DUPLICATE_NAME"

    # Rejecting Alice frees her name and country for a subsequent registration
    assert api_client.decide_player(game_id, host_token, alice_id, approved=False).status_code == 200
    reclaim = api_client.join_game(game_id, player_name="Alice", country_code="SA")
    assert reclaim.status_code == 202, reclaim.text


@pytest.mark.tier2
def test_f03_t2_empty_blank_min_and_oversized_player_name_bounds(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 2 | Boundary Value Analysis: Empty/blank rejected, 1-char minimum accepted, 500-char handled without 500.

    Maps to ORIGINAL_REQUEST.md R1.
    """
    for bad_name in ("", "   \t\n "):
        bad_host = api_client.create_game(host_name=bad_name, host_country="NO")
        assert bad_host.status_code in {400, 422}, (
            f"host_name={bad_name!r} returned {bad_host.status_code}: {bad_host.text}"
        )

    # 1-char minimum accepted for host and joiner
    min_host = api_client.create_game(host_name="X", host_country="NO")
    assert min_host.status_code == 201, min_host.text
    game_id = min_host.json()["game_id"]

    for bad_name in ("", "   \t\n "):
        bad_join = api_client.join_game(game_id, player_name=bad_name, country_code="SA")
        assert bad_join.status_code in {400, 422}, (
            f"player_name={bad_name!r} returned {bad_join.status_code}: {bad_join.text}"
        )

    min_join = api_client.join_game(game_id, player_name="Y", country_code="SA")
    assert min_join.status_code == 202, min_join.text

    # Oversized 500-char name handled cleanly (rejected 400/422 or clean 202, never 500)
    oversized = api_client.join_game(game_id, player_name="A" * 500, country_code="GB")
    assert oversized.status_code != 500, oversized.text
    assert oversized.status_code in {202, 400, 422}, oversized.text


@pytest.mark.tier2
def test_f03_t2_duplicate_country_code_including_host_country(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 2 | Boundary Value Analysis: Duplicate country blocked across exact, lowercase, whitespace, and pending state.

    Maps to ORIGINAL_REQUEST.md R1, R2, AC6.
    """
    create_resp = api_client.create_game(host_name="HostGG", host_country="GG")
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    for idx, dup_code in enumerate(("GG", "gg", " gg "), start=1):
        resp = api_client.join_game(
            game_id, player_name=f"DupCountry{idx}", country_code=dup_code
        )
        assert resp.status_code in {400, 409}, f"code={dup_code!r}: {resp.text}"
        assert _extract_error_code(resp) == "DUPLICATE_COUNTRY"

    p2 = api_client.join_game(game_id, player_name="PendingNO", country_code="NO")
    assert p2.status_code == 202, p2.text
    p2_id = p2.json()["player_id"]

    dup_pending = api_client.join_game(game_id, player_name="OtherNO", country_code=" no ")
    assert dup_pending.status_code in {400, 409}, dup_pending.text
    assert _extract_error_code(dup_pending) == "DUPLICATE_COUNTRY"

    # Rejecting frees the country code
    assert api_client.decide_player(game_id, host_token, p2_id, approved=False).status_code == 200
    reclaim = api_client.join_game(game_id, player_name="OtherNO", country_code="NO")
    assert reclaim.status_code == 202, reclaim.text


@pytest.mark.tier2
def test_f03_t2_invalid_and_unknown_country_codes_rejected(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 2 | Boundary Value Analysis: Unknown, empty, numeric, 1-char, and 3-char country codes rejected.

    Maps to ORIGINAL_REQUEST.md R1, R2.
    """
    bad_codes = ("ZZ", "XX", "", "   ", "N", "NOR", "12")

    for bad_code in bad_codes:
        bad_create = api_client.create_game(host_name="BadCountryHost", host_country=bad_code)
        assert bad_create.status_code in {400, 422}, (
            f"create country={bad_code!r} returned {bad_create.status_code}: {bad_create.text}"
        )
        err = _extract_error_code(bad_create)
        if err is not None:
            assert err == "INVALID_COUNTRY"

    valid = api_client.create_game(host_name="ValidHost", host_country="NO")
    assert valid.status_code == 201, valid.text
    game_id = valid.json()["game_id"]

    for idx, bad_code in enumerate(bad_codes, start=1):
        bad_join = api_client.join_game(
            game_id, player_name=f"BadJoiner{idx}", country_code=bad_code
        )
        assert bad_join.status_code in {400, 422}, (
            f"join country={bad_code!r} returned {bad_join.status_code}: {bad_join.text}"
        )
        err = _extract_error_code(bad_join)
        if err is not None:
            assert err == "INVALID_COUNTRY"


@pytest.mark.tier2
def test_f03_t2_lobby_capacity_exact_max_players_vs_plus_one(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 2 | Boundary Value Analysis: Exact max_players=3 allowed, 4th join & overflow approval rejected (LOBBY_FULL).

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    # Scenario A: 3/3 approved blocks a 4th join request
    g1 = api_client.create_game(host_name="CapHost1", host_country="NO", max_players=3).json()
    g1_id = g1["game_id"]
    g1_tok = g1["host_token"]

    for pname, code in (("P2", "SA"), ("P3", "GB")):
        j = api_client.join_game(g1_id, player_name=pname, country_code=code)
        assert j.status_code == 202, j.text
        assert api_client.decide_player(g1_id, g1_tok, j.json()["player_id"], approved=True).status_code == 200

    overflow_join = api_client.join_game(g1_id, player_name="P4Overflow", country_code="BN")
    assert overflow_join.status_code in {400, 409}, overflow_join.text
    assert _extract_error_code(overflow_join) == "LOBBY_FULL"

    # Scenario B: 2/3 approved + 2 queued pending -> first approval succeeds (3/3), second approval rejected (LOBBY_FULL)
    g2 = api_client.create_game(host_name="CapHost2", host_country="NO", max_players=3).json()
    g2_id = g2["game_id"]
    g2_tok = g2["host_token"]

    p2 = api_client.join_game(g2_id, player_name="ApprovedTwo", country_code="SA")
    assert p2.status_code == 202, p2.text
    assert api_client.decide_player(g2_id, g2_tok, p2.json()["player_id"], approved=True).status_code == 200

    p3 = api_client.join_game(g2_id, player_name="QueueThree", country_code="GB")
    p4 = api_client.join_game(g2_id, player_name="QueueFour", country_code="BN")
    assert p3.status_code == 202, p3.text
    assert p4.status_code == 202, p4.text
    p3_id = p3.json()["player_id"]
    p4_id = p4.json()["player_id"]
    p4_tok = p4.json()["player_token"]

    approve_p3 = api_client.decide_player(g2_id, g2_tok, p3_id, approved=True)
    assert approve_p3.status_code == 200, approve_p3.text

    approve_p4 = api_client.decide_player(g2_id, g2_tok, p4_id, approved=True)
    assert approve_p4.status_code in {400, 409}, approve_p4.text
    assert _extract_error_code(approve_p4) == "LOBBY_FULL"

    assert api_client.start_game(g2_id, g2_tok).status_code == 200
    assert api_client.act(g2_id, p4_tok, "extend_range").status_code in {400, 403, 409}


@pytest.mark.tier2
def test_f03_t2_join_after_start_and_host_as_equal_player_bounds(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 2 | Boundary Value Analysis: Post-start join blocked even with spare capacity; Host stats identical to non-host.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    setup = setup_active_game(
        api_client,
        player_count=2,
        starting_points=4,
        max_players=5,
    )
    game_id = setup.game_id
    host = setup.host
    p2 = setup.players[1]

    # Even though 2 < max_players=5, joining after start must be rejected
    late_join = api_client.join_game(game_id, player_name="LateComer", country_code="GB")
    assert late_join.status_code in {400, 409}, late_join.text
    assert _extract_error_code(late_join) == "GAME_ALREADY_STARTED"

    # Host appears in public roster and self_state with identical initial bounds as non-host P2
    host_view = setup.views[host.player_id]
    p2_view = setup.views[p2.player_id]
    grid_size = int(host_view["grid_size"])
    assert grid_size == expected_grid_size(2) == 6

    public_players = _extract_players(host_view)
    assert len(public_players) == 2

    host_pub = _find_player(public_players, host.player_id)
    p2_pub = _find_player(public_players, p2.player_id)
    assert host_pub["is_host"] is True
    assert p2_pub["is_host"] is False
    assert _is_player_alive(host_pub)
    assert _is_player_alive(p2_pub)

    host_self = _extract_self_state(host_view)
    p2_self = _extract_self_state(p2_view)
    for self_state in (host_self, p2_self):
        assert self_state["hearts"] == 3
        assert self_state["range"] == 3
        assert self_state["ap"] == 4
        assert str(self_state.get("status", "")).lower() == "alive"
        assert 0 <= int(self_state["x"]) < grid_size
        assert 0 <= int(self_state["y"]) < grid_size
