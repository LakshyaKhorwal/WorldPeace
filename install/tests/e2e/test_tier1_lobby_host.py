"""Tier 1 Category-Partition E2E tests for Features F1–F3 (Host, Lobby & Registration).

All tests are strictly opaque-box: they interact exclusively through HTTP REST
endpoints using ``tests.e2e.helpers`` and never import ``worldpeace.*``.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.e2e.helpers.client import (
    ApiClient,
    assert_fog_of_war_redacted,
    expected_grid_size,
    setup_active_game,
)
from tests.e2e.helpers.server import LiveServer


# ---------------------------------------------------------------------------
# Local opaque-box response extractors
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


def _is_player_approved_or_alive(player: dict[str, Any]) -> bool:
    """Return True if a player has been approved in lobby or is alive in game."""
    status = str(player.get("status", "")).lower()
    if status in {"approved", "alive"}:
        return True
    return player.get("alive") is True


def _extract_error_code(resp: Any) -> str | None:
    """Safely extract canonical error code from a JSON error response, if present."""
    try:
        data = resp.json()
    except ValueError:
        return None
    if isinstance(data, dict):
        code = data.get("code")
        return str(code) if code is not None else None
    return None


def _find_empty_orthogonal_neighbor(
    x: int,
    y: int,
    grid_size: int,
    players: list[dict[str, Any]],
) -> tuple[int, int]:
    """Return an unoccupied in-bounds orthogonal neighbor of (x, y)."""
    occupied = {
        (int(p["x"]), int(p["y"]))
        for p in players
        if p.get("x") is not None and p.get("y") is not None and _is_player_alive(p)
    }
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = x + dx, y + dy
        if 0 <= nx < grid_size and 0 <= ny < grid_size and (nx, ny) not in occupied:
            return nx, ny
    raise AssertionError(
        f"No empty orthogonal neighbor found around ({x}, {y}) on {grid_size}x{grid_size}"
    )


# ---------------------------------------------------------------------------
# Feature F1 — Central Host Game Engine & Auth (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f01_t1_public_health_and_country_catalog(api_client: ApiClient) -> None:
    """Feature F1 | Tier 1 | Category-Partition: Unauthenticated public metadata discovery.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    health_resp = api_client.health()
    assert health_resp.status_code == 200, health_resp.text
    assert health_resp.json().get("status") == "ok"

    countries_resp = api_client.countries()
    assert countries_resp.status_code == 200, countries_resp.text
    countries = countries_resp.json().get("countries")
    assert isinstance(countries, list)
    assert len(countries) >= 40

    seen_codes: set[str] = set()
    seen_names: set[str] = set()
    seen_flags: set[str] = set()
    for entry in countries:
        code = entry.get("code")
        name = entry.get("name")
        flag = entry.get("flag")
        assert isinstance(code, str) and code.strip()
        assert isinstance(name, str) and name.strip()
        assert isinstance(flag, str) and flag.strip()
        assert code not in seen_codes
        assert name not in seen_names
        assert flag not in seen_flags
        seen_codes.add(code)
        seen_names.add(name)
        seen_flags.add(flag)

    for video_code in ("SA", "NO", "GB", "BN", "LK"):
        assert video_code in seen_codes


@pytest.mark.tier1
def test_f01_t1_create_game_issues_host_credentials_and_lobby_state(
    api_client: ApiClient,
) -> None:
    """Feature F1 | Tier 1 | Category-Partition: Game creation and host token issuance.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    create_resp = api_client.create_game(
        host_name="Quinn",
        host_country="SA",
        max_players=6,
        session_time_utc="22:00",
        starting_points=2,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()

    game_id = created.get("game_id")
    host_id = created.get("host_id")
    host_token = created.get("host_token")
    invite_code = created.get("invite_code")

    assert isinstance(game_id, str) and game_id.strip()
    assert isinstance(host_id, str) and host_id.strip()
    assert isinstance(host_token, str) and host_token.strip()
    assert isinstance(invite_code, str) and invite_code.strip()
    assert host_token != host_id

    get_resp = api_client.get_game(game_id, token=host_token)
    assert get_resp.status_code == 200, get_resp.text
    body = get_resp.json()

    assert body.get("game_id") == game_id
    assert body.get("status") == "lobby"
    assert body.get("grid_size") is None
    assert body["config"]["max_players"] == 6
    assert body["config"]["starting_points"] == 2

    players = _extract_players(body)
    host_pub = _find_player(players, host_id)
    assert host_pub.get("is_host") is True
    assert host_pub.get("country_code") == "SA"
    assert _is_player_approved_or_alive(host_pub)

    self_state = _extract_self_state(body)
    assert self_state.get("player_id") == host_id
    assert self_state.get("is_host") is True
    assert str(self_state.get("status", "")).lower() == "approved"


@pytest.mark.tier1
def test_f01_t1_authenticated_get_game_projects_role_scoped_view(
    api_client: ApiClient,
) -> None:
    """Feature F1 | Tier 1 | Category-Partition: Role-scoped GET views (anon/player/host).

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    create_resp = api_client.create_game(host_name="HostOne", host_country="SA")
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_id = created["host_id"]
    host_token = created["host_token"]

    p2_join = api_client.join_game(game_id, player_name="PlayerTwo", country_code="NO")
    assert p2_join.status_code == 202, p2_join.text
    p2_id = p2_join.json()["player_id"]
    p2_token = p2_join.json()["player_token"]

    approve_resp = api_client.decide_player(
        game_id, host_token=host_token, player_id=p2_id, approved=True
    )
    assert approve_resp.status_code == 200, approve_resp.text

    p3_join = api_client.join_game(game_id, player_name="PendingThree", country_code="GB")
    assert p3_join.status_code == 202, p3_join.text
    p3_id = p3_join.json()["player_id"]

    # Anonymous viewer: no self_view and no private pending_requests list
    anon_resp = api_client.get_game(game_id)
    assert anon_resp.status_code == 200, anon_resp.text
    anon_body = anon_resp.json()
    assert anon_body.get("self_view") is None
    assert anon_body.get("pending_requests_count") == 1
    assert anon_body.get("pending_requests") in (None, [])
    assert_fog_of_war_redacted(
        anon_body,
        viewer_id="__anonymous__",
        known_opponent_ids=[host_id, p2_id, p3_id],
    )

    # Approved non-host player: sees own self_state (is_host=False) and empty pending_requests
    p2_resp = api_client.get_game(game_id, token=p2_token)
    assert p2_resp.status_code == 200, p2_resp.text
    p2_body = p2_resp.json()
    p2_view = _extract_view(p2_body)
    p2_self = _extract_self_state(p2_body)
    assert p2_self.get("player_id") == p2_id
    assert p2_self.get("is_host") is False
    assert p2_view.get("pending_requests") in (None, [])
    assert_fog_of_war_redacted(
        p2_body,
        viewer_id=p2_id,
        known_opponent_ids=[host_id, p3_id],
    )

    # Host viewer: sees own self_state (is_host=True) and pending_requests containing p3
    host_resp = api_client.get_game(game_id, token=host_token)
    assert host_resp.status_code == 200, host_resp.text
    host_body = host_resp.json()
    host_view = _extract_view(host_body)
    host_self = _extract_self_state(host_body)
    assert host_self.get("player_id") == host_id
    assert host_self.get("is_host") is True
    assert host_body.get("pending_requests_count") == 1
    pending_list = (
        host_view.get("pending_requests")
        or host_body.get("pending_requests")
        or []
    )
    assert any(req.get("player_id") == p3_id for req in pending_list)
    assert_fog_of_war_redacted(
        host_body,
        viewer_id=host_id,
        known_opponent_ids=[p2_id, p3_id],
    )


@pytest.mark.tier1
def test_f01_t1_central_engine_monotonic_state_seq_across_clients(
    api_client: ApiClient,
    live_server: LiveServer,
) -> None:
    """Feature F1 | Tier 1 | Category-Partition: Host state persistence & monotonic state_seq.

    Maps to ORIGINAL_REQUEST.md R1, AC3, AC6.
    """
    create_resp = api_client.create_game(
        host_name="HostAnchor",
        host_country="SA",
        starting_points=3,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_id = created["host_id"]
    host_token = created["host_token"]

    seq_lobby = api_client.get_game(game_id, token=host_token).json()["state_seq"]

    join_resp = api_client.join_game(game_id, player_name="ClientTwo", country_code="NO")
    assert join_resp.status_code == 202, join_resp.text
    p2_id = join_resp.json()["player_id"]
    p2_token = join_resp.json()["player_token"]

    approve_resp = api_client.decide_player(
        game_id, host_token=host_token, player_id=p2_id, approved=True
    )
    assert approve_resp.status_code == 200, approve_resp.text
    seq_approved = api_client.get_game(game_id, token=host_token).json()["state_seq"]
    assert seq_approved > seq_lobby

    start_resp = api_client.start_game(game_id, host_token=host_token)
    assert start_resp.status_code == 200, start_resp.text
    active_body = api_client.get_game(game_id, token=host_token).json()
    seq_active = active_body["state_seq"]
    assert seq_active > seq_approved

    grid_size = int(active_body["grid_size"])
    host_self = _extract_self_state(active_body)
    dest_x, dest_y = _find_empty_orthogonal_neighbor(
        int(host_self["x"]),
        int(host_self["y"]),
        grid_size,
        _extract_players(active_body),
    )

    move_resp = api_client.act(
        game_id,
        host_token,
        "move",
        target_x=dest_x,
        target_y=dest_y,
    )
    assert move_resp.status_code == 200, move_resp.text
    move_body = move_resp.json()
    seq_moved = move_body["state_seq"]
    assert seq_moved > seq_active

    # Independent fresh HTTP client sees identical canonical state_seq and moved host coords
    with ApiClient(live_server.base_url) as second_client:
        remote_resp = second_client.get_game(game_id, token=p2_token)
        assert remote_resp.status_code == 200, remote_resp.text
        remote_body = remote_resp.json()
        assert remote_body["state_seq"] == seq_moved
        host_public = _find_player(_extract_players(remote_body), host_id)
        assert (host_public["x"], host_public["y"]) == (dest_x, dest_y)


@pytest.mark.tier1
def test_f01_t1_host_participates_as_equal_player_under_identical_rules(
    api_client: ApiClient,
) -> None:
    """Feature F1 | Tier 1 | Category-Partition: Host-as-equal-player parity in gameplay.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    setup = setup_active_game(api_client, player_count=2, starting_points=3)
    host = setup.host
    opponent = setup.players[1]

    host_view_body = setup.views[host.player_id]
    host_self = _extract_self_state(host_view_body)
    assert host_self["hearts"] == 3
    assert host_self["range"] == 3
    assert host_self["ap"] == 3
    assert str(host_self.get("status", "")).lower() == "alive"
    assert_fog_of_war_redacted(
        host_view_body,
        viewer_id=host.player_id,
        known_opponent_ids=[opponent.player_id],
    )

    # Host performs a legal move (-1 AP -> 2 AP)
    nx, ny = _find_empty_orthogonal_neighbor(
        int(host_self["x"]),
        int(host_self["y"]),
        setup.grid_size,
        _extract_players(host_view_body),
    )
    move_resp = api_client.act(setup.game_id, host.token, "move", target_x=nx, target_y=ny)
    assert move_resp.status_code == 200, move_resp.text
    after_move = move_resp.json()
    assert _extract_self_state(after_move)["ap"] == 2
    assert (_extract_self_state(after_move)["x"], _extract_self_state(after_move)["y"]) == (nx, ny)

    # Host performs extend_range (-2 AP -> 0 AP, range 3 -> 4)
    ext_resp = api_client.act(setup.game_id, host.token, "extend_range")
    assert ext_resp.status_code == 200, ext_resp.text
    after_ext = ext_resp.json()
    ext_self = _extract_self_state(after_ext)
    assert ext_self["ap"] == 0
    assert ext_self["range"] == 4
    assert_fog_of_war_redacted(
        after_ext,
        viewer_id=host.player_id,
        known_opponent_ids=[opponent.player_id],
    )

    # Host is strictly subject to Zero-Point Rule at 0 AP
    nx2, ny2 = _find_empty_orthogonal_neighbor(
        int(ext_self["x"]),
        int(ext_self["y"]),
        setup.grid_size,
        _extract_players(after_ext),
    )
    blocked_resp = api_client.act(setup.game_id, host.token, "move", target_x=nx2, target_y=ny2)
    assert blocked_resp.status_code in {400, 409}, blocked_resp.text
    assert _extract_error_code(blocked_resp) == "INSUFFICIENT_AP"


# ---------------------------------------------------------------------------
# Feature F2 — Host Lobby Controls (5-Control Cap) (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f02_t1_host_updates_max_players_and_starting_points(
    api_client: ApiClient,
) -> None:
    """Feature F2 | Tier 1 | Category-Partition: Host Controls 1 & 4 (max_players, starting_points).

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    create_resp = api_client.create_game(
        host_name="HostCfg",
        host_country="SA",
        max_players=4,
        starting_points=1,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    patch_resp = api_client.update_config(
        game_id,
        host_token,
        max_players=6,
        starting_points=5,
    )
    assert patch_resp.status_code == 200, patch_resp.text

    lobby_body = api_client.get_game(game_id, token=host_token).json()
    assert lobby_body["config"]["max_players"] == 6
    assert lobby_body["config"]["starting_points"] == 5

    p2_join = api_client.join_game(game_id, player_name="PlayerTwo", country_code="NO")
    assert p2_join.status_code == 202, p2_join.text
    p2_id = p2_join.json()["player_id"]
    p2_token = p2_join.json()["player_token"]

    assert (
        api_client.decide_player(
            game_id, host_token=host_token, player_id=p2_id, approved=True
        ).status_code
        == 200
    )
    assert api_client.start_game(game_id, host_token=host_token).status_code == 200

    host_ap = _extract_self_state(api_client.get_game(game_id, token=host_token).json())["ap"]
    p2_ap = _extract_self_state(api_client.get_game(game_id, token=p2_token).json())["ap"]
    assert host_ap == 5
    assert p2_ap == 5


@pytest.mark.tier1
def test_f02_t1_host_updates_session_time_utc(api_client: ApiClient) -> None:
    """Feature F2 | Tier 1 | Category-Partition: Host Control 3 (session_time_utc).

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    create_resp = api_client.create_game(
        host_name="HostClock",
        host_country="SA",
        session_time_utc="22:00",
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    patch_resp = api_client.update_config(
        game_id,
        host_token,
        session_time_utc="08:30",
    )
    assert patch_resp.status_code == 200, patch_resp.text

    get_resp = api_client.get_game(game_id, token=host_token)
    assert get_resp.status_code == 200, get_resp.text
    session_time = str(get_resp.json()["config"]["session_time_utc"])
    assert session_time.startswith("08:30")


@pytest.mark.tier1
def test_f02_t1_host_approves_pending_join_request(api_client: ApiClient) -> None:
    """Feature F2 | Tier 1 | Category-Partition: Host Control 2a (Approve pending join).

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    create_resp = api_client.create_game(host_name="HostApprove", host_country="NO")
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    join_resp = api_client.join_game(game_id, player_name="Joiner", country_code="SA")
    assert join_resp.status_code == 202, join_resp.text
    p2_id = join_resp.json()["player_id"]
    p2_token = join_resp.json()["player_token"]

    pre_body = api_client.get_game(game_id, token=host_token).json()
    assert pre_body["pending_requests_count"] == 1

    decide_resp = api_client.decide_player(
        game_id, host_token=host_token, player_id=p2_id, approved=True
    )
    assert decide_resp.status_code == 200, decide_resp.text

    post_body = api_client.get_game(game_id, token=host_token).json()
    assert post_body["pending_requests_count"] == 0
    p2_public = _find_player(_extract_players(post_body), p2_id)
    assert p2_public.get("country_code") == "SA"
    assert str(p2_public.get("status", "")).lower() == "approved"

    start_resp = api_client.start_game(game_id, host_token=host_token)
    assert start_resp.status_code == 200, start_resp.text

    p2_active = api_client.get_game(game_id, token=p2_token).json()
    p2_self = _extract_self_state(p2_active)
    grid_size = int(p2_active["grid_size"])
    assert str(p2_self.get("status", "")).lower() == "alive"
    assert 0 <= int(p2_self["x"]) < grid_size
    assert 0 <= int(p2_self["y"]) < grid_size


@pytest.mark.tier1
def test_f02_t1_host_rejects_pending_join_request_excluded_from_start(
    api_client: ApiClient,
) -> None:
    """Feature F2 | Tier 1 | Category-Partition: Host Control 2b (Reject pending join).

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    create_resp = api_client.create_game(
        host_name="HostReject",
        host_country="NO",
        starting_points=2,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_id = created["host_id"]
    host_token = created["host_token"]

    p2_join = api_client.join_game(game_id, player_name="Accepted", country_code="SA")
    assert p2_join.status_code == 202, p2_join.text
    p2_id = p2_join.json()["player_id"]
    assert (
        api_client.decide_player(
            game_id, host_token=host_token, player_id=p2_id, approved=True
        ).status_code
        == 200
    )

    p3_join = api_client.join_game(game_id, player_name="Rejected", country_code="GB")
    assert p3_join.status_code == 202, p3_join.text
    p3_id = p3_join.json()["player_id"]
    p3_token = p3_join.json()["player_token"]

    reject_resp = api_client.decide_player(
        game_id, host_token=host_token, player_id=p3_id, approved=False
    )
    assert reject_resp.status_code == 200, reject_resp.text

    lobby_body = api_client.get_game(game_id, token=host_token).json()
    assert lobby_body["pending_requests_count"] == 0
    lobby_ids = {p.get("player_id") for p in _extract_players(lobby_body)}
    assert p3_id not in lobby_ids

    start_resp = api_client.start_game(game_id, host_token=host_token)
    assert start_resp.status_code == 200, start_resp.text

    active_body = api_client.get_game(game_id, token=host_token).json()
    assert active_body["grid_size"] == expected_grid_size(2) == 6
    alive_ids = {
        p.get("player_id")
        for p in _extract_players(active_body)
        if _is_player_alive(p)
    }
    assert alive_ids == {host_id, p2_id}
    assert p3_id not in alive_ids

    rejected_act = api_client.act(game_id, p3_token, "extend_range")
    assert rejected_act.status_code in {400, 403, 409}, rejected_act.text


@pytest.mark.tier1
def test_f02_t1_host_starts_game_and_non_host_controls_rejected(
    api_client: ApiClient,
) -> None:
    """Feature F2 | Tier 1 | Category-Partition: Host Control 5 (start) & non-host rejection.

    Maps to ORIGINAL_REQUEST.md R1, AC5.
    """
    create_resp = api_client.create_game(
        host_name="HostOnly",
        host_country="NO",
        starting_points=2,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    p2_join = api_client.join_game(game_id, player_name="RegularPlayer", country_code="SA")
    assert p2_join.status_code == 202, p2_join.text
    p2_id = p2_join.json()["player_id"]
    p2_token = p2_join.json()["player_token"]
    assert (
        api_client.decide_player(
            game_id, host_token=host_token, player_id=p2_id, approved=True
        ).status_code
        == 200
    )

    p3_join = api_client.join_game(game_id, player_name="WaitlistPlayer", country_code="GB")
    assert p3_join.status_code == 202, p3_join.text
    p3_id = p3_join.json()["player_id"]

    # Non-host player is denied all host-only controls (403 UNAUTHORIZED_HOST)
    cfg_denied = api_client.update_config(game_id, p2_token, starting_points=9)
    assert cfg_denied.status_code == 403, cfg_denied.text
    if _extract_error_code(cfg_denied) is not None:
        assert _extract_error_code(cfg_denied) == "UNAUTHORIZED_HOST"

    dec_denied = api_client.decide_player(
        game_id, host_token=p2_token, player_id=p3_id, approved=True
    )
    assert dec_denied.status_code == 403, dec_denied.text
    if _extract_error_code(dec_denied) is not None:
        assert _extract_error_code(dec_denied) == "UNAUTHORIZED_HOST"

    start_denied = api_client.start_game(game_id, host_token=p2_token)
    assert start_denied.status_code == 403, start_denied.text
    if _extract_error_code(start_denied) is not None:
        assert _extract_error_code(start_denied) == "UNAUTHORIZED_HOST"

    # Lobby state and config remain intact before host triggers start
    still_lobby = api_client.get_game(game_id, token=host_token).json()
    assert still_lobby["status"] == "lobby"
    assert still_lobby["config"]["starting_points"] == 2

    # Host starts game -> active; subsequent config update rejected as GAME_ALREADY_STARTED
    start_ok = api_client.start_game(game_id, host_token=host_token)
    assert start_ok.status_code == 200, start_ok.text
    active_body = api_client.get_game(game_id, token=host_token).json()
    assert active_body["status"] == "active"

    post_start_cfg = api_client.update_config(game_id, host_token, max_players=10)
    assert post_start_cfg.status_code in {400, 409}, post_start_cfg.text
    assert _extract_error_code(post_start_cfg) == "GAME_ALREADY_STARTED"


# ---------------------------------------------------------------------------
# Feature F3 — Player Registration & Country Avatars (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_f03_t1_join_request_returns_pending_and_normalizes_country_and_name(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 1 | Category-Partition: Registration whitespace and case normalization.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    create_resp = api_client.create_game(
        host_name="  HostTrim  ",
        host_country="sa",
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_id = created["host_id"]
    host_token = created["host_token"]

    join_resp = api_client.join_game(
        game_id,
        player_name="  Alice  ",
        country_code="no",
    )
    assert join_resp.status_code == 202, join_resp.text
    joined = join_resp.json()
    alice_id = joined.get("player_id")
    alice_token = joined.get("player_token")
    assert isinstance(alice_id, str) and alice_id.strip()
    assert isinstance(alice_token, str) and alice_token.strip()
    assert joined.get("status") == "pending"

    approve_resp = api_client.decide_player(
        game_id, host_token=host_token, player_id=alice_id, approved=True
    )
    assert approve_resp.status_code == 200, approve_resp.text

    game_body = api_client.get_game(game_id, token=host_token).json()
    players = _extract_players(game_body)

    host_pub = _find_player(players, host_id)
    assert host_pub["name"] == "HostTrim"
    assert host_pub["country_code"] == "SA"

    alice_pub = _find_player(players, alice_id)
    assert alice_pub["name"] == "Alice"
    assert alice_pub["country_code"] == "NO"


@pytest.mark.tier1
def test_f03_t1_registration_email_optional_and_redacted_from_public_view(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 1 | Category-Partition: Optional email registration and privacy.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    create_resp = api_client.create_game(
        host_name="NoEmailHost",
        host_country="SA",
        host_email=None,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_id = created["host_id"]
    host_token = created["host_token"]

    p2_join = api_client.join_game(
        game_id,
        player_name="NoEmailPlayer",
        country_code="NO",
        email=None,
    )
    assert p2_join.status_code == 202, p2_join.text
    p2_id = p2_join.json()["player_id"]
    p2_token = p2_join.json()["player_token"]

    secret_email = "p3-private@worldpeace.test"
    p3_join = api_client.join_game(
        game_id,
        player_name="WithEmailPlayer",
        country_code="GB",
        email=secret_email,
    )
    assert p3_join.status_code == 202, p3_join.text
    p3_id = p3_join.json()["player_id"]
    p3_token = p3_join.json()["player_token"]

    for pid in (p2_id, p3_id):
        assert (
            api_client.decide_player(
                game_id, host_token=host_token, player_id=pid, approved=True
            ).status_code
            == 200
        )
    assert api_client.start_game(game_id, host_token=host_token).status_code == 200

    # Public and cross-player views must never expose email or tokens
    anon_resp = api_client.get_game(game_id)
    assert anon_resp.status_code == 200
    assert secret_email not in anon_resp.text
    assert_fog_of_war_redacted(
        anon_resp.json(),
        viewer_id="__anonymous__",
        known_opponent_ids=[host_id, p2_id, p3_id],
    )

    for viewer_id, viewer_token in (
        (host_id, host_token),
        (p2_id, p2_token),
        (p3_id, p3_token),
    ):
        resp = api_client.get_game(game_id, token=viewer_token)
        assert resp.status_code == 200, resp.text
        if viewer_id != p3_id:
            assert secret_email not in resp.text
        assert_fog_of_war_redacted(
            resp.json(),
            viewer_id=viewer_id,
            known_opponent_ids=[pid for pid in (host_id, p2_id, p3_id) if pid != viewer_id],
        )


@pytest.mark.tier1
def test_f03_t1_distinct_country_avatars_assigned_with_flags(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 1 | Category-Partition: Distinct country avatar catalog assignment.

    Maps to ORIGINAL_REQUEST.md R1, R2, AC6.
    """
    target_codes = ("SA", "NO", "GB", "BN", "LK")
    create_resp = api_client.create_game(
        host_name="AvatarHost",
        host_country=target_codes[0],
        max_players=6,
        starting_points=1,
    )
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    for idx, code in enumerate(target_codes[1:], start=2):
        join_resp = api_client.join_game(
            game_id,
            player_name=f"AvatarPlayer{idx}",
            country_code=code,
        )
        assert join_resp.status_code == 202, join_resp.text
        pid = join_resp.json()["player_id"]
        assert (
            api_client.decide_player(
                game_id, host_token=host_token, player_id=pid, approved=True
            ).status_code
            == 200
        )

    assert api_client.start_game(game_id, host_token=host_token).status_code == 200

    body = api_client.get_game(game_id, token=host_token).json()
    players = _extract_players(body)
    assert len(players) == len(target_codes)

    assigned_codes = {p.get("country_code") for p in players}
    assigned_names = {p.get("country_name") for p in players}
    assigned_flags = {p.get("flag") for p in players}

    assert assigned_codes == set(target_codes)
    assert len(assigned_names) == len(target_codes)
    assert all(isinstance(name, str) and name.strip() for name in assigned_names)
    assert len(assigned_flags) == len(target_codes)
    assert all(isinstance(flag, str) and flag.strip() for flag in assigned_flags)


@pytest.mark.tier1
def test_f03_t1_rejected_player_name_and_country_can_be_reclaimed(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 1 | Category-Partition: Reclaiming name & country after rejection.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    create_resp = api_client.create_game(host_name="HostReclaim", host_country="NO")
    assert create_resp.status_code == 201, create_resp.text
    created = create_resp.json()
    game_id = created["game_id"]
    host_token = created["host_token"]

    first_join = api_client.join_game(game_id, player_name="Bob", country_code="SA")
    assert first_join.status_code == 202, first_join.text
    first_id = first_join.json()["player_id"]

    reject_resp = api_client.decide_player(
        game_id, host_token=host_token, player_id=first_id, approved=False
    )
    assert reject_resp.status_code == 200, reject_resp.text

    reclaim_join = api_client.join_game(game_id, player_name="Bob", country_code="SA")
    assert reclaim_join.status_code == 202, reclaim_join.text
    reclaimed = reclaim_join.json()
    assert reclaimed["status"] == "pending"
    assert reclaimed["player_id"] != first_id

    assert (
        api_client.decide_player(
            game_id,
            host_token=host_token,
            player_id=reclaimed["player_id"],
            approved=True,
        ).status_code
        == 200
    )
    assert api_client.start_game(game_id, host_token=host_token).status_code == 200

    active_players = _extract_players(api_client.get_game(game_id, token=host_token).json())
    bob_pub = _find_player(active_players, reclaimed["player_id"])
    assert bob_pub["name"] == "Bob"
    assert bob_pub["country_code"] == "SA"
    assert _is_player_alive(bob_pub)


@pytest.mark.tier1
def test_f03_t1_rejects_duplicate_name_duplicate_country_and_unknown_country(
    api_client: ApiClient,
) -> None:
    """Feature F3 | Tier 1 | Category-Partition: Registration uniqueness and catalog validation.

    Maps to ORIGINAL_REQUEST.md R1, AC6.
    """
    create_resp = api_client.create_game(host_name="HostPlayer", host_country="NO")
    assert create_resp.status_code == 201, create_resp.text
    game_id = create_resp.json()["game_id"]

    pending_join = api_client.join_game(game_id, player_name="Alice", country_code="SA")
    assert pending_join.status_code == 202, pending_join.text

    # Case-insensitive duplicate of host name
    dup_host_name = api_client.join_game(
        game_id, player_name="hostplayer", country_code="GB"
    )
    assert dup_host_name.status_code in {400, 409}, dup_host_name.text
    assert _extract_error_code(dup_host_name) == "DUPLICATE_NAME"

    # Whitespace + case-insensitive duplicate of pending player name
    dup_pending_name = api_client.join_game(
        game_id, player_name="  ALICE  ", country_code="GB"
    )
    assert dup_pending_name.status_code in {400, 409}, dup_pending_name.text
    assert _extract_error_code(dup_pending_name) == "DUPLICATE_NAME"

    # Case-insensitive duplicate of host country
    dup_host_country = api_client.join_game(
        game_id, player_name="Charlie", country_code="no"
    )
    assert dup_host_country.status_code in {400, 409}, dup_host_country.text
    assert _extract_error_code(dup_host_country) == "DUPLICATE_COUNTRY"

    # Duplicate of pending player country
    dup_pending_country = api_client.join_game(
        game_id, player_name="Charlie", country_code="SA"
    )
    assert dup_pending_country.status_code in {400, 409}, dup_pending_country.text
    assert _extract_error_code(dup_pending_country) == "DUPLICATE_COUNTRY"

    # Unknown country code outside catalog
    unknown_country = api_client.join_game(
        game_id, player_name="Dave", country_code="ZZ"
    )
    assert unknown_country.status_code in {400, 409, 422}, unknown_country.text
    err_code = _extract_error_code(unknown_country)
    if err_code is not None:
        assert err_code == "INVALID_COUNTRY"
