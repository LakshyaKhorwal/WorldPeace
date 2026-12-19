"""Integration tests for M3 Host REST API, 5-control cap, Fog of War, and email gating."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from worldpeace.app import create_app
from worldpeace.clock import SimulatedClock
from worldpeace.config import Settings
from worldpeace.notifier import InMemoryEmailNotifier


def _make_settings(
    tmp_path: Path,
    *,
    enable_test_clock: bool = False,
) -> Settings:
    return Settings(
        db_path=tmp_path / "test_host.db",
        enable_test_clock=enable_test_clock,
        scheduler_poll_seconds=60.0,
        email_mode="disabled",
        clock_mode="simulated",
    )


async def _find_adjacent_empty(
    client: httpx.AsyncClient,
    game_id: str,
    token: str,
) -> tuple[int, int]:
    resp = await client.get(f"/api/games/{game_id}", headers={"X-Player-Token": token})
    assert resp.status_code == 200
    body = resp.json()
    grid_size = body["grid_size"]
    self_state = body["self_view"]["self_state"]
    occupied = {
        (p["x"], p["y"])
        for p in body["players_public"]
        if p["status"] == "alive" and p["x"] is not None and p["y"] is not None
    }
    sx, sy = self_state["x"], self_state["y"]
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = sx + dx, sy + dy
        if 0 <= nx < grid_size and 0 <= ny < grid_size and (nx, ny) not in occupied:
            return nx, ny
    raise AssertionError("No empty adjacent tile found")


@pytest.mark.asyncio
async def test_health_countries_and_fallback_root(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            root_resp = await client.get("/")
            assert root_resp.status_code == 200
            assert "<main>" in root_resp.text
            assert "WorldPeace" in root_resp.text

            health_resp = await client.get("/api/health")
            assert health_resp.status_code == 200
            assert health_resp.json() == {"status": "ok"}

            countries_resp = await client.get("/api/countries")
            assert countries_resp.status_code == 200
            countries = countries_resp.json()["countries"]
            assert len(countries) >= 40
            codes = {c["code"] for c in countries}
            assert {"NO", "SA", "GB", "BN", "LK"}.issubset(codes)


@pytest.mark.asyncio
async def test_game_id_existence_checked_before_token_auth(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, enable_test_clock=True))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            missing_id = "missing-game-id-999"
            headers = {"X-Player-Token": "forged-token"}
            checks = [
                await client.get(f"/api/games/{missing_id}"),
                await client.get(f"/api/games/{missing_id}", headers=headers),
                await client.post(
                    f"/api/games/{missing_id}/join",
                    json={"player_name": "P2", "country_code": "SA"},
                ),
                await client.patch(
                    f"/api/games/{missing_id}/config",
                    headers=headers,
                    json={"max_players": 6},
                ),
                await client.post(
                    f"/api/games/{missing_id}/players/p1/decision",
                    headers=headers,
                    json={"approved": True},
                ),
                await client.post(f"/api/games/{missing_id}/start", headers=headers),
                await client.post(
                    f"/api/games/{missing_id}/actions",
                    headers=headers,
                    json={"action_type": "extend_range"},
                ),
                await client.post(
                    f"/api/games/{missing_id}/jury-vote",
                    headers=headers,
                    json={"candidate_id": None},
                ),
                await client.post(
                    f"/api/games/{missing_id}/_test/advance-session",
                    headers=headers,
                ),
            ]
            for resp in checks:
                assert resp.status_code == 404, resp.text
                assert resp.json()["code"] == "GAME_NOT_FOUND"


@pytest.mark.asyncio
async def test_unauthenticated_and_role_scoped_get_game_fow(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            create_resp = await client.post(
                "/api/games",
                json={
                    "host_name": "HostNorway",
                    "host_country": "NO",
                    "max_players": 4,
                    "starting_points": 2,
                },
            )
            assert create_resp.status_code == 201
            created = create_resp.json()
            game_id = created["game_id"]
            host_id = created["host_id"]
            host_token = created["host_token"]
            assert created["invite_code"] == game_id

            p2_resp = await client.post(
                f"/api/games/{game_id}/join",
                json={"player_name": "PendingSA", "country_code": "SA"},
            )
            assert p2_resp.status_code == 202
            p2_id = p2_resp.json()["player_id"]
            p2_token = p2_resp.json()["player_token"]

            # Unauthenticated GET must omit top-level pending_requests while keeping count
            anon_get = await client.get(f"/api/games/{game_id}")
            assert anon_get.status_code == 200
            anon_body = anon_get.json()
            assert "pending_requests" not in anon_body
            assert anon_body["pending_requests_count"] == 1
            assert anon_body["self_view"] is None

            # Bad token on GET returns 401
            bad_get = await client.get(
                f"/api/games/{game_id}",
                headers={"X-Player-Token": "wrong-token"},
            )
            assert bad_get.status_code == 401
            assert bad_get.json()["code"] == "INVALID_TOKEN"

            # Non-host authenticated view cannot see pending_requests details
            p2_get = await client.get(
                f"/api/games/{game_id}",
                headers={"X-Player-Token": p2_token},
            )
            assert p2_get.status_code == 200
            assert "pending_requests" not in p2_get.json()
            assert p2_get.json()["self_view"]["pending_requests"] == []

            # Host authenticated view sees pending_requests inside self_view only
            host_get = await client.get(
                f"/api/games/{game_id}",
                headers={"X-Player-Token": host_token},
            )
            assert host_get.status_code == 200
            host_body = host_get.json()
            assert "pending_requests" not in host_body
            assert len(host_body["self_view"]["pending_requests"]) == 1
            assert host_body["self_view"]["pending_requests"][0]["player_id"] == p2_id

            # Approve and start -> verify opponent private stats stripped for everyone incl. host
            assert (
                await client.post(
                    f"/api/games/{game_id}/players/{p2_id}/decision",
                    headers={"X-Player-Token": host_token},
                    json={"approved": True},
                )
            ).status_code == 200
            assert (
                await client.post(
                    f"/api/games/{game_id}/start",
                    headers={"X-Player-Token": host_token},
                )
            ).status_code == 200

            active_host = (
                await client.get(
                    f"/api/games/{game_id}",
                    headers={"X-Player-Token": host_token},
                )
            ).json()
            for pub in active_host["players_public"]:
                for secret_key in ("ap", "hearts", "range", "email", "token"):
                    assert secret_key not in pub
            assert active_host["self_view"]["self_state"]["player_id"] == host_id
            assert active_host["self_view"]["self_state"]["ap"] == 2


@pytest.mark.asyncio
async def test_strict_5_control_cap_and_post_start_lock(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            g1 = (
                await client.post(
                    "/api/games",
                    json={"host_name": "Host1", "host_country": "NO", "max_players": 4},
                )
            ).json()
            game_id = g1["game_id"]
            host_token = g1["host_token"]

            g2 = (
                await client.post(
                    "/api/games",
                    json={"host_name": "OtherHost", "host_country": "NO"},
                )
            ).json()
            other_host_token = g2["host_token"]

            p2 = (
                await client.post(
                    f"/api/games/{game_id}/join",
                    json={"player_name": "Player2", "country_code": "SA"},
                )
            ).json()
            p2_id = p2["player_id"]
            p2_token = p2["player_token"]

            p3 = (
                await client.post(
                    f"/api/games/{game_id}/join",
                    json={"player_name": "Player3", "country_code": "GB"},
                )
            ).json()
            p3_id = p3["player_id"]

            # Missing & cross-game tokens -> 401
            assert (
                await client.patch(
                    f"/api/games/{game_id}/config",
                    json={"max_players": 6},
                )
            ).status_code == 401
            assert (
                await client.patch(
                    f"/api/games/{game_id}/config",
                    headers={"X-Player-Token": other_host_token},
                    json={"max_players": 6},
                )
            ).status_code == 401

            # Non-host token -> 403 UNAUTHORIZED_HOST on all host-only routes
            for resp in (
                await client.patch(
                    f"/api/games/{game_id}/config",
                    headers={"X-Player-Token": p2_token},
                    json={"max_players": 6},
                ),
                await client.post(
                    f"/api/games/{game_id}/players/{p3_id}/decision",
                    headers={"X-Player-Token": p2_token},
                    json={"approved": True},
                ),
                await client.post(
                    f"/api/games/{game_id}/start",
                    headers={"X-Player-Token": p2_token},
                ),
            ):
                assert resp.status_code == 403, resp.text
                assert resp.json()["code"] == "UNAUTHORIZED_HOST"

            # Extra unpermitted fields on PATCH /config rejected via ConfigDict(extra="forbid")
            extra_resp = await client.patch(
                f"/api/games/{game_id}/config",
                headers={"X-Player-Token": host_token},
                json={"starting_points": 3, "ap": 999, "hearts": 99},
            )
            assert extra_resp.status_code == 422

            # Cannot start with < 2 approved players
            solo_start = await client.post(
                f"/api/games/{game_id}/start",
                headers={"X-Player-Token": host_token},
            )
            assert solo_start.status_code == 400
            assert solo_start.json()["code"] == "NOT_ENOUGH_PLAYERS"

            # Approve P2 & update valid config (controls 1, 2, 3, 4)
            assert (
                await client.post(
                    f"/api/games/{game_id}/players/{p2_id}/decision",
                    headers={"X-Player-Token": host_token},
                    json={"approved": True},
                )
            ).status_code == 200
            cfg_resp = await client.patch(
                f"/api/games/{game_id}/config",
                headers={"X-Player-Token": host_token},
                json={
                    "max_players": 5,
                    "session_time_utc": "04:30",
                    "starting_points": 3,
                },
            )
            assert cfg_resp.status_code == 200
            assert cfg_resp.json()["config"]["max_players"] == 5
            assert cfg_resp.json()["config"]["starting_points"] == 3

            # Start game (control 5)
            start_resp = await client.post(
                f"/api/games/{game_id}/start",
                headers={"X-Player-Token": host_token},
            )
            assert start_resp.status_code == 200
            assert start_resp.json()["grid_size"] == 6

            # Post-start lock -> 409 GAME_ALREADY_STARTED
            for locked_resp in (
                await client.patch(
                    f"/api/games/{game_id}/config",
                    headers={"X-Player-Token": host_token},
                    json={"max_players": 6},
                ),
                await client.post(
                    f"/api/games/{game_id}/join",
                    json={"player_name": "Late", "country_code": "BN"},
                ),
                await client.post(
                    f"/api/games/{game_id}/players/{p3_id}/decision",
                    headers={"X-Player-Token": host_token},
                    json={"approved": True},
                ),
                await client.post(
                    f"/api/games/{game_id}/start",
                    headers={"X-Player-Token": host_token},
                ),
            ):
                assert locked_resp.status_code == 409, locked_resp.text
                assert locked_resp.json()["code"] == "GAME_ALREADY_STARTED"


@pytest.mark.asyncio
async def test_registration_bounds_and_email_validation(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            for bad_email in (
                "not-an-email",
                "alice@example.com\nBcc:evil@example.com",
                "Alice <alice@example.com>",
                "a@example.com,b@example.com",
            ):
                bad_create = await client.post(
                    "/api/games",
                    json={
                        "host_name": "Host",
                        "host_country": "NO",
                        "host_email": bad_email,
                    },
                )
                assert bad_create.status_code == 400
                assert bad_create.json()["code"] == "INVALID_EMAIL"

            # Blank whitespace-only email normalizes to None
            ok_create = await client.post(
                "/api/games",
                json={
                    "host_name": "Host",
                    "host_country": "NO",
                    "host_email": "   ",
                    "max_players": 2,
                },
            )
            assert ok_create.status_code == 201
            created = ok_create.json()
            game_id = created["game_id"]
            host_token = created["host_token"]

            bad_join = await client.post(
                f"/api/games/{game_id}/join",
                json={
                    "player_name": "Bob",
                    "country_code": "SA",
                    "email": "bob@example.com\r\nSubject: x",
                },
            )
            assert bad_join.status_code == 400
            assert bad_join.json()["code"] == "INVALID_EMAIL"

            # Duplicate name/country & invalid country
            assert (
                await client.post(
                    f"/api/games/{game_id}/join",
                    json={"player_name": "  hOsT ", "country_code": "SA"},
                )
            ).json()["code"] == "DUPLICATE_NAME"
            assert (
                await client.post(
                    f"/api/games/{game_id}/join",
                    json={"player_name": "Bob", "country_code": "no"},
                )
            ).json()["code"] == "DUPLICATE_COUNTRY"
            assert (
                await client.post(
                    f"/api/games/{game_id}/join",
                    json={"player_name": "Bob", "country_code": "ZZ"},
                )
            ).json()["code"] == "INVALID_COUNTRY"

            # Join, reject, then reclaim name & country
            p2 = (
                await client.post(
                    f"/api/games/{game_id}/join",
                    json={"player_name": "Bob", "country_code": "SA", "email": "  "},
                )
            ).json()
            assert (
                await client.post(
                    f"/api/games/{game_id}/players/{p2['player_id']}/decision",
                    headers={"X-Player-Token": host_token},
                    json={"approved": False},
                )
            ).status_code == 200

            reclaim = await client.post(
                f"/api/games/{game_id}/join",
                json={
                    "player_name": "Bob",
                    "country_code": "SA",
                    "email": "bob@example.com",
                },
            )
            assert reclaim.status_code == 202
            assert (
                await client.post(
                    f"/api/games/{game_id}/players/{reclaim.json()['player_id']}/decision",
                    headers={"X-Player-Token": host_token},
                    json={"approved": True},
                )
            ).status_code == 200

            # Lobby now full (max_players=2)
            full_resp = await client.post(
                f"/api/games/{game_id}/join",
                json={"player_name": "Third", "country_code": "GB"},
            )
            assert full_resp.status_code == 409
            assert full_resp.json()["code"] == "LOBBY_FULL"


@pytest.mark.asyncio
async def test_host_plays_under_identical_rules_and_zero_ap_rule(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            g = (
                await client.post(
                    "/api/games",
                    json={
                        "host_name": "HostPlayer",
                        "host_country": "NO",
                        "starting_points": 1,
                    },
                )
            ).json()
            game_id = g["game_id"]
            host_id = g["host_id"]
            host_token = g["host_token"]

            p2 = (
                await client.post(
                    f"/api/games/{game_id}/join",
                    json={"player_name": "PlayerTwo", "country_code": "SA"},
                )
            ).json()
            assert (
                await client.post(
                    f"/api/games/{game_id}/players/{p2['player_id']}/decision",
                    headers={"X-Player-Token": host_token},
                    json={"approved": True},
                )
            ).status_code == 200
            assert (
                await client.post(
                    f"/api/games/{game_id}/start",
                    headers={"X-Player-Token": host_token},
                )
            ).status_code == 200

            nx, ny = await _find_adjacent_empty(client, game_id, host_token)
            move_ok = await client.post(
                f"/api/games/{game_id}/actions",
                headers={"X-Player-Token": host_token},
                json={"action_type": "move", "target_x": nx, "target_y": ny},
            )
            assert move_ok.status_code == 200
            assert move_ok.json()["view"]["self_state"]["ap"] == 0

            # Host at 0 AP is blocked from further moves, yet remains ALIVE in the game
            nx2, ny2 = await _find_adjacent_empty(client, game_id, host_token)
            move_zero = await client.post(
                f"/api/games/{game_id}/actions",
                headers={"X-Player-Token": host_token},
                json={"action_type": "move", "target_x": nx2, "target_y": ny2},
            )
            assert move_zero.status_code == 400
            assert move_zero.json()["code"] == "INSUFFICIENT_AP"

            state = (
                await client.get(
                    f"/api/games/{game_id}",
                    headers={"X-Player-Token": host_token},
                )
            ).json()
            host_pub = next(p for p in state["players_public"] if p["player_id"] == host_id)
            assert host_pub["status"] == "alive"


@pytest.mark.asyncio
async def test_test_clock_hook_gating_and_one_line_session_email(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc))
    notifier_disabled = InMemoryEmailNotifier()
    app_disabled = create_app(
        _make_settings(tmp_path / "disabled", enable_test_clock=False),
        clock=clock,
        notifier=notifier_disabled,
    )
    async with app_disabled.router.lifespan_context(app_disabled):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_disabled),
            base_url="http://testserver",
        ) as client:
            created = (
                await client.post(
                    "/api/games",
                    json={"host_name": "H1", "host_country": "NO"},
                )
            ).json()
            hook_off = await client.post(
                f"/api/games/{created['game_id']}/_test/advance-session",
                headers={"X-Player-Token": created["host_token"]},
            )
            assert hook_off.status_code == 404
            assert hook_off.json()["code"] == "TEST_CLOCK_DISABLED"

    notifier = InMemoryEmailNotifier()
    app_enabled = create_app(
        _make_settings(tmp_path / "enabled", enable_test_clock=True),
        clock=clock,
        notifier=notifier,
    )
    async with app_enabled.router.lifespan_context(app_enabled):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_enabled),
            base_url="http://testserver",
        ) as client:
            created = (
                await client.post(
                    "/api/games",
                    json={
                        "host_name": "HostEmail",
                        "host_country": "NO",
                        "host_email": "host@example.com",
                        "starting_points": 0,
                    },
                )
            ).json()
            game_id = created["game_id"]
            host_token = created["host_token"]

            p2 = (
                await client.post(
                    f"/api/games/{game_id}/join",
                    json={"player_name": "NoEmailPlayer", "country_code": "SA"},
                )
            ).json()
            assert (
                await client.post(
                    f"/api/games/{game_id}/players/{p2['player_id']}/decision",
                    headers={"X-Player-Token": host_token},
                    json={"approved": True},
                )
            ).status_code == 200

            # Pre-start advance-session returns 409 GAME_NOT_ACTIVE and sends 0 emails
            pre_start = await client.post(
                f"/api/games/{game_id}/_test/advance-session",
                headers={"X-Player-Token": host_token},
            )
            assert pre_start.status_code == 409
            assert pre_start.json()["code"] == "GAME_NOT_ACTIVE"
            assert notifier.messages == []

            assert (
                await client.post(
                    f"/api/games/{game_id}/start",
                    headers={"X-Player-Token": host_token},
                )
            ).status_code == 200

            # Non-host rejected with 403 UNAUTHORIZED_HOST
            non_host = await client.post(
                f"/api/games/{game_id}/_test/advance-session",
                headers={"X-Player-Token": p2["player_token"]},
            )
            assert non_host.status_code == 403
            assert non_host.json()["code"] == "UNAUTHORIZED_HOST"

            # Host triggers session tick -> +1 AP to both, 1 single-line email to host only
            tick_resp = await client.post(
                f"/api/games/{game_id}/_test/advance-session",
                headers={"X-Player-Token": host_token},
            )
            assert tick_resp.status_code == 200
            tick_body: dict[str, Any] = tick_resp.json()
            assert tick_body["tick_applied"] is True
            assert tick_body["session_number"] == 1
            assert len(notifier.messages) == 1
            msg = notifier.messages[0]
            assert msg.to == "host@example.com"
            assert "\n" not in msg.body and "\r" not in msg.body
            assert "\n" not in msg.subject and "\r" not in msg.subject
