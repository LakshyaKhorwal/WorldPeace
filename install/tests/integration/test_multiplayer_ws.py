"""Integration tests for live WebSocket hub, multiplayer sync, Fog of War, and scheduler broadcasts."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from worldpeace.app import create_app
from worldpeace.clock import SimulatedClock
from worldpeace.config import Settings
from worldpeace.engine import GameEngine
from worldpeace.models import GameConfig
from worldpeace.notifier import InMemoryEmailNotifier
from worldpeace.ws_hub import WebSocketHub


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.asynccontextmanager
async def _live_server(app: Any) -> AsyncIterator[tuple[str, str]]:
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(0.05)
        assert server.started, "Uvicorn test server failed to start"
        yield f"http://127.0.0.1:{port}", f"ws://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, timeout=5.0)


async def _recv_until(
    ws: Any,
    predicate: Any,
    *,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("Timed out waiting for matching WebSocket frame")
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        msg = json.loads(raw)
        if predicate(msg):
            return msg


def _assert_fow_safe(view: dict[str, Any], viewer_id: str) -> None:
    for pub in view["players"]:
        for secret in ("ap", "hearts", "range", "email", "token"):
            assert secret not in pub
    if view["self_state"] is not None:
        assert view["self_state"]["player_id"] == viewer_id


@pytest.mark.asyncio
async def test_ws_lobby_sync_gameplay_fow_and_error_isolation(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc))
    settings = Settings(
        db_path=tmp_path / "ws_game.db",
        enable_test_clock=True,
        scheduler_poll_seconds=60.0,
        email_mode="disabled",
        clock_mode="simulated",
    )
    app = create_app(settings, clock=clock, notifier=InMemoryEmailNotifier())

    async with _live_server(app) as (http_url, ws_url):
        async with httpx.AsyncClient(base_url=http_url, timeout=10.0) as client:
            created = (
                await client.post(
                    "/api/games",
                    json={
                        "host_name": "HostPlayer",
                        "host_country": "NO",
                        "starting_points": 5,
                    },
                )
            ).json()
            game_id = created["game_id"]
            host_id = created["host_id"]
            host_token = created["host_token"]

            async with websockets.connect(
                f"{ws_url}/api/games/{game_id}/ws?token={host_token}"
            ) as host_ws:
                init_host = json.loads(await asyncio.wait_for(host_ws.recv(), timeout=5.0))
                assert init_host["type"] == "state_sync"
                assert init_host["view"]["status"] == "lobby"
                _assert_fow_safe(init_host["view"], host_id)

                # Join Player 2 & Player 3 via REST -> Host WS receives live pending updates
                p2 = (
                    await client.post(
                        f"/api/games/{game_id}/join",
                        json={"player_name": "Player2", "country_code": "SA"},
                    )
                ).json()
                p2_id, p2_tok = p2["player_id"], p2["player_token"]
                host_sees_p2 = await _recv_until(
                    host_ws,
                    lambda m: m.get("type") == "state_sync"
                    and m["view"]["pending_requests_count"] == 1,
                )
                assert host_sees_p2["view"]["pending_requests"][0]["player_id"] == p2_id

                p3 = (
                    await client.post(
                        f"/api/games/{game_id}/join",
                        json={"player_name": "Player3", "country_code": "GB"},
                    )
                ).json()
                p3_id, p3_tok = p3["player_id"], p3["player_token"]

                # Pending P2 may connect to WS and wait for approval + start
                async with (
                    websockets.connect(
                        f"{ws_url}/api/games/{game_id}/ws?token={p2_tok}"
                    ) as p2_ws,
                    websockets.connect(
                        f"{ws_url}/api/games/{game_id}/ws?token={p3_tok}"
                    ) as p3_ws,
                ):
                    p2_init = json.loads(await asyncio.wait_for(p2_ws.recv(), timeout=5.0))
                    assert p2_init["type"] == "state_sync"
                    assert p2_init["view"]["pending_requests"] == []
                    _ = json.loads(await asyncio.wait_for(p3_ws.recv(), timeout=5.0))

                    # Approve both and start game via REST -> all 3 WS transition to active
                    assert (
                        await client.post(
                            f"/api/games/{game_id}/players/{p2_id}/decision",
                            headers={"X-Player-Token": host_token},
                            json={"approved": True},
                        )
                    ).status_code == 200
                    assert (
                        await client.post(
                            f"/api/games/{game_id}/players/{p3_id}/decision",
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

                    host_active = await _recv_until(
                        host_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["status"] == "active",
                    )
                    p2_active = await _recv_until(
                        p2_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["status"] == "active",
                    )
                    p3_active = await _recv_until(
                        p3_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["status"] == "active",
                    )
                    assert host_active["view"]["grid_size"] == 7
                    assert p2_active["view"]["self_state"]["ap"] == 5
                    assert p3_active["view"]["self_state"]["ap"] == 5

                    # Invalid JSON / insufficient-or-bad WS command emits action_error ONLY to sender
                    await p2_ws.send("{not-valid-json")
                    err_msg = json.loads(await asyncio.wait_for(p2_ws.recv(), timeout=5.0))
                    assert err_msg["type"] == "action_error"
                    assert err_msg["code"] == "INVALID_MESSAGE"

                    # Valid WS action: P2 extends range (-2 AP -> 3 AP, range 4)
                    await p2_ws.send(json.dumps({"type": "action", "action_type": "extend_range"}))
                    p2_after_ext = await _recv_until(
                        p2_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["self_state"]["range"] == 4,
                    )
                    assert p2_after_ext["view"]["self_state"]["ap"] == 3
                    host_after_ext = await _recv_until(
                        host_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["state_seq"] == p2_after_ext["state_seq"],
                    )
                    _assert_fow_safe(host_after_ext["view"], host_id)

                    # Host extends range twice so Host reaches range=5 (covers most of 7x7) -> 1 AP left
                    # Or extend once (range=4) and check distance to P2/P3; if needed extend twice
                    await host_ws.send(json.dumps({"type": "action", "action_type": "extend_range"}))
                    host_ext1 = await _recv_until(
                        host_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["self_state"]["range"] == 4,
                    )
                    await host_ws.send(json.dumps({"type": "action", "action_type": "extend_range"}))
                    host_ext2 = await _recv_until(
                        host_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["self_state"]["range"] == 5,
                    )
                    assert host_ext2["view"]["self_state"]["ap"] == 1

                    # P3 attacks Host or gives AP to Host if in range; first let's extend P3 range to 6
                    # Wait: P3 has 5 AP -> extend_range x2 = 4 AP -> range 5, 1 AP left
                    await p3_ws.send(json.dumps({"type": "action", "action_type": "extend_range"}))
                    await _recv_until(
                        p3_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["self_state"]["range"] == 4,
                    )
                    await p3_ws.send(json.dumps({"type": "action", "action_type": "extend_range"}))
                    p3_ext2 = await _recv_until(
                        p3_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["self_state"]["range"] == 5,
                    )
                    assert p3_ext2["view"]["self_state"]["ap"] == 1

                    # Ensure P3 is within range of P2 (max distance in 7x7 is sqrt(6^2+6^2)=8.48; if >5, give session AP)
                    await client.post(
                        f"/api/games/{game_id}/_test/advance-session",
                        headers={"X-Player-Token": host_token},
                    )
                    await client.post(
                        f"/api/games/{game_id}/_test/advance-session",
                        headers={"X-Player-Token": host_token},
                    )
                    await client.post(
                        f"/api/games/{game_id}/_test/advance-session",
                        headers={"X-Player-Token": host_token},
                    )
                    p3_after_ticks = await _recv_until(
                        p3_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["session_number"] == 3,
                    )
                    assert p3_after_ticks["view"]["self_state"]["ap"] == 4

                    # Extend P3 range once more if needed so P3 has range >= 9 (max on 7x7 is 8.49)
                    await p3_ws.send(json.dumps({"type": "action", "action_type": "extend_range"}))
                    await _recv_until(
                        p3_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["self_state"]["range"] == 6,
                    )
                    await client.post(
                        f"/api/games/{game_id}/_test/advance-session",
                        headers={"X-Player-Token": host_token},
                    )
                    await client.post(
                        f"/api/games/{game_id}/_test/advance-session",
                        headers={"X-Player-Token": host_token},
                    )
                    await client.post(
                        f"/api/games/{game_id}/_test/advance-session",
                        headers={"X-Player-Token": host_token},
                    )
                    await client.post(
                        f"/api/games/{game_id}/_test/advance-session",
                        headers={"X-Player-Token": host_token},
                    )
                    await client.post(
                        f"/api/games/{game_id}/_test/advance-session",
                        headers={"X-Player-Token": host_token},
                    )
                    await _recv_until(
                        p3_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["session_number"] == 8,
                    )
                    # P3 now has 7 AP -> extend range x2 -> range 8 (covers almost all) + x1 -> range 9 (covers all 7x7)
                    for target_r in (7, 8, 9):
                        await p3_ws.send(
                            json.dumps({"type": "action", "action_type": "extend_range"})
                        )
                        await _recv_until(
                            p3_ws,
                            lambda m, r=target_r: m.get("type") == "state_sync"
                            and m["view"]["self_state"]["range"] == r,
                        )

                    # Now P3 non-lethally attacks P2 -> P2 sees damage_received with from_player_id=None!
                    await p3_ws.send(
                        json.dumps(
                            {
                                "type": "action",
                                "action_type": "attack",
                                "target_player_id": p2_id,
                            }
                        )
                    )
                    p2_hit = await _recv_until(
                        p2_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["self_state"]["hearts"] == 2,
                    )
                    dmg_notices = [
                        n
                        for n in p2_hit["view"]["private_notices"]
                        if n["kind"] == "damage_received"
                    ]
                    assert len(dmg_notices) == 1
                    assert dmg_notices[0]["from_player_id"] is None

                    # Host should NOT see P2's hearts or damage notice
                    host_sync = await _recv_until(
                        host_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["state_seq"] == p2_hit["state_seq"],
                    )
                    _assert_fow_safe(host_sync["view"], host_id)
                    assert all(
                        n["kind"] != "damage_received"
                        for n in host_sync["view"]["private_notices"]
                    )

                    # Advance 2 more sessions so P3 has >= 3 AP, then finish P2 -> killer revealed + Jury vote
                    await client.post(
                        f"/api/games/{game_id}/_test/advance-session",
                        headers={"X-Player-Token": host_token},
                    )
                    await client.post(
                        f"/api/games/{game_id}/_test/advance-session",
                        headers={"X-Player-Token": host_token},
                    )
                    await _recv_until(
                        p3_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["session_number"] == 10,
                    )
                    for expected_hearts in (1, 0):
                        await p3_ws.send(
                            json.dumps(
                                {
                                    "type": "action",
                                    "action_type": "attack",
                                    "target_player_id": p2_id,
                                }
                            )
                        )
                        p2_state = await _recv_until(
                            p2_ws,
                            lambda m, h=expected_hearts: m.get("type") == "state_sync"
                            and m["view"]["self_state"]["hearts"] == h,
                        )
                    assert p2_state["view"]["self_state"]["status"] == "eliminated"
                    assert p2_state["view"]["self_state"]["killed_by_id"] == p3_id
                    assert p2_state["view"]["eliminations"][0]["killer_id"] == p3_id

                    # P2 (eliminated juror) votes for Host via WS
                    await p2_ws.send(
                        json.dumps({"type": "jury_vote", "candidate_id": host_id})
                    )
                    p2_voted = await _recv_until(
                        p2_ws,
                        lambda m: m.get("type") == "state_sync"
                        and m["view"]["self_state"]["jury_vote_target_id"] == host_id,
                    )
                    assert p2_voted["event"] == {"type": "jury_vote"}


@pytest.mark.asyncio
async def test_ws_rejects_invalid_missing_cross_game_and_rejected_tokens(tmp_path: Path) -> None:
    settings = Settings(
        db_path=tmp_path / "ws_auth.db",
        enable_test_clock=False,
        scheduler_poll_seconds=60.0,
        email_mode="disabled",
        clock_mode="simulated",
    )
    app = create_app(settings, notifier=InMemoryEmailNotifier())

    async with _live_server(app) as (http_url, ws_url):
        async with httpx.AsyncClient(base_url=http_url, timeout=10.0) as client:
            g1 = (
                await client.post(
                    "/api/games",
                    json={"host_name": "Host1", "host_country": "NO"},
                )
            ).json()
            g2 = (
                await client.post(
                    "/api/games",
                    json={"host_name": "Host2", "host_country": "SA"},
                )
            ).json()

            rej = (
                await client.post(
                    f"/api/games/{g1['game_id']}/join",
                    json={"player_name": "Rejected", "country_code": "GB"},
                )
            ).json()
            assert (
                await client.post(
                    f"/api/games/{g1['game_id']}/players/{rej['player_id']}/decision",
                    headers={"X-Player-Token": g1["host_token"]},
                    json={"approved": False},
                )
            ).status_code == 200

            bad_urls = [
                f"{ws_url}/api/games/{g1['game_id']}/ws",
                f"{ws_url}/api/games/{g1['game_id']}/ws?token=invalid-token",
                f"{ws_url}/api/games/{g1['game_id']}/ws?token={g2['host_token']}",
                f"{ws_url}/api/games/{g1['game_id']}/ws?token={rej['player_token']}",
                f"{ws_url}/api/games/nonexistent-game/ws?token={g1['host_token']}",
            ]
            for url in bad_urls:
                with pytest.raises((InvalidStatus, ConnectionClosed)):
                    async with websockets.connect(url) as ws:
                        await asyncio.wait_for(ws.recv(), timeout=2.0)


@pytest.mark.asyncio
async def test_scheduler_background_poll_broadcasts_session_tick_over_ws(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 12, 3, 21, 59, 0, tzinfo=timezone.utc))
    notifier = InMemoryEmailNotifier()
    settings = Settings(
        db_path=tmp_path / "ws_sched.db",
        enable_test_clock=False,
        scheduler_poll_seconds=0.1,
        email_mode="disabled",
        clock_mode="simulated",
    )
    app = create_app(settings, clock=clock, notifier=notifier)

    async with _live_server(app) as (http_url, ws_url):
        async with httpx.AsyncClient(base_url=http_url, timeout=10.0) as client:
            g = (
                await client.post(
                    "/api/games",
                    json={
                        "host_name": "HostSched",
                        "host_country": "NO",
                        "host_email": "host@example.com",
                        "session_time_utc": "22:00",
                        "starting_points": 0,
                    },
                )
            ).json()
            game_id = g["game_id"]
            host_token = g["host_token"]
            p2 = (
                await client.post(
                    f"/api/games/{game_id}/join",
                    json={"player_name": "P2Sched", "country_code": "SA"},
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

            async with websockets.connect(
                f"{ws_url}/api/games/{game_id}/ws?token={host_token}"
            ) as host_ws:
                init = json.loads(await asyncio.wait_for(host_ws.recv(), timeout=5.0))
                assert init["view"]["session_number"] == 0
                assert init["view"]["self_state"]["ap"] == 0

                # Advance simulated clock across 22:00 UTC boundary
                clock.advance(timedelta(minutes=2))
                tick_msg = await _recv_until(
                    host_ws,
                    lambda m: m.get("type") == "state_sync"
                    and m["view"]["session_number"] == 1,
                    timeout_s=5.0,
                )
                assert tick_msg["event"]["type"] == "session_tick"
                assert tick_msg["view"]["self_state"]["ap"] == 1
                assert len(notifier.messages) == 1
                assert notifier.messages[0].to == "host@example.com"


@pytest.mark.asyncio
async def test_ws_hub_slow_dead_client_eviction_does_not_block_healthy_clients() -> None:
    class _StallingWebSocket:
        def __init__(self) -> None:
            self.closed_codes: list[int] = []

        async def send_text(self, _data: str) -> None:
            await asyncio.sleep(5.0)

        async def close(self, code: int = 1000) -> None:
            self.closed_codes.append(code)

    class _HealthyWebSocket:
        def __init__(self) -> None:
            self.sent: list[str] = []

        async def send_text(self, data: str) -> None:
            self.sent.append(data)

        async def close(self, code: int = 1000) -> None:
            return None

    clock = SimulatedClock(datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc))
    engine, host_id, host_tok = GameEngine.create_game(
        "Host",
        "NO",
        config=GameConfig(starting_points=5),
        clock=clock,
    )
    p2_id, p2_tok = engine.request_join("P2", "SA")
    engine.decide_join(host_id, p2_id, True)
    engine.start_game(host_id)

    hub = WebSocketHub(clock=clock, queue_maxsize=8, send_timeout_s=0.15)
    slow_ws = _StallingWebSocket()
    good_ws = _HealthyWebSocket()

    await hub.connect(
        engine.game_id,
        host_id,
        slow_ws,  # type: ignore[arg-type]
        token=host_tok,
        initial_view=engine.project_view(host_id),
    )
    await hub.connect(
        engine.game_id,
        p2_id,
        good_ws,  # type: ignore[arg-type]
        token=p2_tok,
        initial_view=engine.project_view(p2_id),
    )

    t0 = asyncio.get_running_loop().time()
    async with hub.lock_for(engine.game_id):
        for _ in range(3):
            engine.advance_session_tick()
            await hub.broadcast_engine(engine, event={"type": "session_tick"})
    elapsed = asyncio.get_running_loop().time() - t0
    assert elapsed < 0.5

    await asyncio.sleep(0.3)
    # Healthy client received initial + 3 ticks in strict monotonic order
    seqs = [json.loads(raw)["state_seq"] for raw in good_ws.sent]
    assert len(seqs) == 4
    assert seqs == sorted(seqs) and len(set(seqs)) == 4
    # Slow client timed out and was auto-evicted
    assert hub.connection_count(engine.game_id) == 1
    assert len(slow_ws.closed_codes) >= 1

    await hub.close_all()
