"""Concurrency and load tests for simultaneous session-start WebSocket traffic."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
import websockets

from worldpeace.app import create_app
from worldpeace.clock import SimulatedClock
from worldpeace.config import Settings
from worldpeace.countries import list_countries
from worldpeace.notifier import InMemoryEmailNotifier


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
        await asyncio.wait_for(task, timeout=10.0)


async def _collect_until_seq(
    ws: Any,
    target_seq: int,
    *,
    timeout_s: float = 8.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    syncs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out waiting for state_seq >= {target_seq}; last syncs={len(syncs)}"
            )
        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=remaining))
        if msg.get("type") == "state_sync":
            syncs.append(msg)
            if msg["state_seq"] >= target_seq:
                return syncs, errors
        elif msg.get("type") == "action_error":
            errors.append(msg)


def _pick_empty_neighbor(
    view: dict[str, Any],
    reserved: set[tuple[int, int]],
) -> tuple[int, int] | None:
    grid_size = view["grid_size"]
    self_state = view["self_state"]
    sx, sy = self_state["x"], self_state["y"]
    occupied = {
        (p["x"], p["y"])
        for p in view["players"]
        if p["status"] == "alive" and p["x"] is not None and p["y"] is not None
    }
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = sx + dx, sy + dy
        if (
            0 <= nx < grid_size
            and 0 <= ny < grid_size
            and (nx, ny) not in occupied
            and (nx, ny) not in reserved
        ):
            reserved.add((nx, ny))
            return nx, ny
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("player_count", [16, 32])
async def test_concurrent_session_start_and_ws_burst_convergence(
    tmp_path: Path,
    player_count: int,
) -> None:
    clock = SimulatedClock(datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc))
    settings = Settings(
        db_path=tmp_path / f"load_{player_count}.db",
        enable_test_clock=True,
        scheduler_poll_seconds=60.0,
        email_mode="disabled",
        clock_mode="simulated",
    )
    app = create_app(settings, clock=clock, notifier=InMemoryEmailNotifier())
    countries = list_countries()
    assert len(countries) >= player_count

    async with _live_server(app) as (http_url, ws_url):
        async with httpx.AsyncClient(base_url=http_url, timeout=15.0) as client:
            created = (
                await client.post(
                    "/api/games",
                    json={
                        "host_name": "LoadHost",
                        "host_country": countries[0].code,
                        "max_players": player_count,
                        "starting_points": 0,
                    },
                )
            ).json()
            game_id = created["game_id"]
            host_id = created["host_id"]
            host_token = created["host_token"]

            players: list[tuple[str, str]] = [(host_id, host_token)]
            for idx in range(1, player_count):
                join = (
                    await client.post(
                        f"/api/games/{game_id}/join",
                        json={
                            "player_name": f"LoadP{idx:02d}",
                            "country_code": countries[idx].code,
                        },
                    )
                ).json()
                pid, ptok = join["player_id"], join["player_token"]
                assert (
                    await client.post(
                        f"/api/games/{game_id}/players/{pid}/decision",
                        headers={"X-Player-Token": host_token},
                        json={"approved": True},
                    )
                ).status_code == 200
                players.append((pid, ptok))

            start_resp = await client.post(
                f"/api/games/{game_id}/start",
                headers={"X-Player-Token": host_token},
            )
            assert start_resp.status_code == 200
            start_seq = start_resp.json()["state_seq"]

            sockets = await asyncio.gather(
                *[
                    websockets.connect(f"{ws_url}/api/games/{game_id}/ws?token={tok}")
                    for _, tok in players
                ]
            )
            try:
                initial_frames = await asyncio.gather(
                    *[
                        asyncio.wait_for(ws.recv(), timeout=5.0)
                        for ws in sockets
                    ]
                )
                initial_views = [json.loads(raw)["view"] for raw in initial_frames]
                assert all(v["state_seq"] == start_seq for v in initial_views)
                assert all(v["self_state"]["ap"] == 0 for v in initial_views)

                # Trigger session start (+1 AP to all players) and measure fan-out latency
                t_tick = time.monotonic()
                tick_resp = await client.post(
                    f"/api/games/{game_id}/_test/advance-session",
                    headers={"X-Player-Token": host_token},
                )
                assert tick_resp.status_code == 200
                tick_seq = tick_resp.json()["state_seq"]

                tick_results = await asyncio.gather(
                    *[_collect_until_seq(ws, tick_seq, timeout_s=5.0) for ws in sockets]
                )
                tick_latency = time.monotonic() - t_tick
                assert tick_latency < 5.0
                for syncs, _ in tick_results:
                    latest = syncs[-1]
                    assert latest["state_seq"] == tick_seq
                    assert latest["view"]["self_state"]["ap"] == 1

                # Fire simultaneous move commands across all connected clients
                reserved: set[tuple[int, int]] = set()
                send_coros = []
                active_movers = 0
                for idx, ws in enumerate(sockets):
                    target = _pick_empty_neighbor(tick_results[idx][0][-1]["view"], reserved)
                    if target is not None:
                        active_movers += 1
                        send_coros.append(
                            ws.send(
                                json.dumps(
                                    {
                                        "type": "action",
                                        "action_type": "move",
                                        "target_x": target[0],
                                        "target_y": target[1],
                                    }
                                )
                            )
                        )
                assert active_movers >= player_count - 2

                t_burst = time.monotonic()
                await asyncio.gather(*send_coros)

                expected_final_seq = tick_seq + active_movers
                burst_results = await asyncio.gather(
                    *[
                        _collect_until_seq(ws, expected_final_seq, timeout_s=10.0)
                        for ws in sockets
                    ]
                )
                assert time.monotonic() - t_burst < 10.0

                final_rest = (
                    await client.get(
                        f"/api/games/{game_id}",
                        headers={"X-Player-Token": host_token},
                    )
                ).json()
                assert final_rest["state_seq"] == expected_final_seq

                for idx, (syncs, errors) in enumerate(burst_results):
                    seqs = [m["state_seq"] for m in syncs]
                    assert seqs == sorted(seqs)
                    assert syncs[-1]["state_seq"] == expected_final_seq
                    assert errors == []
                    viewer_id = players[idx][0]
                    for frame in syncs:
                        assert frame["view"]["self_state"]["player_id"] == viewer_id
                        assert frame["view"]["self_state"]["ap"] >= 0
                        for pub in frame["view"]["players"]:
                            assert "ap" not in pub
                            assert "hearts" not in pub
                            assert "range" not in pub

                # Verify all living players remain on unique coordinates
                coords = [
                    (p["x"], p["y"])
                    for p in final_rest["players_public"]
                    if p["status"] == "alive"
                ]
                assert len(coords) == player_count
                assert len(set(coords)) == player_count
            finally:
                await asyncio.gather(*[ws.close() for ws in sockets], return_exceptions=True)


@pytest.mark.asyncio
async def test_concurrent_double_spend_race_and_dead_socket_resilience(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc))
    settings = Settings(
        db_path=tmp_path / "load_race.db",
        enable_test_clock=True,
        scheduler_poll_seconds=60.0,
        email_mode="disabled",
        clock_mode="simulated",
    )
    app = create_app(settings, clock=clock, notifier=InMemoryEmailNotifier())
    countries = list_countries()
    player_count = 16

    async with _live_server(app) as (http_url, ws_url):
        async with httpx.AsyncClient(base_url=http_url, timeout=15.0) as client:
            created = (
                await client.post(
                    "/api/games",
                    json={
                        "host_name": "RaceHost",
                        "host_country": countries[0].code,
                        "max_players": player_count,
                        "starting_points": 1,
                    },
                )
            ).json()
            game_id = created["game_id"]
            host_token = created["host_token"]
            players: list[tuple[str, str]] = [(created["host_id"], host_token)]

            for idx in range(1, player_count):
                join = (
                    await client.post(
                        f"/api/games/{game_id}/join",
                        json={
                            "player_name": f"RaceP{idx:02d}",
                            "country_code": countries[idx].code,
                        },
                    )
                ).json()
                assert (
                    await client.post(
                        f"/api/games/{game_id}/players/{join['player_id']}/decision",
                        headers={"X-Player-Token": host_token},
                        json={"approved": True},
                    )
                ).status_code == 200
                players.append((join["player_id"], join["player_token"]))

            assert (
                await client.post(
                    f"/api/games/{game_id}/start",
                    headers={"X-Player-Token": host_token},
                )
            ).status_code == 200

            sockets = await asyncio.gather(
                *[
                    websockets.connect(f"{ws_url}/api/games/{game_id}/ws?token={tok}")
                    for _, tok in players
                ]
            )
            try:
                init_frames = [
                    json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    for ws in sockets
                ]

                # Abruptly drop 2 sockets before burst to verify dead-client isolation
                for dead_idx in (0, 1):
                    await sockets[dead_idx].close()

                # On remaining 14 sockets (each with 1 AP), fire TWO concurrent actions per player
                # (double-spend attempt: two orthogonal moves at once)
                race_sends = []
                for idx in range(2, player_count):
                    view = init_frames[idx]["view"]
                    grid_size = view["grid_size"]
                    sx, sy = view["self_state"]["x"], view["self_state"]["y"]
                    occupied = {
                        (p["x"], p["y"])
                        for p in view["players"]
                        if p["status"] == "alive"
                    }
                    candidates = [
                        (sx + dx, sy + dy)
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if 0 <= sx + dx < grid_size
                        and 0 <= sy + dy < grid_size
                        and (sx + dx, sy + dy) not in occupied
                    ]
                    assert len(candidates) >= 1
                    first = candidates[0]
                    second = candidates[1] if len(candidates) > 1 else candidates[0]
                    race_sends.append(
                        sockets[idx].send(
                            json.dumps(
                                {
                                    "type": "action",
                                    "action_type": "move",
                                    "target_x": first[0],
                                    "target_y": first[1],
                                }
                            )
                        )
                    )
                    race_sends.append(
                        sockets[idx].send(
                            json.dumps(
                                {
                                    "type": "action",
                                    "action_type": "move",
                                    "target_x": second[0],
                                    "target_y": second[1],
                                }
                            )
                        )
                    )

                await asyncio.gather(*race_sends)

                # Wait deterministically until every healthy socket receives its losing action_error
                async def _wait_for_error(ws: Any) -> list[dict[str, Any]]:
                    errs: list[dict[str, Any]] = []
                    deadline = time.monotonic() + 5.0
                    while not errs:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("Timed out waiting for double-spend action_error")
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=remaining))
                        if msg.get("type") == "action_error":
                            errs.append(msg)
                    return errs

                pre_tick_errors = await asyncio.gather(
                    *[_wait_for_error(sockets[idx]) for idx in range(2, player_count)]
                )
                for errs in pre_tick_errors:
                    assert len(errs) >= 1
                    assert all(e["code"] != "CONCURRENCY_CONFLICT" for e in errs)

                # Trigger session tick after race; healthy 14 sockets must still receive it fast
                tick_resp = await client.post(
                    f"/api/games/{game_id}/_test/advance-session",
                    headers={"X-Player-Token": host_token},
                )
                assert tick_resp.status_code == 200
                tick_seq = tick_resp.json()["state_seq"]

                healthy_results = await asyncio.gather(
                    *[
                        _collect_until_seq(sockets[idx], tick_seq, timeout_s=5.0)
                        for idx in range(2, player_count)
                    ]
                )
                for syncs, errors in healthy_results:
                    assert syncs[-1]["state_seq"] == tick_seq
                    # After 1 AP spent (or 0 if collided) + 1 session AP, AP must be 1 or 2 (never negative)
                    assert syncs[-1]["view"]["self_state"]["ap"] in {1, 2}
                    assert all(e["code"] != "CONCURRENCY_CONFLICT" for e in errors)
            finally:
                await asyncio.gather(*[ws.close() for ws in sockets], return_exceptions=True)
