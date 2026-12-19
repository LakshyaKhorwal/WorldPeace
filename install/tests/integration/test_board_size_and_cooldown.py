"""Host-chosen board size (5..100) and session cooldown (1 minute .. 1 day)."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from worldpeace import (
    COUNTRIES,
    GameConfig,
    GameEngine,
    GameRepository,
    InMemoryEmailNotifier,
    RuleViolation,
    SessionScheduler,
    SimulatedClock,
    compute_due_boundaries,
    first_session_boundary,
    next_session_boundary,
)
from worldpeace.app import create_app
from worldpeace.config import Settings

UTC = timezone.utc


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "bs.db",
        scheduler_poll_seconds=60.0,
        email_mode="disabled",
        clock_mode="simulated",
    )


def _lobby(config: GameConfig, players: int = 2) -> tuple[GameEngine, str]:
    engine, host_id, _ = GameEngine.create_game("Host", COUNTRIES[0].code, config=config)
    for i in range(1, players):
        pid, _ = engine.request_join(f"P{i}", COUNTRIES[i].code)
        engine.decide_join(host_id, pid, True)
    return engine, host_id


# ----------------------------------------------------------------- board size


@pytest.mark.parametrize("n", [5, 6, 37, 100])
def test_host_board_size_is_used_at_start(n: int) -> None:
    engine, host_id = _lobby(GameConfig(board_size=n))
    assert engine.start_game(host_id) == n
    assert engine.grid_size == n
    for pid in (p.player_id for p in engine.project_view(host_id).players):
        view = engine.project_view(pid).self_state
        assert 0 <= view.x < n and 0 <= view.y < n  # type: ignore[union-attr,operator]


def test_board_size_none_keeps_auto_scaling() -> None:
    engine, host_id = _lobby(GameConfig(), players=2)
    assert engine.start_game(host_id) == 6  # max(5, ceil(sqrt(32)))


@pytest.mark.parametrize("bad", [4, 0, -1, 101, 1000])
def test_board_size_bounds_rejected(bad: int) -> None:
    engine, host_id = _lobby(GameConfig())
    with pytest.raises(RuleViolation) as exc:
        engine.update_config(host_id, board_size=bad)
    assert exc.value.code == "INVALID_CONFIG"
    assert engine.config.board_size is None


def test_board_size_update_and_reset_to_auto() -> None:
    engine, host_id = _lobby(GameConfig())
    assert engine.update_config(host_id, board_size=50).board_size == 50
    # Omitting board_size keeps it.
    assert engine.update_config(host_id, starting_points=3).board_size == 50
    # Explicit None returns to auto.
    assert engine.update_config(host_id, board_size=None).board_size is None


def test_board_too_small_for_players_rejected() -> None:
    engine, host_id = _lobby(GameConfig(max_players=30, board_size=5), players=26)
    with pytest.raises(RuleViolation) as exc:
        engine.start_game(host_id)
    assert exc.value.code == "INVALID_CONFIG"


def test_board_size_non_host_rejected() -> None:
    engine, host_id = _lobby(GameConfig())
    other = next(p.player_id for p in engine.project_view(host_id).players if p.player_id != host_id)
    with pytest.raises(RuleViolation) as exc:
        engine.update_config(other, board_size=20)
    assert exc.value.code == "UNAUTHORIZED_HOST"


# ------------------------------------------------------------------- cooldown


def test_cooldown_default_is_one_day_and_bounds() -> None:
    assert GameConfig().session_cooldown_minutes == 1440
    engine, host_id = _lobby(GameConfig())
    assert engine.update_config(host_id, session_cooldown_minutes=1).session_cooldown_minutes == 1
    assert engine.update_config(host_id, session_cooldown_minutes=1440).session_cooldown_minutes == 1440
    for bad in (0, -5, 1441):
        with pytest.raises(RuleViolation):
            engine.update_config(host_id, session_cooldown_minutes=bad)


def test_one_day_period_matches_classic_daily_boundaries() -> None:
    for start in (
        datetime(2026, 1, 1, 20, 0, tzinfo=UTC),
        datetime(2026, 1, 1, 22, 0, tzinfo=UTC),
        datetime(2026, 1, 1, 23, 30, tzinfo=UTC),
    ):
        daily = first_session_boundary(start, time(22, 0))
        assert first_session_boundary(start, time(22, 0), timedelta(days=1)) == daily


def test_short_cooldown_boundaries_anchor_on_session_time() -> None:
    period = timedelta(minutes=15)
    # Anchor 22:00 -> boundaries ..., 10:00, 10:15, ...; start 10:07 -> 10:15.
    start = datetime(2026, 1, 1, 10, 7, tzinfo=UTC)
    assert first_session_boundary(start, time(22, 0), period) == datetime(2026, 1, 1, 10, 15, tzinfo=UTC)
    # Starting exactly on a boundary skips it (no t=0 double grant).
    on = datetime(2026, 1, 1, 10, 15, tzinfo=UTC)
    assert first_session_boundary(on, time(22, 0), period) == datetime(2026, 1, 1, 10, 30, tzinfo=UTC)

    due = compute_due_boundaries(start, time(22, 0), datetime(2026, 1, 1, 11, 0, tzinfo=UTC), period=period)
    assert [d.minute for d in due] == [15, 30, 45, 0]
    nxt = next_session_boundary(start, time(22, 0), datetime(2026, 1, 1, 11, 0, tzinfo=UTC), period)
    assert nxt == datetime(2026, 1, 1, 11, 15, tzinfo=UTC)


def test_one_minute_cooldown_boundaries() -> None:
    start = datetime(2026, 1, 1, 10, 0, 30, tzinfo=UTC)
    period = timedelta(minutes=1)
    assert first_session_boundary(start, time(22, 0), period) == datetime(2026, 1, 1, 10, 1, tzinfo=UTC)
    due = compute_due_boundaries(start, time(22, 0), datetime(2026, 1, 1, 10, 5, 59, tzinfo=UTC), period=period)
    assert len(due) == 5


@pytest.mark.asyncio
async def test_scheduler_ticks_on_cooldown(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 1, 1, 10, 0, 30, tzinfo=UTC))
    repo = GameRepository(tmp_path / "cd.db", clock=clock)
    scheduler = SessionScheduler(repo, InMemoryEmailNotifier(), clock)

    engine, host_id, _ = GameEngine.create_game(
        "Host",
        COUNTRIES[0].code,
        config=GameConfig(starting_points=0, session_cooldown_minutes=5),
        clock=clock,
    )
    pid, _ = engine.request_join("P1", COUNTRIES[1].code)
    engine.decide_join(host_id, pid, True)
    engine.start_game(host_id)
    repo.create_game(engine)
    game_id = engine.game_id

    clock.set_time(datetime(2026, 1, 1, 10, 4, 59, tzinfo=UTC))
    assert await scheduler.tick_due_games() == []

    clock.set_time(datetime(2026, 1, 1, 10, 5, 0, tzinfo=UTC))
    assert len(await scheduler.tick_due_games()) == 1
    assert await scheduler.tick_due_games() == []  # idempotent

    clock.set_time(datetime(2026, 1, 1, 10, 20, 0, tzinfo=UTC))
    assert len(await scheduler.tick_due_games()) == 3  # 10:10, 10:15, 10:20 caught up

    loaded = repo.load_game(game_id)
    assert loaded is not None
    assert loaded.session_number == 4
    assert loaded.project_view(host_id).self_state.ap == 4  # type: ignore[union-attr]
    assert loaded.config.session_cooldown_minutes == 5  # persisted


# ------------------------------------------------------------------------ API


@pytest.mark.asyncio
async def test_api_create_patch_and_start_with_board_and_cooldown(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            created = await client.post(
                "/api/games",
                json={
                    "host_name": "Host",
                    "host_country": "NO",
                    "board_size": 100,
                    "session_cooldown_minutes": 10,
                },
            )
            assert created.status_code == 201, created.text
            g = created.json()
            gid, tok = g["game_id"], g["host_token"]
            hdr = {"X-Player-Token": tok}

            cfg = (await client.get(f"/api/games/{gid}", headers=hdr)).json()["config"]
            assert cfg["board_size"] == 100
            assert cfg["session_cooldown_minutes"] == 10

            for body in (
                {"board_size": 101},
                {"board_size": 4},
                {"board_size": True},
                {"session_cooldown_minutes": 0},
                {"session_cooldown_minutes": 1441},
            ):
                bad = await client.patch(f"/api/games/{gid}/config", headers=hdr, json=body)
                assert bad.status_code in {400, 422}, (body, bad.text)

            # Omitted board_size is unchanged; explicit null means auto.
            ok = await client.patch(f"/api/games/{gid}/config", headers=hdr, json={"starting_points": 1})
            assert ok.json()["config"]["board_size"] == 100
            ok = await client.patch(f"/api/games/{gid}/config", headers=hdr, json={"board_size": None})
            assert ok.json()["config"]["board_size"] is None
            ok = await client.patch(
                f"/api/games/{gid}/config", headers=hdr, json={"board_size": 12, "session_cooldown_minutes": 1}
            )
            assert ok.status_code == 200, ok.text

            p2 = (
                await client.post(f"/api/games/{gid}/join", json={"player_name": "P2", "country_code": "SA"})
            ).json()
            await client.post(
                f"/api/games/{gid}/players/{p2['player_id']}/decision", headers=hdr, json={"approved": True}
            )
            started = await client.post(f"/api/games/{gid}/start", headers=hdr)
            assert started.status_code == 200, started.text
            assert started.json()["grid_size"] == 12

            # Locked after start.
            late = await client.patch(f"/api/games/{gid}/config", headers=hdr, json={"board_size": 20})
            assert late.status_code in {400, 409}


# ------------------------------------------------------- long-gap catch-up


@pytest.mark.asyncio
async def test_long_gap_is_caught_up_in_batches_without_growing_snapshot(tmp_path: Path) -> None:
    """A 1-minute game left for 5 hours: catch-up runs 50 sessions per poll,
    never skips or repeats one, and each player keeps only 50 private notices."""
    from worldpeace.engine import MAX_PRIVATE_NOTICES

    start = datetime(2026, 1, 1, 10, 0, 30, tzinfo=UTC)
    clock = SimulatedClock(start)
    repo = GameRepository(tmp_path / "gap.db", clock=clock)
    scheduler = SessionScheduler(repo, InMemoryEmailNotifier(), clock, max_catchup_per_poll=50)

    engine, host_id, _ = GameEngine.create_game(
        "Host", COUNTRIES[0].code, config=GameConfig(session_cooldown_minutes=1), clock=clock
    )
    pid, _ = engine.request_join("P1", COUNTRIES[1].code)
    engine.decide_join(host_id, pid, True)
    engine.start_game(host_id)
    repo.create_game(engine)
    game_id = engine.game_id

    clock.set_time(start + timedelta(hours=5))  # 300 missed sessions
    batches = []
    while True:
        applied = await scheduler.tick_due_games()
        if not applied:
            break
        batches.append(len(applied))
    assert batches == [50] * 6

    loaded = repo.load_game(game_id)
    assert loaded is not None
    assert loaded.session_number == 300
    view = loaded.project_view(host_id)
    assert view.self_state.ap == 300  # type: ignore[union-attr]
    assert len(view.private_notices) == MAX_PRIVATE_NOTICES
    assert "Session 300" in view.private_notices[-1].message
