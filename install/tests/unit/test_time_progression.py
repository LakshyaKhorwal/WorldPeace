"""Unit tests for 24-hour UTC session scheduling, catch-up, idempotency, and persistence-first flow."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import AsyncIterator

import pytest

from worldpeace import (
    COUNTRIES,
    ActionCommand,
    ActionType,
    EmailMessage,
    GameConfig,
    GameEngine,
    GameRepository,
    GameStatus,
    InMemoryEmailNotifier,
    PlayerStatus,
    RuleViolation,
    SessionScheduler,
    SimulatedClock,
    compute_due_boundaries,
    first_session_boundary,
    next_session_boundary,
)


def _create_started_game(
    repo: GameRepository,
    clock: SimulatedClock,
    *,
    num_players: int = 3,
    starting_points: int = 1,
    session_time_utc: time = time(22, 0),
    with_emails: bool = True,
) -> tuple[str, list[str]]:
    engine, host_id, _ = GameEngine.create_game(
        "Host",
        COUNTRIES[0].code,
        host_email="host@example.com" if with_emails else None,
        config=GameConfig(
            max_players=max(2, num_players),
            starting_points=starting_points,
            session_time_utc=session_time_utc,
        ),
        clock=clock,
    )
    ids = [host_id]
    for i in range(1, num_players):
        pid, _ = engine.request_join(
            f"P{i}",
            COUNTRIES[i].code,
            email=f"p{i}@example.com" if with_emails else None,
        )
        engine.decide_join(host_id, pid, True)
        ids.append(pid)

    spawns = {pid: (i * 2, 0) for i, pid in enumerate(ids)}
    engine.start_game(host_id, spawn_positions=spawns)
    repo.create_game(engine)
    return engine.game_id, ids


def test_utc_boundary_helpers_and_edge_cases() -> None:
    # Start before session_time_utc -> same day
    assert first_session_boundary(
        datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc), time(22, 0)
    ) == datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc)

    # Start after session_time_utc -> next day
    assert first_session_boundary(
        datetime(2026, 1, 1, 22, 0, 1, tzinfo=timezone.utc), time(22, 0)
    ) == datetime(2026, 1, 2, 22, 0, tzinfo=timezone.utc)

    # Start exactly at session_time_utc -> next day (prevents t=0 double-grant)
    assert first_session_boundary(
        datetime(2026, 1, 1, 22, 0, 0, tzinfo=timezone.utc), time(22, 0)
    ) == datetime(2026, 1, 2, 22, 0, tzinfo=timezone.utc)

    # Midnight wrap & year rollover
    assert first_session_boundary(
        datetime(2026, 12, 31, 23, 50, tzinfo=timezone.utc), time(0, 15)
    ) == datetime(2027, 1, 1, 0, 15, tzinfo=timezone.utc)

    # Leap-day wrap (2024 is leap year)
    assert first_session_boundary(
        datetime(2024, 2, 28, 23, 0, tzinfo=timezone.utc), time(22, 0)
    ) == datetime(2024, 2, 29, 22, 0, tzinfo=timezone.utc)

    # Non-UTC offset input (+02:00): 2026-01-01T21:30+02:00 == 19:30Z -> same day 22:00Z
    tz_plus_2 = timezone(timedelta(hours=2))
    assert first_session_boundary(
        datetime(2026, 1, 1, 21, 30, tzinfo=tz_plus_2), time(22, 0)
    ) == datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc)

    # compute_due_boundaries filters applied boundaries & next_session_boundary advances
    started = datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc)
    b1 = datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc)
    b2 = datetime(2026, 1, 2, 22, 0, tzinfo=timezone.utc)
    b3 = datetime(2026, 1, 3, 22, 0, tzinfo=timezone.utc)

    due = compute_due_boundaries(
        started,
        time(22, 0),
        datetime(2026, 1, 2, 22, 0, tzinfo=timezone.utc),
        applied_boundaries={b1.isoformat()},
    )
    assert due == [b2]
    assert (
        next_session_boundary(started, time(22, 0), datetime(2026, 1, 2, 22, 0, tzinfo=timezone.utc))
        == b3
    )

    # tz-aware session_time normalization (fixed offsets & cross-midnight wraps)
    assert first_session_boundary(
        datetime(2026, 1, 1, 19, 0, tzinfo=timezone.utc),
        time(22, 0, tzinfo=timezone(timedelta(hours=2))),
    ) == datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc)

    assert first_session_boundary(
        datetime(2026, 1, 1, 23, 30, tzinfo=timezone.utc),
        time(1, 0, tzinfo=timezone(timedelta(hours=2))),
    ) == datetime(2026, 1, 2, 23, 0, tzinfo=timezone.utc)

    assert first_session_boundary(
        datetime(2026, 1, 1, 21, 30, tzinfo=timezone.utc),
        time(23, 0, tzinfo=timezone(timedelta(hours=-3))),
    ) == datetime(2026, 1, 2, 2, 0, tzinfo=timezone.utc)


async def test_scheduled_tick_idempotency_across_polls_and_restarts(tmp_path: Path) -> None:
    db_path = tmp_path / "sched.db"
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    repo = GameRepository(db_path, clock=clock)
    notifier = InMemoryEmailNotifier()
    scheduler = SessionScheduler(repo, notifier, clock)

    game_id, (host_id, p1, p2) = _create_started_game(
        repo, clock, num_players=3, starting_points=2, session_time_utc=time(22, 0)
    )

    # 21:59:59Z -> not yet due
    clock.set_time(datetime(2026, 1, 1, 21, 59, 59, tzinfo=timezone.utc))
    assert await scheduler.tick_due_games() == []
    assert notifier.sent_messages == []
    assert repo.load_game(game_id).project_view(host_id).self_state.ap == 2  # type: ignore[union-attr]

    # 22:00:00Z -> tick 1 applied
    clock.set_time(datetime(2026, 1, 1, 22, 0, 0, tzinfo=timezone.utc))
    res1 = await scheduler.tick_due_games()
    assert len(res1) == 1
    assert res1[0].session_number == 1
    assert len(notifier.sent_messages) == 3
    for pid in (host_id, p1, p2):
        assert repo.load_game(game_id).project_view(pid).self_state.ap == 3  # type: ignore[union-attr]

    # Repeated polls do nothing
    assert await scheduler.tick_due_games() == []
    clock.set_time(datetime(2026, 1, 1, 22, 5, 0, tzinfo=timezone.utc))
    assert await scheduler.tick_due_games() == []
    assert len(notifier.sent_messages) == 3
    repo.close()

    # Simulated server restart on same SQLite file at 22:10:00Z
    clock.set_time(datetime(2026, 1, 1, 22, 10, 0, tzinfo=timezone.utc))
    repo2 = GameRepository(db_path, clock=clock)
    notifier2 = InMemoryEmailNotifier()
    scheduler2 = SessionScheduler(repo2, notifier2, clock)
    assert await scheduler2.tick_due_games() == []
    assert notifier2.sent_messages == []
    assert repo2.load_game(game_id).project_view(host_id).self_state.ap == 3  # type: ignore[union-attr]
    repo2.close()


async def test_multi_day_catch_up_and_finished_game_stops_ticking(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    repo = GameRepository(tmp_path / "catchup.db", clock=clock)
    notifier = InMemoryEmailNotifier()
    scheduler = SessionScheduler(repo, notifier, clock)

    game_id, (host_id, p1) = _create_started_game(
        repo, clock, num_players=2, starting_points=0, session_time_utc=time(22, 0)
    )

    # Advance 50 hours -> 2026-01-03 22:00Z -> 3 boundaries due (Jan 1, Jan 2, Jan 3 22:00Z)
    clock.advance(timedelta(hours=50))
    results = await scheduler.tick_due_games()
    assert [r.session_number for r in results] == [1, 2, 3]
    assert repo.load_game(game_id).project_view(host_id).self_state.ap == 3  # type: ignore[union-attr]
    assert repo.load_game(game_id).project_view(p1).self_state.ap == 3  # type: ignore[union-attr]
    assert len(notifier.sent_messages) == 6
    assert len({m.boundary_ts for m in notifier.sent_messages}) == 3

    # Finish game -> subsequent 24h boundary emits nothing
    eng = repo.load_game(game_id)
    assert eng is not None
    for _ in range(3):
        eng.apply_action(host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p1))
    assert eng.status == GameStatus.FINISHED
    repo.save_game(eng)
    notifier.clear()

    clock.advance(timedelta(hours=24))
    assert await scheduler.tick_due_games() == []
    assert notifier.sent_messages == []
    repo.close()


async def test_trigger_session_now_manual_ticks_and_non_collision(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    repo = GameRepository(tmp_path / "manual.db", clock=clock)
    notifier = InMemoryEmailNotifier()
    scheduler = SessionScheduler(repo, notifier, clock)

    game_id, (host_id, p1) = _create_started_game(
        repo, clock, num_players=2, starting_points=0, session_time_utc=time(22, 0)
    )

    # Repeated manual triggers at the exact same frozen clock instant
    r1 = await scheduler.trigger_session_now(game_id)
    r2 = await scheduler.trigger_session_now(game_id)
    r3 = await scheduler.trigger_session_now(game_id)
    assert [r1.session_number, r2.session_number, r3.session_number] == [1, 2, 3]
    assert repo.load_game(game_id).project_view(host_id).self_state.ap == 3  # type: ignore[union-attr]
    assert len(notifier.sent_messages) == 6

    # Scheduled 22:00Z boundary still applies normally without colliding with manual keys
    clock.set_time(datetime(2026, 1, 1, 22, 0, 0, tzinfo=timezone.utc))
    sched_results = await scheduler.tick_due_games()
    assert len(sched_results) == 1
    assert sched_results[0].session_number == 4
    assert repo.load_game(game_id).project_view(host_id).self_state.ap == 4  # type: ignore[union-attr]
    assert repo.has_session_tick(game_id, "manual:session:1")
    assert repo.has_session_tick(game_id, "manual:session:2")
    assert repo.has_session_tick(game_id, "manual:session:3")
    assert repo.has_session_tick(game_id, datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc))

    # Unknown game raises RuleViolation("GAME_NOT_FOUND")
    with pytest.raises(RuleViolation) as exc:
        await scheduler.trigger_session_now("does-not-exist")
    assert exc.value.code == "GAME_NOT_FOUND"

    # Lobby game returns tick_applied=False with 0 emails
    lobby_eng, _, _ = GameEngine.create_game(
        "LobbyHost", COUNTRIES[5].code, host_email="lh@example.com", clock=clock
    )
    repo.create_game(lobby_eng)
    notifier.clear()
    lobby_res = await scheduler.trigger_session_now(lobby_eng.game_id)
    assert lobby_res.tick_applied is False
    assert notifier.sent_messages == []

    # Finished game returns tick_applied=False with 0 emails
    eng = repo.load_game(game_id)
    assert eng is not None
    for _ in range(3):
        eng.apply_action(host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p1))
    repo.save_game(eng)
    finished_res = await scheduler.trigger_session_now(game_id)
    assert finished_res.tick_applied is False
    assert notifier.sent_messages == []
    repo.close()


async def test_zero_point_player_persistence_and_unblocking_across_reload(tmp_path: Path) -> None:
    db_path = tmp_path / "zero_ap.db"
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    repo = GameRepository(db_path, clock=clock)
    notifier = InMemoryEmailNotifier()

    game_id, (host_id, p1) = _create_started_game(
        repo, clock, num_players=2, starting_points=1, session_time_utc=time(22, 0)
    )
    eng = repo.load_game(game_id)
    assert eng is not None
    eng.apply_action(host_id, ActionCommand(action_type=ActionType.MOVE, target_x=0, target_y=1))
    assert eng.project_view(host_id).self_state.ap == 0  # type: ignore[union-attr]
    assert eng.get_player_status(host_id) == PlayerStatus.ALIVE
    repo.save_game(eng)
    repo.close()

    # Reload in fresh repository: 0 AP player stays ALIVE and blocked
    repo2 = GameRepository(db_path, clock=clock)
    reloaded = repo2.load_game(game_id)
    assert reloaded is not None
    assert reloaded.get_player_status(host_id) == PlayerStatus.ALIVE
    with pytest.raises(RuleViolation) as exc:
        reloaded.apply_action(
            host_id, ActionCommand(action_type=ActionType.MOVE, target_x=0, target_y=0)
        )
    assert exc.value.code == "INSUFFICIENT_AP"

    # Next 24h boundary grants +1 AP and unblocks player across reload
    clock.set_time(datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc))
    scheduler = SessionScheduler(repo2, notifier, clock)
    await scheduler.tick_due_games()
    repo2.close()

    repo3 = GameRepository(db_path, clock=clock)
    unblocked = repo3.load_game(game_id)
    assert unblocked is not None
    assert unblocked.project_view(host_id).self_state.ap == 1  # type: ignore[union-attr]
    unblocked.apply_action(
        host_id, ActionCommand(action_type=ActionType.MOVE, target_x=0, target_y=0)
    )
    assert (unblocked.project_view(host_id).self_state.x, unblocked.project_view(host_id).self_state.y) == (0, 0)  # type: ignore[union-attr]
    repo3.close()


async def test_jury_vote_bonus_and_reset_across_reloads(tmp_path: Path) -> None:
    db_path = tmp_path / "jury_reload.db"
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    repo = GameRepository(db_path, clock=clock)

    engine, host_id, _ = GameEngine.create_game(
        "Host",
        COUNTRIES[0].code,
        host_email="host@example.com",
        config=GameConfig(max_players=5, starting_points=12, session_time_utc=time(22, 0)),
        clock=clock,
    )
    ids = [host_id]
    for i in range(1, 5):
        pid, _ = engine.request_join(f"P{i}", COUNTRIES[i].code, email=f"p{i}@example.com")
        engine.decide_join(host_id, pid, True)
        ids.append(pid)
    _, target, j1, j2, j3 = ids
    engine.start_game(
        host_id,
        spawn_positions={host_id: (5, 5), target: (2, 2), j1: (5, 4), j2: (6, 5), j3: (4, 5)},
    )
    for juror in (j1, j2, j3):
        for _ in range(3):
            engine.apply_action(
                host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=juror)
            )
    for juror in (j1, j2, j3):
        engine.cast_jury_vote(juror, target)
    repo.create_game(engine)
    repo.close()

    # Fresh repo + scheduler executes 24h tick -> target receives +2 AP (+1 session, +1 jury)
    clock.set_time(datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc))
    repo2 = GameRepository(db_path, clock=clock)
    notifier = InMemoryEmailNotifier()
    scheduler = SessionScheduler(repo2, notifier, clock)
    res1 = await scheduler.tick_due_games()
    assert res1[0].jury_bonus_recipients == [target]
    assert repo2.load_game(engine.game_id).project_view(target).self_state.ap == 14  # type: ignore[union-attr]

    target_emails = [m for m in notifier.sent_messages if m.player_id == target]
    assert len(target_emails) == 1
    assert "+2 AP" in target_emails[0].body

    # Votes were reset -> next 24h boundary grants +1 AP only
    notifier.clear()
    clock.advance(timedelta(hours=24))
    res2 = await scheduler.tick_due_games()
    assert res2[0].jury_bonus_recipients == []
    assert repo2.load_game(engine.game_id).project_view(target).self_state.ap == 15  # type: ignore[union-attr]
    repo2.close()


async def test_persistence_before_notification_lock_release_and_start_stop(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    repo = GameRepository(tmp_path / "ordering.db", clock=clock)
    game_id, _ = _create_started_game(
        repo, clock, num_players=2, starting_points=0, session_time_utc=time(22, 0)
    )

    # 1. DB commit failure -> 0 notifications sent
    notifier = InMemoryEmailNotifier()

    class FailingRepo:
        def __init__(self, inner: GameRepository) -> None:
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def commit_session_tick(self, *args, **kwargs) -> bool:
            raise RuntimeError("disk full")

    clock.set_time(datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc))
    failing_scheduler = SessionScheduler(FailingRepo(repo), notifier, clock)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="disk full"):
        await failing_scheduler.tick_due_games()
    assert notifier.sent_messages == []

    # 2. Lock released BEFORE notifier.send(), and notifier failure for 1 player doesn't block 2nd
    lock_held: dict[str, bool] = {}

    @asynccontextmanager
    async def tracked_lock(gid: str) -> AsyncIterator[None]:
        lock_held[gid] = True
        try:
            yield
        finally:
            lock_held[gid] = False

    class FlakyNotifier:
        def __init__(self) -> None:
            self.calls = 0
            self.delivered: list[EmailMessage] = []
            self.lock_was_held_during_send: list[bool] = []

        async def send(self, message: EmailMessage) -> None:
            self.lock_was_held_during_send.append(lock_held.get(message.game_id, False))
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("SMTP temporary error")
            self.delivered.append(message)

    flaky = FlakyNotifier()
    scheduler = SessionScheduler(repo, flaky, clock, lock_provider=tracked_lock)
    res = await scheduler.tick_due_games()
    assert len(res) == 1
    assert flaky.calls == 2
    assert len(flaky.delivered) == 1
    assert flaky.lock_was_held_during_send == [False, False]

    # 3. Background start/stop polling loop
    notifier2 = InMemoryEmailNotifier()
    bg_scheduler = SessionScheduler(repo, notifier2, clock, poll_interval_seconds=0.02)
    await bg_scheduler.start()
    await bg_scheduler.start()  # idempotent start
    clock.advance(timedelta(hours=24))
    for _ in range(50):
        if len(notifier2.sent_messages) >= 2:
            break
        await asyncio.sleep(0.02)
    await bg_scheduler.stop()
    await bg_scheduler.stop()  # idempotent stop
    assert len(notifier2.sent_messages) == 2
    assert repo.load_game(game_id).session_number == 2  # type: ignore[union-attr]
    repo.close()


async def test_tick_due_games_flushes_per_game_when_later_game_fails(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    repo = GameRepository(tmp_path / "per_game_flush.db", clock=clock)
    g1, _ = _create_started_game(repo, clock, num_players=2, starting_points=0, session_time_utc=time(22, 0))
    clock.advance(timedelta(seconds=1))
    g2, _ = _create_started_game(repo, clock, num_players=2, starting_points=0, session_time_utc=time(22, 0))
    assert repo.list_active_game_ids() == [g1, g2]

    lock_held: dict[str, bool] = {}
    lock_state_during_send: list[tuple[str, bool]] = []

    @asynccontextmanager
    async def tracked_lock(gid: str) -> AsyncIterator[None]:
        lock_held[gid] = True
        try:
            yield
        finally:
            lock_held[gid] = False

    class RecordingNotifier:
        def __init__(self) -> None:
            self.sent_messages: list[EmailMessage] = []

        async def send(self, message: EmailMessage) -> None:
            lock_state_during_send.append((message.game_id, lock_held.get(message.game_id, False)))
            self.sent_messages.append(message)

    # 1. If game 2's on_tick_committed callback raises, game 1 AND committed game 2 still flush emails after lock release
    def fail_on_g2(snapshot, result) -> None:
        if snapshot.game_id == g2:
            raise RuntimeError("ws broadcast failed on g2")

    notifier = RecordingNotifier()
    scheduler = SessionScheduler(
        repo,
        notifier,
        clock,
        lock_provider=tracked_lock,
        on_tick_committed=fail_on_g2,
    )
    clock.set_time(datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc))
    with pytest.raises(RuntimeError, match="ws broadcast failed on g2"):
        await scheduler.tick_due_games()

    g1_emails = [m for m in notifier.sent_messages if m.game_id == g1]
    g2_emails = [m for m in notifier.sent_messages if m.game_id == g2]
    assert len(g1_emails) == 2
    assert len(g2_emails) == 2
    assert all(held is False for _, held in lock_state_during_send)

    # 2. If game 2's DB commit raises on the next boundary, game 1 still flushes while game 2 emits 0 emails
    class FailG2CommitRepo:
        def __init__(self, inner: GameRepository) -> None:
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def commit_session_tick(self, state, *args, **kwargs) -> bool:
            if state.game_id == g2:
                raise RuntimeError("commit failed on g2")
            return self._inner.commit_session_tick(state, *args, **kwargs)

    notifier2 = RecordingNotifier()
    scheduler2 = SessionScheduler(
        FailG2CommitRepo(repo),  # type: ignore[arg-type]
        notifier2,
        clock,
        lock_provider=tracked_lock,
    )
    clock.advance(timedelta(hours=24))
    with pytest.raises(RuntimeError, match="commit failed on g2"):
        await scheduler2.tick_due_games()

    assert [m.game_id for m in notifier2.sent_messages] == [g1, g1]

    # 3. trigger_session_now also flushes committed notifications after lock release when callback raises
    notifier3 = RecordingNotifier()
    lock_state_during_send.clear()
    scheduler3 = SessionScheduler(
        repo,
        notifier3,
        clock,
        lock_provider=tracked_lock,
        on_tick_committed=lambda snap, res: (_ for _ in ()).throw(RuntimeError("manual cb failed")),
    )
    with pytest.raises(RuntimeError, match="manual cb failed"):
        await scheduler3.trigger_session_now(g2)
    assert len(notifier3.sent_messages) == 2
    assert all(m.game_id == g2 for m in notifier3.sent_messages)
    assert all(held is False for _, held in lock_state_during_send)
    repo.close()
