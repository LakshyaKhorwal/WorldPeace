"""24-hour UTC session boundary scheduler and atomic tick/notification coordinator."""

from __future__ import annotations

import asyncio
import inspect
import logging
from contextlib import AbstractAsyncContextManager
from datetime import datetime, time, timedelta, timezone
from typing import Any, Awaitable, Callable, Protocol

from worldpeace.clock import Clock, ensure_utc
from worldpeace.engine import GameEngine
from worldpeace.models import GameSnapshot, GameStatus, RuleViolation, SessionTickResult
from worldpeace.notifier import EmailNotifier, build_session_email_message

logger = logging.getLogger(__name__)

LockProvider = Callable[[str], AbstractAsyncContextManager[Any]]
TickCallback = Callable[[GameSnapshot, SessionTickResult], Awaitable[None] | None]


DEFAULT_SESSION_PERIOD = timedelta(days=1)


def session_period(cooldown_minutes: int) -> timedelta:
    """Return the session interval for a host-configured cooldown in minutes."""
    return timedelta(minutes=cooldown_minutes)


def first_session_boundary(
    started_at: datetime,
    session_time_utc: time,
    period: timedelta = DEFAULT_SESSION_PERIOD,
) -> datetime:
    """Return the first boundary strictly after started_at.

    Boundaries lie on the grid ``session_time_utc + k * period`` (k any integer), so a
    1-day period yields the classic daily session and shorter cooldowns subdivide it.
    """
    if period <= timedelta(0):
        raise ValueError("period must be positive.")
    start_utc = ensure_utc(started_at)
    if session_time_utc.tzinfo is not None:
        ref_dt = datetime.combine(start_utc.date(), session_time_utc).astimezone(timezone.utc)
        target_wall = time(ref_dt.hour, ref_dt.minute, ref_dt.second)
    else:
        target_wall = time(
            session_time_utc.hour, session_time_utc.minute, session_time_utc.second
        )
    anchor = datetime.combine(start_utc.date(), target_wall, tzinfo=timezone.utc)
    steps = (start_utc - anchor) // period + 1
    return anchor + steps * period


def compute_due_boundaries(
    started_at: datetime,
    session_time_utc: time,
    now: datetime,
    applied_boundaries: set[str] | frozenset[str] = frozenset(),
    period: timedelta = DEFAULT_SESSION_PERIOD,
) -> list[datetime]:
    """Return chronological unapplied session boundaries with boundary <= now."""
    now_utc = ensure_utc(now)
    boundary = first_session_boundary(started_at, session_time_utc, period)
    due: list[datetime] = []
    while boundary <= now_utc:
        if boundary.isoformat() not in applied_boundaries:
            due.append(boundary)
        boundary += period
    return due


def next_session_boundary(
    started_at: datetime,
    session_time_utc: time,
    now: datetime,
    period: timedelta = DEFAULT_SESSION_PERIOD,
) -> datetime:
    """Return the next future session boundary strictly after now."""
    now_utc = ensure_utc(now)
    boundary = first_session_boundary(started_at, session_time_utc, period)
    if boundary <= now_utc:
        boundary += ((now_utc - boundary) // period + 1) * period
    return boundary


class SchedulerRepository(Protocol):
    """Persistence contract required by SessionScheduler."""

    def list_active_game_ids(self) -> list[str]: ...
    def load_snapshot(self, game_id: str) -> GameSnapshot | None: ...
    def list_session_tick_boundaries(self, game_id: str) -> set[str]: ...
    def has_session_tick(self, game_id: str, boundary_ts: datetime | str) -> bool: ...
    def commit_session_tick(
        self,
        state: GameEngine | GameSnapshot,
        boundary_ts: datetime | str,
        tick_result: SessionTickResult,
        *,
        expected_seq: int | None = None,
        is_manual: bool = False,
        audit_payload: dict[str, Any] | None = None,
    ) -> bool: ...


class SessionScheduler:
    """Deterministic 24-hour UTC session scheduler with per-game locking and email dispatch."""

    def __init__(
        self,
        repository: SchedulerRepository,
        notifier: EmailNotifier,
        clock: Clock,
        *,
        lock_provider: LockProvider | None = None,
        poll_interval_seconds: float = 1.0,
        on_tick_committed: TickCallback | None = None,
        max_catchup_per_poll: int = 50,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be > 0.")
        self._repository = repository
        self._notifier = notifier
        self._clock = clock
        self._lock_provider = lock_provider
        self._poll_interval_seconds = float(poll_interval_seconds)
        self._on_tick_committed = on_tick_committed
        # Missed sessions applied per game per poll. A long gap (e.g. a fast
        # cooldown after downtime) is caught up over several polls, so the
        # server keeps answering players instead of freezing at start-up.
        self._max_catchup_per_poll = max(1, int(max_catchup_per_poll))
        self._backlog = False  # True while some game still has missed sessions
        self._internal_locks: dict[str, asyncio.Lock] = {}
        self._stop_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

    def _lock_for(self, game_id: str) -> AbstractAsyncContextManager[Any]:
        if self._lock_provider is not None:
            return self._lock_provider(game_id)
        lock = self._internal_locks.get(game_id)
        if lock is None:
            lock = asyncio.Lock()
            self._internal_locks[game_id] = lock
        return lock

    async def _invoke_callback(
        self,
        snapshot: GameSnapshot,
        result: SessionTickResult,
    ) -> None:
        if self._on_tick_committed is None:
            return
        maybe_awaitable = self._on_tick_committed(snapshot, result)
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable

    async def _dispatch_notifications(
        self,
        result: SessionTickResult,
        boundary_ts: str,
    ) -> None:
        sent_at = self._clock.now()
        for acquisition in result.acquisitions:
            message = build_session_email_message(
                acquisition,
                game_id=result.game_id,
                session_number=result.session_number,
                boundary_ts=boundary_ts,
                sent_at=sent_at,
            )
            if message is None:
                continue
            try:
                await self._notifier.send(message)
            except Exception:
                logger.exception(
                    "Failed to send session notification email for game=%s player=%s session=%s",
                    result.game_id,
                    acquisition.player_id,
                    result.session_number,
                )

    async def tick_due_games(self) -> list[SessionTickResult]:
        """Check all active games and commit any due 24-hour UTC session boundaries."""
        game_ids = self._repository.list_active_game_ids()
        committed_results: list[SessionTickResult] = []
        self._backlog = False

        for game_id in game_ids:
            game_pending_notifications: list[tuple[SessionTickResult, str]] = []
            try:
                async with self._lock_for(game_id):
                    snapshot = self._repository.load_snapshot(game_id)
                    if (
                        snapshot is None
                        or snapshot.status != GameStatus.ACTIVE
                        or snapshot.started_at is None
                    ):
                        continue

                    applied = self._repository.list_session_tick_boundaries(game_id)
                    due = compute_due_boundaries(
                        snapshot.started_at,
                        snapshot.config.session_time_utc,
                        self._clock.now(),
                        applied,
                        session_period(snapshot.config.session_cooldown_minutes),
                    )
                    if not due:
                        continue
                    if len(due) > self._max_catchup_per_poll:
                        self._backlog = True
                        due = due[: self._max_catchup_per_poll]

                    engine = GameEngine.from_snapshot(snapshot, clock=self._clock)
                    for boundary_dt in due:
                        boundary_key = boundary_dt.isoformat()
                        if self._repository.has_session_tick(game_id, boundary_key):
                            continue

                        expected_seq = engine.state_seq
                        result = engine.advance_session_tick(boundary_dt)
                        if not result.tick_applied:
                            break

                        committed_snapshot = engine.export_snapshot()
                        committed = self._repository.commit_session_tick(
                            committed_snapshot,
                            boundary_key,
                            result,
                            expected_seq=expected_seq,
                            is_manual=False,
                        )
                        if committed:
                            committed_results.append(result)
                            game_pending_notifications.append((result, boundary_key))
                            await self._invoke_callback(committed_snapshot, result)
                        # Let web requests and WebSocket traffic run between ticks.
                        await asyncio.sleep(0)
            finally:
                for result, boundary_key in game_pending_notifications:
                    await self._dispatch_notifications(result, boundary_key)

        return committed_results

    async def trigger_session_now(self, game_id: str) -> SessionTickResult:
        """Deterministically trigger one immediate session tick for testing/admin control."""
        pending: tuple[SessionTickResult, str] | None = None

        try:
            async with self._lock_for(game_id):
                snapshot = self._repository.load_snapshot(game_id)
                if snapshot is None:
                    raise RuleViolation("GAME_NOT_FOUND", f"Unknown game {game_id!r}.")

                engine = GameEngine.from_snapshot(snapshot, clock=self._clock)
                expected_seq = engine.state_seq
                result = engine.advance_session_tick(self._clock.now())
                if result.tick_applied:
                    boundary_key = f"manual:session:{result.session_number}"
                    committed_snapshot = engine.export_snapshot()
                    committed = self._repository.commit_session_tick(
                        committed_snapshot,
                        boundary_key,
                        result,
                        expected_seq=expected_seq,
                        is_manual=True,
                    )
                    if committed:
                        pending = (result, boundary_key)
                        await self._invoke_callback(committed_snapshot, result)
        finally:
            if pending is not None:
                await self._dispatch_notifications(*pending)

        return result

    async def _poll_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await self.tick_due_games()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error during scheduled session tick poll.")

            try:
                # With a backlog, start the next batch at once (ticks still yield
                # to other requests); otherwise wait the normal poll interval.
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=0.05 if self._backlog else self._poll_interval_seconds,
                )
            except TimeoutError:
                continue

    async def start(self) -> None:
        """Start the background session polling loop (idempotent)."""
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._poll_loop(), name="worldpeace-session-scheduler")

    async def stop(self) -> None:
        """Stop the background session polling loop gracefully (idempotent)."""
        task = self._task
        stop_event = self._stop_event
        if task is None:
            return
        if stop_event is not None:
            stop_event.set()
        try:
            await asyncio.wait_for(task, timeout=5.0)
        except TimeoutError:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        except asyncio.CancelledError:
            pass
        finally:
            self._task = None
            self._stop_event = None
