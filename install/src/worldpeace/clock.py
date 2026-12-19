"""Injectable UTC clock abstractions for deterministic simulation and real-time play."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Protocol, runtime_checkable


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@runtime_checkable
class Clock(Protocol):
    """Clock protocol returning timezone-aware UTC datetimes."""

    def now(self) -> datetime:
        """Return the current UTC datetime."""
        ...


class SystemClock:
    """Real wall-clock UTC time source."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class SimulatedClock:
    """Deterministic controllable UTC clock for unit, integration, and E2E tests."""

    def __init__(self, initial: datetime | None = None) -> None:
        self._current: datetime = (
            ensure_utc(initial) if initial is not None else datetime.now(timezone.utc)
        )

    def now(self) -> datetime:
        return self._current

    def advance(self, delta: timedelta) -> datetime:
        if delta < timedelta(0):
            raise ValueError("Cannot advance SimulatedClock backwards by a negative delta.")
        self._current = self._current + delta
        return self._current

    def set_time(self, dt: datetime) -> datetime:
        self._current = ensure_utc(dt)
        return self._current
