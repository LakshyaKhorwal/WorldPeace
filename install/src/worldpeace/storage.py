"""SQLite WAL persistence repository for WorldPeace games, tokens, audits, and session ticks."""

from __future__ import annotations

import json
import random
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path
from typing import Any

from worldpeace.clock import Clock, SystemClock, ensure_utc
from worldpeace.engine import GameEngine
from worldpeace.models import (
    GameSnapshot,
    GameStatus,
    PlayerStatus,
    SessionTickResult,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS games (
    game_id              TEXT PRIMARY KEY,
    host_id              TEXT,
    status               TEXT NOT NULL CHECK (status IN ('lobby', 'active', 'finished')),
    state_seq            INTEGER NOT NULL DEFAULT 0 CHECK (state_seq >= 0),
    grid_size            INTEGER,
    session_number       INTEGER NOT NULL DEFAULT 0 CHECK (session_number >= 0),
    session_time_utc     TEXT NOT NULL,
    winner_id            TEXT,
    created_at           TEXT NOT NULL,
    started_at           TEXT,
    last_session_tick_at TEXT,
    updated_at           TEXT NOT NULL,
    snapshot_json        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_games_status ON games (status);

CREATE TABLE IF NOT EXISTS player_tokens (
    token       TEXT PRIMARY KEY,
    game_id     TEXT NOT NULL REFERENCES games(game_id) ON DELETE CASCADE,
    player_id   TEXT NOT NULL,
    is_host     INTEGER NOT NULL CHECK (is_host IN (0, 1)),
    status      TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'alive', 'eliminated')),
    created_at  TEXT NOT NULL,
    UNIQUE (game_id, player_id)
);

CREATE INDEX IF NOT EXISTS idx_player_tokens_game_id ON player_tokens (game_id);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id       TEXT NOT NULL REFERENCES games(game_id) ON DELETE CASCADE,
    state_seq     INTEGER NOT NULL,
    event_type    TEXT NOT NULL,
    actor_id      TEXT,
    payload_json  TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_events_game_seq ON audit_events (game_id, state_seq, event_id);

CREATE TABLE IF NOT EXISTS session_ticks (
    tick_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id               TEXT NOT NULL REFERENCES games(game_id) ON DELETE CASCADE,
    boundary_ts           TEXT NOT NULL,
    session_number        INTEGER NOT NULL CHECK (session_number >= 1),
    state_seq             INTEGER NOT NULL,
    acquisitions_count    INTEGER NOT NULL DEFAULT 0,
    jury_bonus_count      INTEGER NOT NULL DEFAULT 0,
    summary_line          TEXT NOT NULL,
    applied_at            TEXT NOT NULL,
    is_manual             INTEGER NOT NULL DEFAULT 0 CHECK (is_manual IN (0, 1)),
    UNIQUE (game_id, boundary_ts)
);

CREATE INDEX IF NOT EXISTS idx_session_ticks_game_id ON session_ticks (game_id, boundary_ts);
"""


class RepositoryError(RuntimeError):
    """Base error for persistence repository failures."""


class DuplicateGameError(RepositoryError):
    """Raised when attempting to create a game with an existing game_id."""


class GameNotFoundError(RepositoryError):
    """Raised when a target game_id does not exist in persistence."""


class ConcurrencyConflictError(RepositoryError):
    """Raised when an optimistic state_seq check fails on write."""

    def __init__(self, game_id: str, expected_seq: int | None, actual_seq: int) -> None:
        self.game_id = game_id
        self.expected_seq = expected_seq
        self.actual_seq = actual_seq
        super().__init__(
            f"Concurrency conflict for game {game_id!r}: expected seq={expected_seq}, actual seq={actual_seq}."
        )


@dataclass(frozen=True)
class TokenLookupResult:
    """Resolved player/host token metadata."""

    token: str
    game_id: str
    player_id: str
    is_host: bool
    status: PlayerStatus


@dataclass(frozen=True)
class GameSummary:
    """Indexed game metadata returned by list queries."""

    game_id: str
    host_id: str | None
    status: GameStatus
    state_seq: int
    grid_size: int | None
    session_number: int
    session_time_utc: time
    winner_id: str | None
    created_at: datetime
    started_at: datetime | None
    last_session_tick_at: datetime | None
    updated_at: datetime


@dataclass(frozen=True)
class AuditEventInput:
    """Audit event payload attached to create/save mutations."""

    event_type: str
    actor_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None


@dataclass(frozen=True)
class AuditEventRecord:
    """Persisted audit log row."""

    event_id: int
    game_id: str
    state_seq: int
    event_type: str
    actor_id: str | None
    payload: dict[str, Any]
    created_at: datetime


@dataclass(frozen=True)
class SessionTickRecord:
    """Persisted session tick history row."""

    tick_id: int
    game_id: str
    boundary_ts: datetime | str
    session_number: int
    state_seq: int
    acquisitions_count: int
    jury_bonus_count: int
    summary_line: str
    applied_at: datetime
    is_manual: bool = False


def _parse_utc_iso(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return ensure_utc(value)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Timestamp string must be non-empty.")
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        return ensure_utc(datetime.fromisoformat(raw))
    raise TypeError(f"Expected datetime or ISO-8601 string, got {type(value).__name__}.")


def _canonical_utc_iso(value: datetime | str) -> str:
    return _parse_utc_iso(value).isoformat()


_DISALLOWED_LINE_SEPS = frozenset(("\x85", "\u2028", "\u2029"))


def _has_control_or_line_sep(text: str) -> bool:
    return any(ord(ch) < 32 or ch == "\x7f" or ch in _DISALLOWED_LINE_SEPS for ch in text)


def _canonical_boundary_key(boundary_ts: datetime | str) -> str:
    """Canonicalize scheduled timestamps to UTC ISO-8601, preserving validated manual:* keys."""
    if isinstance(boundary_ts, datetime):
        return ensure_utc(boundary_ts).isoformat()
    if isinstance(boundary_ts, str):
        if _has_control_or_line_sep(boundary_ts):
            raise ValueError(
                "boundary_ts must be single-line (no control or line-separator characters)."
            )
        cleaned = boundary_ts.strip()
        if not cleaned:
            raise ValueError("boundary_ts must be non-empty.")
        if cleaned.startswith("manual:"):
            return cleaned
        return _canonical_utc_iso(cleaned)
    raise TypeError(f"Expected datetime or str for boundary_ts, got {type(boundary_ts).__name__}.")


def _deserialize_boundary(raw_key: str) -> datetime | str:
    if raw_key.startswith("manual:"):
        return raw_key
    return _parse_utc_iso(raw_key)


def _to_snapshot(state: GameEngine | GameSnapshot) -> GameSnapshot:
    if isinstance(state, GameEngine):
        return state.export_snapshot()
    return state


class GameRepository:
    """Thread-safe SQLite WAL repository for authoritative WorldPeace game state."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        clock: Clock | None = None,
        busy_timeout_ms: int = 5000,
    ) -> None:
        if busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms must be >= 0.")
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._busy_timeout_ms = int(busy_timeout_ms)
        self._lock = threading.RLock()

        raw_path = str(db_path)
        self._is_memory = raw_path == ":memory:"
        self._db_path = Path(raw_path)
        if not self._is_memory:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)

        connect_target = ":memory:" if self._is_memory else str(self._db_path)
        self._conn = sqlite3.connect(
            connect_target,
            timeout=self._busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._closed = False

        with self._lock:
            self._configure_pragmas()
            self._conn.executescript(_SCHEMA_SQL)

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _configure_pragmas(self) -> None:
        self._conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms};")
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")

    def get_pragmas(self) -> dict[str, Any]:
        with self._lock:
            journal_mode = str(self._conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            foreign_keys = int(self._conn.execute("PRAGMA foreign_keys;").fetchone()[0])
            synchronous = int(self._conn.execute("PRAGMA synchronous;").fetchone()[0])
            busy_timeout = int(self._conn.execute("PRAGMA busy_timeout;").fetchone()[0])
        return {
            "journal_mode": journal_mode,
            "foreign_keys": foreign_keys,
            "synchronous": synchronous,
            "busy_timeout": busy_timeout,
        }

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> GameRepository:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _sync_player_tokens(self, snapshot: GameSnapshot) -> None:
        self._conn.execute("DELETE FROM player_tokens WHERE game_id = ?;", (snapshot.game_id,))
        for player in snapshot.players:
            self._conn.execute(
                """
                INSERT INTO player_tokens (token, game_id, player_id, is_host, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    player.token,
                    snapshot.game_id,
                    player.player_id,
                    1 if player.is_host else 0,
                    player.status.value,
                    _canonical_utc_iso(player.requested_at),
                ),
            )

    def _insert_audit_event_row(
        self,
        game_id: str,
        state_seq: int,
        event_type: str,
        actor_id: str | None,
        payload: dict[str, Any],
        created_at: datetime | None,
    ) -> AuditEventRecord:
        ts_dt = ensure_utc(created_at) if created_at is not None else self._clock.now()
        ts_iso = ts_dt.isoformat()
        payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        cursor = self._conn.execute(
            """
            INSERT INTO audit_events (game_id, state_seq, event_type, actor_id, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (game_id, state_seq, event_type, actor_id, payload_json, ts_iso),
        )
        assert cursor.lastrowid is not None
        return AuditEventRecord(
            event_id=int(cursor.lastrowid),
            game_id=game_id,
            state_seq=state_seq,
            event_type=event_type,
            actor_id=actor_id,
            payload=dict(payload),
            created_at=ts_dt,
        )

    def _update_game_row(self, snapshot: GameSnapshot, updated_at_iso: str) -> None:
        self._conn.execute(
            """
            UPDATE games
            SET host_id = ?,
                status = ?,
                state_seq = ?,
                grid_size = ?,
                session_number = ?,
                session_time_utc = ?,
                winner_id = ?,
                created_at = ?,
                started_at = ?,
                last_session_tick_at = ?,
                updated_at = ?,
                snapshot_json = ?
            WHERE game_id = ?;
            """,
            (
                snapshot.host_id,
                snapshot.status.value,
                snapshot.state_seq,
                snapshot.grid_size,
                snapshot.session_number,
                snapshot.config.session_time_utc.isoformat(),
                snapshot.winner_id,
                _canonical_utc_iso(snapshot.created_at),
                _canonical_utc_iso(snapshot.started_at) if snapshot.started_at is not None else None,
                (
                    _canonical_utc_iso(snapshot.last_session_tick_at)
                    if snapshot.last_session_tick_at is not None
                    else None
                ),
                updated_at_iso,
                snapshot.model_dump_json(),
                snapshot.game_id,
            ),
        )

    def create_game(
        self,
        state: GameEngine | GameSnapshot,
        *,
        audit_event: AuditEventInput | None = None,
    ) -> GameSnapshot:
        snapshot = _to_snapshot(state)
        now_iso = self._clock.now().isoformat()

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    "SELECT 1 FROM games WHERE game_id = ? LIMIT 1;",
                    (snapshot.game_id,),
                ).fetchone()
                if existing is not None:
                    raise DuplicateGameError(f"Game {snapshot.game_id!r} already exists.")

                self._conn.execute(
                    """
                    INSERT INTO games (
                        game_id, host_id, status, state_seq, grid_size, session_number,
                        session_time_utc, winner_id, created_at, started_at,
                        last_session_tick_at, updated_at, snapshot_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        snapshot.game_id,
                        snapshot.host_id,
                        snapshot.status.value,
                        snapshot.state_seq,
                        snapshot.grid_size,
                        snapshot.session_number,
                        snapshot.config.session_time_utc.isoformat(),
                        snapshot.winner_id,
                        _canonical_utc_iso(snapshot.created_at),
                        (
                            _canonical_utc_iso(snapshot.started_at)
                            if snapshot.started_at is not None
                            else None
                        ),
                        (
                            _canonical_utc_iso(snapshot.last_session_tick_at)
                            if snapshot.last_session_tick_at is not None
                            else None
                        ),
                        now_iso,
                        snapshot.model_dump_json(),
                    ),
                )
                self._sync_player_tokens(snapshot)
                if audit_event is not None:
                    self._insert_audit_event_row(
                        snapshot.game_id,
                        snapshot.state_seq,
                        audit_event.event_type,
                        audit_event.actor_id,
                        audit_event.payload,
                        audit_event.created_at,
                    )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
        return snapshot

    def save_game(
        self,
        state: GameEngine | GameSnapshot,
        *,
        expected_seq: int | None = None,
        audit_event: AuditEventInput | None = None,
    ) -> GameSnapshot:
        snapshot = _to_snapshot(state)
        now_iso = self._clock.now().isoformat()

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT state_seq FROM games WHERE game_id = ?;",
                    (snapshot.game_id,),
                ).fetchone()
                if row is None:
                    raise GameNotFoundError(f"Game {snapshot.game_id!r} does not exist.")

                current_seq = int(row["state_seq"])
                if expected_seq is not None and current_seq != expected_seq:
                    raise ConcurrencyConflictError(snapshot.game_id, expected_seq, current_seq)
                if snapshot.state_seq < current_seq:
                    raise ConcurrencyConflictError(snapshot.game_id, expected_seq, current_seq)

                self._update_game_row(snapshot, now_iso)
                self._sync_player_tokens(snapshot)
                if audit_event is not None:
                    self._insert_audit_event_row(
                        snapshot.game_id,
                        snapshot.state_seq,
                        audit_event.event_type,
                        audit_event.actor_id,
                        audit_event.payload,
                        audit_event.created_at,
                    )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
        return snapshot

    def load_snapshot(self, game_id: str) -> GameSnapshot | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT snapshot_json FROM games WHERE game_id = ?;",
                (game_id,),
            ).fetchone()
        if row is None:
            return None
        return GameSnapshot.model_validate_json(row["snapshot_json"])

    def load_game(
        self,
        game_id: str,
        *,
        clock: Clock | None = None,
        rng: random.Random | None = None,
    ) -> GameEngine | None:
        snapshot = self.load_snapshot(game_id)
        if snapshot is None:
            return None
        return GameEngine.from_snapshot(
            snapshot,
            clock=clock if clock is not None else self._clock,
            rng=rng,
        )

    def delete_game(self, game_id: str) -> bool:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cursor = self._conn.execute(
                    "DELETE FROM games WHERE game_id = ?;",
                    (game_id,),
                )
                self._conn.execute("COMMIT;")
                return cursor.rowcount > 0
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def list_games(self, *, status: GameStatus | None = None) -> list[GameSummary]:
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    """
                    SELECT game_id, host_id, status, state_seq, grid_size, session_number,
                           session_time_utc, winner_id, created_at, started_at,
                           last_session_tick_at, updated_at
                    FROM games
                    WHERE status = ?
                    ORDER BY created_at ASC, game_id ASC;
                    """,
                    (status.value,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT game_id, host_id, status, state_seq, grid_size, session_number,
                           session_time_utc, winner_id, created_at, started_at,
                           last_session_tick_at, updated_at
                    FROM games
                    ORDER BY created_at ASC, game_id ASC;
                    """
                ).fetchall()

        return [
            GameSummary(
                game_id=str(row["game_id"]),
                host_id=str(row["host_id"]) if row["host_id"] is not None else None,
                status=GameStatus(str(row["status"])),
                state_seq=int(row["state_seq"]),
                grid_size=int(row["grid_size"]) if row["grid_size"] is not None else None,
                session_number=int(row["session_number"]),
                session_time_utc=time.fromisoformat(str(row["session_time_utc"])),
                winner_id=str(row["winner_id"]) if row["winner_id"] is not None else None,
                created_at=_parse_utc_iso(str(row["created_at"])),
                started_at=(
                    _parse_utc_iso(str(row["started_at"]))
                    if row["started_at"] is not None
                    else None
                ),
                last_session_tick_at=(
                    _parse_utc_iso(str(row["last_session_tick_at"]))
                    if row["last_session_tick_at"] is not None
                    else None
                ),
                updated_at=_parse_utc_iso(str(row["updated_at"])),
            )
            for row in rows
        ]

    def list_active_games(self) -> list[GameSummary]:
        return self.list_games(status=GameStatus.ACTIVE)

    def list_active_game_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT game_id
                FROM games
                WHERE status = ?
                ORDER BY created_at ASC, game_id ASC;
                """,
                (GameStatus.ACTIVE.value,),
            ).fetchall()
        return [str(row["game_id"]) for row in rows]

    def resolve_token(self, token: str) -> TokenLookupResult | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT token, game_id, player_id, is_host, status
                FROM player_tokens
                WHERE token = ?;
                """,
                (token,),
            ).fetchone()
        if row is None:
            return None
        return TokenLookupResult(
            token=str(row["token"]),
            game_id=str(row["game_id"]),
            player_id=str(row["player_id"]),
            is_host=bool(row["is_host"]),
            status=PlayerStatus(str(row["status"])),
        )

    def resolve_host_token(self, token: str) -> TokenLookupResult | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT token, game_id, player_id, is_host, status
                FROM player_tokens
                WHERE token = ? AND is_host = 1;
                """,
                (token,),
            ).fetchone()
        if row is None:
            return None
        return TokenLookupResult(
            token=str(row["token"]),
            game_id=str(row["game_id"]),
            player_id=str(row["player_id"]),
            is_host=True,
            status=PlayerStatus(str(row["status"])),
        )

    def list_tokens_for_game(self, game_id: str) -> list[TokenLookupResult]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT token, game_id, player_id, is_host, status
                FROM player_tokens
                WHERE game_id = ?
                ORDER BY created_at ASC, player_id ASC;
                """,
                (game_id,),
            ).fetchall()
        return [
            TokenLookupResult(
                token=str(row["token"]),
                game_id=str(row["game_id"]),
                player_id=str(row["player_id"]),
                is_host=bool(row["is_host"]),
                status=PlayerStatus(str(row["status"])),
            )
            for row in rows
        ]

    def append_audit_event(
        self,
        game_id: str,
        state_seq: int,
        event_type: str,
        *,
        actor_id: str | None = None,
        payload: dict[str, Any] | None = None,
        created_at: datetime | None = None,
    ) -> AuditEventRecord:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                record = self._insert_audit_event_row(
                    game_id,
                    state_seq,
                    event_type,
                    actor_id,
                    payload if payload is not None else {},
                    created_at,
                )
                self._conn.execute("COMMIT;")
                return record
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def list_audit_events(
        self,
        game_id: str,
        *,
        since_seq: int | None = None,
        limit: int | None = None,
    ) -> list[AuditEventRecord]:
        sql = """
            SELECT event_id, game_id, state_seq, event_type, actor_id, payload_json, created_at
            FROM audit_events
            WHERE game_id = ?
        """
        params: list[Any] = [game_id]
        if since_seq is not None:
            sql += " AND state_seq >= ?"
            params.append(since_seq)
        sql += " ORDER BY state_seq ASC, event_id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        sql += ";"

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        return [
            AuditEventRecord(
                event_id=int(row["event_id"]),
                game_id=str(row["game_id"]),
                state_seq=int(row["state_seq"]),
                event_type=str(row["event_type"]),
                actor_id=str(row["actor_id"]) if row["actor_id"] is not None else None,
                payload=json.loads(str(row["payload_json"])),
                created_at=_parse_utc_iso(str(row["created_at"])),
            )
            for row in rows
        ]

    def has_session_tick(self, game_id: str, boundary_ts: datetime | str) -> bool:
        boundary_key = _canonical_boundary_key(boundary_ts)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1
                FROM session_ticks
                WHERE game_id = ? AND boundary_ts = ?
                LIMIT 1;
                """,
                (game_id, boundary_key),
            ).fetchone()
        return row is not None

    def list_session_tick_boundaries(self, game_id: str) -> set[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT boundary_ts FROM session_ticks WHERE game_id = ?;",
                (game_id,),
            ).fetchall()
        return {str(row["boundary_ts"]) for row in rows}

    def list_session_ticks(self, game_id: str) -> list[SessionTickRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT tick_id, game_id, boundary_ts, session_number, state_seq,
                       acquisitions_count, jury_bonus_count, summary_line, applied_at, is_manual
                FROM session_ticks
                WHERE game_id = ?
                ORDER BY tick_id ASC;
                """,
                (game_id,),
            ).fetchall()
        return [
            SessionTickRecord(
                tick_id=int(row["tick_id"]),
                game_id=str(row["game_id"]),
                boundary_ts=_deserialize_boundary(str(row["boundary_ts"])),
                session_number=int(row["session_number"]),
                state_seq=int(row["state_seq"]),
                acquisitions_count=int(row["acquisitions_count"]),
                jury_bonus_count=int(row["jury_bonus_count"]),
                summary_line=str(row["summary_line"]),
                applied_at=_parse_utc_iso(str(row["applied_at"])),
                is_manual=bool(row["is_manual"]),
            )
            for row in rows
        ]

    def commit_session_tick(
        self,
        state: GameEngine | GameSnapshot,
        boundary_ts: datetime | str,
        tick_result: SessionTickResult,
        *,
        expected_seq: int | None = None,
        is_manual: bool = False,
        audit_payload: dict[str, Any] | None = None,
    ) -> bool:
        if not tick_result.tick_applied:
            return False

        snapshot = _to_snapshot(state)
        boundary_key = _canonical_boundary_key(boundary_ts)
        now_iso = self._clock.now().isoformat()

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                game_row = self._conn.execute(
                    "SELECT state_seq FROM games WHERE game_id = ?;",
                    (snapshot.game_id,),
                ).fetchone()
                if game_row is None:
                    raise GameNotFoundError(f"Game {snapshot.game_id!r} does not exist.")

                existing_tick = self._conn.execute(
                    """
                    SELECT 1
                    FROM session_ticks
                    WHERE game_id = ? AND boundary_ts = ?
                    LIMIT 1;
                    """,
                    (snapshot.game_id, boundary_key),
                ).fetchone()
                if existing_tick is not None:
                    self._conn.execute("ROLLBACK;")
                    return False

                current_seq = int(game_row["state_seq"])
                if expected_seq is not None and current_seq != expected_seq:
                    raise ConcurrencyConflictError(snapshot.game_id, expected_seq, current_seq)
                if snapshot.state_seq < current_seq:
                    raise ConcurrencyConflictError(snapshot.game_id, expected_seq, current_seq)

                self._conn.execute(
                    """
                    INSERT INTO session_ticks (
                        game_id, boundary_ts, session_number, state_seq,
                        acquisitions_count, jury_bonus_count, summary_line, applied_at, is_manual
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        snapshot.game_id,
                        boundary_key,
                        tick_result.session_number,
                        snapshot.state_seq,
                        len(tick_result.acquisitions),
                        len(tick_result.jury_bonus_recipients),
                        tick_result.summary_line,
                        now_iso,
                        1 if is_manual else 0,
                    ),
                )
                self._update_game_row(snapshot, now_iso)
                self._sync_player_tokens(snapshot)

                payload: dict[str, Any] = {
                    "boundary_ts": boundary_key,
                    "session_number": tick_result.session_number,
                    "is_manual": bool(is_manual),
                    "acquisitions_count": len(tick_result.acquisitions),
                    "jury_bonus_recipients": list(tick_result.jury_bonus_recipients),
                    "summary_line": tick_result.summary_line,
                }
                if audit_payload:
                    payload.update(audit_payload)

                self._insert_audit_event_row(
                    snapshot.game_id,
                    snapshot.state_seq,
                    "session_tick",
                    None,
                    payload,
                    tick_result.tick_time,
                )
                self._conn.execute("COMMIT;")
                return True
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def save_session_tick(
        self,
        state: GameEngine | GameSnapshot,
        boundary_ts: datetime | str,
        tick_result: SessionTickResult,
        *,
        expected_seq: int | None = None,
        is_manual: bool = False,
        audit_payload: dict[str, Any] | None = None,
    ) -> bool:
        return self.commit_session_tick(
            state,
            boundary_ts,
            tick_result,
            expected_seq=expected_seq,
            is_manual=is_manual,
            audit_payload=audit_payload,
        )
