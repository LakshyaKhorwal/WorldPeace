"""Domain models, Fog-of-War DTOs, snapshots, and RuleViolation exception."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# Host-chosen board dimension limits (n for an n x n board).
MIN_BOARD_SIZE: int = 5
MAX_BOARD_SIZE: int = 100

# Session cooldown limits: floor 1 minute, cap 1 day (the classic daily session).
MIN_SESSION_COOLDOWN_MINUTES: int = 1
MAX_SESSION_COOLDOWN_MINUTES: int = 24 * 60


class ActionType(str, Enum):
    """Supported player actions in an active WorldPeace game."""

    MOVE = "move"
    ATTACK = "attack"
    GIVE_AP = "give_ap"
    EXTEND_RANGE = "extend_range"


class GameStatus(str, Enum):
    """Lifecycle states of a WorldPeace game instance."""

    LOBBY = "lobby"
    ACTIVE = "active"
    FINISHED = "finished"


class PlayerStatus(str, Enum):
    """Player membership and survival states."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    ALIVE = "alive"
    ELIMINATED = "eliminated"


class RuleViolation(Exception):
    """Raised whenever a host or gameplay command violates canonical game rules."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _normalize_utc_time(value: Any) -> time:
    """Parse HH:MM[:SS[Z|+HH:MM]] or time into a naive UTC wall-clock time."""
    if isinstance(value, datetime):
        dt = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
        return time(dt.hour, dt.minute, dt.second)
    if isinstance(value, time):
        if value.tzinfo is not None:
            dt = datetime.combine(date(2000, 1, 1), value).astimezone(timezone.utc)
            return time(dt.hour, dt.minute, dt.second)
        return time(value.hour, value.minute, value.second)
    if isinstance(value, str):
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        parsed = time.fromisoformat(raw)
        if parsed.tzinfo is not None:
            dt = datetime.combine(date(2000, 1, 1), parsed).astimezone(timezone.utc)
            return time(dt.hour, dt.minute, dt.second)
        return time(parsed.hour, parsed.minute, parsed.second)
    raise ValueError(f"Invalid session_time_utc value: {value!r}")


class GameConfig(BaseModel):
    """Host-configurable game parameters (strictly scoped to R1 controls)."""

    max_players: int = Field(default=14, ge=2)
    session_time_utc: time = Field(default=time(22, 0))
    starting_points: int = Field(default=0, ge=0)
    # n for the n x n board; None = auto-scale from player count (rules.compute_grid_size).
    board_size: int | None = Field(default=None, ge=MIN_BOARD_SIZE, le=MAX_BOARD_SIZE)
    # Interval between sessions, anchored on session_time_utc. 1440 = one session per day.
    session_cooldown_minutes: int = Field(
        default=MAX_SESSION_COOLDOWN_MINUTES,
        ge=MIN_SESSION_COOLDOWN_MINUTES,
        le=MAX_SESSION_COOLDOWN_MINUTES,
    )

    @field_validator("session_time_utc", mode="before")
    @classmethod
    def _validate_session_time(cls, value: Any) -> time:
        return _normalize_utc_time(value)


class ActionCommand(BaseModel):
    """Client/player action request validated authoritatively on the host."""

    action_type: ActionType
    target_x: int | None = None
    target_y: int | None = None
    target_player_id: str | None = None


class PublicPlayerView(BaseModel):
    """Fog-of-War safe public player representation (never leaks ap, hearts, or range)."""

    player_id: str
    name: str
    country_code: str
    country_name: str
    flag: str
    status: PlayerStatus
    is_host: bool
    x: int | None = None
    y: int | None = None
    killed_by_id: str | None = None
    killed_by_name: str | None = None


class SelfPlayerState(BaseModel):
    """Private state visible exclusively to the authenticated viewer."""

    player_id: str
    name: str
    country_code: str
    status: PlayerStatus
    is_host: bool
    x: int | None = None
    y: int | None = None
    hearts: int
    ap: int
    range: int
    killed_by_id: str | None = None
    killed_by_name: str | None = None
    jury_vote_target_id: str | None = None


class PrivateNotice(BaseModel):
    """Private per-player notification (non-lethal damage omits attacker identity)."""

    notice_id: str
    seq: int
    kind: Literal["damage_received", "ap_received", "eliminated", "session_ap", "jury_bonus"]
    message: str
    created_at: datetime
    from_player_id: str | None = None


class EliminationRecord(BaseModel):
    """Public elimination log entry disclosing only the final-blow killer."""

    victim_id: str
    victim_name: str
    victim_country_code: str
    killer_id: str
    killer_name: str
    killer_country_code: str
    eliminated_at: datetime
    seq: int


class PendingRegistrationView(BaseModel):
    """Pending join request visible only to the game host."""

    player_id: str
    name: str
    country_code: str
    country_name: str
    flag: str
    requested_at: datetime


class PlayerGameView(BaseModel):
    """Personalized Fog-of-War game state projection returned to a viewer."""

    game_id: str
    status: GameStatus
    state_seq: int
    grid_size: int | None = None
    config: GameConfig
    players: list[PublicPlayerView]
    pending_requests_count: int = 0
    pending_requests: list[PendingRegistrationView] = Field(default_factory=list)
    eliminations: list[EliminationRecord] = Field(default_factory=list)
    winner_id: str | None = None
    self_state: SelfPlayerState | None = None
    private_notices: list[PrivateNotice] = Field(default_factory=list)
    jury_member_count: int = 0
    session_number: int = 0


class ActionOutcome(BaseModel):
    """Result of an executed action, including a Fog-of-War safe public_event."""

    state_seq: int
    action_type: ActionType
    actor_id: str
    target_player_id: str | None = None
    target_x: int | None = None
    target_y: int | None = None
    eliminated_player_id: str | None = None
    winner_id: str | None = None
    public_event: dict[str, Any]


class SessionAcquisition(BaseModel):
    """Per-player point acquisition emitted when a 24h session tick completes."""

    player_id: str
    player_name: str
    email: str | None = None
    country_code: str
    session_ap_gained: int
    jury_bonus_gained: int
    total_ap_after: int
    summary_line: str


class SessionTickResult(BaseModel):
    """Outcome of a 24-hour session tick + Jury vote resolution."""

    game_id: str
    state_seq: int
    tick_time: datetime
    session_number: int
    tick_applied: bool = True
    acquisitions: list[SessionAcquisition] = Field(default_factory=list)
    jury_bonus_recipients: list[str] = Field(default_factory=list)
    summary_line: str


class PlayerSnapshot(BaseModel):
    """Lossless serializable snapshot of a player for persistence."""

    player_id: str
    token: str
    name: str
    country_code: str
    email: str | None = None
    is_host: bool
    status: PlayerStatus
    x: int | None = None
    y: int | None = None
    hearts: int
    ap: int
    range: int
    killed_by_id: str | None = None
    requested_at: datetime
    eliminated_at: datetime | None = None
    private_notices: list[PrivateNotice] = Field(default_factory=list)


class GameSnapshot(BaseModel):
    """Lossless serializable snapshot of an entire GameEngine instance."""

    game_id: str
    host_id: str | None = None
    status: GameStatus
    state_seq: int
    grid_size: int | None = None
    config: GameConfig
    players: list[PlayerSnapshot] = Field(default_factory=list)
    jury_votes: dict[str, str | None] = Field(default_factory=dict)
    eliminations: list[EliminationRecord] = Field(default_factory=list)
    winner_id: str | None = None
    session_number: int = 0
    created_at: datetime
    started_at: datetime | None = None
    last_session_tick_at: datetime | None = None
