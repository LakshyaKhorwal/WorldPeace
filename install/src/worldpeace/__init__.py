"""WorldPeace pure domain and game engine package."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from worldpeace.clock import Clock, SimulatedClock, SystemClock
from worldpeace.countries import COUNTRIES, COUNTRY_BY_CODE, Country, get_country, list_countries
from worldpeace.engine import GameEngine
from worldpeace.models import (
    ActionCommand,
    ActionOutcome,
    ActionType,
    EliminationRecord,
    GameConfig,
    GameSnapshot,
    GameStatus,
    PendingRegistrationView,
    PlayerGameView,
    PlayerSnapshot,
    PlayerStatus,
    PrivateNotice,
    PublicPlayerView,
    RuleViolation,
    SelfPlayerState,
    SessionAcquisition,
    SessionTickResult,
)
from worldpeace.rules import (
    ATTACK_AP_COST,
    EXTEND_RANGE_AP_COST,
    GIVE_AP_COST,
    INITIAL_HEARTS,
    INITIAL_RANGE,
    JURY_BONUS_AP,
    JURY_VOTE_THRESHOLD,
    MOVE_AP_COST,
    SESSION_AP_GRANT,
    action_cost,
    compute_grid_size,
    in_bounds,
    in_vicinity,
    is_orthogonal_step,
)

if TYPE_CHECKING:
    from worldpeace.app import create_app
    from worldpeace.config import Settings, get_settings
    from worldpeace.notifier import (
        DisabledEmailNotifier,
        EmailMessage,
        EmailNotifier,
        InMemoryEmailNotifier,
        OutboxEmailNotifier,
        SmtpEmailNotifier,
        build_notifier,
        build_session_email_message,
        sanitize_single_line,
    )
    from worldpeace.scheduler import (
        SessionScheduler,
        compute_due_boundaries,
        first_session_boundary,
        next_session_boundary,
    )
    from worldpeace.storage import (
        AuditEventInput,
        AuditEventRecord,
        ConcurrencyConflictError,
        DuplicateGameError,
        GameNotFoundError,
        GameRepository,
        GameSummary,
        RepositoryError,
        SessionTickRecord,
        TokenLookupResult,
    )
    from worldpeace.ws_hub import WebSocketHub

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Settings": ("worldpeace.config", "Settings"),
    "get_settings": ("worldpeace.config", "get_settings"),
    "AuditEventInput": ("worldpeace.storage", "AuditEventInput"),
    "AuditEventRecord": ("worldpeace.storage", "AuditEventRecord"),
    "ConcurrencyConflictError": ("worldpeace.storage", "ConcurrencyConflictError"),
    "DuplicateGameError": ("worldpeace.storage", "DuplicateGameError"),
    "GameNotFoundError": ("worldpeace.storage", "GameNotFoundError"),
    "GameRepository": ("worldpeace.storage", "GameRepository"),
    "GameSummary": ("worldpeace.storage", "GameSummary"),
    "RepositoryError": ("worldpeace.storage", "RepositoryError"),
    "SessionTickRecord": ("worldpeace.storage", "SessionTickRecord"),
    "TokenLookupResult": ("worldpeace.storage", "TokenLookupResult"),
    "DisabledEmailNotifier": ("worldpeace.notifier", "DisabledEmailNotifier"),
    "EmailMessage": ("worldpeace.notifier", "EmailMessage"),
    "EmailNotifier": ("worldpeace.notifier", "EmailNotifier"),
    "InMemoryEmailNotifier": ("worldpeace.notifier", "InMemoryEmailNotifier"),
    "OutboxEmailNotifier": ("worldpeace.notifier", "OutboxEmailNotifier"),
    "SmtpEmailNotifier": ("worldpeace.notifier", "SmtpEmailNotifier"),
    "build_notifier": ("worldpeace.notifier", "build_notifier"),
    "build_session_email_message": ("worldpeace.notifier", "build_session_email_message"),
    "sanitize_single_line": ("worldpeace.notifier", "sanitize_single_line"),
    "SessionScheduler": ("worldpeace.scheduler", "SessionScheduler"),
    "compute_due_boundaries": ("worldpeace.scheduler", "compute_due_boundaries"),
    "first_session_boundary": ("worldpeace.scheduler", "first_session_boundary"),
    "next_session_boundary": ("worldpeace.scheduler", "next_session_boundary"),
    "WebSocketHub": ("worldpeace.ws_hub", "WebSocketHub"),
    "create_app": ("worldpeace.app", "create_app"),
}

__all__ = [
    "ActionCommand",
    "ActionOutcome",
    "ActionType",
    "ATTACK_AP_COST",
    "AuditEventInput",
    "AuditEventRecord",
    "COUNTRIES",
    "COUNTRY_BY_CODE",
    "Clock",
    "ConcurrencyConflictError",
    "Country",
    "DisabledEmailNotifier",
    "DuplicateGameError",
    "EXTEND_RANGE_AP_COST",
    "EliminationRecord",
    "EmailMessage",
    "EmailNotifier",
    "GIVE_AP_COST",
    "GameConfig",
    "GameEngine",
    "GameNotFoundError",
    "GameRepository",
    "GameSnapshot",
    "GameStatus",
    "GameSummary",
    "INITIAL_HEARTS",
    "INITIAL_RANGE",
    "InMemoryEmailNotifier",
    "JURY_BONUS_AP",
    "JURY_VOTE_THRESHOLD",
    "MOVE_AP_COST",
    "OutboxEmailNotifier",
    "PendingRegistrationView",
    "PlayerGameView",
    "PlayerSnapshot",
    "PlayerStatus",
    "PrivateNotice",
    "PublicPlayerView",
    "RepositoryError",
    "RuleViolation",
    "SESSION_AP_GRANT",
    "SelfPlayerState",
    "SessionAcquisition",
    "SessionScheduler",
    "SessionTickRecord",
    "SessionTickResult",
    "Settings",
    "SimulatedClock",
    "SmtpEmailNotifier",
    "SystemClock",
    "TokenLookupResult",
    "WebSocketHub",
    "action_cost",
    "build_notifier",
    "build_session_email_message",
    "compute_due_boundaries",
    "compute_grid_size",
    "create_app",
    "first_session_boundary",
    "get_country",
    "get_settings",
    "in_bounds",
    "in_vicinity",
    "is_orthogonal_step",
    "list_countries",
    "next_session_boundary",
    "sanitize_single_line",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
