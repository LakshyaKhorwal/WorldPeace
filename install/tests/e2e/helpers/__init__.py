"""Collection-safe helper exports for the opaque-box WorldPeace E2E suite."""

from __future__ import annotations

from .browser import (
    AxeAuditResult,
    launch_browser,
    require_playwright,
    run_axe_audit,
)
from .client import (
    ActiveGameSetup,
    ApiClient,
    PlayerCreds,
    WsSession,
    assert_fog_of_war_redacted,
    euclidean_distance_sq,
    expected_grid_size,
    in_euclidean_vicinity,
    setup_active_game,
)
from .server import (
    CapturedEmail,
    LiveServer,
    start_live_server,
)

__all__ = [
    "ActiveGameSetup",
    "ApiClient",
    "AxeAuditResult",
    "CapturedEmail",
    "LiveServer",
    "PlayerCreds",
    "WsSession",
    "assert_fog_of_war_redacted",
    "euclidean_distance_sq",
    "expected_grid_size",
    "in_euclidean_vicinity",
    "launch_browser",
    "require_playwright",
    "run_axe_audit",
    "setup_active_game",
    "start_live_server",
]
