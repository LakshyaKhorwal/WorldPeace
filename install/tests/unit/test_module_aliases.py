"""Plain-English module names are true aliases of the original modules."""

from __future__ import annotations

import importlib

import pytest

ALIASES = {
    "web_routes": "api",
    "server_setup": "app",
    "live_updates": "ws_hub",
    "database": "storage",
    "email_bot": "notifier",
    "session_timer": "scheduler",
    "settings": "config",
    "data_shapes": "models",
    "game_clock": "clock",
}


@pytest.mark.parametrize(("alias", "original"), sorted(ALIASES.items()))
def test_alias_is_the_same_module(alias: str, original: str) -> None:
    alias_mod = importlib.import_module(f"worldpeace.{alias}")
    original_mod = importlib.import_module(f"worldpeace.{original}")
    assert alias_mod is original_mod


def test_from_import_works_with_new_names() -> None:
    from worldpeace.database import GameRepository
    from worldpeace.live_updates import WebSocketHub
    from worldpeace.server_setup import create_app
    from worldpeace.storage import GameRepository as OriginalRepo

    assert GameRepository is OriginalRepo
    assert callable(create_app) and WebSocketHub is not None

    import worldpeace

    assert worldpeace.email_bot is importlib.import_module("worldpeace.notifier")
