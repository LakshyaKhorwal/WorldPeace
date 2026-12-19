"""Runtime configuration for WorldPeace loaded from WORLDPEACE_* environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for server hosting, SQLite persistence, clock, and notifications."""

    model_config = SettingsConfigDict(
        env_prefix="WORLDPEACE_",
        env_file=None,
        case_sensitive=False,
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    db_path: Path = Path("worldpeace.db")
    enable_test_clock: bool = False
    scheduler_poll_seconds: float = Field(default=5.0, gt=0.0)
    email_mode: Literal["outbox", "smtp", "disabled"] = "disabled"
    email_outbox_path: Path = Path("worldpeace_outbox.jsonl")
    smtp_host: str = "127.0.0.1"
    smtp_port: int = Field(default=1025, ge=1, le=65535)
    smtp_username: str | None = None
    smtp_password: str | None = None
    smtp_from: str = "worldpeace@localhost"
    smtp_use_tls: bool = False
    clock_mode: Literal["system", "simulated"] = "system"

    @field_validator("email_mode", "clock_mode", mode="before")
    @classmethod
    def _normalize_lower(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("smtp_username", "smtp_password", mode="before")
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value


def get_settings() -> Settings:
    """Return a fresh Settings instance from the current process environment.

    Intentionally uncached so test environment overrides take effect immediately
    and FastAPI dependency injection exposes zero extra query parameters.
    """
    return Settings()
