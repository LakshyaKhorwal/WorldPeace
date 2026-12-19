"""Notification bot for single-line session-start AP acquisition email summaries."""

from __future__ import annotations

import asyncio
import json
import smtplib
import ssl
import threading
from datetime import datetime, timezone
from email.message import EmailMessage as MimeEmailMessage
from email.utils import getaddresses
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from worldpeace.clock import ensure_utc
from worldpeace.config import Settings
from worldpeace.models import SessionAcquisition

_DISALLOWED_LINE_SEPS = frozenset(("\x85", "\u2028", "\u2029"))


def _has_control_or_line_sep(text: str) -> bool:
    return any(ord(ch) < 32 or ch == "\x7f" or ch in _DISALLOWED_LINE_SEPS for ch in text)


def _normalize_single_recipient(value: str) -> str:
    if _has_control_or_line_sep(value):
        raise ValueError(
            "Recipient email address must not contain control or line-separator characters."
        )
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Recipient email address must be non-empty.")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("Recipient email address must not contain whitespace.")
    if any(ch in cleaned for ch in (",", ";", "<", ">", '"', "(", ")", "\\", ":")):
        raise ValueError("Recipient email address must be a single bare email address.")
    addresses = getaddresses([cleaned])
    if len(addresses) != 1:
        raise ValueError("Recipient email address must contain exactly one address.")
    display_name, addr = addresses[0]
    if display_name or addr != cleaned:
        raise ValueError("Recipient email address must not include a display name.")
    local, sep, domain = addr.partition("@")
    if (
        sep != "@"
        or not local
        or not domain
        or "@" in domain
        or domain.startswith(".")
        or domain.endswith(".")
        or ".." in domain
    ):
        raise ValueError("Recipient email address must be a valid local@domain address.")
    return cleaned


def sanitize_single_line(text: str) -> str:
    """Collapse control characters, line separators, and whitespace into a single clean line."""
    normalized = "".join(
        " " if (ord(ch) < 32 or ch == "\x7f" or ch in _DISALLOWED_LINE_SEPS) else ch
        for ch in text
    )
    return " ".join(normalized.split())


class EmailMessage(BaseModel):
    """Immutable single-line session notification payload."""

    model_config = ConfigDict(frozen=True)

    to: str
    subject: str
    body: str
    game_id: str
    player_id: str
    session_number: int = Field(ge=1)
    boundary_ts: str
    sent_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("to")
    @classmethod
    def _validate_to(cls, value: str) -> str:
        return _normalize_single_recipient(value)

    @field_validator("subject", "body", mode="before")
    @classmethod
    def _validate_single_line_text(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("Email subject and body must be strings.")
        cleaned = sanitize_single_line(value)
        if not cleaned:
            raise ValueError("Email subject and body must be non-empty.")
        return cleaned

    @field_validator("boundary_ts")
    @classmethod
    def _validate_boundary_ts(cls, value: str) -> str:
        if _has_control_or_line_sep(value):
            raise ValueError(
                "boundary_ts must not contain control or line-separator characters."
            )
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("boundary_ts must be non-empty.")
        return cleaned

    @field_validator("game_id", "player_id")
    @classmethod
    def _validate_identifier(cls, value: str) -> str:
        if _has_control_or_line_sep(value):
            raise ValueError(
                "Identifier must not contain control or line-separator characters."
            )
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier must be non-empty.")
        return cleaned

    @field_validator("sent_at")
    @classmethod
    def _normalize_sent_at(cls, value: datetime) -> datetime:
        return ensure_utc(value)


@runtime_checkable
class EmailNotifier(Protocol):
    """Async notification sink for session-start AP acquisition summaries."""

    async def send(self, message: EmailMessage) -> None:
        """Deliver a single-line notification email."""
        ...


def build_session_email_message(
    acquisition: SessionAcquisition,
    *,
    game_id: str,
    session_number: int,
    boundary_ts: str,
    sent_at: datetime,
) -> EmailMessage | None:
    """Build an EmailMessage iff the player acquired session AP and has a valid email."""
    if acquisition.session_ap_gained <= 0:
        return None
    if acquisition.email is None:
        return None
    try:
        recipient = _normalize_single_recipient(acquisition.email)
    except ValueError:
        return None

    subject = sanitize_single_line(
        f"WorldPeace [{game_id}] Session {session_number} AP Acquired"
    )
    body = sanitize_single_line(acquisition.summary_line)
    return EmailMessage(
        to=recipient,
        subject=subject,
        body=body,
        game_id=game_id,
        player_id=acquisition.player_id,
        session_number=session_number,
        boundary_ts=boundary_ts,
        sent_at=ensure_utc(sent_at),
    )


class InMemoryEmailNotifier:
    """In-memory notifier for deterministic unit and integration verification."""

    def __init__(self) -> None:
        self.sent_messages: list[EmailMessage] = []

    @property
    def messages(self) -> list[EmailMessage]:
        return list(self.sent_messages)

    def clear(self) -> None:
        self.sent_messages.clear()

    async def send(self, message: EmailMessage) -> None:
        self.sent_messages.append(message)


class DisabledEmailNotifier:
    """No-op notifier used when email notifications are disabled."""

    async def send(self, message: EmailMessage) -> None:
        return None


class OutboxEmailNotifier:
    """Thread-safe JSONL file outbox notifier executed off the asyncio event loop."""

    def __init__(self, outbox_path: str | Path) -> None:
        self._outbox_path = Path(outbox_path)
        self._lock = threading.Lock()

    @property
    def outbox_path(self) -> Path:
        return self._outbox_path

    async def send(self, message: EmailMessage) -> None:
        await asyncio.to_thread(self._append_sync, message)

    def _append_sync(self, message: EmailMessage) -> None:
        self._outbox_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "to": message.to,
            "subject": message.subject,
            "body": message.body,
            "game_id": message.game_id,
            "player_id": message.player_id,
            "session_number": message.session_number,
            "boundary_ts": message.boundary_ts,
            "sent_at": message.sent_at.isoformat(),
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            with self._outbox_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()


class SmtpEmailNotifier:
    """RFC-compliant SMTP email notifier executed off the asyncio event loop."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 587,
        from_addr: str = "worldpeace@localhost",
        username: str | None = None,
        password: str | None = None,
        use_tls: bool = False,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._host = host
        self._port = int(port)
        self._from_addr = from_addr
        self._username = username
        self._password = password
        self._use_tls = bool(use_tls)
        self._timeout_seconds = float(timeout_seconds)

    async def send(self, message: EmailMessage) -> None:
        await asyncio.to_thread(self._send_sync, message)

    def _send_sync(self, message: EmailMessage) -> None:
        mime = MimeEmailMessage()
        mime["From"] = self._from_addr
        mime["To"] = message.to
        mime["Subject"] = message.subject
        mime.set_content(message.body, subtype="plain", charset="utf-8")

        with smtplib.SMTP(
            self._host,
            self._port,
            timeout=self._timeout_seconds,
        ) as client:
            client.ehlo()
            if self._use_tls:
                client.starttls(context=ssl.create_default_context())
                client.ehlo()
            if self._username and self._password:
                client.login(self._username, self._password)
            client.send_message(mime)


def build_notifier(settings: Settings) -> EmailNotifier:
    """Construct the configured EmailNotifier from runtime Settings."""
    mode = settings.email_mode.strip().lower()
    if mode == "outbox":
        return OutboxEmailNotifier(settings.email_outbox_path)
    if mode == "smtp":
        return SmtpEmailNotifier(
            host=settings.smtp_host,
            port=settings.smtp_port,
            from_addr=settings.smtp_from,
            username=settings.smtp_username,
            password=settings.smtp_password,
            use_tls=settings.smtp_use_tls,
        )
    if mode in ("disabled", "none", "off"):
        return DisabledEmailNotifier()
    if mode == "memory":
        return InMemoryEmailNotifier()
    raise ValueError(f"Unsupported email_mode: {settings.email_mode!r}")
