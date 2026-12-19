"""Unit tests for the M2 email notification bot, config, and R1/F14 single-line discipline."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from worldpeace import (
    COUNTRIES,
    ActionCommand,
    ActionType,
    DisabledEmailNotifier,
    EmailMessage,
    GameConfig,
    GameEngine,
    GameRepository,
    InMemoryEmailNotifier,
    OutboxEmailNotifier,
    PlayerStatus,
    SessionAcquisition,
    SessionScheduler,
    SimulatedClock,
    SmtpEmailNotifier,
    build_notifier,
    build_session_email_message,
    get_settings,
    sanitize_single_line,
)


def test_email_message_validation_and_single_line_sanitization() -> None:
    msg = EmailMessage(
        to="  alice@example.com  ",
        subject="WorldPeace\r\nSession   1\tSummary",
        body="Line one\nLine two\r\n  Line   three ",
        game_id="g1",
        player_id="p1",
        session_number=1,
        boundary_ts="2026-01-01T22:00:00+00:00",
        sent_at=datetime(2026, 1, 1, 22, 0, 0),
    )
    assert msg.to == "alice@example.com"
    assert msg.subject == "WorldPeace Session 1 Summary"
    assert msg.body == "Line one Line two Line three"
    assert "\n" not in msg.subject and "\r" not in msg.subject
    assert "\n" not in msg.body and "\r" not in msg.body
    assert msg.sent_at.tzinfo == timezone.utc

    with pytest.raises(ValidationError):
        msg.body = "mutated"  # type: ignore[misc]

    for bad_to in ("", "   ", "bad\n@example.com", "bad\r@example.com"):
        with pytest.raises(ValidationError):
            EmailMessage(
                to=bad_to,
                subject="Subj",
                body="Body",
                game_id="g1",
                player_id="p1",
                session_number=1,
                boundary_ts="2026-01-01T22:00:00+00:00",
            )

    for bad_body in ("", "   \n\r\t  "):
        with pytest.raises(ValidationError):
            EmailMessage(
                to="alice@example.com",
                subject="Subj",
                body=bad_body,
                game_id="g1",
                player_id="p1",
                session_number=1,
                boundary_ts="2026-01-01T22:00:00+00:00",
            )

    assert sanitize_single_line("a\r\nb\n  c") == "a b c"


async def test_in_memory_email_notifier() -> None:
    notifier = InMemoryEmailNotifier()
    m1 = EmailMessage(
        to="a@example.com",
        subject="S1",
        body="B1",
        game_id="g1",
        player_id="p1",
        session_number=1,
        boundary_ts="2026-01-01T22:00:00+00:00",
    )
    await notifier.send(m1)
    assert notifier.sent_messages == [m1]
    assert notifier.messages == [m1]
    notifier.clear()
    assert notifier.sent_messages == []


async def test_outbox_email_notifier_jsonl_and_concurrency(tmp_path: Path) -> None:
    outbox_file = tmp_path / "nested" / "dir" / "email_outbox.jsonl"
    notifier = OutboxEmailNotifier(outbox_file)

    messages = [
        EmailMessage(
            to=f"p{i}@example.com",
            subject=f"WorldPeace [g1] Session {i} AP Acquired",
            body=f"Player {i} acquired +1 AP",
            game_id="g1",
            player_id=f"p{i}",
            session_number=i,
            boundary_ts=f"2026-01-{i:02d}T22:00:00+00:00",
            sent_at=datetime(2026, 1, i, 22, 0, tzinfo=timezone.utc),
        )
        for i in range(1, 16)
    ]
    await asyncio.gather(*(notifier.send(m) for m in messages))

    # Reload a second notifier and append one more line; existing lines must stay intact
    notifier2 = OutboxEmailNotifier(outbox_file)
    extra = EmailMessage(
        to="extra@example.com",
        subject="WorldPeace [g1] Session 16 AP Acquired",
        body="Extra player acquired +1 AP",
        game_id="g1",
        player_id="p16",
        session_number=16,
        boundary_ts="2026-01-16T22:00:00+00:00",
        sent_at=datetime(2026, 1, 16, 22, 0, tzinfo=timezone.utc),
    )
    await notifier2.send(extra)

    raw_lines = [line for line in outbox_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_lines) == 16
    expected_keys = {
        "to",
        "subject",
        "body",
        "game_id",
        "player_id",
        "session_number",
        "boundary_ts",
        "sent_at",
    }
    parsed = [json.loads(line) for line in raw_lines]
    for record in parsed:
        assert set(record.keys()) == expected_keys
        assert "\n" not in record["subject"] and "\r" not in record["subject"]
        assert "\n" not in record["body"] and "\r" not in record["body"]
    assert parsed[-1]["to"] == "extra@example.com"
    assert parsed[-1]["session_number"] == 16


async def test_smtp_email_notifier_real_local_tcp_server() -> None:
    captured: list[dict[str, object]] = []

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        mail_from = ""
        rcpt_to: list[str] = []
        writer.write(b"220 127.0.0.1 WorldPeace Test SMTP\r\n")
        await writer.drain()
        try:
            while True:
                raw_line = await reader.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                upper = line.upper()
                if upper.startswith("EHLO") or upper.startswith("HELO"):
                    writer.write(b"250-127.0.0.1\r\n250 OK\r\n")
                elif upper.startswith("MAIL FROM:"):
                    mail_from = line.split(":", 1)[1].strip()
                    writer.write(b"250 OK\r\n")
                elif upper.startswith("RCPT TO:"):
                    rcpt_to.append(line.split(":", 1)[1].strip())
                    writer.write(b"250 OK\r\n")
                elif upper == "DATA":
                    writer.write(b"354 End data with <CR><LF>.<CR><LF>\r\n")
                    await writer.drain()
                    chunks: list[bytes] = []
                    while True:
                        data_line = await reader.readline()
                        if not data_line or data_line in (b".\r\n", b".\n"):
                            break
                        chunks.append(data_line[1:] if data_line.startswith(b"..") else data_line)
                    raw_msg = b"".join(chunks)
                    parsed = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
                    captured.append(
                        {
                            "mail_from": mail_from,
                            "rcpt_to": rcpt_to,
                            "from": parsed["From"],
                            "to": parsed["To"],
                            "subject": parsed["Subject"],
                            "body": parsed.get_body(preferencelist=("plain",)).get_content().strip(),
                        }
                    )
                    writer.write(b"250 Queued\r\n")
                elif upper == "QUIT":
                    writer.write(b"221 Bye\r\n")
                    await writer.drain()
                    break
                else:
                    writer.write(b"250 OK\r\n")
                await writer.drain()
        finally:
            writer.close()

    server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        notifier = SmtpEmailNotifier(
            host="127.0.0.1",
            port=port,
            from_addr="bot@worldpeace.local",
            use_tls=False,
        )
        msg = EmailMessage(
            to="player@example.com",
            subject="WorldPeace [g1] Session 1 AP Acquired",
            body="Norway (NO) acquired +1 AP (2 alive, 0 eliminated).",
            game_id="g1",
            player_id="p1",
            session_number=1,
            boundary_ts="2026-01-01T22:00:00+00:00",
        )
        await notifier.send(msg)
    finally:
        server.close()
        await server.wait_closed()

    assert len(captured) == 1
    assert captured[0]["from"] == "bot@worldpeace.local"
    assert captured[0]["to"] == "player@example.com"
    assert captured[0]["subject"] == "WorldPeace [g1] Session 1 AP Acquired"
    assert captured[0]["body"] == "Norway (NO) acquired +1 AP (2 alive, 0 eliminated)."


async def test_smtp_email_notifier_tls_and_auth_flags() -> None:
    msg = EmailMessage(
        to="player@example.com",
        subject="WorldPeace [g1] Session 1 AP Acquired",
        body="Acquired +1 AP",
        game_id="g1",
        player_id="p1",
        session_number=1,
        boundary_ts="2026-01-01T22:00:00+00:00",
    )

    with patch("worldpeace.notifier.smtplib.SMTP") as smtp_cls:
        client = MagicMock()
        smtp_cls.return_value.__enter__.return_value = client

        plain = SmtpEmailNotifier(host="127.0.0.1", port=1025, use_tls=False)
        await plain.send(msg)
        client.ehlo.assert_called_once()
        client.starttls.assert_not_called()
        client.login.assert_not_called()
        client.send_message.assert_called_once()

    with patch("worldpeace.notifier.smtplib.SMTP") as smtp_cls:
        client = MagicMock()
        smtp_cls.return_value.__enter__.return_value = client

        secure = SmtpEmailNotifier(
            host="smtp.example.com",
            port=587,
            username="alice",
            password="secret",
            use_tls=True,
        )
        await secure.send(msg)
        assert client.ehlo.call_count == 2
        client.starttls.assert_called_once()
        client.login.assert_called_once_with("alice", "secret")
        client.send_message.assert_called_once()


async def test_settings_env_and_build_notifier(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for key in (
        "WORLDPEACE_HOST",
        "WORLDPEACE_PORT",
        "WORLDPEACE_DB_PATH",
        "WORLDPEACE_ENABLE_TEST_CLOCK",
        "WORLDPEACE_SCHEDULER_POLL_SECONDS",
        "WORLDPEACE_EMAIL_MODE",
        "WORLDPEACE_EMAIL_OUTBOX_PATH",
        "WORLDPEACE_SMTP_HOST",
        "WORLDPEACE_SMTP_PORT",
        "WORLDPEACE_SMTP_USERNAME",
        "WORLDPEACE_SMTP_PASSWORD",
        "WORLDPEACE_SMTP_FROM",
        "WORLDPEACE_SMTP_USE_TLS",
        "WORLDPEACE_CLOCK_MODE",
    ):
        monkeypatch.delenv(key, raising=False)

    defaults = get_settings()
    assert defaults.email_mode == "disabled"
    assert defaults.smtp_use_tls is False
    assert defaults.enable_test_clock is False
    assert defaults.clock_mode == "system"
    assert isinstance(build_notifier(defaults), DisabledEmailNotifier)

    outbox_path = tmp_path / "outbox.jsonl"
    monkeypatch.setenv("WORLDPEACE_EMAIL_MODE", "OUTBOX")
    monkeypatch.setenv("WORLDPEACE_EMAIL_OUTBOX_PATH", str(outbox_path))
    monkeypatch.setenv("WORLDPEACE_ENABLE_TEST_CLOCK", "1")
    monkeypatch.setenv("WORLDPEACE_SMTP_USERNAME", "   ")
    monkeypatch.setenv("WORLDPEACE_SMTP_PASSWORD", "")
    monkeypatch.setenv("WORLDPEACE_E2E_BROWSER_CHANNEL", "msedge")

    s_outbox = get_settings()
    assert s_outbox.email_mode == "outbox"
    assert s_outbox.enable_test_clock is True
    assert s_outbox.smtp_username is None
    assert s_outbox.smtp_password is None
    notifier = build_notifier(s_outbox)
    assert isinstance(notifier, OutboxEmailNotifier)
    assert notifier.outbox_path == outbox_path

    monkeypatch.setenv("WORLDPEACE_EMAIL_MODE", "smtp")
    monkeypatch.setenv("WORLDPEACE_SMTP_PORT", "2525")
    s_smtp = get_settings()
    assert isinstance(build_notifier(s_smtp), SmtpEmailNotifier)

    assert isinstance(build_notifier(SimpleNamespace(email_mode="memory")), InMemoryEmailNotifier)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported email_mode"):
        build_notifier(SimpleNamespace(email_mode="carrier_pigeon"))  # type: ignore[arg-type]


async def test_r1_f14_email_discipline_only_on_living_session_ap_acquisition(
    tmp_path: Path,
) -> None:
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    repo = GameRepository(tmp_path / "discipline.db", clock=clock)
    notifier = InMemoryEmailNotifier()
    scheduler = SessionScheduler(repo, notifier, clock)

    engine, host_id, _ = GameEngine.create_game(
        "Host",
        COUNTRIES[0].code,
        host_email="host@example.com",
        config=GameConfig(max_players=4, starting_points=5),
        clock=clock,
    )
    p_no_email, _ = engine.request_join("NoEmail", COUNTRIES[1].code, email="   ")
    p_victim, _ = engine.request_join("Victim", COUNTRIES[2].code, email="victim@example.com")
    p_alive, _ = engine.request_join("Alive", COUNTRIES[3].code, email="alive@example.com")
    for pid in (p_no_email, p_victim, p_alive):
        engine.decide_join(host_id, pid, True)

    engine.start_game(
        host_id,
        spawn_positions={host_id: (1, 1), p_no_email: (4, 4), p_victim: (2, 1), p_alive: (6, 6)},
    )
    # Lobby + start + actions + elimination + gift + jury vote must emit ZERO emails
    engine.apply_action(host_id, ActionCommand(action_type=ActionType.MOVE, target_x=1, target_y=2))
    engine.apply_action(
        host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p_victim)
    )
    engine.apply_action(
        host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p_victim)
    )
    engine.apply_action(
        host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p_victim)
    )
    assert engine.get_player_status(p_victim) == PlayerStatus.ELIMINATED
    engine.cast_jury_vote(p_victim, p_alive)
    engine.apply_action(p_alive, ActionCommand(action_type=ActionType.EXTEND_RANGE))
    repo.create_game(engine)

    # Also keep an unstarted lobby game in the same repository
    lobby_engine, _, _ = GameEngine.create_game(
        "LobbyHost", COUNTRIES[4].code, host_email="lobby@example.com", clock=clock
    )
    repo.create_game(lobby_engine)

    assert notifier.sent_messages == []

    # Advance to 22:00 UTC boundary -> only alive players with non-empty email receive 1 email
    clock.set_time(datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc))
    results = await scheduler.tick_due_games()
    assert len(results) == 1

    recipients = {m.to for m in notifier.sent_messages}
    assert recipients == {"host@example.com", "alive@example.com"}
    assert len(notifier.sent_messages) == 2
    for msg in notifier.sent_messages:
        assert "\n" not in msg.subject and "\r" not in msg.subject
        assert "\n" not in msg.body and "\r" not in msg.body

    # Helper rejects zero-AP or invalid-email acquisitions
    zero_acq = SessionAcquisition(
        player_id="p0",
        player_name="Zero",
        email="zero@example.com",
        country_code="NO",
        session_ap_gained=0,
        jury_bonus_gained=0,
        total_ap_after=0,
        summary_line="None",
    )
    assert (
        build_session_email_message(
            zero_acq,
            game_id="g1",
            session_number=1,
            boundary_ts="2026-01-01T22:00:00+00:00",
            sent_at=clock.now(),
        )
        is None
    )
    crlf_acq = SessionAcquisition(
        player_id="p1",
        player_name="Bad",
        email="bad\n@example.com",
        country_code="NO",
        session_ap_gained=1,
        jury_bonus_gained=0,
        total_ap_after=1,
        summary_line="Summary",
    )
    assert (
        build_session_email_message(
            crlf_acq,
            game_id="g1",
            session_number=1,
            boundary_ts="2026-01-01T22:00:00+00:00",
            sent_at=clock.now(),
        )
        is None
    )
    repo.close()


async def test_email_message_rejects_control_unicode_seps_and_multi_recipient_injection(
    tmp_path: Path,
) -> None:
    bad_recipients = (
        "victim@example.com\u2028Bcc: evil@attacker.com",
        "victim@example.com\u2029Bcc: evil@attacker.com",
        "victim@example.com\x85Bcc: evil@attacker.com",
        "victim@example.com\x00",
        "victim@example.com\x0b",
        "victim@example.com\x0c",
        "victim@example.com\x7f",
        "victim@example.com, attacker@evil.com",
        "victim@example.com; attacker@evil.com",
        '"victim@example.com" <attacker@evil.com>',
        "Victim <victim@example.com>",
        "<victim@example.com>",
        "victim@example.com (Evil)",
        "group: victim@example.com;",
        "victim @example.com",
        "missing-at",
        "victim@",
        "@example.com",
        "a@b@c.com",
        "a@.example.com",
        "a@example.com.",
        "a@ex..ample.com",
    )
    for bad_to in bad_recipients:
        with pytest.raises(ValidationError):
            EmailMessage(
                to=bad_to,
                subject="Subj",
                body="Body",
                game_id="g1",
                player_id="p1",
                session_number=1,
                boundary_ts="2026-01-01T22:00:00+00:00",
            )

        bad_acq = SessionAcquisition(
            player_id="p1",
            player_name="Bad",
            email=bad_to,
            country_code="NO",
            session_ap_gained=1,
            jury_bonus_gained=0,
            total_ap_after=1,
            summary_line="Summary",
        )
        assert (
            build_session_email_message(
                bad_acq,
                game_id="g1",
                session_number=1,
                boundary_ts="2026-01-01T22:00:00+00:00",
                sent_at=datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc),
            )
            is None
        )

    for bad_boundary in (
        "2026-01-01T22:00:00+00:00\u2028extra",
        "2026-01-01T22:00:00+00:00\u2029extra",
        "2026-01-01T22:00:00+00:00\x85extra",
        "2026-01-01T22:00:00+00:00\x00",
        "2026-01-01T22:00:00+00:00\x7f",
    ):
        with pytest.raises(ValidationError):
            EmailMessage(
                to="alice@example.com",
                subject="Subj",
                body="Body",
                game_id="g1",
                player_id="p1",
                session_number=1,
                boundary_ts=bad_boundary,
            )

    for bad_id in ("g1\u2028x", "g1\u2029x", "g1\x85x", "g1\x00", "g1\x7f"):
        with pytest.raises(ValidationError):
            EmailMessage(
                to="alice@example.com",
                subject="Subj",
                body="Body",
                game_id=bad_id,
                player_id="p1",
                session_number=1,
                boundary_ts="2026-01-01T22:00:00+00:00",
            )
        with pytest.raises(ValidationError):
            EmailMessage(
                to="alice@example.com",
                subject="Subj",
                body="Body",
                game_id="g1",
                player_id=bad_id,
                session_number=1,
                boundary_ts="2026-01-01T22:00:00+00:00",
            )

    cleaned = sanitize_single_line("A\u2028B\u2029C\x85D\x00E\x0bF\x0cG\x7fH")
    assert cleaned == "A B C D E F G H"

    # Valid bare single-recipient formats pass and Outbox emits strictly 1 JSONL line
    outbox_file = tmp_path / "strict_single_line.jsonl"
    outbox = OutboxEmailNotifier(outbox_file)
    for idx, valid_to in enumerate(("alice+tag@sub.example.co.uk", "worldpeace@localhost"), start=1):
        msg = EmailMessage(
            to=valid_to,
            subject=f"WorldPeace\u2028Session {idx}\x00",
            body=f"Line1\u2029Line2\x85Line3\x7f{idx}",
            game_id="g1",
            player_id=f"p{idx}",
            session_number=idx,
            boundary_ts="2026-01-01T22:00:00+00:00",
        )
        await outbox.send(msg)

    lines = outbox_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        parsed = json.loads(line)
        assert parsed["to"] in {"alice+tag@sub.example.co.uk", "worldpeace@localhost"}
        assert all(
            ch not in parsed["subject"] and ch not in parsed["body"]
            for ch in ("\r", "\n", "\x85", "\u2028", "\u2029", "\x00", "\x7f")
        )
