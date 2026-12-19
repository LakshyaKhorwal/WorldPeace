"""E2E-1 infrastructure smoke tests verifying opaque-box isolation and contracts."""

from __future__ import annotations

import ast
from email.message import EmailMessage
from email.mime.text import MIMEText
from pathlib import Path
import smtplib

import pytest

from tests.e2e.helpers.browser import run_axe_audit
from tests.e2e.helpers.client import (
    ApiClient,
    assert_fog_of_war_redacted,
    euclidean_distance_sq,
    expected_grid_size,
    in_euclidean_vicinity,
    setup_active_game,
)
from tests.e2e.helpers.server import LiveServer, _SmtpCaptureServer, start_live_server


@pytest.mark.smoke
def test_e2e_suite_has_no_worldpeace_imports() -> None:
    """Enforce strictly opaque-box tests: zero ``worldpeace.*`` imports in ``tests/e2e/``."""
    e2e_root = Path(__file__).resolve().parent
    violations: list[str] = []

    for py_file in sorted(e2e_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "worldpeace" or alias.name.startswith("worldpeace."):
                        violations.append(
                            f"{py_file.relative_to(e2e_root)}:{node.lineno} imports {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "worldpeace" or mod.startswith("worldpeace."):
                    violations.append(
                        f"{py_file.relative_to(e2e_root)}:{node.lineno} imports from {mod}"
                    )

    assert not violations, "Opaque-box boundary violated:\n" + "\n".join(violations)


@pytest.mark.smoke
def test_independent_rule_oracles() -> None:
    """Verify independent E2E rule oracles for grid scaling, Euclidean vicinity, and Fog of War."""
    assert expected_grid_size(2) == 6
    assert expected_grid_size(3) == 7
    assert expected_grid_size(4) == 8
    assert expected_grid_size(9) == 12
    assert expected_grid_size(14) == 15
    assert expected_grid_size(25) == 20
    with pytest.raises(ValueError):
        expected_grid_size(1)

    assert euclidean_distance_sq((0, 0), (3, 0)) == 9
    assert in_euclidean_vicinity((0, 0), (3, 0), 3) is True
    assert in_euclidean_vicinity((0, 0), (2, 2), 3) is True
    assert in_euclidean_vicinity((0, 0), (3, 1), 3) is False
    assert in_euclidean_vicinity((0, 0), (3, 1), 4) is True
    with pytest.raises(ValueError):
        in_euclidean_vicinity((0, 0), (0, 0), -1)

    safe_view = {
        "self_state": {"player_id": "p1", "ap": 3, "hearts": 3, "range": 3},
        "players_public": [
            {"player_id": "p1", "name": "Host", "country_code": "NO", "x": 1, "y": 1, "alive": True},
            {"player_id": "p2", "name": "P2", "country_code": "SE", "x": 2, "y": 2, "alive": True},
        ],
    }
    assert_fog_of_war_redacted(safe_view, viewer_id="p1", known_opponent_ids=["p2"])

    leaked_view = {
        "self_state": {"player_id": "p1", "ap": 3, "hearts": 3, "range": 3},
        "players_public": [
            {"player_id": "p2", "name": "P2", "hearts": 2, "alive": True},
        ],
    }
    with pytest.raises(AssertionError, match="Fog of War leak"):
        assert_fog_of_war_redacted(leaked_view, viewer_id="p1", known_opponent_ids=["p2"])


@pytest.mark.smoke
def test_fog_of_war_oracle_catches_nested_leaks() -> None:
    """Verify hardened FoW oracle catches nested leaks, self_view wrappers, and event leaks."""
    # Legitimate GET /api/games/{id} payload with self_view wrapper, config, and PublicPlayerView fields
    valid_get_game = {
        "game_id": "g1",
        "status": "active",
        "grid_size": 6,
        "state_seq": 4,
        "config": {"max_players": 4, "session_time_utc": "22:00", "starting_points": 2},
        "pending_requests_count": 0,
        "players_public": [
            {
                "player_id": "p1",
                "name": "Host",
                "country_code": "NO",
                "country_name": "Norway",
                "flag": "🇳🇴",
                "status": "alive",
                "is_host": True,
                "x": 1,
                "y": 1,
                "alive": True,
            },
            {
                "player_id": "p2",
                "name": "P2",
                "country_code": "SE",
                "country_name": "Sweden",
                "flag": "🇸🇪",
                "status": "alive",
                "is_host": False,
                "x": 2,
                "y": 2,
                "alive": True,
            },
            {
                "player_id": "p3",
                "name": "P3",
                "country_code": "DK",
                "country_name": "Denmark",
                "flag": "🇩🇰",
                "status": "eliminated",
                "is_host": False,
                "x": None,
                "y": None,
                "alive": False,
                "killed_by_id": "p1",
                "killed_by_name": "Host",
            },
        ],
        "self_view": {
            "self_state": {"player_id": "p1", "ap": 2, "hearts": 3, "range": 3},
            "players_public": [
                {
                    "player_id": "p1",
                    "name": "Host",
                    "country_code": "NO",
                    "country_name": "Norway",
                    "flag": "🇳🇴",
                    "status": "alive",
                    "is_host": True,
                    "x": 1,
                    "y": 1,
                    "alive": True,
                },
                {
                    "player_id": "p2",
                    "name": "P2",
                    "country_code": "SE",
                    "country_name": "Sweden",
                    "flag": "🇸🇪",
                    "status": "alive",
                    "is_host": False,
                    "x": 2,
                    "y": 2,
                    "alive": True,
                },
            ],
            "private_notices": [
                {"kind": "damage_received", "from_player_id": None},
                {"kind": "ap_received", "from_player_id": "p2", "amount": 1},
            ],
            "events": [
                {"event_type": "attack", "actor_id": "p1", "target_id": "p3", "lethal": True},
                {"event_type": "attack", "actor_id": None, "target_id": "p1", "lethal": False},
            ],
        },
        "event": {"event_type": "give_ap", "actor_id": "p1", "target_id": "p2"},
        "public_event": {"event_type": "attack", "actor_id": None, "target_id": "p2", "lethal": False},
    }
    assert_fog_of_war_redacted(valid_get_game, viewer_id="p1", known_opponent_ids=["p2", "p3"])

    adversarial_cases = [
        # Nested dict inside players_public
        {
            "self_state": {"player_id": "p1", "ap": 2},
            "players_public": [{"player_id": "p2", "stats": {"hearts": 2}}],
        },
        # Nested list credential inside players_public
        {
            "self_state": {"player_id": "p1"},
            "players_public": [{"player_id": "p2", "extras": [{"token": "secret"}]}],
        },
        # Nested grid cell opponent stats
        {
            "self_state": {"player_id": "p1"},
            "grid": [[{"x": 0, "y": 0, "occupant": {"player_id": "p2", "ap": 4}}]],
        },
        # GET /api/games/{id} self_view wrapper hiding leak inside inner players_public
        {
            "grid_size": 6,
            "players_public": [{"player_id": "p2", "country_code": "SE"}],
            "self_view": {
                "self_state": {"player_id": "p1", "ap": 2, "hearts": 3, "range": 3},
                "players_public": [{"player_id": "p2", "range": 4}],
            },
        },
        # Non-lethal attack exposing attacker to victim in singular event dict
        {
            "self_state": {"player_id": "p1"},
            "event": {"event_type": "attack", "actor_id": "p2", "target_id": "p1", "lethal": False},
        },
        # Non-lethal attack exposing from_player_id to victim in private_notices (type & kind)
        {
            "self_state": {"player_id": "p1"},
            "private_notices": [{"type": "damage_taken", "from_player_id": "p2", "lethal": False}],
        },
        {
            "self_state": {"player_id": "p1"},
            "private_notices": [{"kind": "damage_received", "from_player_id": "p2"}],
        },
        # Private give_ap / ap_received leaked to third party
        {
            "self_state": {"player_id": "p1"},
            "events": [{"event_type": "give_ap", "from_player_id": "p2", "to_player_id": "p3"}],
        },
        {
            "self_state": {"player_id": "p1"},
            "events": [{"kind": "ap_received", "from_player_id": "p2", "target_player_id": "p3"}],
        },
        # Non-lethal attack leaked via public_event
        {
            "self_state": {"player_id": "p1"},
            "public_event": {"type": "attack", "actor_id": "p2", "target_id": "p1", "lethal": False},
        },
        # Nested data.last_event give_ap leak
        {
            "self_state": {"player_id": "p1"},
            "data": {"last_event": {"event_type": "give_ap", "from_player_id": "p2", "to_player_id": "p3"}},
        },
        # CamelCase private stats and credentials
        {
            "self_state": {"player_id": "p1"},
            "players_public": [{"player_id": "p2", "actionPoints": 5}],
        },
        {
            "self_state": {"player_id": "p1", "playerToken": "secret-tok"},
            "players_public": [{"player_id": "p2"}],
        },
        {
            "self_state": {"player_id": "p1"},
            "players_public": [{"player_id": "p2", "hostToken": "host-tok"}],
        },
        {
            "self_state": {"player_id": "p1"},
            "players_public": [{"player_id": "p2", "hostEmail": "host@worldpeace.test"}],
        },
        # Opponent private_notices leaked inside players_public
        {
            "self_state": {"player_id": "p1"},
            "players_public": [{"player_id": "p2", "private_notices": []}],
        },
    ]
    for bad_payload in adversarial_cases:
        with pytest.raises(AssertionError, match="Fog of War"):
            assert_fog_of_war_redacted(bad_payload, viewer_id="p1", known_opponent_ids=["p2", "p3"])


@pytest.mark.smoke
def test_smtp_capture_parses_esmtp_mail_from_and_utf8_cte() -> None:
    """Verify local SMTP capture strips ESMTP MAIL FROM params and decodes base64/8bit UTF-8."""
    server = _SmtpCaptureServer()
    server.start()
    try:
        msg_mime = MIMEText("Session 1: café +1 AP", "plain", "utf-8")
        msg_mime["Subject"] = "Session 1"
        msg_mime["From"] = "bot@worldpeace.test"
        msg_mime["To"] = "a@b.test"

        msg_8bit_single = EmailMessage()
        msg_8bit_single["Subject"] = "Session 1 8bit"
        msg_8bit_single["From"] = "bot@worldpeace.test"
        msg_8bit_single["To"] = "b@b.test"
        msg_8bit_single.set_content("Session 1: café naïve — +1 AP", charset="utf-8", cte="8bit")

        msg_8bit_multi = EmailMessage()
        msg_8bit_multi["Subject"] = "Session 2 8bit"
        msg_8bit_multi["From"] = "bot@worldpeace.test"
        msg_8bit_multi["To"] = "c@b.test"
        msg_8bit_multi.set_content("Session 2: 日本語 €100 +1 AP", charset="utf-8", cte="8bit")
        msg_8bit_multi.add_alternative(
            "<p>Session 2: 日本語 €100 +1 AP</p>",
            subtype="html",
            charset="utf-8",
            cte="8bit",
        )

        with smtplib.SMTP(server.host, server.port, timeout=5.0) as client:
            client.send_message(msg_mime)
            client.send_message(msg_8bit_single)
            client.send_message(msg_8bit_multi)

        captured = server.get_messages()
        assert len(captured) == 3

        assert captured[0].mail_from == "bot@worldpeace.test"
        assert captured[0].rcpt_to == ["a@b.test"]
        assert captured[0].body == "Session 1: café +1 AP"

        assert captured[1].mail_from == "bot@worldpeace.test"
        assert captured[1].rcpt_to == ["b@b.test"]
        assert captured[1].body == "Session 1: café naïve — +1 AP"
        assert "\ufffd" not in captured[1].body
        assert "\\u" not in captured[1].body

        assert captured[2].mail_from == "bot@worldpeace.test"
        assert captured[2].rcpt_to == ["c@b.test"]
        assert captured[2].body == "Session 2: 日本語 €100 +1 AP"
        assert "\ufffd" not in captured[2].body
        assert "\\u" not in captured[2].body
    finally:
        server.stop()


@pytest.mark.smoke
def test_live_server_health_and_countries(
    live_server: LiveServer,
    api_client: ApiClient,
) -> None:
    """Verify live server boots cleanly and serves ``/api/health`` and ``/api/countries``."""
    health = api_client.health()
    assert health.status_code == 200
    assert health.json().get("status") == "ok"

    countries_resp = api_client.countries()
    assert countries_resp.status_code == 200
    countries = countries_resp.json().get("countries", [])
    assert len(countries) >= 2
    seen_codes: set[str] = set()
    for entry in countries:
        assert entry.get("code")
        assert entry.get("name")
        assert entry.get("flag")
        assert entry["code"] not in seen_codes
        seen_codes.add(entry["code"])


@pytest.mark.smoke
def test_test_clock_endpoint_contract(
    live_server: LiveServer,
    api_client: ApiClient,
    test_clock_enabled: bool,
    tmp_path: Path,
) -> None:
    """Verify test-clock tick endpoint is active when enabled and disabled when ``0``."""
    assert test_clock_enabled is True
    setup = setup_active_game(api_client, player_count=2)
    tick_resp = api_client.advance_session(setup.game_id, host_token=setup.host.token)
    assert tick_resp.status_code == 200

    disabled_server = start_live_server(
        tmp_path / "no_clock",
        extra_env={"WORLDPEACE_ENABLE_TEST_CLOCK": "0"},
    )
    try:
        with ApiClient(disabled_server.base_url) as client_no_clock:
            disabled_setup = setup_active_game(client_no_clock, player_count=2)
            rejected = client_no_clock.advance_session(
                disabled_setup.game_id,
                host_token=disabled_setup.host.token,
            )
            assert rejected.status_code in {403, 404}
    finally:
        disabled_server.stop()


@pytest.mark.smoke
@pytest.mark.ui
@pytest.mark.a11y
def test_browser_and_axe_smoke(
    browser_page: object,
    live_server: LiveServer,
) -> None:
    """Verify ``/`` renders semantic UI and passes ``axe-core`` with zero critical/serious issues."""
    page = browser_page
    assert page.url.startswith(live_server.base_url)
    assert page.locator("main").count() >= 1
    assert page.locator("h1").count() >= 1

    audit = run_axe_audit(page, tags=["wcag2a", "wcag2aa"])
    assert not audit.critical_and_serious, audit.format_violations(
        only_critical_serious=True
    )
