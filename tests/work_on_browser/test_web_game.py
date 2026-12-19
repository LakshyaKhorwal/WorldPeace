"""Tests for the GitHub Pages version (web/): engine rules, a full game between
browser tabs, Fog of War, host resume, real WebRTC play and accessibility."""

from __future__ import annotations

import re
import socket
from typing import Any

import pytest

LOCAL = "?net=local&test=1"


def _page(context: Any, url: str) -> Any:
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page._wp_errors = errors  # type: ignore[attr-defined]
    page.goto(url)
    page.wait_for_function("window.WP && window.WP.COUNTRIES && document.getElementById('create-country').options.length > 10")
    return page


def _no_errors(*pages: Any) -> None:
    for p in pages:
        assert not p._wp_errors, p._wp_errors


def _create(page: Any, name: str, country: str, *, start_points: int = 6, board: int | None = None) -> str:
    page.fill("#create-name", name)
    page.select_option("#create-country", country)
    page.fill("#create-start-points", str(start_points))
    if board:
        page.fill("#create-board", str(board))
    page.click("#create-form button[type=submit]")
    page.wait_for_function("document.getElementById('game-id-share').textContent.length === 8")
    return page.text_content("#game-id-share")


def _join(page: Any, code: str, name: str, country: str) -> None:
    page.fill("#join-game-id", code)
    page.fill("#join-name", name)
    page.select_option("#join-country", country)
    page.click("#join-form button[type=submit]")
    page.wait_for_function("document.getElementById('waiting-text').textContent.includes('waiting for the host')")


def _approve_and_start(host: Any, name: str) -> None:
    host.get_by_role("button", name=re.compile(rf"approve {name}", re.I)).click()
    host.get_by_role("button", name=re.compile(r"start game", re.I)).click()
    host.wait_for_selector('#board [role="gridcell"]')


def _view(page: Any) -> dict[str, Any]:
    return page.evaluate("window.WorldPeaceDebug.state.view")


# ------------------------------------------------------------------- engine


def test_engine_rules_in_browser(browser: Any, site_url: str) -> None:
    page = _page(browser.new_context(), site_url + LOCAL)
    result = page.evaluate(
        """() => {
        const R = WP.rules, out = {};
        out.grid = [2, 3, 4, 9, 14, 25].map(R.computeGridSize);
        out.range = [R.inVicinity([0,0],[3,0],3), R.inVicinity([0,0],[2,2],3), R.inVicinity([0,0],[3,1],3)];
        const t = (code) => { try { code(); return 'ok'; } catch (e) { return e.code; } };

        const c = WP.Engine.create('Host', 'NO', { starting_points: 2, board_size: 9 });
        const e = c.engine, h = c.host_id;
        const a = e.requestJoin('Ann', 'SE'), b = e.requestJoin('Bob', 'DK');
        out.dupName = t(() => e.requestJoin('ann', 'FI'));
        out.dupCountry = t(() => e.requestJoin('Cy', 'SE'));
        out.nonHostStart = t(() => e.startGame(a.player_id));
        out.badBoard = t(() => e.updateConfig(h, { board_size: 101 }));
        e.decideJoin(h, a.player_id, true); e.decideJoin(h, b.player_id, true);
        const spawn = {}; spawn[h] = [4,4]; spawn[a.player_id] = [4,6]; spawn[b.player_id] = [0,0];
        out.n = e.startGame(h, spawn);
        out.moveFar = t(() => e.applyAction(h, { action_type: 'move', target_x: 4, target_y: 2 }));
        out.outOfRange = t(() => e.applyAction(h, { action_type: 'attack', target_player_id: b.player_id }));
        e.applyAction(h, { action_type: 'attack', target_player_id: a.player_id });
        e.applyAction(h, { action_type: 'attack', target_x: 4, target_y: 6 });
        out.noAp = t(() => e.applyAction(h, { action_type: 'attack', target_player_id: a.player_id }));
        e.advanceSessionTick();
        e.applyAction(h, { action_type: 'attack', target_player_id: a.player_id });
        out.annStatus = e.player(a.player_id).status;
        out.annAp = e.player(a.player_id).ap;
        out.killer = e.projectView(a.player_id).self_state.killed_by_name;
        out.juryVote = t(() => e.castJuryVote(a.player_id, h));
        out.aliveVote = t(() => e.castJuryVote(b.player_id, h));
        const bobView = e.projectView(b.player_id);
        out.leak = bobView.players.some(p => 'ap' in p || 'hearts' in p || 'range' in p || 'token' in p);
        out.bobPending = bobView.pending_requests.length;
        out.status = e.s.status;
        return out;
    }"""
    )
    assert result["grid"] == [6, 7, 8, 12, 15, 20]
    assert result["range"] == [True, True, False]
    assert result["dupName"] == "DUPLICATE_NAME" and result["dupCountry"] == "DUPLICATE_COUNTRY"
    assert result["nonHostStart"] == "UNAUTHORIZED_HOST" and result["badBoard"] == "INVALID_CONFIG"
    assert result["n"] == 9
    assert result["moveFar"] == "INVALID_MOVE" and result["outOfRange"] == "OUT_OF_RANGE"
    assert result["noAp"] == "INSUFFICIENT_AP"
    assert result["annStatus"] == "eliminated" and result["annAp"] == 0 and result["killer"] == "Host"
    assert result["juryVote"] == "ok" and result["aliveVote"] == "JUROR_NOT_ELIMINATED"
    assert result["leak"] is False and result["bobPending"] == 0
    assert result["status"] == "active"
    _no_errors(page)


def test_session_catch_up_and_notice_cap(browser: Any, site_url: str) -> None:
    page = _page(browser.new_context(), site_url + LOCAL)
    r = page.evaluate(
        """() => {
        let now = Date.UTC(2026, 0, 1, 10, 0, 30);
        const clock = () => now;
        const c = WP.Engine.create('Host', 'NO', { session_cooldown_minutes: 1 }, { clock });
        const e = c.engine, p = e.requestJoin('P1', 'SE');
        e.decideJoin(c.host_id, p.player_id, true); e.startGame(c.host_id);
        const daily = WP.rules.firstBoundary(Date.UTC(2026,0,1,23,30), '22:00:00', 86400000) === Date.UTC(2026,0,2,22,0);
        now += 5 * 3600 * 1000;                     // 5 hours later: 300 missed sessions
        const batches = [];
        let n; while ((n = e.catchUpSessions(now, 50)) > 0) batches.push(n);
        const again = e.catchUpSessions(now, 50);
        return { daily, batches, again, sessions: e.s.session_number, ap: e.player(c.host_id).ap,
                 notices: e.player(c.host_id).private_notices.length };
    }"""
    )
    assert r["daily"] is True
    assert r["batches"] == [50] * 6 and r["again"] == 0
    assert r["sessions"] == 300 and r["ap"] == 300
    assert r["notices"] == 50


# -------------------------------------------------------------- full game


def test_full_game_between_tabs_with_fog_of_war(browser: Any, site_url: str) -> None:
    context = browser.new_context(viewport={"width": 1366, "height": 768})
    host = _page(context, site_url + LOCAL)
    code = _create(host, "Hosty", "NO", start_points=6, board=6)

    invite = host.input_value("#invite-link")
    assert invite.endswith("#join=" + code)
    guest = _page(context, invite.replace(site_url, site_url + LOCAL) if "?" not in invite else invite)
    assert guest.input_value("#join-game-id") == code, "invite link prefills the game ID"
    _join(guest, code, "Guesty", "SE")

    host.wait_for_selector("text=Guesty")
    _approve_and_start(host, "Guesty")
    guest.wait_for_selector('#board [role="gridcell"]')
    assert host.locator('#board [role="gridcell"]').count() == 36

    # Fog of War: the guest's view never contains the host's AP, hearts or range.
    gview = _view(guest)
    other = next(p for p in gview["players"] if p["name"] == "Hosty")
    assert not ({"ap", "hearts", "range", "token"} & set(other))
    assert gview["self_state"]["ap"] == 6

    # Guest extends range from its own tile menu; host validates; guest sees result.
    me = gview["self_state"]
    guest.locator(f'#board [data-x="{me["x"]}"][data-y="{me["y"]}"]').click()
    guest.get_by_role("dialog").get_by_role("button", name=re.compile(r"extend range", re.I)).click()
    guest.wait_for_function("document.getElementById('stat-ap').textContent === '4'")
    assert guest.text_content("#stat-range") == "4"

    # Host moves one step; the guest's board updates live.
    hview = _view(host)
    hx, hy = hview["self_state"]["x"], hview["self_state"]["y"]
    occupied = {(p["x"], p["y"]) for p in hview["players"] if p["x"] is not None}
    tx, ty = next((x, y) for x, y in ((hx + 1, hy), (hx - 1, hy), (hx, hy + 1), (hx, hy - 1))
                  if 0 <= x < 6 and 0 <= y < 6 and (x, y) not in occupied)
    host.locator(f'#board [data-x="{tx}"][data-y="{ty}"]').click()
    host.get_by_role("dialog").get_by_role("button", name=re.compile(r"move here", re.I)).click()
    guest.wait_for_function(
        f"document.querySelector('#board [data-x=\"{tx}\"][data-y=\"{ty}\"]').getAttribute('aria-label').includes('Hosty')"
    )

    # A rejected request comes back as a readable host message.
    gx, gy = me["x"], me["y"]
    far = next((x, y) for x in range(6) for y in range(6) if abs(x - gx) + abs(y - gy) > 1 and (x, y) not in occupied | {(tx, ty)})
    guest.evaluate("window.WorldPeaceDebug.state.mode = null")
    guest.get_by_role("button", name=re.compile(r"^move$", re.I)).click()
    guest.locator(f'#board [data-x="{far[0]}"][data-y="{far[1]}"]').click()
    guest.wait_for_function("document.getElementById('announcer').textContent.includes('INVALID_MOVE')")

    # Sessions: the host's tab grants +1 AP to everyone.
    assert host.evaluate("window.WorldPeaceDebug.advanceSession()") is True
    guest.wait_for_function("document.getElementById('stat-ap').textContent === '5'")
    _no_errors(host, guest)


def test_host_reload_resumes_and_guest_reconnects(browser: Any, site_url: str) -> None:
    context = browser.new_context()
    host = _page(context, site_url + LOCAL)
    code = _create(host, "Hosty", "NO")
    guest = _page(context, site_url + LOCAL)
    _join(guest, code, "Guesty", "SE")
    host.wait_for_selector("text=Guesty")
    _approve_and_start(host, "Guesty")
    guest.wait_for_selector('#board [role="gridcell"]')
    seq_before = _view(guest)["state_seq"]

    host.reload()
    host.wait_for_selector('#board [role="gridcell"]')
    assert host.text_content("#game-id-share") == code
    assert "hosting this game" in host.text_content("#host-status")

    # The guest reconnects on its own and keeps receiving updates.
    host.evaluate("window.WorldPeaceDebug.advanceSession()")
    guest.wait_for_function(f"window.WorldPeaceDebug.state.view.state_seq > {seq_before}", timeout=20000)

    # A fresh tab lists the saved games with a Resume button.
    third = _page(context, site_url + LOCAL)
    third.wait_for_selector("#saved-section:not([hidden])")
    assert third.get_by_role("button", name=re.compile(rf"resume game {code}", re.I)).count() >= 1
    _no_errors(host, guest, third)


# ------------------------------------------------------- real WebRTC play


def _internet() -> bool:
    try:
        socket.create_connection(("0.peerjs.com", 443), timeout=3).close()
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _internet(), reason="needs internet for the PeerJS introduction service")
def test_two_browsers_play_over_webrtc(browser: Any, site_url: str) -> None:
    host = _page(browser.new_context(), site_url + "?test=1")
    host.wait_for_function("typeof window.Peer === 'function'")
    code = _create(host, "NetHost", "NO")
    host.wait_for_function("document.getElementById('host-status').textContent.includes('hosting this game')", timeout=30000)

    guest = _page(browser.new_context(), site_url + "?test=1#join=" + code)
    _join(guest, code, "NetGuest", "SE")
    host.wait_for_selector("text=NetGuest", timeout=30000)
    _approve_and_start(host, "NetGuest")
    guest.wait_for_selector('#board [role="gridcell"]', timeout=30000)
    host.evaluate("window.WorldPeaceDebug.advanceSession()")
    guest.wait_for_function("document.getElementById('stat-ap').textContent === '7'", timeout=30000)
    _no_errors(host, guest)


# ---------------------------------------------------------- accessibility


def test_accessibility_lobby_and_board(browser: Any, site_url: str, run_axe: Any) -> None:
    context = browser.new_context(viewport={"width": 1366, "height": 768})
    host = _page(context, site_url + LOCAL)
    lobby = run_axe(host, tags=["wcag2a", "wcag2aa"])
    assert not lobby.critical_and_serious, lobby.format_violations(only_critical_serious=True)

    code = _create(host, "Hosty", "NO")
    guest = _page(context, site_url + LOCAL)
    _join(guest, code, "Guesty", "SE")
    host.wait_for_selector("text=Guesty")
    _approve_and_start(host, "Guesty")
    board = run_axe(host, tags=["wcag2a", "wcag2aa"])
    assert not board.critical_and_serious, board.format_violations(only_critical_serious=True)
