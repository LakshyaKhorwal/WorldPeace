"""Board-first game view: whole board fits the window, tiles open a menu, log is collapsible."""

from __future__ import annotations

import json
import re
from typing import Any, Iterator

import httpx
import pytest

from tests.e2e.helpers import LiveServer

pytestmark = [pytest.mark.ui]

VIEWPORT = {"width": 1366, "height": 768}


def _post(client: httpx.Client, url: str, body: dict[str, Any], token: str | None = None) -> dict[str, Any]:
    headers = {"X-Player-Token": token} if token else {}
    resp = client.post(url, json=body, headers=headers)
    assert resp.status_code < 300, resp.text
    return resp.json()


def _started_game(base_url: str, board_size: int, players: int) -> dict[str, Any]:
    codes = ["SA", "GB", "IN", "JP", "BR", "FR", "DE", "KE", "CL"]
    with httpx.Client(base_url=base_url, timeout=10.0) as c:
        g = _post(
            c,
            "/api/games",
            {"host_name": "Fit", "host_country": "NO", "board_size": board_size, "starting_points": 6},
        )
        for i in range(players - 1):
            j = _post(c, f"/api/games/{g['game_id']}/join", {"player_name": f"Bot{i + 1}", "country_code": codes[i]})
            _post(c, f"/api/games/{g['game_id']}/players/{j['player_id']}/decision", {"approved": True}, g["host_token"])
        _post(c, f"/api/games/{g['game_id']}/start", {}, g["host_token"])
        view = c.get(f"/api/games/{g['game_id']}", headers={"X-Player-Token": g["host_token"]}).json()
    g["view"] = view
    return g


@pytest.fixture
def game_page(playwright_browser: Any, live_server: LiveServer) -> Iterator[Any]:
    context = playwright_browser.new_context(viewport=VIEWPORT)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        yield page
        assert not errors, errors
    finally:
        context.close()


def _open_as_host(page: Any, base_url: str, game: dict[str, Any]) -> None:
    session = {"gameId": game["game_id"], "playerId": game["host_id"], "token": game["host_token"]}
    page.goto(base_url, wait_until="domcontentloaded")
    page.evaluate("s => localStorage.setItem('worldpeace.session', s)", json.dumps(session))
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector('#board [role="gridcell"]')


def _board_metrics(page: Any) -> dict[str, Any]:
    return page.evaluate(
        """() => {
            const b = document.getElementById('board'), w = document.getElementById('board-wrap');
            return {
                cell: parseFloat(getComputedStyle(b).getPropertyValue('--cell')),
                scrolls: w.scrollHeight > w.clientHeight + 1 || w.scrollWidth > w.clientWidth + 1,
                pageScrolls: document.documentElement.scrollHeight > window.innerHeight + 1,
                logOpen: document.getElementById('log-details').open,
            };
        }"""
    )


@pytest.mark.parametrize("n", [5, 15, 100])
def test_whole_board_fits_without_scrolling(game_page: Any, live_server: LiveServer, n: int) -> None:
    game = _started_game(live_server.base_url, n, 3)
    _open_as_host(game_page, live_server.base_url, game)
    m = _board_metrics(game_page)
    assert not m["scrolls"], f"{n}x{n} board should fit at {VIEWPORT}: {m}"
    assert not m["pageScrolls"], "game view should be one screen tall"
    assert 6 <= m["cell"] <= 72, m
    if n == 5:
        assert m["cell"] == 72, "small boards are capped, not blown up"
    assert m["logOpen"] is False, "game log starts collapsed"


def test_tile_menu_move_and_escape(game_page: Any, live_server: LiveServer) -> None:
    from playwright.sync_api import expect

    game = _started_game(live_server.base_url, 9, 2)
    _open_as_host(game_page, live_server.base_url, game)
    me = game["view"]["self_view"]["self_state"]
    occupied = {(p["x"], p["y"]) for p in game["view"]["players_public"] if p.get("x") is not None}
    tx, ty = next(
        (x, y)
        for x, y in ((me["x"] + 1, me["y"]), (me["x"] - 1, me["y"]), (me["x"], me["y"] + 1), (me["x"], me["y"] - 1))
        if 0 <= x < 9 and 0 <= y < 9 and (x, y) not in occupied
    )

    def cell(x: int, y: int) -> Any:
        return game_page.get_by_role("grid").get_by_role("row").nth(y).get_by_role("gridcell").nth(x)

    menu = game_page.get_by_role("dialog")

    # Own tile: Extend Range offered.
    cell(me["x"], me["y"]).click()
    expect(menu).to_be_visible()
    expect(menu.get_by_role("button", name=re.compile(r"extend range", re.I))).to_be_enabled()

    # Escape closes and returns focus to the tile.
    game_page.keyboard.press("Escape")
    expect(menu).to_be_hidden()
    assert game_page.evaluate("document.activeElement.getAttribute('data-x')") == str(me["x"])

    # Empty neighbour: Move here.
    cell(tx, ty).click()
    menu.get_by_role("button", name=re.compile(r"move here", re.I)).click()
    expect(cell(tx, ty)).to_have_attribute("aria-label", re.compile(r"Fit"))
    expect(menu).to_be_hidden()
    expect(game_page.locator("#stat-ap")).to_have_text("5")


def test_roster_entry_opens_player_menu(game_page: Any, live_server: LiveServer) -> None:
    from playwright.sync_api import expect

    game = _started_game(live_server.base_url, 30, 3)
    _open_as_host(game_page, live_server.base_url, game)
    game_page.get_by_role("button", name=re.compile(r"^Show Bot1")).click()
    menu = game_page.get_by_role("dialog")
    expect(menu).to_be_visible()
    expect(menu.get_by_role("heading")).to_contain_text("Bot1")
    expect(menu.get_by_role("button", name=re.compile(r"attack bot1", re.I))).to_be_visible()

    # Log is collapsed but can be opened on demand.
    log = game_page.locator("#log")
    expect(log).to_be_hidden()
    game_page.locator("#log-details summary").click()
    expect(log).to_be_visible()
