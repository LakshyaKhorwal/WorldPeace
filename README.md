made with a lot of help from Claude :(

# WorldPeace

A multiplayer strategy wargame on an **n × n** grid, played in the browser.
Pick a name and a country, spend action points to move, attack, gift points
or extend your range, and be the last country standing.

## ▶ Play now

**<https://lakshyakhorwal.github.io/WorldPeace/>**

Nothing to install method- and no account needed; it runs in  browser.
Host from a computer if you can, because phones pause tabs that are in the
background, and a paused host tab pauses the game.

### Keep the host's tab open

The host's browser tab *is* the game server: it checks every move and sends
each player only what they are allowed to see. While that tab is open, the
game runs. When it is closed, the game pauses for everyone. When the host opens
the site again and presses **Resume**, the game continues, and any sessions
that were missed are added up. Players reconnect automatically.

The game is saved in the host's browser. Clearing that browser's site data
deletes it.

## The rules

you can just watch https://www.youtube.com/watch?v=MMjpej5Bcpo

Each player starts with 3 hearts, a range of 3 tiles and the number of action
points the host chose. Moving one step, attacking and giving a point each cost
1 action point; extending your range by one tile costs 2. Three hits eliminate
a player. Only the final blow is revealed, and an eliminated player's points are
lost.

The host also plays under exactly the same rules, and controls only the
player limit, join approvals, the session time and cooldown, the starting
points, the board size (5×5 to 100×100, or automatic), and when the game
starts.

## How it works

| Part | Where | What it does |
|---|---|---|
| Game page | [`web/`](web/) | Published to GitHub Pages. Plain HTML, CSS and JavaScript, with no build step. |
| Game engine | [`web/engine.js`](web/engine.js) | The rules. It runs only in the host's tab. |
| Host | [`web/host.js`](web/host.js) | Turns the host's tab into the game server: it answers players, runs the session timer and saves the game. |
| Connections | [`web/net.js`](web/net.js) | Connects players' browsers directly to the host's browser through WebRTC ([PeerJS](https://peerjs.com)). |
| Self-hosted server | [`install/`](install/) | Optional Python version that you run yourself (see below). |
| Tests | [`tests/web/`](tests/web/), [`install/tests/`](install/tests/) | Automated tests for both versions. |

The free PeerJS service only introduces the browsers to each other. After
that, game messages go directly between the host and each player. On some
strict networks (for example some school or office Wi-Fi), a direct
connection is not possible, and PeerJS falls back to a relay.

## Run it on your own computer (optional)

If you would rather host the game yourself instead of from a browser tab, the
[`install/`](install/) folder holds the self-hosted Python server. It keeps
games on disk, keeps running sessions even when no browser is open, and
includes the optional email bot. See [`install/README.md`](install/README.md)
for setup.

To try the browser version locally, serve the `web/` folder with any static
file server, for example `python -m http.server 8090 --directory web`, then
open <http://127.0.0.1:8090/>. Add `?net=local` to the address to play
between tabs of the same browser without the internet.

## Tests

```bash
pip install pytest playwright axe-playwright-python
python -m playwright install chromium
python -m pytest tests/web           # browser version
cd install && python -m pytest       # self-hosted server (see install/README.md)
```

## Licence and attribution

Released under the [MIT License](LICENSE). Every dependency and reference is
recorded in [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md).
