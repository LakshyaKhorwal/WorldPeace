# WorldPeace: self-hosted server

> **Just want to play?** Use the browser version: no install needed. See the
> [main README](../README.md) for the *Play now* link. This folder is the
> optional Python server, for people who prefer to run the game on their own
> computer or server (it adds saved games on disk and the optional email bot).

An online, host-authoritative multiplayer strategy wargame played on an
**n × n** square grid. It follows the school wargame shown in the two
reference videos ([`MMjpej5Bcpo`](https://www.youtube.com/watch?v=MMjpej5Bcpo) and
[`z3s3cQkxaTo`](https://www.youtube.com/watch?v=z3s3cQkxaTo)), which itself descends from
Luke Muscat's *Tank Turn Tactics*.

Each registered player picks a name and a **country avatar**, spawns on the
board with 3 hearts and a range of 3, and spends **action points (AP)** to
**move**, **attack**, **give AP** to someone in range, or **extend range**.
Every player gains 1 AP at the start of each session (daily by default;
the host can shorten the cooldown to as little as 1 minute). Eliminated
players form **The Jury** and can vote extra AP to a living player. The last
country standing wins. The full rules are in
[`docs/RULES_SPEC.md`](../docs/RULES_SPEC.md).

## How it is built

| Part | What it does |
|---|---|
| `src/worldpeace/engine.py`, `rules.py` | Game rules, range geometry and Fog of War. Runs only on the host. |
| `src/worldpeace/api.py` | REST API plus a WebSocket at `/api/games/{id}/ws` that pushes each player's view after every change. |
| `src/worldpeace/scheduler.py` | Grants the daily +1 AP and settles Jury votes at the host-set session time (UTC). |
| `src/worldpeace/storage.py` | SQLite persistence with an audit log, so a restarted host resumes every game. |
| `src/worldpeace/notifier.py` | Optional bot that emails a one-line summary when a player gains the session point. |
| `src/worldpeace/static/` | A thin browser client (plain HTML/CSS/JS, no build step) that only renders what the host sends. |

The browser does no rule checking. It sends a click to the host, the host
validates it, and every connected player gets the new state over the
WebSocket. Rejected moves come back as a readable message in the page's live
region.

### Plain-English module names

Some file names are short or technical, so each has a plain-English alias in
`src/worldpeace/`. The alias file contains no code of its own: importing it
gives you the original module itself, so both names always behave identically.
Use whichever you find easier.

| Original | Plain-English alias | What it is |
|---|---|---|
| `api.py` | `web_routes.py` | The web addresses the browser calls: create, join, act, vote, live updates |
| `app.py` | `server_setup.py` | Builds the server and wires the other parts together |
| `ws_hub.py` | `live_updates.py` | Pushes each player their personal view over a WebSocket |
| `storage.py` | `database.py` | Saves games to SQLite so they survive a restart |
| `notifier.py` | `email_bot.py` | The optional one-line session email |
| `scheduler.py` | `session_timer.py` | Runs each session: +1 AP, Jury votes, emails |
| `config.py` | `settings.py` | Reads the `WORLDPEACE_*` settings |
| `models.py` | `data_shapes.py` | Shapes of game data and of each player's view |
| `clock.py` | `game_clock.py` | Real clock, plus a fake one for tests |

`engine.py`, `rules.py` and `countries.py` already say what they are, so they
have no alias. For example, `from worldpeace.database import GameRepository`
and `from worldpeace.storage import GameRepository` give the same class.

### Who controls what

The **host** is whoever creates a game instance. The host does not have to
own this repository. The host also plays under exactly the same rules and
controls only these six things:

1. the maximum number of players,
2. approving or rejecting join requests,
3. the session time (UTC) and its cooldown: the gap between sessions, from
   1 minute up to 1 day (1 day = the classic daily session),
4. the starting action points each player receives,
5. the board size, from 5×5 up to 100×100 (or automatic, scaled from the
   player count),
6. when the game starts.

## Quick start (local)

You need Python 3.13+.

```bash
git clone https://github.com/LakshyaKhorwal/WorldPeace.git
cd WorldPeace/install
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m worldpeace
```

Open <http://127.0.0.1:8000>, fill in **Create a game**, and share the game
ID it shows. Other players open the same address, use **Join a game**, and
wait for you to approve them. Press **Start game** when everyone you want is
approved.

`python -m worldpeace --host 0.0.0.0 --port 8080` overrides the bind address
and port for one run.

## Hosting for other players

Everyone connects to one central host, so run the server somewhere the
players can reach:

- **On your own machine or LAN:** set `WORLDPEACE_HOST=0.0.0.0` and share
  `http://<your-ip>:8000`.
- **On a server or PaaS with Docker:**

  ```bash
  docker build -t worldpeace .
  docker run -p 8000:8000 -v worldpeace-data:/data worldpeace
  ```

  The image stores the SQLite database in the `/data` volume.
- **Behind a reverse proxy (HTTPS):** forward both normal HTTP and WebSocket
  upgrade requests to the server. The client uses `wss://` automatically when
  the page is served over HTTPS.

Run a single server process per database file. The host keeps one lock per
game, so all moves are applied in order.

## Configuration

All settings come from environment variables with the `WORLDPEACE_` prefix.
See [`.env.example`](.env.example) for a commented template. The server reads
the process environment only, so export the variables or pass them with
`docker run --env-file`.

| Variable | Default | Meaning |
|---|---|---|
| `WORLDPEACE_HOST` | `127.0.0.1` | Bind address. |
| `WORLDPEACE_PORT` | `8000` | Bind port. |
| `WORLDPEACE_DB_PATH` | `worldpeace.db` | SQLite database file. |
| `WORLDPEACE_SCHEDULER_POLL_SECONDS` | `5` | How often the session scheduler checks for a due session. |
| `WORLDPEACE_ENABLE_TEST_CLOCK` | `false` | Enables the `/_test/advance-session` hook used by tests. Keep it off in production. |
| `WORLDPEACE_CLOCK_MODE` | `system` | `system` or `simulated` (tests only). |
| `WORLDPEACE_EMAIL_MODE` | `disabled` | `disabled`, `outbox` (append JSON lines to a file) or `smtp`. |
| `WORLDPEACE_EMAIL_OUTBOX_PATH` | `worldpeace_outbox.jsonl` | Outbox file for `outbox` mode. |
| `WORLDPEACE_SMTP_HOST` / `WORLDPEACE_SMTP_PORT` | `127.0.0.1` / `1025` | SMTP server for `smtp` mode. |
| `WORLDPEACE_SMTP_USERNAME` / `WORLDPEACE_SMTP_PASSWORD` | unset | SMTP login, if your server needs one. |
| `WORLDPEACE_SMTP_FROM` | `worldpeace@localhost` | Sender address. |
| `WORLDPEACE_SMTP_USE_TLS` | `false` | Use STARTTLS. |

The email bot sends a single-line summary **only** when a living player who
gave an email address gains their point at the start of a new session. It
never sends on moves, attacks, gifts or eliminations.

## Accessibility

The interface is plain, semantic HTML. It has landmarks, labelled form
controls, and one polite live region that announces every result and host
rejection. The board is an ARIA `grid` of buttons, and each tile's label
names its coordinates and occupant (for example `Tile x 3, y 2: Ana (Norway),
within your range`). Press Tab to reach the board, use the arrow keys to move
between tiles, and press Enter or Space to act. Colours meet WCAG AA
contrast.

During a game the board fills the screen: tiles are scaled so the whole board
is visible at once (from about 6 px per tile on a 100 × 100 board up to 72 px
on a 5 × 5 board), with zoom buttons for a closer look. Click any tile to see
what you can do there (attack, give AP, move here, extend range), or pick a
player in the Players list to jump to them. The game log stays folded away
until you open it.

## Running the tests

```bash
pip install -r requirements-dev.txt
pip install -e .
python -m playwright install chromium   # or rely on an installed Chrome / Edge
python -m pytest
```

| Suite | Covers |
|---|---|
| `tests/unit` | Rules, grid scaling, every action and its rejections, the session economy and the zero-point rule, the Jury, Fog of War, the email bot. |
| `tests/integration` | Host-only controls, multi-client WebSocket sync, persistence across restarts. |
| `tests/load` | Concurrent session-start traffic across many connected players. |
| `tests/e2e` | Black-box tests against a real `python -m worldpeace` process. These include Playwright browser tests of every clickable action, keyboard-only play, axe-core WCAG 2 A/AA audits of the lobby and board, and a clean-checkout start-up test. |

The browser tests look for Playwright's Chromium first, then an installed
Chrome or Edge. Set `WORLDPEACE_E2E_BROWSER_PATH` or
`WORLDPEACE_E2E_BROWSER_CHANNEL` to choose a specific browser.

## Attribution and licence

WorldPeace is released under the [MIT License](../LICENSE). The origin and
licence of every third-party dependency and reference are recorded in
[`ATTRIBUTIONS.md`](../ATTRIBUTIONS.md).
