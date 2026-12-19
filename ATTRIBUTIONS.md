# Attributions and Code Origin Report

This file records the origin, author and licence of everything WorldPeace
uses but did not write itself. Its only job is to report. Clearing any
licensing questions with third parties is the repository owner's
responsibility, and the project team has not contacted any author or rights
holder.

## 1. Code origin statement

- All application code in `install/src/worldpeace/` (Python host server,
  rules engine, persistence, scheduler, notifier) and
  `install/src/worldpeace/static/` (HTML, CSS, JavaScript client) was written
  for this project. **No third-party source code was copied or adapted into
  it.**
- The browser-hosted version in `web/` (`engine.js`, `host.js`, `net.js`,
  `countries.js`, `app.js`, `index.html`, `styles.css`) was also written for
  this project. `engine.js` is a JavaScript port of this project's own Python
  rules engine, not of any third-party code.
- The test suites in `install/tests/` and `tests/web/` were also written for
  this project.
- Third-party code is used only as **unmodified dependencies**, listed below:
  Python packages installed from PyPI, and the PeerJS browser library that the
  game page loads from a CDN. None of their source is vendored into this
  repository.
- Country names and ISO 3166-1 alpha-2 codes in
  `install/src/worldpeace/countries.py` and `web/countries.js` are public
  reference facts. The flag emoji are Unicode regional-indicator sequences
  computed from those codes and are rendered by the viewer's system font. No
  flag images are shipped.

## 2. Game design references (rules only, no code or media)

The rules are re-implemented from the mechanics described in these videos.
No video, audio, images, text or code from them is included in the
repository.

| Reference | Creator | URL | Used for |
|---|---|---|---|
| "A wargame was held at my school. I knew what I had to accomplish" (`MMjpej5Bcpo`) | Trolligarch (YouTube) | https://www.youtube.com/watch?v=MMjpej5Bcpo | Primary ruleset: grid play, hearts, range, daily action point, the four actions, Fog of War, host playing as a country. |
| "A wargame was held at my school. My friends and I ran a spy network" (`z3s3cQkxaTo`) | Trolligarch (YouTube) | https://www.youtube.com/watch?v=z3s3cQkxaTo | Extend-range cost, AP loss on death, The Jury (3 votes = +1 AP), anytime spending. |
| "The Prototype that was Banned from Halfbrick" (*Tank Turn Tactics*) (`t9WMNuyjm4w`) | Luke Muscat / Halfbrick Studios | https://www.youtube.com/watch?v=t9WMNuyjm4w | Ancestor design cited by the videos above, used for background and rule reconciliation only. |

Videos remain subject to YouTube's Terms of Service and their creators'
copyright. WorldPeace does not embed or redistribute them.

## 3. Browser version (`web/`): library and services

| Component | Version | Author / operator | Source URL | Licence / terms |
|---|---|---|---|---|
| PeerJS (browser library) | 1.5.4, loaded unmodified from `cdn.jsdelivr.net` | Michelle Bu, Eric Zhang and the PeerJS contributors | https://github.com/peers/peerjs | MIT |
| PeerJS Cloud (connection broker at `0.peerjs.com`) | n/a | The PeerJS project | https://peerjs.com | Free public service; only introduces browsers to each other, game data does not pass through it |
| STUN / TURN servers in PeerJS's default configuration | n/a | Google (STUN) and the PeerJS project (TURN relay) | https://github.com/peers/peerjs | Used by the browser to find a network route; TURN relays traffic only when a direct connection is impossible |
| jsDelivr (CDN that serves the PeerJS file) | n/a | jsDelivr / Prospect One | https://www.jsdelivr.com | Free public CDN |
| GitHub Pages (hosting of the `web/` files) | n/a | GitHub, Inc. | https://pages.github.com | GitHub Terms of Service |

## 4. Python server runtime dependencies (`install/requirements.txt`, `install/pyproject.toml`)

| Package | Version range | Author / maintainer | Source URL | Licence |
|---|---|---|---|---|
| fastapi | >=0.115.0 | Sebastián Ramírez and contributors | https://github.com/fastapi/fastapi | MIT |
| uvicorn | >=0.30.0 | Tom Christie / Encode and contributors | https://github.com/Kludex/uvicorn | BSD-3-Clause |
| websockets | >=13.0 | Aymeric Augustin and contributors | https://github.com/python-websockets/websockets | BSD-3-Clause |
| pydantic | >=2.10.0 | Samuel Colvin and the Pydantic team | https://github.com/pydantic/pydantic | MIT |
| pydantic-settings | >=2.6.0 | Samuel Colvin and the Pydantic team | https://github.com/pydantic/pydantic-settings | MIT |
| APScheduler | >=3.10.4,<4.0 | Alex Grönholm | https://github.com/agronholm/apscheduler | MIT |

Transitive runtime packages pulled in by the above include starlette
(BSD-3-Clause, https://github.com/Kludex/starlette), pydantic-core (MIT,
https://github.com/pydantic/pydantic-core), anyio (MIT,
https://github.com/agronholm/anyio), h11 (MIT,
https://github.com/python-hyper/h11) and tzlocal (MIT,
https://github.com/regebro/tzlocal).

## 5. Development and test dependencies (`install/requirements-dev.txt`, `[dev]` extra)

| Package | Version range | Author / maintainer | Source URL | Licence |
|---|---|---|---|---|
| pytest | >=8.0 | Holger Krekel and the pytest-dev team | https://github.com/pytest-dev/pytest | MIT |
| pytest-asyncio | >=0.24.0 | pytest-dev team | https://github.com/pytest-dev/pytest-asyncio | Apache-2.0 |
| httpx | >=0.27.0 | Tom Christie / Encode and contributors | https://github.com/encode/httpx | BSD-3-Clause |
| setuptools | >=68.0 | Python Packaging Authority | https://github.com/pypa/setuptools | MIT |
| playwright | >=1.48.0 | Microsoft Corporation | https://github.com/microsoft/playwright-python | Apache-2.0 |
| axe-playwright-python | >=0.1.5 | Ruslan Iskov, Pamela Fox | https://github.com/pamelafox/axe-playwright-python | MIT |

`axe-playwright-python` ships an unmodified copy of **axe-core**
(Deque Systems, Inc., https://github.com/dequelabs/axe-core, licence
MPL-2.0). It is used only inside the test suite to run WCAG 2 A/AA audits
and is never served to players.

Playwright downloads its own browser builds (Chromium, under its BSD-style
licence) when you run `python -m playwright install`. The tests can also use
a Chrome or Edge browser that is already installed. No browser binaries are
committed to this repository.

## 6. Container base image (`install/Dockerfile`)

| Component | Source URL | Licence |
|---|---|---|
| `python:3.13-slim` Docker image | https://hub.docker.com/_/python | Python Software Foundation License (CPython). The Debian base packages carry their own licences. |
