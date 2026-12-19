# WorldPeace — Official Game Rules Specification

## 1. Overview & Provenance

**WorldPeace** is a host-authoritative, asynchronous online multiplayer strategy wargame played on a dynamically scaled $n \times n$ square matrix tilespace.

### Primary Reference Sources
- **Video 1:** *"A wargame was held at my school. I knew what I had to accomplish"* by **Trolligarch** (`https://www.youtube.com/watch?v=MMjpej5Bcpo`) — establishes the 14-player country-avatar grid, initial attributes (`3` hearts, default Euclidean range `R = 3`), daily `+1 AP` drop at `2200` hours, the 4 core actions (`Move`, `Attack`, `Give AP`, `Extend Range`), Fog of War, final-blow killer disclosure, AP stockpile destruction upon elimination, host-as-equal-player participation, and Last Player Standing victory.
- **Video 2:** *"A wargame was held at my school. My friends and I ran a spy network"* by **Trolligarch** (`https://www.youtube.com/watch?v=z3s3cQkxaTo`) — confirms `Extend Range` cost (`-2 AP`, expanding `R = 3 -> 4`), AP stockpile loss on death, 24/7 asynchronous spending, dead-player **The Jury** voting (`3 votes = +1 AP`), vote updating prior to tally lock, and prohibition on dead players receiving AP gifts.
- **Cited Ancestor Design:** *"The Prototype that was Banned from Halfbrick"* by **Luke Muscat** (Halfbrick Studios, *Tank Turn Tactics*, `https://www.youtube.com/watch?v=t9WMNuyjm4w`), cited in Trolligarch's Video 1 description (`FURTHER READING`) and `[01:09]`.

### R5 Attribution & Compliance Notice
All rules and domain logic in WorldPeace are implemented from scratch in Python based on the documented mechanics of the reference videos. Any third-party libraries or adapted utilities are explicitly recorded with source, author/URL, and license in the repository's dependency manifests and attribution ledger without external permission-seeking outreach.

---

## 2. Roles, Registration & Strict 5-Control Host Cap

### 2.1 Central Host & Equal-Player Principle (R1)
- All canonical game state, rule validation, range geometry, Fog-of-War projection, and session-tick accounting execute exclusively on the **central host** to minimize client-side computation.
- The **Host** acts as the game-instance anchor (not the repository owner) and **participates in the game as an ordinary player** with a country avatar, `3` hearts, starting range `3`, and the same Fog-of-War visibility and action-validation rules as every other player.
- Once the game starts (`ACTIVE`), the Host holds **zero** gameplay privileges, admin bypasses, or extra board visibility.

### 2.2 Strict Host Control Cap
The Host controls **only** these six parameters/triggers (all lobby-scoped):
1. **Player count cap** (`max_players >= 2`, default `14`).
2. **Approving or rejecting** player requests to join the lobby.
3. **Session timing:** the session start time (`session_time_utc`, default `22:00 UTC`) and its sub-setting, the **cooldown** (`session_cooldown_minutes`, integer `1..1440`, default `1440` = one day). See §4.1.
4. **Starting action points** allocated to each player at game start (`starting_points >= 0`, default `0`).
5. **Board size** (`board_size`, integer `5..100`, or `null` = automatic scaling per §3.1).
6. **Starting the game** (`start_game`, requiring at least `2` approved players including the Host).

Non-host callers attempting any host control are rejected with `UNAUTHORIZED_HOST`. Attempting lobby configuration, join requests, approvals, or start after the game leaves `LOBBY` is rejected with `GAME_ALREADY_STARTED`.

### 2.3 Player Registration & Country Avatars
- Each player (including the Host) registers with:
  - A **unique display name** (trimmed, case-insensitive uniqueness enforced across pending and approved participants; duplicates raise `DUPLICATE_NAME`).
  - A **distinct country avatar** chosen from the built-in catalog of `>= 40` countries (ISO 3166-1 alpha-2 code, display name, Unicode flag emoji; includes all 17 countries appearing in the reference videos: `GG`, `MN`, `KG`, `LK`, `AZ`, `NO`, `IS`, `MU`, `CH`, `SA`, `GB`, `VU`, `RO`, `BN`, `KM`, `LV`, `TD`). Duplicate or unknown codes raise `DUPLICATE_COUNTRY` / `INVALID_COUNTRY`.
  - An optional email address for the optional one-line session notification bot.
- Joining a lobby whose approved count has already reached `max_players` is rejected with `LOBBY_FULL`.

---

## 3. Dynamic $n \times n$ Grid & Spawning

### 3.1 Dynamic Matrix Scaling Formula (R2)
The board is always an $n \times n$ square matrix using 0-indexed integer coordinates $(x, y) \in \{0, \dots, n - 1\}^2$, where $n$ scales dynamically with the approved player count $P \ge 2$:

$$n = \max\!\left(5,\; \left\lceil \sqrt{16 \cdot P} \right\rceil\right)$$

This formula applies when the host leaves `board_size` unset (`null`). When the host sets `board_size` ($5 \le n \le 100$), that $n$ is used instead; starting is rejected with `INVALID_CONFIG` if $n^2 < P$.

Raising $P < 2$ raises `ValueError` (and starting a game with fewer than 2 approved players raises `RuleViolation("NOT_ENOUGH_PLAYERS")`).

| Approved Players ($P$) | $\sqrt{16 \cdot P}$ | Grid Size ($n \times n$) | Total Tiles ($n^2$) | Tiles / Player |
|---:|---:|---|---:|---:|
| 2 | 5.66 | $6 \times 6$ | 36 | 18.0 |
| 3 | 6.93 | $7 \times 7$ | 49 | 16.3 |
| 4 | 8.00 | $8 \times 8$ | 64 | 16.0 |
| 5 | 8.94 | $9 \times 9$ | 81 | 16.2 |
| 9 | 12.00 | $12 \times 12$ | 144 | 16.0 |
| **14** *(Reference videos)* | **14.97** | **$15 \times 15$** | **225** | **16.1** |
| 17 | 16.49 | $17 \times 17$ | 289 | 17.0 |
| 25 | 20.00 | $20 \times 20$ | 400 | 16.0 |
| 40 | 25.30 | $26 \times 26$ | 676 | 16.9 |

### 3.2 Random Unique Spawning
Upon `start_game`:
- Only `approved` players (including the Host) spawn onto the board; unapproved `pending` or `rejected` requests are excluded.
- Each of the $P$ players receives a uniformly sampled, mutually distinct coordinate `(x, y)` inside `[0, n - 1] × [0, n - 1]`.

---

## 4. Player Attributes & Euclidean Range Geometry

### 4.1 Initial Player Attributes
When the game starts, every spawned player begins with:
- `hearts = 3` (lives; eliminated when `hearts == 0`)
- `range = 3` (initial Euclidean vicinity radius)
- `ap = config.starting_points` (host-configured integer `>= 0`)
- `status = ALIVE`

### 4.2 Euclidean Disk Vicinity (`dx^2 + dy^2 <= R^2`)
A target at $(x_2, y_2)$ is within actor $(x_1, y_1)$'s vicinity of radius $R \ge 0$ if and only if:

$$(x_1 - x_2)^2 + (y_1 - y_2)^2 \le R^2$$

If $R < 0$, `in_vicinity` always returns `False`.

#### Boundary Examples Verified Against Videos 1 & 2
- **Default Range $R = 3$ ($dx^2 + dy^2 \le 9$, 29 tiles including self):**
  - **IN range:** `(0, 0)` ($0$), `(±3, 0)` & `(0, ±3)` ($9 \le 9$), `(±2, ±2)` ($8 \le 9$), `(±2, ±1)` & `(±1, ±2)` ($5 \le 9$).
  - **OUT of range:** `(±3, ±1)` & `(±1, ±3)` ($10 > 9$), `(±3, ±2)` ($13 > 9$), `(±4, 0)` ($16 > 9$).
- **Extended Range $R = 4$ ($dx^2 + dy^2 \le 16$, 49 tiles including self):**
  - **IN range:** `(±3, ±1)` ($10 \le 16$), `(±3, ±2)` ($13 \le 16$), `(±4, 0)` & `(0, ±4)` ($16 \le 16$).
  - **OUT of range:** `(±4, ±1)` ($17 > 16$), `(±3, ±3)` ($18 > 16$).

---

## 5. Action Economy & 24-Hour Session Cadence (R3)

1. **Game Start:** Every living spawned player receives `config.starting_points` AP (`>= 0`).
2. **Session Cadence:** At each scheduled session boundary, every **alive** player acquires **`+1 AP`** (uncapped). Boundaries lie at `session_time_utc + k × cooldown` for integer `k`, so the default 1440-minute cooldown gives one session per day at `session_time_utc`, and shorter cooldowns (minimum 1 minute) give a faster-paced game. The first boundary is the first one strictly after the game starts. Missed boundaries (e.g. server downtime) are caught up in order, each exactly once. Eliminated players remain at `0 AP`.
3. **Anytime Spending (24/7):** Players are never restricted to acting only at the session boundary; they may spend or gift AP at any time while the game is `ACTIVE`.
4. **Zero-Point Rule (R3):** Reaching `0 AP` does **not** eliminate or kick a player from the game. A player with `0 AP` remains `ALIVE` on their tile with their remaining hearts, can still be attacked, can still receive AP gifts from in-range allies (immediately regaining the ability to act), and receives `+1 AP` at the next 24-hour session tick. Any AP-spending action attempted without sufficient AP is rejected with `INSUFFICIENT_AP` and mutates no state.

---

## 6. The Four Core Clickable Actions

Every action requires `status == ACTIVE` (`GAME_NOT_ACTIVE` otherwise), an approved `ALIVE` actor (`ACTOR_DEAD` if eliminated), and sufficient AP (`INSUFFICIENT_AP` if `ap < cost`). All failures are atomic (zero state mutation).

| Action | Cost | Target Requirement | Preconditions & Error Codes | State Mutation |
|---|---|---|---|---|
| `move` | **1 AP** | `(target_x, target_y)` | 1 orthogonal step `|dx| + |dy| == 1`, in bounds `0 <= x,y < n`, tile not occupied by an alive player (`INVALID_MOVE`; `INVALID_ACTION` if coords missing). Moving onto a tile vacated by an eliminated player is legal. | `actor.ap -= 1`; `actor.(x, y) = (target_x, target_y)`. |
| `attack` | **1 AP** | `target_player_id` and/or `(target_x, target_y)` | Target exists (`UNKNOWN_TARGET`), is not actor (`SELF_TARGET`), is `ALIVE` (`TARGET_DEAD`), and `in_vicinity(actor, target, actor.range)` (`OUT_OF_RANGE`). | `actor.ap -= 1`; `target.hearts -= 1`. If `target.hearts == 0`, trigger Elimination (§7). |
| `give_ap` | **1 AP** | `target_player_id` and/or `(target_x, target_y)` | Target exists (`UNKNOWN_TARGET`), is not actor (`SELF_TARGET`), is `ALIVE` (`TARGET_DEAD`), and `in_vicinity(actor, target, actor.range)` (`OUT_OF_RANGE`). | `actor.ap -= 1`; `target.ap += 1` (strictly 1:1; supports multi-hop daisy-chaining in a single cycle). |
| `extend_range` | **2 AP** | Self (no target) | `actor.ap >= 2` (`INSUFFICIENT_AP` when `ap` is `0` or `1`). | `actor.ap -= 2`; `actor.range += 1` (stackable: `3 -> 4 -> 5 -> ...`). |

*(Note: When both `target_player_id` and `(target_x, target_y)` are supplied for `attack` or `give_ap`, they must refer to the same living occupant or `INVALID_ACTION` is raised.)*

---

## 7. Elimination, Stockpile Destruction & Victory

When an `attack` reduces a target's `hearts` from `1` to `0`:
1. **Elimination:** `target.status` becomes `ELIMINATED`; `target.x = None` and `target.y = None` (the board tile is immediately vacated and can subsequently be moved onto).
2. **AP Stockpile Destruction (No Looting):** All unspent AP held by the eliminated player is permanently destroyed (`target.ap = 0`). The killer receives `0` looted AP.
3. **Final-Blow Killer Disclosure:** Only the player who struck the **lethal final blow** is recorded as `killed_by_id` / `killed_by_name` and disclosed to the victim and the public elimination feed. Earlier non-lethal attackers remain anonymous.
4. **The Jury:** The eliminated player automatically becomes eligible to vote in **The Jury** (§9).
5. **Last Player Standing Victory:** If exactly `1` alive player remains (`alive_count == 1`), the game transitions immediately to `status = FINISHED` and sets `winner_id` to the last living player. Subsequent actions or jury votes raise `GAME_NOT_ACTIVE`.

---

## 8. Fog of War & Information Visibility

The central host enforces strict per-viewer Fog-of-War projection (`project_view(viewer_id)`) for **every** participant, including the Host:

| Information Category | Public Board (`players`, `eliminations`) | Private Viewer State (`self_state`, `private_notices`) |
|---|---|---|
| Grid size $n$, game status, session number | Visible to all | Visible |
| Alive players' names, country avatars, `(x, y)` coordinates | Visible to all | Visible |
| Eliminated players & final-blow killer (`killed_by`) | Visible to all | Visible |
| Player's **hearts**, **AP**, and **range** | **Hidden** (stripped from opponents) | Visible **only** for `viewer_id` |
| Non-lethal attack events & attacker identity | **Hidden** (`state_updated` only) | Victim learns damage taken (`from_player_id = None`); attacker unknown |
| `give_ap` transfers | **Hidden** (`state_updated` only) | Receiver gets `ap_received` notice with giver ID |
| `extend_range` upgrades | **Hidden** (`state_updated` only) | Visible **only** to actor via own `range` |
| Pending lobby join requests | Count public; list **Host-only** | Host sees pending queue |
| Individual Jury ballots | **Hidden** from public view | Juror sees own `jury_vote_target_id` |

---

## 9. Alliances & The Jury

### 9.1 Alliances
Alliances are informal social/diplomatic agreements coordinated outside or alongside the board; the engine imposes **no friendly-fire lock** or team restriction. Any living player may attack or betray any other living player within range.

### 9.2 The Jury (`3 votes = +1 AP`)
- **Eligibility:** Only `ELIMINATED` players may cast Jury votes (`JUROR_NOT_ELIMINATED` if a living player attempts to vote).
- **Ballot Rules:** During an `ACTIVE` game, each juror may cast one vote for any `ALIVE` player (`TARGET_DEAD` if targeting a dead player; `UNKNOWN_TARGET` if invalid) or pass `None` to abstain/clear their vote.
- **Updating Votes:** A juror may overwrite/change their vote at any time before the next 24-hour session tick; only their latest choice counts.
- **Session-Tick Resolution:** At `advance_session_tick`:
  - Ballots are tallied across **still-alive** candidates only (a candidate eliminated before the tick receives `0` base AP and `0` Jury bonus).
  - Every alive candidate with **`>= 3` votes** receives **`+1 AP` bonus** on top of the `+1 AP` session grant (`+2 AP` total).
  - The threshold is binary per candidate per session (`4` or `5` votes still awards `+1 AP` bonus, not `+2 AP`), and multiple distinct alive candidates may each earn `+1 AP` if each reaches `>= 3` votes.
  - If no candidate reaches `3` votes (e.g., `2–2` deadlock), `0` Jury bonus AP is awarded.
  - All Jury votes are cleared (`{}`) after resolution for the next session cycle.

---

## 10. Optional One-Line Session Email Summary Bot (R1)

- When enabled, the notification bot sends a **strictly single-line** (`"\n"`- and `"\r"`-free) email summary of the game **exclusively at the moment a living player completes acquiring a point at the start of a new 24-hour session**.
- It **never** sends emails on manual `give_ap` transfers, `attack` hits, `move`s, `extend_range`, zero-AP rejections, or eliminated players.

---

## 11. Rule Reconciliation Appendix (Reference Videos vs *Tank Turn Tactics* vs R1–R5)

| Rule Dimension | Luke Muscat (*Tank Turn Tactics*, `t9WMNuyjm4w`) | Reference Videos (`MMjpej5Bcpo`, `z3s3cQkxaTo`) | Requirements R1–R5 | Canonical WorldPeace Rule |
|---|---|---|---|---|
| **Board Size** | Fixed grid | Fixed $15 \times 15$ for 14 players | R2: Dynamic $n \times n$ matrix scaling with $P$ | $n = \max(5, \lceil \sqrt{16 \cdot P} \rceil)$ (produces $15 \times 15$ at $P = 14$); host may override with `board_size` $5..100$ |
| **Default Range** | $R = 2$ | $R = 3$ (Euclidean disk `dx^2+dy^2 <= 9`) | Faithful to videos | **$R = 3$** (`dx^2 + dy^2 <= R^2`) |
| **Extend Range Cost** | $3$ AP (generic variants) | $2$ AP (`+1` radius) | Faithful to videos | **`2` AP** (`R -> R + 1`) |
| **Heal Action** | Present in some variants | Not present (only Move, Attack, Give AP, Extend Range) | R2: 4 actions from videos | **No Heal action**; 4 actions only |
| **Move Distance** | 1 orthogonal tile (`1` AP) | 1 orthogonal tile (`1` AP) | R2: Move block in vicinity, faithful to videos | **1 orthogonal step** onto empty in-bounds cell (`1` AP) |
| **Starting AP** | Typically `0` until first tick | Day 1 `2200` `+1 AP` (effectively `0` pre-tick) | R1/R3: Host-configured `starting_points` | Host-configured `starting_points >= 0` at start + `+1 AP` / 24h |
| **Zero-AP Players** | Inactive until next drop | Remain on board, can receive gifts | R3: Active persistence, never kicked | Remain `ALIVE` on board; blocked from AP moves until AP `> 0` |
| **Host Role** | External moderator or player | Quinn hosts AND plays as Saudi Arabia | R1: Anchor + equal player + strict 5-control cap | Host plays under identical rules & Fog of War; 5 lobby controls only |
| **Jury Mechanic** | `3` votes = `+1 AP` | `3` votes = `+1 AP` at next session | R2: Voting rules from videos | Dead players vote; `>= 3` votes = `+1 AP` at 24h tick; votes reset |
| **Email Bot** | Not present | Not present | R1: Optional 1-line summary only on session-start point acquisition | Single-line summary emitted only when living player acquires session-start AP |

---

## 12. Clickable UI Mapping (R2, R4)

The browser client (`src/worldpeace/static/`) only renders the host's Fog-of-War view and forwards input. Every rule check above runs on the host.

| Rule / Control | How to perform it in the UI | Host endpoint |
|---|---|---|
| Register as host | **Create a game** form: name, country avatar, optional email, max players, starting action points, session time (UTC), session cooldown (minutes), board size (blank = auto) | `POST /api/games` |
| Request to join | **Join a game** form: game ID, name, country avatar, optional email | `POST /api/games/{id}/join` |
| Host controls 1, 3, 4, 5 | **Host controls → Game settings** (max players, starting points, session time and cooldown, board size) → *Save settings* | `PATCH /api/games/{id}/config` |
| Host control 2 | *Approve* / *Reject* on each join request | `POST /api/games/{id}/players/{pid}/decision` |
| Host control 6 | *Start game* | `POST /api/games/{id}/start` |
| `move` | Click an orthogonally adjacent empty tile → *Move here* (or *Move*, then the tile) | `POST /api/games/{id}/actions` |
| `attack` | Click a player's tile → *Attack …* (or *Attack*, then the tile) | same |
| `give_ap` | Click a player's tile → *Give AP to …* (or *Give AP*, then the tile) | same |
| `extend_range` | Click your own tile → *Extend Range*, or the *Extend Range* button (acts immediately) | same |
| Jury vote | **The Jury** panel (eliminated players only): pick a living player, then *Vote* or *Abstain* | `POST /api/games/{id}/jury-vote` |

- Action buttons are disabled when the player cannot afford them (`ap < cost`), is eliminated, or the game is not `ACTIVE`. A player at `0 AP` keeps their tile and stays in the roster, in line with the Zero-Point Rule (§5).
- Host rejections (for example `OUT_OF_RANGE`, `INVALID_MOVE`, `INSUFFICIENT_AP`) are announced in the page's single `aria-live="polite"` region and change nothing.
- **Board-first layout.** In a game the board fills the screen beside a narrow sidebar (status, actions, jury, game info, players, log), and only the sidebar scrolls. Tiles are sized so the whole `n × n` board fits the board area: between 6 px (large boards; boards over 60 tiles drop the gaps and use grid lines) and 72 px (small boards, so a 5 × 5 board is not blown up). Medium tiles show the flag only; small tiles show coloured markers (you: blue with a ring; others: amber), and the full description is in each tile's label and tooltip. *Zoom in* / *Zoom out* / *Fit board* scale the board; it scrolls only when zoomed, or on screens too small for 6 px tiles.
- **Tile menu.** Clicking a tile (or Enter/Space on it) with no action selected opens a small menu beside it listing what you can do there, with the reason when an option is unavailable (out of range, not enough points, not adjacent). Escape or *Close* dismisses it and returns focus to the tile. Selecting a player in the **Players** list opens the same menu on their tile.
- **Game log** is collapsed by default; open it on demand.
- The board is an ARIA `grid` of `n` rows × `n` `gridcell` buttons with a roving tab stop. Arrow keys move between tiles (clamped at the edges), Home/End jump within a row, Enter/Space acts on the focused tile (or opens its menu), and Escape closes the menu or cancels the selected action.
- Live updates arrive over `GET /api/games/{id}/ws?token=…` as `state_sync` frames with a strictly increasing `state_seq`. The client drops any frame older than the one it has already shown.

## 13. Browser-Hosted Version (GitHub Pages)

The game is published as a static site from `web/` and needs no server of its own. The rules above apply unchanged; only *where* the host runs differs.

- **The host's browser tab is the host.** `web/engine.js` is a port of the Python rules engine and runs only in the tab of the player who created the game. It validates every request, applies every rule, runs the session timer and keeps the authoritative state. Every other player's browser only renders the Fog-of-War view the host sends it (§12), and sends clicks as requests.
- **Connections.** Players' browsers connect to the host's tab peer-to-peer over WebRTC data channels (PeerJS). The game ID is the host's connection address; the invite link is the site address plus `#join=<game ID>`.
- **Same requests, same answers.** The host's tab answers the same operations as the Python server's REST API (§12) with the same error codes, so rejected actions are announced exactly as described above.
- **Persistence and pausing.** The host's tab saves the game in its browser (`localStorage`) after every change. While the host's tab is closed the game is paused: no requests are answered and no sessions run. When the host resumes the game, every missed session boundary is applied in order and exactly once, in batches, and players reconnect automatically.
- **One host tab.** A browser lets only one of its tabs host a given game at a time.
- **Email bot.** The optional session email (§10) needs a server to send mail, so it exists only in the self-hosted version in `install/`.
