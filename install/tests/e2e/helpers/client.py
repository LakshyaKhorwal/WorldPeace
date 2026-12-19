"""Opaque-box HTTP REST, WebSocket, and independent rule oracle helpers.

This module intentionally contains ZERO imports from ``worldpeace.*``.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
import websockets


def expected_grid_size(player_count: int) -> int:
    """Independent oracle for dynamic n x n grid scaling: max(5, ceil(sqrt(16 * P)))."""
    if player_count < 2:
        raise ValueError(f"player_count must be >= 2, got {player_count}")
    return max(5, math.ceil(math.sqrt(16 * player_count)))


def euclidean_distance_sq(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Return squared Euclidean distance between two grid coordinates."""
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def in_euclidean_vicinity(
    a: tuple[int, int],
    b: tuple[int, int],
    rng: int,
) -> bool:
    """Independent oracle for Euclidean disk vicinity: dx^2 + dy^2 <= rng^2."""
    if rng < 0:
        raise ValueError(f"rng must be >= 0, got {rng}")
    return euclidean_distance_sq(a, b) <= rng ** 2


_SENSITIVE_CREDENTIAL_KEYS = frozenset(
    {"token", "player_token", "host_token", "email", "host_email"}
)
_ALWAYS_FORBIDDEN_TOKEN_KEYS = frozenset({"token", "player_token", "host_token", "host_email"})
_PRIVATE_STAT_KEYS = frozenset(
    {"ap", "hearts", "lives", "range", "vicinity", "action_points"}
)
_VIEW_WRAPPER_HINT_KEYS = frozenset(
    {
        "self_state",
        "self",
        "players_public",
        "players",
        "grid",
        "board",
        "cells",
        "events",
        "recent_events",
        "public_events",
        "private_notices",
        "notices",
        "eliminations",
        "view",
    }
)
_EVENT_LIST_KEYS = (
    "events",
    "recent_events",
    "public_events",
    "private_notices",
    "notices",
)
_EVENT_DICT_KEYS = ("event", "last_event", "public_event")


def _canonical_key(key: str) -> str:
    """Normalize camelCase/PascalCase/kebab-case keys to lowercase snake_case."""
    s1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key)
    s2 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s1)
    return s2.replace("-", "_").lower()


def _first_present(d: dict[str, Any], candidates: tuple[str, ...]) -> Any:
    """Return the first non-None value matching *candidates* (exact or canonicalized)."""
    for candidate in candidates:
        if d.get(candidate) is not None:
            return d.get(candidate)
    norm_map = {_canonical_key(str(k)): v for k, v in d.items() if v is not None}
    for candidate in candidates:
        if candidate in norm_map:
            return norm_map[candidate]
    return None


def _looks_like_view_wrapper(candidate: dict[str, Any]) -> bool:
    """Return True when *candidate* represents a PlayerGameView wrapper rather than self_state."""
    return any(_canonical_key(str(key)) in _VIEW_WRAPPER_HINT_KEYS for key in candidate)


def _check_event_dict(
    ev: dict[str, Any],
    *,
    viewer_id: str,
    path: str,
    is_private_notice: bool = False,
) -> None:
    """Validate Fog-of-War rules on a single event or private_notice dictionary."""
    if is_private_notice:
        recipient_id = _first_present(ev, ("player_id", "recipient_id", "viewer_id"))
        if recipient_id is not None and recipient_id != viewer_id:
            raise AssertionError(
                f"Fog of War leak: {path} exposes private notice for {recipient_id!r} to {viewer_id!r}"
            )

    ev_type_raw = _first_present(ev, ("event_type", "type", "action_type", "kind"))
    ev_type = _canonical_key(ev_type_raw) if isinstance(ev_type_raw, str) else ev_type_raw
    actor_id = _first_present(
        ev, ("actor_id", "from_player_id", "attacker_id", "giver_id")
    )
    target_id = _first_present(
        ev, ("target_id", "target_player_id", "to_player_id", "victim_id")
    )
    is_lethal = bool(_first_present(ev, ("lethal", "is_lethal")))

    if (
        ev_type in {"attack", "damage_taken", "damage_received", "non_lethal_attack"}
        and not is_lethal
    ):
        if actor_id is not None and viewer_id != actor_id:
            raise AssertionError(
                f"Fog of War leak: {path} non-lethal {ev_type} exposes attacker {actor_id!r} to {viewer_id!r}"
            )

    if ev_type in {"give_ap", "ap_received", "ap_transfer"}:
        if is_private_notice and ev_type == "ap_received" and target_id is None:
            # Receiver's own private_notices item may omit target_id (viewer is the recipient).
            return
        if (actor_id is not None or target_id is not None) and viewer_id not in {actor_id, target_id}:
            raise AssertionError(
                f"Fog of War leak: {path} {ev_type} ({actor_id!r} -> {target_id!r}) exposed to third party {viewer_id!r}"
            )


def _walk_fow_node(
    node: Any,
    *,
    viewer_id: str,
    opponent_set: set[str],
    path: str,
    in_self_state: bool,
    allow_root_private_notices: bool,
) -> None:
    """Recursively verify Fog-of-War redaction across nested dicts and lists."""
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _walk_fow_node(
                item,
                viewer_id=viewer_id,
                opponent_set=opponent_set,
                path=f"{path}[{idx}]",
                in_self_state=in_self_state,
                allow_root_private_notices=False,
            )
        return

    if not isinstance(node, dict):
        return

    if in_self_state:
        node_id = _first_present(node, ("player_id", "id"))
        if (node_id is not None and node_id != viewer_id) or (node_id in opponent_set):
            in_self_state = False

    for key, val in node.items():
        key_str = key if isinstance(key, str) else str(key)
        norm_key = _canonical_key(key_str)
        child_path = f"{path}.{key_str}" if path else key_str

        # Unwrap nested PlayerGameView payloads (e.g., GET /api/games/{id}.self_view or WS/action .view)
        if not in_self_state and norm_key in {"view", "self_view"} and isinstance(val, dict):
            if norm_key == "view" or _looks_like_view_wrapper(val):
                _validate_view_root(
                    val,
                    viewer_id=viewer_id,
                    opponent_set=opponent_set,
                    path=child_path,
                )
                continue

        # Viewer's own self_state (or legacy flat self_view holding self_state fields)
        if not in_self_state and norm_key in {"self_state", "self", "self_view"}:
            if val is None:
                continue
            if isinstance(val, dict):
                self_id = _first_present(val, ("player_id", "id"))
                if self_id is not None and self_id != viewer_id:
                    raise AssertionError(
                        f"Fog of War leak: {child_path} belongs to {self_id!r}, expected {viewer_id!r}"
                    )
                if self_id in opponent_set:
                    raise AssertionError(
                        f"Fog of War leak: {child_path} exposes opponent {self_id!r}"
                    )
                _walk_fow_node(
                    val,
                    viewer_id=viewer_id,
                    opponent_set=opponent_set,
                    path=child_path,
                    in_self_state=True,
                    allow_root_private_notices=False,
                )
                continue

        if norm_key in _SENSITIVE_CREDENTIAL_KEYS and val is not None:
            if not in_self_state or norm_key in _ALWAYS_FORBIDDEN_TOKEN_KEYS:
                raise AssertionError(
                    f"Fog of War / credential leak: {child_path} exposes {key!r}"
                )

        if not in_self_state:
            if norm_key in _PRIVATE_STAT_KEYS and val is not None:
                raise AssertionError(
                    f"Fog of War leak: {child_path} exposes private stat {key!r}={val!r}"
                )
            if norm_key == "private_notices" and val is not None and not allow_root_private_notices:
                raise AssertionError(
                    f"Fog of War leak: {child_path} exposes private_notices outside viewer root"
                )

        if norm_key in _EVENT_DICT_KEYS and isinstance(val, dict):
            _check_event_dict(
                val,
                viewer_id=viewer_id,
                path=child_path,
                is_private_notice=False,
            )
        elif norm_key in _EVENT_LIST_KEYS and isinstance(val, list):
            is_notice = norm_key in {"private_notices", "notices"}
            for idx, ev in enumerate(val):
                if isinstance(ev, dict):
                    _check_event_dict(
                        ev,
                        viewer_id=viewer_id,
                        path=f"{child_path}[{idx}]",
                        is_private_notice=is_notice,
                    )

        child_in_self_state = in_self_state
        if in_self_state and isinstance(val, dict):
            sub_id = _first_present(val, ("player_id", "id"))
            if (sub_id is not None and sub_id != viewer_id) or (sub_id in opponent_set):
                child_in_self_state = False

        _walk_fow_node(
            val,
            viewer_id=viewer_id,
            opponent_set=opponent_set,
            path=child_path,
            in_self_state=child_in_self_state,
            allow_root_private_notices=False,
        )


def _validate_view_root(
    view: dict[str, Any],
    *,
    viewer_id: str,
    opponent_set: set[str],
    path: str,
) -> None:
    """Validate a view root (top-level or nested view/self_view wrapper)."""
    _walk_fow_node(
        view,
        viewer_id=viewer_id,
        opponent_set=opponent_set,
        path=path,
        in_self_state=False,
        allow_root_private_notices=True,
    )


def assert_fog_of_war_redacted(
    view_payload: dict[str, Any],
    viewer_id: str,
    known_opponent_ids: Sequence[str] | None = None,
) -> None:
    """Verify server-side Fog of War projection strips private opponent fields."""
    if not isinstance(view_payload, dict):
        raise AssertionError(f"Expected dict view_payload, got {type(view_payload).__name__}")

    opponent_set = set(known_opponent_ids or ())
    opponent_set.discard(viewer_id)

    _validate_view_root(
        view_payload,
        viewer_id=viewer_id,
        opponent_set=opponent_set,
        path="",
    )


class ApiClient:
    """Strictly opaque-box HTTP client for WorldPeace.

    Never stores a default or hidden player/host token; callers must pass
    explicit credentials to every authenticated endpoint.
    """

    def __init__(self, base_url: str, timeout_s: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s)

    def __enter__(self) -> ApiClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    @staticmethod
    def _auth_headers(token: str | None) -> dict[str, str]:
        if token is None:
            return {}
        # HTTP (RFC 9110 5.5) strips leading/trailing whitespace from field
        # values and httpx refuses to send them, so a whitespace-only token
        # reaches the host as an empty header value.
        return {"X-Player-Token": token.strip()}

    def health(self) -> httpx.Response:
        return self._client.get("/api/health")

    def countries(self) -> httpx.Response:
        return self._client.get("/api/countries")

    def create_game(
        self,
        host_name: str,
        host_country: str,
        *,
        host_email: str | None = None,
        max_players: int | None = None,
        session_time_utc: str | None = None,
        starting_points: int | None = None,
    ) -> httpx.Response:
        payload: dict[str, Any] = {
            "host_name": host_name,
            "host_country": host_country,
        }
        if host_email is not None:
            payload["host_email"] = host_email
        if max_players is not None:
            payload["max_players"] = max_players
        if session_time_utc is not None:
            payload["session_time_utc"] = session_time_utc
        if starting_points is not None:
            payload["starting_points"] = starting_points
        return self._client.post("/api/games", json=payload)

    def get_game(self, game_id: str, token: str | None = None) -> httpx.Response:
        return self._client.get(
            f"/api/games/{game_id}",
            headers=self._auth_headers(token),
        )

    def join_game(
        self,
        game_id: str,
        player_name: str,
        country_code: str,
        email: str | None = None,
    ) -> httpx.Response:
        payload: dict[str, Any] = {
            "player_name": player_name,
            "country_code": country_code,
        }
        if email is not None:
            payload["email"] = email
        return self._client.post(f"/api/games/{game_id}/join", json=payload)

    def update_config(
        self,
        game_id: str,
        host_token: str,
        *,
        max_players: int | None = None,
        session_time_utc: str | None = None,
        starting_points: int | None = None,
    ) -> httpx.Response:
        payload: dict[str, Any] = {}
        if max_players is not None:
            payload["max_players"] = max_players
        if session_time_utc is not None:
            payload["session_time_utc"] = session_time_utc
        if starting_points is not None:
            payload["starting_points"] = starting_points
        return self._client.patch(
            f"/api/games/{game_id}/config",
            json=payload,
            headers=self._auth_headers(host_token),
        )

    def decide_player(
        self,
        game_id: str,
        host_token: str,
        player_id: str,
        approved: bool,
    ) -> httpx.Response:
        return self._client.post(
            f"/api/games/{game_id}/players/{player_id}/decision",
            json={"approved": approved},
            headers=self._auth_headers(host_token),
        )

    def start_game(self, game_id: str, host_token: str) -> httpx.Response:
        return self._client.post(
            f"/api/games/{game_id}/start",
            headers=self._auth_headers(host_token),
        )

    def act(
        self,
        game_id: str,
        token: str,
        action_type: str,
        *,
        target_x: int | None = None,
        target_y: int | None = None,
        target_player_id: str | None = None,
    ) -> httpx.Response:
        payload: dict[str, Any] = {"action_type": action_type}
        if target_x is not None:
            payload["target_x"] = target_x
        if target_y is not None:
            payload["target_y"] = target_y
        if target_player_id is not None:
            payload["target_player_id"] = target_player_id
        return self._client.post(
            f"/api/games/{game_id}/actions",
            json=payload,
            headers=self._auth_headers(token),
        )

    def jury_vote(
        self,
        game_id: str,
        token: str,
        candidate_id: str | None,
    ) -> httpx.Response:
        return self._client.post(
            f"/api/games/{game_id}/jury-vote",
            json={"candidate_id": candidate_id},
            headers=self._auth_headers(token),
        )

    def advance_session(
        self,
        game_id: str,
        host_token: str | None = None,
    ) -> httpx.Response:
        return self._client.post(
            f"/api/games/{game_id}/_test/advance-session",
            headers=self._auth_headers(host_token),
        )


class WsSession:
    """Async WebSocket client wrapper for ``WS /api/games/{game_id}/ws``."""

    def __init__(self, ws_base_url: str, game_id: str, token: str) -> None:
        self.url = f"{ws_base_url.rstrip('/')}/api/games/{game_id}/ws?token={token}"
        self.messages: list[dict[str, Any]] = []
        self._conn: Any = None

    async def __aenter__(self) -> WsSession:
        self._conn = await websockets.connect(self.url)
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def recv_json(self, timeout_s: float = 5.0) -> dict[str, Any]:
        if self._conn is None:
            raise RuntimeError("WsSession is not connected.")
        raw = await asyncio.wait_for(self._conn.recv(), timeout=timeout_s)
        msg = json.loads(raw)
        self.messages.append(msg)
        return msg

    async def recv_until(
        self,
        predicate: Callable[[dict[str, Any]], bool],
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for matching WS message after {timeout_s:.1f}s; "
                    f"received {len(self.messages)} messages."
                )
            msg = await self.recv_json(timeout_s=remaining)
            if predicate(msg):
                return msg

    async def send_json(self, payload: dict[str, Any]) -> None:
        if self._conn is None:
            raise RuntimeError("WsSession is not connected.")
        await self._conn.send(json.dumps(payload))

    async def send_action(
        self,
        action_type: str,
        *,
        target_x: int | None = None,
        target_y: int | None = None,
        target_player_id: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {"type": "action", "action_type": action_type}
        if target_x is not None:
            payload["target_x"] = target_x
        if target_y is not None:
            payload["target_y"] = target_y
        if target_player_id is not None:
            payload["target_player_id"] = target_player_id
        await self.send_json(payload)

    async def send_jury_vote(self, candidate_id: str | None) -> None:
        await self.send_json({"type": "jury_vote", "candidate_id": candidate_id})

    async def drain(self, timeout_s: float = 0.2) -> list[dict[str, Any]]:
        drained: list[dict[str, Any]] = []
        while True:
            try:
                msg = await self.recv_json(timeout_s=timeout_s)
                drained.append(msg)
            except (TimeoutError, websockets.exceptions.ConnectionClosedOK):
                break
        return drained


@dataclass(frozen=True, slots=True)
class PlayerCreds:
    """Registered player identity and bearer token."""

    player_id: str
    token: str
    name: str
    country_code: str
    is_host: bool
    email: str | None = None


@dataclass
class ActiveGameSetup:
    """Result of creating, populating, approving, and starting an active game."""

    game_id: str
    invite_code: str
    grid_size: int
    host: PlayerCreds
    players: list[PlayerCreds] = field(default_factory=list)
    views: dict[str, dict[str, Any]] = field(default_factory=dict)


def setup_active_game(
    client: ApiClient,
    player_count: int = 2,
    *,
    starting_points: int = 3,
    max_players: int | None = None,
    session_time_utc: str | None = None,
    host_email: str | None = None,
    player_emails: Sequence[str | None] | None = None,
) -> ActiveGameSetup:
    """Create a game, register & approve ``player_count`` distinct players, and start it."""
    if player_count < 2:
        raise ValueError(f"player_count must be >= 2, got {player_count}")

    countries_resp = client.countries()
    if countries_resp.status_code != 200:
        raise AssertionError(
            f"GET /api/countries failed ({countries_resp.status_code}): {countries_resp.text}"
        )
    countries_list = countries_resp.json().get("countries", [])
    if len(countries_list) < player_count:
        raise AssertionError(
            f"Need at least {player_count} countries, got {len(countries_list)}"
        )

    selected_codes = [c["code"] for c in countries_list[:player_count]]
    effective_max = max_players if max_players is not None else max(player_count, 2)

    create_resp = client.create_game(
        host_name="HostPlayer",
        host_country=selected_codes[0],
        host_email=host_email,
        max_players=effective_max,
        session_time_utc=session_time_utc,
        starting_points=starting_points,
    )
    if create_resp.status_code != 201:
        raise AssertionError(
            f"POST /api/games failed ({create_resp.status_code}): {create_resp.text}"
        )
    created = create_resp.json()
    game_id = created["game_id"]
    host = PlayerCreds(
        player_id=created["host_id"],
        token=created["host_token"],
        name="HostPlayer",
        country_code=selected_codes[0],
        is_host=True,
        email=host_email,
    )
    players: list[PlayerCreds] = [host]

    for idx in range(1, player_count):
        p_email = (
            player_emails[idx - 1]
            if player_emails is not None and idx - 1 < len(player_emails)
            else None
        )
        p_name = f"Player{idx + 1}"
        join_resp = client.join_game(
            game_id,
            player_name=p_name,
            country_code=selected_codes[idx],
            email=p_email,
        )
        if join_resp.status_code != 202:
            raise AssertionError(
                f"POST /api/games/{game_id}/join failed ({join_resp.status_code}): {join_resp.text}"
            )
        joined = join_resp.json()
        p_id = joined["player_id"]
        p_token = joined["player_token"]

        decide_resp = client.decide_player(
            game_id,
            host_token=host.token,
            player_id=p_id,
            approved=True,
        )
        if decide_resp.status_code != 200:
            raise AssertionError(
                f"Approve player failed ({decide_resp.status_code}): {decide_resp.text}"
            )

        players.append(
            PlayerCreds(
                player_id=p_id,
                token=p_token,
                name=p_name,
                country_code=selected_codes[idx],
                is_host=False,
                email=p_email,
            )
        )

    start_resp = client.start_game(game_id, host_token=host.token)
    if start_resp.status_code != 200:
        raise AssertionError(
            f"POST /api/games/{game_id}/start failed ({start_resp.status_code}): {start_resp.text}"
        )

    views: dict[str, dict[str, Any]] = {}
    grid_size = 0
    for player in players:
        view_resp = client.get_game(game_id, token=player.token)
        if view_resp.status_code != 200:
            raise AssertionError(
                f"GET /api/games/{game_id} failed ({view_resp.status_code}): {view_resp.text}"
            )
        body = view_resp.json()
        views[player.player_id] = body
        grid_size = int(body["grid_size"])

    return ActiveGameSetup(
        game_id=game_id,
        invite_code=created.get("invite_code", game_id),
        grid_size=grid_size,
        host=host,
        players=players,
        views=views,
    )
