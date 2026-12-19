"""FastAPI REST and WebSocket routes for the authoritative WorldPeace host."""

from __future__ import annotations

import json
from datetime import time
from typing import Any

from fastapi import APIRouter, FastAPI, Header, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from worldpeace.clock import Clock
from worldpeace.config import Settings
from worldpeace.countries import list_countries
from worldpeace.engine import GameEngine
from worldpeace.models import (
    ActionCommand,
    ActionType,
    EliminationRecord,
    MAX_SESSION_COOLDOWN_MINUTES,
    GameConfig,
    GameStatus,
    PlayerGameView,
    PlayerStatus,
    PublicPlayerView,
    RuleViolation,
)
from worldpeace.notifier import _has_control_or_line_sep, _normalize_single_recipient
from worldpeace.scheduler import SessionScheduler
from worldpeace.storage import (
    AuditEventInput,
    ConcurrencyConflictError,
    GameNotFoundError,
    GameRepository,
)
from worldpeace.ws_hub import WebSocketHub

router = APIRouter(prefix="/api")


class _ApiError(Exception):
    """Structured API error carrying HTTP status and machine-readable code."""

    def __init__(self, status_code: int, code: str, detail: str) -> None:
        self.status_code = status_code
        self.code = code
        self.detail = detail
        super().__init__(detail)


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid for an integer field.")
    return value


def _validate_optional_email(raw: str | None) -> str | None:
    if raw is None:
        return None
    if _has_control_or_line_sep(raw):
        raise RuleViolation(
            "INVALID_EMAIL",
            "Email address must not contain control or line-separator characters.",
        )
    if not raw.strip():
        return None
    try:
        return _normalize_single_recipient(raw)
    except ValueError as exc:
        raise RuleViolation("INVALID_EMAIL", str(exc)) from exc


def _status_for_rule_violation(code: str) -> int:
    if code in ("UNAUTHORIZED_HOST", "PLAYER_NOT_APPROVED"):
        return 403
    if code == "GAME_NOT_FOUND":
        return 404
    if code in (
        "GAME_ALREADY_STARTED",
        "LOBBY_FULL",
        "DUPLICATE_NAME",
        "DUPLICATE_COUNTRY",
        "GAME_NOT_ACTIVE",
    ):
        return 409
    return 400


def register_exception_handlers(app: FastAPI) -> None:
    """Register canonical JSON error handlers on the FastAPI application."""

    @app.exception_handler(_ApiError)
    async def _handle_api_error(_request: Request, exc: _ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "detail": exc.detail},
        )

    @app.exception_handler(RuleViolation)
    async def _handle_rule_violation(_request: Request, exc: RuleViolation) -> JSONResponse:
        return JSONResponse(
            status_code=_status_for_rule_violation(exc.code),
            content={"code": exc.code, "detail": exc.message},
        )

    @app.exception_handler(GameNotFoundError)
    async def _handle_game_not_found(_request: Request, exc: GameNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"code": "GAME_NOT_FOUND", "detail": str(exc)},
        )

    @app.exception_handler(ConcurrencyConflictError)
    async def _handle_concurrency_conflict(
        _request: Request,
        exc: ConcurrencyConflictError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={"code": "CONCURRENCY_CONFLICT", "detail": str(exc)},
        )


class CreateGameRequest(BaseModel):
    """Payload for POST /api/games."""

    model_config = ConfigDict(extra="forbid")

    host_name: str
    host_country: str
    host_email: str | None = None
    max_players: int = 14
    session_time_utc: time | str = time(22, 0)
    starting_points: int = 0
    board_size: int | None = None
    session_cooldown_minutes: int = MAX_SESSION_COOLDOWN_MINUTES

    @field_validator("max_players", "starting_points", "session_cooldown_minutes", mode="before")
    @classmethod
    def _no_bool_ints(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("board_size", mode="before")
    @classmethod
    def _no_bool_board(cls, value: Any) -> Any:
        return None if value is None else _reject_bool(value)


class JoinGameRequest(BaseModel):
    """Payload for POST /api/games/{game_id}/join."""

    model_config = ConfigDict(extra="forbid")

    player_name: str
    country_code: str
    email: str | None = None


class UpdateConfigRequest(BaseModel):
    """Payload for PATCH /api/games/{game_id}/config (strictly scoped to host controls 1, 3, 4)."""

    model_config = ConfigDict(extra="forbid")

    max_players: int | None = None
    session_time_utc: time | str | None = None
    starting_points: int | None = None
    # Send null to switch back to auto-scaling; omit to leave unchanged.
    board_size: int | None = None
    session_cooldown_minutes: int | None = None

    @field_validator(
        "max_players", "starting_points", "board_size", "session_cooldown_minutes", mode="before"
    )
    @classmethod
    def _no_bool_ints(cls, value: Any) -> Any:
        if value is None:
            return None
        return _reject_bool(value)


class JoinDecisionRequest(BaseModel):
    """Payload for POST /api/games/{game_id}/players/{player_id}/decision."""

    model_config = ConfigDict(extra="forbid")

    approved: bool


class ActionRequest(BaseModel):
    """Payload for POST /api/games/{game_id}/actions and WS action messages."""

    model_config = ConfigDict(extra="forbid")

    action_type: ActionType
    target_x: int | None = None
    target_y: int | None = None
    target_player_id: str | None = None

    @field_validator("target_x", "target_y", mode="before")
    @classmethod
    def _no_bool_coords(cls, value: Any) -> Any:
        if value is None:
            return None
        return _reject_bool(value)


class JuryVoteRequest(BaseModel):
    """Payload for POST /api/games/{game_id}/jury-vote and WS jury_vote messages."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str | None = None


class GameStateResponse(BaseModel):
    """Response for GET /api/games/{game_id} (never exposes top-level pending_requests)."""

    game_id: str
    status: GameStatus
    state_seq: int
    grid_size: int | None = None
    config: GameConfig
    players_public: list[PublicPlayerView]
    pending_requests_count: int
    eliminations: list[EliminationRecord]
    winner_id: str | None = None
    jury_member_count: int
    session_number: int
    self_view: PlayerGameView | None = None


def _get_deps(
    request_or_ws: Request | WebSocket,
) -> tuple[Settings, Clock, GameRepository, WebSocketHub, SessionScheduler]:
    state = request_or_ws.app.state
    return (
        state.settings,
        state.clock,
        state.repo,
        state.hub,
        state.scheduler,
    )


def _require_game(repo: GameRepository, game_id: str) -> GameEngine:
    engine = repo.load_game(game_id)
    if engine is None:
        raise RuleViolation("GAME_NOT_FOUND", f"Unknown game {game_id!r}.")
    return engine


def _require_actor(engine: GameEngine, token_header: str | None) -> str:
    if token_header is None or not token_header.strip():
        raise _ApiError(401, "MISSING_TOKEN", "X-Player-Token header is required.")
    actor_id = engine.authenticate(token_header.strip())
    if actor_id is None:
        raise _ApiError(401, "INVALID_TOKEN", "Invalid player token for this game.")
    return actor_id


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.get("/countries")
async def countries() -> dict[str, list[dict[str, str]]]:
    """Return the canonical catalog of selectable country avatars."""
    return {"countries": [country.model_dump() for country in list_countries()]}


@router.post("/games", status_code=201)
async def create_game(body: CreateGameRequest, request: Request) -> dict[str, Any]:
    """Create a new game lobby and register the host as an equal approved player."""
    _, clock, repo, _, _ = _get_deps(request)
    clean_email = _validate_optional_email(body.host_email)
    try:
        config = GameConfig(
            max_players=body.max_players,
            session_time_utc=body.session_time_utc,
            starting_points=body.starting_points,
            board_size=body.board_size,
            session_cooldown_minutes=body.session_cooldown_minutes,
        )
    except ValidationError as exc:
        raise RuleViolation("INVALID_CONFIG", f"Invalid game configuration: {exc}") from exc

    engine, host_id, host_token = GameEngine.create_game(
        body.host_name,
        body.host_country,
        host_email=clean_email,
        config=config,
        clock=clock,
    )
    repo.create_game(
        engine,
        audit_event=AuditEventInput(
            event_type="game_created",
            actor_id=host_id,
            payload={"config": config.model_dump(mode="json")},
        ),
    )
    host_view = engine.project_view(host_id)
    return {
        "game_id": engine.game_id,
        "host_id": host_id,
        "host_token": host_token,
        "invite_code": engine.game_id,
        "state": host_view.model_dump(mode="json"),
    }


@router.get("/games/{game_id}", response_model=GameStateResponse)
async def get_game(
    game_id: str,
    request: Request,
    x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
) -> GameStateResponse:
    """Return public game state plus role-scoped Fog-of-War self_view when authenticated."""
    _, _, repo, hub, _ = _get_deps(request)
    async with hub.lock_for(game_id):
        engine = _require_game(repo, game_id)
        self_view: PlayerGameView | None = None
        if x_player_token is not None and x_player_token.strip():
            viewer_id = engine.authenticate(x_player_token.strip())
            if viewer_id is None:
                raise _ApiError(401, "INVALID_TOKEN", "Invalid player token for this game.")
            self_view = engine.project_view(viewer_id)

        public_view = engine.project_view(None)
        return GameStateResponse(
            game_id=public_view.game_id,
            status=public_view.status,
            state_seq=public_view.state_seq,
            grid_size=public_view.grid_size,
            config=public_view.config,
            players_public=public_view.players,
            pending_requests_count=public_view.pending_requests_count,
            eliminations=public_view.eliminations,
            winner_id=public_view.winner_id,
            jury_member_count=public_view.jury_member_count,
            session_number=public_view.session_number,
            self_view=self_view,
        )


@router.post("/games/{game_id}/join", status_code=202)
async def join_game(
    game_id: str,
    body: JoinGameRequest,
    request: Request,
) -> dict[str, str]:
    """Submit a player join request into the game's host approval queue."""
    _, _, repo, hub, _ = _get_deps(request)
    async with hub.lock_for(game_id):
        engine = _require_game(repo, game_id)
        clean_email = _validate_optional_email(body.email)
        prev_seq = engine.state_seq
        player_id, player_token = engine.request_join(
            body.player_name,
            body.country_code,
            email=clean_email,
        )
        repo.save_game(
            engine,
            expected_seq=prev_seq,
            audit_event=AuditEventInput(
                event_type="player_join_requested",
                actor_id=player_id,
            ),
        )
        await hub.broadcast_engine(
            engine,
            event={"type": "player_joined", "player_id": player_id},
        )
    return {
        "player_id": player_id,
        "player_token": player_token,
        "status": PlayerStatus.PENDING.value,
    }


@router.patch("/games/{game_id}/config")
async def update_config(
    game_id: str,
    body: UpdateConfigRequest,
    request: Request,
    x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
) -> dict[str, Any]:
    """Host-only controls 1, 3, and 4: update max_players, session_time_utc, starting_points."""
    _, _, repo, hub, _ = _get_deps(request)
    async with hub.lock_for(game_id):
        engine = _require_game(repo, game_id)
        actor_id = _require_actor(engine, x_player_token)
        prev_seq = engine.state_seq
        updated = engine.update_config(
            actor_id,
            max_players=body.max_players,
            session_time_utc=body.session_time_utc,
            starting_points=body.starting_points,
            session_cooldown_minutes=body.session_cooldown_minutes,
            **({"board_size": body.board_size} if "board_size" in body.model_fields_set else {}),
        )
        repo.save_game(
            engine,
            expected_seq=prev_seq,
            audit_event=AuditEventInput(
                event_type="config_updated",
                actor_id=actor_id,
                payload=updated.model_dump(mode="json"),
            ),
        )
        await hub.broadcast_engine(engine, event={"type": "config_updated"})
        view = engine.project_view(actor_id)
    return {
        "state_seq": engine.state_seq,
        "config": updated.model_dump(mode="json"),
        "view": view.model_dump(mode="json"),
    }


@router.post("/games/{game_id}/players/{player_id}/decision")
async def decide_player(
    game_id: str,
    player_id: str,
    body: JoinDecisionRequest,
    request: Request,
    x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
) -> dict[str, Any]:
    """Host-only control 2: approve or reject a pending join request."""
    _, _, repo, hub, _ = _get_deps(request)
    async with hub.lock_for(game_id):
        engine = _require_game(repo, game_id)
        actor_id = _require_actor(engine, x_player_token)
        prev_seq = engine.state_seq
        new_status = engine.decide_join(actor_id, player_id, body.approved)
        repo.save_game(
            engine,
            expected_seq=prev_seq,
            audit_event=AuditEventInput(
                event_type="player_decided",
                actor_id=actor_id,
                payload={
                    "player_id": player_id,
                    "approved": body.approved,
                    "status": new_status.value,
                },
            ),
        )
        await hub.broadcast_engine(
            engine,
            event={
                "type": "player_decided",
                "player_id": player_id,
                "status": new_status.value,
            },
        )
        view = engine.project_view(actor_id)
    return {
        "player_id": player_id,
        "status": new_status.value,
        "state_seq": engine.state_seq,
        "view": view.model_dump(mode="json"),
    }


@router.post("/games/{game_id}/start")
async def start_game(
    game_id: str,
    request: Request,
    x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
) -> dict[str, Any]:
    """Host-only control 5: start the game, scale the n x n grid, and spawn approved players."""
    _, _, repo, hub, _ = _get_deps(request)
    async with hub.lock_for(game_id):
        engine = _require_game(repo, game_id)
        actor_id = _require_actor(engine, x_player_token)
        prev_seq = engine.state_seq
        grid_size = engine.start_game(actor_id)
        repo.save_game(
            engine,
            expected_seq=prev_seq,
            audit_event=AuditEventInput(
                event_type="game_started",
                actor_id=actor_id,
                payload={"grid_size": grid_size},
            ),
        )
        await hub.broadcast_engine(
            engine,
            event={"type": "game_started", "grid_size": grid_size},
        )
        view = engine.project_view(actor_id)
    return {
        "game_id": game_id,
        "status": engine.status.value,
        "grid_size": grid_size,
        "state_seq": engine.state_seq,
        "view": view.model_dump(mode="json"),
    }


@router.post("/games/{game_id}/actions")
async def submit_action(
    game_id: str,
    body: ActionRequest,
    request: Request,
    x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
) -> dict[str, Any]:
    """Execute an authoritative gameplay action for an approved player (including host)."""
    _, _, repo, hub, _ = _get_deps(request)
    cmd = ActionCommand(
        action_type=body.action_type,
        target_x=body.target_x,
        target_y=body.target_y,
        target_player_id=body.target_player_id,
    )
    async with hub.lock_for(game_id):
        engine = _require_game(repo, game_id)
        actor_id = _require_actor(engine, x_player_token)
        prev_seq = engine.state_seq
        outcome = engine.apply_action(actor_id, cmd)
        repo.save_game(
            engine,
            expected_seq=prev_seq,
            audit_event=AuditEventInput(
                event_type=f"action:{cmd.action_type.value}",
                actor_id=actor_id,
                payload=outcome.public_event,
            ),
        )
        await hub.broadcast_engine(engine, event=outcome.public_event)
        view = engine.project_view(actor_id)
    return {
        "state_seq": outcome.state_seq,
        "view": view.model_dump(mode="json"),
        "event": outcome.public_event,
        "winner_id": outcome.winner_id,
    }


@router.post("/games/{game_id}/jury-vote")
async def cast_jury_vote(
    game_id: str,
    body: JuryVoteRequest,
    request: Request,
    x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
) -> dict[str, Any]:
    """Cast or update an eliminated player's Jury vote."""
    _, _, repo, hub, _ = _get_deps(request)
    async with hub.lock_for(game_id):
        engine = _require_game(repo, game_id)
        actor_id = _require_actor(engine, x_player_token)
        prev_seq = engine.state_seq
        engine.cast_jury_vote(actor_id, body.candidate_id)
        repo.save_game(
            engine,
            expected_seq=prev_seq,
            audit_event=AuditEventInput(
                event_type="jury_vote",
                actor_id=actor_id,
                payload={"candidate_id": body.candidate_id},
            ),
        )
        await hub.broadcast_engine(engine, event={"type": "jury_vote"})
        view = engine.project_view(actor_id)
    return {
        "state_seq": engine.state_seq,
        "view": view.model_dump(mode="json"),
    }


@router.post("/games/{game_id}/_test/advance-session")
async def advance_session_test_hook(
    game_id: str,
    request: Request,
    x_player_token: str | None = Header(default=None, alias="X-Player-Token"),
) -> dict[str, Any]:
    """Deterministic session-tick trigger gated strictly on WORLDPEACE_ENABLE_TEST_CLOCK."""
    settings, _, repo, hub, scheduler = _get_deps(request)
    if not settings.enable_test_clock:
        raise _ApiError(404, "TEST_CLOCK_DISABLED", "Test clock endpoint is disabled.")

    async with hub.lock_for(game_id):
        engine = _require_game(repo, game_id)
        if x_player_token is not None:
            actor_id = _require_actor(engine, x_player_token)
            if not engine.is_host(actor_id):
                raise RuleViolation(
                    "UNAUTHORIZED_HOST",
                    "Only the game host may trigger session advancement.",
                )

    result = await scheduler.trigger_session_now(game_id)
    if not result.tick_applied:
        raise RuleViolation("GAME_NOT_ACTIVE", result.summary_line)
    return result.model_dump(mode="json")


@router.websocket("/games/{game_id}/ws")
async def game_websocket(
    websocket: WebSocket,
    game_id: str,
    token: str | None = Query(default=None),
) -> None:
    """Real-time authoritative WebSocket endpoint with Fog-of-War state_sync fan-out."""
    _, _, repo, hub, _ = _get_deps(websocket)

    async with hub.lock_for(game_id):
        engine = repo.load_game(game_id)
        if engine is None or token is None or not token.strip():
            await websocket.close(code=1008)
            return

        cleaned_token = token.strip()
        player_id = engine.authenticate(cleaned_token)
        if player_id is None:
            await websocket.close(code=1008)
            return

        status = engine.get_player_status(player_id)
        if status is None or status == PlayerStatus.REJECTED:
            await websocket.close(code=1008)
            return
        if status == PlayerStatus.PENDING and engine.status != GameStatus.LOBBY:
            # A join request that was never approved before the game started
            # is not a participant: no live board sync for it.
            await websocket.close(code=1008)
            return

        try:
            await websocket.accept()
        except WebSocketDisconnect:
            return

        initial_view = engine.project_view(player_id)
        conn = await hub.connect(
            game_id,
            player_id,
            websocket,
            token=cleaned_token,
            initial_view=initial_view,
        )

    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                payload = json.loads(raw_text)
            except json.JSONDecodeError:
                await hub.send_error(
                    conn,
                    "INVALID_MESSAGE",
                    "WebSocket message must be valid JSON.",
                )
                continue

            if not isinstance(payload, dict):
                await hub.send_error(
                    conn,
                    "INVALID_MESSAGE",
                    "WebSocket message must be a JSON object.",
                )
                continue

            msg_type = payload.get("type")
            if msg_type == "action":
                try:
                    action_req = ActionRequest.model_validate(
                        {k: v for k, v in payload.items() if k != "type"}
                    )
                except ValidationError as exc:
                    await hub.send_error(
                        conn,
                        "INVALID_ACTION",
                        f"Invalid action payload: {exc}",
                    )
                    continue

                cmd = ActionCommand(
                    action_type=action_req.action_type,
                    target_x=action_req.target_x,
                    target_y=action_req.target_y,
                    target_player_id=action_req.target_player_id,
                )
                async with hub.lock_for(game_id):
                    engine = repo.load_game(game_id)
                    if engine is None:
                        await hub.send_error(conn, "GAME_NOT_FOUND", f"Unknown game {game_id!r}.")
                        continue
                    try:
                        prev_seq = engine.state_seq
                        outcome = engine.apply_action(player_id, cmd)
                        repo.save_game(
                            engine,
                            expected_seq=prev_seq,
                            audit_event=AuditEventInput(
                                event_type=f"action:{cmd.action_type.value}",
                                actor_id=player_id,
                                payload=outcome.public_event,
                            ),
                        )
                    except RuleViolation as exc:
                        await hub.send_error(conn, exc.code, exc.message)
                        continue
                    except ConcurrencyConflictError as exc:
                        await hub.send_error(conn, "CONCURRENCY_CONFLICT", str(exc))
                        continue
                    await hub.broadcast_engine(engine, event=outcome.public_event)

            elif msg_type == "jury_vote":
                try:
                    vote_req = JuryVoteRequest.model_validate(
                        {k: v for k, v in payload.items() if k != "type"}
                    )
                except ValidationError as exc:
                    await hub.send_error(
                        conn,
                        "INVALID_ACTION",
                        f"Invalid jury_vote payload: {exc}",
                    )
                    continue

                async with hub.lock_for(game_id):
                    engine = repo.load_game(game_id)
                    if engine is None:
                        await hub.send_error(conn, "GAME_NOT_FOUND", f"Unknown game {game_id!r}.")
                        continue
                    try:
                        prev_seq = engine.state_seq
                        engine.cast_jury_vote(player_id, vote_req.candidate_id)
                        repo.save_game(
                            engine,
                            expected_seq=prev_seq,
                            audit_event=AuditEventInput(
                                event_type="jury_vote",
                                actor_id=player_id,
                                payload={"candidate_id": vote_req.candidate_id},
                            ),
                        )
                    except RuleViolation as exc:
                        await hub.send_error(conn, exc.code, exc.message)
                        continue
                    except ConcurrencyConflictError as exc:
                        await hub.send_error(conn, "CONCURRENCY_CONFLICT", str(exc))
                        continue
                    await hub.broadcast_engine(engine, event={"type": "jury_vote"})

            else:
                await hub.send_error(
                    conn,
                    "INVALID_MESSAGE",
                    f"Unsupported WebSocket message type: {msg_type!r}.",
                )
    except WebSocketDisconnect:
        pass
    finally:
        await hub.disconnect(conn)
