"""Authoritative WorldPeace GameEngine state machine and Fog-of-War projector."""

from __future__ import annotations

import random
import secrets
from dataclasses import dataclass, field
from datetime import datetime, time
from uuid import uuid4

from pydantic import ValidationError

from worldpeace.clock import Clock, SystemClock, ensure_utc
from worldpeace.countries import get_country
from worldpeace.models import (
    ActionCommand,
    ActionOutcome,
    ActionType,
    EliminationRecord,
    GameConfig,
    GameSnapshot,
    GameStatus,
    PendingRegistrationView,
    PlayerGameView,
    PlayerSnapshot,
    PlayerStatus,
    PrivateNotice,
    PublicPlayerView,
    RuleViolation,
    SelfPlayerState,
    SessionAcquisition,
    SessionTickResult,
)
from worldpeace.rules import (
    ATTACK_AP_COST,
    EXTEND_RANGE_AP_COST,
    GIVE_AP_COST,
    INITIAL_HEARTS,
    INITIAL_RANGE,
    JURY_BONUS_AP,
    JURY_VOTE_THRESHOLD,
    MOVE_AP_COST,
    SESSION_AP_GRANT,
    compute_grid_size,
    in_bounds,
    in_vicinity,
    validate_move_target,
    validate_vicinity_target,
)


@dataclass
class _PlayerRecord:
    player_id: str
    token: str
    name: str
    country_code: str
    email: str | None
    is_host: bool
    status: PlayerStatus
    requested_at: datetime
    x: int | None = None
    y: int | None = None
    hearts: int = INITIAL_HEARTS
    ap: int = 0
    range: int = INITIAL_RANGE
    killed_by_id: str | None = None
    eliminated_at: datetime | None = None
    private_notices: list[PrivateNotice] = field(default_factory=list)


# Private notices kept per player (the client log shows at most 50).
MAX_PRIVATE_NOTICES = 50


class _Unset:
    """Sentinel type: distinguishes 'not provided' from an explicit None."""


_UNSET = _Unset()


def _sanitize_single_line(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


class GameEngine:
    """Authoritative server-side state machine for a single WorldPeace game instance."""

    def __init__(
        self,
        game_id: str,
        config: GameConfig | None = None,
        *,
        clock: Clock | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._game_id = game_id
        self._config = config.model_copy() if config is not None else GameConfig()
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._rng: random.Random = rng if rng is not None else random.Random()

        self._host_id: str | None = None
        self._status: GameStatus = GameStatus.LOBBY
        self._state_seq: int = 0
        self._grid_size: int | None = None
        self._players: dict[str, _PlayerRecord] = {}
        self._token_index: dict[str, str] = {}
        self._jury_votes: dict[str, str | None] = {}
        self._eliminations: list[EliminationRecord] = []
        self._winner_id: str | None = None
        self._session_number: int = 0
        self._created_at: datetime = self._clock.now()
        self._started_at: datetime | None = None
        self._last_session_tick_at: datetime | None = None

    @classmethod
    def create_game(
        cls,
        host_name: str,
        host_country: str,
        *,
        host_email: str | None = None,
        config: GameConfig | None = None,
        game_id: str | None = None,
        clock: Clock | None = None,
        rng: random.Random | None = None,
    ) -> tuple[GameEngine, str, str]:
        """Create a new game lobby and register the host as an equal approved player."""
        resolved_id = game_id if game_id is not None else uuid4().hex[:12]
        engine = cls(resolved_id, config=config, clock=clock, rng=rng)
        host_id, host_token = engine.register_host(host_name, host_country, email=host_email)
        return engine, host_id, host_token

    @property
    def game_id(self) -> str:
        return self._game_id

    @property
    def host_id(self) -> str | None:
        return self._host_id

    @property
    def status(self) -> GameStatus:
        return self._status

    @property
    def state_seq(self) -> int:
        return self._state_seq

    @property
    def grid_size(self) -> int | None:
        return self._grid_size

    @property
    def config(self) -> GameConfig:
        return self._config.model_copy()

    @property
    def winner_id(self) -> str | None:
        return self._winner_id

    @property
    def session_number(self) -> int:
        return self._session_number

    @property
    def last_session_tick_at(self) -> datetime | None:
        return self._last_session_tick_at

    def authenticate(self, token: str) -> str | None:
        """Resolve a player auth token to its player_id, or None if invalid."""
        return self._token_index.get(token)

    def is_host(self, player_id: str) -> bool:
        """Return True iff player_id is the registered host of this game."""
        return self._host_id is not None and player_id == self._host_id

    def get_player_status(self, player_id: str) -> PlayerStatus | None:
        """Return a player's current PlayerStatus, or None if unknown."""
        player = self._players.get(player_id)
        return player.status if player is not None else None

    def _approved_players(self) -> list[_PlayerRecord]:
        return [
            p
            for p in self._players.values()
            if p.status in (PlayerStatus.APPROVED, PlayerStatus.ALIVE, PlayerStatus.ELIMINATED)
        ]

    def _require_host(self, actor_id: str) -> _PlayerRecord:
        actor = self._players.get(actor_id)
        if actor is None:
            raise RuleViolation("UNKNOWN_PLAYER", f"Unknown player {actor_id!r}.")
        if not actor.is_host or actor_id != self._host_id:
            raise RuleViolation("UNAUTHORIZED_HOST", "Only the game host may perform this action.")
        return actor

    def _validate_registration_fields(
        self,
        name: str,
        country_code: str,
    ) -> tuple[str, str]:
        cleaned_name = name.strip() if isinstance(name, str) else ""
        if not cleaned_name:
            raise RuleViolation("INVALID_CONFIG", "Player name must be non-empty.")

        country = get_country(country_code)
        if country is None:
            raise RuleViolation("INVALID_COUNTRY", f"Unsupported country code: {country_code!r}.")

        lowered_name = cleaned_name.casefold()
        for existing in self._players.values():
            if existing.status == PlayerStatus.REJECTED:
                continue
            if existing.name.strip().casefold() == lowered_name:
                raise RuleViolation("DUPLICATE_NAME", f"Player name {cleaned_name!r} is already taken.")
            if existing.country_code == country.code:
                raise RuleViolation(
                    "DUPLICATE_COUNTRY",
                    f"Country {country.code} ({country.name}) is already claimed.",
                )
        return cleaned_name, country.code

    def register_host(
        self,
        name: str,
        country_code: str,
        email: str | None = None,
    ) -> tuple[str, str]:
        """Register the host as an approved player in the lobby."""
        if self._status != GameStatus.LOBBY:
            raise RuleViolation("GAME_ALREADY_STARTED", "Cannot register host after game has started.")
        if self._host_id is not None:
            raise RuleViolation("INVALID_CONFIG", "Host is already registered for this game.")

        cleaned_name, canonical_code = self._validate_registration_fields(name, country_code)
        player_id = uuid4().hex[:12]
        token = secrets.token_urlsafe(24)
        record = _PlayerRecord(
            player_id=player_id,
            token=token,
            name=cleaned_name,
            country_code=canonical_code,
            email=email.strip() if isinstance(email, str) and email.strip() else None,
            is_host=True,
            status=PlayerStatus.APPROVED,
            requested_at=self._clock.now(),
        )
        self._host_id = player_id
        self._players[player_id] = record
        self._token_index[token] = player_id
        self._state_seq += 1
        return player_id, token

    def request_join(
        self,
        name: str,
        country_code: str,
        email: str | None = None,
    ) -> tuple[str, str]:
        """Submit a player join request into the lobby approval queue."""
        if self._status != GameStatus.LOBBY:
            raise RuleViolation("GAME_ALREADY_STARTED", "Cannot join after game has started.")
        if len(self._approved_players()) >= self._config.max_players:
            raise RuleViolation("LOBBY_FULL", "Lobby has already reached max_players capacity.")

        cleaned_name, canonical_code = self._validate_registration_fields(name, country_code)
        player_id = uuid4().hex[:12]
        token = secrets.token_urlsafe(24)
        record = _PlayerRecord(
            player_id=player_id,
            token=token,
            name=cleaned_name,
            country_code=canonical_code,
            email=email.strip() if isinstance(email, str) and email.strip() else None,
            is_host=False,
            status=PlayerStatus.PENDING,
            requested_at=self._clock.now(),
        )
        self._players[player_id] = record
        self._token_index[token] = player_id
        self._state_seq += 1
        return player_id, token

    def update_config(
        self,
        actor_id: str,
        *,
        max_players: int | None = None,
        session_time_utc: time | str | None = None,
        starting_points: int | None = None,
        board_size: int | None | _Unset = _UNSET,
        session_cooldown_minutes: int | None = None,
    ) -> GameConfig:
        """Host-only lobby settings: player cap, session time/cooldown, starting points, board size.

        board_size=None explicitly selects auto-scaling; omitting it keeps the current value.
        """
        self._require_host(actor_id)
        if self._status != GameStatus.LOBBY:
            raise RuleViolation("GAME_ALREADY_STARTED", "Cannot update config after game has started.")

        new_max = self._config.max_players if max_players is None else max_players
        new_session = self._config.session_time_utc if session_time_utc is None else session_time_utc
        new_starting = self._config.starting_points if starting_points is None else starting_points
        new_board = self._config.board_size if isinstance(board_size, _Unset) else board_size
        new_cooldown = (
            self._config.session_cooldown_minutes
            if session_cooldown_minutes is None
            else session_cooldown_minutes
        )
        for label, value in (("board_size", new_board), ("session_cooldown_minutes", new_cooldown)):
            if isinstance(value, bool):
                raise RuleViolation("INVALID_CONFIG", f"{label} must be an integer.")

        if isinstance(new_max, bool) or not isinstance(new_max, int) or new_max < 2:
            raise RuleViolation("INVALID_CONFIG", "max_players must be an integer >= 2.")
        if new_max < len(self._approved_players()):
            raise RuleViolation(
                "INVALID_CONFIG",
                "max_players cannot be lower than current approved player count.",
            )
        if isinstance(new_starting, bool) or not isinstance(new_starting, int) or new_starting < 0:
            raise RuleViolation("INVALID_CONFIG", "starting_points must be an integer >= 0.")

        try:
            updated = GameConfig(
                max_players=new_max,
                session_time_utc=new_session,
                starting_points=new_starting,
                board_size=new_board,
                session_cooldown_minutes=new_cooldown,
            )
        except ValidationError as exc:
            raise RuleViolation("INVALID_CONFIG", f"Invalid game configuration: {exc}") from exc

        self._config = updated
        self._state_seq += 1
        return self.config

    def decide_join(self, actor_id: str, player_id: str, approved: bool) -> PlayerStatus:
        """Host-only control 2: approve or reject a pending join request."""
        self._require_host(actor_id)
        if self._status != GameStatus.LOBBY:
            raise RuleViolation("GAME_ALREADY_STARTED", "Cannot decide join requests after game has started.")

        target = self._players.get(player_id)
        if target is None:
            raise RuleViolation("UNKNOWN_PLAYER", f"Unknown player {player_id!r}.")
        if target.status != PlayerStatus.PENDING:
            raise RuleViolation(
                "INVALID_ACTION",
                f"Player {player_id!r} is not pending approval (status={target.status.value}).",
            )

        if approved:
            if len(self._approved_players()) >= self._config.max_players:
                raise RuleViolation("LOBBY_FULL", "Cannot approve: lobby is at max_players capacity.")
            target.status = PlayerStatus.APPROVED
        else:
            target.status = PlayerStatus.REJECTED

        self._state_seq += 1
        return target.status

    def start_game(
        self,
        actor_id: str,
        *,
        spawn_positions: dict[str, tuple[int, int]] | None = None,
    ) -> int:
        """Host-only control 5: start the game, scale grid n x n, and spawn approved players."""
        self._require_host(actor_id)
        if self._status != GameStatus.LOBBY:
            raise RuleViolation("GAME_ALREADY_STARTED", "Game has already started.")

        approved = self._approved_players()
        if len(approved) < 2:
            raise RuleViolation(
                "NOT_ENOUGH_PLAYERS",
                "At least 2 approved players are required to start the game.",
            )

        if self._config.board_size is None:
            grid_size = compute_grid_size(len(approved))
        else:
            grid_size = self._config.board_size
            if grid_size * grid_size < len(approved):
                raise RuleViolation(
                    "INVALID_CONFIG",
                    f"A {grid_size}x{grid_size} board cannot fit {len(approved)} players.",
                )
        approved_ids = {p.player_id for p in approved}

        if spawn_positions is not None:
            if set(spawn_positions.keys()) != approved_ids:
                raise RuleViolation(
                    "INVALID_CONFIG",
                    "spawn_positions must contain exact keys for all approved players.",
                )
            seen_coords: set[tuple[int, int]] = set()
            for pid, coord in spawn_positions.items():
                if (
                    not isinstance(coord, tuple)
                    or len(coord) != 2
                    or isinstance(coord[0], bool)
                    or isinstance(coord[1], bool)
                    or not isinstance(coord[0], int)
                    or not isinstance(coord[1], int)
                ):
                    raise RuleViolation("INVALID_CONFIG", f"Invalid spawn coordinate for {pid!r}: {coord!r}")
                if not in_bounds(coord, grid_size):
                    raise RuleViolation(
                        "INVALID_CONFIG",
                        f"Spawn coordinate {coord} for {pid!r} is outside {grid_size}x{grid_size} grid.",
                    )
                if coord in seen_coords:
                    raise RuleViolation("INVALID_CONFIG", f"Duplicate spawn coordinate {coord}.")
                seen_coords.add(coord)
            assignments = spawn_positions
        else:
            all_coords = [(x, y) for x in range(grid_size) for y in range(grid_size)]
            sampled = self._rng.sample(all_coords, len(approved))
            assignments = {p.player_id: sampled[idx] for idx, p in enumerate(approved)}

        for player in approved:
            x, y = assignments[player.player_id]
            player.x = x
            player.y = y
            player.hearts = INITIAL_HEARTS
            player.range = INITIAL_RANGE
            player.ap = self._config.starting_points
            player.status = PlayerStatus.ALIVE
            player.killed_by_id = None
            player.eliminated_at = None

        self._grid_size = grid_size
        self._status = GameStatus.ACTIVE
        self._started_at = self._clock.now()
        self._state_seq += 1
        return grid_size

    def _resolve_target_player(self, action: ActionCommand) -> _PlayerRecord:
        has_id = action.target_player_id is not None
        has_x = action.target_x is not None
        has_y = action.target_y is not None

        if has_x != has_y:
            raise RuleViolation("INVALID_ACTION", "Both target_x and target_y must be provided together.")

        if has_id:
            target = self._players.get(action.target_player_id)  # type: ignore[arg-type]
            if target is None or target.status in (PlayerStatus.PENDING, PlayerStatus.REJECTED):
                raise RuleViolation(
                    "UNKNOWN_TARGET",
                    f"Unknown target player {action.target_player_id!r}.",
                )
            if has_x and has_y:
                if target.status != PlayerStatus.ALIVE or (target.x, target.y) != (
                    action.target_x,
                    action.target_y,
                ):
                    raise RuleViolation(
                        "INVALID_ACTION",
                        "target_player_id does not occupy the specified (target_x, target_y) tile.",
                    )
            return target

        if has_x and has_y:
            assert self._grid_size is not None
            if not in_bounds((action.target_x, action.target_y), self._grid_size):  # type: ignore[arg-type]
                raise RuleViolation(
                    "UNKNOWN_TARGET",
                    f"Coordinates ({action.target_x}, {action.target_y}) are out of bounds.",
                )
            for candidate in self._players.values():
                if (
                    candidate.status == PlayerStatus.ALIVE
                    and candidate.x == action.target_x
                    and candidate.y == action.target_y
                ):
                    return candidate
            raise RuleViolation(
                "UNKNOWN_TARGET",
                f"No living player at tile ({action.target_x}, {action.target_y}).",
            )

        raise RuleViolation(
            "INVALID_ACTION",
            f"Action {action.action_type.value!r} requires target_player_id or (target_x, target_y).",
        )

    def apply_action(self, actor_id: str, action: ActionCommand) -> ActionOutcome:
        """Validate and execute one player action atomically on the host."""
        if self._status != GameStatus.ACTIVE or self._grid_size is None:
            raise RuleViolation("GAME_NOT_ACTIVE", "Actions are only allowed while game is active.")

        actor = self._players.get(actor_id)
        if actor is None:
            raise RuleViolation("UNKNOWN_PLAYER", f"Unknown player {actor_id!r}.")
        if actor.status in (PlayerStatus.PENDING, PlayerStatus.REJECTED):
            raise RuleViolation("PLAYER_NOT_APPROVED", "Player is not an approved participant.")
        if actor.status != PlayerStatus.ALIVE or actor.x is None or actor.y is None:
            raise RuleViolation("ACTOR_DEAD", "Eliminated players cannot perform actions.")

        if action.action_type == ActionType.MOVE:
            if action.target_x is None or action.target_y is None:
                raise RuleViolation("INVALID_ACTION", "Move action requires target_x and target_y.")
            if actor.ap < MOVE_AP_COST:
                raise RuleViolation("INSUFFICIENT_AP", "Move requires 1 AP.")

            occupied = {
                (p.x, p.y)
                for p in self._players.values()
                if p.status == PlayerStatus.ALIVE and p.x is not None and p.y is not None
            }
            validate_move_target(
                (actor.x, actor.y),
                (action.target_x, action.target_y),
                self._grid_size,
                occupied,
            )

            actor.ap -= MOVE_AP_COST
            actor.x = action.target_x
            actor.y = action.target_y
            self._state_seq += 1
            return ActionOutcome(
                state_seq=self._state_seq,
                action_type=ActionType.MOVE,
                actor_id=actor.player_id,
                target_x=actor.x,
                target_y=actor.y,
                public_event={
                    "type": "move",
                    "player_id": actor.player_id,
                    "x": actor.x,
                    "y": actor.y,
                },
            )

        if action.action_type == ActionType.EXTEND_RANGE:
            if actor.ap < EXTEND_RANGE_AP_COST:
                raise RuleViolation("INSUFFICIENT_AP", "Extend range requires 2 AP.")
            actor.ap -= EXTEND_RANGE_AP_COST
            actor.range += 1
            self._state_seq += 1
            return ActionOutcome(
                state_seq=self._state_seq,
                action_type=ActionType.EXTEND_RANGE,
                actor_id=actor.player_id,
                public_event={"type": "state_updated"},
            )

        if action.action_type == ActionType.ATTACK:
            target = self._resolve_target_player(action)
            if target.player_id == actor.player_id:
                raise RuleViolation("SELF_TARGET", "Cannot attack yourself.")
            if target.status != PlayerStatus.ALIVE or target.x is None or target.y is None:
                raise RuleViolation("TARGET_DEAD", f"Target player {target.player_id!r} is eliminated.")
            if actor.ap < ATTACK_AP_COST:
                raise RuleViolation("INSUFFICIENT_AP", "Attack requires 1 AP.")

            validate_vicinity_target(
                actor.player_id,
                (actor.x, actor.y),
                actor.range,
                target.player_id,
                True,
                (target.x, target.y),
            )

            now = self._clock.now()
            target_x, target_y = target.x, target.y
            actor.ap -= ATTACK_AP_COST
            target.hearts -= 1
            self._state_seq += 1

            if target.hearts <= 0:
                target.hearts = 0
                target.status = PlayerStatus.ELIMINATED
                target.ap = 0  # Stockpile permanently destroyed (no looting)
                target.x = None
                target.y = None
                target.killed_by_id = actor.player_id
                target.eliminated_at = now

                self._eliminations.append(
                    EliminationRecord(
                        victim_id=target.player_id,
                        victim_name=target.name,
                        victim_country_code=target.country_code,
                        killer_id=actor.player_id,
                        killer_name=actor.name,
                        killer_country_code=actor.country_code,
                        eliminated_at=now,
                        seq=self._state_seq,
                    )
                )
                self._push_notice(target,
                    PrivateNotice(
                        notice_id=uuid4().hex[:12],
                        seq=self._state_seq,
                        kind="eliminated",
                        message=f"You were eliminated by {actor.name} ({actor.country_code}).",
                        created_at=now,
                        from_player_id=actor.player_id,
                    )
                )

                alive_players = [
                    p for p in self._players.values() if p.status == PlayerStatus.ALIVE
                ]
                if len(alive_players) == 1:
                    self._status = GameStatus.FINISHED
                    self._winner_id = alive_players[0].player_id

                return ActionOutcome(
                    state_seq=self._state_seq,
                    action_type=ActionType.ATTACK,
                    actor_id=actor.player_id,
                    target_player_id=target.player_id,
                    target_x=target_x,
                    target_y=target_y,
                    eliminated_player_id=target.player_id,
                    winner_id=self._winner_id,
                    public_event={
                        "type": "elimination",
                        "victim_id": target.player_id,
                        "killer_id": actor.player_id,
                        "winner_id": self._winner_id,
                    },
                )

            self._push_notice(target,
                PrivateNotice(
                    notice_id=uuid4().hex[:12],
                    seq=self._state_seq,
                    kind="damage_received",
                    message="You took 1 damage from an unknown attacker.",
                    created_at=now,
                    from_player_id=None,
                )
            )
            return ActionOutcome(
                state_seq=self._state_seq,
                action_type=ActionType.ATTACK,
                actor_id=actor.player_id,
                target_player_id=target.player_id,
                target_x=target_x,
                target_y=target_y,
                public_event={"type": "state_updated"},
            )

        if action.action_type == ActionType.GIVE_AP:
            target = self._resolve_target_player(action)
            if target.player_id == actor.player_id:
                raise RuleViolation("SELF_TARGET", "Cannot give AP to yourself.")
            if target.status != PlayerStatus.ALIVE or target.x is None or target.y is None:
                raise RuleViolation("TARGET_DEAD", f"Target player {target.player_id!r} is eliminated.")
            if actor.ap < GIVE_AP_COST:
                raise RuleViolation("INSUFFICIENT_AP", "Give AP requires 1 AP.")

            validate_vicinity_target(
                actor.player_id,
                (actor.x, actor.y),
                actor.range,
                target.player_id,
                True,
                (target.x, target.y),
            )

            now = self._clock.now()
            target_x, target_y = target.x, target.y
            actor.ap -= GIVE_AP_COST
            target.ap += GIVE_AP_COST
            self._state_seq += 1
            self._push_notice(target,
                PrivateNotice(
                    notice_id=uuid4().hex[:12],
                    seq=self._state_seq,
                    kind="ap_received",
                    message=f"You received 1 AP from {actor.name} ({actor.country_code}).",
                    created_at=now,
                    from_player_id=actor.player_id,
                )
            )
            return ActionOutcome(
                state_seq=self._state_seq,
                action_type=ActionType.GIVE_AP,
                actor_id=actor.player_id,
                target_player_id=target.player_id,
                target_x=target_x,
                target_y=target_y,
                public_event={"type": "state_updated"},
            )

        raise RuleViolation("INVALID_ACTION", f"Unsupported action type: {action.action_type!r}")

    def cast_jury_vote(self, juror_id: str, candidate_id: str | None) -> None:
        """Record or update an eliminated juror's vote for an alive player (or None to abstain)."""
        if self._status != GameStatus.ACTIVE:
            raise RuleViolation("GAME_NOT_ACTIVE", "Jury voting is only allowed while game is active.")

        juror = self._players.get(juror_id)
        if juror is None:
            raise RuleViolation("UNKNOWN_PLAYER", f"Unknown juror {juror_id!r}.")
        if juror.status in (PlayerStatus.PENDING, PlayerStatus.REJECTED):
            raise RuleViolation("PLAYER_NOT_APPROVED", "Unapproved players cannot join the Jury.")
        if juror.status != PlayerStatus.ELIMINATED:
            raise RuleViolation(
                "JUROR_NOT_ELIMINATED",
                "Only eliminated players belong to The Jury and may vote.",
            )

        if candidate_id is not None:
            candidate = self._players.get(candidate_id)
            if candidate is None or candidate.status in (PlayerStatus.PENDING, PlayerStatus.REJECTED):
                raise RuleViolation(
                    "INVALID_JURY_CANDIDATE",
                    f"Unknown Jury candidate {candidate_id!r}.",
                )
            if candidate.status != PlayerStatus.ALIVE:
                raise RuleViolation(
                    "TARGET_DEAD",
                    f"Jury candidate {candidate_id!r} is eliminated.",
                )

        self._jury_votes[juror_id] = candidate_id
        self._state_seq += 1

    def _push_notice(self, player: _PlayerRecord, notice: PrivateNotice) -> None:
        """Record a private notice, keeping only the newest MAX_PRIVATE_NOTICES.

        Without a cap, a long or fast-paced game grows every saved snapshot by
        one notice per player per session, making each save slower.
        """
        player.private_notices.append(notice)
        if len(player.private_notices) > MAX_PRIVATE_NOTICES:
            del player.private_notices[:-MAX_PRIVATE_NOTICES]

    def advance_session_tick(self, now: datetime | None = None) -> SessionTickResult:
        """Grant +1 AP to every alive player, resolve Jury votes (>= 3), and reset votes."""
        tick_time = ensure_utc(now) if now is not None else self._clock.now()
        if self._status != GameStatus.ACTIVE:
            return SessionTickResult(
                game_id=self._game_id,
                state_seq=self._state_seq,
                tick_time=tick_time,
                session_number=self._session_number,
                tick_applied=False,
                acquisitions=[],
                jury_bonus_recipients=[],
                summary_line=_sanitize_single_line(
                    f"Session tick skipped: game {self._game_id} is {self._status.value}."
                ),
            )

        self._state_seq += 1
        self._session_number += 1
        self._last_session_tick_at = tick_time

        vote_counts: dict[str, int] = {}
        for cand_id in self._jury_votes.values():
            if cand_id is None:
                continue
            candidate = self._players.get(cand_id)
            if candidate is not None and candidate.status == PlayerStatus.ALIVE:
                vote_counts[cand_id] = vote_counts.get(cand_id, 0) + 1

        bonus_set = {
            cand_id for cand_id, votes in vote_counts.items() if votes >= JURY_VOTE_THRESHOLD
        }
        self._jury_votes.clear()

        alive_players = [p for p in self._players.values() if p.status == PlayerStatus.ALIVE]
        eliminated_count = sum(
            1 for p in self._players.values() if p.status == PlayerStatus.ELIMINATED
        )

        jury_bonus_recipients: list[str] = []
        acquisitions: list[SessionAcquisition] = []
        for player in alive_players:
            jury_bonus = JURY_BONUS_AP if player.player_id in bonus_set else 0
            if jury_bonus > 0:
                jury_bonus_recipients.append(player.player_id)

            player.ap += SESSION_AP_GRANT + jury_bonus
            self._push_notice(player,
                PrivateNotice(
                    notice_id=uuid4().hex[:12],
                    seq=self._state_seq,
                    kind="session_ap",
                    message=f"Session {self._session_number}: +{SESSION_AP_GRANT} AP acquired.",
                    created_at=tick_time,
                    from_player_id=None,
                )
            )
            if jury_bonus > 0:
                self._push_notice(player,
                    PrivateNotice(
                        notice_id=uuid4().hex[:12],
                        seq=self._state_seq,
                        kind="jury_bonus",
                        message=(
                            f"Session {self._session_number}: +{jury_bonus} Jury bonus AP awarded."
                        ),
                        created_at=tick_time,
                        from_player_id=None,
                    )
                )

            gained = SESSION_AP_GRANT + jury_bonus
            acq_summary = _sanitize_single_line(
                f"WorldPeace [{self._game_id}] Session {self._session_number}: "
                f"{player.name} ({player.country_code}) acquired +{gained} AP "
                f"({len(alive_players)} alive, {eliminated_count} eliminated)."
            )
            acquisitions.append(
                SessionAcquisition(
                    player_id=player.player_id,
                    player_name=player.name,
                    email=player.email,
                    country_code=player.country_code,
                    session_ap_gained=SESSION_AP_GRANT,
                    jury_bonus_gained=jury_bonus,
                    total_ap_after=player.ap,
                    summary_line=acq_summary,
                )
            )

        jury_desc = f"{len(jury_bonus_recipients)} jury bonus" if jury_bonus_recipients else "no jury bonus"
        tick_summary = _sanitize_single_line(
            f"WorldPeace [{self._game_id}] Session {self._session_number}: "
            f"{len(alive_players)} alive players acquired +{SESSION_AP_GRANT} AP "
            f"({eliminated_count} eliminated, {jury_desc})."
        )
        return SessionTickResult(
            game_id=self._game_id,
            state_seq=self._state_seq,
            tick_time=tick_time,
            session_number=self._session_number,
            tick_applied=True,
            acquisitions=acquisitions,
            jury_bonus_recipients=jury_bonus_recipients,
            summary_line=tick_summary,
        )

    def project_view(self, viewer_id: str | None = None) -> PlayerGameView:
        """Project strict Fog-of-War state for viewer_id (identical rules for Host and players)."""
        viewer: _PlayerRecord | None = None
        if viewer_id is not None:
            viewer = self._players.get(viewer_id)
            if viewer is None:
                raise RuleViolation("UNKNOWN_PLAYER", f"Unknown viewer {viewer_id!r}.")

        public_players: list[PublicPlayerView] = []
        pending_list: list[_PlayerRecord] = []
        jury_count = 0

        for player in self._players.values():
            if player.status == PlayerStatus.PENDING:
                pending_list.append(player)
                continue
            if player.status == PlayerStatus.REJECTED:
                continue
            if player.status == PlayerStatus.ELIMINATED:
                jury_count += 1

            country = get_country(player.country_code)
            assert country is not None
            killer = (
                self._players.get(player.killed_by_id)
                if player.killed_by_id is not None
                else None
            )
            public_players.append(
                PublicPlayerView(
                    player_id=player.player_id,
                    name=player.name,
                    country_code=country.code,
                    country_name=country.name,
                    flag=country.flag,
                    status=player.status,
                    is_host=player.is_host,
                    x=player.x if player.status == PlayerStatus.ALIVE else None,
                    y=player.y if player.status == PlayerStatus.ALIVE else None,
                    killed_by_id=player.killed_by_id if player.status == PlayerStatus.ELIMINATED else None,
                    killed_by_name=killer.name if (killer is not None and player.status == PlayerStatus.ELIMINATED) else None,
                )
            )

        pending_requests: list[PendingRegistrationView] = []
        if viewer is not None and viewer.player_id == self._host_id:
            for pending in pending_list:
                country = get_country(pending.country_code)
                assert country is not None
                pending_requests.append(
                    PendingRegistrationView(
                        player_id=pending.player_id,
                        name=pending.name,
                        country_code=country.code,
                        country_name=country.name,
                        flag=country.flag,
                        requested_at=pending.requested_at,
                    )
                )

        self_state: SelfPlayerState | None = None
        private_notices: list[PrivateNotice] = []
        if viewer is not None:
            killer = (
                self._players.get(viewer.killed_by_id)
                if viewer.killed_by_id is not None
                else None
            )
            self_state = SelfPlayerState(
                player_id=viewer.player_id,
                name=viewer.name,
                country_code=viewer.country_code,
                status=viewer.status,
                is_host=viewer.is_host,
                x=viewer.x,
                y=viewer.y,
                hearts=viewer.hearts,
                ap=viewer.ap,
                range=viewer.range,
                killed_by_id=viewer.killed_by_id,
                killed_by_name=killer.name if killer is not None else None,
                jury_vote_target_id=self._jury_votes.get(viewer.player_id),
            )
            private_notices = list(viewer.private_notices)

        return PlayerGameView(
            game_id=self._game_id,
            status=self._status,
            state_seq=self._state_seq,
            grid_size=self._grid_size,
            config=self.config,
            players=public_players,
            pending_requests_count=len(pending_list),
            pending_requests=pending_requests,
            eliminations=list(self._eliminations),
            winner_id=self._winner_id,
            self_state=self_state,
            private_notices=private_notices,
            jury_member_count=jury_count,
            session_number=self._session_number,
        )

    def export_snapshot(self) -> GameSnapshot:
        """Export a lossless JSON-serializable snapshot of the complete engine state."""
        return GameSnapshot(
            game_id=self._game_id,
            host_id=self._host_id,
            status=self._status,
            state_seq=self._state_seq,
            grid_size=self._grid_size,
            config=self.config,
            players=[
                PlayerSnapshot(
                    player_id=p.player_id,
                    token=p.token,
                    name=p.name,
                    country_code=p.country_code,
                    email=p.email,
                    is_host=p.is_host,
                    status=p.status,
                    x=p.x,
                    y=p.y,
                    hearts=p.hearts,
                    ap=p.ap,
                    range=p.range,
                    killed_by_id=p.killed_by_id,
                    requested_at=p.requested_at,
                    eliminated_at=p.eliminated_at,
                    private_notices=list(p.private_notices),
                )
                for p in self._players.values()
            ],
            jury_votes=dict(self._jury_votes),
            eliminations=list(self._eliminations),
            winner_id=self._winner_id,
            session_number=self._session_number,
            created_at=self._created_at,
            started_at=self._started_at,
            last_session_tick_at=self._last_session_tick_at,
        )

    @classmethod
    def from_snapshot(
        cls,
        snapshot: GameSnapshot,
        *,
        clock: Clock | None = None,
        rng: random.Random | None = None,
    ) -> GameEngine:
        """Reconstruct an authoritative GameEngine from a persisted GameSnapshot."""
        engine = cls(
            snapshot.game_id,
            config=snapshot.config,
            clock=clock,
            rng=rng,
        )
        engine._host_id = snapshot.host_id
        engine._status = snapshot.status
        engine._state_seq = snapshot.state_seq
        engine._grid_size = snapshot.grid_size
        engine._jury_votes = dict(snapshot.jury_votes)
        engine._eliminations = list(snapshot.eliminations)
        engine._winner_id = snapshot.winner_id
        engine._session_number = snapshot.session_number
        engine._created_at = ensure_utc(snapshot.created_at)
        engine._started_at = (
            ensure_utc(snapshot.started_at) if snapshot.started_at is not None else None
        )
        engine._last_session_tick_at = (
            ensure_utc(snapshot.last_session_tick_at)
            if snapshot.last_session_tick_at is not None
            else None
        )

        for ps in snapshot.players:
            record = _PlayerRecord(
                player_id=ps.player_id,
                token=ps.token,
                name=ps.name,
                country_code=ps.country_code,
                email=ps.email,
                is_host=ps.is_host,
                status=ps.status,
                requested_at=ensure_utc(ps.requested_at),
                x=ps.x,
                y=ps.y,
                hearts=ps.hearts,
                ap=ps.ap,
                range=ps.range,
                killed_by_id=ps.killed_by_id,
                eliminated_at=ensure_utc(ps.eliminated_at) if ps.eliminated_at is not None else None,
                private_notices=list(ps.private_notices),
            )
            engine._players[record.player_id] = record
            engine._token_index[record.token] = record.player_id

        return engine
