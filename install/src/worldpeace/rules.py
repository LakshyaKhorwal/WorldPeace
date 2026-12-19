"""Pure game rule constants, grid scaling, Euclidean vicinity, and legality validators."""

from __future__ import annotations

import math

from worldpeace.models import ActionType, RuleViolation

INITIAL_HEARTS: int = 3
INITIAL_RANGE: int = 3

MOVE_AP_COST: int = 1
ATTACK_AP_COST: int = 1
GIVE_AP_COST: int = 1
EXTEND_RANGE_AP_COST: int = 2

JURY_VOTE_THRESHOLD: int = 3
JURY_BONUS_AP: int = 1
SESSION_AP_GRANT: int = 1

_ACTION_COSTS: dict[ActionType, int] = {
    ActionType.MOVE: MOVE_AP_COST,
    ActionType.ATTACK: ATTACK_AP_COST,
    ActionType.GIVE_AP: GIVE_AP_COST,
    ActionType.EXTEND_RANGE: EXTEND_RANGE_AP_COST,
}


def compute_grid_size(player_count: int) -> int:
    """Return dynamic n for an n x n square grid given approved player_count >= 2."""
    if isinstance(player_count, bool) or not isinstance(player_count, int) or player_count < 2:
        raise ValueError(f"player_count must be an integer >= 2, got {player_count!r}")
    return max(5, math.ceil(math.sqrt(16 * player_count)))


def in_vicinity(a: tuple[int, int], b: tuple[int, int], rng: int) -> bool:
    """Return True iff b lies within Euclidean disk dx^2 + dy^2 <= rng^2 around a."""
    if rng < 0:
        return False
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return (dx * dx + dy * dy) <= (rng * rng)


def is_orthogonal_step(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Return True iff b is exactly 1 orthogonal tile away from a."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def in_bounds(coord: tuple[int, int], grid_size: int) -> bool:
    """Return True iff coord lies inside [0, grid_size - 1]^2."""
    return 0 <= coord[0] < grid_size and 0 <= coord[1] < grid_size


def action_cost(action_type: ActionType) -> int:
    """Return the AP cost for the given ActionType."""
    return _ACTION_COSTS[action_type]


def validate_move_target(
    actor_pos: tuple[int, int],
    target_pos: tuple[int, int],
    grid_size: int,
    occupied: set[tuple[int, int]],
) -> None:
    """Validate that a move target is in bounds, 1 orthogonal step, and unoccupied."""
    if not in_bounds(target_pos, grid_size):
        raise RuleViolation(
            "INVALID_MOVE",
            f"Target coordinates {target_pos} are outside the {grid_size}x{grid_size} grid.",
        )
    if not is_orthogonal_step(actor_pos, target_pos):
        raise RuleViolation(
            "INVALID_MOVE",
            f"Move from {actor_pos} to {target_pos} must be exactly 1 orthogonal step.",
        )
    if target_pos in occupied:
        raise RuleViolation(
            "INVALID_MOVE",
            f"Tile {target_pos} is occupied by a living player.",
        )


def validate_vicinity_target(
    actor_id: str,
    actor_pos: tuple[int, int],
    actor_range: int,
    target_id: str,
    target_alive: bool,
    target_pos: tuple[int, int] | None,
) -> None:
    """Validate self-exclusion, target liveness, and Euclidean vicinity."""
    if target_id == actor_id:
        raise RuleViolation("SELF_TARGET", "Cannot target yourself with this action.")
    if not target_alive or target_pos is None:
        raise RuleViolation("TARGET_DEAD", f"Target player {target_id!r} is eliminated.")
    if not in_vicinity(actor_pos, target_pos, actor_range):
        raise RuleViolation(
            "OUT_OF_RANGE",
            f"Target at {target_pos} is outside Euclidean range {actor_range} from {actor_pos}.",
        )
