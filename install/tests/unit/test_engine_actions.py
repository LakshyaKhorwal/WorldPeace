"""Unit tests for GameEngine core actions, eliminations, Zero-Point rule, and snapshots."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from worldpeace import (
    ActionCommand,
    ActionType,
    GameConfig,
    GameEngine,
    GameStatus,
    PlayerStatus,
    RuleViolation,
    SimulatedClock,
)


def _setup_game(
    player_specs: list[tuple[str, str]],
    spawns: list[tuple[int, int]],
    *,
    starting_points: int = 4,
) -> tuple[GameEngine, list[str], SimulatedClock]:
    clock = SimulatedClock(datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
    config = GameConfig(max_players=max(2, len(player_specs)), starting_points=starting_points)
    host_name, host_country = player_specs[0]
    engine, host_id, _ = GameEngine.create_game(
        host_name, host_country, config=config, clock=clock
    )
    ids = [host_id]
    for name, code in player_specs[1:]:
        pid, _ = engine.request_join(name, code)
        engine.decide_join(host_id, pid, True)
        ids.append(pid)

    spawn_map = {pid: coord for pid, coord in zip(ids, spawns, strict=True)}
    engine.start_game(host_id, spawn_positions=spawn_map)
    return engine, ids, clock


def test_move_orthogonal_4_directions() -> None:
    engine, (p1, _), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE")],
        [(3, 3), (0, 0)],
        starting_points=4,
    )
    steps = [(3, 2), (4, 2), (4, 3), (3, 3)]
    for expected_ap, (tx, ty) in zip([3, 2, 1, 0], steps, strict=True):
        outcome = engine.apply_action(
            p1, ActionCommand(action_type=ActionType.MOVE, target_x=tx, target_y=ty)
        )
        assert outcome.public_event == {"type": "move", "player_id": p1, "x": tx, "y": ty}
        self_state = engine.project_view(p1).self_state
        assert self_state is not None
        assert (self_state.x, self_state.y) == (tx, ty)
        assert self_state.ap == expected_ap


def test_move_rejects_invalid_targets_no_ap_spent() -> None:
    engine, (p1, _), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE")],
        [(5, 5), (5, 4)],
        starting_points=3,
    )
    n = engine.grid_size
    assert n == 6
    invalid_targets = [
        (4, 4),   # diagonal
        (3, 5),   # 2-step orthogonal
        (5, 5),   # same tile
        (-1, 5),  # out of bounds
        (n, 5),   # out of bounds
        (5, 4),   # occupied by alive opponent
    ]
    for tx, ty in invalid_targets:
        with pytest.raises(RuleViolation) as exc:
            engine.apply_action(
                p1, ActionCommand(action_type=ActionType.MOVE, target_x=tx, target_y=ty)
            )
        assert exc.value.code == "INVALID_MOVE"
        state = engine.project_view(p1).self_state
        assert state is not None
        assert state.ap == 3
        assert (state.x, state.y) == (5, 5)


def test_move_onto_vacated_dead_tile() -> None:
    engine, (p1, p2, _), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE"), ("Iceland", "IS")],
        [(2, 2), (3, 2), (6, 6)],
        starting_points=4,
    )
    for _ in range(3):
        engine.apply_action(
            p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2)
        )
    assert engine.get_player_status(p2) == PlayerStatus.ELIMINATED

    engine.apply_action(p1, ActionCommand(action_type=ActionType.MOVE, target_x=3, target_y=2))
    state = engine.project_view(p1).self_state
    assert state is not None
    assert (state.x, state.y) == (3, 2)
    assert state.ap == 0


def test_attack_range_3_boundaries_and_non_lethal() -> None:
    engine, (p1, p2, p3), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE"), ("Iceland", "IS")],
        [(2, 2), (4, 4), (5, 3)],  # (+2,+2)->8<=9 IN; (+3,+1)->10>9 OUT
        starting_points=2,
    )
    # Test coordinate-targeted attack as well as ID-targeted attack
    engine.apply_action(
        p1, ActionCommand(action_type=ActionType.ATTACK, target_x=4, target_y=4)
    )
    s1 = engine.project_view(p1).self_state
    s2 = engine.project_view(p2).self_state
    assert s1 is not None and s2 is not None
    assert s1.ap == 1
    assert s2.hearts == 2
    assert s2.status == PlayerStatus.ALIVE

    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(
            p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p3)
        )
    assert exc.value.code == "OUT_OF_RANGE"
    assert engine.project_view(p1).self_state.ap == 1  # type: ignore[union-attr]
    assert engine.project_view(p3).self_state.hearts == 3  # type: ignore[union-attr]


def test_attack_rejects_self_and_dead_target() -> None:
    engine, (p1, p2, _), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE"), ("Iceland", "IS")],
        [(2, 2), (3, 2), (6, 6)],
        starting_points=5,
    )
    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(
            p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p1)
        )
    assert exc.value.code == "SELF_TARGET"
    assert engine.project_view(p1).self_state.ap == 5  # type: ignore[union-attr]

    for _ in range(3):
        engine.apply_action(
            p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2)
        )

    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(
            p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2)
        )
    assert exc.value.code == "TARGET_DEAD"
    assert engine.project_view(p1).self_state.ap == 2  # type: ignore[union-attr]


def test_lethal_blow_destroys_ap_vacates_tile_triggers_victory() -> None:
    # 3-player lethal blow: verify AP stockpile destroyed (no looting), tile vacated, jury entry
    engine, (p1, p2, _), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE"), ("Iceland", "IS")],
        [(2, 2), (3, 2), (6, 6)],
        starting_points=3,
    )
    for _ in range(3):
        outcome = engine.apply_action(
            p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2)
        )
    assert outcome.eliminated_player_id == p2
    assert outcome.winner_id is None
    assert engine.status == GameStatus.ACTIVE

    s1 = engine.project_view(p1).self_state
    s2 = engine.project_view(p2).self_state
    assert s1 is not None and s2 is not None
    assert s1.ap == 0  # Spent 3 AP, gained 0 looted AP from p2's 3 AP stockpile
    assert s2.status == PlayerStatus.ELIMINATED
    assert s2.ap == 0
    assert s2.hearts == 0
    assert s2.x is None and s2.y is None
    assert s2.killed_by_id == p1
    assert engine.project_view(p1).jury_member_count == 1

    # 2-player lethal blow triggers FINISHED & winner_id
    eng2, (a, b), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE")],
        [(1, 1), (2, 1)],
        starting_points=3,
    )
    for _ in range(3):
        final_outcome = eng2.apply_action(
            a, ActionCommand(action_type=ActionType.ATTACK, target_player_id=b)
        )
    assert eng2.status == GameStatus.FINISHED
    assert eng2.winner_id == a
    assert final_outcome.winner_id == a

    with pytest.raises(RuleViolation) as exc:
        eng2.apply_action(a, ActionCommand(action_type=ActionType.EXTEND_RANGE))
    assert exc.value.code == "GAME_NOT_ACTIVE"


def test_give_ap_1_to_1_and_daisy_chain() -> None:
    engine, (a, b, c), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE"), ("Iceland", "IS")],
        [(0, 0), (2, 0), (4, 0)],  # A->B dist 2, B->C dist 2, A->C dist 4 (out of R=3)
        starting_points=1,
    )
    # Daisy chain A(1) -> B(1->2) -> C(1->2->3)
    engine.apply_action(a, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=b))
    engine.apply_action(b, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=c))
    engine.apply_action(b, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=c))

    assert engine.project_view(a).self_state.ap == 0  # type: ignore[union-attr]
    assert engine.project_view(b).self_state.ap == 0  # type: ignore[union-attr]
    assert engine.project_view(c).self_state.ap == 3  # type: ignore[union-attr]

    engine.apply_action(c, ActionCommand(action_type=ActionType.MOVE, target_x=3, target_y=0))
    engine.apply_action(c, ActionCommand(action_type=ActionType.ATTACK, target_player_id=b))
    assert engine.project_view(c).self_state.ap == 1  # type: ignore[union-attr]
    assert engine.project_view(b).self_state.hearts == 2  # type: ignore[union-attr]


def test_give_ap_rejections() -> None:
    engine, (a, b, c), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE"), ("Iceland", "IS")],
        [(0, 0), (1, 0), (6, 6)],
        starting_points=3,
    )
    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(a, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=a))
    assert exc.value.code == "SELF_TARGET"

    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(a, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=c))
    assert exc.value.code == "OUT_OF_RANGE"

    for _ in range(3):
        engine.apply_action(a, ActionCommand(action_type=ActionType.ATTACK, target_player_id=b))
    assert engine.project_view(a).self_state.ap == 0  # type: ignore[union-attr]

    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(a, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=b))
    assert exc.value.code == "TARGET_DEAD"

    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(a, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=c))
    assert exc.value.code == "INSUFFICIENT_AP"


def test_extend_range_insufficient_ap() -> None:
    for start_ap in (0, 1):
        engine, (a, _), _ = _setup_game(
            [("Norway", "NO"), ("Sweden", "SE")],
            [(2, 2), (5, 5)],
            starting_points=start_ap,
        )
        with pytest.raises(RuleViolation) as exc:
            engine.apply_action(a, ActionCommand(action_type=ActionType.EXTEND_RANGE))
        assert exc.value.code == "INSUFFICIENT_AP"
        s = engine.project_view(a).self_state
        assert s is not None
        assert s.range == 3
        assert s.ap == start_ap


def test_extend_range_success_and_stacking() -> None:
    engine, (a, b, c, d), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE"), ("Iceland", "IS"), ("Finland", "FI")],
        [(3, 3), (0, 4), (7, 3), (7, 4)],  # (-3,+1)->10; (+4,0)->16; (+4,+1)->17 inside 8x8
        starting_points=7,
    )
    # R=3: all three out of range
    for target in (b, c, d):
        with pytest.raises(RuleViolation) as exc:
            engine.apply_action(a, ActionCommand(action_type=ActionType.ATTACK, target_player_id=target))
        assert exc.value.code == "OUT_OF_RANGE"

    # Upgrade to R=4 (7 -> 5 AP): b and c now IN, d still OUT
    engine.apply_action(a, ActionCommand(action_type=ActionType.EXTEND_RANGE))
    assert engine.project_view(a).self_state.range == 4  # type: ignore[union-attr]
    assert engine.project_view(a).self_state.ap == 5  # type: ignore[union-attr]

    engine.apply_action(a, ActionCommand(action_type=ActionType.ATTACK, target_player_id=b))
    engine.apply_action(a, ActionCommand(action_type=ActionType.ATTACK, target_player_id=c))
    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(a, ActionCommand(action_type=ActionType.ATTACK, target_player_id=d))
    assert exc.value.code == "OUT_OF_RANGE"

    # Upgrade to R=5 (3 -> 1 AP): d (+4,+1 -> 17 <= 25) now IN
    engine.apply_action(a, ActionCommand(action_type=ActionType.EXTEND_RANGE))
    assert engine.project_view(a).self_state.range == 5  # type: ignore[union-attr]
    engine.apply_action(a, ActionCommand(action_type=ActionType.ATTACK, target_player_id=d))
    assert engine.project_view(a).self_state.ap == 0  # type: ignore[union-attr]
    assert engine.project_view(d).self_state.hearts == 2  # type: ignore[union-attr]


def test_zero_point_persistence_and_recovery() -> None:
    engine, (a, b), clock = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE")],
        [(2, 2), (3, 2)],
        starting_points=1,
    )
    engine.apply_action(a, ActionCommand(action_type=ActionType.MOVE, target_x=2, target_y=3))
    assert engine.project_view(a).self_state.ap == 0  # type: ignore[union-attr]
    assert engine.project_view(a).self_state.status == PlayerStatus.ALIVE  # type: ignore[union-attr]
    assert engine.project_view(a).jury_member_count == 0

    for cmd in (
        ActionCommand(action_type=ActionType.MOVE, target_x=2, target_y=2),
        ActionCommand(action_type=ActionType.ATTACK, target_player_id=b),
        ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=b),
        ActionCommand(action_type=ActionType.EXTEND_RANGE),
    ):
        with pytest.raises(RuleViolation) as exc:
            engine.apply_action(a, cmd)
        assert exc.value.code == "INSUFFICIENT_AP"

    # B attacks A once (B -> 0 AP, A -> 2 hearts)
    engine.apply_action(b, ActionCommand(action_type=ActionType.ATTACK, target_player_id=a))
    assert engine.project_view(a).self_state.hearts == 2  # type: ignore[union-attr]

    # Session tick grants +1 AP to A (and B)
    engine.advance_session_tick(clock.now())
    # B gifts 1 AP to A so A now has 2 AP, then A moves back to (2, 2)
    engine.apply_action(b, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=a))
    assert engine.project_view(a).self_state.ap == 2  # type: ignore[union-attr]
    engine.apply_action(a, ActionCommand(action_type=ActionType.MOVE, target_x=2, target_y=2))
    assert (engine.project_view(a).self_state.x, engine.project_view(a).self_state.y) == (2, 2)  # type: ignore[union-attr]


def test_dead_actor_and_lobby_rejections() -> None:
    lobby_engine, host_id, _ = GameEngine.create_game("Host", "NO", config=GameConfig(starting_points=2))
    lobby_engine.request_join("Two", "SE")
    with pytest.raises(RuleViolation) as exc:
        lobby_engine.apply_action(host_id, ActionCommand(action_type=ActionType.EXTEND_RANGE))
    assert exc.value.code == "GAME_NOT_ACTIVE"

    engine, (p1, p2, _), _ = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE"), ("Iceland", "IS")],
        [(2, 2), (3, 2), (6, 6)],
        starting_points=3,
    )
    for _ in range(3):
        engine.apply_action(
            p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2)
        )

    for cmd in (
        ActionCommand(action_type=ActionType.MOVE, target_x=3, target_y=3),
        ActionCommand(action_type=ActionType.ATTACK, target_player_id=p1),
        ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=p1),
        ActionCommand(action_type=ActionType.EXTEND_RANGE),
    ):
        with pytest.raises(RuleViolation) as exc:
            engine.apply_action(p2, cmd)
        assert exc.value.code == "ACTOR_DEAD"


def test_coordinate_target_validation_and_snapshot_roundtrip() -> None:
    engine, (p1, p2, p3), clock = _setup_game(
        [("Norway", "NO"), ("Sweden", "SE"), ("Iceland", "IS")],
        [(1, 1), (2, 1), (5, 5)],
        starting_points=2,
    )
    # Empty tile target raises UNKNOWN_TARGET with zero AP spent
    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(p1, ActionCommand(action_type=ActionType.ATTACK, target_x=2, target_y=2))
    assert exc.value.code == "UNKNOWN_TARGET"
    assert engine.project_view(p1).self_state.ap == 2  # type: ignore[union-attr]

    # Conflicting player_id and coordinates raises INVALID_ACTION
    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(
            p1,
            ActionCommand(
                action_type=ActionType.ATTACK,
                target_player_id=p2,
                target_x=5,
                target_y=5,
            ),
        )
    assert exc.value.code == "INVALID_ACTION"

    engine.apply_action(p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2))
    snap = engine.export_snapshot()
    restored = GameEngine.from_snapshot(snap, clock=clock)
    assert restored.state_seq == engine.state_seq
    assert restored.project_view(p1).model_dump() == engine.project_view(p1).model_dump()
    assert restored.project_view(p2).model_dump() == engine.project_view(p2).model_dump()
    assert restored.project_view(p3).model_dump() == engine.project_view(p3).model_dump()
