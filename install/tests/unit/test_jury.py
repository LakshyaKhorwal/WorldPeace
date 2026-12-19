"""Unit tests for The Jury voting mechanics and 24-hour session tick resolution."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from worldpeace import (
    COUNTRIES,
    ActionCommand,
    ActionType,
    GameConfig,
    GameEngine,
    GameStatus,
    PlayerStatus,
    RuleViolation,
    SimulatedClock,
)


def _setup_jury_game(
    num_players: int,
    *,
    starting_points: int = 10,
) -> tuple[GameEngine, list[str], SimulatedClock]:
    clock = SimulatedClock(datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc))
    engine, host_id, _ = GameEngine.create_game(
        "Host",
        COUNTRIES[0].code,
        config=GameConfig(max_players=num_players, starting_points=starting_points),
        clock=clock,
    )
    ids = [host_id]
    for i in range(1, num_players):
        pid, _ = engine.request_join(
            f"P{i}", COUNTRIES[i].code, email=f"p{i}@example.com"
        )
        engine.decide_join(host_id, pid, True)
        ids.append(pid)

    # Place all players in a tight cluster within R=3 of host at (5,5)
    spawns = {host_id: (5, 5)}
    offsets = [
        (5, 4), (6, 5), (5, 6), (4, 5),
        (6, 4), (6, 6), (4, 6), (4, 4),
    ]
    for pid, (dx, dy) in zip(ids[1:], offsets, strict=False):
        spawns[pid] = (dx, dy)
    engine.start_game(host_id, spawn_positions=spawns)
    return engine, ids, clock


def _eliminate(engine: GameEngine, killer_id: str, victim_id: str) -> None:
    for _ in range(3):
        engine.apply_action(
            killer_id,
            ActionCommand(action_type=ActionType.ATTACK, target_player_id=victim_id),
        )
    assert engine.get_player_status(victim_id) == PlayerStatus.ELIMINATED


def test_jury_vote_eligibility_and_target_validation() -> None:
    engine, (host_id, a, b, j1), _ = _setup_jury_game(4, starting_points=6)
    with pytest.raises(RuleViolation) as exc:
        engine.cast_jury_vote(a, b)
    assert exc.value.code == "JUROR_NOT_ELIMINATED"

    _eliminate(engine, host_id, j1)

    with pytest.raises(RuleViolation) as exc:
        engine.cast_jury_vote(j1, j1)
    assert exc.value.code == "TARGET_DEAD"

    engine.cast_jury_vote(j1, a)
    assert engine.project_view(j1).self_state.jury_vote_target_id == a  # type: ignore[union-attr]

    engine.cast_jury_vote(j1, None)
    assert engine.project_view(j1).self_state.jury_vote_target_id is None  # type: ignore[union-attr]


def test_jury_vote_update_before_tick() -> None:
    engine, (host_id, a, b, j1, j2, j3), clock = _setup_jury_game(6, starting_points=12)
    for juror in (j1, j2, j3):
        _eliminate(engine, host_id, juror)

    engine.cast_jury_vote(j1, a)
    engine.cast_jury_vote(j2, a)
    engine.cast_jury_vote(j3, b)
    # J3 changes vote from B to A before session tick
    engine.cast_jury_vote(j3, a)

    ap_a_before = engine.project_view(a).self_state.ap  # type: ignore[union-attr]
    ap_b_before = engine.project_view(b).self_state.ap  # type: ignore[union-attr]

    result = engine.advance_session_tick(clock.advance(timedelta(hours=24)))
    assert result.jury_bonus_recipients == [a]
    assert engine.project_view(a).self_state.ap == ap_a_before + 2  # type: ignore[union-attr]
    assert engine.project_view(b).self_state.ap == ap_b_before + 1  # type: ignore[union-attr]


def test_jury_threshold_and_deadlock() -> None:
    # (a) 2->A, 2->B, 1->None => 0 jury bonus
    engine, (host_id, a, b, j1, j2, j3, j4, j5), clock = _setup_jury_game(8, starting_points=20)
    for juror in (j1, j2, j3, j4, j5):
        _eliminate(engine, host_id, juror)

    engine.cast_jury_vote(j1, a)
    engine.cast_jury_vote(j2, a)
    engine.cast_jury_vote(j3, b)
    engine.cast_jury_vote(j4, b)
    engine.cast_jury_vote(j5, None)
    res_deadlock = engine.advance_session_tick(clock.advance(timedelta(hours=24)))
    assert res_deadlock.jury_bonus_recipients == []

    # (b) 4->A => +1 jury bonus (threshold, not +2)
    ap_a_before = engine.project_view(a).self_state.ap  # type: ignore[union-attr]
    for juror in (j1, j2, j3, j4):
        engine.cast_jury_vote(juror, a)
    res_four = engine.advance_session_tick(clock.advance(timedelta(hours=24)))
    assert res_four.jury_bonus_recipients == [a]
    assert engine.project_view(a).self_state.ap == ap_a_before + 2  # type: ignore[union-attr]

    # (c) 6 jurors: 3->A, 3->B => both A and B receive +1 jury bonus
    eng2, ids2, clk2 = _setup_jury_game(9, starting_points=25)
    h2, a2, b2, *jurors2 = ids2  # 6 jurors
    for juror in jurors2:
        _eliminate(eng2, h2, juror)
    for juror in jurors2[:3]:
        eng2.cast_jury_vote(juror, a2)
    for juror in jurors2[3:]:
        eng2.cast_jury_vote(juror, b2)

    ap_a2 = eng2.project_view(a2).self_state.ap  # type: ignore[union-attr]
    ap_b2 = eng2.project_view(b2).self_state.ap  # type: ignore[union-attr]
    res_both = eng2.advance_session_tick(clk2.advance(timedelta(hours=24)))
    assert set(res_both.jury_bonus_recipients) == {a2, b2}
    assert eng2.project_view(a2).self_state.ap == ap_a2 + 2  # type: ignore[union-attr]
    assert eng2.project_view(b2).self_state.ap == ap_b2 + 2  # type: ignore[union-attr]


def test_jury_candidate_killed_before_tick_gets_zero() -> None:
    engine, (host_id, a, b, j1, j2, j3), clock = _setup_jury_game(6, starting_points=20)
    for juror in (j1, j2, j3):
        _eliminate(engine, host_id, juror)

    for juror in (j1, j2, j3):
        engine.cast_jury_vote(juror, a)

    # B kills A before session tick
    _eliminate(engine, b, a)
    result = engine.advance_session_tick(clock.advance(timedelta(hours=24)))
    assert a not in result.jury_bonus_recipients
    assert engine.project_view(a).self_state.ap == 0  # type: ignore[union-attr]


def test_jury_votes_reset_after_tick() -> None:
    engine, (host_id, a, _, j1, j2, j3), clock = _setup_jury_game(6, starting_points=12)
    for juror in (j1, j2, j3):
        _eliminate(engine, host_id, juror)

    for juror in (j1, j2, j3):
        engine.cast_jury_vote(juror, a)

    ap_before = engine.project_view(a).self_state.ap  # type: ignore[union-attr]
    tick1 = engine.advance_session_tick(clock.advance(timedelta(hours=24)))
    assert tick1.jury_bonus_recipients == [a]
    assert engine.project_view(a).self_state.ap == ap_before + 2  # type: ignore[union-attr]

    # Tick 2 with no new votes grants +1 base AP only
    tick2 = engine.advance_session_tick(clock.advance(timedelta(hours=24)))
    assert tick2.jury_bonus_recipients == []
    assert engine.project_view(a).self_state.ap == ap_before + 3  # type: ignore[union-attr]


def test_session_tick_result_and_non_active_guards() -> None:
    clock = SimulatedClock(datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc))
    lobby_eng, host_id, _ = GameEngine.create_game("Host", "NO", clock=clock)
    p2, _ = lobby_eng.request_join("Two", "SE")
    lobby_eng.decide_join(host_id, p2, True)

    lobby_res = lobby_eng.advance_session_tick(clock.now())
    assert lobby_res.tick_applied is False
    assert lobby_res.acquisitions == []
    assert lobby_eng.project_view(host_id).self_state.ap == 0  # type: ignore[union-attr]

    engine, (h, a, b), clk = _setup_jury_game(3, starting_points=5)
    _eliminate(engine, h, b)
    res_active = engine.advance_session_tick(clk.advance(timedelta(hours=24)))
    assert res_active.tick_applied is True
    assert {acq.player_id for acq in res_active.acquisitions} == {h, a}
    assert "\n" not in res_active.summary_line and "\r" not in res_active.summary_line
    for acq in res_active.acquisitions:
        assert "\n" not in acq.summary_line and "\r" not in acq.summary_line

    # Eliminate A -> FINISHED -> tick does not grant AP
    _eliminate(engine, h, a)
    assert engine.status == GameStatus.FINISHED
    ap_winner_before = engine.project_view(h).self_state.ap  # type: ignore[union-attr]
    res_finished = engine.advance_session_tick(clk.advance(timedelta(hours=24)))
    assert res_finished.tick_applied is False
    assert res_finished.acquisitions == []
    assert engine.project_view(h).self_state.ap == ap_winner_before  # type: ignore[union-attr]
