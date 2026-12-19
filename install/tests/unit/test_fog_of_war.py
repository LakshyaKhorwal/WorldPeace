"""Unit tests for strict Fog-of-War state projection and Host-as-equal-player parity."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from worldpeace import (
    ActionCommand,
    ActionType,
    GameConfig,
    GameEngine,
    PlayerStatus,
    RuleViolation,
    SimulatedClock,
)


def _setup_fow_game() -> tuple[GameEngine, str, str, str, str]:
    clock = SimulatedClock(datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
    engine, host_id, _ = GameEngine.create_game(
        "Quinn",
        "SA",
        host_email="quinn@example.com",
        config=GameConfig(max_players=4, starting_points=5),
        clock=clock,
    )
    p2, _ = engine.request_join("Trolligarch", "NO", email="troll@example.com")
    p3, _ = engine.request_join("CLT", "BN", email="clt@example.com")
    p4, _ = engine.request_join("Abishake", "LK", email="abi@example.com")
    for pid in (p2, p3, p4):
        engine.decide_join(host_id, pid, True)

    engine.start_game(
        host_id,
        spawn_positions={
            host_id: (2, 2),
            p2: (3, 2),
            p3: (4, 2),
            p4: (7, 7),
        },
    )
    return engine, host_id, p2, p3, p4


def test_public_view_strips_opponent_private_stats() -> None:
    engine, host_id, p2, p3, p4 = _setup_fow_game()
    for _ in range(3):
        engine.apply_action(host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2))

    dumped = engine.project_view(p4).model_dump()
    forbidden_keys = {"ap", "hearts", "range", "email", "token", "jury_vote_target_id"}
    for pub_player in dumped["players"]:
        assert forbidden_keys.isdisjoint(pub_player.keys())
        if pub_player["player_id"] == p2:
            assert pub_player["status"] == PlayerStatus.ELIMINATED
            assert pub_player["x"] is None and pub_player["y"] is None
            assert pub_player["killed_by_id"] == host_id
        else:
            assert pub_player["status"] == PlayerStatus.ALIVE
            assert pub_player["x"] is not None and pub_player["y"] is not None
            assert pub_player["killed_by_id"] is None


def test_self_state_accurate_per_viewer() -> None:
    engine, host_id, p2, p3, p4 = _setup_fow_game()
    engine.apply_action(p2, ActionCommand(action_type=ActionType.EXTEND_RANGE))
    engine.apply_action(p3, ActionCommand(action_type=ActionType.MOVE, target_x=4, target_y=3))

    v_host = engine.project_view(host_id)
    v_p2 = engine.project_view(p2)
    v_p3 = engine.project_view(p3)
    v_p4 = engine.project_view(p4)

    assert v_host.self_state is not None and v_host.self_state.player_id == host_id
    assert v_host.self_state.ap == 5 and v_host.self_state.range == 3
    assert v_p2.self_state is not None and v_p2.self_state.ap == 3 and v_p2.self_state.range == 4
    assert v_p3.self_state is not None and v_p3.self_state.ap == 4 and (v_p3.self_state.x, v_p3.self_state.y) == (4, 3)
    assert v_p4.self_state is not None and v_p4.self_state.ap == 5 and v_p4.self_state.hearts == 3


def test_non_lethal_hit_hides_attacker_from_victim_and_observers() -> None:
    engine, host_id, p2, p3, p4 = _setup_fow_game()
    outcome = engine.apply_action(
        p2, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p3)
    )
    assert outcome.public_event == {"type": "state_updated"}

    view_victim = engine.project_view(p3).model_dump()
    assert view_victim["self_state"]["hearts"] == 2
    assert len(view_victim["private_notices"]) == 1
    notice = view_victim["private_notices"][0]
    assert notice["kind"] == "damage_received"
    assert notice["from_player_id"] is None
    assert "Trolligarch" not in notice["message"]
    assert p2 not in notice["message"]

    for observer in (host_id, p4):
        obs_dump = engine.project_view(observer).model_dump()
        assert obs_dump["private_notices"] == []
        assert obs_dump["eliminations"] == []


def test_lethal_hit_discloses_only_final_blow_killer() -> None:
    engine, host_id, p2, p3, p4 = _setup_fow_game()
    # host_id hits p2 twice (3 -> 1 hearts); p3 strikes final blow (1 -> 0)
    engine.apply_action(host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2))
    engine.apply_action(host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2))
    lethal = engine.apply_action(p3, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2))

    assert lethal.public_event["type"] == "elimination"
    assert lethal.public_event["killer_id"] == p3
    assert lethal.public_event["victim_id"] == p2

    v_victim = engine.project_view(p2).model_dump()
    assert v_victim["self_state"]["killed_by_id"] == p3
    # First two non-lethal hits remain anonymous
    damage_notices = [n for n in v_victim["private_notices"] if n["kind"] == "damage_received"]
    assert len(damage_notices) == 2
    assert all(n["from_player_id"] is None for n in damage_notices)

    v_obs = engine.project_view(p4).model_dump()
    assert len(v_obs["eliminations"]) == 1
    assert v_obs["eliminations"][0]["killer_id"] == p3
    assert v_obs["eliminations"][0]["victim_id"] == p2


def test_give_ap_and_extend_range_invisible_to_third_parties() -> None:
    engine, host_id, p2, p3, p4 = _setup_fow_game()
    gift_outcome = engine.apply_action(
        p2, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=p3)
    )
    range_outcome = engine.apply_action(
        p2, ActionCommand(action_type=ActionType.EXTEND_RANGE)
    )
    assert gift_outcome.public_event == {"type": "state_updated"}
    assert range_outcome.public_event == {"type": "state_updated"}

    v_receiver = engine.project_view(p3).model_dump()
    assert len(v_receiver["private_notices"]) == 1
    assert v_receiver["private_notices"][0]["kind"] == "ap_received"
    assert v_receiver["private_notices"][0]["from_player_id"] == p2

    for third_party in (host_id, p4):
        obs_dump = engine.project_view(third_party).model_dump()
        assert obs_dump["private_notices"] == []
        for pub in obs_dump["players"]:
            assert "ap" not in pub and "range" not in pub


def test_host_as_player_zero_admin_leakage() -> None:
    engine, host_id, p2, p3, p4 = _setup_fow_game()
    engine.apply_action(p2, ActionCommand(action_type=ActionType.EXTEND_RANGE))
    engine.apply_action(p2, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=p3))
    engine.apply_action(p3, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2))

    host_view = engine.project_view(host_id).model_dump()
    p4_view = engine.project_view(p4).model_dump()

    # Public players list and notices must not leak opponents' AP, hearts, range, gifts, or hits to host
    assert host_view["players"] == p4_view["players"]
    assert host_view["private_notices"] == []
    assert host_view["pending_requests"] == []

    # Host attempting illegal action with 0 AP gets identical RuleViolation
    for _ in range(5):
        engine.apply_action(host_id, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=p2))
    with pytest.raises(RuleViolation) as exc:
        engine.apply_action(host_id, ActionCommand(action_type=ActionType.MOVE, target_x=2, target_y=3))
    assert exc.value.code == "INSUFFICIENT_AP"
