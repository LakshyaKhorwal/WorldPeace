"""Unit tests for grid scaling, Euclidean vicinity, country catalog, clock, and lobby controls."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import pytest

from worldpeace import (
    COUNTRIES,
    INITIAL_HEARTS,
    INITIAL_RANGE,
    GameConfig,
    GameEngine,
    GameStatus,
    PlayerStatus,
    RuleViolation,
    SimulatedClock,
    compute_grid_size,
    get_country,
    in_vicinity,
)


def test_compute_grid_size_rejects_lt_2() -> None:
    for invalid in (1, 0, -1, -10, True, False):
        with pytest.raises(ValueError):
            compute_grid_size(invalid)  # type: ignore[arg-type]


def test_compute_grid_size_exact_values() -> None:
    expected = {2: 6, 3: 7, 4: 8, 5: 9, 9: 12, 14: 15, 17: 17, 25: 20}
    for player_count, expected_n in expected.items():
        assert compute_grid_size(player_count) == expected_n


def test_compute_grid_size_monotonic_and_capacity() -> None:
    prev = 0
    for p in range(2, 201):
        n = compute_grid_size(p)
        assert n >= 5
        assert n * n >= 16 * p > p
        assert n >= prev
        prev = n


def test_in_vicinity_range_3_boundaries() -> None:
    center = (5, 5)
    in_offsets = [
        (0, 0),
        (3, 0),
        (-3, 0),
        (0, 3),
        (0, -3),
        (2, 2),
        (2, -2),
        (-2, 2),
        (-2, -2),
        (2, 1),
        (-1, -2),
    ]
    out_offsets = [
        (3, 1),
        (3, -1),
        (-3, 1),
        (-3, -1),
        (1, 3),
        (-3, 2),
        (4, 0),
        (-4, 0),
        (0, 4),
    ]
    for dx, dy in in_offsets:
        assert in_vicinity(center, (center[0] + dx, center[1] + dy), 3) is True
    for dx, dy in out_offsets:
        assert in_vicinity(center, (center[0] + dx, center[1] + dy), 3) is False


def test_in_vicinity_range_4_boundaries() -> None:
    center = (5, 5)
    in_offsets = [
        (-3, 1),
        (3, 2),
        (3, -2),
        (-3, 2),
        (-3, -2),
        (4, 0),
        (-4, 0),
        (0, 4),
        (0, -4),
    ]
    out_offsets = [
        (4, 1),
        (4, -1),
        (-4, 1),
        (-4, -1),
        (3, 3),
        (-3, -3),
    ]
    for dx, dy in in_offsets:
        assert in_vicinity(center, (center[0] + dx, center[1] + dy), 4) is True
    for dx, dy in out_offsets:
        assert in_vicinity(center, (center[0] + dx, center[1] + dy), 4) is False


def test_in_vicinity_negative_range_false() -> None:
    assert in_vicinity((5, 5), (5, 5), -1) is False
    assert in_vicinity((5, 5), (5, 6), -1) is False


def test_country_catalog_size_and_video_countries() -> None:
    assert len(COUNTRIES) >= 40
    codes = [c.code for c in COUNTRIES]
    names = [c.name for c in COUNTRIES]
    assert len(set(codes)) == len(COUNTRIES)
    assert len(set(names)) == len(COUNTRIES)

    video_codes = {
        "GG", "MN", "KG", "LK", "AZ", "NO", "IS", "MU", "CH",
        "SA", "GB", "VU", "RO", "BN", "KM", "LV", "TD",
    }
    assert video_codes.issubset(set(codes))
    assert get_country(" no ") == get_country("NO")
    assert get_country("ZZ") is None


def test_simulated_clock_utc_and_advance() -> None:
    naive = datetime(2026, 1, 1, 22, 0, 0)
    clock = SimulatedClock(naive)
    assert clock.now().tzinfo == timezone.utc
    advanced = clock.advance(timedelta(hours=24))
    assert advanced == datetime(2026, 1, 2, 22, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError):
        clock.advance(timedelta(seconds=-1))


@pytest.mark.parametrize("player_count", [2, 4, 9, 14, 25])
def test_start_game_spawns_unique_in_bounds(player_count: int) -> None:
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    config = GameConfig(max_players=30, starting_points=2)
    engine, host_id, _ = GameEngine.create_game(
        "Host",
        COUNTRIES[0].code,
        config=config,
        clock=clock,
        rng=random.Random(42),
    )
    for idx in range(1, player_count):
        pid, _ = engine.request_join(f"Player{idx}", COUNTRIES[idx].code)
        assert engine.decide_join(host_id, pid, True) == PlayerStatus.APPROVED

    pending_id, _ = engine.request_join("LatePending", COUNTRIES[player_count].code)
    grid_size = engine.start_game(host_id)
    assert grid_size == compute_grid_size(player_count)
    assert engine.status == GameStatus.ACTIVE

    host_view = engine.project_view(host_id)
    assert len(host_view.players) == player_count
    assert all(p.player_id != pending_id for p in host_view.players)

    coords: set[tuple[int, int]] = set()
    for p in host_view.players:
        assert p.status == PlayerStatus.ALIVE
        assert p.x is not None and p.y is not None
        assert 0 <= p.x < grid_size
        assert 0 <= p.y < grid_size
        coords.add((p.x, p.y))
        viewer_self = engine.project_view(p.player_id).self_state
        assert viewer_self is not None
        assert viewer_self.hearts == INITIAL_HEARTS
        assert viewer_self.range == INITIAL_RANGE
        assert viewer_self.ap == 2

    assert len(coords) == player_count


def test_lobby_host_5_controls_and_registration_guards() -> None:
    engine, host_id, _ = GameEngine.create_game("Quinn", "SA", config=GameConfig(starting_points=0))
    assert engine.get_player_status(host_id) == PlayerStatus.APPROVED
    assert engine.config.starting_points == 0

    with pytest.raises(RuleViolation) as exc:
        engine.request_join("  quinn ", "NO")
    assert exc.value.code == "DUPLICATE_NAME"

    with pytest.raises(RuleViolation) as exc:
        engine.request_join("Another", "sa")
    assert exc.value.code == "DUPLICATE_COUNTRY"

    with pytest.raises(RuleViolation) as exc:
        engine.request_join("Another", "ZZ")
    assert exc.value.code == "INVALID_COUNTRY"

    with pytest.raises(RuleViolation) as exc:
        engine.start_game(host_id)
    assert exc.value.code == "NOT_ENOUGH_PLAYERS"

    p2_id, _ = engine.request_join("Trolligarch", "NO")

    with pytest.raises(RuleViolation) as exc:
        engine.update_config(p2_id, max_players=5)
    assert exc.value.code == "UNAUTHORIZED_HOST"

    with pytest.raises(RuleViolation) as exc:
        engine.decide_join(p2_id, p2_id, True)
    assert exc.value.code == "UNAUTHORIZED_HOST"

    with pytest.raises(RuleViolation) as exc:
        engine.start_game(p2_id)
    assert exc.value.code == "UNAUTHORIZED_HOST"

    with pytest.raises(RuleViolation) as exc:
        engine.update_config(host_id, max_players=1)
    assert exc.value.code == "INVALID_CONFIG"

    with pytest.raises(RuleViolation) as exc:
        engine.update_config(host_id, starting_points=-1)
    assert exc.value.code == "INVALID_CONFIG"

    updated = engine.update_config(
        host_id,
        max_players=2,
        session_time_utc="22:00:00Z",
        starting_points=0,
    )
    assert updated.max_players == 2
    assert updated.starting_points == 0

    assert engine.decide_join(host_id, p2_id, True) == PlayerStatus.APPROVED

    with pytest.raises(RuleViolation) as exc:
        engine.request_join("Overflow", "IS")
    assert exc.value.code == "LOBBY_FULL"

    grid_size = engine.start_game(host_id)
    assert grid_size == 6

    with pytest.raises(RuleViolation) as exc:
        engine.update_config(host_id, starting_points=5)
    assert exc.value.code == "GAME_ALREADY_STARTED"

    with pytest.raises(RuleViolation) as exc:
        engine.request_join("PostStart", "CH")
    assert exc.value.code == "GAME_ALREADY_STARTED"

    with pytest.raises(RuleViolation) as exc:
        engine.decide_join(host_id, p2_id, False)
    assert exc.value.code == "GAME_ALREADY_STARTED"
