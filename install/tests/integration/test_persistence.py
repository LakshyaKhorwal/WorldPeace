"""Integration tests for SQLite WAL persistence, token lookups, audits, and tick idempotency."""

from __future__ import annotations

import sqlite3
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import pytest

from worldpeace import (
    COUNTRIES,
    ActionCommand,
    ActionType,
    AuditEventInput,
    ConcurrencyConflictError,
    DuplicateGameError,
    GameConfig,
    GameEngine,
    GameNotFoundError,
    GameRepository,
    GameStatus,
    PlayerStatus,
    RuleViolation,
    SimulatedClock,
)


def test_sqlite_wal_pragmas_parent_dir_and_memory_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "subdir" / "worldpeace.db"
    repo = GameRepository(db_path)
    assert db_path.parent.is_dir()

    pragmas = repo.get_pragmas()
    assert pragmas["journal_mode"] == "wal"
    assert pragmas["foreign_keys"] == 1
    assert pragmas["synchronous"] == 1  # NORMAL
    assert pragmas["busy_timeout"] == 5000

    with sqlite3.connect(db_path) as raw_conn:
        jm = raw_conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(jm).lower() == "wal"
    repo.close()

    # In-memory DB also initializes cleanly
    with GameRepository(":memory:") as mem_repo:
        mem_pragmas = mem_repo.get_pragmas()
        assert mem_pragmas["foreign_keys"] == 1


def test_roundtrip_persistence_across_repository_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "roundtrip.db"
    clock = SimulatedClock(datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc))
    repo1 = GameRepository(db_path, clock=clock)

    engine, host_id, _ = GameEngine.create_game(
        "Host",
        COUNTRIES[0].code,
        host_email="host@example.com",
        config=GameConfig(max_players=5, starting_points=5, session_time_utc=time(22, 0)),
        clock=clock,
    )
    p1, _ = engine.request_join("Alice", COUNTRIES[1].code, email="alice@example.com")
    p2, _ = engine.request_join("Bob", COUNTRIES[2].code, email="bob@example.com")
    p_rej, _ = engine.request_join("Rejected", COUNTRIES[3].code)
    engine.decide_join(host_id, p1, True)
    engine.decide_join(host_id, p2, True)
    engine.decide_join(host_id, p_rej, False)
    engine.update_config(host_id, starting_points=6)
    engine.start_game(host_id, spawn_positions={host_id: (2, 2), p1: (3, 2), p2: (5, 2)})

    # Execute all 4 action types + lethal elimination + jury vote
    engine.apply_action(host_id, ActionCommand(action_type=ActionType.MOVE, target_x=2, target_y=3))
    engine.apply_action(host_id, ActionCommand(action_type=ActionType.EXTEND_RANGE))
    engine.apply_action(host_id, ActionCommand(action_type=ActionType.GIVE_AP, target_player_id=p1))
    engine.apply_action(p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2))
    engine.apply_action(p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2))
    engine.apply_action(p1, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p2))
    engine.cast_jury_vote(p2, p1)

    expected_snap = engine.export_snapshot()
    repo1.create_game(engine, audit_event=AuditEventInput(event_type="game_snapshot_created"))
    repo1.close()

    # Load from a brand-new repository instance
    repo2 = GameRepository(db_path, clock=clock)
    restored = repo2.load_game(engine.game_id, clock=clock)
    assert restored is not None
    assert restored.export_snapshot().model_dump() == expected_snap.model_dump()
    for viewer in (host_id, p1, p2, p_rej):
        assert (
            restored.project_view(viewer).model_dump()
            == engine.project_view(viewer).model_dump()
        )
    repo2.close()


def test_player_and_host_token_lookup_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "tokens.db"
    clock = SimulatedClock(datetime(2026, 1, 1, 18, 0, tzinfo=timezone.utc))
    repo = GameRepository(db_path, clock=clock)

    engine, host_id, host_token = GameEngine.create_game("Host", COUNTRIES[0].code, clock=clock)
    p1, t1 = engine.request_join("Alice", COUNTRIES[1].code)
    p2, t2 = engine.request_join("Bob", COUNTRIES[2].code)
    repo.create_game(engine)

    # Host is APPROVED + is_host=True; p1/p2 are PENDING + is_host=False
    assert repo.resolve_host_token(host_token) is not None
    assert repo.resolve_host_token(host_token).player_id == host_id  # type: ignore[union-attr]
    assert repo.resolve_host_token(t1) is None
    assert repo.resolve_token(t1).status == PlayerStatus.PENDING  # type: ignore[union-attr]
    assert repo.resolve_token("nonexistent-token") is None

    # Approve p1, reject p2, start game, eliminate p1
    engine.decide_join(host_id, p1, True)
    engine.decide_join(host_id, p2, False)
    engine.update_config(host_id, starting_points=3)
    engine.start_game(host_id, spawn_positions={host_id: (1, 1), p1: (2, 1)})
    repo.save_game(engine)

    assert repo.resolve_token(t1).status == PlayerStatus.ALIVE  # type: ignore[union-attr]
    assert repo.resolve_token(t2).status == PlayerStatus.REJECTED  # type: ignore[union-attr]

    for _ in range(3):
        engine.apply_action(host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=p1))
    repo.save_game(engine)
    assert repo.resolve_token(t1).status == PlayerStatus.ELIMINATED  # type: ignore[union-attr]
    assert len(repo.list_tokens_for_game(engine.game_id)) == 3
    repo.close()


def test_list_active_games_status_filtering_and_delete(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
    repo = GameRepository(tmp_path / "list.db", clock=clock)

    # 1. LOBBY
    g_lobby, _, _ = GameEngine.create_game("H1", COUNTRIES[0].code, game_id="g_lobby", clock=clock)
    repo.create_game(g_lobby)

    # 2. ACTIVE
    g_active, ha, _ = GameEngine.create_game("H2", COUNTRIES[0].code, game_id="g_active", clock=clock)
    pa, _ = g_active.request_join("A2", COUNTRIES[1].code)
    g_active.decide_join(ha, pa, True)
    g_active.start_game(ha, spawn_positions={ha: (0, 0), pa: (2, 0)})
    repo.create_game(g_active)

    # 3. FINISHED
    g_fin, hf, _ = GameEngine.create_game(
        "H3",
        COUNTRIES[0].code,
        game_id="g_fin",
        config=GameConfig(starting_points=3),
        clock=clock,
    )
    pf, _ = g_fin.request_join("F2", COUNTRIES[1].code)
    g_fin.decide_join(hf, pf, True)
    g_fin.start_game(hf, spawn_positions={hf: (0, 0), pf: (1, 0)})
    for _ in range(3):
        g_fin.apply_action(hf, ActionCommand(action_type=ActionType.ATTACK, target_player_id=pf))
    assert g_fin.status == GameStatus.FINISHED
    repo.create_game(g_fin)

    assert [s.game_id for s in repo.list_active_games()] == ["g_active"]
    assert repo.list_active_game_ids() == ["g_active"]
    assert [s.game_id for s in repo.list_games(status=GameStatus.LOBBY)] == ["g_lobby"]
    assert [s.game_id for s in repo.list_games(status=GameStatus.FINISHED)] == ["g_fin"]
    assert len(repo.list_games()) == 3

    assert repo.delete_game("g_active") is True
    assert repo.delete_game("g_active") is False
    assert repo.list_active_game_ids() == []
    assert repo.list_tokens_for_game("g_active") == []
    repo.close()


def test_audit_event_log_and_foreign_key_enforcement(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.db"
    clock = SimulatedClock(datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
    repo = GameRepository(db_path, clock=clock)

    eng, hid, _ = GameEngine.create_game("H", COUNTRIES[0].code, game_id="g_audit", clock=clock)
    repo.create_game(
        eng,
        audit_event=AuditEventInput(event_type="created", actor_id=hid, payload={"k": 1}),
    )
    p2, _ = eng.request_join("P2", COUNTRIES[1].code)
    eng.decide_join(hid, p2, True)
    repo.save_game(
        eng,
        audit_event=AuditEventInput(event_type="approved", actor_id=hid, payload={"target": p2}),
    )
    repo.append_audit_event(eng.game_id, eng.state_seq + 1, "manual_note", payload={"note": "ok"})

    all_events = repo.list_audit_events(eng.game_id)
    assert [e.event_type for e in all_events] == ["created", "approved", "manual_note"]
    assert len(repo.list_audit_events(eng.game_id, since_seq=eng.state_seq)) == 2
    assert len(repo.list_audit_events(eng.game_id, limit=1)) == 1

    # Orphan game_id violates foreign key constraint
    with pytest.raises(sqlite3.IntegrityError):
        repo.append_audit_event("missing_game", 1, "orphan_event")
    repo.close()


def test_zero_point_player_and_jury_vote_preservation_across_reload(tmp_path: Path) -> None:
    db_path = tmp_path / "zero_jury.db"
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    repo1 = GameRepository(db_path, clock=clock)

    eng, host_id, _ = GameEngine.create_game(
        "Host",
        COUNTRIES[0].code,
        config=GameConfig(max_players=5, starting_points=10),
        clock=clock,
    )
    p_zero, _ = eng.request_join("Zero", COUNTRIES[1].code)
    j1, _ = eng.request_join("J1", COUNTRIES[2].code)
    j2, _ = eng.request_join("J2", COUNTRIES[3].code)
    j3, _ = eng.request_join("J3", COUNTRIES[4].code)
    for pid in (p_zero, j1, j2, j3):
        eng.decide_join(host_id, pid, True)

    eng.start_game(
        host_id,
        spawn_positions={host_id: (5, 5), p_zero: (2, 2), j1: (5, 4), j2: (6, 5), j3: (4, 5)},
    )
    # p_zero spends all 10 AP to reach 0 AP
    for _ in range(5):
        eng.apply_action(p_zero, ActionCommand(action_type=ActionType.EXTEND_RANGE))
    assert eng.project_view(p_zero).self_state.ap == 0  # type: ignore[union-attr]

    for juror in (j1, j2, j3):
        for _ in range(3):
            eng.apply_action(
                host_id, ActionCommand(action_type=ActionType.ATTACK, target_player_id=juror)
            )
        eng.cast_jury_vote(juror, p_zero)

    repo1.create_game(eng)
    repo1.close()

    repo2 = GameRepository(db_path, clock=clock)
    reloaded = repo2.load_game(eng.game_id, clock=clock)
    assert reloaded is not None
    assert reloaded.get_player_status(p_zero) == PlayerStatus.ALIVE
    assert reloaded.project_view(j1).self_state.jury_vote_target_id == p_zero  # type: ignore[union-attr]
    with pytest.raises(RuleViolation) as exc:
        reloaded.apply_action(
            p_zero, ActionCommand(action_type=ActionType.MOVE, target_x=2, target_y=3)
        )
    assert exc.value.code == "INSUFFICIENT_AP"

    tick_res = reloaded.advance_session_tick(datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc))
    assert tick_res.jury_bonus_recipients == [p_zero]
    assert reloaded.project_view(p_zero).self_state.ap == 2  # type: ignore[union-attr]
    repo2.close()


def test_session_tick_idempotency_and_unique_constraint(tmp_path: Path) -> None:
    db_path = tmp_path / "ticks.db"
    clock = SimulatedClock(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))
    repo = GameRepository(db_path, clock=clock)

    eng, hid, _ = GameEngine.create_game("Host", COUNTRIES[0].code, game_id="g_tick", clock=clock)
    p2, _ = eng.request_join("P2", COUNTRIES[1].code)
    eng.decide_join(hid, p2, True)
    eng.start_game(hid, spawn_positions={hid: (0, 0), p2: (3, 3)})
    repo.create_game(eng)

    b1_utc = datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc)
    b1_naive = datetime(2026, 1, 1, 22, 0)
    b1_plus2 = datetime(2026, 1, 2, 0, 0, tzinfo=timezone(timedelta(hours=2)))
    b1_z = "2026-01-01T22:00:00Z"

    tick1 = eng.advance_session_tick(b1_utc)
    assert repo.save_session_tick(eng, b1_utc, tick1) is True
    seq_after_1 = eng.state_seq
    events_before_dup = len(repo.list_audit_events("g_tick"))

    # Equivalent UTC representations must be rejected as duplicates without mutating state
    for dup_key in (b1_utc, b1_naive, b1_plus2, b1_z):
        assert repo.has_session_tick("g_tick", dup_key) is True
        dup_eng = repo.load_game("g_tick", clock=clock)
        assert dup_eng is not None
        dup_res = dup_eng.advance_session_tick(b1_utc)
        assert repo.save_session_tick(dup_eng, dup_key, dup_res) is False
        assert repo.load_snapshot("g_tick").state_seq == seq_after_1  # type: ignore[union-attr]
        assert len(repo.list_audit_events("g_tick")) == events_before_dup

    # Raw SQL duplicate INSERT violates UNIQUE(game_id, boundary_ts)
    with pytest.raises(sqlite3.IntegrityError):
        repo._conn.execute(  # noqa: SLF001
            """
            INSERT INTO session_ticks (
                game_id, boundary_ts, session_number, state_seq,
                acquisitions_count, jury_bonus_count, summary_line, applied_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            ("g_tick", b1_utc.isoformat(), 1, seq_after_1, 2, 0, "dup", b1_utc.isoformat()),
        )

    # Manual test key and next 24h boundary both succeed
    cur_eng = repo.load_game("g_tick", clock=clock)
    assert cur_eng is not None
    manual_res = cur_eng.advance_session_tick(b1_utc)
    assert repo.commit_session_tick(cur_eng, "manual:session:2", manual_res, is_manual=True) is True

    b2_utc = b1_utc + timedelta(hours=24)
    tick3 = cur_eng.advance_session_tick(b2_utc)
    assert repo.save_session_tick(cur_eng, b2_utc, tick3) is True
    ticks = repo.list_session_ticks("g_tick")
    assert len(ticks) == 3
    assert ticks[1].boundary_ts == "manual:session:2"
    assert ticks[1].is_manual is True

    # Invalid boundary_ts strings (non-ISO without manual: prefix, or control/line-sep injection) are rejected
    for bad_boundary in (
        "not-a-timestamp",
        "manual:bad\nline",
        "manual:bad\rline",
        "manual:bad\u2028line",
        "manual:bad\u2029line",
        "manual:bad\x85line",
        "manual:bad\x00line",
        "manual:bad\x7fline",
        "2026-01-01T22:00:00Z\u2028",
        "2026-01-01T22:00:00Z\x00",
        "   ",
    ):
        with pytest.raises(ValueError):
            repo.has_session_tick("g_tick", bad_boundary)
        with pytest.raises(ValueError):
            repo.commit_session_tick(cur_eng, bad_boundary, manual_res, is_manual=True)
    repo.close()


def test_optimistic_concurrency_and_error_paths(tmp_path: Path) -> None:
    clock = SimulatedClock(datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
    repo = GameRepository(tmp_path / "occ.db", clock=clock)

    eng, hid, _ = GameEngine.create_game(
        "Host",
        COUNTRIES[0].code,
        game_id="g_occ",
        config=GameConfig(starting_points=3),
        clock=clock,
    )
    p2, _ = eng.request_join("P2", COUNTRIES[1].code)
    eng.decide_join(hid, p2, True)
    eng.start_game(hid, spawn_positions={hid: (0, 0), p2: (1, 0)})
    repo.create_game(eng)

    with pytest.raises(DuplicateGameError):
        repo.create_game(eng)

    missing, _, _ = GameEngine.create_game("M", COUNTRIES[2].code, game_id="missing", clock=clock)
    with pytest.raises(GameNotFoundError):
        repo.save_game(missing)

    current_seq = eng.state_seq
    stale_snap = eng.export_snapshot()

    eng.apply_action(hid, ActionCommand(action_type=ActionType.MOVE, target_x=0, target_y=1))
    repo.save_game(eng, expected_seq=current_seq)
    events_before = len(repo.list_audit_events("g_occ"))

    # Stale expected_seq fails and rolls back atomically
    with pytest.raises(ConcurrencyConflictError) as exc:
        repo.save_game(
            eng,
            expected_seq=current_seq,
            audit_event=AuditEventInput(event_type="should_rollback"),
        )
    assert exc.value.expected_seq == current_seq
    assert exc.value.actual_seq == eng.state_seq
    assert len(repo.list_audit_events("g_occ")) == events_before

    # Regressive snapshot state_seq fails even without expected_seq
    with pytest.raises(ConcurrencyConflictError):
        repo.save_game(
            stale_snap,
            audit_event=AuditEventInput(event_type="should_rollback_too"),
        )
    assert len(repo.list_audit_events("g_occ")) == events_before
    repo.close()
