"""Per-game asyncio locking and non-blocking WebSocket fan-out hub."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from worldpeace.clock import Clock
from worldpeace.engine import GameEngine
from worldpeace.models import GameSnapshot, PlayerGameView, RuleViolation

_QUEUE_STOP = object()


async def _safe_close_ws(websocket: WebSocket, code: int = 1001) -> None:
    try:
        await asyncio.wait_for(websocket.close(code=code), timeout=0.5)
    except Exception:
        pass


@dataclass(eq=False)
class WsConnection:
    """Registered WebSocket client with bounded FIFO outbound queue."""

    game_id: str
    player_id: str
    token: str
    websocket: WebSocket
    queue: asyncio.Queue[str | object]
    writer_task: asyncio.Task[None] | None = field(default=None, repr=False)
    closed: bool = False


class WebSocketHub:
    """Owns per-game asyncio locks and non-blocking personalized state_sync fan-out."""

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        queue_maxsize: int = 256,
        send_timeout_s: float = 2.0,
    ) -> None:
        if queue_maxsize < 1:
            raise ValueError("queue_maxsize must be >= 1.")
        if send_timeout_s <= 0:
            raise ValueError("send_timeout_s must be > 0.")
        self._clock = clock
        self._queue_maxsize = int(queue_maxsize)
        self._send_timeout_s = float(send_timeout_s)
        self._locks: dict[str, asyncio.Lock] = {}
        self._games: dict[str, set[WsConnection]] = {}
        self._ws_index: dict[WebSocket, WsConnection] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()

    def lock_for(self, game_id: str) -> asyncio.Lock:
        """Return the canonical per-game asyncio.Lock (compatible with SessionScheduler)."""
        lock = self._locks.get(game_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[game_id] = lock
        return lock

    def connection_count(self, game_id: str | None = None) -> int:
        """Return active WebSocket connection count (for a game or globally)."""
        if game_id is not None:
            return len(self._games.get(game_id, ()))
        return sum(len(conns) for conns in self._games.values())

    def _schedule_close(self, websocket: WebSocket, code: int = 1001) -> None:
        task = asyncio.create_task(_safe_close_ws(websocket, code=code))
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    def _remove_connection(self, conn: WsConnection) -> None:
        conns = self._games.get(conn.game_id)
        if conns is not None:
            conns.discard(conn)
            if not conns:
                self._games.pop(conn.game_id, None)
        self._ws_index.pop(conn.websocket, None)

    def _evict_connection(self, conn: WsConnection, *, close_code: int = 1008) -> None:
        if conn.closed:
            self._remove_connection(conn)
            return
        conn.closed = True
        self._remove_connection(conn)
        writer = conn.writer_task
        current = asyncio.current_task()
        if writer is not None and not writer.done() and writer is not current:
            writer.cancel()
        self._schedule_close(conn.websocket, code=close_code)

    async def _writer_loop(self, conn: WsConnection) -> None:
        try:
            while True:
                item = await conn.queue.get()
                if item is _QUEUE_STOP:
                    break
                if conn.closed:
                    break
                assert isinstance(item, str)
                try:
                    await asyncio.wait_for(
                        conn.websocket.send_text(item),
                        timeout=self._send_timeout_s,
                    )
                except (TimeoutError, WebSocketDisconnect, RuntimeError, OSError, Exception):
                    conn.closed = True
                    self._remove_connection(conn)
                    await _safe_close_ws(conn.websocket, code=1001)
                    break
        except asyncio.CancelledError:
            pass

    def _enqueue_text(self, conn: WsConnection, serialized: str) -> bool:
        if conn.closed:
            return False
        try:
            conn.queue.put_nowait(serialized)
            return True
        except asyncio.QueueFull:
            self._evict_connection(conn, close_code=1008)
            return False

    async def connect(
        self,
        game_id: str,
        player_id: str,
        websocket: WebSocket,
        *,
        token: str = "",
        initial_view: PlayerGameView | None = None,
    ) -> WsConnection:
        """Register an accepted WebSocket connection and optionally enqueue initial state_sync."""
        queue: asyncio.Queue[str | object] = asyncio.Queue(maxsize=self._queue_maxsize)
        conn = WsConnection(
            game_id=game_id,
            player_id=player_id,
            token=token,
            websocket=websocket,
            queue=queue,
        )
        conn.writer_task = asyncio.create_task(
            self._writer_loop(conn),
            name=f"ws-writer-{game_id}-{player_id}",
        )
        self._games.setdefault(game_id, set()).add(conn)
        self._ws_index[websocket] = conn

        if initial_view is not None:
            frame = {
                "type": "state_sync",
                "state_seq": initial_view.state_seq,
                "view": initial_view.model_dump(mode="json"),
            }
            self._enqueue_text(conn, json.dumps(frame, ensure_ascii=False))
        return conn

    async def disconnect(self, conn_or_ws: WsConnection | WebSocket) -> None:
        """Unregister a WebSocket connection and stop its writer task cleanly."""
        conn = (
            conn_or_ws
            if isinstance(conn_or_ws, WsConnection)
            else self._ws_index.get(conn_or_ws)
        )
        if conn is None:
            return
        conn.closed = True
        self._remove_connection(conn)
        writer = conn.writer_task
        if writer is not None and not writer.done():
            writer.cancel()
            try:
                await writer
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    async def send_error(
        self,
        conn_or_ws: WsConnection | WebSocket,
        code: str,
        detail: str,
    ) -> bool:
        """Send an action_error frame exclusively to a single client."""
        payload = json.dumps(
            {"type": "action_error", "code": code, "detail": detail},
            ensure_ascii=False,
        )
        conn = (
            conn_or_ws
            if isinstance(conn_or_ws, WsConnection)
            else self._ws_index.get(conn_or_ws)
        )
        if conn is not None:
            return self._enqueue_text(conn, payload)
        if isinstance(conn_or_ws, WebSocket):
            try:
                await asyncio.wait_for(
                    conn_or_ws.send_text(payload),
                    timeout=self._send_timeout_s,
                )
                return True
            except Exception:
                return False
        return False

    async def broadcast_engine(
        self,
        engine: GameEngine,
        *,
        event: dict[str, Any] | None = None,
    ) -> int:
        """Project per-player Fog-of-War state_sync frames and enqueue non-blockingly.

        Callers MUST already hold lock_for(engine.game_id); this method never acquires the lock.
        """
        conns = list(self._games.get(engine.game_id, ()))
        if not conns:
            return 0

        serialized_by_player: dict[str, str] = {}
        delivered = 0

        for conn in conns:
            if conn.closed:
                self._remove_connection(conn)
                continue
            serialized = serialized_by_player.get(conn.player_id)
            if serialized is None:
                try:
                    view_dict = engine.project_view(conn.player_id).model_dump(mode="json")
                except RuleViolation:
                    self._evict_connection(conn, close_code=1008)
                    continue
                frame: dict[str, Any] = {
                    "type": "state_sync",
                    "state_seq": view_dict["state_seq"],
                    "view": view_dict,
                }
                if event is not None:
                    frame["event"] = event
                serialized = json.dumps(frame, ensure_ascii=False)
                serialized_by_player[conn.player_id] = serialized

            if self._enqueue_text(conn, serialized):
                delivered += 1

        return delivered

    async def broadcast_snapshot(
        self,
        snapshot: GameSnapshot,
        *,
        event: dict[str, Any] | None = None,
    ) -> int:
        """Broadcast a committed GameSnapshot to all connected clients for that game.

        Callers (including SessionScheduler.on_tick_committed) MUST already hold lock_for(game_id).
        """
        if not self._games.get(snapshot.game_id):
            return 0
        engine = GameEngine.from_snapshot(snapshot, clock=self._clock)
        return await self.broadcast_engine(engine, event=event)

    async def close_game(self, game_id: str, code: int = 1001) -> None:
        """Close and unregister all WebSocket connections for a single game."""
        conns = list(self._games.pop(game_id, ()))
        for conn in conns:
            conn.closed = True
            self._ws_index.pop(conn.websocket, None)
            writer = conn.writer_task
            if writer is not None and not writer.done():
                writer.cancel()
                try:
                    await writer
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
            await _safe_close_ws(conn.websocket, code=code)

    async def close_all(self, code: int = 1001) -> None:
        """Close all WebSocket connections across all games during shutdown."""
        for game_id in list(self._games.keys()):
            await self.close_game(game_id, code=code)
        if self._cleanup_tasks:
            await asyncio.gather(*list(self._cleanup_tasks), return_exceptions=True)
            self._cleanup_tasks.clear()
