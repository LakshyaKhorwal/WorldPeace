"""FastAPI application factory, lifespan wiring, and static UI mounting."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from worldpeace.api import register_exception_handlers, router as api_router
from worldpeace.clock import Clock, SimulatedClock, SystemClock
from worldpeace.config import Settings, get_settings
from worldpeace.models import GameSnapshot, SessionTickResult
from worldpeace.notifier import EmailNotifier, build_notifier
from worldpeace.scheduler import SessionScheduler
from worldpeace.storage import GameRepository
from worldpeace.ws_hub import WebSocketHub

_FALLBACK_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>WorldPeace</title>
</head>
<body>
  <main>
    <h1>WorldPeace</h1>
    <p>Authoritative host server is running.</p>
  </main>
</body>
</html>
"""


def create_app(
    settings: Settings | None = None,
    *,
    clock: Clock | None = None,
    notifier: EmailNotifier | None = None,
) -> FastAPI:
    """Create and configure the authoritative WorldPeace FastAPI application."""
    resolved_settings = settings if settings is not None else get_settings()
    if clock is not None:
        resolved_clock = clock
    elif resolved_settings.clock_mode == "simulated":
        resolved_clock = SimulatedClock()
    else:
        resolved_clock = SystemClock()

    resolved_notifier = (
        notifier if notifier is not None else build_notifier(resolved_settings)
    )
    repo = GameRepository(resolved_settings.db_path, clock=resolved_clock)
    hub = WebSocketHub(clock=resolved_clock)

    async def _on_tick_committed(
        snapshot: GameSnapshot,
        result: SessionTickResult,
    ) -> None:
        await hub.broadcast_snapshot(
            snapshot,
            event={
                "type": "session_tick",
                "session_number": result.session_number,
                "summary": result.summary_line,
                "jury_bonus_recipients": list(result.jury_bonus_recipients),
            },
        )

    scheduler = SessionScheduler(
        repo,
        resolved_notifier,
        resolved_clock,
        lock_provider=hub.lock_for,
        poll_interval_seconds=resolved_settings.scheduler_poll_seconds,
        on_tick_committed=_on_tick_committed,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await scheduler.start()
        try:
            yield
        finally:
            await scheduler.stop()
            await hub.close_all()
            repo.close()

    app = FastAPI(title="WorldPeace", version="0.1.0", lifespan=lifespan)
    app.state.settings = resolved_settings
    app.state.clock = resolved_clock
    app.state.repo = repo
    app.state.notifier = resolved_notifier
    app.state.hub = hub
    app.state.scheduler = scheduler

    register_exception_handlers(app)
    app.include_router(api_router)

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    async def root_index() -> Response:
        index_path = static_dir / "index.html"
        if index_path.is_file():
            return FileResponse(index_path)
        return HTMLResponse(content=_FALLBACK_HTML)

    return app
