"""Live subprocess server and local SMTP capture helpers for opaque-box E2E tests."""

from __future__ import annotations

import asyncio
import email
from email import policy
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import httpx


def _allocate_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP socket on *host* and return the assigned port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _extract_smtp_address(arg: str) -> str:
    """Extract the bare email address from an SMTP MAIL FROM / RCPT TO argument."""
    text = arg.strip()
    if "<" in text:
        start = text.find("<")
        end = text.find(">", start + 1)
        if end != -1:
            return text[start + 1 : end].strip()
    if not text:
        return ""
    return text.split()[0].strip("<>")


def _decode_text_part(msg: email.message.Message) -> str:
    """Decode a single MIME message/part body, handling base64, QP, and UTF-8."""
    if msg.get_content_maintype() == "text":
        try:
            content = msg.get_content()
            if isinstance(content, str):
                return content.strip()
        except (LookupError, KeyError, ValueError, TypeError):
            pass

    raw_bytes = msg.get_payload(decode=True)
    if isinstance(raw_bytes, (bytes, bytearray)):
        charset = msg.get_content_charset() or "utf-8"
        try:
            return raw_bytes.decode(charset, errors="replace").strip()
        except LookupError:
            return raw_bytes.decode("utf-8", errors="replace").strip()

    payload = msg.get_payload()
    return str(payload if payload is not None else "").strip()


@dataclass(frozen=True, slots=True)
class CapturedEmail:
    """Email message captured by the local E2E SMTP sink."""

    mail_from: str
    rcpt_to: list[str]
    raw_data: str
    subject: str
    body: str
    headers: dict[str, str]


class _SmtpCaptureServer:
    """Lightweight stdlib asyncio SMTP capture server running on a daemon thread."""

    def __init__(self, host: str = "127.0.0.1") -> None:
        self.host = host
        self.port: int = 0
        self._messages: list[CapturedEmail] = []
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.AbstractServer | None = None
        self._thread: threading.Thread | None = None

    def start(self, timeout_s: float = 5.0) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run_thread,
            name="worldpeace-e2e-smtp",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=timeout_s):
            raise TimeoutError("Timed out waiting for local E2E SMTP capture server to bind.")
        if self._startup_error is not None:
            raise RuntimeError(
                f"Failed to start local E2E SMTP capture server: {self._startup_error}"
            ) from self._startup_error

    def stop(self, timeout_s: float = 3.0) -> None:
        loop = self._loop
        server = self._server
        if loop is not None and loop.is_running():
            def _shutdown() -> None:
                if server is not None:
                    server.close()
                loop.stop()

            loop.call_soon_threadsafe(_shutdown)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        self._server = None
        self._loop = None
        self._thread = None

    def get_messages(self) -> list[CapturedEmail]:
        with self._lock:
            return list(self._messages)

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            server = loop.run_until_complete(
                asyncio.start_server(self._handle_client, self.host, 0)
            )
            self._server = server
            sock = server.sockets[0]
            self.port = int(sock.getsockname()[1])
        except BaseException as exc:  # pragma: no cover - defensive
            self._startup_error = exc
            self._ready.set()
            loop.close()
            return

        self._ready.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        mail_from = ""
        rcpt_to: list[str] = []
        in_data = False
        data_lines: list[bytes] = []

        async def _send(line: str) -> None:
            writer.write((line + "\r\n").encode("utf-8"))
            await writer.drain()

        try:
            await _send(f"220 {self.host} WorldPeace-E2E-SMTP")
            while True:
                raw_line = await reader.readline()
                if not raw_line:
                    break

                if raw_line.endswith(b"\r\n"):
                    raw_no_eol = raw_line[:-2]
                elif raw_line.endswith((b"\n", b"\r")):
                    raw_no_eol = raw_line[:-1]
                else:
                    raw_no_eol = raw_line

                if in_data:
                    if raw_no_eol == b".":
                        raw_bytes = b"\r\n".join(data_lines)
                        raw_data = raw_bytes.decode("utf-8", errors="replace")
                        parsed = email.message_from_bytes(raw_bytes, policy=policy.default)
                        subject = str(parsed.get("Subject", ""))
                        headers = {k: str(v) for k, v in parsed.items()}
                        if parsed.is_multipart():
                            parts = [
                                _decode_text_part(part)
                                for part in parsed.walk()
                                if part.get_content_type() == "text/plain"
                            ]
                            body = "\n".join(p for p in parts if p).strip()
                        else:
                            body = _decode_text_part(parsed)
                        with self._lock:
                            self._messages.append(
                                CapturedEmail(
                                    mail_from=mail_from,
                                    rcpt_to=list(rcpt_to),
                                    raw_data=raw_data,
                                    subject=subject,
                                    body=body,
                                    headers=headers,
                                )
                            )
                        in_data = False
                        data_lines.clear()
                        mail_from = ""
                        rcpt_to = []
                        await _send("250 OK")
                    else:
                        if raw_no_eol.startswith(b".."):
                            raw_no_eol = raw_no_eol[1:]
                        data_lines.append(raw_no_eol)
                    continue

                line = raw_no_eol.decode("utf-8", errors="replace")

                upper = line.upper()
                if upper.startswith("EHLO"):
                    await _send(f"250-{self.host}")
                    await _send("250 SIZE 10485760")
                elif upper.startswith("HELO"):
                    await _send(f"250 {self.host}")
                elif upper == "NOOP":
                    await _send("250 OK")
                elif upper == "RSET":
                    mail_from = ""
                    rcpt_to = []
                    data_lines.clear()
                    await _send("250 OK")
                elif upper.startswith("MAIL FROM:"):
                    mail_from = _extract_smtp_address(line[10:])
                    await _send("250 OK")
                elif upper.startswith("RCPT TO:"):
                    rcpt_to.append(_extract_smtp_address(line[8:]))
                    await _send("250 OK")
                elif upper == "DATA":
                    in_data = True
                    data_lines.clear()
                    await _send("354 End data with <CR><LF>.<CR><LF>")
                elif upper == "QUIT":
                    await _send("221 Bye")
                    break
                else:
                    await _send("502 Command not implemented")
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


@dataclass
class LiveServer:
    """Handle to an isolated WorldPeace subprocess server and its capture sinks."""

    base_url: str
    ws_base_url: str
    host: str
    port: int
    db_path: Path
    email_outbox_path: Path | None
    smtp_host: str
    smtp_port: int
    process: subprocess.Popen[str]
    stdout_path: Path
    stderr_path: Path
    _log_handles: tuple[IO[str], IO[str]] = field(repr=False)
    _smtp_server: _SmtpCaptureServer | None = field(default=None, repr=False)
    _stopped: bool = field(default=False, repr=False)

    def stop(self, timeout_s: float = 5.0) -> None:
        """Stop the server process, close log handles, and shut down the SMTP sink."""
        if self._stopped:
            return
        self._stopped = True

        try:
            if self.process.poll() is None:
                if os.name == "nt":
                    try:
                        self.process.send_signal(signal.CTRL_BREAK_EVENT)
                        self.process.wait(timeout=min(1.5, timeout_s / 2))
                    except (OSError, ValueError, subprocess.TimeoutExpired):
                        pass
                if self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=timeout_s)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        try:
                            self.process.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            if os.name == "nt":
                                subprocess.run(
                                    ["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                                    capture_output=True,
                                    timeout=5.0,
                                    check=False,
                                )
        finally:
            for handle in self._log_handles:
                try:
                    handle.flush()
                except Exception:
                    pass
                try:
                    handle.close()
                except Exception:
                    pass
            if self._smtp_server is not None:
                try:
                    self._smtp_server.stop()
                except Exception:
                    pass

    def read_outbox(self) -> list[dict[str, Any]]:
        """Read JSONL email records from ``email_outbox_path``."""
        if self.email_outbox_path is None:
            raise RuntimeError("email_outbox_path is not configured on this LiveServer.")
        if not self.email_outbox_path.exists():
            return []
        text = self.email_outbox_path.read_text(encoding="utf-8")
        records: list[dict[str, Any]] = []
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped:
                records.append(json.loads(stripped))
        return records

    def read_captured_emails(self) -> list[CapturedEmail]:
        """Return emails received by the local E2E SMTP capture sink."""
        if self._smtp_server is None:
            return []
        return self._smtp_server.get_messages()

    def read_logs(self) -> tuple[str, str]:
        """Return ``(stdout, stderr)`` text captured from the server subprocess."""
        for handle in self._log_handles:
            try:
                if not handle.closed:
                    handle.flush()
            except Exception:
                pass
        stdout_text = (
            self.stdout_path.read_text(encoding="utf-8", errors="replace")
            if self.stdout_path.exists()
            else ""
        )
        stderr_text = (
            self.stderr_path.read_text(encoding="utf-8", errors="replace")
            if self.stderr_path.exists()
            else ""
        )
        return stdout_text, stderr_text


def start_live_server(
    tmp_path: Path,
    extra_env: dict[str, str] | None = None,
    timeout_s: float = 15.0,
) -> LiveServer:
    """Spawn an isolated ``python -m worldpeace`` server and wait for ``/api/health``."""
    work_dir = Path(tmp_path)
    work_dir.mkdir(parents=True, exist_ok=True)

    host = "127.0.0.1"
    port = _allocate_free_port(host)

    smtp_server = _SmtpCaptureServer(host=host)
    smtp_server.start()

    db_path = work_dir / "worldpeace_e2e.db"
    email_outbox_path = work_dir / "email_outbox.jsonl"
    stdout_path = work_dir / f"worldpeace_{port}.stdout.log"
    stderr_path = work_dir / f"worldpeace_{port}.stderr.log"

    env = {k: v for k, v in os.environ.items() if not k.startswith("WORLDPEACE_")}
    env.update(
        {
            "WORLDPEACE_HOST": host,
            "WORLDPEACE_PORT": str(port),
            "WORLDPEACE_DB_PATH": str(db_path),
            "WORLDPEACE_ENABLE_TEST_CLOCK": "1",
            "WORLDPEACE_EMAIL_MODE": "outbox",
            "WORLDPEACE_EMAIL_OUTBOX_PATH": str(email_outbox_path),
            "WORLDPEACE_SMTP_HOST": smtp_server.host,
            "WORLDPEACE_SMTP_PORT": str(smtp_server.port),
            "PYTHONUNBUFFERED": "1",
        }
    )
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})

    effective_host = env["WORLDPEACE_HOST"]
    effective_port = int(env["WORLDPEACE_PORT"])
    base_url = f"http://{effective_host}:{effective_port}"
    ws_base_url = f"ws://{effective_host}:{effective_port}"

    stdout_handle = stdout_path.open("w", encoding="utf-8")
    stderr_handle = stderr_path.open("w", encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[3]
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0

    try:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "worldpeace",
                "--host",
                effective_host,
                "--port",
                str(effective_port),
            ],
            cwd=str(repo_root),
            env=env,
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
            encoding="utf-8",
            creationflags=creationflags,
        )
    except Exception:
        stdout_handle.close()
        stderr_handle.close()
        smtp_server.stop()
        raise

    server = LiveServer(
        base_url=base_url,
        ws_base_url=ws_base_url,
        host=effective_host,
        port=effective_port,
        db_path=Path(env["WORLDPEACE_DB_PATH"]),
        email_outbox_path=Path(env["WORLDPEACE_EMAIL_OUTBOX_PATH"]),
        smtp_host=smtp_server.host,
        smtp_port=smtp_server.port,
        process=process,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        _log_handles=(stdout_handle, stderr_handle),
        _smtp_server=smtp_server,
    )

    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=1.0) as probe:
        while True:
            returncode = process.poll()
            if returncode is not None:
                server.stop()
                stdout_text, stderr_text = server.read_logs()
                raise RuntimeError(
                    f"worldpeace server exited prematurely with code {returncode} "
                    f"(port {effective_port}).\n"
                    f"--- stdout ---\n{stdout_text}\n"
                    f"--- stderr ---\n{stderr_text}"
                )

            try:
                resp = probe.get(f"{base_url}/api/health")
                if resp.status_code == 200:
                    return server
            except httpx.HTTPError:
                pass

            if time.monotonic() >= deadline:
                server.stop()
                stdout_text, stderr_text = server.read_logs()
                raise TimeoutError(
                    f"Timed out after {timeout_s:.1f}s waiting for {base_url}/api/health.\n"
                    f"--- stdout ---\n{stdout_text}\n"
                    f"--- stderr ---\n{stderr_text}"
                )

            time.sleep(0.1)
