"""Tier 4 Real-World Clean-Checkout Subprocess Startup & R5 Compliance Test (Scenario S10).

Strictly opaque-box: ZERO imports from ``worldpeace.*``.
Collection-safe: ZERO top-level runtime imports from ``playwright``.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

import httpx
import pytest


_REPO_ROOT = Path(__file__).resolve().parents[2]
# Repository top level: LICENSE, ATTRIBUTIONS.md and docs/ live one level above install/.
_TOP_ROOT = _REPO_ROOT.parent


def _allocate_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP socket on *host* and return its port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _stop_process(proc: subprocess.Popen[str]) -> None:
    """Cleanly stop a spawned server subprocess on Windows or POSIX."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
        return
    except subprocess.TimeoutExpired:
        pass
    proc.kill()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=5.0,
                check=False,
            )


@pytest.mark.tier4
def test_f17_t4_s10_clean_checkout_startup_docs_and_r5_compliance(tmp_path: Path) -> None:
    """[S10] Clean-checkout isolated venv startup, docs, rules spec & R5 attribution compliance.

    - Scenario: S10
    - Feature IDs: F1, F17, F18
    - Tier: Tier 4 (Real-World Clean-Checkout Verification)
    - Technique: Workload / Clean-Checkout Subprocess Verification
    - ORIGINAL_REQUEST.md: R1, R5, AC1, AC8, AC10
    """
    checkout = tmp_path / "clean_checkout"
    checkout.mkdir(parents=True, exist_ok=True)

    required_files = (
        "README.md",
        "ATTRIBUTIONS.md",
        "LICENSE",
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        ".env.example",
        "Dockerfile",
    )
    for rel in required_files:
        src_file = (_TOP_ROOT if rel in ("ATTRIBUTIONS.md", "LICENSE") else _REPO_ROOT) / rel
        assert src_file.is_file(), f"Required repository file missing: {src_file}"
        shutil.copy2(src_file, checkout / rel)

    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.db", "*.jsonl", ".git")
    for rel_dir in ("docs", "src"):
        src_dir = (_TOP_ROOT if rel_dir == "docs" else _REPO_ROOT) / rel_dir
        assert src_dir.is_dir(), f"Required repository directory missing: {src_dir}"
        shutil.copytree(src_dir, checkout / rel_dir, ignore=ignore)

    # Verify README.md, docs/RULES_SPEC.md & ATTRIBUTIONS.md (R5) inside clean checkout
    readme_text = (checkout / "README.md").read_text(encoding="utf-8")
    assert "python -m worldpeace" in readme_text
    assert "WORLDPEACE_" in readme_text

    rules_spec = (checkout / "docs" / "RULES_SPEC.md").read_text(encoding="utf-8")
    for required_token in (
        "MMjpej5Bcpo",
        "z3s3cQkxaTo",
        "t9WMNuyjm4w",
        "move",
        "attack",
        "give_ap",
        "extend_range",
        "Jury",
        "Zero-Point",
    ):
        assert required_token.casefold() in rules_spec.casefold(), (
            f"docs/RULES_SPEC.md missing {required_token!r}"
        )

    attr_text = (checkout / "ATTRIBUTIONS.md").read_text(encoding="utf-8")
    attr_lower = attr_text.casefold()
    assert "license" in attr_lower
    assert "http" in attr_lower
    for outreach_phrase in (
        "permission requested",
        "awaiting permission",
        "asked for permission",
        "contacted author for permission",
    ):
        assert outreach_phrase not in attr_lower, f"R5 violation phrase in ATTRIBUTIONS.md: {outreach_phrase!r}"

    for raw_line in (checkout / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        pkg = re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0].strip()
        if pkg:
            assert pkg.casefold() in attr_lower, f"requirements.txt dependency {pkg!r} missing in ATTRIBUTIONS.md"

    # Create isolated venv (--system-site-packages for offline reproducibility)
    venv_dir = tmp_path / "venv"
    venv_create = subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert venv_create.returncode == 0, (
        f"venv creation failed ({venv_create.returncode}):\n"
        f"stdout={venv_create.stdout}\nstderr={venv_create.stderr}"
    )

    venv_python = (
        venv_dir / "Scripts" / "python.exe"
        if os.name == "nt"
        else venv_dir / "bin" / "python"
    )
    assert venv_python.is_file(), f"Missing venv python executable: {venv_python}"

    # Check if setuptools is available in the venv for offline package installation
    has_setuptools = subprocess.run(
        [str(venv_python), "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('setuptools') else 1)"],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    ).returncode == 0

    use_pythonpath = True
    if has_setuptools:
        pip_install = subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--no-build-isolation", "--no-deps", str(checkout)],
            cwd=str(checkout),
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )
        assert pip_install.returncode == 0, (
            f"Offline pip install failed:\nstdout={pip_install.stdout}\nstderr={pip_install.stderr}"
        )
        use_pythonpath = False

    port = _allocate_free_port("127.0.0.1")
    db_path = tmp_path / "clean_checkout.db"
    outbox_path = tmp_path / "clean_outbox.jsonl"
    stdout_path = tmp_path / "clean_stdout.log"
    stderr_path = tmp_path / "clean_stderr.log"

    env = {k: v for k, v in os.environ.items() if not k.startswith("WORLDPEACE_")}
    env.update(
        {
            "WORLDPEACE_HOST": "127.0.0.1",
            "WORLDPEACE_PORT": str(port),
            "WORLDPEACE_DB_PATH": str(db_path),
            "WORLDPEACE_EMAIL_MODE": "outbox",
            "WORLDPEACE_EMAIL_OUTBOX_PATH": str(outbox_path),
            "PYTHONUNBUFFERED": "1",
        }
    )
    if use_pythonpath:
        env["PYTHONPATH"] = str(checkout / "src")

    base_url = f"http://127.0.0.1:{port}"
    stdout_handle = stdout_path.open("w", encoding="utf-8")
    stderr_handle = stderr_path.open("w", encoding="utf-8")
    proc: subprocess.Popen[str] | None = None

    try:
        proc = subprocess.Popen(
            [str(venv_python), "-m", "worldpeace", "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(checkout),
            env=env,
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
            encoding="utf-8",
        )

        deadline = time.monotonic() + 15.0
        with httpx.Client(base_url=base_url, timeout=2.0) as client:
            while True:
                rc = proc.poll()
                if rc is not None:
                    stdout_handle.flush()
                    stderr_handle.flush()
                    raise RuntimeError(
                        f"Clean-checkout server exited prematurely (rc={rc}):\n"
                        f"--- stdout ---\n{stdout_path.read_text(encoding='utf-8', errors='replace')}\n"
                        f"--- stderr ---\n{stderr_path.read_text(encoding='utf-8', errors='replace')}"
                    )
                try:
                    health = client.get("/api/health")
                    if health.status_code == 200:
                        assert health.json().get("status") == "ok"
                        break
                except httpx.HTTPError:
                    pass
                if time.monotonic() >= deadline:
                    stdout_handle.flush()
                    stderr_handle.flush()
                    raise TimeoutError(
                        f"Timed out waiting for {base_url}/api/health:\n"
                        f"--- stdout ---\n{stdout_path.read_text(encoding='utf-8', errors='replace')}\n"
                        f"--- stderr ---\n{stderr_path.read_text(encoding='utf-8', errors='replace')}"
                    )
                time.sleep(0.1)

            # Verify /, /api/countries, and POST /api/games from clean checkout
            ui_resp = client.get("/")
            assert ui_resp.status_code == 200, ui_resp.text
            assert "text/html" in ui_resp.headers.get("content-type", "").lower()
            assert "<main" in ui_resp.text.lower() and "<h1" in ui_resp.text.lower()

            countries_resp = client.get("/api/countries")
            assert countries_resp.status_code == 200, countries_resp.text
            countries = countries_resp.json().get("countries", [])
            assert len(countries) >= 17

            create_resp = client.post(
                "/api/games",
                json={"host_name": "CleanHost", "host_country": countries[0]["code"]},
            )
            assert create_resp.status_code == 201, create_resp.text
            created = create_resp.json()
            assert created.get("game_id")
            assert created.get("host_id")
            assert created.get("host_token")
    finally:
        if proc is not None:
            _stop_process(proc)
        stdout_handle.close()
        stderr_handle.close()
