"""Collection-safe Playwright and axe-core accessibility helpers.

Playwright and axe-playwright-python are imported lazily inside functions so
``pytest --collect-only tests/e2e`` always succeeds without import errors.
Missing browser or accessibility dependencies raise ``RuntimeError`` loudly
at test execution time (never ``pytest.skip``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Playwright


_WINDOWS_CHROME_PATHS = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
)
_WINDOWS_EDGE_PATHS = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)
_WINDOWS_BRAVE_PATHS = (
    Path(r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"),
)


def require_playwright() -> Any:
    """Lazy-import and return ``playwright.sync_api.sync_playwright``."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "playwright is not installed. Install dev/E2E dependencies "
            "(`pip install -r requirements-dev.txt`) to run browser UI tests."
        ) from exc
    return sync_playwright


def launch_browser(playwright: Playwright, *, headless: bool = True) -> Browser:
    """Launch a Chromium-based browser via Playwright or Windows system Chrome/Edge/Brave."""
    errors: list[str] = []

    override_path = os.environ.get("WORLDPEACE_E2E_BROWSER_PATH")
    if override_path:
        try:
            return playwright.chromium.launch(
                executable_path=override_path,
                headless=headless,
            )
        except Exception as exc:
            errors.append(f"WORLDPEACE_E2E_BROWSER_PATH={override_path!r}: {exc}")

    override_channel = os.environ.get("WORLDPEACE_E2E_BROWSER_CHANNEL")
    if override_channel:
        try:
            return playwright.chromium.launch(
                channel=override_channel,
                headless=headless,
            )
        except Exception as exc:
            errors.append(f"WORLDPEACE_E2E_BROWSER_CHANNEL={override_channel!r}: {exc}")

    strategies: list[tuple[str, dict[str, Any]]] = [
        ("playwright-chromium", {"headless": headless}),
        ("channel:chrome", {"channel": "chrome", "headless": headless}),
    ]
    for path in _WINDOWS_CHROME_PATHS:
        if path.exists():
            strategies.append((f"exe:{path}", {"executable_path": str(path), "headless": headless}))
    strategies.append(("channel:msedge", {"channel": "msedge", "headless": headless}))
    for path in _WINDOWS_EDGE_PATHS:
        if path.exists():
            strategies.append((f"exe:{path}", {"executable_path": str(path), "headless": headless}))
    for path in _WINDOWS_BRAVE_PATHS:
        if path.exists():
            strategies.append((f"exe:{path}", {"executable_path": str(path), "headless": headless}))

    for label, kwargs in strategies:
        try:
            return playwright.chromium.launch(**kwargs)
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    raise RuntimeError(
        "Unable to launch any Playwright Chromium/Chrome/Edge/Brave browser.\n"
        + "\n".join(f"  - {e}" for e in errors)
    )


@dataclass(frozen=True, slots=True)
class AxeAuditResult:
    """Result summary from an ``axe-core`` WCAG accessibility audit."""

    violations: list[dict[str, Any]]
    passes_count: int
    incomplete_count: int

    @property
    def critical_and_serious(self) -> list[dict[str, Any]]:
        return [
            v
            for v in self.violations
            if v.get("impact") in {"critical", "serious"}
        ]

    def format_violations(self, *, only_critical_serious: bool = False) -> str:
        items = self.critical_and_serious if only_critical_serious else self.violations
        if not items:
            return "No accessibility violations."
        lines: list[str] = []
        for v in items:
            rule_id = v.get("id", "unknown")
            impact = v.get("impact", "unknown")
            help_text = v.get("help", "")
            nodes = v.get("nodes", [])
            targets = [str(n.get("target", [])) for n in nodes[:3]]
            lines.append(
                f"[{impact}] {rule_id}: {help_text} (nodes={len(nodes)}, sample={targets})"
            )
        return "\n".join(lines)


def run_axe_audit(
    page: Page,
    *,
    tags: list[str] | None = None,
) -> AxeAuditResult:
    """Run an offline ``axe-core`` audit on *page* via ``axe_playwright_python`` or local ``axe.min.js``."""
    axe_options: dict[str, Any] | None = (
        {"runOnly": {"type": "tag", "values": tags}} if tags else None
    )

    try:
        from axe_playwright_python.sync_playwright import Axe
    except ImportError:
        Axe = None  # type: ignore[assignment]

    if Axe is not None:
        axe = Axe()
        try:
            raw = (
                axe.run(page, options=axe_options)
                if axe_options is not None
                else axe.run(page)
            )
        except TypeError:
            raw = axe.run(page)
        response = getattr(raw, "response", raw)
        if not isinstance(response, dict):
            raise RuntimeError(
                f"Unexpected axe-playwright-python response type: {type(response).__name__}"
            )
        violations = list(response.get("violations", []))
        if tags:
            tag_set = set(tags)
            violations = [
                v
                for v in violations
                if not v.get("tags") or tag_set.intersection(v["tags"])
            ]
        return AxeAuditResult(
            violations=violations,
            passes_count=len(response.get("passes", [])),
            incomplete_count=len(response.get("incomplete", [])),
        )

    candidate_paths: list[Path] = []
    env_axe = os.environ.get("WORLDPEACE_AXE_JS_PATH")
    if env_axe:
        candidate_paths.append(Path(env_axe))
    candidate_paths.append(Path(__file__).resolve().parents[1] / "vendor" / "axe.min.js")

    for axe_path in candidate_paths:
        if axe_path.is_file():
            page.add_script_tag(path=str(axe_path))
            response = page.evaluate(
                "async (opts) => await window.axe.run(document, opts || {})",
                axe_options or {},
            )
            return AxeAuditResult(
                violations=list(response.get("violations", [])),
                passes_count=len(response.get("passes", [])),
                incomplete_count=len(response.get("incomplete", [])),
            )

    raise RuntimeError(
        "axe-playwright-python is not installed and no local axe.min.js fallback was found "
        "(set WORLDPEACE_AXE_JS_PATH or install `axe-playwright-python`)."
    )
