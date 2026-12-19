"""Opaque-box E2E test suite for WorldPeace.

All tests in this package interact strictly through external process, HTTP,
WebSocket, SMTP/outbox, documentation, and browser UI boundaries.
No module under ``tests/e2e/`` may import any ``worldpeace.*`` module.
"""
