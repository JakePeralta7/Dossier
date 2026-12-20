"""Shared fixtures: every test starts from the secure defaults."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from dossier_mcp import runtime


@pytest.fixture(autouse=True)
def _reset_runtime() -> Iterator[None]:
    """Restore the runtime globals after each test (registration is global)."""
    yield
    runtime.set_client(None)
    runtime.set_read_only(True)
    runtime.set_max_rows(runtime.DEFAULT_MAX_ROWS)
    runtime.set_secrets(())
