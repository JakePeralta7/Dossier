"""Opt-in live integration against a seeded Dossier instance.

These tests are skipped with an explicit reason unless ``DOSSIER_INTEGRATION=1``
and ``DOSSIER_URL`` are set; nothing here is a silent skip. They are read-only
and discover rows through the API (never hardcoded UUIDs). Write round-trips
would need ``DOSSIER_READ_ONLY=false`` and a write-scope token explicitly.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping

import pytest


def integration_skip_reason(env: Mapping[str, str]) -> str | None:
    """Why the live suite cannot run, or None when both opt-ins are present."""
    if env.get("DOSSIER_INTEGRATION") != "1":
        return "set DOSSIER_INTEGRATION=1 (and DOSSIER_URL) to run against a live Dossier"
    if not env.get("DOSSIER_URL"):
        return "set DOSSIER_URL to a live Dossier to run the integration suite"
    return None


_SKIP_REASON = integration_skip_reason(os.environ)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or ""),
]


@pytest.fixture(scope="module")
def live() -> Iterator[object]:
    from dossier_mcp import runtime
    from dossier_mcp.client import DossierMcpClient
    from dossier_mcp.settings import load_settings

    settings = load_settings()
    runtime.set_read_only(True)
    runtime.set_max_rows(settings.max_rows)
    client = DossierMcpClient(settings)
    runtime.set_client(client)
    yield client
    client.close()
    runtime.set_client(None)


def test_lists_shows(live: object) -> None:
    from dossier_mcp.helpers import shows

    result = shows.shows_list(limit=5)
    assert "items" in result
    assert result["returned_count"] <= 5


def test_lists_jobs(live: object) -> None:
    from dossier_mcp.helpers import jobs

    result = jobs.jobs_list(limit=5)
    assert "items" in result
