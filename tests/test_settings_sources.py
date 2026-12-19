"""DB-free contract tests for the persisted settings source protocol.

Both payload shapes read by the one-time legacy import -- the legacy
files/env dataclass and the PostgreSQL snapshot -- must satisfy
``PersistedSettingsSource`` and normalize identically through
``source_payload``. No fixtures: runs with ``--noconftest``.
"""

from __future__ import annotations

from typing import Any

from app.core.settings_legacy import LegacySources
from app.core.settings_runtime import PersistedSnapshot
from app.core.settings_sources import PersistedSettingsSource, source_payload


def _payload(source: PersistedSettingsSource) -> tuple[dict[str, Any], dict[str, str], Any]:
    """Type-checked call site: both source types must satisfy the protocol."""

    return source_payload(source)


def test_legacy_sources_satisfy_the_protocol() -> None:
    sources = LegacySources(
        values={"match_floor": 0.7},
        secrets={"s3_access_key": "access"},
        setup_completed_at="2026-01-02T03:04:05Z",
        problems=["ignored by the payload"],
    )

    assert isinstance(sources, PersistedSettingsSource)
    assert _payload(sources) == (
        {"match_floor": 0.7},
        {"s3_access_key": "access"},
        "2026-01-02T03:04:05Z",
    )


def test_persisted_snapshot_satisfies_the_protocol() -> None:
    snapshot = PersistedSnapshot(
        values={"match_floor": 0.7},
        secrets={"s3_access_key": "access"},
        setup_completed_at=None,
        secret_keys=frozenset({"s3_access_key"}),
    )

    assert isinstance(snapshot, PersistedSettingsSource)
    assert _payload(snapshot) == (
        {"match_floor": 0.7},
        {"s3_access_key": "access"},
        None,
    )


def test_source_payload_returns_copies_not_source_containers() -> None:
    sources = LegacySources(values={"match_floor": 0.7}, secrets={"s3_access_key": "access"})

    values, secrets, _marker = source_payload(sources)
    values["match_floor"] = 0.1
    secrets["s3_access_key"] = "mutated"

    assert sources.values == {"match_floor": 0.7}
    assert sources.secrets == {"s3_access_key": "access"}
