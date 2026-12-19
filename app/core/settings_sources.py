"""Shared read-only shape for persisted settings sources (EAB-7).

The one-time legacy import reads the same three things from every source --
values, secrets and the setup marker -- whether the source is files/env
(``LegacySources``) or the PostgreSQL overlay (``PersistedSnapshot``). This
protocol and payload helper keep that contract in one place; storage,
validation and secret handling stay with the callers.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class PersistedSettingsSource(Protocol):
    """Read-only persisted settings payload."""

    values: Mapping[str, Any]
    secrets: Mapping[str, str]
    setup_completed_at: Any


def source_payload(
    source: PersistedSettingsSource,
) -> tuple[dict[str, Any], dict[str, str], Any]:
    """Normalize a source to ``(values, secrets, setup marker)``.

    Copies are shallow on purpose: values are JSON scalars/containers owned
    by the source and never mutated by the import paths.
    """
    return dict(source.values), dict(source.secrets), source.setup_completed_at
