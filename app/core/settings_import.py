"""Pure planner for the one-time legacy settings import (async and sync writers).

The planner performs no I/O: callers gather legacy sources and existing store
rows, call :func:`plan_legacy_import`, then persist the returned plan through
their repository writer inside one transaction. Invalid/secret material is
reported by name only; values and ciphertexts are never logged here.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.config import PERSISTED_FIELDS, PERSISTED_SECRET_FIELDS, Settings
from app.core.settings_crypto import derive_fernet_key
from app.core.settings_errors import SettingsStoreError, SettingsValidationError
from app.core.settings_legacy import LegacySources
from app.core.settings_runtime import (
    filter_valid_legacy_values,
    require_marker,
    serialize_persisted_values,
)
from app.core.settings_sources import source_payload

logger = logging.getLogger("dossier.settings")


@dataclass(frozen=True, slots=True)
class LegacyImportPlan:
    values: Mapping[str, Any] = field(default_factory=dict)
    secrets: Mapping[str, str] = field(default_factory=dict)
    setup_completed_at: datetime | None = None
    imported_setup_complete: bool = False
    imported_settings: tuple[str, ...] = ()
    imported_secrets: tuple[str, ...] = ()
    skipped_existing: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()
    invalid_settings: tuple[str, ...] = ()
    invalid_setup_marker: bool = False
    deferred_key_missing: bool = False
    deferred_secrets: tuple[str, ...] = ()
    deferred_key_error: str | None = None


def plan_legacy_import(
    config: Settings,
    sources: LegacySources,
    *,
    existing_values: Mapping[str, Any],
    existing_secrets: Collection[str],
    setup_completed_at: Any = None,
) -> LegacyImportPlan:
    """Plan one legacy import against the store's existing rows and markers."""

    source_values, source_secrets, source_marker = source_payload(sources)
    problems: list[str] = list(sources.problems)
    skipped: list[str] = []

    candidate_values: dict[str, Any] = {}
    for name in sorted(source_values):
        if name in existing_values:
            skipped.append(name)
            continue
        if name in PERSISTED_FIELDS:
            candidate_values[name] = source_values[name]
    new_values, invalid_names = filter_valid_legacy_values(
        candidate_values, base_values=existing_values, base=config
    )
    for name in invalid_names:
        problems.append(f"legacy setting {name} is invalid")
    imported_values = sorted(new_values)

    new_secrets: dict[str, str] = {}
    imported_secrets: list[str] = []
    for name in sorted(source_secrets):
        if name in existing_secrets:
            skipped.append(name)
            continue
        value = source_secrets[name]
        if name in PERSISTED_SECRET_FIELDS and value:
            new_secrets[name] = value
            imported_secrets.append(name)

    if new_secrets:
        try:
            derive_fernet_key(config.settings_key)
        except SettingsStoreError as exc:
            return LegacyImportPlan(
                problems=tuple(problems),
                invalid_settings=tuple(invalid_names),
                deferred_key_missing=True,
                deferred_secrets=tuple(sorted(new_secrets)),
                deferred_key_error=type(exc).__name__,
            )

    marker: datetime | None = None
    imported_marker = False
    invalid_marker = False
    if source_marker and setup_completed_at is None:
        try:
            marker = require_marker(source_marker)
        except SettingsValidationError:
            problems.append("legacy setup_completed_at is invalid")
            invalid_marker = True
        else:
            imported_marker = True
    elif source_marker and setup_completed_at is not None:
        skipped.append("setup_completed_at")

    return LegacyImportPlan(
        values=serialize_persisted_values(new_values),
        secrets=new_secrets,
        setup_completed_at=marker,
        imported_setup_complete=imported_marker,
        imported_settings=tuple(sorted(imported_values)),
        imported_secrets=tuple(sorted(imported_secrets)),
        skipped_existing=tuple(sorted(set(skipped))),
        problems=tuple(problems),
        invalid_settings=tuple(invalid_names),
        invalid_setup_marker=invalid_marker,
    )


def log_legacy_import_plan_warnings(plan: LegacyImportPlan) -> None:
    """Log per-field/deferral warnings, naming settings and secret names only."""

    for name in plan.invalid_settings:
        logger.warning("legacy setting %s is invalid; skipped", name)
    if plan.invalid_setup_marker:
        logger.warning("legacy setup_completed_at is invalid; skipped")
    if plan.deferred_key_missing:
        logger.warning(
            "legacy settings import deferred: %s; legacy secret names: %s",
            plan.deferred_key_error or "SettingsStoreError",
            ", ".join(plan.deferred_secrets),
        )


def log_legacy_import_problems(plan: LegacyImportPlan) -> None:
    for problem in plan.problems:
        logger.warning("legacy settings import: %s", problem)


def log_legacy_import_summary(plan: LegacyImportPlan) -> None:
    if plan.imported_settings or plan.imported_secrets or plan.imported_setup_complete:
        logger.warning(
            "imported legacy settings into PostgreSQL: settings=%s secrets=%s setup_complete=%s",
            ", ".join(sorted(plan.imported_settings)) or "none",
            ", ".join(sorted(plan.imported_secrets)) or "none",
            str(plan.imported_setup_complete).lower(),
        )


__all__ = [
    "LegacyImportPlan",
    "log_legacy_import_plan_warnings",
    "log_legacy_import_problems",
    "log_legacy_import_summary",
    "plan_legacy_import",
]
