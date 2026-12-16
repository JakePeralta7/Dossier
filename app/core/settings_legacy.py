"""Read-only legacy sources for the one-time PostgreSQL settings import.

The old ``<config_dir>/settings.json`` document (schema_version >= 1),
``<config_dir>/secrets/*`` secret files and legacy ``DOSSIER_*`` environment
values are read here only during the one-time import. Nothing in this module
writes files or logs values/paths to secret contents.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import (
    PERSISTED_FIELDS,
    PERSISTED_SECRET_FIELDS,
    PERSISTED_SETTINGS_SCHEMA_VERSION,
    Settings,
    persisted_settings_path,
)

LEGACY_SECRETS_DIRNAME = "secrets"
LEGACY_S3_ACCESS_FILENAME = "s3_access_key"
LEGACY_S3_SECRET_FILENAME = "s3_secret_key"
LEGACY_OIDC_SECRET_FILENAME = "oidc_client_secret"

_LEGACY_SECRET_ENV_VARS: dict[str, tuple[str, ...]] = {
    "s3_access_key": ("DOSSIER_S3_ACCESS_KEY", "DOSSIER_S3_ACCESS_KEY_ID"),
    "s3_secret_key": ("DOSSIER_S3_SECRET_KEY", "DOSSIER_S3_SECRET_ACCESS_KEY"),
    "oidc_client_secret": ("DOSSIER_OIDC_CLIENT_SECRET",),
}


class LegacySettingsError(ValueError):
    """Malformed legacy settings document (filename/reason only, no values)."""


@dataclass(slots=True)
class LegacySources:
    values: dict[str, Any] = field(default_factory=dict)
    secrets: dict[str, str] = field(default_factory=dict)
    setup_completed_at: str | None = None
    problems: list[str] = field(default_factory=list)
    file_present: bool = False


def _legacy_error(path: Path, reason: str) -> LegacySettingsError:
    return LegacySettingsError(f"legacy settings file {path.name}: {reason}")


def read_legacy_settings_document(config_dir: Path | str) -> dict[str, Any] | None:
    """Parse the archived ``settings.json`` read-only; None when absent."""

    path = persisted_settings_path(config_dir)
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    except OSError:
        raise _legacy_error(path, "cannot be read") from None
    if not path.is_file():
        raise _legacy_error(path, "is not a regular file")
    if stat.st_size > 1024 * 1024:
        raise _legacy_error(path, "is too large")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError, UnicodeDecodeError:
        raise _legacy_error(path, "cannot be read") from None
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _legacy_error(path, f"invalid JSON ({exc.msg} at line {exc.lineno})") from None
    if not isinstance(raw, dict):
        raise _legacy_error(path, "must contain a JSON object")
    version = raw.get("schema_version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version < PERSISTED_SETTINGS_SCHEMA_VERSION
    ):
        raise _legacy_error(
            path,
            f"unsupported or missing schema_version (expected >= {PERSISTED_SETTINGS_SCHEMA_VERSION})",
        )
    marker = raw.get("setup_completed_at")
    if marker is not None and not isinstance(marker, str):
        raise _legacy_error(path, "setup_completed_at must be a string or null")
    return raw


def _read_secret_file(path: Path) -> str | None:
    try:
        if not path.is_file() or path.stat().st_size > 1024 * 1024:
            return None
        value = path.read_text(encoding="utf-8").strip()
    except OSError, UnicodeDecodeError:
        return None
    return value or None


def _legacy_secret_paths(
    config_dir: Path, raw: Mapping[str, Any], env: Mapping[str, str]
) -> dict[str, list[Path]]:
    secrets_dir = config_dir / LEGACY_SECRETS_DIRNAME
    paths: dict[str, list[Path]] = {
        "s3_access_key": [secrets_dir / LEGACY_S3_ACCESS_FILENAME],
        "s3_secret_key": [secrets_dir / LEGACY_S3_SECRET_FILENAME],
        "oidc_client_secret": [secrets_dir / LEGACY_OIDC_SECRET_FILENAME],
    }
    for secret_name, field_name, env_name in (
        ("s3_access_key", "s3_access_key_file", "DOSSIER_S3_ACCESS_KEY_FILE"),
        ("s3_secret_key", "s3_secret_key_file", "DOSSIER_S3_SECRET_KEY_FILE"),
    ):
        for candidate in (env.get(env_name), raw.get(field_name)):
            if isinstance(candidate, str) and candidate.strip():
                paths[secret_name].append(Path(candidate.strip()))
    return paths


def gather_legacy_sources(
    config: Settings,
    *,
    environ: Mapping[str, str] | None = None,
) -> LegacySources:
    """Gather legacy candidate values (never writes, never logs values)."""

    sources = LegacySources()
    config_dir = Path(config.config_dir)
    raw: dict[str, Any] = {}
    try:
        document = read_legacy_settings_document(config_dir)
    except LegacySettingsError as exc:
        sources.problems.append(str(exc))
        document = None
    if document is not None:
        sources.file_present = True
        raw = document
        for name in sorted(PERSISTED_FIELDS):
            if name in raw:
                sources.values[name] = raw[name]
        marker = raw.get("setup_completed_at")
        if isinstance(marker, str) and marker.strip():
            sources.setup_completed_at = marker.strip()

    env = os.environ if environ is None else environ
    # Legacy env values (names only are logged). Env beat the old file.
    for name in sorted(PERSISTED_FIELDS):
        variable = f"DOSSIER_{name.upper()}"
        env_value = env.get(variable)
        if isinstance(env_value, str) and env_value.strip():
            sources.values[name] = env_value

    # Secrets: volume secret files first, settings.json named paths as
    # fallback, then legacy env values override (old env > persisted rule).
    paths = _legacy_secret_paths(config_dir, raw, env)
    for secret_name in sorted(PERSISTED_SECRET_FIELDS):
        value: str | None = None
        for path in paths.get(secret_name, ()):
            value = _read_secret_file(path)
            if value:
                break
        for variable in _LEGACY_SECRET_ENV_VARS.get(secret_name, ()):
            candidate = env.get(variable)
            if isinstance(candidate, str) and candidate.strip():
                value = candidate.strip()
                break
        if value:
            sources.secrets[secret_name] = value
    return sources


__all__ = [
    "LEGACY_OIDC_SECRET_FILENAME",
    "LEGACY_S3_ACCESS_FILENAME",
    "LEGACY_S3_SECRET_FILENAME",
    "LEGACY_SECRETS_DIRNAME",
    "LegacySettingsError",
    "LegacySources",
    "gather_legacy_sources",
    "read_legacy_settings_document",
]
