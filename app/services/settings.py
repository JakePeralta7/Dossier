"""Settings API service: metadata-aware reads, atomic updates and S3 draft probes.

Framework-free (no FastAPI here). The service builds on
:class:`app.services.settings_store.SettingsStoreService` for persistence,
revision concurrency, encrypted secrets and live snapshot refresh, and exposes
plain dataclasses the router maps onto response schemas. Secret values are
never placed in views, log lines or exception messages.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import anyio

from app.config import (
    BOOTSTRAP_ONLY_FIELDS,
    PERSISTED_FIELDS,
    PERSISTED_SECRET_FIELDS,
    Settings,
    settings,
)
from app.core.settings_errors import (
    SettingsKeyMissingError,
    SettingsStoreError,
    SettingsValidationError,
)
from app.core.settings_registry import SETTING_FIELDS, etag_for_revision
from app.core.settings_runtime import serialize_persisted_values
from app.services.base import BaseService
from app.services.settings_store import SettingsStoreService

logger = logging.getLogger("dossier.settings")


@dataclass(frozen=True, slots=True)
class SettingsView:
    revision: int
    etag: str
    updated_at: datetime | None
    updated_by: str | None
    values: Mapping[str, Any]
    secret_configured: Mapping[str, bool]
    secret_errors: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class SettingsUpdateResult:
    view: SettingsView
    restart_required: tuple[str, ...]


def _split_update_values(
    raw_values: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, str | None], dict[str, str]]:
    """Split a request values map into plain values, secret intents and errors.

    Secret semantics: omitted or blank keeps, non-empty replaces, explicit
    JSON null clears. Bootstrap-only and unknown keys are rejected field-keyed
    before any transaction starts.
    """

    plain: dict[str, Any] = {}
    secrets: dict[str, str | None] = {}
    errors: dict[str, str] = {}
    for key, value in raw_values.items():
        if not isinstance(key, str):
            errors[str(key)] = "setting key must be a string"
            continue
        if key in PERSISTED_SECRET_FIELDS:
            if value is None:
                secrets[key] = None
            elif isinstance(value, str):
                text = value.strip()
                if text:
                    secrets[key] = text
                # Blank/whitespace means keep the stored secret: send nothing.
            else:
                errors[key] = "must be a string or null"
            continue
        if key in PERSISTED_FIELDS:
            plain[key] = value
            continue
        if key in BOOTSTRAP_ONLY_FIELDS:
            errors[key] = "bootstrap-only setting cannot be changed through the settings API"
            continue
        errors[key] = "unknown setting"
    return plain, secrets, errors


class SettingsService(BaseService):
    def __init__(self, uow: Any, *, config: Settings | None = None) -> None:
        super().__init__(uow)
        self._config = config or settings

    def _store(self) -> SettingsStoreService:
        return SettingsStoreService(self._uow, config=self._config)

    def _build_view(self, snapshot: Any) -> SettingsView:
        cfg = self._config
        # The live Settings object was just refreshed from the snapshot, so it
        # carries the validated effective values (paths rebased/defaults).
        values = serialize_persisted_values(
            {name: getattr(cfg, name) for name in sorted(PERSISTED_FIELDS)}
        )
        secret_configured: dict[str, bool] = {}
        for name in sorted(PERSISTED_SECRET_FIELDS):
            stored = name in snapshot.secret_keys
            raw = getattr(cfg, name, None)
            getter = getattr(raw, "get_secret_value", None)
            live = bool(str(getter()).strip()) if callable(getter) else bool(str(raw or "").strip())
            secret_configured[name] = bool(stored or live)
        for name, configured in secret_configured.items():
            values[f"{name}_configured"] = bool(configured)
        return SettingsView(
            revision=int(snapshot.revision),
            etag=etag_for_revision(int(snapshot.revision)),
            updated_at=snapshot.updated_at,
            updated_by=snapshot.updated_by,
            values=values,
            secret_configured=secret_configured,
            secret_errors=dict(snapshot.secret_errors),
        )

    async def get_view(self, *, ensure_legacy: bool = True) -> SettingsView:
        store = self._store()
        snapshot = await store.refresh_live(
            self._config,
            ensure_legacy=ensure_legacy,
            force=True,
        )
        return self._build_view(snapshot)

    async def update(
        self,
        *,
        expected_revision: int | None,
        raw_values: Mapping[str, Any],
        actor: str,
    ) -> SettingsUpdateResult:
        plain, secrets, errors = _split_update_values(raw_values)
        if errors:
            raise SettingsValidationError(errors)

        store = self._store()
        before_snapshot = await store.refresh_live(
            self._config,
            ensure_legacy=False,
            force=True,
        )
        before_view = self._build_view(before_snapshot)

        snapshot = await store.update_settings(
            values=plain,
            secrets=secrets or None,
            expected_revision=expected_revision,
            actor=actor,
            config=self._config,
        )
        view = self._build_view(snapshot)

        restart_required = tuple(
            key
            for key in sorted(plain)
            if (
                (spec := SETTING_FIELDS.get(key)) is not None
                and spec.restart_required
                and before_view.values.get(key) != view.values.get(key)
            )
        )
        logger.info(
            "settings updated by %s: values=%s secrets=%s",
            actor,
            ", ".join(sorted(plain)) or "none",
            ", ".join(sorted(secrets)) or "none",
        )
        return SettingsUpdateResult(view=view, restart_required=restart_required)

    async def test_s3_draft(
        self,
        *,
        endpoint_url: str | None,
        bucket: str | None,
        region: str | None,
        addressing_style: str | None,
        access_key: str | None,
        secret_key: str | None,
    ) -> dict[str, Any]:
        """Probe merged draft S3 values without persisting or echoing secrets.

        Posted non-blank values win; omitted/blank non-secret fields and blank
        secret fields fall back to the current persisted/live configuration.
        """

        cfg = self._config
        store = self._store()
        snapshot = await store.refresh_live(cfg, ensure_legacy=False, force=True)

        def resolve_text(posted: str | None, stored: Any, default: str = "") -> str:
            if posted is not None:
                return posted.strip()
            text = str(stored if stored is not None else default)
            return text.strip()

        def resolve_secret(name: str, posted: str | None) -> str:
            if posted is not None and posted.strip():
                return posted.strip()
            # Blank/omitted: use the stored secret; fail closed if it cannot
            # be decrypted, mirroring setup completion error semantics.
            error = snapshot.secret_errors.get(name)
            if error:
                if error == "settings_key_missing":
                    raise SettingsKeyMissingError()
                raise SettingsStoreError("stored secret cannot be decrypted", code=error)
            raw = getattr(cfg, name, None)
            getter = getattr(raw, "get_secret_value", None)
            if callable(getter):
                return str(getter()).strip()
            return str(raw or "").strip()

        merged_endpoint = resolve_text(endpoint_url, cfg.s3_endpoint_url)
        merged_bucket = resolve_text(bucket, cfg.s3_bucket)
        merged_region = resolve_text(region, cfg.s3_region, "us-east-1") or "us-east-1"
        merged_style = (
            addressing_style
            if addressing_style is not None
            else str(cfg.s3_addressing_style or "path")
        )
        merged_access = resolve_secret("s3_access_key", access_key)
        merged_secret = resolve_secret("s3_secret_key", secret_key)

        from app.services import setup as setup_service

        error_code = await anyio.to_thread.run_sync(
            lambda: setup_service.probe_s3_bucket(
                endpoint_url=merged_endpoint,
                bucket=merged_bucket,
                region=merged_region,
                addressing_style=merged_style,
                access_key=merged_access,
                secret_key=merged_secret,
            )
        )
        return {"ok": error_code is None, "error_code": error_code}


__all__ = [
    "SettingsService",
    "SettingsUpdateResult",
    "SettingsView",
]
