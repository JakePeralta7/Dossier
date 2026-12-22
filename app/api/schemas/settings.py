"""Settings API schemas: metadata sections, values and write-only updates.

Secrets never appear in any response model: only ``*_configured`` booleans and
a secret-free error-code map are returned. Request values are validated in the
settings service/store with field-keyed errors; the update request only bounds
the envelope itself.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import AliasChoices, ConfigDict, Field, field_validator

from app.api.schemas.common import APIModel
from app.api.schemas.setup import (
    AddressingStyle,
    normalize_s3_bucket,
    normalize_s3_endpoint_url,
    normalize_s3_region,
    strip_s3_secret,
)
from app.core.settings_registry import SettingType


class SettingFieldOut(APIModel):
    """Metadata for one persisted UI-owned setting."""

    key: str
    label: str
    description: str
    type: SettingType
    options: list[str] | None = None
    min: float | None = None
    max: float | None = None
    secret: bool = False
    restart_required: bool = False
    restart_processes: list[str] = Field(default_factory=list)
    # Only populated for write-only secret fields (mirrors the top-level
    # ``<field>_configured`` booleans).
    configured: bool | None = None
    #: Code default (never a secret value), for client-side reset/summary.
    default: Any = None


class SettingGroupOut(APIModel):
    id: str
    label: str
    description: str
    fields: list[SettingFieldOut]
    #: Stable deep-link anchor, "settings-<section>-<group>".
    anchor: str
    #: Safe to collapse behind an Advanced disclosure (contract S3).
    advanced: bool = False
    #: Mode condition (field -> required value) for contract S9.
    visible_when: dict[str, str] | None = None


class SettingSectionOut(APIModel):
    id: str
    label: str
    description: str
    groups: list[SettingGroupOut]
    #: Stable deep-link anchor, "settings-<section>".
    anchor: str


class BootstrapFactOut(APIModel):
    """One read-only deployment fact: path, endpoint or presence status.

    Secret values never appear: presence-only facts carry ``value=None`` and a
    ``configured`` boolean.
    """

    key: str
    label: str
    value: str | None = None
    configured: bool = True


class SettingsOut(APIModel):
    """Effective non-secret settings plus metadata, revision and ETag.

    ``values`` contains every persisted non-secret field (paths serialized as
    strings) plus the ``<secret>_configured`` booleans. Secret fields never
    carry values; ``secret_errors`` carries coded, value-free decryption
    failures.
    """

    revision: int
    etag: str
    updated_at: datetime | None = None
    updated_by: str | None = None
    sections: list[SettingSectionOut]
    values: dict[str, Any]
    #: Read-only deployment/bootstrap facts (paths, endpoints, presence).
    bootstrap: list[BootstrapFactOut] = Field(default_factory=list)
    s3_access_key_configured: bool = False
    s3_secret_key_configured: bool = False
    oidc_client_secret_configured: bool = False
    secret_errors: dict[str, str] = Field(default_factory=dict)


class SettingsUpdateOut(SettingsOut):
    """The updated settings view plus keys that need a process restart."""

    restart_required: list[str] = Field(default_factory=list)


class SettingsUpdateRequest(APIModel):
    """Partial all-or-nothing update envelope.

    ``revision`` (or the ``If-Match`` header) must match the current store
    revision. ``values`` maps persisted setting keys to new values; secret
    keys with a non-empty string replace, ``null`` clears, and omitted/blank
    strings keep the stored secret. Unknown, read-only and bootstrap-only keys
    are rejected with 422 field-keyed errors.
    """

    revision: int | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("revision", "expected_revision"),
    )
    values: dict[str, Any] = Field(default_factory=dict)


class SettingsS3TestRequest(APIModel):
    """Draft S3 connection test values; never persisted, never echoed."""

    model_config = ConfigDict(from_attributes=True, extra="forbid", populate_by_name=True)

    s3_endpoint_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("s3_endpoint_url", "endpoint_url", "endpoint"),
    )
    s3_bucket: str | None = Field(
        default=None,
        validation_alias=AliasChoices("s3_bucket", "bucket"),
    )
    s3_region: str | None = Field(
        default=None,
        validation_alias=AliasChoices("s3_region", "region"),
    )
    s3_addressing_style: AddressingStyle | None = Field(
        default=None,
        validation_alias=AliasChoices("s3_addressing_style", "addressing_style", "addressing"),
    )
    s3_access_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("s3_access_key", "access_key", "access_key_id"),
    )
    s3_secret_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("s3_secret_key", "secret_key", "secret_access_key"),
    )

    @field_validator("s3_endpoint_url", mode="after")
    @classmethod
    def _endpoint_valid(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_s3_endpoint_url(value)

    @field_validator("s3_bucket", mode="after")
    @classmethod
    def _bucket_valid(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_s3_bucket(value)

    @field_validator("s3_region", mode="after")
    @classmethod
    def _region_valid(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_s3_region(value)

    @field_validator("s3_access_key", "s3_secret_key", mode="after")
    @classmethod
    def _secret_trimmed(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return strip_s3_secret(value)


__all__ = [
    "BootstrapFactOut",
    "SettingFieldOut",
    "SettingGroupOut",
    "SettingSectionOut",
    "SettingsOut",
    "SettingsS3TestRequest",
    "SettingsUpdateOut",
    "SettingsUpdateRequest",
]
