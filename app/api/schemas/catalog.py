"""Read-only catalog metadata: tasks, provider backends and storage backends.

Projected from the composition-root ``PluginCatalog`` specs and registries;
never carries config values, credentials or secrets.
"""

from __future__ import annotations

from app.api.schemas.common import APIModel


class CatalogTaskOut(APIModel):
    """One registered task kind's spec metadata."""

    key: str
    category: str
    version: str
    api_version: str
    capabilities: list[str]
    settings_fields: list[str]
    queue: str | None = None
    timeout_s: int | None = None
    keep_result_s: int | None = None
    device_setting: str | None = None
    device_policy: str | None = None
    max_tries: int
    redrive: str
    idempotency: str
    cancellation: str
    failure: str
    purpose: str | None = None
    requires_cleared: bool
    backend_setting: str | None = None


class CatalogEntryOut(APIModel):
    """One registered provider/backend spec metadata entry."""

    key: str
    category: str
    version: str
    capabilities: list[str]
    settings_fields: list[str]
    backend_setting: str | None = None
    output_dimension: int | None = None
    frontend: str | None = None


class CatalogProviderOut(APIModel):
    """One provider catalog family and its registered entries."""

    catalog: str
    label: str
    settings_field: str
    category: str
    capability: str
    entries: list[CatalogEntryOut]


class CatalogStorageBackendOut(APIModel):
    """One named storage-backend selection spec (no builder/secrets)."""

    name: str
    label: str
    description: str


class CatalogOut(APIModel):
    """Read-only catalog metadata projected from plugin specs."""

    tasks: list[CatalogTaskOut]
    providers: list[CatalogProviderOut]
    storage_backends: list[CatalogStorageBackendOut]


__all__ = [
    "CatalogEntryOut",
    "CatalogOut",
    "CatalogProviderOut",
    "CatalogStorageBackendOut",
    "CatalogTaskOut",
]
