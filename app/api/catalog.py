"""Read-only catalog metadata route over the composition plugin catalogs."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.schemas.catalog import (
    CatalogEntryOut,
    CatalogOut,
    CatalogProviderOut,
    CatalogStorageBackendOut,
    CatalogTaskOut,
)
from app.core.plugin_registry import PluginSpec

router = APIRouter(tags=["catalog"])


def _task_out(spec: PluginSpec) -> CatalogTaskOut:
    return CatalogTaskOut(
        key=spec.key,
        category=spec.category,
        version=spec.version,
        api_version=spec.api_version,
        capabilities=list(spec.capabilities),
        settings_fields=list(spec.settings_fields),
        queue=spec.resources.queue,
        timeout_s=spec.resources.timeout_s,
        keep_result_s=spec.resources.keep_result_s,
        device_setting=spec.resources.device_setting,
        device_policy=spec.resources.device_policy,
        max_tries=spec.retry.max_tries,
        redrive=spec.retry.redrive,
        idempotency=spec.idempotency,
        cancellation=spec.cancellation,
        failure=spec.failure,
        purpose=spec.purpose,
        requires_cleared=spec.requires_cleared,
        backend_setting=spec.provenance.backend_setting,
    )


def _entry_out(spec: PluginSpec) -> CatalogEntryOut:
    return CatalogEntryOut(
        key=spec.key,
        category=spec.category,
        version=spec.version,
        capabilities=list(spec.capabilities),
        settings_fields=list(spec.settings_fields),
        backend_setting=spec.provenance.backend_setting,
        output_dimension=spec.provenance.output_dimension,
        frontend=spec.provenance.frontend,
    )


def build_catalog_metadata() -> CatalogOut:
    """Project the composed specs into the read-only response model."""

    from app.composition import (
        PROVIDER_FAMILIES,
        VAD_CATALOG_NAME,
        build_catalogs,
        vad_catalog,
    )
    from app.storage import STORAGE_BACKENDS

    catalogs = build_catalogs()
    tasks = [
        _task_out(spec)
        for _key, spec in sorted(catalogs["tasks"].items(), key=lambda item: item[0])
    ]
    providers: list[CatalogProviderOut] = []
    for family in PROVIDER_FAMILIES:
        providers.append(
            CatalogProviderOut(
                catalog=family.catalog_name,
                label=family.label or family.catalog_name,
                settings_field=family.settings_field,
                category=family.category,
                capability=family.capability,
                entries=[
                    _entry_out(spec)
                    for _key, spec in sorted(
                        catalogs[family.catalog_name].items(), key=lambda item: item[0]
                    )
                ],
            )
        )
    providers.append(
        CatalogProviderOut(
            catalog=VAD_CATALOG_NAME,
            label="vad",
            settings_field="vad_backend",
            category="analyser",
            capability="voice_activity_detection",
            entries=[
                _entry_out(spec)
                for _key, spec in sorted(vad_catalog().items(), key=lambda item: item[0])
            ],
        )
    )
    storage_backends = [
        CatalogStorageBackendOut(
            name=spec.name,
            label=spec.label,
            description=spec.description,
        )
        for _key, spec in sorted(STORAGE_BACKENDS.items(), key=lambda item: item[0])
    ]
    return CatalogOut(
        tasks=tasks,
        providers=providers,
        storage_backends=storage_backends,
    )


@router.get("/api/catalog", response_model=CatalogOut)
async def get_catalog_metadata() -> CatalogOut:
    """Return read-only task/provider/storage catalog metadata (secret-free)."""

    return build_catalog_metadata()


__all__ = ["build_catalog_metadata", "router"]
