"""Composition root: the one explicit plugin registration site.

Importing this module registers nothing. build_catalogs() is the single
place that imports the backend/provider/stage modules (for their existing
registry side effects) and catalog.add(...)s a PluginSpec per live entry,
with every metadata default derived from today's tables:

- TaskSpec fields (queue/timeout_s/max_tries/keep_result_s/func) from
  app.queue.registry.TASK_REGISTRY, populated by importing app.queue.tasks;
  retry redrive is "operator" (all current tasks register max_tries=1).
- RERUN_SUCCEEDED_KINDS / _DEVICE_KINDS / _UNCONDITIONAL_DEVICE_KINDS /
  ANALYSIS_STAGES from app.services.jobs_validation (re-exported by the
  app.services.jobs facade).
- Backend factories from FACE_DETECTORS, DIARIZERS, ASD_BACKENDS,
  VOICE_EMBEDDERS, FACE_EMBEDDERS and TRANSCRIBERS; provenance
  backend_setting names the Settings field selecting each registry and
  output_dimension is the ORM Vector width for embedders.

One catalog per existing registry keeps keys collision-free (e.g. "sherpa"
is both a diarizer and a transcriber, in different catalogs) and keeps
registration selective per process exactly as today: importing the API
image pulls only the lazy backend modules (heavy libraries stay inside
constructors), cpu/gpu/edit/train task kinds all register as today (train
placeholders still raise by design when an app worker claims them), and no
entry points, dynamic loading or per-plugin env parsing are introduced.

build_catalogs() is idempotent: the first successful build wins and later
calls return the same catalogs (a kind registered into TASK_REGISTRY under
thawed() after the build is therefore absent from the task catalog, and
queue_for falls back to the pre-existing logic for it). freeze_catalogs()
builds if needed and freezes every catalog; it is called from
app.checks.freeze_registries(), the existing startup freeze point reached
by both the API lifespan and the worker on_startup.
"""

from __future__ import annotations

from typing import Any

from app.core.plugin_registry import (
    PluginCatalog,
    PluginSpec,
    Provenance,
    ResourcePolicy,
    RetryPolicy,
)

__all__ = [
    "build_catalogs",
    "catalogs",
    "freeze_catalogs",
    "get_catalog",
    "get_task_spec",
    "validate_catalogs",
]

#: Catalog name -> backend Settings field, for the provider catalogs.
_PROVIDER_BACKEND_SETTINGS: dict[str, str] = {
    "face-detectors": "face_backend",
    "diarizers": "diarizer_backend",
    "asd-backends": "asd_backend",
    "voice-embedders": "voice_backend",
    "face-embedders": "face_embed_backend",
    "transcribers": "asr_backend",
}

_CATALOG_NAMES: tuple[str, ...] = ("tasks", *_PROVIDER_BACKEND_SETTINGS)

_catalogs: dict[str, PluginCatalog] = {}
_built = False


def _embedding_dimensions() -> tuple[int | None, int | None]:
    """(voice, face) Vector widths from the ORM, via app.checks."""

    try:
        from app.checks import expected_embedding_dimension

        return expected_embedding_dimension("voice"), expected_embedding_dimension("face")
    except Exception:  # noqa: BLE001 - provenance only; never block composition
        return None, None


def _task_category(kind: str, stage_kinds: frozenset[str]) -> str:
    if kind.startswith("export_") or kind == "filmcraft_export":
        return "exporter"
    if kind == "analyze_episode" or kind in stage_kinds:
        return "analyser"
    return "stage"


def _task_device_policy(kind: str, unconditional: frozenset[str]) -> str | None:
    if kind == "transcribe":
        return "transcribe_cuda"
    if kind in unconditional:
        return "unconditional"
    return None


def build_catalogs() -> dict[str, PluginCatalog]:
    """Import the registries' modules and derive one spec per live entry."""

    global _built
    if _built:
        return dict(_catalogs)

    import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)
    from app.asr.base import TRANSCRIBERS
    from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
    from app.embed.registry import FACE_EMBEDDERS, VOICE_EMBEDDERS
    from app.queue.registry import TASK_REGISTRY
    from app.services.jobs_validation import (
        _DEVICE_KINDS,
        _UNCONDITIONAL_DEVICE_KINDS,
        ANALYSIS_STAGES,
        RERUN_SUCCEEDED_KINDS,
    )

    stage_best_effort: dict[str, bool] = {
        kind: best_effort for kind, best_effort, _end in ANALYSIS_STAGES
    }
    stage_kinds = frozenset(stage_best_effort)
    best_effort_kinds = frozenset(k for k, best in stage_best_effort.items() if best)

    built: dict[str, PluginCatalog] = {name: PluginCatalog(name) for name in _CATALOG_NAMES}

    task_catalog = built["tasks"]
    for kind, task_spec in TASK_REGISTRY.items():
        device_field = _DEVICE_KINDS.get(kind)
        settings_fields: tuple[str, ...] = ()
        if device_field is not None:
            settings_fields = (device_field,)
        if kind == "transcribe" and "asr_backend" not in settings_fields:
            settings_fields = (*settings_fields, "asr_backend")
        capabilities: list[str] = []
        if kind in RERUN_SUCCEEDED_KINDS:
            capabilities.append("rerun_succeeded")
        if kind in stage_kinds:
            capabilities.append("analysis_stage")
        if kind in best_effort_kinds:
            capabilities.append("best_effort")
        if device_field is not None:
            capabilities.append("device_routed")
        if kind in _UNCONDITIONAL_DEVICE_KINDS:
            capabilities.append("unconditional_device")
        if kind == "transcribe":
            capabilities.append("transcribe_cuda")
        backend_setting = device_field
        if kind == "transcribe":
            backend_setting = "asr_backend"
        device_policy = _task_device_policy(kind, _UNCONDITIONAL_DEVICE_KINDS)
        if device_policy is None and device_field is not None:
            device_policy = "route_by_device"
        failure = "fail_fast"
        if kind in best_effort_kinds:
            failure = "best_effort_in_chain"
        elif kind in stage_kinds:
            failure = "fatal_in_chain"
        task_catalog.add(
            PluginSpec(
                key=kind,
                category=_task_category(kind, stage_kinds),
                factory=task_spec.func,
                capabilities=tuple(capabilities),
                settings_fields=settings_fields,
                resources=ResourcePolicy(
                    queue=task_spec.queue,
                    timeout_s=task_spec.timeout_s,
                    keep_result_s=task_spec.keep_result_s,
                    device_setting=device_field,
                    device_policy=device_policy,
                ),
                retry=RetryPolicy(max_tries=task_spec.max_tries, redrive="operator"),
                idempotency=(
                    "rerun_succeeded" if kind in RERUN_SUCCEEDED_KINDS else "succeeded_is_final"
                ),
                failure=failure,
                provenance=Provenance(
                    fingerprint_version="1",
                    backend_setting=backend_setting,
                ),
            )
        )

    voice_dim, face_dim = _embedding_dimensions()
    provider_specs: list[tuple[str, Any, str, str, int | None, dict[str, str | None]]] = [
        ("face-detectors", FACE_DETECTORS, "analyser", "face_detection", None, {}),
        ("diarizers", DIARIZERS, "analyser", "diarization", None, {}),
        ("asd-backends", ASD_BACKENDS, "analyser", "active_speaker_detection", None, {}),
        (
            "voice-embedders",
            VOICE_EMBEDDERS,
            "provider",
            "voice_embedding",
            voice_dim,
            {
                "eres2net": "sherpa-onnx",
                "eres2net-onnx": "kaldi-fbank",
                "ecapa-onnx": "speechbrain-fbank",
            },
        ),
        ("face-embedders", FACE_EMBEDDERS, "provider", "face_embedding", face_dim, {}),
        ("transcribers", TRANSCRIBERS, "analyser", "transcription", None, {}),
    ]
    for catalog_name, registry, category, capability, dimension, frontends in provider_specs:
        catalog = built[catalog_name]
        backend_setting = _PROVIDER_BACKEND_SETTINGS[catalog_name]
        for key, factory in registry.items():
            catalog.add(
                PluginSpec(
                    key=key,
                    category=category,
                    factory=factory,
                    capabilities=(capability,),
                    settings_fields=(backend_setting,),
                    idempotency="stateless",
                    provenance=Provenance(
                        backend_setting=backend_setting,
                        output_dimension=dimension,
                        frontend=frontends.get(key),
                    ),
                )
            )

    _catalogs.update(built)
    _built = True
    return dict(_catalogs)


def catalogs() -> dict[str, PluginCatalog]:
    """The composed catalogs, building them on first use."""

    return build_catalogs()


def get_catalog(name: str) -> PluginCatalog:
    """One composed catalog by name (builds on first use)."""

    return build_catalogs()[name]


def get_task_spec(kind: str) -> PluginSpec | None:
    """The task-catalog spec for ``kind``, or None when not composed.

    Building is lazy and idempotent; callers that must never change
    behavior (queue_for) treat None as "use the pre-existing logic".
    """

    return build_catalogs()["tasks"].try_get(kind)


def freeze_catalogs() -> dict[str, PluginCatalog]:
    """Build (if needed) and freeze every catalog. Idempotent."""

    built = build_catalogs()
    for catalog in built.values():
        catalog.freeze()
    return built


def validate_catalogs() -> list[str]:
    """Cross-check composed specs against the live registries/tables.

    Returns human-readable mismatches (empty means the catalogs faithfully
    derive from today's registries). This only reads; it never registers.
    """

    import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)
    from app.asr.base import TRANSCRIBERS
    from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
    from app.embed.registry import FACE_EMBEDDERS, VOICE_EMBEDDERS
    from app.queue.registry import TASK_REGISTRY
    from app.services.jobs_validation import (
        _DEVICE_KINDS,
        _UNCONDITIONAL_DEVICE_KINDS,
        ANALYSIS_STAGES,
        RERUN_SUCCEEDED_KINDS,
    )

    built = build_catalogs()
    errors: list[str] = []
    tasks = built["tasks"]
    for kind, task_spec in TASK_REGISTRY.items():
        spec = tasks.try_get(kind)
        if spec is None:
            # One-way catalog-subset-of-registry semantics (same direction
            # as the provider catalogs below): the catalog is a
            # first-build-wins snapshot, so a task registered into
            # TASK_REGISTRY after the build (tests thaw-add fakes) is
            # absent from it without being an error - routing still
            # resolves it through the live registry. Catalog-present
            # entries are still fully cross-checked below.
            continue
        if spec.factory is not task_spec.func:
            errors.append(f"task {kind!r} catalog factory differs from TaskSpec.func")
        if spec.resources.queue != task_spec.queue:
            errors.append(f"task {kind!r} catalog queue differs from TaskSpec.queue")
        if spec.resources.timeout_s != task_spec.timeout_s:
            errors.append(f"task {kind!r} catalog timeout differs from TaskSpec.timeout_s")
        if spec.resources.keep_result_s != task_spec.keep_result_s:
            errors.append(f"task {kind!r} catalog keep_result differs from TaskSpec")
        if spec.retry.max_tries != task_spec.max_tries:
            errors.append(f"task {kind!r} catalog max_tries differs from TaskSpec.max_tries")
        if spec.resources.device_setting != _DEVICE_KINDS.get(kind):
            errors.append(f"task {kind!r} catalog device_setting differs from _DEVICE_KINDS")
        if (kind in _UNCONDITIONAL_DEVICE_KINDS) != (
            spec.resources.device_policy == "unconditional"
        ):
            errors.append(f"task {kind!r} catalog device_policy differs unconditional set")
        if (kind in RERUN_SUCCEEDED_KINDS) != ("rerun_succeeded" in spec.capabilities):
            errors.append(f"task {kind!r} catalog rerun capability differs from table")
        if spec.idempotency != (
            "rerun_succeeded" if kind in RERUN_SUCCEEDED_KINDS else "succeeded_is_final"
        ):
            errors.append(f"task {kind!r} catalog idempotency differs from table")
    best_effort = {kind for kind, best, _end in ANALYSIS_STAGES if best}
    catalog_best = {key for key, spec in tasks.items() if spec.failure == "best_effort_in_chain"}
    if catalog_best != best_effort:
        errors.append("plugin catalog best-effort set differs from ANALYSIS_STAGES")

    registries: dict[str, Any] = {
        "face-detectors": FACE_DETECTORS,
        "diarizers": DIARIZERS,
        "asd-backends": ASD_BACKENDS,
        "voice-embedders": VOICE_EMBEDDERS,
        "face-embedders": FACE_EMBEDDERS,
        "transcribers": TRANSCRIBERS,
    }
    for name, registry in registries.items():
        catalog = built[name]
        # Direction matters: the catalog is a frozen snapshot from build
        # time, so a registry entry added afterwards (tests thaw-add fake
        # backends) is absent from the catalog without being an error -
        # construction still resolves it through the live registry. A
        # catalog entry the registry no longer holds (or holds with a
        # different factory) is a genuine composition mismatch.
        for key, spec in catalog.items():
            factory = registry.try_get(key)
            if factory is None:
                errors.append(f"{name} entry {key!r} in plugin catalog but not registry")
            elif spec.factory is not factory:
                errors.append(f"{name} entry {key!r} catalog factory differs from registry")
    return errors
