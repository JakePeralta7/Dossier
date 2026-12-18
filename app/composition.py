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
- Exporter specs for labels/Pensieve declare their consent purpose and
  requires_cleared in the spec; the consent gates stay inside the service
  implementations (fail-closed), never granted or bypassed by metadata.
- Backend factories from FACE_DETECTORS, DIARIZERS, ASD_BACKENDS,
  VOICE_EMBEDDERS, FACE_EMBEDDERS and TRANSCRIBERS. The catalog factory is a
  closure defined here that absorbs each family's heterogeneous constructor
  (YuNet thresholds, sherpa's two paths, ASD path+device, optional ArcFace
  path, ASR AsrArtifacts bundle). TrackService._make_* and the ASR factory
  delegate to these catalogs/helpers; the _make_* methods remain the
  established test patch points. Provenance backend_setting names the
  Settings field selecting each registry, output_dimension is the ORM Vector
  width for embedders, and frontend carries the documented ONNX voice front
  end. Closures verify a constructed embedder against its catalog spec
  (dimension and frontend) fail-closed.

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
queue_for falls back to the pre-existing logic for it; a provider registered
after the build is absent from the provider catalog and construction falls
back to the live registry). freeze_catalogs() builds if needed and freezes
every catalog; it is called from app.checks.freeze_registries(), the
existing startup freeze point reached by both the API lifespan and the
worker on_startup.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from app.core.plugin_registry import (
    PluginCatalog,
    PluginSpec,
    Provenance,
    ResourcePolicy,
    RetryPolicy,
)

if TYPE_CHECKING:
    from app.services.task_catalog import TaskCatalog

__all__ = [
    "PROVIDER_BACKEND_SETTINGS",
    "VOICE_EMBEDDER_FRONTENDS",
    "build_catalogs",
    "build_transcriber",
    "catalogs",
    "create_asd_scorer",
    "create_diarizer",
    "create_face_detector",
    "create_face_embedder",
    "create_voice_embedder",
    "freeze_catalogs",
    "get_catalog",
    "get_task_spec",
    "provider_factory_class",
    "provider_provenance_errors",
    "task_catalog",
    "validate_catalogs",
]

logger = logging.getLogger(__name__)

#: Catalog name -> backend Settings field, for the provider catalogs.
PROVIDER_BACKEND_SETTINGS: dict[str, str] = {
    "face-detectors": "face_backend",
    "diarizers": "diarizer_backend",
    "asd-backends": "asd_backend",
    "voice-embedders": "voice_backend",
    "face-embedders": "face_embed_backend",
    "transcribers": "asr_backend",
}

#: Documented feature front end per voice-embedding backend.
VOICE_EMBEDDER_FRONTENDS: dict[str, str] = {
    "eres2net": "sherpa-onnx",
    "eres2net-onnx": "kaldi-fbank",
    "ecapa-onnx": "speechbrain-fbank",
}
_VOICE_FRONTENDS: frozenset[str] = frozenset({"sherpa-onnx", "kaldi-fbank", "speechbrain-fbank"})

#: Exporter task kind -> consent purpose declared in its spec metadata.
_EXPORTER_PURPOSES: dict[str, str] = {
    "export_labels": "labels",
    "export_pensieve": "pensieve",
}

#: Function attribute linking a provider closure to the registry class it wraps.
_PROVIDER_CLASS_ATTR = "__provider_registry_factory__"

_CATALOG_NAMES: tuple[str, ...] = ("tasks", *PROVIDER_BACKEND_SETTINGS)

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


# ---------------------------------------------------------------------------
# Provider factory closures: heterogeneous constructors live here, not in
# TrackService._make_* bodies. Each closure reads the Settings singleton at
# call time so runtime/test settings patches behave exactly as before, and
# builds no model until invoked.
# ---------------------------------------------------------------------------


def _tag_provider_factory(factory: Callable[..., Any], kind: Any) -> Callable[..., Any]:
    """Attach the wrapped registry class so validation can cross-check it."""

    setattr(factory, _PROVIDER_CLASS_ATTR, kind)
    return factory


def provider_factory_class(factory: Callable[..., Any] | None) -> Any:
    """The live registry class a provider catalog factory closure wraps."""

    return getattr(factory, _PROVIDER_CLASS_ATTR, None)


def _face_detector_factory(kind: Any) -> Callable[[], Any]:
    def factory() -> Any:
        from app.config import settings

        return kind(
            settings.face_model_path,
            score_floor=settings.face_score_floor,
            min_width_ratio=settings.face_min_width,
            max_cy_ratio=settings.face_max_cy,
            min_aspect=settings.face_min_aspect,
            max_aspect=settings.face_max_aspect,
        )

    return _tag_provider_factory(factory, kind)


def _diarizer_factory(kind: Any) -> Callable[[], Any]:
    def factory() -> Any:
        from app.config import settings

        return kind(
            settings.diarization_segmentation_model,
            settings.diarization_embedding_model,
            num_speakers=None,
        )

    return _tag_provider_factory(factory, kind)


def _asd_factory(kind: Any) -> Callable[[], Any]:
    def factory() -> Any:
        from app.config import settings

        return kind(settings.asd_model_path, device=settings.asd_device)

    return _tag_provider_factory(factory, kind)


def _voice_embedder_factory(kind: Any, key: str) -> Callable[[], Any]:
    def factory() -> Any:
        from app.config import settings

        embedder = kind(settings.voice_model_path)
        _verify_constructed_provenance("voice-embedders", key, embedder)
        return embedder

    return _tag_provider_factory(factory, kind)


def _face_embedder_factory(kind: Any, key: str) -> Callable[[], Any]:
    def factory() -> Any:
        from app.config import settings

        embedder = kind(settings.face_embed_model_path)
        _verify_constructed_provenance("face-embedders", key, embedder)
        return embedder

    return _tag_provider_factory(factory, kind)


def _transcriber_factory(kind: Any) -> Callable[..., Any]:
    def factory(artifacts: Any, *, device: str = "cpu") -> Any:
        return kind(artifacts, device=device)

    return _tag_provider_factory(factory, kind)


def _provider_factory_for(catalog_name: str, key: str, kind: Any) -> Callable[..., Any]:
    if catalog_name == "face-detectors":
        return _face_detector_factory(kind)
    if catalog_name == "diarizers":
        return _diarizer_factory(kind)
    if catalog_name == "asd-backends":
        return _asd_factory(kind)
    if catalog_name == "voice-embedders":
        return _voice_embedder_factory(kind, key)
    if catalog_name == "face-embedders":
        return _face_embedder_factory(kind, key)
    if catalog_name == "transcribers":
        return _transcriber_factory(kind)
    raise KeyError(f"unknown provider catalog {catalog_name!r}")


def _provider_registry(catalog_name: str) -> Any:
    if catalog_name == "face-detectors":
        from app.detect.registry import FACE_DETECTORS

        return FACE_DETECTORS
    if catalog_name == "diarizers":
        from app.detect.registry import DIARIZERS

        return DIARIZERS
    if catalog_name == "asd-backends":
        from app.detect.registry import ASD_BACKENDS

        return ASD_BACKENDS
    if catalog_name == "voice-embedders":
        from app.embed.registry import VOICE_EMBEDDERS

        return VOICE_EMBEDDERS
    if catalog_name == "face-embedders":
        from app.embed.registry import FACE_EMBEDDERS

        return FACE_EMBEDDERS
    if catalog_name == "transcribers":
        from app.asr.base import TRANSCRIBERS

        return TRANSCRIBERS
    raise KeyError(f"unknown provider catalog {catalog_name!r}")


def _verify_constructed_provenance(catalog_name: str, key: str, plugin: Any) -> None:
    """Fail closed when a constructed provider disagrees with its spec."""

    catalog = _catalogs.get(catalog_name)
    spec = None if catalog is None else catalog.try_get(key)
    if spec is None:
        # First-build-wins snapshot: a registry entry added after the build
        # (tests thaw-add fakes) has no composed spec to enforce; the live
        # registry construction path still serves it as before.
        logger.debug(
            "no composed %s spec for %r (absent from first-build snapshot); "
            "skipping construction provenance verification",
            catalog_name,
            key,
        )
        return
    provenance = spec.provenance
    if provenance.output_dimension is not None:
        actual = getattr(plugin, "dimension", None)
        if actual is None:
            raise RuntimeError(
                f"{catalog_name} plugin {key!r} did not report a dimension; "
                f"catalog provenance expects {provenance.output_dimension}"
            )
        if int(actual) != int(provenance.output_dimension):
            raise RuntimeError(
                f"{catalog_name} plugin {key!r} reports dimension {int(actual)}, "
                f"but catalog provenance expects {int(provenance.output_dimension)}"
            )
    if catalog_name == "voice-embedders" and provenance.frontend is not None:
        actual_frontend = getattr(plugin, "frontend", None)
        expected_frontend = provenance.frontend
        if expected_frontend in ("kaldi-fbank", "speechbrain-fbank"):
            if actual_frontend != expected_frontend:
                raise RuntimeError(
                    f"voice embedder {key!r} declares frontend {actual_frontend!r}, "
                    f"but catalog provenance expects {expected_frontend!r}"
                )
        elif actual_frontend is not None and actual_frontend != expected_frontend:
            raise RuntimeError(
                f"voice embedder {key!r} declares frontend {actual_frontend!r}, "
                f"but catalog provenance expects {expected_frontend!r}"
            )


def provider_provenance_errors(catalog_name: str, spec: PluginSpec) -> list[str]:
    """Provenance expectations in a provider spec, checked fail-closed."""

    errors: list[str] = []
    expected_setting = PROVIDER_BACKEND_SETTINGS.get(catalog_name)
    if expected_setting is None:
        return errors
    if spec.provenance.backend_setting != expected_setting:
        errors.append(
            f"{catalog_name} entry {spec.key!r} backend_setting "
            f"{spec.provenance.backend_setting!r} is not {expected_setting!r}"
        )
    if expected_setting not in spec.settings_fields:
        errors.append(
            f"{catalog_name} entry {spec.key!r} settings_fields omit {expected_setting!r}"
        )
    embedder_kind = {
        "voice-embedders": "voice",
        "face-embedders": "face",
    }.get(catalog_name)
    if embedder_kind is not None:
        try:
            from app.checks import expected_embedding_dimension

            expected_dimension = expected_embedding_dimension(embedder_kind)
        except Exception as exc:  # noqa: BLE001 - startup reports, never raises
            errors.append(
                f"cannot determine expected {embedder_kind} embedding dimension: "
                f"{type(exc).__name__}: {exc}"
            )
        else:
            actual_dimension = spec.provenance.output_dimension
            if actual_dimension != expected_dimension:
                errors.append(
                    f"{catalog_name} entry {spec.key!r} output_dimension "
                    f"{actual_dimension!r} is not the {embedder_kind} Vector width "
                    f"{expected_dimension}"
                )
    elif spec.provenance.output_dimension is not None:
        errors.append(
            f"{catalog_name} entry {spec.key!r} unexpectedly declares "
            f"output_dimension {spec.provenance.output_dimension!r}"
        )
    if catalog_name == "voice-embedders":
        frontend = spec.provenance.frontend
        if frontend is not None and frontend not in _VOICE_FRONTENDS:
            errors.append(f"voice-embedders entry {spec.key!r} has unknown frontend {frontend!r}")
        expected_frontend = VOICE_EMBEDDER_FRONTENDS.get(spec.key)
        if expected_frontend is not None and frontend != expected_frontend:
            errors.append(
                f"voice-embedders entry {spec.key!r} frontend {frontend!r} "
                f"is not {expected_frontend!r}"
            )
        # Lock the implementation's own fail-closed expectations to the spec
        # so a spec edit cannot silently disagree with model construction.
        try:
            from app.embed.registry import VOICE_EMBEDDERS

            kind = VOICE_EMBEDDERS.try_get(spec.key)
        except Exception:  # noqa: BLE001 - validation reports, never raises
            kind = None
        if kind is not None:
            class_dimension = getattr(kind, "expected_dimension", None)
            if class_dimension is not None and class_dimension != spec.provenance.output_dimension:
                errors.append(
                    f"voice-embedders entry {spec.key!r} implementation expects dimension "
                    f"{class_dimension}, catalog declares {spec.provenance.output_dimension!r}"
                )
            class_frontend = getattr(kind, "expected_frontend", None)
            if class_frontend is not None and class_frontend != frontend:
                errors.append(
                    f"voice-embedders entry {spec.key!r} implementation expects frontend "
                    f"{class_frontend!r}, catalog declares {frontend!r}"
                )
    elif spec.provenance.frontend is not None:
        errors.append(
            f"{catalog_name} entry {spec.key!r} unexpectedly declares "
            f"frontend {spec.provenance.frontend!r}"
        )
    return errors


def _create_provider(catalog_name: str, key: str, *args: Any, **kwargs: Any) -> Any:
    """Construct one provider through its catalog spec (or live-registry fallback)."""

    catalog = get_catalog(catalog_name)
    if catalog.try_get(key) is not None:
        return catalog.create(key, *args, **kwargs)
    # One-way snapshot semantics: a provider added to the live registry after
    # the catalog build is not in the snapshot; construct it through the same
    # family closure wrapping the live registry class.
    registry = _provider_registry(catalog_name)
    kind = registry.get(key)
    return _provider_factory_for(catalog_name, key, kind)(*args, **kwargs)


def create_face_detector() -> Any:
    """Construct the configured face detector through the catalog."""

    from app.config import settings

    return _create_provider("face-detectors", settings.face_backend)


def create_diarizer() -> Any:
    """Construct the configured diarizer through the catalog."""

    from app.config import settings

    return _create_provider("diarizers", settings.diarizer_backend)


def create_asd_scorer() -> Any:
    """Construct the configured active-speaker scorer through the catalog."""

    from app.config import settings

    return _create_provider("asd-backends", settings.asd_backend)


def create_voice_embedder() -> Any:
    """Construct the configured voice embedder through the catalog."""

    from app.config import settings

    return _create_provider("voice-embedders", settings.voice_backend)


def create_face_embedder() -> Any:
    """Construct the configured face embedder through the catalog."""

    from app.config import settings

    key = settings.face_embed_backend
    if not key:
        raise RuntimeError("face identity is not enabled")
    return _create_provider("face-embedders", key)


def build_transcriber(
    backend: str,
    transcriber_type: Any,
    artifacts: Any,
    *,
    device: str = "cpu",
) -> Any:
    """Construct one transcriber through the catalog (AsrArtifacts absorbed)."""

    catalog = get_catalog("transcribers")
    if catalog.try_get(backend) is not None:
        return catalog.create(backend, artifacts, device=device)
    return _transcriber_factory(transcriber_type)(artifacts, device=device)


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
        purpose = _EXPORTER_PURPOSES.get(kind)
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
                purpose=purpose,
                requires_cleared=purpose is not None,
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
            dict(VOICE_EMBEDDER_FRONTENDS),
        ),
        ("face-embedders", FACE_EMBEDDERS, "provider", "face_embedding", face_dim, {}),
        ("transcribers", TRANSCRIBERS, "analyser", "transcription", None, {}),
    ]
    for catalog_name, registry, category, capability, dimension, frontends in provider_specs:
        catalog = built[catalog_name]
        backend_setting = PROVIDER_BACKEND_SETTINGS[catalog_name]
        for key, kind in registry.items():
            catalog.add(
                PluginSpec(
                    key=key,
                    category=category,
                    factory=_provider_factory_for(catalog_name, key, kind),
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


def task_catalog() -> TaskCatalog:
    """The process task catalog used by services that are not given one."""

    from app.queue.catalog import TASK_CATALOG

    return TASK_CATALOG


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
        expected_purpose = _EXPORTER_PURPOSES.get(kind)
        if spec.purpose != expected_purpose:
            errors.append(f"task {kind!r} catalog purpose differs from exporter table")
        if spec.requires_cleared != (expected_purpose is not None):
            errors.append(f"task {kind!r} catalog requires_cleared differs from exporter table")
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
            elif provider_factory_class(spec.factory) is not factory:
                errors.append(f"{name} entry {key!r} catalog factory differs from registry")
            errors.extend(provider_provenance_errors(name, spec))
    return errors
