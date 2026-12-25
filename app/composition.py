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
worker on_startup. reset_catalogs() is the explicit test/rebuild seam; it
drops the snapshot, not the registries, and production never calls it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.core.plugin_registry import (
    PluginCatalog,
    PluginSpec,
    Provenance,
    ResourcePolicy,
    RetryPolicy,
)

if TYPE_CHECKING:
    from app.config import Settings
    from app.services.task_catalog import TaskCatalog

__all__ = [
    "PROVIDER_BACKEND_SETTINGS",
    "PROVIDER_FAMILIES",
    "ProviderFamily",
    "VAD_CATALOG_NAME",
    "VOICE_EMBEDDER_FRONTENDS",
    "build_catalogs",
    "build_transcriber",
    "build_vad_catalog",
    "catalog_keys",
    "catalogs",
    "create_asd_scorer",
    "create_diarizer",
    "create_face_detector",
    "create_face_embedder",
    "create_vad_backend",
    "create_voice_embedder",
    "freeze_catalogs",
    "get_catalog",
    "get_task_spec",
    "provider_factory_class",
    "provider_provenance_errors",
    "reset_catalogs",
    "settings_options_for",
    "task_catalog",
    "validate_catalogs",
    "vad_catalog",
]

logger = logging.getLogger(__name__)

_EMBEDDER_KINDS: frozenset[str] = frozenset({"voice", "face"})

#: Separate plugin catalog for the VAD backend registry (not a settings-driven
#: ProviderFamily entry: VAD has no provider in PROVIDER_FAMILIES order).
VAD_CATALOG_NAME = "vad-backends"

RegistryGetter = Callable[[], Any]
FactoryBuilder = Callable[[Any, str], Callable[..., Any]]


@dataclass(frozen=True, slots=True)
class ProviderFamily:
    """The single description of one provider catalog.

    Every provider table, dispatch chain and catalog metadata field in this
    module derives from PROVIDER_FAMILIES; adding a family means adding one
    entry here (plus its registry getter and factory builder).
    """

    catalog_name: str
    settings_field: str
    category: str
    capability: str
    registry: RegistryGetter
    factory_builder: FactoryBuilder
    label: str = ""
    embedder_kind: str | None = None
    frontends: tuple[tuple[str, str], ...] = ()


def _families_by_name(families: tuple[ProviderFamily, ...]) -> dict[str, ProviderFamily]:
    return {family.catalog_name: family for family in families}


def _catalog_names(families: tuple[ProviderFamily, ...]) -> tuple[str, ...]:
    return ("tasks", *(family.catalog_name for family in families))


def _backend_settings(families: tuple[ProviderFamily, ...]) -> dict[str, str]:
    return {family.catalog_name: family.settings_field for family in families}


def _frontends(family: ProviderFamily) -> dict[str, str]:
    return dict(family.frontends)


def _provider_dimension(
    family: ProviderFamily, voice_dim: int | None, face_dim: int | None
) -> int | None:
    if family.embedder_kind == "voice":
        return voice_dim
    if family.embedder_kind == "face":
        return face_dim
    return None


def _embedder_family(
    families: tuple[ProviderFamily, ...], embedder_kind: str
) -> ProviderFamily | None:
    for family in families:
        if family.embedder_kind == embedder_kind:
            return family
    return None


def _provider_family_errors(families: tuple[ProviderFamily, ...]) -> list[str]:
    """Consistency errors for a family tuple (empty means well formed)."""

    errors: list[str] = []
    names = [family.catalog_name for family in families]
    settings = [family.settings_field for family in families]
    for name in sorted({name for name in names if names.count(name) > 1}):
        errors.append(f"duplicate provider family catalog name {name!r}")
    for field in sorted({field for field in settings if settings.count(field) > 1}):
        errors.append(f"duplicate provider family settings field {field!r}")
    for family in families:
        label = family.catalog_name or "<unnamed>"
        if not family.catalog_name:
            errors.append("provider family has an empty catalog name")
        if not family.settings_field:
            errors.append(f"{label} provider family has an empty settings field")
        if not family.category:
            errors.append(f"{label} provider family has an empty category")
        if not family.capability:
            errors.append(f"{label} provider family has an empty capability")
        if family.embedder_kind is not None and family.embedder_kind not in _EMBEDDER_KINDS:
            errors.append(
                f"{label} provider family has unknown embedder kind {family.embedder_kind!r}"
            )
        if family.embedder_kind == "voice" and not family.frontends:
            errors.append(f"{label} voice provider family declares no frontends")
    return errors


#: Exporter task kind -> consent purpose declared in its spec metadata.
_EXPORTER_PURPOSES: dict[str, str] = {
    "export_labels": "labels",
    "export_pensieve": "pensieve",
}

#: Function attribute linking a provider closure to the registry class it wraps.
_PROVIDER_CLASS_ATTR = "__provider_registry_factory__"

_catalogs: dict[str, PluginCatalog] = {}
_built = False
_vad_catalog: PluginCatalog | None = None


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


def _resolved_settings(config: Settings | None) -> Settings:
    """The injected settings, or the process view for request-less callers."""

    from app.config import settings

    return config if config is not None else settings


def _face_detector_factory(kind: Any) -> Callable[..., Any]:
    def factory(*, config: Settings | None = None) -> Any:
        cfg = _resolved_settings(config)
        return kind(
            cfg.face_model_path,
            score_floor=cfg.face_score_floor,
            min_width_ratio=cfg.face_min_width,
            max_cy_ratio=cfg.face_max_cy,
            min_aspect=cfg.face_min_aspect,
            max_aspect=cfg.face_max_aspect,
        )

    return _tag_provider_factory(factory, kind)


def _diarizer_factory(kind: Any) -> Callable[..., Any]:
    def factory(*, config: Settings | None = None) -> Any:
        cfg = _resolved_settings(config)
        return kind(
            cfg.diarization_segmentation_model,
            cfg.diarization_embedding_model,
            num_speakers=None,
        )

    return _tag_provider_factory(factory, kind)


def _asd_factory(kind: Any) -> Callable[..., Any]:
    def factory(*, config: Settings | None = None) -> Any:
        cfg = _resolved_settings(config)
        return kind(cfg.asd_model_path, device=cfg.asd_device)

    return _tag_provider_factory(factory, kind)


def _voice_embedder_factory(kind: Any, key: str) -> Callable[..., Any]:
    def factory(*, config: Settings | None = None) -> Any:
        cfg = _resolved_settings(config)
        embedder = kind(cfg.voice_model_path)
        _verify_embedder_provenance("voice", key, embedder)
        return embedder

    return _tag_provider_factory(factory, kind)


def _face_embedder_factory(kind: Any, key: str) -> Callable[..., Any]:
    def factory(*, config: Settings | None = None) -> Any:
        cfg = _resolved_settings(config)
        embedder = kind(cfg.face_embed_model_path)
        _verify_embedder_provenance("face", key, embedder)
        return embedder

    return _tag_provider_factory(factory, kind)


def _transcriber_factory(kind: Any) -> Callable[..., Any]:
    def factory(artifacts: Any, *, device: str = "cpu") -> Any:
        return kind(artifacts, device=device)

    return _tag_provider_factory(factory, kind)


def _vad_factory(kind: Any) -> Callable[..., Any]:
    """Adapt a registered VAD backend class/function to the catalog factory.

    Classes are instantiated per call; a callable backend function is returned
    as-is and invoked by ``app.media.vad.speech_intervals``.
    """

    def factory(*, config: Settings | None = None) -> Any:
        del config
        if isinstance(kind, type):
            return kind()
        return kind

    return _tag_provider_factory(factory, kind)


# ---------------------------------------------------------------------------
# Provider families: one descriptor per catalog. The tuple below is the only
# family list; every provider table, dispatch chain and catalog metadata field
# derives from it.
# ---------------------------------------------------------------------------


def _face_detector_registry() -> Any:
    from app.detect.registry import FACE_DETECTORS

    return FACE_DETECTORS


def _diarizer_registry() -> Any:
    from app.detect.registry import DIARIZERS

    return DIARIZERS


def _asd_registry() -> Any:
    from app.detect.registry import ASD_BACKENDS

    return ASD_BACKENDS


def _voice_embedder_registry() -> Any:
    from app.embed.registry import VOICE_EMBEDDERS

    return VOICE_EMBEDDERS


def _face_embedder_registry() -> Any:
    from app.embed.registry import FACE_EMBEDDERS

    return FACE_EMBEDDERS


def _transcriber_registry() -> Any:
    from app.asr.base import TRANSCRIBERS

    return TRANSCRIBERS


def _kind_only_builder(
    builder: Callable[[Any], Callable[..., Any]],
) -> FactoryBuilder:
    """Adapt a key-independent factory closure to the uniform builder signature."""

    def build(kind: Any, _key: str) -> Callable[..., Any]:
        return builder(kind)

    return build


PROVIDER_FAMILIES: tuple[ProviderFamily, ...] = (
    ProviderFamily(
        catalog_name="face-detectors",
        settings_field="face_backend",
        category="analyser",
        capability="face_detection",
        registry=_face_detector_registry,
        factory_builder=_kind_only_builder(_face_detector_factory),
        label="face",
    ),
    ProviderFamily(
        catalog_name="diarizers",
        settings_field="diarizer_backend",
        category="analyser",
        capability="diarization",
        registry=_diarizer_registry,
        factory_builder=_kind_only_builder(_diarizer_factory),
        label="diarizer",
    ),
    ProviderFamily(
        catalog_name="asd-backends",
        settings_field="asd_backend",
        category="analyser",
        capability="active_speaker_detection",
        registry=_asd_registry,
        factory_builder=_kind_only_builder(_asd_factory),
        label="asd",
    ),
    ProviderFamily(
        catalog_name="voice-embedders",
        settings_field="voice_backend",
        category="provider",
        capability="voice_embedding",
        registry=_voice_embedder_registry,
        factory_builder=_voice_embedder_factory,
        label="voice",
        embedder_kind="voice",
        frontends=(
            ("eres2net", "sherpa-onnx"),
            ("eres2net-onnx", "kaldi-fbank"),
            ("ecapa-onnx", "speechbrain-fbank"),
        ),
    ),
    ProviderFamily(
        catalog_name="face-embedders",
        settings_field="face_embed_backend",
        category="provider",
        capability="face_embedding",
        registry=_face_embedder_registry,
        factory_builder=_face_embedder_factory,
        label="face-embed",
        embedder_kind="face",
    ),
    ProviderFamily(
        catalog_name="transcribers",
        settings_field="asr_backend",
        category="analyser",
        capability="transcription",
        registry=_transcriber_registry,
        factory_builder=_kind_only_builder(_transcriber_factory),
        label="asr",
    ),
)

_FAMILIES_BY_NAME: dict[str, ProviderFamily] = _families_by_name(PROVIDER_FAMILIES)

_FAMILIES_BY_CAPABILITY: dict[str, ProviderFamily] = {
    family.capability: family for family in PROVIDER_FAMILIES
}

#: Catalog name -> backend Settings field, for the provider catalogs.
PROVIDER_BACKEND_SETTINGS: dict[str, str] = _backend_settings(PROVIDER_FAMILIES)

_CATALOG_NAMES: tuple[str, ...] = _catalog_names(PROVIDER_FAMILIES)

_VOICE_FAMILY: ProviderFamily | None = _embedder_family(PROVIDER_FAMILIES, "voice")

#: Documented feature front end per voice-embedding backend.
VOICE_EMBEDDER_FRONTENDS: dict[str, str] = (
    _frontends(_VOICE_FAMILY) if _VOICE_FAMILY is not None else {}
)
_VOICE_FRONTENDS: frozenset[str] = frozenset(VOICE_EMBEDDER_FRONTENDS.values())


def _provider_factory_for(catalog_name: str, key: str, kind: Any) -> Callable[..., Any]:
    family = _FAMILIES_BY_NAME.get(catalog_name)
    if family is None:
        raise KeyError(f"unknown provider catalog {catalog_name!r}")
    return family.factory_builder(kind, key)


def _provider_registry(catalog_name: str) -> Any:
    family = _FAMILIES_BY_NAME.get(catalog_name)
    if family is None:
        raise KeyError(f"unknown provider catalog {catalog_name!r}")
    return family.registry()


def _provider_plugin_spec(
    family: ProviderFamily,
    key: str,
    kind: Any,
    *,
    output_dimension: int | None = None,
    frontend: str | None = None,
) -> PluginSpec:
    """Derive one provider catalog spec from its family descriptor."""

    return PluginSpec(
        key=key,
        category=family.category,
        factory=_provider_factory_for(family.catalog_name, key, kind),
        capabilities=(family.capability,),
        settings_fields=(family.settings_field,),
        idempotency="stateless",
        provenance=Provenance(
            backend_setting=family.settings_field,
            output_dimension=output_dimension,
            frontend=frontend,
        ),
    )


def _vad_plugin_spec(key: str, kind: Any) -> PluginSpec:
    """Derive one VAD catalog spec from the live VAD registry entry."""

    return PluginSpec(
        key=key,
        category="analyser",
        factory=_vad_factory(kind),
        capabilities=("voice_activity_detection",),
        settings_fields=("vad_backend",),
        idempotency="stateless",
        provenance=Provenance(backend_setting="vad_backend"),
    )


def catalog_keys(catalog_name: str) -> tuple[str, ...] | None:
    """Read-only registry keys for a catalog (selector metadata projection)."""

    family = _FAMILIES_BY_NAME.get(catalog_name)
    if family is not None:
        return tuple(key for key, _kind in family.registry().items())
    if catalog_name == VAD_CATALOG_NAME:
        from app.media.vad import VAD_BACKENDS

        return tuple(key for key, _kind in VAD_BACKENDS.items())
    return None


def settings_options_for(field_name: str) -> tuple[str, ...] | None:
    """Registered backend options for a Settings field, else None.

    Keeps the Pydantic Settings field as the typed config source while UI
    option lists derive from the same registries that construct backends.
    """

    for family in PROVIDER_FAMILIES:
        if family.settings_field == field_name:
            return catalog_keys(family.catalog_name)
    if field_name == "vad_backend":
        return catalog_keys(VAD_CATALOG_NAME)
    return None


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
    family = _FAMILIES_BY_NAME.get(catalog_name)
    if family is not None and family.embedder_kind == "voice" and provenance.frontend is not None:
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


def _verify_embedder_provenance(embedder_kind: str, key: str, plugin: Any) -> None:
    """Verify a constructed embedder against its family's catalog spec."""

    family = _embedder_family(PROVIDER_FAMILIES, embedder_kind)
    if family is not None:
        _verify_constructed_provenance(family.catalog_name, key, plugin)


def provider_provenance_errors(catalog_name: str, spec: PluginSpec) -> list[str]:
    """Provenance expectations in a provider spec, checked fail-closed."""

    errors: list[str] = []
    family = _FAMILIES_BY_NAME.get(catalog_name)
    if family is None:
        if catalog_name != VAD_CATALOG_NAME:
            return errors
        expected = "vad_backend"
        if spec.provenance.backend_setting != expected:
            errors.append(
                f"{catalog_name} entry {spec.key!r} backend_setting "
                f"{spec.provenance.backend_setting!r} is not {expected!r}"
            )
        if expected not in spec.settings_fields:
            errors.append(f"{catalog_name} entry {spec.key!r} settings_fields omit {expected!r}")
        if spec.provenance.output_dimension is not None:
            errors.append(
                f"{catalog_name} entry {spec.key!r} unexpectedly declares "
                f"output_dimension {spec.provenance.output_dimension!r}"
            )
        if spec.provenance.frontend is not None:
            errors.append(
                f"{catalog_name} entry {spec.key!r} unexpectedly declares "
                f"frontend {spec.provenance.frontend!r}"
            )
        return errors
    expected_setting = family.settings_field
    if spec.provenance.backend_setting != expected_setting:
        errors.append(
            f"{catalog_name} entry {spec.key!r} backend_setting "
            f"{spec.provenance.backend_setting!r} is not {expected_setting!r}"
        )
    if expected_setting not in spec.settings_fields:
        errors.append(
            f"{catalog_name} entry {spec.key!r} settings_fields omit {expected_setting!r}"
        )
    embedder_kind = family.embedder_kind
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
    if family.embedder_kind == "voice":
        frontend = spec.provenance.frontend
        if frontend is not None and frontend not in _VOICE_FRONTENDS:
            errors.append(
                f"{family.catalog_name} entry {spec.key!r} has unknown frontend {frontend!r}"
            )
        expected_frontend = VOICE_EMBEDDER_FRONTENDS.get(spec.key)
        if expected_frontend is not None and frontend != expected_frontend:
            errors.append(
                f"{family.catalog_name} entry {spec.key!r} frontend {frontend!r} "
                f"is not {expected_frontend!r}"
            )
        # Lock the implementation's own fail-closed expectations to the spec
        # so a spec edit cannot silently disagree with model construction.
        try:
            kind = family.registry().try_get(spec.key)
        except Exception:  # noqa: BLE001 - validation reports, never raises
            kind = None
        if kind is not None:
            class_dimension = getattr(kind, "expected_dimension", None)
            if class_dimension is not None and class_dimension != spec.provenance.output_dimension:
                errors.append(
                    f"{family.catalog_name} entry {spec.key!r} implementation expects "
                    f"dimension {class_dimension}, catalog declares "
                    f"{spec.provenance.output_dimension!r}"
                )
            class_frontend = getattr(kind, "expected_frontend", None)
            if class_frontend is not None and class_frontend != frontend:
                errors.append(
                    f"{family.catalog_name} entry {spec.key!r} implementation expects "
                    f"frontend {class_frontend!r}, catalog declares {frontend!r}"
                )
    elif spec.provenance.frontend is not None:
        errors.append(
            f"{catalog_name} entry {spec.key!r} unexpectedly declares "
            f"frontend {spec.provenance.frontend!r}"
        )
    return errors


def _create_provider(family: ProviderFamily, key: str, *args: Any, **kwargs: Any) -> Any:
    """Construct one provider through its catalog spec (or live fallback)."""

    catalog = get_catalog(family.catalog_name)
    if catalog.try_get(key) is not None:
        return catalog.create(key, *args, **kwargs)
    # One-way snapshot semantics: a provider added to the live registry after
    # the catalog build is not in the snapshot; derive its spec on demand and
    # still construct through the same PluginCatalog seam (no direct factory).
    kind = family.registry().get(key)
    spec = _provider_plugin_spec(family, key, kind)
    return catalog.create_spec(spec, *args, **kwargs)


def create_face_detector(config: Settings | None = None) -> Any:
    """Construct the configured face detector through the catalog.

    ``config`` is the injection seam: request/task callers pass the
    effective settings they already resolved; request-less callers keep
    the process view.
    """

    cfg = _resolved_settings(config)
    family = _FAMILIES_BY_CAPABILITY["face_detection"]
    return _create_provider(family, cfg.face_backend, config=config)


def create_diarizer(config: Settings | None = None) -> Any:
    """Construct the configured diarizer through the catalog."""

    cfg = _resolved_settings(config)
    family = _FAMILIES_BY_CAPABILITY["diarization"]
    return _create_provider(family, cfg.diarizer_backend, config=config)


def create_asd_scorer(config: Settings | None = None) -> Any:
    """Construct the configured active-speaker scorer through the catalog."""

    cfg = _resolved_settings(config)
    family = _FAMILIES_BY_CAPABILITY["active_speaker_detection"]
    return _create_provider(family, cfg.asd_backend, config=config)


def create_voice_embedder(config: Settings | None = None) -> Any:
    """Construct the configured voice embedder through the catalog."""

    cfg = _resolved_settings(config)
    family = _FAMILIES_BY_CAPABILITY["voice_embedding"]
    return _create_provider(family, cfg.voice_backend, config=config)


def create_face_embedder(config: Settings | None = None) -> Any:
    """Construct the configured face embedder through the catalog."""

    cfg = _resolved_settings(config)
    key = cfg.face_embed_backend
    if not key:
        raise RuntimeError("face identity is not enabled")
    family = _FAMILIES_BY_CAPABILITY["face_embedding"]
    return _create_provider(family, key, config=config)


def build_transcriber(
    backend: str,
    transcriber_type: Any,
    artifacts: Any,
    *,
    device: str = "cpu",
) -> Any:
    """Construct one transcriber through the catalog (AsrArtifacts absorbed)."""

    family = _FAMILIES_BY_CAPABILITY["transcription"]
    catalog = get_catalog(family.catalog_name)
    if catalog.try_get(backend) is not None:
        return catalog.create(backend, artifacts, device=device)
    spec = _provider_plugin_spec(family, backend, transcriber_type)
    return catalog.create_spec(spec, artifacts, device=device)


def build_vad_catalog() -> PluginCatalog:
    """Build (first-use idempotent) the VAD backend spec catalog."""

    global _vad_catalog
    if _vad_catalog is not None:
        return _vad_catalog
    from app.media.vad import VAD_BACKENDS

    catalog = PluginCatalog(VAD_CATALOG_NAME)
    for key, kind in VAD_BACKENDS.items():
        catalog.add(_vad_plugin_spec(key, kind))
    _vad_catalog = catalog
    return catalog


def vad_catalog() -> PluginCatalog:
    """The composed VAD backend catalog."""

    return build_vad_catalog()


def create_vad_backend(name: str | None = None, config: Settings | None = None) -> Any:
    """Construct the configured (or named) VAD backend through its catalog."""

    cfg = _resolved_settings(config)
    backend_name = name if name is not None else cfg.vad_backend
    catalog = build_vad_catalog()
    if catalog.try_get(backend_name) is not None:
        return catalog.create(backend_name, config=config)
    from app.media.vad import VAD_BACKENDS

    kind = VAD_BACKENDS.get(backend_name)
    spec = _vad_plugin_spec(backend_name, kind)
    return catalog.create_spec(spec, config=config)


def build_catalogs() -> dict[str, PluginCatalog]:
    """Import the registries' modules and derive one spec per live entry."""

    global _built
    if _built:
        return dict(_catalogs)

    import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)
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
    for family in PROVIDER_FAMILIES:
        catalog = built[family.catalog_name]
        frontends = _frontends(family)
        dimension = _provider_dimension(family, voice_dim, face_dim)
        for key, kind in family.registry().items():
            catalog.add(
                _provider_plugin_spec(
                    family,
                    key,
                    kind,
                    output_dimension=dimension,
                    frontend=frontends.get(key),
                )
            )

    _catalogs.update(built)
    _built = True
    return dict(_catalogs)


def catalogs() -> dict[str, PluginCatalog]:
    """The composed catalogs, building them on first use."""

    return build_catalogs()


def reset_catalogs() -> None:
    """Discard the composed snapshot so the next access rebuilds it.

    Explicit test/rebuild seam only: production keeps the first-build-wins
    semantics and never calls this. The live registries are untouched; only
    the derived catalog snapshot (and its frozen state) is dropped.
    """

    global _built, _vad_catalog
    _catalogs.clear()
    _vad_catalog = None
    _built = False


def get_catalog(name: str) -> PluginCatalog:
    """One composed catalog by name (builds on first use)."""

    if name == VAD_CATALOG_NAME:
        return build_vad_catalog()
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
    build_vad_catalog().freeze()
    return built


def validate_catalogs() -> list[str]:
    """Cross-check composed specs against the live registries/tables.

    Returns human-readable mismatches (empty means the catalogs faithfully
    derive from today's registries). This only reads; it never registers.
    """

    import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)
    from app.queue.registry import TASK_REGISTRY
    from app.services.jobs_validation import (
        _DEVICE_KINDS,
        _UNCONDITIONAL_DEVICE_KINDS,
        ANALYSIS_STAGES,
        RERUN_SUCCEEDED_KINDS,
    )

    built = build_catalogs()
    errors: list[str] = _provider_family_errors(PROVIDER_FAMILIES)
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

    for family in PROVIDER_FAMILIES:
        name = family.catalog_name
        registry = family.registry()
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

    from app.media.vad import VAD_BACKENDS

    vad = build_vad_catalog()
    for key, spec in vad.items():
        factory = VAD_BACKENDS.try_get(key)
        if factory is None:
            errors.append(f"{VAD_CATALOG_NAME} entry {key!r} in plugin catalog but not registry")
        elif provider_factory_class(spec.factory) is not factory:
            errors.append(f"{VAD_CATALOG_NAME} entry {key!r} catalog factory differs from registry")
        errors.extend(provider_provenance_errors(VAD_CATALOG_NAME, spec))
    return errors
