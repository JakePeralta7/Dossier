"""Plugin catalog unit tests and metadata-defaults-vs-live-tables tests."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from app.composition import (
    PROVIDER_BACKEND_SETTINGS,
    VOICE_EMBEDDER_FRONTENDS,
    build_catalogs,
    freeze_catalogs,
    get_catalog,
    provider_factory_class,
    provider_provenance_errors,
    validate_catalogs,
)
from app.core.plugin_registry import (
    PluginCatalog,
    PluginSpec,
    Provenance,
    RegistryError,
    ResourcePolicy,
)
from app.core.registry import DuplicateRegistration, UnknownRegistration
from app.queue.registry import TASK_REGISTRY
from app.services.jobs_validation import (
    _DEVICE_KINDS,
    _UNCONDITIONAL_DEVICE_KINDS,
    ANALYSIS_STAGES,
    RERUN_SUCCEEDED_KINDS,
)
from tests.settings_support import apply_settings


def _spec(key: str = "demo", **overrides: object) -> PluginSpec:
    kwargs: dict[str, object] = {"key": key, "category": "stage", "factory": lambda: "built"}
    kwargs.update(overrides)
    return PluginSpec(**kwargs)  # type: ignore[arg-type]


def test_duplicate_key_fails() -> None:
    catalog = PluginCatalog("test")
    catalog.add(_spec())
    with pytest.raises(DuplicateRegistration):
        catalog.add(_spec())
    with pytest.raises(DuplicateRegistration):
        catalog.add("demo", _spec())


def test_add_key_form_requires_matching_spec_key() -> None:
    catalog = PluginCatalog("test")
    with pytest.raises(RegistryError):
        catalog.add("other", _spec("demo"))


def test_get_try_get_and_keys() -> None:
    catalog = PluginCatalog("test")
    spec = catalog.add(_spec())
    assert catalog.get("demo") is spec
    assert catalog.try_get("demo") is spec
    assert catalog.try_get("missing") is None
    assert catalog.keys() == ("demo",)
    assert "demo" in catalog
    with pytest.raises(UnknownRegistration):
        catalog.get("missing")


def test_freeze_blocks_add_and_thawed_restores() -> None:
    catalog = PluginCatalog("test")
    catalog.freeze()
    assert catalog.frozen
    with pytest.raises(RegistryError):
        catalog.add(_spec())
    with catalog.thawed():
        catalog.add(_spec())
    assert catalog.frozen
    with pytest.raises(RegistryError):
        catalog.add(_spec("late"))


def test_thawed_preserves_unfrozen_state() -> None:
    catalog = PluginCatalog("test")
    with catalog.thawed():
        catalog.add(_spec())
    assert not catalog.frozen


def test_spec_is_frozen_and_sequences_become_tuples() -> None:
    spec = _spec(capabilities=["a", "b"], settings_fields=["queue_name"])
    assert spec.capabilities == ("a", "b")
    assert spec.settings_fields == ("queue_name",)
    with pytest.raises(FrozenInstanceError):
        spec.key = "other"  # type: ignore[misc]


class _Config(BaseModel):
    name: str
    count: int = 1


def test_create_validates_config_mapping_and_kwargs() -> None:
    seen: list[object] = []

    def factory(config: _Config) -> _Config:
        seen.append(config)
        return config

    catalog = PluginCatalog("test")
    catalog.add(_spec(factory=factory, config_model=_Config))
    built = catalog.create("demo", config={"name": "a", "count": 2})
    assert isinstance(built, _Config)
    assert built.name == "a" and built.count == 2
    built2 = catalog.create("demo", name="b")
    assert built2.name == "b" and built2.count == 1
    built3 = catalog.create("demo", _Config(name="c"))
    assert built3.name == "c"
    built4 = catalog.create("demo", config=_Config(name="d", count=4))
    assert built4.name == "d" and built4.count == 4
    assert len(seen) == 4


def test_create_rejects_invalid_config_before_factory() -> None:
    called: list[bool] = []

    def factory(config: _Config) -> _Config:
        called.append(True)
        return config

    catalog = PluginCatalog("test")
    catalog.add(_spec(factory=factory, config_model=_Config))
    with pytest.raises(ValidationError):
        catalog.create("demo", config={"count": "not-an-int"})
    with pytest.raises(ValidationError):
        catalog.create("demo", count=3)
    assert called == []


def test_create_without_config_model_forwards_arguments() -> None:
    catalog = PluginCatalog("test")
    catalog.add(_spec(factory=lambda value, *, scale=1: value * scale))
    assert catalog.create("demo", 3, scale=2) == 6


def test_create_without_factory_fails() -> None:
    catalog = PluginCatalog("test")
    catalog.add(PluginSpec(key="bare", category="stage"))
    with pytest.raises(RegistryError):
        catalog.create("bare")


def test_task_catalog_defaults_match_live_tables() -> None:
    import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)

    catalogs = build_catalogs()
    tasks = catalogs["tasks"]
    assert set(tasks.keys()) == {kind for kind, _spec in TASK_REGISTRY.items()}
    best_effort_catalog = {k for k, spec in tasks.items() if spec.failure == "best_effort_in_chain"}
    assert best_effort_catalog == {k for k, best, _end in ANALYSIS_STAGES if best}
    stage_catalog = {k for k, spec in tasks.items() if "analysis_stage" in spec.capabilities}
    assert stage_catalog == {k for k, _best, _end in ANALYSIS_STAGES}
    rerun_catalog = {k for k, spec in tasks.items() if "rerun_succeeded" in spec.capabilities}
    assert rerun_catalog == set(RERUN_SUCCEEDED_KINDS) & set(tasks.keys())
    assert set(RERUN_SUCCEEDED_KINDS) <= set(tasks.keys())

    for kind, task_spec in TASK_REGISTRY.items():
        spec = tasks.get(kind)
        # Persisted kind strings are never renamed; version is semantics-only.
        assert spec.key == kind
        assert spec.version == "1"
        assert spec.factory is task_spec.func
        assert spec.resources.queue == task_spec.queue
        assert spec.resources.timeout_s == task_spec.timeout_s
        assert spec.resources.keep_result_s == task_spec.keep_result_s
        assert spec.retry.max_tries == task_spec.max_tries
        assert spec.retry.max_tries == 1
        assert spec.retry.redrive == "operator"
        assert spec.cancellation == "db_cas_best_effort_abort"
        assert spec.resources.device_setting == _DEVICE_KINDS.get(kind)
        assert (spec.resources.device_policy == "unconditional") == (
            kind in _UNCONDITIONAL_DEVICE_KINDS
        )
        assert spec.idempotency == (
            "rerun_succeeded" if kind in RERUN_SUCCEEDED_KINDS else "succeeded_is_final"
        )
        assert (kind in _DEVICE_KINDS) == ("device_routed" in spec.capabilities)
        if kind in _DEVICE_KINDS:
            assert _DEVICE_KINDS[kind] in spec.settings_fields


def test_provider_catalogs_match_live_registries() -> None:
    from app.asr.base import TRANSCRIBERS
    from app.checks import expected_embedding_dimension
    from app.config import Settings
    from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
    from app.embed.registry import FACE_EMBEDDERS, VOICE_EMBEDDERS
    from app.media.vad import VAD_BACKENDS

    catalogs = build_catalogs()
    expected: dict[str, tuple[object, str, int | None]] = {
        "face-detectors": (FACE_DETECTORS, "face_backend", None),
        "diarizers": (DIARIZERS, "diarizer_backend", None),
        "asd-backends": (ASD_BACKENDS, "asd_backend", None),
        "voice-embedders": (
            VOICE_EMBEDDERS,
            "voice_backend",
            expected_embedding_dimension("voice"),
        ),
        "face-embedders": (
            FACE_EMBEDDERS,
            "face_embed_backend",
            expected_embedding_dimension("face"),
        ),
        "transcribers": (TRANSCRIBERS, "asr_backend", None),
        "vad-backends": (VAD_BACKENDS, "vad_backend", None),
    }
    defaults = Settings(_env_file=None)
    for name, (registry, setting_field, dimension) in expected.items():
        assert setting_field in Settings.model_fields
        catalog = catalogs[name]
        # Catalog is a snapshot: every catalog entry must be backed by the
        # live registry with the identical factory (entries thaw-added by
        # later tests are absent from the snapshot, never the reverse).
        assert set(catalog.keys()) <= {
            key
            for key, _factory in registry.items()  # type: ignore[attr-defined]
        }
        for key, spec in catalog.items():
            # The catalog factory is a composition-root closure absorbing the
            # family's heterogeneous constructor, wrapping the live class.
            assert spec.factory is not registry.get(key)  # type: ignore[attr-defined]
            assert provider_factory_class(spec.factory) is registry.get(key)  # type: ignore[attr-defined]
        configured = getattr(defaults, setting_field)
        if configured is not None:
            assert configured in catalog
            assert spec.provenance.backend_setting == setting_field
            assert spec.settings_fields == (setting_field,)
            assert spec.provenance.output_dimension == dimension
            assert spec.cancellation == "db_cas_best_effort_abort"
    # "sherpa" collides across registries but not across catalogs.
    assert catalogs["diarizers"].get("sherpa").factory is not (
        catalogs["transcribers"].get("sherpa").factory
    )


def test_build_is_idempotent_and_validates_clean() -> None:
    first = build_catalogs()
    second = build_catalogs()
    assert first["tasks"] is second["tasks"]
    assert len(first["tasks"]) == len(TASK_REGISTRY)
    assert validate_catalogs() == []
    assert get_catalog("tasks") is first["tasks"]


def test_freeze_catalogs_freezes_every_catalog() -> None:
    frozen = freeze_catalogs()
    assert frozen
    assert all(catalog.frozen for catalog in frozen.values())
    with pytest.raises(RegistryError):
        frozen["tasks"].add(_spec("late-kind"))


def _legacy_queue_oracle(kind: str, settings: object) -> str:
    """Independent oracle: pre-catalog queue_for semantics from the tables."""

    from app.asr.base import cuda_requested

    spec = TASK_REGISTRY.try_get(kind)
    if spec is None:
        return str(settings.queue_name)  # type: ignore[attr-defined]
    if kind == "transcribe":
        if str(settings.asr_backend) == "faster-whisper" and cuda_requested(  # type: ignore[attr-defined]
            str(settings.asr_device)  # type: ignore[attr-defined]
        ):
            return "gpu:0"
        return "cpu"
    if kind in _UNCONDITIONAL_DEVICE_KINDS:
        field = _DEVICE_KINDS[kind]
        device = str(getattr(settings, field, "cpu")).strip().lower()
        return "gpu:0" if device != "cpu" else "cpu"
    if not settings.route_by_device:  # type: ignore[attr-defined]
        return spec.queue
    device_field = _DEVICE_KINDS.get(kind)
    if device_field is not None:
        device = str(getattr(settings, device_field, "cpu")).strip().lower()
        return "gpu:0" if device != "cpu" else "cpu"
    if spec.queue.startswith("gpu"):
        return "cpu"
    return spec.queue


def test_queue_for_matches_legacy_oracle_across_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_catalogs()
    from app.config import Settings
    from app.services import jobs as jobs_module
    from app.services.jobs import JobService

    combos: list[dict[str, object]] = [
        {},
        {"route_by_device": True},
        {"route_by_device": True, "asd_device": "0", "asr_device": "cuda"},
        {"route_by_device": False, "asd_device": "0", "asr_device": "cuda:0"},
        {"asr_backend": "sherpa", "asr_device": "cuda"},
        {"route_by_device": True, "queue_names": "cpu,train,edit", "asd_device": "cuda"},
    ]
    kinds = [kind for kind, _spec in TASK_REGISTRY.items()] + ["no_such_kind"]
    for overrides in combos:
        candidate = Settings(_env_file=None, **overrides)
        monkeypatch.setattr(jobs_module, "settings", candidate)
        for kind in kinds:
            assert JobService.queue_for(kind) == _legacy_queue_oracle(kind, candidate), (
                kind,
                overrides,
            )


def test_queue_for_catalog_spec_is_primary_with_missing_or_malformed_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_catalogs()
    from app.config import Settings
    from app.services import jobs as jobs_module
    from app.services.jobs import JobService

    monkeypatch.setattr(jobs_module, "settings", Settings(_env_file=None))
    assert JobService.queue_for("detect_faces") == "cpu"

    def disagreeing(kind: str) -> PluginSpec:
        spec = build_catalogs()["tasks"].get(kind)
        return PluginSpec(
            key=spec.key,
            category=spec.category,
            factory=spec.factory,
            resources=ResourcePolicy(queue="gpu:0"),
        )

    monkeypatch.setattr("app.composition.get_task_spec", disagreeing)
    # Spec-primary: a present catalog spec's queue decides the generic
    # tail even when it disagrees with TaskSpec.queue (real specs are
    # derived equal, so production routing is unchanged).
    assert JobService.queue_for("detect_faces") == "gpu:0"

    # Missing spec: fall back to the live TaskSpec queue.
    monkeypatch.setattr("app.composition.get_task_spec", lambda kind: None)
    assert JobService.queue_for("detect_faces") == "cpu"

    def boom(kind: str) -> PluginSpec:
        raise RuntimeError("catalog down")

    monkeypatch.setattr("app.composition.get_task_spec", boom)
    assert JobService.queue_for("detect_faces") == "cpu"

    def malformed_resources(kind: str) -> PluginSpec:
        spec = build_catalogs()["tasks"].get(kind)
        return PluginSpec(
            key=spec.key,
            category=spec.category,
            factory=spec.factory,
            resources=None,  # type: ignore[arg-type]
        )

    monkeypatch.setattr("app.composition.get_task_spec", malformed_resources)
    # Malformed spec (resources=None) must fall back, never raise where
    # the pre-existing logic returned a queue.
    assert JobService.queue_for("detect_faces") == "cpu"

    def malformed_queue(kind: str) -> PluginSpec:
        spec = build_catalogs()["tasks"].get(kind)
        return PluginSpec(
            key=spec.key,
            category=spec.category,
            factory=spec.factory,
            resources=ResourcePolicy(queue=None),
        )

    monkeypatch.setattr("app.composition.get_task_spec", malformed_queue)
    assert JobService.queue_for("detect_faces") == "cpu"


def test_post_build_thaw_added_task_and_backend_do_not_false_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One-way snapshot semantics: entries added to the live registries
    after the first catalog build are absent from the snapshot without
    being validation errors, while construction/routing via the live
    registries still works."""
    build_catalogs()
    from app.checks import validate_backends
    from app.config import Settings
    from app.detect.registry import FACE_DETECTORS
    from app.queue.registry import TaskSpec
    from app.services import jobs as jobs_module
    from app.services.jobs import JobService

    task_key = "host_validation_probe"
    backend_key = "host-validation-fake-face"

    async def probe() -> None:
        pass

    class FakeFaceDetector:
        pass

    monkeypatch.setattr(jobs_module, "settings", Settings(_env_file=None))
    try:
        with TASK_REGISTRY.thawed():
            TASK_REGISTRY.add(task_key, TaskSpec(func=probe, queue="edit"))
        with FACE_DETECTORS.thawed():
            FACE_DETECTORS.add(backend_key, FakeFaceDetector)

        # Both absent from the first-build-wins catalog snapshot.
        assert build_catalogs()["tasks"].try_get(task_key) is None
        assert build_catalogs()["face-detectors"].try_get(backend_key) is None

        # Neither validation surface false-fails on the snapshot gap.
        assert validate_catalogs() == []
        apply_settings(monkeypatch, face_backend=backend_key)
        assert validate_backends() == []

        # The live registries still construct and route.
        assert TASK_REGISTRY.get(task_key).func is probe
        assert JobService.queue_for(task_key) == "edit"
        assert FACE_DETECTORS.get(backend_key) is FakeFaceDetector
        assert isinstance(FACE_DETECTORS.get(backend_key)(), FakeFaceDetector)
    finally:
        # thawed() only restores the frozen flag; remove the probe entries
        # so later tests see the real registries.
        TASK_REGISTRY._items.pop(task_key, None)  # noqa: SLF001 - test cleanup
        FACE_DETECTORS._items.pop(backend_key, None)  # noqa: SLF001 - test cleanup


def test_provider_catalog_frontends_and_dimensions_match_contract() -> None:
    from app.checks import expected_embedding_dimension

    catalogs = build_catalogs()
    voice = catalogs["voice-embedders"]
    for key, spec in voice.items():
        assert spec.provenance.output_dimension == expected_embedding_dimension("voice")
        assert spec.provenance.frontend == VOICE_EMBEDDER_FRONTENDS.get(key)
    assert voice.get("eres2net").provenance.frontend == "sherpa-onnx"
    assert voice.get("eres2net-onnx").provenance.frontend == "kaldi-fbank"
    assert voice.get("ecapa-onnx").provenance.frontend == "speechbrain-fbank"
    face = catalogs["face-embedders"]
    for _key, spec in face.items():
        assert spec.provenance.output_dimension == expected_embedding_dimension("face")
        assert spec.provenance.frontend is None
    # Every provider catalog's Settings field is single-sourced.
    for name, field in PROVIDER_BACKEND_SETTINGS.items():
        assert name in catalogs
        assert field in {
            "face_backend",
            "diarizer_backend",
            "asd_backend",
            "voice_backend",
            "face_embed_backend",
            "asr_backend",
            "vad_backend",
        }


def test_exporter_specs_declare_purpose_and_requires_cleared_only_for_labels_roster_export_bundle() -> (
    None
):
    tasks = build_catalogs()["tasks"]
    labels = tasks.get("export_labels")
    roster_export_bundle = tasks.get("export_roster_bundle")
    assert labels.category == "exporter"
    assert labels.purpose == "labels"
    assert labels.requires_cleared is True
    assert roster_export_bundle.category == "exporter"
    assert roster_export_bundle.purpose == "roster_export"
    assert roster_export_bundle.requires_cleared is True
    for kind, spec in tasks.items():
        if kind in {"export_labels", "export_roster_bundle"}:
            continue
        assert spec.purpose is None, kind
        assert spec.requires_cleared is False, kind


def test_provider_provenance_errors_fail_closed_on_dimension_and_frontend() -> None:
    from dataclasses import replace

    catalogs = build_catalogs()
    ecapa = catalogs["voice-embedders"].get("ecapa-onnx")
    assert provider_provenance_errors("voice-embedders", ecapa) == []
    # 192 vs 512: a voice spec claiming the face Vector width is rejected.
    wrong_dim = replace(ecapa, provenance=replace(ecapa.provenance, output_dimension=512))
    errors = provider_provenance_errors("voice-embedders", wrong_dim)
    assert any("512" in error and "192" in error for error in errors), errors
    # kaldi vs speechbrain: the ECAPA spec must keep its speechbrain front end.
    wrong_frontend = replace(ecapa, provenance=replace(ecapa.provenance, frontend="kaldi-fbank"))
    errors = provider_provenance_errors("voice-embedders", wrong_frontend)
    assert any("kaldi-fbank" in error and "speechbrain-fbank" in error for error in errors), errors
    # A face spec claiming 192 is rejected the same way.
    sface = catalogs["face-embedders"].get("sface")
    assert provider_provenance_errors("face-embedders", sface) == []
    wrong_face_dim = replace(sface, provenance=replace(sface.provenance, output_dimension=192))
    errors = provider_provenance_errors("face-embedders", wrong_face_dim)
    assert any("192" in error and "512" in error for error in errors), errors
    # Backend-setting drift is rejected too.
    wrong_setting = replace(
        sface, provenance=replace(sface.provenance, backend_setting="voice_backend")
    )
    errors = provider_provenance_errors("face-embedders", wrong_setting)
    assert any("backend_setting" in error for error in errors), errors


def test_constructed_voice_embedder_provenance_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import app.composition as composition

    built = build_catalogs()

    class ProbeEmbedder:
        def __init__(
            self,
            model_path: object,
            *,
            dimension: int = 192,
            frontend: str | None = "kaldi-fbank",
        ) -> None:
            self.model_path = model_path
            self.dimension = dimension
            if frontend is not None:
                self.frontend = frontend

    class SpeechbrainProbe(ProbeEmbedder):
        def __init__(self, model_path: object) -> None:
            super().__init__(model_path, dimension=192, frontend="speechbrain-fbank")

    class FaceSizedProbe(ProbeEmbedder):
        def __init__(self, model_path: object) -> None:
            super().__init__(model_path, dimension=512, frontend="kaldi-fbank")

    def make_catalog(kind: type[ProbeEmbedder]) -> PluginCatalog:
        catalog = PluginCatalog("voice-embedders")
        catalog.add(
            PluginSpec(
                key="probe-voice",
                category="provider",
                factory=composition._voice_embedder_factory(kind, "probe-voice"),  # noqa: SLF001
                settings_fields=("voice_backend",),
                provenance=Provenance(
                    backend_setting="voice_backend",
                    output_dimension=192,
                    frontend="kaldi-fbank",
                ),
            )
        )
        return catalog

    apply_settings(monkeypatch, voice_backend="probe-voice", voice_model_path=tmp_path)
    monkeypatch.setattr(composition, "_built", True)
    monkeypatch.setattr(
        composition,
        "_catalogs",
        {"tasks": built["tasks"], "voice-embedders": make_catalog(ProbeEmbedder)},
    )
    assert isinstance(composition.create_voice_embedder(), ProbeEmbedder)
    # Injected settings are used instead of the singleton: the factory is a
    # composition seam for request/task callers that already resolved them.
    from app.config import Settings

    injected_path = tmp_path / "injected.onnx"
    injected = Settings(voice_backend="probe-voice", voice_model_path=injected_path)
    embedder = composition.create_voice_embedder(config=injected)
    assert isinstance(embedder, ProbeEmbedder)
    assert embedder.model_path == injected_path
    # 192 vs 512 fail closed at construction.
    monkeypatch.setattr(composition, "_catalogs", {"voice-embedders": make_catalog(FaceSizedProbe)})
    with pytest.raises(RuntimeError, match="dimension 512.*192"):
        composition.create_voice_embedder()
    # kaldi vs speechbrain fail closed at construction.
    monkeypatch.setattr(
        composition, "_catalogs", {"voice-embedders": make_catalog(SpeechbrainProbe)}
    )
    with pytest.raises(RuntimeError, match="speechbrain-fbank.*kaldi-fbank"):
        composition.create_voice_embedder()


def test_validate_backends_reads_catalog_provenance_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    import app.composition as composition
    from app.checks import validate_backends

    built = build_catalogs()
    real_voice = built["voice-embedders"]
    ecapa = real_voice.get("ecapa-onnx")
    bad_voice = PluginCatalog("voice-embedders")
    bad_voice.add(replace(ecapa, provenance=replace(ecapa.provenance, frontend="kaldi-fbank")))
    fake_built = dict(built)
    fake_built["voice-embedders"] = bad_voice
    monkeypatch.setattr(composition, "build_catalogs", lambda: fake_built)
    apply_settings(monkeypatch, voice_backend="ecapa-onnx")
    errors = validate_backends()
    assert any("voice backend:" in error and "frontend" in error for error in errors), errors
    assert any("speechbrain-fbank" in error for error in errors), errors
