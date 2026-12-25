"""Catalog unification tests: registry validation, VAD, tasks and metadata.

DB-free by design: these checks read registries, composition catalogs and
generated metadata only (the migrated_database fixture is overridden so the
suite's PostgreSQL migration is skipped, same pattern as
tests/test_provider_families.py). Fake backends/tasks are registered AFTER the
catalog build snapshot so every test exercises the create_spec fallback.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from app import composition
from app.api.catalog import build_catalog_metadata
from app.composition import (
    build_catalogs,
    catalog_keys,
    create_face_detector,
    create_task,
    create_vad_backend,
    freeze_catalogs,
    get_catalog,
    get_task_spec,
    settings_options_for,
)
from app.config import Settings, settings
from app.core.plugin_names import VAD_CATALOG_NAME
from app.core.plugin_registry import PluginCatalog, PluginSpec, RegistryError
from app.core.settings_registry import _derive_type
from app.media.vad import (
    DEFAULT_SAMPLE_RATE,
    VAD_BACKENDS,
    speech_intervals,
)
from app.queue.catalog import TASK_CATALOG
from app.queue.registry import TASK_REGISTRY, TaskSpec
from app.queue.settings import worker_functions, wrap_task
from tests.settings_support import apply_settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are registry/catalog/source reads; skip PG migration."""


def test_asr_backend_validates_against_transcriber_registry_and_extensibility() -> None:
    from app.asr.base import TRANSCRIBERS

    freeze_catalogs()
    with pytest.raises(ValidationError):
        Settings(_env_file=None, asr_backend="whisper-cpp")

    class ProbeTranscriber:
        name = "probe-asr"
        model = "probe"

    with TRANSCRIBERS.thawed():
        TRANSCRIBERS.add("probe-asr", ProbeTranscriber)
        try:
            assert Settings(_env_file=None, asr_backend="probe-asr").asr_backend == "probe-asr"
            assert "probe-asr" in (catalog_keys("transcribers") or ())
            assert "probe-asr" in (settings_options_for("asr_backend") or ())
            setting_type, options = _derive_type("asr_backend")
            assert setting_type == "enum"
            assert options is not None and "probe-asr" in options
        finally:
            TRANSCRIBERS._items.pop("probe-asr", None)  # noqa: SLF001 - test cleanup
            composition.reset_catalogs()


def test_vad_registry_validates_and_fallback_constructs_fake_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    seen_configs: list[object] = []

    class ProbeVad:
        name = "probe-vad"

        def __init__(self, *, config: Settings | None = None) -> None:
            seen_configs.append(config)

        def speech_intervals(
            self, samples: np.ndarray, *, sample_rate: int = DEFAULT_SAMPLE_RATE
        ) -> list[tuple[float, float]]:
            calls.append(sample_rate)
            return [(0.0, 1.0)]

    freeze_catalogs()
    with pytest.raises(ValidationError):
        Settings(_env_file=None, vad_backend="webrtc")

    original_create_spec = PluginCatalog.create_spec
    fallback_specs: list[str] = []

    def spy_create_spec(
        self: PluginCatalog, spec: PluginSpec, /, *args: object, **kwargs: object
    ) -> object:
        fallback_specs.append(spec.key)
        return original_create_spec(self, spec, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(PluginCatalog, "create_spec", spy_create_spec)

    with VAD_BACKENDS.thawed():
        VAD_BACKENDS.add("probe-vad", ProbeVad)
        try:
            assert get_catalog(VAD_CATALOG_NAME).try_get("probe-vad") is None
            configured = Settings(_env_file=None, vad_backend="probe-vad")
            assert configured.vad_backend == "probe-vad"
            assert "probe-vad" in (catalog_keys(VAD_CATALOG_NAME) or ())
            apply_settings(monkeypatch, vad_backend="probe-vad")
            backend = create_vad_backend(config=configured)
            assert isinstance(backend, ProbeVad)
            assert seen_configs == [configured]
            samples = np.zeros(100, dtype=np.float32)
            assert speech_intervals(samples) == [(0.0, 1.0)]
            assert calls == [DEFAULT_SAMPLE_RATE]
            assert "probe-vad" in fallback_specs
            from app.checks import validate_backends

            assert validate_backends() == []
        finally:
            VAD_BACKENDS._items.pop("probe-vad", None)  # noqa: SLF001 - test cleanup
            composition.reset_catalogs()


def test_vad_uses_injected_settings_instead_of_live_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.composition import create_vad_backend

    freeze_catalogs()
    captured: dict[str, object] = {}

    def fake_energy(
        samples: np.ndarray,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        fixed_db: float | None,
        margin_db: float,
    ) -> list[tuple[float, float]]:
        captured.update(
            sample_rate=sample_rate,
            fixed_db=fixed_db,
            margin_db=margin_db,
        )
        return [(0.1, 0.2)]

    monkeypatch.setattr("app.media.vad._energy_intervals", fake_energy)
    injected = Settings(
        _env_file=None,
        vad_backend="energy",
        vad_energy_fixed_db=-42.0,
        vad_energy_margin_db=3.5,
    )
    assert settings.vad_energy_fixed_db != -42.0
    assert settings.vad_energy_margin_db != 3.5

    backend = create_vad_backend(config=injected)
    assert backend.name == "energy"
    assert speech_intervals(np.zeros(100, dtype=np.float32), config=injected) == [(0.1, 0.2)]
    assert captured == {"sample_rate": DEFAULT_SAMPLE_RATE, "fixed_db": -42.0, "margin_db": 3.5}


def test_vad_catalog_is_part_of_normal_catalog_build_and_freeze() -> None:
    from app.composition import validate_catalogs

    frozen = freeze_catalogs()
    catalog = get_catalog(VAD_CATALOG_NAME)
    assert catalog is frozen[VAD_CATALOG_NAME]
    assert set(catalog.keys()) == {key for key, _kind in VAD_BACKENDS.items()}
    assert catalog.frozen is True
    assert validate_catalogs() == []
    with pytest.raises(RegistryError):
        catalog.add(PluginSpec(key="late-vad", category="analyser", factory=lambda: None))


def test_provider_fallback_constructs_fake_detector_after_catalog_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.detect.registry import FACE_DETECTORS

    freeze_catalogs()
    created: list[tuple[object, dict[str, object]]] = []

    class FakeFaceDetector:
        def __init__(self, model_path: object, **kwargs: object) -> None:
            created.append((model_path, kwargs))

    original_create_spec = PluginCatalog.create_spec
    fallback_specs: list[str] = []

    def spy_create_spec(
        self: PluginCatalog, spec: PluginSpec, /, *args: object, **kwargs: object
    ) -> object:
        fallback_specs.append(spec.key)
        return original_create_spec(self, spec, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(PluginCatalog, "create_spec", spy_create_spec)
    with FACE_DETECTORS.thawed():
        FACE_DETECTORS.add("probe-face", FakeFaceDetector)
        try:
            assert get_catalog("face-detectors").try_get("probe-face") is None
            apply_settings(monkeypatch, face_backend="probe-face")
            detector = create_face_detector()
            assert isinstance(detector, FakeFaceDetector)
            assert created and created[0][0] == settings.face_model_path
            assert "probe-face" in fallback_specs
            from app.checks import validate_backends

            assert validate_backends() == []
        finally:
            FACE_DETECTORS._items.pop("probe-face", None)  # noqa: SLF001 - test cleanup
            composition.reset_catalogs()


async def test_task_fallback_invokes_fake_task_through_catalog_create_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "catalog_unification_fake_task"
    calls: list[tuple[dict[str, object], str]] = []

    async def fake_task(ctx: dict[str, object], value: str) -> dict[str, str]:
        calls.append((ctx, value))
        return {"echo": value}

    async def no_refresh(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.queue.settings.refresh_runtime_settings_async", no_refresh)
    freeze_catalogs()
    original_create_spec = PluginCatalog.create_spec
    fallback_specs: list[str] = []

    def spy_create_spec(
        self: PluginCatalog, spec: PluginSpec, /, *args: object, **kwargs: object
    ) -> object:
        fallback_specs.append(spec.key)
        return original_create_spec(self, spec, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(PluginCatalog, "create_spec", spy_create_spec)

    with TASK_REGISTRY.thawed():
        TASK_REGISTRY.add(key, TaskSpec(func=fake_task, queue="edit", timeout_s=10, max_tries=1))
        try:
            assert get_task_spec(key) is None
            view = TASK_CATALOG.try_get(key)
            assert view is not None and view.func is fake_task and view.queue == "edit"
            assert await create_task(key, {"tag": 1}, "hello") == {"echo": "hello"}
            wrapper = wrap_task(key, TASK_REGISTRY.get(key))
            assert await wrapper({}, "again") == {"echo": "again"}
            assert calls == [({"tag": 1}, "hello"), ({}, "again")]
            assert fallback_specs.count(key) >= 2
        finally:
            TASK_REGISTRY._items.pop(key, None)  # noqa: SLF001 - test cleanup
            composition.reset_catalogs()


async def test_registered_task_and_worker_wiring_use_composed_catalog_create(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "catalog_unification_composed_task"
    calls: list[str] = []

    async def composed_task(ctx: dict[str, object], value: str) -> dict[str, str]:
        calls.append(value)
        return {"value": value}

    async def no_refresh(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.queue.settings.refresh_runtime_settings_async", no_refresh)
    original_create = PluginCatalog.create
    created: list[str] = []

    def spy_create(self: PluginCatalog, kind: str, /, *args: object, **kwargs: object) -> object:
        created.append(kind)
        return original_create(self, kind, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(PluginCatalog, "create", spy_create)
    with TASK_REGISTRY.thawed():
        TASK_REGISTRY.add(key, TaskSpec(func=composed_task, queue="cpu", timeout_s=30, max_tries=1))
        try:
            composition.reset_catalogs()
            freeze_catalogs()
            spec = get_task_spec(key)
            assert spec is not None
            wrapper = wrap_task(key, spec)
            assert await wrapper({}, "wired") == {"value": "wired"}
            assert created == [key]
            names = {function.name for function in worker_functions()}
            assert key in names
            assert calls == ["wired"]
        finally:
            TASK_REGISTRY._items.pop(key, None)  # noqa: SLF001 - test cleanup
            composition.reset_catalogs()


def test_catalog_api_metadata_projects_plugin_specs_without_secrets() -> None:
    metadata = build_catalog_metadata()
    tasks = build_catalogs()["tasks"]
    assert {task.key for task in metadata.tasks} == set(tasks.keys())
    by_name = {provider.catalog: provider for provider in metadata.providers}
    assert {
        "face-detectors",
        "diarizers",
        "asd-backends",
        "voice-embedders",
        "face-embedders",
        "transcribers",
        "vad-backends",
    } <= set(by_name)
    assert by_name["transcribers"].settings_field == "asr_backend"
    assert by_name["vad-backends"].label == "vad"
    assert by_name["vad-backends"].settings_field == "vad_backend"
    assert not hasattr(metadata, "storage_backends")
    dumped = str(metadata.model_dump())
    assert "password" not in dumped.lower()
    assert "secret" not in dumped.lower()


def test_generated_job_kinds_match_task_catalog() -> None:
    tool_path = ROOT / "tools" / "export_job_kinds.py"
    spec = importlib.util.spec_from_file_location("export_job_kinds", tool_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rendered = module.render_job_kinds()
    assert module.OUTPUT.read_text(encoding="utf-8") == rendered
    expected_ids = sorted(build_catalogs()["tasks"].keys())
    for kind in expected_ids:
        assert f'  "{kind}",' in rendered


def test_plugin_catalog_create_spec_uses_the_same_config_validation() -> None:
    class Config(BaseModel):
        name: str

    catalog = PluginCatalog("ephemeral-test")
    spec = PluginSpec(
        key="ephemeral",
        category="stage",
        factory=lambda cfg: cfg,
        config_model=Config,
    )
    built = catalog.create_spec(spec, config={"name": "ok"})
    assert isinstance(built, Config) and built.name == "ok"
    with pytest.raises(ValidationError):
        catalog.create_spec(spec, config={"name": None})
    assert "ephemeral" not in catalog


def test_config_settings_options_are_registry_derived_after_cleanup() -> None:
    assert settings_options_for("vad_backend") == ("silero", "energy")
    assert settings_options_for("asr_backend") == ("faster-whisper", "sherpa")
    assert settings.vad_backend in ("silero", "energy")
    assert settings.asr_backend in ("faster-whisper", "sherpa")
    assert build_catalogs()["tasks"].keys() == build_catalogs()["tasks"].keys()
