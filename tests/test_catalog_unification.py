"""Catalog unification tests: registry validation, VAD, storage specs, metadata.

DB-free by design: these checks read registries, composition catalogs and
generated metadata only (the migrated_database fixture is overridden so the
suite's PostgreSQL migration is skipped, same pattern as
tests/test_provider_families.py).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from app import composition
from app.api.catalog import build_catalog_metadata
from app.composition import build_catalogs, catalog_keys, create_vad_backend, settings_options_for
from app.config import Settings, settings
from app.core.plugin_registry import PluginCatalog, PluginSpec, RegistryError
from app.core.registry import DuplicateRegistration, UnknownRegistration
from app.core.settings_registry import _derive_type
from app.media.vad import (
    DEFAULT_SAMPLE_RATE,
    VAD_BACKENDS,
    speech_intervals,
)
from app.storage import (
    STORAGE_BACKENDS,
    StorageBackendSpec,
    build_object_store,
)
from tests.settings_support import apply_settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are registry/catalog/source reads; skip PG migration."""


def test_asr_backend_validates_against_transcriber_registry_and_extensibility() -> None:
    from app.asr.base import TRANSCRIBERS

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


def test_vad_registry_validates_and_constructs_fake_backend_without_core_edits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    class ProbeVad:
        name = "probe-vad"

        def speech_intervals(
            self, samples: np.ndarray, *, sample_rate: int = DEFAULT_SAMPLE_RATE
        ) -> list[tuple[float, float]]:
            calls.append(sample_rate)
            return [(0.0, 1.0)]

    with pytest.raises(ValidationError):
        Settings(_env_file=None, vad_backend="webrtc")

    with VAD_BACKENDS.thawed():
        VAD_BACKENDS.add("probe-vad", ProbeVad)
        try:
            assert Settings(_env_file=None, vad_backend="probe-vad").vad_backend == "probe-vad"
            assert "probe-vad" in (catalog_keys("vad-backends") or ())
            apply_settings(monkeypatch, vad_backend="probe-vad")
            assert isinstance(create_vad_backend(), ProbeVad)
            samples = np.zeros(100, dtype=np.float32)
            assert speech_intervals(samples) == [(0.0, 1.0)]
            assert calls == [DEFAULT_SAMPLE_RATE]
            from app.checks import validate_backends

            assert validate_backends() == []
        finally:
            VAD_BACKENDS._items.pop("probe-vad", None)  # noqa: SLF001 - test cleanup
            composition.reset_catalogs()


def test_vad_catalog_metadata_matches_registry_and_freeze() -> None:
    from app.composition import freeze_catalogs, get_catalog, reset_catalogs, validate_catalogs

    catalog = get_catalog("vad-backends")
    assert set(catalog.keys()) == {key for key, _kind in VAD_BACKENDS.items()}
    assert validate_catalogs() == []
    frozen = freeze_catalogs()
    assert catalog.frozen is True
    assert frozen["tasks"].frozen is True
    with pytest.raises(RegistryError):
        catalog.add(PluginSpec(key="late-vad", category="analyser", factory=lambda: None))
    # reset_catalogs drops the dedicated VAD snapshot as well.
    reset_catalogs()
    assert get_catalog("vad-backends") is not catalog


def test_storage_backend_named_spec_is_extensible_and_fail_closed() -> None:
    sentinel = object()

    spec = StorageBackendSpec(
        name="fake",
        label="Fake object store",
        description="test-only backend selection",
        builder=lambda _config: sentinel,  # type: ignore[arg-type,return-value]
    )

    with STORAGE_BACKENDS.thawed():
        STORAGE_BACKENDS.add("fake", spec)
        try:
            assert build_object_store("fake", Settings(_env_file=None)) is sentinel
            with pytest.raises(DuplicateRegistration):
                STORAGE_BACKENDS.add("fake", spec)
        finally:
            STORAGE_BACKENDS._items.pop("fake", None)  # noqa: SLF001 - test cleanup
    with pytest.raises(UnknownRegistration):
        build_object_store("missing", Settings(_env_file=None))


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
    assert by_name["vad-backends"].settings_field == "vad_backend"
    assert [backend.name for backend in metadata.storage_backends] == ["s3"]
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
    # Baseline options stay the registry order even without a fake added.
    assert settings_options_for("vad_backend") == ("silero", "energy")
    assert settings_options_for("asr_backend") == ("faster-whisper", "sherpa")
    assert settings.vad_backend in ("silero", "energy")
    assert settings.asr_backend in ("faster-whisper", "sherpa")
    assert composition.build_catalogs()["tasks"].keys() == build_catalogs()["tasks"].keys()
