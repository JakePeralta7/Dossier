"""Settings: password file secrets, the persisted JSON layer and setup mode."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.config import (
    BOOTSTRAP_ONLY_FIELDS,
    DEFAULT_CONFIG_DIR,
    PERSISTED_ALL_FIELDS,
    PERSISTED_FIELDS,
    PERSISTED_SECRET_FIELDS,
    Settings,
)
from app.core.settings_crypto import decrypt_secret, derive_fernet_key, encrypt_secret
from app.core.settings_errors import (
    SettingsKeyInvalidError,
    SettingsKeyMissingError,
    SettingsSecretUnavailableError,
    SettingsValidationError,
)
from app.core.settings_legacy import (
    LegacySettingsError,
    gather_legacy_sources,
    read_legacy_settings_document,
)
from app.core.settings_runtime import (
    PersistedSnapshot,
    apply_snapshot_to_settings,
    reset_runtime_settings_state,
    serialize_persisted_values,
    validate_persisted_values,
)
from app.storage import resolve_s3_config
from tests.settings_support import apply_settings

PASSWORDLESS = "postgresql+psycopg://dossier@postgres:5432/dossier"


def test_password_file_completes_the_dsn(tmp_path: Path) -> None:
    secret = tmp_path / "postgres_password"
    secret.write_text("s3cret\n", encoding="utf-8")

    settings = Settings(database_url=PASSWORDLESS, database_password_file=secret)

    assert settings.database_url == ("postgresql+psycopg://dossier:s3cret@postgres:5432/dossier")


def test_password_file_preserves_embedded_password_per_url(tmp_path: Path) -> None:
    """Injection is per-URL and only where the URL carries no password."""

    secret = tmp_path / "postgres_password"
    secret.write_text("file-password\n", encoding="utf-8")

    settings = Settings(
        database_password_file=secret,
        database_url="postgresql+psycopg://dossier:embedded-db-pw@postgres:5432/dossier",
        migration_database_url="postgresql+psycopg://migrator@postgres:5432/dossier",
    )

    # The embedded database password is preserved verbatim...
    assert settings.database_url == (
        "postgresql+psycopg://dossier:embedded-db-pw@postgres:5432/dossier"
    )
    # ...while the passwordless migration URL receives the file password.
    assert settings.migration_database_url == (
        "postgresql+psycopg://migrator:file-password@postgres:5432/dossier"
    )

    reverse = Settings(
        database_password_file=secret,
        database_url="postgresql+psycopg://dossier@postgres:5432/dossier",
        migration_database_url=(
            "postgresql+psycopg://migrator:embedded-migration-pw@postgres:5432/dossier"
        ),
    )

    assert reverse.database_url == (
        "postgresql+psycopg://dossier:file-password@postgres:5432/dossier"
    )
    assert reverse.migration_database_url == (
        "postgresql+psycopg://migrator:embedded-migration-pw@postgres:5432/dossier"
    )


def test_password_file_is_url_encoded(tmp_path: Path) -> None:
    secret = tmp_path / "postgres_password"
    secret.write_text("p@ss:word/with spaces\n", encoding="utf-8")

    settings = Settings(database_url=PASSWORDLESS, database_password_file=secret)

    assert settings.database_url == (
        "postgresql+psycopg://dossier:p%40ss%3Aword%2Fwith spaces@postgres:5432/dossier"
    )


def test_dsn_is_untouched_without_a_password_file() -> None:
    url = "postgresql+psycopg://dossier:inline@postgres:5432/dossier"

    assert Settings(database_url=url).database_url == url


def test_password_file_must_not_be_empty(tmp_path: Path) -> None:
    secret = tmp_path / "postgres_password"
    secret.write_text("\n", encoding="utf-8")

    with pytest.raises(ValueError, match="is empty"):
        Settings(database_url=PASSWORDLESS, database_password_file=secret)


def test_password_file_must_exist(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot read"):
        Settings(
            database_url=PASSWORDLESS,
            database_password_file=tmp_path / "missing",
        )


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_face_embed_backend_is_unset(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    # Blank explicit init remains unset; env no longer drives this persisted
    # field (the legacy import only reads env when PostgreSQL lacks values).
    assert Settings(face_embed_backend=value).face_embed_backend is None
    monkeypatch.setenv("DOSSIER_FACE_EMBED_BACKEND", value)
    assert Settings(_env_file=None).face_embed_backend == "sface"


def test_face_embed_backend_defaults_to_a_backend_and_none_disables() -> None:
    # Behaviour without pinning the literal default name.
    assert Settings(_env_file=None).face_embed_backend
    # An explicit None still disables face identity.
    assert Settings(face_embed_backend=None).face_embed_backend is None


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_optional_float_gates_are_none(value: str) -> None:
    # Compose forwards these gates as ${VAR:-}; blank must mean unset (None),
    # mirroring the face_embed_backend/asr_language blank pattern.
    settings = Settings(
        _env_file=None,
        voice_crosstalk_gate_db=value,
        face_match_floor=value,
        face_match_margin=value,
    )
    assert settings.voice_crosstalk_gate_db is None
    assert settings.face_match_floor is None
    assert settings.face_match_margin is None


def test_face_match_thresholds_default_to_none_and_validate_range() -> None:
    # ``None`` means "inherit the legacy match_floor/match_margin" (temporary
    # fallback until a calibrated face model exists).
    defaults = Settings(_env_file=None)
    assert defaults.face_match_floor is None
    assert defaults.face_match_margin is None
    assert Settings(face_match_floor=0.9).face_match_floor == pytest.approx(0.9)
    assert Settings(face_match_margin=0.2).face_match_margin == pytest.approx(0.2)
    with pytest.raises(ValueError, match="face_match_floor"):
        Settings(face_match_floor=1.5)
    with pytest.raises(ValueError, match="face_match_margin"):
        Settings(face_match_margin=-0.1)


def test_face_embed_samples_defaults_to_ten_and_must_be_positive() -> None:
    assert Settings(_env_file=None).face_embed_samples == 10
    assert Settings(face_embed_samples=3).face_embed_samples == 3
    with pytest.raises(ValueError, match="face_embed_samples"):
        Settings(face_embed_samples=0)


def test_model_paths_rebase_on_models_dir(tmp_path: Path) -> None:
    from app.config import ASD_MODEL_FILENAME, SFACE_MODEL_FILENAME

    rebased = Settings(_env_file=None, models_dir=tmp_path)
    assert rebased.face_embed_model_path == tmp_path / SFACE_MODEL_FILENAME
    assert rebased.asd_model_path == tmp_path / ASD_MODEL_FILENAME

    explicit_face = tmp_path / "custom" / "sface.onnx"
    kept_face = Settings(_env_file=None, models_dir=tmp_path, face_embed_model_path=explicit_face)
    assert kept_face.face_embed_model_path == explicit_face

    explicit_asd = tmp_path / "custom" / "asd.onnx"
    kept_asd = Settings(_env_file=None, models_dir=tmp_path, asd_model_path=explicit_asd)
    assert kept_asd.asd_model_path == explicit_asd


def test_asd_fusion_settings_defaults_and_validation() -> None:
    defaults = Settings(_env_file=None)

    assert defaults.asd_aggregation == "max"
    # Decision-time smoothing: centred 5-frame median by default.
    assert defaults.asd_smoothing_frames == 5
    assert defaults.asd_competition is False
    # Tracked (landmark-warped) ASD crops ship default-off until golden
    # labels validate them; the median-box crop is the default behaviour.
    assert defaults.asd_tracked_crops is False
    assert Settings(_env_file=None, asd_tracked_crops=True).asd_tracked_crops is True
    assert Settings(_env_file=None, asd_aggregation="top_quartile").asd_aggregation == (
        "top_quartile"
    )
    with pytest.raises(ValueError, match="asd_aggregation"):
        Settings(_env_file=None, asd_aggregation="loudest")
    with pytest.raises(ValueError, match="asd_smoothing_frames"):
        Settings(_env_file=None, asd_smoothing_frames=0)


def test_upload_and_cache_size_defaults_are_64_gib() -> None:
    defaults = Settings(_env_file=None)
    assert defaults.upload_max_bytes == 64 * 1024**3
    assert defaults.storage_cache_max_bytes == 64 * 1024**3


def test_voice_asnorm_and_qmf_settings_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = Settings(_env_file=None)

    assert defaults.voice_asnorm is False
    assert defaults.voice_qmf_k == 0.0
    assert Settings(_env_file=None, voice_asnorm=True).voice_asnorm is True
    assert Settings(_env_file=None, voice_qmf_k=0.25).voice_qmf_k == pytest.approx(0.25)
    # The quality penalty is monotone by construction: a negative k would
    # *lower* the gate for low-quality queries, so it is rejected.
    with pytest.raises(ValueError, match="voice_qmf_k"):
        Settings(_env_file=None, voice_qmf_k=-0.1)

    # Persisted runtime fields ignore live environment variables.
    monkeypatch.setenv("DOSSIER_VOICE_ASNORM", "true")
    monkeypatch.setenv("DOSSIER_VOICE_QMF_K", "0.25")
    from_env = Settings(_env_file=None)
    assert from_env.voice_asnorm is False
    assert from_env.voice_qmf_k == 0.0


def test_asd_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # ASD model paths and tuning are persisted UI fields now: env is ignored
    # (legacy import is the only env reader).
    monkeypatch.setenv("DOSSIER_ASD_MODEL_PATH", str(tmp_path / "env.onnx"))
    monkeypatch.setenv("DOSSIER_INCLUDE_ASD", "false")
    monkeypatch.setenv("DOSSIER_ASD_DEVICE", "cuda:0")

    settings = Settings(_env_file=None)

    assert settings.asd_model_path != tmp_path / "env.onnx"
    assert settings.include_asd is True
    assert settings.asd_device == "cpu"
    explicit = Settings(
        _env_file=None,
        asd_model_path=tmp_path / "init.onnx",
        include_asd=False,
        asd_device="cuda:0",
    )
    assert explicit.asd_model_path == tmp_path / "init.onnx"
    assert explicit.include_asd is False
    assert explicit.asd_device == "cuda:0"


def test_validate_backends_accepts_a_blank_face_embed_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import checks

    apply_settings(monkeypatch, face_embed_backend="")

    assert [error for error in checks.validate_backends() if error.startswith("face-embed")] == []


def test_edit_project_size_cap_env_is_ignored_and_init_applies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOSSIER_EDIT_MAX_PROJECT_BYTES", "1024")
    assert Settings(_env_file=None).edit_max_project_bytes == 67_108_864
    assert Settings(_env_file=None, edit_max_project_bytes=1024).edit_max_project_bytes == 1024


# --------------------------------------------------- persisted settings layer


def _clear_operator_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in PERSISTED_ALL_FIELDS:
        monkeypatch.delenv(f"DOSSIER_{name.upper()}", raising=False)
    for variable in ("DOSSIER_CONFIG_DIR", "DOSSIER_SETTINGS_KEY"):
        monkeypatch.delenv(variable, raising=False)


def _write_legacy(config_dir: Path, payload: dict[str, object]) -> Path:
    path = config_dir / "settings.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_persisted_field_sets_cover_every_ui_owned_field() -> None:
    all_fields = set(Settings.model_fields)
    assert all_fields == PERSISTED_ALL_FIELDS | BOOTSTRAP_ONLY_FIELDS
    assert PERSISTED_ALL_FIELDS.isdisjoint(BOOTSTRAP_ONLY_FIELDS)
    assert PERSISTED_FIELDS.isdisjoint(PERSISTED_SECRET_FIELDS)
    assert {
        "s3_access_key",
        "s3_secret_key",
        "oidc_client_secret",
    } == PERSISTED_SECRET_FIELDS
    assert {
        "env",
        "config_dir",
        "settings_key",
        "database_url",
        "database_password_file",
        "migration_database_url",
        "db_echo",
        "db_pool_size",
        "db_max_overflow",
        "db_pool_recycle_s",
        "db_pool_timeout_s",
        "api_host",
        "api_port",
        "ui_dir",
        "filmcraft_ui_dir",
        "valkey_url",
        "editor_token_secret",
        "queue_name",
        "worker_max_jobs",
    } == BOOTSTRAP_ONLY_FIELDS
    assert "queue_name" not in PERSISTED_FIELDS
    assert "worker_max_jobs" not in PERSISTED_FIELDS
    # Full UI-owned coverage: S3/OIDC/operator + trusted hosts, queue_names,
    # route/timers/locks, CLI settings, all model/data/cache paths, residual.
    assert {
        "s3_endpoint_url",
        "s3_bucket",
        "s3_region",
        "s3_addressing_style",
        "oidc_enabled",
        "oidc_issuer_url",
        "oidc_client_id",
        "oidc_redirect_uri",
        "oidc_allowed_groups",
        "cookie_secure",
        "match_floor",
        "face_backend",
        "asr_language",
        "upload_max_files",
        "export_max_bytes",
        "trusted_hosts",
        "queue_names",
        "route_by_device",
        "job_cancel_timeout_s",
        "jobs_ws_poll_s",
        "jobs_ws_limit",
        "lock_ttl_ms",
        "lock_heartbeat_s",
        "filmcraft_cli_path",
        "filmcraft_expected_version",
        "datasets_dir",
        "upload_dir",
        "models_dir",
        "exports_dir",
        "resources_dir",
        "storage_cache_dir",
        "face_model_path",
        "diarization_segmentation_model",
        "diarization_embedding_model",
        "voice_model_path",
        "asd_model_path",
        "face_embed_model_path",
        "vad_model_path",
        "asr_model_path",
        "asr_hebrew_model_path",
        "asr_sherpa_encoder",
        "asr_sherpa_decoder",
        "asr_sherpa_tokens",
        "voice_crosstalk_gate_db",
        "voice_asnorm",
        "voice_qmf_k",
        "face_embed_samples",
        "face_blur_min_variance",
        "face_min_aspect",
        "face_max_aspect",
        "vad_energy_margin_db",
        "vad_energy_fixed_db",
    } <= PERSISTED_FIELDS
    assert not hasattr(Settings(_env_file=None), "s3_access_key_file")
    assert not hasattr(Settings(_env_file=None), "s3_secret_key_file")


def test_expanded_persisted_values_validate_and_serialize_paths() -> None:
    normalized = validate_persisted_values(
        {
            "trusted_hosts": "nas.example.test, app.example.test:8000",
            "queue_names": "cpu,gpu:0",
            "route_by_device": "true",
            "job_cancel_timeout_s": "1.5",
            "jobs_ws_poll_s": "0.5",
            "jobs_ws_limit": "25",
            "lock_ttl_ms": "120000",
            "lock_heartbeat_s": "30",
            "filmcraft_cli_path": "/opt/filmcraft-cli",
            "filmcraft_expected_version": "1.2.3",
            "datasets_dir": "/srv/datasets",
            "upload_dir": "/srv/uploads",
            "models_dir": "/srv/models",
            "exports_dir": "/srv/exports",
            "resources_dir": "/srv/resources",
            "storage_cache_dir": "/srv/workcache",
            "face_model_path": "/srv/models/face.onnx",
            "diarization_segmentation_model": "/srv/models/seg.onnx",
            "diarization_embedding_model": "/srv/models/embed.onnx",
            "voice_model_path": "/srv/models/voice.onnx",
            "asd_model_path": "/srv/models/asd.onnx",
            "face_embed_model_path": "/srv/models/sface.onnx",
            "vad_model_path": "/srv/models/vad.onnx",
            "asr_model_path": "/srv/models/asr",
            "asr_hebrew_model_path": "/srv/models/asr-he",
            "asr_sherpa_encoder": "/srv/models/enc.onnx",
            "asr_sherpa_decoder": "/srv/models/dec.onnx",
            "asr_sherpa_tokens": "/srv/models/tokens.txt",
            "voice_crosstalk_gate_db": "6.0",
            "voice_asnorm": "true",
            "voice_qmf_k": "0.2",
            "face_embed_samples": "4",
            "face_blur_min_variance": "12.5",
            "face_min_aspect": "0.5",
            "face_max_aspect": "3.0",
            "vad_energy_margin_db": "7.5",
            "vad_energy_fixed_db": "-35",
        }
    )
    assert normalized["trusted_hosts"] == ["nas.example.test", "app.example.test:8000"]
    assert isinstance(normalized["datasets_dir"], Path)
    assert isinstance(normalized["face_model_path"], Path)
    assert normalized["route_by_device"] is True
    assert normalized["jobs_ws_poll_s"] == pytest.approx(0.5)
    assert normalized["lock_ttl_ms"] == 120_000
    assert normalized["lock_heartbeat_s"] == pytest.approx(30.0)
    assert normalized["voice_asnorm"] is True
    assert normalized["voice_qmf_k"] == pytest.approx(0.2)
    assert normalized["vad_energy_fixed_db"] == pytest.approx(-35.0)
    serialized = serialize_persisted_values(normalized)
    assert serialized["datasets_dir"] == str(Path("/srv/datasets"))
    assert serialized["face_model_path"] == str(Path("/srv/models/face.onnx"))
    assert serialized["trusted_hosts"] == ["nas.example.test", "app.example.test:8000"]
    assert all(not isinstance(value, Path) for value in serialized.values())
    round_tripped = validate_persisted_values(serialized)
    assert round_tripped["datasets_dir"] == Path("/srv/datasets")
    assert round_tripped["face_model_path"] == Path("/srv/models/face.onnx")
    assert round_tripped["trusted_hosts"] == normalized["trusted_hosts"]

    # Existing bounds/cross-field validators still reject invalid writes with
    # field-keyed errors and no submitted value echo.
    with pytest.raises(SettingsValidationError) as bad_bounds:
        validate_persisted_values({"export_max_bytes": "0"})
    assert "export_max_bytes" in bad_bounds.value.fields
    with pytest.raises(SettingsValidationError) as bad_lease:
        validate_persisted_values({"lock_ttl_ms": "1000", "lock_heartbeat_s": "1.0"})
    assert "lock_heartbeat_s" in bad_lease.value.fields
    with pytest.raises(SettingsValidationError):
        validate_persisted_values({"trusted_hosts": ["ok.example.test"], "unknown_key": 1})
    # Bootstrap-per-worker fields are never persisted/validated as settings.
    with pytest.raises(SettingsValidationError) as bootstrap_field:
        validate_persisted_values({"queue_name": "gpu:0"})
    assert "queue_name" in bootstrap_field.value.fields


def test_queue_name_and_worker_max_jobs_stay_live_bootstrap_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)
    monkeypatch.setenv("DOSSIER_QUEUE_NAME", "gpu:0")
    monkeypatch.setenv("DOSSIER_WORKER_MAX_JOBS", "1")
    configured = Settings(_env_file=None, config_dir=tmp_path)
    assert configured.queue_name == "gpu:0"
    assert configured.worker_max_jobs == 1
    # Persisted overlay never overwrites the per-worker bootstrap fields and
    # they are excluded from legacy import sources.
    reset_runtime_settings_state()
    snapshot = PersistedSnapshot(
        revision=1,
        values={"queue_names": "cpu,gpu:0", "route_by_device": True},
        setup_completed_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    apply_snapshot_to_settings(snapshot, configured)
    assert configured.queue_name == "gpu:0"
    assert configured.worker_max_jobs == 1
    assert configured.queue_names == "cpu,gpu:0"
    assert configured.route_by_device is True
    reset_runtime_settings_state()


def test_cross_field_validation_uses_merged_stored_and_proposed_state() -> None:
    # Valid pair proposed together against defaults.
    pair = validate_persisted_values({"lock_ttl_ms": 1000, "lock_heartbeat_s": 0.5})
    assert pair == {"lock_ttl_ms": 1000, "lock_heartbeat_s": 0.5}

    # A lone update is validated against the stored counterpart, not defaults.
    with pytest.raises(SettingsValidationError) as lone_invalid:
        validate_persisted_values({"lock_ttl_ms": 1000})
    assert "lock_heartbeat_s" in lone_invalid.value.fields
    accepted = validate_persisted_values(
        {"lock_ttl_ms": 1000},
        base_values={"lock_heartbeat_s": 0.5},
    )
    assert accepted == {"lock_ttl_ms": 1000}
    with pytest.raises(SettingsValidationError) as stored_invalid:
        validate_persisted_values(
            {"lock_heartbeat_s": 2.0},
            base_values={"lock_ttl_ms": 1000},
        )
    assert "lock_heartbeat_s" in stored_invalid.value.fields
    # Valid merged pair accepted when updating only the heartbeat.
    assert validate_persisted_values(
        {"lock_heartbeat_s": 0.5},
        base_values={"lock_ttl_ms": 1000},
    ) == {"lock_heartbeat_s": 0.5}


def test_snapshot_apply_rebases_model_paths_and_clears_to_effective_defaults(
    tmp_path: Path,
) -> None:
    reset_runtime_settings_state()
    target = Settings(_env_file=None, config_dir=tmp_path)
    reset_runtime_settings_state()
    snapshot = PersistedSnapshot(
        revision=1,
        values={"models_dir": "/srv/models"},
        setup_completed_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    apply_snapshot_to_settings(snapshot, target)
    assert target.models_dir == Path("/srv/models")
    assert target.face_model_path == Path("/srv/models") / "face_detection_yunet_2023mar.onnx"
    assert target.asd_model_path == Path("/srv/models") / "asd.onnx"
    assert target.asr_sherpa_tokens == (
        Path("/srv/models") / "sherpa-onnx-whisper-small/small-tokens.txt"
    )

    # Explicit model path wins over persisted rebase.
    explicit_target = Settings(
        _env_file=None,
        config_dir=tmp_path,
        asd_model_path=tmp_path / "custom_asd.onnx",
    )
    apply_snapshot_to_settings(snapshot, explicit_target)
    assert explicit_target.models_dir == Path("/srv/models")
    assert explicit_target.asd_model_path == tmp_path / "custom_asd.onnx"
    assert explicit_target.face_model_path == (
        Path("/srv/models") / "face_detection_yunet_2023mar.onnx"
    )

    # Clearing models_dir restores default models_dir and rebases defaults on it.
    cleared = PersistedSnapshot(
        revision=2, values={}, setup_completed_at=snapshot.setup_completed_at
    )
    apply_snapshot_to_settings(cleared, target)
    assert target.models_dir == Path("/data/models")
    assert target.face_model_path == Path("/data/models") / "face_detection_yunet_2023mar.onnx"
    assert target.asd_model_path == Path("/data/models") / "asd.onnx"


def test_explicit_init_wins_over_persisted_overlay(tmp_path: Path) -> None:
    reset_runtime_settings_state()
    target = Settings(
        _env_file=None,
        config_dir=tmp_path,
        s3_bucket="init-bucket",
        match_floor=0.9,
    )
    snapshot = PersistedSnapshot(
        revision=1,
        values={"s3_bucket": "persisted-bucket", "match_floor": 0.7, "s3_region": "eu-x-1"},
        secrets={"s3_access_key": "PERSISTED-AKID"},
        secret_keys=frozenset({"s3_access_key"}),
    )
    apply_snapshot_to_settings(snapshot, target)
    assert target.s3_bucket == "init-bucket"
    assert target.match_floor == pytest.approx(0.9)
    assert target.s3_region == "eu-x-1"
    assert target.s3_access_key.get_secret_value() == "PERSISTED-AKID"


def test_persisted_fields_ignore_env_and_accept_init_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)
    monkeypatch.setenv("DOSSIER_S3_BUCKET", "env-bucket")
    monkeypatch.setenv("DOSSIER_S3_REGION", "eu-test-1")
    monkeypatch.setenv("DOSSIER_S3_ADDRESSING_STYLE", "virtual")
    monkeypatch.setenv("DOSSIER_MATCH_FLOOR", "0.9")
    monkeypatch.setenv("DOSSIER_OIDC_ENABLED", "true")
    monkeypatch.setenv("DOSSIER_OIDC_CLIENT_SECRET", "env-secret")

    from_env = Settings(_env_file=None, config_dir=tmp_path)

    assert from_env.s3_bucket == ""
    assert from_env.s3_region == "us-east-1"
    assert from_env.s3_addressing_style == "path"
    assert from_env.match_floor == pytest.approx(0.65)
    assert from_env.oidc_enabled is False
    assert from_env.oidc_client_secret.get_secret_value() == ""

    explicit = Settings(
        _env_file=None,
        config_dir=tmp_path,
        s3_bucket="init-bucket",
        s3_region="ap-test-2",
        s3_addressing_style="auto",
        match_floor=0.75,
        oidc_client_secret="init-secret",
    )
    assert explicit.s3_bucket == "init-bucket"
    assert explicit.s3_region == "ap-test-2"
    assert explicit.s3_addressing_style == "auto"
    assert explicit.match_floor == pytest.approx(0.75)
    assert explicit.oidc_client_secret.get_secret_value() == "init-secret"


def test_every_persisted_field_ignores_live_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)
    baseline = Settings(_env_file=None, config_dir=tmp_path)
    for name in sorted(PERSISTED_FIELDS):
        monkeypatch.setenv(f"DOSSIER_{name.upper()}", "SENTINEL-ENV-VALUE")
    # Legacy pre-file-path env names are inert too.
    monkeypatch.setenv("DOSSIER_S3_ACCESS_KEY_FILE", "/tmp/legacy-access")
    monkeypatch.setenv("DOSSIER_S3_SECRET_KEY_FILE", "/tmp/legacy-secret")
    monkeypatch.setenv("DOSSIER_S3_ACCESS_KEY_ID", "legacy-id")
    monkeypatch.setenv("DOSSIER_S3_SECRET_ACCESS_KEY", "legacy-secret-value")

    settings = Settings(_env_file=None, config_dir=tmp_path)

    for name in sorted(PERSISTED_FIELDS):
        assert getattr(settings, name) == getattr(baseline, name), name
    assert settings.s3_access_key.get_secret_value() == ""
    assert settings.s3_secret_key.get_secret_value() == ""


def test_blank_config_dir_env_is_the_default_never_cwd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_operator_env(monkeypatch)
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", "")

    settings = Settings(_env_file=None)

    assert settings.config_dir == DEFAULT_CONFIG_DIR
    assert settings.config_dir != Path(".")


def test_no_dotenv_file_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_operator_env(monkeypatch)
    (tmp_path / ".env").write_text(
        "DOSSIER_TRUSTED_HOSTS=from-dotenv.example.test\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    settings = Settings(_env_file=None, config_dir=tmp_path)

    assert "from-dotenv.example.test" not in settings.trusted_host_set


def test_settings_key_is_bootstrap_secret_validated_and_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_operator_env(monkeypatch)
    raw = "k" * 40
    monkeypatch.setenv("DOSSIER_SETTINGS_KEY", raw)
    settings = Settings(_env_file=None)
    assert settings.settings_key.get_secret_value() == raw
    assert raw not in repr(settings)
    assert raw not in str(settings)

    with pytest.raises(ValueError, match="DOSSIER_SETTINGS_KEY"):
        Settings(_env_file=None, settings_key="too-short")
    with pytest.raises(ValueError) as caught:
        Settings(_env_file=None, settings_key="short-secret")
    assert "short-secret" not in str(caught.value)


def test_legacy_document_parser_accepts_schema_1_plus_and_filters_unknown(
    tmp_path: Path,
) -> None:
    assert read_legacy_settings_document(tmp_path) is None
    _write_legacy(
        tmp_path,
        {
            "schema_version": 2,
            "setup_completed_at": "2026-12-10T00:00:00Z",
            "s3_bucket": "b",
            "database_url": "postgresql://evil",
        },
    )
    raw = read_legacy_settings_document(tmp_path)
    assert raw is not None
    assert raw["schema_version"] == 2

    sources = gather_legacy_sources(Settings(_env_file=None, config_dir=tmp_path))
    assert sources.values["s3_bucket"] == "b"
    assert "database_url" not in sources.values
    assert sources.setup_completed_at == "2026-12-10T00:00:00Z"


@pytest.mark.parametrize(
    "payload",
    [
        {"schema_version": 0, "s3_bucket": "b"},
        {"s3_bucket": "b"},
        {"schema_version": "1", "s3_bucket": "b"},
        ["not", "an", "object"],
    ],
)
def test_legacy_document_with_wrong_schema_fails_closed_without_values(
    tmp_path: Path, payload: object
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(LegacySettingsError) as caught:
        read_legacy_settings_document(tmp_path)
    assert "settings.json" in str(caught.value)
    assert "SECRET-SENTINEL" not in str(caught.value)


def test_legacy_sources_gather_file_secrets_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "s3_access_key").write_text("AKID-FILE\n", encoding="utf-8")
    (secrets_dir / "s3_secret_key").write_text("SECRET-FILE\n", encoding="utf-8")
    (secrets_dir / "oidc_client_secret").write_text("OIDC-FILE\n", encoding="utf-8")
    _write_legacy(
        tmp_path,
        {
            "schema_version": 1,
            "s3_endpoint_url": "https://file.example.test:9000",
            "s3_bucket": "file-bucket",
            "s3_region": "eu-file-1",
            "s3_addressing_style": "virtual",
        },
    )
    monkeypatch.setenv("DOSSIER_S3_BUCKET", "env-bucket")
    monkeypatch.setenv("DOSSIER_OIDC_ENABLED", "true")
    monkeypatch.setenv("DOSSIER_OIDC_CLIENT_SECRET", "env-secret")

    sources = gather_legacy_sources(Settings(_env_file=None, config_dir=tmp_path))

    assert sources.values["s3_endpoint_url"] == "https://file.example.test:9000"
    assert sources.values["s3_bucket"] == "env-bucket"  # env beat the old file
    assert sources.values["s3_region"] == "eu-file-1"
    assert sources.values["oidc_enabled"] == "true"
    assert sources.secrets == {
        "s3_access_key": "AKID-FILE",
        "s3_secret_key": "SECRET-FILE",
        "oidc_client_secret": "env-secret",
    }


def test_legacy_sources_read_secret_file_paths_from_legacy_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)
    access_file = tmp_path / "host_access"
    secret_file = tmp_path / "host_secret"
    access_file.write_text("ENV-FILE-ACCESS\n", encoding="utf-8")
    secret_file.write_text("ENV-FILE-SECRET\n", encoding="utf-8")
    monkeypatch.setenv("DOSSIER_S3_ACCESS_KEY_FILE", str(access_file))
    monkeypatch.setenv("DOSSIER_S3_SECRET_KEY_FILE", str(secret_file))

    sources = gather_legacy_sources(Settings(_env_file=None, config_dir=tmp_path))

    assert sources.secrets["s3_access_key"] == "ENV-FILE-ACCESS"
    assert sources.secrets["s3_secret_key"] == "ENV-FILE-SECRET"


def test_persisted_value_validation_rejects_invalid_and_unknown_without_leaking() -> None:
    normalized = validate_persisted_values(
        {
            "match_floor": 0.7,
            "include_asd": False,
            "face_match_floor": None,
            "oidc_allowed_groups": [" admins ", "", "reviewers"],
            "s3_region": "",
        }
    )
    assert normalized["match_floor"] == pytest.approx(0.7)
    assert normalized["include_asd"] is False
    assert normalized["face_match_floor"] is None
    assert normalized["oidc_allowed_groups"] == ["admins", "reviewers"]
    assert normalized["s3_region"] == "us-east-1"

    with pytest.raises(SettingsValidationError) as caught:
        validate_persisted_values({"match_floor": 5.0})
    assert "match_floor" in caught.value.fields
    assert "5.0" not in str(caught.value)

    with pytest.raises(SettingsValidationError) as unknown:
        validate_persisted_values({"database_url": "postgresql://evil"})
    assert "database_url" in unknown.value.fields


def test_secret_crypto_round_trip_and_missing_key_fail_closed() -> None:
    key = "test-settings-key-primary-aaaaaaaaaaaaaaaa"
    ciphertext = encrypt_secret(key, "SECRET-SENTINEL-VALUE")
    assert "SECRET-SENTINEL-VALUE" not in ciphertext
    assert decrypt_secret(key, ciphertext) == "SECRET-SENTINEL-VALUE"
    assert len(derive_fernet_key(key)) == 44

    with pytest.raises(SettingsKeyMissingError) as missing:
        encrypt_secret("", "value")
    assert missing.value.code == "settings_key_missing"
    assert "value" not in str(missing.value)

    with pytest.raises(SettingsKeyMissingError):
        decrypt_secret(None, ciphertext)

    other_key = "test-settings-key-secondary-bbbbbbbbbbbbbbbb"
    with pytest.raises(SettingsSecretUnavailableError) as wrong:
        decrypt_secret(other_key, ciphertext)
    assert wrong.value.code == "settings_secret_unreadable"
    assert ciphertext not in str(wrong.value)
    assert "SECRET-SENTINEL-VALUE" not in str(wrong.value)

    with pytest.raises(SettingsKeyInvalidError):
        derive_fernet_key("short")


def test_apply_snapshot_controls_live_operator_fields_and_setup_marker() -> None:
    reset_runtime_settings_state()
    settings = Settings(_env_file=None)
    snapshot = PersistedSnapshot(
        revision=3,
        values={
            "match_floor": 0.72,
            "s3_endpoint_url": "https://s3.example.test:9000",
            "s3_bucket": "stored-bucket",
        },
        secrets={"s3_access_key": "AKID", "s3_secret_key": "SECRET"},
        secret_keys=frozenset({"s3_access_key", "s3_secret_key"}),
        setup_completed_at=datetime(2026, 12, 10, tzinfo=UTC),
    )
    apply_snapshot_to_settings(snapshot, settings)
    assert settings.match_floor == pytest.approx(0.72)
    assert settings.s3_bucket == "stored-bucket"
    assert settings.s3_access_key.get_secret_value() == "AKID"
    assert settings.s3_secret_key.get_secret_value() == "SECRET"
    assert settings.setup_complete is True
    resolved = resolve_s3_config(settings)
    assert resolved.configured is True
    assert resolved.bucket == "stored-bucket"
    assert "SECRET" not in repr(resolved)

    cleared = PersistedSnapshot(revision=4, values={}, secrets={}, secret_keys=frozenset())
    apply_snapshot_to_settings(cleared, settings)
    assert settings.match_floor == pytest.approx(0.65)
    assert settings.s3_bucket == ""
    assert settings.s3_access_key.get_secret_value() == ""
    assert settings.setup_complete is False
    assert resolved is not None


def test_decryption_failure_fails_closed_without_plaintext() -> None:
    reset_runtime_settings_state()
    settings = Settings(_env_file=None)
    snapshot = PersistedSnapshot(
        revision=1,
        values={"s3_endpoint_url": "https://s3.example.test:9000", "s3_bucket": "b"},
        secrets={},
        secret_keys=frozenset({"s3_access_key", "s3_secret_key"}),
        secret_errors={
            "s3_access_key": "settings_key_missing",
            "s3_secret_key": "settings_key_missing",
        },
    )
    apply_snapshot_to_settings(snapshot, settings)
    assert settings.s3_access_key.get_secret_value() == ""
    resolved = resolve_s3_config(settings)
    assert resolved.access_key_present is True
    assert resolved.configured is False
    assert resolved.secrets_error == "settings_key_missing"


def test_fetch_models_default_models_dir_uses_persisted_legacy_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from sqlalchemy import create_engine, text
    from sqlalchemy.pool import NullPool
    from tools import fetch_models

    from tests.conftest import TEST_DATABASE_URL

    reset_runtime_settings_state()
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("DOSSIER_MODELS_DIR", "/legacy/models")
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "UPDATE settings_state SET legacy_imported_at = NULL, "
                    "revision = revision + 1 WHERE id = 1"
                )
            )
        code = fetch_models.main(["--check"])
        assert code == 1
        captured = capsys.readouterr()
        assert str(Path("/legacy/models")) in captured.err
        with engine.connect() as connection:
            stored = connection.execute(
                text(
                    "SELECT value #>> '{}' FROM settings_values "
                    "WHERE key = 'models_dir' AND updated_by = 'legacy-import'"
                )
            ).scalar_one()
            assert stored == str(Path("/legacy/models"))
    finally:
        with engine.begin() as connection:
            connection.execute(
                text("DELETE FROM settings_values WHERE updated_by = 'legacy-import'")
            )
            connection.execute(
                text("DELETE FROM settings_secrets WHERE updated_by = 'legacy-import'")
            )
            connection.execute(
                text(
                    "UPDATE settings_state SET legacy_imported_at = "
                    "'2026-01-01T00:00:00+00:00'::timestamptz, "
                    "revision = revision + 1 WHERE id = 1"
                )
            )
        engine.dispose()
        reset_runtime_settings_state()


def test_export_openapi_imports_with_zero_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(tmp_path))
    settings = Settings(_env_file=None, config_dir=tmp_path)
    assert resolve_s3_config(settings).configured is False

    from tools.export_openapi import render_schema

    schema = json.loads(render_schema())
    assert schema["openapi"]
