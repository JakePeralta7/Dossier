"""Settings: password file secrets, the persisted JSON layer and setup mode."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.config import (
    DEFAULT_CONFIG_DIR,
    PERSISTED_SETTINGS_FILENAME,
    PersistedSettingsProvider,
    Settings,
    write_persisted_settings,
)
from app.storage import resolve_s3_config

PASSWORDLESS = "postgresql+psycopg://dossier@postgres:5432/dossier"


def test_password_file_completes_the_dsn(tmp_path: Path) -> None:
    secret = tmp_path / "postgres_password"
    secret.write_text("s3cret\n", encoding="utf-8")

    settings = Settings(database_url=PASSWORDLESS, database_password_file=secret)

    assert settings.database_url == (
        "postgresql+psycopg://dossier:s3cret@postgres:5432/dossier"
    )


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
        "postgresql+psycopg://dossier:p%40ss%3Aword%2Fwith spaces"
        "@postgres:5432/dossier"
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
def test_blank_face_embed_backend_is_unset(value: str) -> None:
    assert Settings(face_embed_backend=value).face_embed_backend is None


def test_face_embed_backend_is_stripped() -> None:
    assert Settings(face_embed_backend=" arcface ").face_embed_backend == "arcface"


def test_face_embed_backend_defaults_to_sface() -> None:
    assert Settings(_env_file=None).face_embed_backend == "sface"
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


def test_face_embed_model_path_defaults_and_rebases_on_models_dir(
    tmp_path: Path,
) -> None:
    from app.config import SFACE_MODEL_FILENAME

    default = Settings(_env_file=None)
    assert default.face_embed_model_path == Path("/data/models") / SFACE_MODEL_FILENAME

    rebased = Settings(_env_file=None, models_dir=tmp_path)
    assert rebased.face_embed_model_path == tmp_path / SFACE_MODEL_FILENAME

    explicit = tmp_path / "custom" / "sface.onnx"
    kept = Settings(
        _env_file=None, models_dir=tmp_path, face_embed_model_path=explicit
    )
    assert kept.face_embed_model_path == explicit


def test_asd_defaults() -> None:
    from app.config import ASD_MODEL_FILENAME

    settings = Settings(_env_file=None)

    assert ASD_MODEL_FILENAME == "asd.onnx"
    assert settings.asd_model_path == Path("/data/models") / "asd.onnx"
    assert settings.include_asd is True
    assert settings.asd_device == "cpu"


def test_asd_fusion_settings_default_to_historical_behaviour() -> None:
    defaults = Settings(_env_file=None)

    assert defaults.asd_aggregation == "max"
    assert defaults.asd_smoothing_frames == 1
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

    monkeypatch.setenv("DOSSIER_VOICE_ASNORM", "true")
    monkeypatch.setenv("DOSSIER_VOICE_QMF_K", "0.25")
    from_env = Settings(_env_file=None)
    assert from_env.voice_asnorm is True
    assert from_env.voice_qmf_k == pytest.approx(0.25)


def test_asd_model_path_rebases_on_models_dir(tmp_path: Path) -> None:
    rebased = Settings(_env_file=None, models_dir=tmp_path)
    assert rebased.asd_model_path == tmp_path / "asd.onnx"

    explicit = tmp_path / "custom" / "asd.onnx"
    kept = Settings(_env_file=None, models_dir=tmp_path, asd_model_path=explicit)
    assert kept.asd_model_path == explicit


def test_asd_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DOSSIER_ASD_MODEL_PATH", str(tmp_path / "env.onnx"))
    monkeypatch.setenv("DOSSIER_INCLUDE_ASD", "false")
    monkeypatch.setenv("DOSSIER_ASD_DEVICE", "cuda:0")

    settings = Settings(_env_file=None)

    assert settings.asd_model_path == tmp_path / "env.onnx"
    assert settings.include_asd is False
    assert settings.asd_device == "cuda:0"


def test_blank_env_face_embed_backend_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOSSIER_FACE_EMBED_BACKEND", "")
    assert Settings().face_embed_backend is None


def test_blank_env_face_embed_backend_overrides_the_sface_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOSSIER_FACE_EMBED_BACKEND", "  ")
    assert Settings().face_embed_backend is None


def test_validate_backends_accepts_a_blank_face_embed_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import checks, config

    monkeypatch.setattr(config, "settings", Settings(face_embed_backend=""))

    assert [
        error for error in checks.validate_backends() if error.startswith("face-embed")
    ] == []


def test_filmcraft_settings_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.filmcraft_cli_path == Path("/usr/local/bin/filmcraft-cli")
    assert settings.filmcraft_expected_version == "0.21.1"


def test_edit_is_a_configured_queue() -> None:
    assert "edit" in Settings(_env_file=None).queue_name_set


def test_edit_project_size_cap_default_and_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert Settings(_env_file=None).edit_max_project_bytes == 67_108_864

    monkeypatch.setenv("DOSSIER_EDIT_MAX_PROJECT_BYTES", "1024")
    assert Settings(_env_file=None).edit_max_project_bytes == 1024


# --------------------------------------------------- persisted settings layer


def _write_persisted(config_dir: Path, payload: dict[str, object]) -> Path:
    path = config_dir / PERSISTED_SETTINGS_FILENAME
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _clear_operator_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in (
        "DOSSIER_S3_ENDPOINT_URL",
        "DOSSIER_S3_BUCKET",
        "DOSSIER_S3_REGION",
        "DOSSIER_S3_ADDRESSING_STYLE",
        "DOSSIER_S3_ACCESS_KEY_FILE",
        "DOSSIER_S3_SECRET_KEY_FILE",
        "DOSSIER_CONFIG_DIR",
    ):
        monkeypatch.delenv(variable, raising=False)


def _key_files(tmp_path: Path) -> tuple[Path, Path]:
    access = tmp_path / "s3_access_key"
    secret = tmp_path / "s3_secret_key"
    access.write_text("AKID-SENTINEL\n", encoding="utf-8")
    secret.write_text("SECRET-SENTINEL-VALUE\n", encoding="utf-8")
    return access, secret


def test_missing_persisted_file_uses_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_operator_env(monkeypatch)

    settings = Settings(config_dir=tmp_path)

    assert settings.s3_endpoint_url == ""
    assert settings.s3_bucket == ""
    assert settings.s3_region == "us-east-1"
    assert settings.s3_addressing_style == "path"
    assert settings.s3_access_key_file is None
    assert settings.s3_secret_key_file is None
    assert settings.setup_complete is False
    assert resolve_s3_config(settings).configured is False


def test_persisted_file_overrides_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_operator_env(monkeypatch)
    access, secret = _key_files(tmp_path)
    _write_persisted(
        tmp_path,
        {
            "schema_version": 1,
            "s3_endpoint_url": "https://s3.example.test:9000",
            "s3_bucket": "file-bucket",
            "s3_region": "eu-test-1",
            "s3_addressing_style": "virtual",
            "s3_access_key_file": str(access),
            "s3_secret_key_file": str(secret),
        },
    )

    settings = Settings(config_dir=tmp_path)

    assert settings.s3_endpoint_url == "https://s3.example.test:9000"
    assert settings.s3_bucket == "file-bucket"
    assert settings.s3_region == "eu-test-1"
    assert settings.s3_addressing_style == "virtual"
    assert settings.s3_access_key_file == access
    assert settings.s3_secret_key_file == secret
    assert resolve_s3_config(settings).configured is True
    assert settings.setup_complete is False  # no completion marker yet


def test_persisted_legacy_media_roots_keys_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A settings.json written by a version that still carried the removed
    # media-roots settings must load gracefully: the keys are no longer in
    # the persisted whitelist, so they are filtered out like any other
    # non-operator key (string and array forms alike).
    _clear_operator_env(monkeypatch)
    _write_persisted(
        tmp_path,
        {
            "schema_version": 1,
            "setup_completed_at": "2026-12-10T12:00:00Z",
            "s3_bucket": "file-bucket",
            "media_roots": '[{"name":"podcasts","kind":"smb","path":"/media/podcasts"}]',
            "media_roots_file": "/run/config/media-roots.json",
        },
    )

    settings = Settings(config_dir=tmp_path)

    assert settings.s3_bucket == "file-bucket"
    assert settings.setup_complete is True
    assert not hasattr(settings, "media_roots")
    assert not hasattr(settings, "media_roots_file")

    _write_persisted(
        tmp_path,
        {
            "schema_version": 1,
            "media_roots": [{"name": "archive", "kind": "smb", "path": "/media/archive"}],
        },
    )

    settings = Settings(config_dir=tmp_path)
    assert not hasattr(settings, "media_roots")

    # The removed env vars are likewise inert (no such settings field).
    monkeypatch.setenv("DOSSIER_MEDIA_ROOTS", "[]")
    monkeypatch.setenv("DOSSIER_MEDIA_ROOTS_FILE", "/run/config/media-roots.json")
    settings = Settings(config_dir=tmp_path)
    assert not hasattr(settings, "media_roots")
    assert not hasattr(settings, "media_roots_file")


def test_env_overrides_persisted_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_operator_env(monkeypatch)
    _write_persisted(
        tmp_path,
        {
            "schema_version": 1,
            "s3_bucket": "file-bucket",
            "s3_region": "eu-test-1",
            "s3_addressing_style": "virtual",
        },
    )
    monkeypatch.setenv("DOSSIER_S3_BUCKET", "env-bucket")
    monkeypatch.setenv("DOSSIER_S3_REGION", "ap-test-2")
    monkeypatch.setenv("DOSSIER_S3_ADDRESSING_STYLE", "auto")

    settings = Settings(config_dir=tmp_path)

    assert settings.s3_bucket == "env-bucket"
    assert settings.s3_region == "ap-test-2"
    assert settings.s3_addressing_style == "auto"


def test_init_kwargs_override_env_and_persisted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_operator_env(monkeypatch)
    _write_persisted(tmp_path, {"schema_version": 1, "s3_bucket": "file-bucket"})
    monkeypatch.setenv("DOSSIER_S3_BUCKET", "env-bucket")

    settings = Settings(config_dir=tmp_path, s3_bucket="init-bucket")

    assert settings.s3_bucket == "init-bucket"


def test_config_dir_env_locates_the_persisted_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_operator_env(monkeypatch)
    _write_persisted(tmp_path, {"schema_version": 1, "s3_bucket": "file-bucket"})
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(tmp_path))

    settings = Settings()

    assert settings.config_dir == tmp_path
    assert settings.s3_bucket == "file-bucket"


def test_blank_env_falls_through_to_the_persisted_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Present-but-blank env is absent for region/addressing/config_dir."""

    _clear_operator_env(monkeypatch)
    _write_persisted(
        tmp_path,
        {
            "schema_version": 1,
            "s3_bucket": "file-bucket",
            "s3_region": "eu-test-1",
            "s3_addressing_style": "virtual",
        },
    )
    monkeypatch.setenv("DOSSIER_S3_REGION", "  ")
    monkeypatch.setenv("DOSSIER_S3_ADDRESSING_STYLE", "")
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", "")

    settings = Settings(config_dir=tmp_path)

    assert settings.s3_region == "eu-test-1"  # persisted, not the default
    assert settings.s3_addressing_style == "virtual"
    assert settings.s3_bucket == "file-bucket"
    assert settings.config_dir == tmp_path  # init wins; blank env ignored


def test_blank_config_dir_env_is_the_default_never_cwd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_operator_env(monkeypatch)
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", "")

    settings = Settings()

    assert settings.config_dir == DEFAULT_CONFIG_DIR
    assert settings.config_dir != Path(".")


def test_bootstrap_fields_are_excluded_from_the_persisted_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)
    for variable in (
        "DOSSIER_DATABASE_URL",
        "DOSSIER_DATABASE_PASSWORD_FILE",
        "DOSSIER_MIGRATION_DATABASE_URL",
        "DOSSIER_VALKEY_URL",
        "DOSSIER_MODELS_DIR",
        "DOSSIER_STORAGE_CACHE_DIR",
        "DOSSIER_QUEUE_NAME",
        "DOSSIER_UI_DIR",
        "DOSSIER_FILMCRAFT_CLI_PATH",
        "DOSSIER_CONFIG_DIR",
    ):
        monkeypatch.delenv(variable, raising=False)
    _write_persisted(
        tmp_path,
        {
            "schema_version": 1,
            "database_url": "postgresql+psycopg://evil@evil:5432/evil",
            "migration_database_url": "postgresql+psycopg://evil@evil:5432/evil",
            "valkey_url": "redis://evil:6379/9",
            "models_dir": "/evil",
            "storage_cache_dir": "/evil",
            "queue_name": "evil",
            "ui_dir": "/evil",
            "filmcraft_cli_path": "/evil/cli",
            "config_dir": "/evil",
            "s3_bucket": "kept-bucket",
        },
    )

    settings = Settings(config_dir=tmp_path)

    assert settings.database_url == "postgresql+psycopg://dossier:dossier@localhost:5432/dossier"
    assert settings.migration_database_url is None
    assert settings.valkey_url == "redis://localhost:6379/0"
    assert settings.models_dir == Path("/data/models")
    assert settings.storage_cache_dir == Path("/data/workcache")
    assert settings.queue_name == "cpu"
    assert settings.ui_dir is None
    assert settings.filmcraft_cli_path == Path("/usr/local/bin/filmcraft-cli")
    assert settings.config_dir == tmp_path
    assert settings.s3_bucket == "kept-bucket"  # operator fields still land


def test_malformed_persisted_file_fails_closed_naming_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)
    path = tmp_path / PERSISTED_SETTINGS_FILENAME
    path.write_text('{"schema_version": 1, "s3_bucket": "SECRET-SENTINEL", ', encoding="utf-8")

    with pytest.raises(ValueError) as caught:
        Settings(config_dir=tmp_path)

    message = str(caught.value)
    assert str(path) in message
    assert "SECRET-SENTINEL" not in message


@pytest.mark.parametrize(
    "payload",
    [
        {"schema_version": 999, "s3_bucket": "b"},
        {"s3_bucket": "b"},  # schema_version missing entirely
        {"schema_version": "1", "s3_bucket": "b"},
        ["not", "an", "object"],
    ],
)
def test_persisted_file_with_wrong_schema_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: object
) -> None:
    _clear_operator_env(monkeypatch)
    _write_persisted(tmp_path, payload)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="settings\\.json"):
        Settings(config_dir=tmp_path)


def test_setup_complete_requires_the_completion_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)
    _write_persisted(
        tmp_path,
        {"schema_version": 1, "setup_completed_at": "2026-12-10T00:00:00Z", "s3_bucket": "b"},
    )
    settings = Settings(config_dir=tmp_path)
    assert settings.setup_complete is True

    _write_persisted(tmp_path, {"schema_version": 1, "setup_completed_at": "", "s3_bucket": "b"})
    assert Settings(config_dir=tmp_path).setup_complete is False

    _write_persisted(tmp_path, {"schema_version": 1, "s3_bucket": "b"})
    assert Settings(config_dir=tmp_path).setup_complete is False


def test_setup_mode_backend_s3_with_nothing_configured_imports(tmp_path: Path) -> None:
    settings = Settings(
        config_dir=tmp_path,
    )

    assert settings.setup_complete is False
    assert resolve_s3_config(settings).configured is False


def test_explicitly_broken_key_files_still_raise_without_leaking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)
    empty = tmp_path / "empty.txt"
    empty.write_text("SECRET-SENTINEL-VALUE\n", encoding="utf-8")
    empty.write_text("", encoding="utf-8")

    with pytest.raises(ValueError) as caught:
        Settings(
            config_dir=tmp_path,
            s3_access_key_file=tmp_path / "does-not-exist.txt",
            s3_secret_key_file=empty,
        )
    message = str(caught.value)
    assert "DOSSIER_S3_ACCESS_KEY_FILE" in message
    assert "DOSSIER_S3_SECRET_KEY_FILE" in message
    assert "SECRET-SENTINEL-VALUE" not in message


def test_no_dotenv_file_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_operator_env(monkeypatch)
    (tmp_path / ".env").write_text("DOSSIER_S3_BUCKET=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    settings = Settings(config_dir=tmp_path)

    assert settings.s3_bucket == ""


def test_migration_password_file_completes_the_migration_dsn(tmp_path: Path) -> None:
    secret = tmp_path / "postgres_password"
    secret.write_text("s3cret\n", encoding="utf-8")

    settings = Settings(
        database_url=PASSWORDLESS,
        migration_database_url="postgresql+psycopg://migrate@postgres:5432/dossier",
        database_password_file=secret,
    )

    assert settings.database_url == (
        "postgresql+psycopg://dossier:s3cret@postgres:5432/dossier"
    )
    assert settings.migration_database_url == (
        "postgresql+psycopg://migrate:s3cret@postgres:5432/dossier"
    )


def test_sync_url_uses_whichever_url_migrations_actually_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """app.checks and migrations share this resolution: migration URL when
    set (password completed by the file secret), else the app DSN."""
    from app import checks, config

    monkeypatch.delenv("DOSSIER_DATABASE_URL", raising=False)
    monkeypatch.delenv("DOSSIER_MIGRATION_DATABASE_URL", raising=False)
    secret = tmp_path / "postgres_password"
    secret.write_text("s3cret\n", encoding="utf-8")

    monkeypatch.setattr(
        config,
        "settings",
        Settings(
            database_url=PASSWORDLESS,
            migration_database_url="postgresql+psycopg://migrate@postgres:5432/dossier",
            database_password_file=secret,
        ),
    )
    assert checks._sync_url() == (  # noqa: SLF001 - the shared resolution seam
        "postgresql+psycopg://migrate:s3cret@postgres:5432/dossier"
    )

    monkeypatch.setattr(
        config,
        "settings",
        Settings(database_url=PASSWORDLESS, database_password_file=secret),
    )
    assert checks._sync_url() == (  # noqa: SLF001
        "postgresql+psycopg://dossier:s3cret@postgres:5432/dossier"
    )


def test_s3_addressing_style_defaults_validates_and_rejects_typos() -> None:
    assert Settings(s3_addressing_style="virtual").s3_addressing_style == "virtual"
    with pytest.raises(ValueError, match="s3_addressing_style"):
        Settings(s3_addressing_style="bogus")


def test_atomic_write_helper_round_trips_and_rejects_bootstrap_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_operator_env(monkeypatch)

    path = write_persisted_settings(
        tmp_path, {"s3_bucket": "written-bucket"}, setup_completed_at="2026-12-10T00:00:00Z"
    )

    assert path == tmp_path / PERSISTED_SETTINGS_FILENAME
    settings = Settings(config_dir=tmp_path)
    assert settings.s3_bucket == "written-bucket"
    assert settings.setup_complete is True

    with pytest.raises(ValueError, match="database_url"):
        write_persisted_settings(tmp_path, {"database_url": "postgresql://evil"})


def test_persisted_provider_rechecks_mtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_operator_env(monkeypatch)
    provider = PersistedSettingsProvider(tmp_path)
    assert provider.get() is None

    _write_persisted(tmp_path, {"schema_version": 1, "s3_bucket": "first"})
    first = provider.get()
    assert first is not None and first.values["s3_bucket"] == "first"
    assert provider.get() is first  # unchanged mtime/size: cached parse

    path = tmp_path / PERSISTED_SETTINGS_FILENAME
    _write_persisted(tmp_path, {"schema_version": 1, "s3_bucket": "second-bucket"})
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    second = provider.get()
    assert second is not None and second.values["s3_bucket"] == "second-bucket"
    assert second is not first


def test_export_openapi_imports_with_s3_backends_and_zero_configuration(
    tmp_path: Path,
) -> None:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("DOSSIER_S3_", "DOSSIER_STORAGE_"))
    }
    env.update(
        {
            "DOSSIER_CONFIG_DIR": str(tmp_path),
        }
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from tools.export_openapi import render_schema; "
            "print(json.loads(render_schema())['openapi'])",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()
