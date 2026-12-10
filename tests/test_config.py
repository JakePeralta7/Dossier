"""Settings that read the Postgres password from a file secret."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings

PASSWORDLESS = "postgresql+psycopg://dossier@postgres:5432/dossier"


def test_password_file_completes_the_dsn(tmp_path: Path) -> None:
    secret = tmp_path / "postgres_password"
    secret.write_text("s3cret\n", encoding="utf-8")

    settings = Settings(database_url=PASSWORDLESS, database_password_file=secret)

    assert settings.database_url == (
        "postgresql+psycopg://dossier:s3cret@postgres:5432/dossier"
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
    assert settings.filmcraft_data_dir == Path("/tmp/filmcraft")


def test_edit_is_a_configured_queue() -> None:
    assert "edit" in Settings(_env_file=None).queue_name_set


def test_edit_project_size_cap_default_and_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert Settings(_env_file=None).edit_max_project_bytes == 67_108_864

    monkeypatch.setenv("DOSSIER_EDIT_MAX_PROJECT_BYTES", "1024")
    assert Settings(_env_file=None).edit_max_project_bytes == 1024
