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
