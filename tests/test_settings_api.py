"""Settings API tests: metadata, validation, secrets, revision, auth and setup gates.

All DB state lives in the disposable PostgreSQL test database; requests use the
shared test UoW override so mutations roll back with each test transaction.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy import text

from app.config import (
    BOOTSTRAP_ONLY_FIELDS,
    PERSISTED_ALL_FIELDS,
    PERSISTED_FIELDS,
    PERSISTED_SECRET_FIELDS,
    settings,
)
from app.core.auth import CSRF_HEADER, SESSION_COOKIE
from app.core.settings_crypto import decrypt_secret, encrypt_secret
from app.core.settings_registry import SETTING_FIELDS, SETTINGS_SECTIONS, etag_for_revision
from app.core.settings_runtime import reset_runtime_settings_state
from app.main import app
from app.repositories.unit_of_work import UnitOfWork
from app.services import setup as setup_service
from app.services.auth import AuthService
from tests.conftest import TEST_SETTINGS_KEY

ACCESS_SENTINEL = "AKIA-SETTINGS-API-ACCESS-SENTINEL"
SECRET_SENTINEL = "S3-SETTINGS-API-SECRET-SENTINEL"
DRAFT_SENTINEL = "S3-DRAFT-POSTED-SECRET-SENTINEL"
OIDC_SENTINEL = "OIDC-CLIENT-SECRET-SENTINEL"


@pytest.fixture(autouse=True)
async def clean_settings_tables(uow: UnitOfWork) -> AsyncIterator[None]:
    await uow.session.execute(text("DELETE FROM settings_values"))
    await uow.session.execute(text("DELETE FROM settings_secrets"))
    await uow.session.execute(
        text(
            "UPDATE settings_state SET "
            "setup_completed_at = '2026-01-01T00:00:00+00:00'::timestamptz, "
            "legacy_imported_at = '2026-01-01T00:00:00+00:00'::timestamptz, "
            "updated_by = 'test-clean', updated_at = now(), "
            "revision = revision + 1 WHERE id = 1"
        )
    )
    await uow.session.flush()
    reset_runtime_settings_state()
    yield


class FakeS3Client:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.head_bucket_calls: list[str] = []

    def head_bucket(self, *, Bucket: str) -> dict[str, Any]:
        self.head_bucket_calls.append(Bucket)
        if self.error is not None:
            raise self.error
        return {}


class FakeS3Error(Exception):
    def __init__(self, code: str, status: int) -> None:
        super().__init__(f"provider failure leaked {SECRET_SENTINEL}")
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


def _stub_probe(monkeypatch: pytest.MonkeyPatch, error: BaseException | None) -> FakeS3Client:
    fake = FakeS3Client(error)
    monkeypatch.setattr(setup_service, "build_s3_client", lambda **kwargs: fake)
    return fake


async def _get(client: AsyncClient, path: str = "/api/settings", **kwargs: Any):  # noqa: ANN202
    return await client.get(path, **kwargs)


async def _put(
    client: AsyncClient,
    revision: int | None,
    values: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
):  # noqa: ANN202
    body: dict[str, Any] = {"values": values}
    if revision is not None:
        body["revision"] = revision
    return await client.put("/api/settings", json=body, headers=headers or {})


def _assert_no_secrets_in(text: str, *values: str) -> None:
    for value in values:
        assert value not in text


def _error_fields(body: dict[str, Any]) -> dict[str, str]:
    """The canonical errors array as a field -> message map."""

    return {item["field"]: item["detail"] for item in body.get("errors") or []}


def _fields_by_key(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
    fields: dict[str, dict[str, Any]] = {}
    for section in body["sections"]:
        for group in section["groups"]:
            for field in group["fields"]:
                assert field["key"] not in fields
                fields[field["key"]] = field
    return fields


async def test_settings_registry_covers_every_persisted_field_with_accurate_metadata() -> None:
    keys = [
        field.key
        for section in SETTINGS_SECTIONS
        for group in section.groups
        for field in group.fields
    ]
    assert len(keys) == len(set(keys))
    assert set(keys) == PERSISTED_ALL_FIELDS
    assert {
        field.key: field
        for section in SETTINGS_SECTIONS
        for group in section.groups
        for field in group.fields
    } == SETTING_FIELDS
    assert len(PERSISTED_FIELDS) == 100
    assert len(PERSISTED_SECRET_FIELDS) == 3

    # Derived types, options and bounds match the Pydantic field definitions.
    assert SETTING_FIELDS["s3_access_key"].type == "secret"
    assert SETTING_FIELDS["s3_access_key"].secret is True
    assert SETTING_FIELDS["s3_access_key"].label
    assert SETTING_FIELDS["s3_access_key"].description
    assert SETTING_FIELDS["oidc_client_secret"].type == "secret"
    assert SETTING_FIELDS["oidc_enabled"].type == "bool"
    assert SETTING_FIELDS["datasets_dir"].type == "path"
    assert SETTING_FIELDS["face_model_path"].type == "path"
    assert SETTING_FIELDS["trusted_hosts"].type == "list"
    assert SETTING_FIELDS["oidc_allowed_groups"].type == "list"
    assert SETTING_FIELDS["match_floor"].type == "number"
    assert SETTING_FIELDS["match_floor"].min == pytest.approx(0.0)
    assert SETTING_FIELDS["match_floor"].max == pytest.approx(1.0)
    assert SETTING_FIELDS["jobs_ws_poll_s"].min == pytest.approx(0.1)
    assert SETTING_FIELDS["asd_aggregation"].type == "enum"
    assert SETTING_FIELDS["asd_aggregation"].options == ("max", "mean", "top_quartile", "median")
    assert SETTING_FIELDS["vad_backend"].options == ("silero", "energy")
    assert SETTING_FIELDS["asr_backend"].options == ("faster-whisper", "sherpa")
    assert SETTING_FIELDS["s3_addressing_style"].options == ("path", "virtual", "auto")

    # Startup-consumed fields need a worker restart; live-read fields do not.
    assert {key for key, field in SETTING_FIELDS.items() if field.restart_required} == {
        "models_dir",
        "filmcraft_expected_version",
        "queue_names",
    }
    for key in ("models_dir", "filmcraft_expected_version", "queue_names"):
        assert SETTING_FIELDS[key].restart_processes == ("worker",)
    for key in (
        "match_floor",
        "s3_endpoint_url",
        "s3_access_key",
        "oidc_enabled",
        "oidc_issuer_url",
        "cookie_secure",
        "trusted_hosts",
        "filmcraft_cli_path",
        "datasets_dir",
        "face_model_path",
    ):
        assert SETTING_FIELDS[key].restart_required is False
        assert SETTING_FIELDS[key].restart_processes == ()


async def test_get_settings_publishes_the_request_scoped_runtime(
    client: AsyncClient,
) -> None:
    response = await _get(client)

    assert response.status_code == 200, response.text
    runtime = app.state.settings_runtime
    assert runtime.revision == response.json()["revision"]
    assert runtime.setup_complete is True


async def test_get_settings_shape_metadata_values_revision_and_etag(
    client: AsyncClient,
) -> None:
    response = await _get(client)

    assert response.status_code == 200, response.text
    body = response.json()
    assert isinstance(body["revision"], int) and body["revision"] >= 0
    assert body["etag"] == etag_for_revision(body["revision"])
    assert response.headers["etag"] == body["etag"]
    assert body["s3_access_key_configured"] is False
    assert body["s3_secret_key_configured"] is False
    assert body["oidc_client_secret_configured"] is False
    assert body["secret_errors"] == {}
    assert body["values"].keys() >= PERSISTED_FIELDS
    for secret_key in PERSISTED_SECRET_FIELDS:
        assert secret_key not in body["values"]
        assert body["values"][f"{secret_key}_configured"] is False

    # Read-only deployment facts: paths/endpoints/presence, never secrets.
    facts = {fact["key"]: fact for fact in body["bootstrap"]}
    assert {
        "env",
        "api_bind",
        "database",
        "valkey",
        "config_dir",
        "queue_name",
        "worker_max_jobs",
        "settings_key",
        "database_password_file",
        "migration_database_url",
        "editor_token_secret",
    } <= set(facts)
    assert facts["env"]["value"] in {"dev", "prod"}
    assert "://" not in facts["database"]["value"]
    assert "@" not in facts["database"]["value"]
    assert facts["settings_key"]["value"] is None
    assert facts["settings_key"]["configured"] is True
    assert facts["database_password_file"]["value"] is None
    for fact in facts.values():
        assert fact["label"]

    section_ids = [section["id"] for section in body["sections"]]
    assert section_ids == ["storage", "matching", "authentication", "processing", "jobs"]
    for section in body["sections"]:
        assert section["label"] and section["description"]
        assert section["groups"]
        for group in section["groups"]:
            assert group["id"] and group["label"] and group["description"]
            assert group["fields"]

    fields = _fields_by_key(body)
    assert set(fields) == PERSISTED_ALL_FIELDS
    for key, field in fields.items():
        assert field["key"] == key
        assert field["label"] and field["description"]
        assert field["type"] in {
            "string",
            "path",
            "bool",
            "number",
            "list",
            "enum",
            "secret",
        }
        assert set(field) >= {
            "key",
            "label",
            "description",
            "type",
            "options",
            "min",
            "max",
            "secret",
            "restart_required",
            "restart_processes",
            "configured",
        }
        assert isinstance(field["secret"], bool)
        assert isinstance(field["restart_required"], bool)
        assert (
            isinstance(field["configured"], bool)
            if field["secret"]
            else field["configured"] is None
        )

    # Values are effective defaults (paths as strings, lists as lists).
    assert body["values"]["match_floor"] == pytest.approx(0.65)
    assert body["values"]["include_asd"] is True
    assert body["values"]["trusted_hosts"] == [
        "localhost",
        "127.0.0.1",
        "::1",
        "testserver",
        "test",
    ]
    assert isinstance(body["values"]["datasets_dir"], str)
    assert isinstance(body["values"]["face_model_path"], str)
    assert body["values"]["oidc_allowed_groups"] == []

    assert fields["models_dir"]["restart_required"] is True
    assert fields["models_dir"]["restart_processes"] == ["worker"]
    assert fields["match_floor"]["restart_required"] is False
    assert fields["s3_access_key"]["secret"] is True
    assert fields["s3_access_key"]["configured"] is False


async def test_get_settings_exposes_additive_group_and_field_metadata(
    client: AsyncClient,
) -> None:
    response = await _get(client)

    assert response.status_code == 200, response.text
    body = response.json()
    # Additive only: the pre-existing envelope and values are unchanged.
    assert {"revision", "etag", "sections", "values", "bootstrap"} <= set(body)
    assert body["values"].keys() >= PERSISTED_FIELDS

    sections = {section["id"]: section for section in body["sections"]}
    assert set(sections) == {section.id for section in SETTINGS_SECTIONS}
    for section_id, section in sections.items():
        assert section["anchor"] == f"settings-{section_id}"
        for group in section["groups"]:
            assert group["anchor"] == f"settings-{section_id}-{group['id']}"
            assert group["fields"]
            for item in group["fields"]:
                assert "default" in item

    groups = {group["id"]: group for section in body["sections"] for group in section["groups"]}
    provider = groups["oidc_provider"]
    assert provider["visible_when"] == {"oidc_enabled": "true"}
    assert provider["advanced"] is False
    assert groups["models"]["advanced"] is True
    assert groups["s3"]["advanced"] is False

    fields = {item["key"]: item for group in groups.values() for item in group["fields"]}
    assert fields["oidc_issuer_url"]["default"] == ""
    assert fields["match_floor"]["default"] == 0.65
    assert fields["oidc_allowed_groups"]["default"] == []
    # Path defaults are host-independent POSIX strings, never Windows separators.
    assert "\\" not in fields["models_dir"]["default"]
    # Secret defaults are never exposed as values.
    for secret_key in PERSISTED_SECRET_FIELDS:
        assert fields[secret_key]["default"] is None


async def test_put_partial_update_normalizes_values_and_bumps_revision(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    before = (await _get(client)).json()
    revision = before["revision"]

    updated = await _put(
        client,
        revision,
        {
            "match_floor": 0.71,
            "include_asd": False,
            "trusted_hosts": "nas.example.test, app.example.test:8000",
            "asd_aggregation": "median",
            "datasets_dir": "/srv/datasets",
            "face_embed_backend": "",
            "oidc_allowed_groups": [" admins ", "", "reviewers"],
            "upload_max_files": 50,
            "job_cancel_timeout_s": 2.5,
            "face_match_floor": None,
        },
    )

    assert updated.status_code == 200, updated.text
    body = updated.json()
    assert body["revision"] == revision + 1
    assert body["etag"] == etag_for_revision(revision + 1)
    assert updated.headers["etag"] == body["etag"]
    assert body["restart_required"] == []
    assert body["updated_by"] == "local"
    assert body["updated_at"]
    values = body["values"]
    assert values["match_floor"] == pytest.approx(0.71)
    assert values["include_asd"] is False
    assert values["trusted_hosts"] == ["nas.example.test", "app.example.test:8000"]
    assert values["asd_aggregation"] == "median"
    assert values["datasets_dir"] == str(Path("/srv/datasets"))
    assert values["face_embed_backend"] is None
    assert values["oidc_allowed_groups"] == ["admins", "reviewers"]
    assert values["upload_max_files"] == 50
    assert values["job_cancel_timeout_s"] == pytest.approx(2.5)
    assert values["face_match_floor"] is None
    # Untouched fields remain at their effective defaults.
    assert values["s3_bucket"] == ""
    assert values["lock_ttl_ms"] == 300_000

    row = (
        await uow.session.execute(
            text("SELECT value, updated_by FROM settings_values WHERE key = 'match_floor'")
        )
    ).one()
    assert row[0] == pytest.approx(0.71)
    assert row[1] == "local"
    state = (
        await uow.session.execute(text("SELECT updated_by FROM settings_state WHERE id = 1"))
    ).one()
    assert state[0] == "local"

    # Subsequent GET returns the persisted revision/etag/values.
    fetched = (await _get(client)).json()
    assert fetched["revision"] == body["revision"]
    assert fetched["etag"] == body["etag"]
    assert fetched["values"]["match_floor"] == pytest.approx(0.71)

    # Partial update via If-Match header only keeps other stored values.
    followed = await client.put(
        "/api/settings",
        json={"values": {"match_floor": 0.6}},
        headers={"If-Match": fetched["etag"]},
    )
    assert followed.status_code == 200, followed.text
    followed_body = followed.json()
    assert followed_body["revision"] == body["revision"] + 1
    assert followed_body["values"]["match_floor"] == pytest.approx(0.6)
    assert followed_body["values"]["include_asd"] is False


async def test_put_accepts_every_persisted_field_in_one_atomic_update(
    client: AsyncClient,
) -> None:
    before = (await _get(client)).json()
    values: dict[str, Any] = {name: before["values"][name] for name in PERSISTED_FIELDS}
    values.update(
        {
            "match_floor": 0.7,
            "trusted_hosts": ["localhost", "app.example.test"],
            "asd_aggregation": "top_quartile",
            "datasets_dir": "/srv/all-fields/datasets",
            "s3_access_key": ACCESS_SENTINEL,
            "s3_secret_key": SECRET_SENTINEL,
            "oidc_client_secret": OIDC_SENTINEL,
        }
    )
    response = await _put(client, before["revision"], values)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["revision"] == before["revision"] + 1
    for name in PERSISTED_FIELDS:
        assert name in body["values"]
    for name in PERSISTED_SECRET_FIELDS:
        assert name not in body["values"]
    assert body["values"]["match_floor"] == pytest.approx(0.7)
    assert body["values"]["trusted_hosts"] == ["localhost", "app.example.test"]
    assert body["values"]["asd_aggregation"] == "top_quartile"
    assert body["values"]["datasets_dir"] == str(Path("/srv/all-fields/datasets"))
    assert body["s3_access_key_configured"] is True
    assert body["s3_secret_key_configured"] is True
    assert body["oidc_client_secret_configured"] is True
    _assert_no_secrets_in(response.text, ACCESS_SENTINEL, SECRET_SENTINEL, OIDC_SENTINEL)


async def test_put_rejects_unknown_bootstrap_and_read_only_keys(
    client: AsyncClient,
) -> None:
    revision = (await _get(client)).json()["revision"]
    for key in sorted(BOOTSTRAP_ONLY_FIELDS):
        sentinel = f"BOOTSTRAP-VALUE-NOT-ECHOED-{key}"
        response = await _put(client, revision, {key: sentinel})
        assert response.status_code == 422, (key, response.text)
        body = response.json()
        assert body["code"] == "ValidationError"
        fields = _error_fields(body)
        assert key in fields
        assert "bootstrap-only" in fields[key]
        assert sentinel not in response.text
        assert (await _get(client)).json()["revision"] == revision

    for key in ("not_a_setting", "s3_access_key_file", "setup_completed_at"):
        response = await _put(client, revision, {key: "value"})
        assert response.status_code == 422, (key, response.text)
        body = response.json()
        assert _error_fields(body)[key] == "unknown setting"
        assert (await _get(client)).json()["revision"] == revision


async def test_put_validation_merged_state_and_all_or_nothing(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    revision = (await _get(client)).json()["revision"]

    # Bounds/type/enum validation is field-keyed and value-free.
    invalid = await _put(
        client,
        revision,
        {"match_floor": 9.0, "upload_max_files": 5, "asd_aggregation": "bogus"},
    )
    assert invalid.status_code == 422, invalid.text
    fields = _error_fields(invalid.json())
    assert "match_floor" in fields
    assert "asd_aggregation" in fields
    assert "upload_max_files" not in fields
    assert "9.0" not in invalid.text
    assert "bogus" not in invalid.text
    current = (await _get(client)).json()
    assert current["revision"] == revision
    assert current["values"]["match_floor"] == pytest.approx(0.65)
    assert current["values"]["upload_max_files"] == 100

    bad_path = await _put(client, revision, {"datasets_dir": 123})
    assert bad_path.status_code == 422
    assert "datasets_dir" in _error_fields(bad_path.json())

    # Cross-field merged validation: lone TTL against stored heartbeat fails
    # atomically and never writes the accompanying valid field.
    pair = await _put(client, revision, {"lock_ttl_ms": 1000, "lock_heartbeat_s": 0.5})
    assert pair.status_code == 200, pair.text
    revision = pair.json()["revision"]
    lone = await _put(client, revision, {"lock_ttl_ms": 400, "match_floor": 0.99})
    assert lone.status_code == 422, lone.text
    assert "lock_heartbeat_s" in _error_fields(lone.json())
    current = (await _get(client)).json()
    assert current["revision"] == revision
    assert current["values"]["lock_ttl_ms"] == 1000
    assert current["values"]["lock_heartbeat_s"] == pytest.approx(0.5)
    assert current["values"]["match_floor"] == pytest.approx(0.65)

    # Invalid non-secret combined with a valid secret write stores nothing and
    # never leaks the secret sentinel.
    secret_too = await _put(
        client,
        revision,
        {"s3_secret_key": SECRET_SENTINEL, "match_floor": 42.0},
    )
    assert secret_too.status_code == 422, secret_too.text
    assert "match_floor" in _error_fields(secret_too.json())
    assert SECRET_SENTINEL not in secret_too.text
    secret_rows = (await uow.session.execute(text("SELECT key FROM settings_secrets"))).all()
    assert secret_rows == []
    assert (await _get(client)).json()["revision"] == revision

    # Nullable fields accept explicit null and clear to null in the view.
    nullable = await _put(
        client,
        revision,
        {"face_embed_backend": None, "vad_energy_fixed_db": None, "vad_model_path": None},
    )
    assert nullable.status_code == 200, nullable.text
    values = nullable.json()["values"]
    assert values["face_embed_backend"] is None
    assert values["vad_energy_fixed_db"] is None
    assert values["vad_model_path"] is None


async def test_put_precondition_revision_conflict_and_etag_headers(
    client: AsyncClient,
) -> None:
    before = (await _get(client)).json()
    revision = before["revision"]

    missing = await client.put("/api/settings", json={"values": {"match_floor": 0.7}})
    assert missing.status_code == 428, missing.text
    assert missing.json()["code"] == "PreconditionRequiredError"

    stale_revision = revision - 1 if revision > 0 else revision + 100
    stale = await _put(client, stale_revision, {"match_floor": 0.7})
    assert stale.status_code == 409, stale.text
    assert stale.json()["code"] == "settings_conflict"
    assert stale.json()["detail"] == "settings revision conflict"

    stale_header = await client.put(
        "/api/settings",
        json={"values": {"match_floor": 0.7}},
        headers={"If-Match": etag_for_revision(stale_revision)},
    )
    assert stale_header.status_code == 409, stale_header.text
    assert stale_header.json()["code"] == "settings_conflict"

    bad_header = await client.put(
        "/api/settings",
        json={"values": {"match_floor": 0.7}},
        headers={"If-Match": "not-an-etag"},
    )
    assert bad_header.status_code == 422, bad_header.text
    assert "If-Match" in _error_fields(bad_header.json())

    mismatch = await client.put(
        "/api/settings",
        json={"revision": revision, "values": {"match_floor": 0.7}},
        headers={"If-Match": etag_for_revision(revision + 5)},
    )
    assert mismatch.status_code == 422, mismatch.text
    assert "revision" in _error_fields(mismatch.json())

    rejected = (await _get(client)).json()
    assert rejected["revision"] == revision
    assert rejected["values"]["match_floor"] == pytest.approx(0.65)

    # Both matching body revision and If-Match succeeds and bumps revision.
    accepted = await client.put(
        "/api/settings",
        json={"revision": revision, "values": {"match_floor": 0.7}},
        headers={"If-Match": before["etag"]},
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["revision"] == revision + 1
    assert accepted.headers["etag"] == etag_for_revision(revision + 1)

    # Bare numeric If-Match is accepted too.
    accepted_bare = await client.put(
        "/api/settings",
        json={"values": {"match_floor": 0.72}},
        headers={"If-Match": str(revision + 1)},
    )
    assert accepted_bare.status_code == 200, accepted_bare.text
    assert accepted_bare.json()["revision"] == revision + 2

    # The expected_revision body alias is accepted for client compatibility.
    accepted_alias = await client.put(
        "/api/settings",
        json={"expected_revision": revision + 2, "values": {"match_floor": 0.73}},
    )
    assert accepted_alias.status_code == 200, accepted_alias.text
    assert accepted_alias.json()["revision"] == revision + 3


async def test_secret_set_keep_replace_clear_encryption_and_no_leaks(
    client: AsyncClient, uow: UnitOfWork, caplog: pytest.LogCaptureFixture
) -> None:
    settings_logger = logging.getLogger("dossier.settings")
    was_disabled = settings_logger.disabled
    settings_logger.disabled = False
    try:
        with caplog.at_level(logging.INFO, logger="dossier.settings"):
            revision = (await _get(client)).json()["revision"]
            seeded = await _put(
                client,
                revision,
                {
                    "s3_access_key": ACCESS_SENTINEL,
                    "s3_secret_key": SECRET_SENTINEL,
                    "oidc_client_secret": OIDC_SENTINEL,
                },
            )
            assert seeded.status_code == 200, seeded.text
            seeded_body = seeded.json()
            assert seeded_body["revision"] == revision + 1
            assert seeded_body["s3_access_key_configured"] is True
            assert seeded_body["s3_secret_key_configured"] is True
            assert seeded_body["oidc_client_secret_configured"] is True
            fields = _fields_by_key(seeded_body)
            assert fields["s3_access_key"]["configured"] is True
            assert fields["oidc_client_secret"]["configured"] is True
            assert seeded_body["values"].keys() >= PERSISTED_FIELDS
            assert seeded_body["values"]["s3_access_key_configured"] is True
            assert seeded_body["values"]["s3_secret_key_configured"] is True
            assert seeded_body["values"]["oidc_client_secret_configured"] is True
            _assert_no_secrets_in(seeded.text, ACCESS_SENTINEL, SECRET_SENTINEL, OIDC_SENTINEL)

            rows = (
                await uow.session.execute(text("SELECT key, ciphertext FROM settings_secrets"))
            ).all()
            ciphertexts = {str(key): str(ciphertext) for key, ciphertext in rows}
            assert set(ciphertexts) == {
                "s3_access_key",
                "s3_secret_key",
                "oidc_client_secret",
            }
            assert ACCESS_SENTINEL not in ciphertexts["s3_access_key"]
            assert SECRET_SENTINEL not in ciphertexts["s3_secret_key"]
            assert OIDC_SENTINEL not in ciphertexts["oidc_client_secret"]
            assert decrypt_secret(settings.settings_key, ciphertexts["s3_access_key"]) == (
                ACCESS_SENTINEL
            )
            assert decrypt_secret(settings.settings_key, ciphertexts["s3_secret_key"]) == (
                SECRET_SENTINEL
            )
            assert decrypt_secret(settings.settings_key, ciphertexts["oidc_client_secret"]) == (
                OIDC_SENTINEL
            )
            value_rows = (await uow.session.execute(text("SELECT key FROM settings_values"))).all()
            stored_value_keys = {str(row[0]) for row in value_rows}
            assert not (stored_value_keys & PERSISTED_SECRET_FIELDS)

            # Omitted and blank secrets keep the stored ciphertext unchanged.
            kept = await _put(
                client,
                seeded_body["revision"],
                {"s3_access_key": "", "s3_secret_key": "   ", "match_floor": 0.69},
            )
            assert kept.status_code == 200, kept.text
            kept_body = kept.json()
            assert kept_body["revision"] == seeded_body["revision"] + 1
            assert kept_body["s3_access_key_configured"] is True
            assert kept_body["s3_secret_key_configured"] is True
            assert kept_body["oidc_client_secret_configured"] is True
            rows_after_keep = (
                await uow.session.execute(text("SELECT key, ciphertext FROM settings_secrets"))
            ).all()
            kept_ciphertexts = {str(key): str(ciphertext) for key, ciphertext in rows_after_keep}
            assert kept_ciphertexts == ciphertexts
            _assert_no_secrets_in(kept.text, ACCESS_SENTINEL, SECRET_SENTINEL, OIDC_SENTINEL)

            # Non-empty string replaces one secret; others stay configured.
            replaced = await _put(
                client,
                kept_body["revision"],
                {"s3_access_key": "AKIA-REPLACED-SENTINEL"},
            )
            assert replaced.status_code == 200, replaced.text
            replaced_body = replaced.json()
            assert replaced_body["s3_access_key_configured"] is True
            assert replaced_body["s3_secret_key_configured"] is True
            assert "AKIA-REPLACED-SENTINEL" not in replaced.text
            row = (
                await uow.session.execute(
                    text("SELECT ciphertext FROM settings_secrets WHERE key = 's3_access_key'")
                )
            ).one()
            assert str(row[0]) != ciphertexts["s3_access_key"]
            assert decrypt_secret(settings.settings_key, str(row[0])) == "AKIA-REPLACED-SENTINEL"
            assert settings.s3_access_key.get_secret_value() == "AKIA-REPLACED-SENTINEL"

            # Explicit null clears a secret and removes its row.
            cleared = await _put(
                client,
                replaced_body["revision"],
                {"s3_access_key": None, "oidc_client_secret": None},
            )
            assert cleared.status_code == 200, cleared.text
            cleared_body = cleared.json()
            assert cleared_body["s3_access_key_configured"] is False
            assert cleared_body["oidc_client_secret_configured"] is False
            assert cleared_body["s3_secret_key_configured"] is True
            assert cleared_body["secret_errors"] == {}
            remaining = (await uow.session.execute(text("SELECT key FROM settings_secrets"))).all()
            assert {str(row[0]) for row in remaining} == {"s3_secret_key"}
            assert settings.s3_access_key.get_secret_value() == ""
            assert settings.oidc_client_secret.get_secret_value() == ""
            _assert_no_secrets_in(cleared.text, ACCESS_SENTINEL, OIDC_SENTINEL)

            # Invalid secret type is rejected field-keyed without echo.
            bad_secret = await _put(
                client,
                cleared_body["revision"],
                {"s3_access_key": 12345},
            )
            assert bad_secret.status_code == 422, bad_secret.text
            assert "s3_access_key" in _error_fields(bad_secret.json())
            assert "12345" not in bad_secret.text
            assert (await _get(client)).json()["revision"] == cleared_body["revision"]
    finally:
        settings_logger.disabled = was_disabled

    for value in (
        ACCESS_SENTINEL,
        SECRET_SENTINEL,
        OIDC_SENTINEL,
        "AKIA-REPLACED-SENTINEL",
    ):
        assert value not in caplog.text


async def test_missing_settings_key_allows_non_secret_writes_and_fails_secret_writes_closed(
    client: AsyncClient, uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = (await _get(client)).json()["revision"]
    monkeypatch.setattr(settings, "settings_key", SecretStr(""))

    failed = await _put(
        client,
        revision,
        {"s3_access_key": ACCESS_SENTINEL, "match_floor": 0.7},
    )
    assert failed.status_code == 503, failed.text
    assert failed.json()["code"] == "settings_key_missing"
    assert ACCESS_SENTINEL not in failed.text
    rows = (await uow.session.execute(text("SELECT key FROM settings_secrets"))).all()
    assert rows == []
    current = (await _get(client)).json()
    assert current["revision"] == revision
    assert current["values"]["match_floor"] == pytest.approx(0.65)

    # Non-secret settings remain writable without the key.
    ok = await _put(client, revision, {"match_floor": 0.7})
    assert ok.status_code == 200, ok.text

    # Stored secrets that cannot be decrypted report configured + coded
    # secret_errors without plaintext/ciphertext/secret values.
    ciphertext = encrypt_secret(TEST_SETTINGS_KEY, SECRET_SENTINEL)
    await uow.session.execute(
        text(
            "INSERT INTO settings_secrets (key, ciphertext, updated_by) "
            "VALUES ('s3_secret_key', :ciphertext, 'test')"
        ),
        {"ciphertext": ciphertext},
    )
    await uow.session.execute(
        text("UPDATE settings_state SET revision = revision + 1 WHERE id = 1")
    )
    await uow.session.flush()
    reset_runtime_settings_state()

    read_back = await _get(client)
    assert read_back.status_code == 200, read_back.text
    read_body = read_back.json()
    assert read_body["s3_secret_key_configured"] is True
    assert read_body["secret_errors"] == {"s3_secret_key": "settings_key_missing"}
    _assert_no_secrets_in(read_back.text, SECRET_SENTINEL, ciphertext)


async def test_put_returns_restart_required_keys_accurately(
    client: AsyncClient,
) -> None:
    revision = (await _get(client)).json()["revision"]
    first = await _put(
        client,
        revision,
        {"models_dir": "/srv/models-new", "match_floor": 0.7},
    )
    assert first.status_code == 200, first.text
    first_body = first.json()
    assert first_body["restart_required"] == ["models_dir"]
    assert first_body["values"]["models_dir"] == str(Path("/srv/models-new"))
    assert first_body["values"]["face_model_path"].startswith(str(Path("/srv/models-new")))

    # Unchanged restart-required values do not report a restart.
    same = await _put(
        client,
        first_body["revision"],
        {"models_dir": "/srv/models-new", "match_floor": 0.71},
    )
    assert same.status_code == 200, same.text
    assert same.json()["restart_required"] == []

    version = await _put(
        client,
        same.json()["revision"],
        {"filmcraft_expected_version": "9.9.9"},
    )
    assert version.status_code == 200, version.text
    assert version.json()["restart_required"] == ["filmcraft_expected_version"]

    queues = await _put(
        client,
        version.json()["revision"],
        {"queue_names": "cpu,gpu:0"},
    )
    assert queues.status_code == 200, queues.text
    assert queues.json()["restart_required"] == ["queue_names"]

    live = await _put(
        client,
        queues.json()["revision"],
        {"cookie_secure": True, "s3_endpoint_url": "https://s3.example.test:9000"},
    )
    assert live.status_code == 200, live.text
    assert live.json()["restart_required"] == []


async def test_test_s3_draft_merges_stored_secrets_never_persists_or_echoes(
    client: AsyncClient, uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = (await _get(client)).json()["revision"]
    stored = await _put(
        client,
        revision,
        {
            "s3_endpoint_url": "https://stored-s3.example.test:9000",
            "s3_bucket": "stored-bucket",
            "s3_region": "eu-east-1",
            "s3_addressing_style": "virtual",
            "s3_access_key": ACCESS_SENTINEL,
            "s3_secret_key": SECRET_SENTINEL,
        },
    )
    assert stored.status_code == 200, stored.text
    stored_revision = stored.json()["revision"]

    captured: dict[str, Any] = {}
    fake = FakeS3Client()

    def builder(**kwargs: Any) -> FakeS3Client:
        captured.update(kwargs)
        return fake

    monkeypatch.setattr(setup_service, "build_s3_client", builder)

    draft = await client.post(
        "/api/settings/test-s3",
        json={
            "s3_endpoint_url": "draft-s3.example.test:9000",
            "s3_bucket": "draft-bucket",
            "s3_access_key": "",
            "s3_secret_key": DRAFT_SENTINEL,
        },
    )
    assert draft.status_code == 200, draft.text
    assert draft.json() == {"ok": True, "error_code": None}
    assert captured == {
        "endpoint_url": "http://draft-s3.example.test:9000",
        "region": "eu-east-1",
        "access_key": ACCESS_SENTINEL,
        "secret_key": DRAFT_SENTINEL,
        "addressing_style": "virtual",
    }
    assert fake.head_bucket_calls == ["draft-bucket"]
    _assert_no_secrets_in(draft.text, ACCESS_SENTINEL, SECRET_SENTINEL, DRAFT_SENTINEL)

    # Omitted/blank values fall back to the stored configuration and secrets.
    captured.clear()
    stored_probe = await client.post("/api/settings/test-s3", json={})
    assert stored_probe.status_code == 200, stored_probe.text
    assert stored_probe.json() == {"ok": True, "error_code": None}
    assert captured == {
        "endpoint_url": "https://stored-s3.example.test:9000",
        "region": "eu-east-1",
        "access_key": ACCESS_SENTINEL,
        "secret_key": SECRET_SENTINEL,
        "addressing_style": "virtual",
    }
    assert fake.head_bucket_calls[-1] == "stored-bucket"
    _assert_no_secrets_in(stored_probe.text, ACCESS_SENTINEL, SECRET_SENTINEL, DRAFT_SENTINEL)

    # Provider failures stay secret-free and classified.
    _stub_probe(monkeypatch, FakeS3Error("AccessDenied", 403))
    failed = await client.post(
        "/api/settings/test-s3",
        json={"s3_bucket": "draft-bucket"},
    )
    assert failed.status_code == 200, failed.text
    assert failed.json() == {"ok": False, "error_code": "access_denied"}
    _assert_no_secrets_in(failed.text, ACCESS_SENTINEL, SECRET_SENTINEL)

    # Invalid draft values are rejected before any probe and never echoed.
    bad = await client.post(
        "/api/settings/test-s3",
        json={"s3_endpoint_url": "http://user:pass-sentinel@host.example.test"},
    )
    assert bad.status_code == 422, bad.text
    assert "s3_endpoint_url" in _error_fields(bad.json())
    assert "pass-sentinel" not in bad.text

    # Nothing was persisted or applied by any draft probe.
    after = (await _get(client)).json()
    assert after["revision"] == stored_revision
    assert after["values"]["s3_endpoint_url"] == "https://stored-s3.example.test:9000"
    assert after["values"]["s3_bucket"] == "stored-bucket"
    assert settings.s3_bucket == "stored-bucket"
    assert settings.s3_access_key.get_secret_value() == ACCESS_SENTINEL
    assert settings.s3_secret_key.get_secret_value() == SECRET_SENTINEL
    stored_endpoint = (
        await uow.session.execute(
            text("SELECT value FROM settings_values WHERE key = 's3_endpoint_url'")
        )
    ).one()
    assert str(stored_endpoint[0]) == "https://stored-s3.example.test:9000"
    secret_rows = (await uow.session.execute(text("SELECT key FROM settings_secrets"))).all()
    assert {str(row[0]) for row in secret_rows} == {"s3_access_key", "s3_secret_key"}


async def test_test_s3_draft_not_configured_and_unreadable_secret(
    client: AsyncClient, uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_builder(**kwargs: Any) -> Any:
        raise AssertionError("builder must not run without credentials")

    monkeypatch.setattr(setup_service, "build_s3_client", forbidden_builder)
    response = await client.post("/api/settings/test-s3", json={})
    assert response.status_code == 200, response.text
    assert response.json() == {"ok": False, "error_code": "not_configured"}

    # Seed stored secrets, then simulate a missing settings key: blank draft
    # secrets fail closed with the coded 503 (posted secrets would replace).
    ciphertext_access = encrypt_secret(TEST_SETTINGS_KEY, ACCESS_SENTINEL)
    ciphertext_secret = encrypt_secret(TEST_SETTINGS_KEY, SECRET_SENTINEL)
    await uow.session.execute(
        text(
            "INSERT INTO settings_secrets (key, ciphertext, updated_by) VALUES "
            "('s3_access_key', :access, 'test'), ('s3_secret_key', :secret, 'test')"
        ),
        {"access": ciphertext_access, "secret": ciphertext_secret},
    )
    await uow.session.execute(
        text("UPDATE settings_state SET revision = revision + 1 WHERE id = 1")
    )
    await uow.session.flush()
    reset_runtime_settings_state()
    monkeypatch.setattr(settings, "settings_key", SecretStr(""))

    blocked = await client.post(
        "/api/settings/test-s3",
        json={
            "s3_endpoint_url": "https://s3.example.test:9000",
            "s3_bucket": "media-bucket",
        },
    )
    assert blocked.status_code == 503, blocked.text
    assert blocked.json()["code"] == "settings_key_missing"
    _assert_no_secrets_in(
        blocked.text, ACCESS_SENTINEL, SECRET_SENTINEL, ciphertext_access, ciphertext_secret
    )


@pytest.mark.slow
async def test_legacy_settings_get_endpoints_stay_compatible_with_shared_data(
    client: AsyncClient,
) -> None:
    revision = (await _get(client)).json()["revision"]
    updated = await _put(
        client,
        revision,
        {
            "s3_endpoint_url": "https://s3.example.test:9000",
            "s3_bucket": "media-bucket",
            "s3_region": "us-east-1",
            "s3_addressing_style": "path",
            "s3_access_key": ACCESS_SENTINEL,
            "s3_secret_key": SECRET_SENTINEL,
            "match_floor": 0.72,
            "include_asd": False,
            "queue_names": "cpu,gpu:0",
            "upload_max_files": 42,
        },
    )
    assert updated.status_code == 200, updated.text

    s3_response = await client.get("/api/settings/s3")
    assert s3_response.status_code == 200, s3_response.text
    s3_body = s3_response.json()
    assert set(s3_body) == {
        "setup_complete",
        "s3_configured",
        "s3_endpoint_url",
        "s3_bucket",
        "s3_region",
        "s3_addressing_style",
        "access_key_present",
        "secret_key_present",
        "models_state",
        "models_total",
        "models_done",
        "models_current",
        "models_error_code",
    }
    assert s3_body["setup_complete"] is True
    assert s3_body["s3_configured"] is True
    assert s3_body["s3_endpoint_url"] == "https://s3.example.test:9000"
    assert s3_body["s3_bucket"] == "media-bucket"
    assert s3_body["access_key_present"] is True
    assert s3_body["secret_key_present"] is True
    _assert_no_secrets_in(s3_response.text, ACCESS_SENTINEL, SECRET_SENTINEL)

    operator = await client.get("/api/settings/operator")
    assert operator.status_code == 200, operator.text
    operator_body = operator.json()
    assert operator_body["voice_floor"] == pytest.approx(0.72)
    assert operator_body["include_asd"] is False
    assert operator_body["queue_names"] == "cpu,gpu:0"
    assert operator_body["upload_max_files"] == 42
    _assert_no_secrets_in(operator.text, ACCESS_SENTINEL, SECRET_SENTINEL)


async def test_oidc_persisted_put_applies_live_and_gates_settings_with_csrf(
    client: AsyncClient,
    uow: UnitOfWork,
) -> None:
    # Default-off LAN mode: settings are readable/writable without auth/CSRF.
    initial = await _get(client)
    assert initial.status_code == 200
    initial_body = initial.json()
    revision = initial_body["revision"]

    enabled = await _put(
        client,
        revision,
        {
            "oidc_enabled": True,
            "oidc_issuer_url": "https://issuer.example.test",
            "oidc_client_id": "dossier-client",
            "oidc_redirect_uri": "https://app.example.test/api/auth/oidc/callback",
            "oidc_client_secret": OIDC_SENTINEL,
        },
    )
    assert enabled.status_code == 200, enabled.text
    enabled_body = enabled.json()
    assert enabled_body["restart_required"] == []
    assert enabled_body["oidc_client_secret_configured"] is True
    _assert_no_secrets_in(enabled.text, OIDC_SENTINEL)

    # The persisted OIDC change applies with no restart: protected paths now
    # require a session, while the session probe stays public.
    gated = await _get(client)
    assert gated.status_code == 401, gated.text
    assert gated.json()["code"] == "auth_required"
    gated_put = await _put(client, enabled_body["revision"], {"match_floor": 0.7})
    assert gated_put.status_code == 401, gated_put.text
    legacy = await client.get("/api/settings/s3")
    assert legacy.status_code == 401, legacy.text
    probe = await client.get("/api/auth/session")
    assert probe.status_code == 200
    assert probe.json() == {
        "auth_enabled": True,
        "authenticated": False,
        "user": None,
        "csrf_token": None,
    }

    login = await AuthService(uow).login_complete(
        "https://issuer.example.test",
        "subject-settings-api",
        {
            "email": "alice@example.test",
            "name": "Alice Example",
            "preferred_username": "alice",
        },
    )
    cookie = {"Cookie": f"{SESSION_COOKIE}={login.session_token}"}

    authed_get = await client.get("/api/settings", headers=cookie)
    assert authed_get.status_code == 200, authed_get.text
    authed_body = authed_get.json()
    assert authed_body["oidc_client_secret_configured"] is True
    _assert_no_secrets_in(authed_get.text, OIDC_SENTINEL)

    no_csrf = await _put(client, authed_body["revision"], {"match_floor": 0.7}, headers=cookie)
    assert no_csrf.status_code == 403, no_csrf.text
    assert no_csrf.json()["code"] == "csrf_invalid"
    wrong_csrf = await _put(
        client,
        authed_body["revision"],
        {"match_floor": 0.7},
        headers={**cookie, CSRF_HEADER: "wrong-token"},
    )
    assert wrong_csrf.status_code == 403, wrong_csrf.text
    assert wrong_csrf.json()["code"] == "csrf_invalid"

    saved = await _put(
        client,
        authed_body["revision"],
        {"match_floor": 0.68, "oidc_client_secret": ""},
        headers={**cookie, CSRF_HEADER: login.csrf_token},
    )
    assert saved.status_code == 200, saved.text
    saved_body = saved.json()
    assert saved_body["revision"] == authed_body["revision"] + 1
    assert saved_body["values"]["match_floor"] == pytest.approx(0.68)
    assert saved_body["oidc_client_secret_configured"] is True
    assert saved_body["updated_by"] == "alice"
    _assert_no_secrets_in(saved.text, OIDC_SENTINEL)

    # Legacy settings reads inherit the same session gate when auth is on.
    legacy_authed = await client.get("/api/settings/operator", headers=cookie)
    assert legacy_authed.status_code == 200, legacy_authed.text

    # Disabling OIDC via the authenticated CSRF-protected route restores the
    # default-off access model live.
    disabled = await _put(
        client,
        saved_body["revision"],
        {"oidc_enabled": False},
        headers={**cookie, CSRF_HEADER: login.csrf_token},
    )
    assert disabled.status_code == 200, disabled.text
    assert disabled.json()["restart_required"] == []
    open_again = await _get(client)
    assert open_again.status_code == 200, open_again.text
    open_put = await _put(client, open_again.json()["revision"], {"cookie_secure": True})
    assert open_put.status_code == 200, open_put.text


async def test_oidc_enabled_test_s3_requires_session_and_csrf(
    client: AsyncClient,
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = (await _get(client)).json()["revision"]
    enabled = await _put(
        client,
        revision,
        {
            "oidc_enabled": True,
            "oidc_issuer_url": "https://issuer.example.test",
            "oidc_client_id": "dossier-client",
            "oidc_redirect_uri": "https://app.example.test/api/auth/oidc/callback",
        },
    )
    assert enabled.status_code == 200, enabled.text
    revision = enabled.json()["revision"]
    from app.services.settings_store import SettingsStoreService

    await SettingsStoreService(uow, config=settings).update_settings(
        values={
            "s3_endpoint_url": "https://s3.example.test:9000",
            "s3_bucket": "media-bucket",
        },
        actor="test",
    )

    _stub_probe(monkeypatch, None)
    body = {
        "s3_endpoint_url": "https://s3.example.test:9000",
        "s3_bucket": "media-bucket",
        "s3_access_key": ACCESS_SENTINEL,
        "s3_secret_key": SECRET_SENTINEL,
    }
    unauth = await client.post("/api/settings/test-s3", json=body)
    assert unauth.status_code == 401, unauth.text
    assert unauth.json()["code"] == "auth_required"
    _assert_no_secrets_in(unauth.text, ACCESS_SENTINEL, SECRET_SENTINEL)

    login = await AuthService(uow).login_complete(
        "https://issuer.example.test",
        "subject-test-s3",
        {"email": "bob@example.test", "preferred_username": "bob"},
    )
    cookie = {"Cookie": f"{SESSION_COOKIE}={login.session_token}"}
    no_csrf = await client.post("/api/settings/test-s3", json=body, headers=cookie)
    assert no_csrf.status_code == 403, no_csrf.text
    assert no_csrf.json()["code"] == "csrf_invalid"
    ok = await client.post(
        "/api/settings/test-s3",
        json=body,
        headers={**cookie, CSRF_HEADER: login.csrf_token},
    )
    assert ok.status_code == 200, ok.text
    assert ok.json() == {"ok": True, "error_code": None}
    _assert_no_secrets_in(ok.text, ACCESS_SENTINEL, SECRET_SENTINEL)


async def test_oidc_enable_requires_issuer_client_and_redirect(
    client: AsyncClient,
    uow: UnitOfWork,
) -> None:
    initial = await _get(client)
    revision = initial.json()["revision"]

    rejected = await _put(client, revision, {"oidc_enabled": True})
    assert rejected.status_code == 422, rejected.text
    fields = _error_fields(rejected.json())
    assert set(fields) == {"oidc_issuer_url", "oidc_client_id", "oidc_redirect_uri"}
    assert all("required" in message for message in fields.values())

    # All-or-nothing: nothing was persisted and the revision did not move.
    unchanged = (await _get(client)).json()
    assert unchanged["revision"] == revision
    assert unchanged["values"]["oidc_enabled"] is False

    enabled = await _put(
        client,
        revision,
        {
            "oidc_enabled": True,
            "oidc_issuer_url": "https://issuer.example.test",
            "oidc_client_id": "dossier-client",
            "oidc_redirect_uri": "https://app.example.test/api/auth/oidc/callback",
        },
    )
    assert enabled.status_code == 200, enabled.text
    enabled_revision = enabled.json()["revision"]

    # Clearing a required field while enabled is rejected too (would lock out
    # every protected route, including this API).
    login = await AuthService(uow).login_complete(
        "https://issuer.example.test",
        "subject-oidc-required-validation",
        {"preferred_username": "alice"},
    )
    cleared = await _put(
        client,
        enabled_revision,
        {"oidc_issuer_url": ""},
        headers={
            "Cookie": f"{SESSION_COOKIE}={login.session_token}",
            CSRF_HEADER: login.csrf_token,
        },
    )
    assert cleared.status_code == 422, cleared.text
    assert set(_error_fields(cleared.json())) == {"oidc_issuer_url"}


async def test_oidc_misconfigured_enabled_fails_closed_live(
    client: AsyncClient,
    uow: UnitOfWork,
) -> None:
    # The settings API refuses to create this state (previous test), but a
    # legacy import or a direct store write can: the gate must fail closed.
    from app.services.settings_store import SettingsStoreService

    await SettingsStoreService(uow, config=settings).update_settings(
        values={
            "oidc_enabled": True,
            "oidc_issuer_url": "",
            "oidc_client_id": "",
            "oidc_redirect_uri": "",
        },
        actor="test",
    )
    blocked = await _get(client)
    assert blocked.status_code == 503, blocked.text
    assert blocked.json()["code"] == "auth_misconfigured"
    probe = await client.get("/api/auth/session")
    assert probe.status_code == 200
    assert probe.json()["auth_enabled"] is True
    assert probe.json()["authenticated"] is False


async def test_setup_guard_blocks_settings_routes_until_complete(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    await uow.session.execute(
        text("UPDATE settings_state SET setup_completed_at = NULL WHERE id = 1")
    )
    await uow.session.execute(
        text("UPDATE settings_state SET revision = revision + 1 WHERE id = 1")
    )
    await uow.session.flush()
    reset_runtime_settings_state()

    for method, path, kwargs in (
        ("GET", "/api/settings", {}),
        (
            "PUT",
            "/api/settings",
            {"json": {"revision": 0, "values": {"match_floor": 0.7}}},
        ),
        ("POST", "/api/settings/test-s3", {"json": {}}),
    ):
        response = await client.request(method, path, **kwargs)
        assert response.status_code == 503, (method, path, response.text)
        body = response.json()
        assert body["code"] == "setup_required"
        assert body["detail"] == "initial setup is required before the API is available"

    # Setup endpoints keep working pre-setup through the shared UoW override.
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost"
    ) as setup_client:
        status = await setup_client.get("/setup/status")
        assert status.status_code == 200, status.text
        assert status.json()["setup_complete"] is False

    await uow.session.execute(
        text(
            "UPDATE settings_state SET setup_completed_at = '2026-01-01T00:00:00+00:00' "
            "WHERE id = 1"
        )
    )
    await uow.session.execute(
        text("UPDATE settings_state SET revision = revision + 1 WHERE id = 1")
    )
    await uow.session.flush()
    reset_runtime_settings_state()
    ok = await _get(client)
    assert ok.status_code == 200, ok.text
