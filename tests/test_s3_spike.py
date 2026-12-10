"""S3 provider spike tests: offline harness proofs + gated real-endpoint tests.

No test without endpoint configuration talks to a network. The unit tests run
the harness against a hand-rolled boto3-shaped fake so orchestration, error
classification, secret scrubbing and cleanup are proven locally. The gated
integration tests mirror the ``test_asr.py`` real-model pattern: they skip
unless ``DOSSIER_S3_*`` env points at a real endpoint and boto3 is importable
(``uv run --with boto3 pytest tests/test_s3_spike.py``), and they clean up
every key they create.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import threading
import uuid
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from tools.spike_s3 import (
    FAIL,
    PASS,
    UNVERIFIED,
    SpikeConfig,
    SpikeConfigError,
    SpikeDependencyError,
    _Context,
    _is_not_found,
    _list_multipart_uploads,
    _list_versions,
    _probe_versioned_scratch_bucket,
    classify_range_beyond_eof,
    cleanup_prefix,
    create_client,
    error_detail,
    list_all_keys,
    load_config,
    main,
    run_spike,
    spike_env_missing,
)

_ACCESS_SENTINEL = "AKID-SENTINEL-VALUE"
_SECRET_SENTINEL = "SECRET-SENTINEL-VALUE"


class FakeClientError(Exception):
    def __init__(self, code: str, status: int, message: str) -> None:
        super().__init__(message)
        self.response: dict[str, Any] = {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


def _etag(data: bytes) -> str:
    return '"' + hashlib.md5(data, usedforsecurity=False).hexdigest() + '"'


class FakeS3Client:
    """Minimal boto3-shaped in-memory S3 honoring the spike's own probes."""

    def __init__(
        self,
        *,
        ignore_conditional: bool = False,
        enforce_min_part: bool = True,
        versioning_enabled: bool = True,
        bucket_accessible: bool = True,
        leak_secret_in_errors: str | None = None,
    ) -> None:
        self.ignore_conditional = ignore_conditional
        self.enforce_min_part = enforce_min_part
        self.versioning_enabled = versioning_enabled
        self.bucket_accessible = bucket_accessible
        self.leak_secret_in_errors = leak_secret_in_errors
        self._lock = threading.Lock()
        self.abort_calls: list[tuple[str, str]] = []
        self.bulk_error_keys: set[str] = set()
        self.objects: dict[str, bytes] = {}
        self.last_modified: dict[str, datetime] = {}
        # key -> [(version_id, data-or-None-for-delete-marker)]
        self.versions: dict[str, list[tuple[str, bytes | None]]] = {}
        self.uploads: dict[str, dict[str, Any]] = {}
        self._version_counter = 0
        self._upload_counter = 0

    def _check_bucket(self) -> None:
        if not self.bucket_accessible:
            hint = f" for {self.leak_secret_in_errors}" if self.leak_secret_in_errors else ""
            raise FakeClientError("AccessDenied", 403, f"denied{hint}")

    def _live(self, key: str) -> bytes | None:
        if self.versioning_enabled and self.versions.get(key):
            data = self.versions[key][-1][1]
            return data
        return self.objects.get(key)

    def _store(self, key: str, data: bytes) -> str:
        self.last_modified[key] = datetime.now(UTC)
        if self.versioning_enabled:
            self._version_counter += 1
            version_id = f"v{self._version_counter}"
            self.versions.setdefault(key, []).append((version_id, data))
            self.objects[key] = data
            return version_id
        self.objects[key] = data
        return "null"

    def head_bucket(self, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
        return {}

    def get_bucket_versioning(self, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
        return {"Status": "Enabled"} if self.versioning_enabled else {}

    def put_object(self, *, Key: str, Body: Any = b"", IfNoneMatch: str | None = None, **_: Any) -> dict[str, Any]:
        data = Body.read() if hasattr(Body, "read") else bytes(Body)
        with self._lock:
            self._check_bucket()
            if IfNoneMatch == "*" and not self.ignore_conditional and self._live(Key) is not None:
                raise FakeClientError("PreconditionFailed", 412, "key exists")
            version_id = self._store(Key, data)
        return {"ETag": _etag(data), "VersionId": version_id}

    def get_object(self, *, Key: str, Range: str | None = None, **_: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
            data = self._live(Key)
            if data is None:
                raise FakeClientError("NoSuchKey", 404, "no such key")
            if Range is None:
                return {"Body": BytesIO(data), "ContentLength": len(data)}
            spec = Range.removeprefix("bytes=")
            if spec.startswith("-"):
                count = int(spec[1:])
                body = data[-count:] if count else b""
                start = len(data) - len(body)
                return {
                    "Body": BytesIO(body), "ContentLength": len(body),
                    "ContentRange": f"bytes {start}-{len(data) - 1}/{len(data)}",
                }
            start_text, _, end_text = spec.partition("-")
            start, end = int(start_text), int(end_text)
            if start >= len(data):
                raise FakeClientError("InvalidRange", 416, "range beyond EOF")
            end = min(end, len(data) - 1)
            body = data[start:end + 1]
            return {
                "Body": BytesIO(body), "ContentLength": len(body),
                "ContentRange": f"bytes {start}-{end}/{len(data)}",
            }

    def head_object(self, *, Key: str, **_: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
            data = self._live(Key)
            if data is None:
                raise FakeClientError("404", 404, "not found")
            return {
                "ContentLength": len(data), "ETag": _etag(data),
                "LastModified": self.last_modified[Key],
            }

    def delete_object(self, *, Key: str, VersionId: str | None = None, **_: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
            if VersionId is not None:
                entries = self.versions.get(Key, [])
                self.versions[Key] = [e for e in entries if e[0] != VersionId]
                if not self.versions[Key]:
                    self.versions.pop(Key, None)
                    self.objects.pop(Key, None)
                    self.last_modified.pop(Key, None)
                elif self._live(Key) is not None:
                    self.objects[Key] = self._live(Key) or b""
                return {}
            if self.versioning_enabled:
                self._version_counter += 1
                self.versions.setdefault(Key, []).append((f"v{self._version_counter}", None))
                self.objects.pop(Key, None)
            else:
                self.objects.pop(Key, None)
                self.last_modified.pop(Key, None)
        return {}

    def delete_objects(self, *, Delete: dict[str, Any], **_: Any) -> dict[str, Any]:
        deleted, errors = [], []
        for item in Delete.get("Objects", []):
            if item["Key"] in self.bulk_error_keys:
                errors.append(
                    {"Key": item["Key"], "Code": "AccessDenied", "Message": "denied"}
                )
                continue
            self.delete_object(Key=item["Key"])
            deleted.append({"Key": item["Key"]})
        return {"Deleted": deleted, "Errors": errors}

    def list_objects_v2(self, *, Prefix: str = "", MaxKeys: int | None = None,
                        ContinuationToken: str | None = None, **_: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
            keys = sorted(
                k for k in set(self.objects) | set(self.versions)
                if k.startswith(Prefix) and self._live(k) is not None
            )
            size = MaxKeys or 1000
            offset = int(ContinuationToken or 0)
            page = keys[offset:offset + size]
            truncated = offset + size < len(keys)
            result: dict[str, Any] = {
                "Contents": [
                    {"Key": k, "Size": len(self._live(k) or b""),
                     "ETag": _etag(self._live(k) or b""),
                     "LastModified": self.last_modified.get(k)}
                    for k in page
                ],
                "IsTruncated": truncated,
            }
            if truncated:
                result["NextContinuationToken"] = str(offset + size)
            return result

    def list_object_versions(self, *, Prefix: str = "", **_: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
            versions, markers = [], []
            for key in sorted(self.versions):
                if not key.startswith(Prefix):
                    continue
                entries = self.versions[key]
                for index, (version_id, data) in enumerate(entries):
                    item = {
                        "Key": key, "VersionId": version_id,
                        "IsLatest": index == len(entries) - 1,
                        "LastModified": self.last_modified.get(key),
                    }
                    if data is None:
                        markers.append(item)
                    else:
                        versions.append({**item, "Size": len(data), "ETag": _etag(data)})
            return {"Versions": versions, "DeleteMarkers": markers, "IsTruncated": False}

    def create_multipart_upload(self, *, Key: str, **_: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
            self._upload_counter += 1
            upload_id = f"upload-{self._upload_counter}"
            self.uploads[upload_id] = {"Key": Key, "parts": {}}
        return {"UploadId": upload_id}

    def _upload(self, Key: str, UploadId: str) -> dict[str, Any]:
        upload = self.uploads.get(UploadId)
        if upload is None or upload["Key"] != Key:
            raise FakeClientError("NoSuchUpload", 404, "no such upload")
        return upload

    def upload_part(self, *, Key: str, UploadId: str, PartNumber: int, Body: Any, **_: Any) -> dict[str, Any]:
        data = Body.read() if hasattr(Body, "read") else bytes(Body)
        with self._lock:
            self._check_bucket()
            self._upload(Key, UploadId)["parts"][PartNumber] = data
        return {"ETag": _etag(data)}

    def complete_multipart_upload(self, *, Key: str, UploadId: str,
                                  MultipartUpload: dict[str, Any],
                                  IfNoneMatch: str | None = None, **_: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
            upload = self._upload(Key, UploadId)
            if IfNoneMatch == "*" and self._live(Key) is not None:
                # Rejected conditional complete: the upload stays alive
                # (the caller aborts it), the live object is untouched.
                raise FakeClientError("PreconditionFailed", 412, "key exists")
            ordered = sorted(MultipartUpload.get("Parts", []), key=lambda p: p["PartNumber"])
            if self.enforce_min_part:
                for part in ordered[:-1]:
                    if len(upload["parts"][part["PartNumber"]]) < 5 * 1024 * 1024:
                        raise FakeClientError("EntityTooSmall", 400, "part too small")
            data = b"".join(upload["parts"][p["PartNumber"]] for p in ordered)
            del self.uploads[UploadId]
            self._store(Key, data)
        return {"ETag": '"' + hashlib.md5(data, usedforsecurity=False).hexdigest()
                + f"-{len(ordered)}" + '"'}

    def abort_multipart_upload(self, *, Key: str, UploadId: str, **_: Any) -> dict[str, Any]:
        self.abort_calls.append((Key, UploadId))
        with self._lock:
            self._check_bucket()
            self._upload(Key, UploadId)
            del self.uploads[UploadId]
        return {}

    def list_multipart_uploads(self, *, Prefix: str = "", **_: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
            return {
                "Uploads": [
                    {"Key": u["Key"], "UploadId": uid, "Initiated": datetime.now(UTC)}
                    for uid, u in sorted(self.uploads.items())
                    if u["Key"].startswith(Prefix)
                ],
                "IsTruncated": False,
            }

    def copy_object(self, *, Key: str, CopySource: dict[str, Any], **_: Any) -> dict[str, Any]:
        with self._lock:
            self._check_bucket()
            data = self._live(str(CopySource["Key"]))
            if data is None:
                raise FakeClientError("NoSuchKey", 404, "no such source")
            self._store(Key, data)
        return {"CopyObjectResult": {"ETag": _etag(data)}}


def _probe(report: dict[str, Any], name: str) -> dict[str, Any]:
    return next(p for p in report["probes"] if p["probe"] == name)


def _base_env() -> dict[str, str]:
    return {
        "DOSSIER_S3_ENDPOINT_URL": "https://user:p4ss@s3.example.test:9000",
        "DOSSIER_S3_BUCKET": "spike-bucket",
        "DOSSIER_S3_REGION": "eu-test-1",
        "DOSSIER_S3_ACCESS_KEY_ID": _ACCESS_SENTINEL,
        "DOSSIER_S3_SECRET_ACCESS_KEY": _SECRET_SENTINEL,
    }


# ------------------------------------------------------------------ config


def test_missing_config_names_variables_without_values() -> None:
    env = {"DOSSIER_S3_ACCESS_KEY_ID": _ACCESS_SENTINEL}
    missing = spike_env_missing(env)
    assert "DOSSIER_S3_ENDPOINT_URL" in missing
    assert "DOSSIER_S3_BUCKET" in missing
    assert _ACCESS_SENTINEL not in json.dumps(missing)
    with pytest.raises(SpikeConfigError) as excinfo:
        load_config(env)
    assert _ACCESS_SENTINEL not in str(excinfo.value)


def test_config_from_files_strips_newlines_and_never_reprs_secrets(tmp_path: Path) -> None:
    access_file = tmp_path / "access.txt"
    secret_file = tmp_path / "secret.txt"
    access_file.write_text("AKID-FROM-FILE\n", encoding="utf-8")
    secret_file.write_text("SECRET-FROM-FILE\n", encoding="utf-8")
    env = {
        "DOSSIER_S3_ENDPOINT_URL": "https://user:p4ss@s3.example.test:9000",
        "DOSSIER_S3_BUCKET": "spike-bucket",
        "DOSSIER_S3_ACCESS_KEY_FILE": str(access_file),
        "DOSSIER_S3_SECRET_KEY_FILE": str(secret_file),
    }

    config = load_config(env)

    assert config.access_key == "AKID-FROM-FILE"
    assert config.secret_key == "SECRET-FROM-FILE"
    assert config.credential_source == "file"
    assert "SECRET-FROM-FILE" not in repr(config)
    public = config.public_dict()
    assert public["access_key_present"] is True
    assert "p4ss" not in json.dumps(public)  # endpoint userinfo stripped
    assert "SECRET-FROM-FILE" not in json.dumps(public)


def test_load_config_falls_back_to_the_persisted_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for variable in (
        "DOSSIER_S3_ENDPOINT_URL",
        "DOSSIER_S3_BUCKET",
        "DOSSIER_S3_REGION",
        "DOSSIER_S3_ADDRESSING_STYLE",
        "DOSSIER_S3_ACCESS_KEY_FILE",
        "DOSSIER_S3_SECRET_KEY_FILE",
        "DOSSIER_S3_ACCESS_KEY_ID",
        "DOSSIER_S3_SECRET_ACCESS_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
    ):
        monkeypatch.delenv(variable, raising=False)
    access_file = tmp_path / "access.txt"
    secret_file = tmp_path / "secret.txt"
    access_file.write_text("AKID-FROM-FILE\n", encoding="utf-8")
    secret_file.write_text("SECRET-FROM-FILE\n", encoding="utf-8")
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "s3_endpoint_url": "https://file.example.test:9000",
                "s3_bucket": "file-bucket",
                "s3_region": "eu-file-1",
                "s3_addressing_style": "virtual",
                "s3_access_key_file": str(access_file),
                "s3_secret_key_file": str(secret_file),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(tmp_path))

    config = load_config()

    assert config.endpoint_url == "https://file.example.test:9000"
    assert config.bucket == "file-bucket"
    assert config.region == "eu-file-1"
    assert config.addressing_style == "virtual"
    assert config.access_key == "AKID-FROM-FILE"

    # Env still wins over the persisted file (pre-setup override hatch).
    monkeypatch.setenv("DOSSIER_S3_BUCKET", "env-bucket")
    assert load_config().bucket == "env-bucket"


def test_versioned_bucket_env_is_parsed_as_name_only() -> None:
    assert load_config(_base_env()).versioned_bucket is None
    env = _base_env()
    env["DOSSIER_S3_VERSIONED_BUCKET"] = "scratch-bucket"
    config = load_config(env)
    assert config.versioned_bucket == "scratch-bucket"
    public = config.public_dict()
    assert public["versioned_bucket"] == "scratch-bucket"
    assert _SECRET_SENTINEL not in json.dumps(public)


def test_fake_complete_multipart_if_none_match_rejects_existing() -> None:
    fake = FakeS3Client()
    fake.put_object(Key="k", Body=b"original")
    uid = str(fake.create_multipart_upload(Key="k")["UploadId"])
    part = fake.upload_part(Key="k", UploadId=uid, PartNumber=1, Body=b"replacement")
    with pytest.raises(FakeClientError) as excinfo:
        fake.complete_multipart_upload(
            Key="k", UploadId=uid, IfNoneMatch="*",
            MultipartUpload={"Parts": [{"PartNumber": 1, "ETag": part["ETag"]}]},
        )
    assert excinfo.value.response["Error"]["Code"] == "PreconditionFailed"
    assert excinfo.value.response["ResponseMetadata"]["HTTPStatusCode"] == 412
    assert fake.get_object(Key="k")["Body"].read() == b"original"
    assert uid in fake.uploads  # rejected complete leaves the upload abortable


def test_create_client_without_boto3_is_a_clear_dependency_error() -> None:
    if importlib.util.find_spec("boto3") is not None:
        pytest.skip("boto3 is installed in this interpreter")
    with pytest.raises(SpikeDependencyError, match="boto3"):
        create_client(load_config(_base_env()))


def test_cli_without_config_reports_missing_and_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([], env={}) == 2
    out = capsys.readouterr().out
    assert "DOSSIER_S3_ENDPOINT_URL" in out
    assert "UNVERIFIED" in out


def test_cli_check_config_with_complete_env_needs_no_network(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--check-config"], env=_base_env()) == 0
    out = capsys.readouterr().out
    assert '"ready": true' in out
    assert _SECRET_SENTINEL not in out


# ------------------------------------------------------------------ fake runs


def test_fake_config_scratch_probe_passes_with_both_versions() -> None:
    """Offline PASS path for the scratch probe (fake config, fake client).

    The probe is invoked directly with a ``SpikeConfig`` naming a scratch
    bucket so the default-checksum probe's real-client branch is not in
    play; the fake is versioning-enabled, so both PUTs return VersionIds,
    both versions list, the marker is latest, conditional create against
    the marker wins, and cleanup leaves nothing behind.
    """

    fake = FakeS3Client(versioning_enabled=True)
    config = SpikeConfig(
        endpoint_url="https://s3.example.test:9000",
        bucket="spike-bucket",
        versioned_bucket="scratch-bucket",
        access_key=_ACCESS_SENTINEL,
        secret_key=_SECRET_SENTINEL,
    )
    ctx = _Context(
        client=fake,
        bucket="spike-bucket",
        prefix="spike-test/",
        secrets=config.secret_values,
        config=config,
        versioned_bucket=config.versioned_bucket,
    )

    status, detail = _probe_versioned_scratch_bucket(ctx)

    assert status == PASS
    assert detail["put_returns_version_id"] is True
    assert detail["object_versions_listed"] == 2
    assert detail["delete_markers_listed"] == 1
    assert detail["conditional_against_delete_marker"] == "success"
    assert detail["cleanup"]["versions_remaining"] == 0
    assert fake.versions == {}
    assert fake.objects == {}


def test_fake_versioning_off_delete_erases() -> None:
    fake = FakeS3Client(versioning_enabled=False)
    report = run_spike(fake, bucket="spike-bucket", pagination_keys=2)

    probe = _probe(report, "versioned_delete_marker")
    assert probe["status"] == PASS
    assert probe["detail"]["mode"] == "versioning_not_enabled_erase_check"
    assert probe["detail"]["readable_after_delete"] is False
    assert probe["detail"]["version_entries_after_delete"] == 0


def test_fake_run_passes_and_cleans_everything() -> None:
    fake = FakeS3Client()
    report = run_spike(
        fake, bucket="spike-bucket", pagination_keys=5,
        secrets=(_ACCESS_SENTINEL, _SECRET_SENTINEL),
    )

    assert report["summary"][FAIL] == 0, json.dumps(report["probes"], indent=2, default=str)
    assert _probe(report, "conditional_create_if_none_match")["status"] == PASS
    assert _probe(report, "default_checksum_acceptance")["status"] == PASS
    assert _probe(report, "default_checksum_multipart")["status"] == PASS
    assert _probe(report, "conditional_write_concurrent_delete")["status"] == PASS
    assert _probe(report, "conditional_multipart_complete")["status"] == PASS
    assert _probe(report, "listing_pagination_after_deletes")["status"] == PASS
    assert _probe(report, "versioned_scratch_bucket")["status"] == UNVERIFIED
    assert _probe(report, "versioned_delete_marker")["status"] == PASS
    range_probe = _probe(report, "range_get_and_head")
    assert range_probe["detail"]["beyond_eof"]["classification"] == "error_416_invalid_range"
    assert range_probe["detail"]["head"]["etag"]["note"].startswith("ETag is opaque")
    assert _probe(report, "cleanup")["status"] == PASS
    # Cleanup really happened in the fake store, not just in the report.
    assert fake.objects == {}
    assert fake.versions == {}
    assert fake.uploads == {}
    assert _SECRET_SENTINEL not in json.dumps(report, default=str)
    assert _ACCESS_SENTINEL not in json.dumps(report, default=str)


def test_fake_run_records_conditional_absence_but_continues() -> None:
    fake = FakeS3Client(ignore_conditional=True)
    report = run_spike(fake, bucket="spike-bucket", pagination_keys=5)

    conditional = _probe(report, "conditional_create_if_none_match")
    assert conditional["status"] == FAIL
    assert conditional["detail"]["overwrote_existing_key"] is True
    assert _probe(report, "basic_put_get_head_delete")["status"] == PASS
    assert _probe(report, "multipart_lifecycle")["status"] == PASS
    assert _probe(report, "cleanup")["status"] == PASS
    assert fake.objects == {} and fake.uploads == {}


def test_fake_unreachable_bucket_marks_rest_unverified_and_scrubs_secrets() -> None:
    fake = FakeS3Client(bucket_accessible=False, leak_secret_in_errors=_SECRET_SENTINEL)
    report = run_spike(
        fake, bucket="spike-bucket", pagination_keys=5, secrets=(_SECRET_SENTINEL,)
    )

    assert _probe(report, "bucket_access")["status"] == FAIL
    assert _probe(report, "basic_put_get_head_delete")["status"] == UNVERIFIED
    assert _SECRET_SENTINEL not in json.dumps(report, default=str)
    assert _SECRET_SENTINEL not in json.dumps(report, default=str).replace("<redacted>", "")


def test_error_detail_scrubs_url_userinfo_password() -> None:
    # The sentinel is NOT a configured secret: the provider echoed an
    # endpoint URL with embedded credentials, and the scrubber must still
    # remove the userinfo password while keeping the host readable.
    sentinel = "URL-PASSWORD-SENTINEL"
    message = f"connect failed for https://svc:{sentinel}@s3.example.test:9000/bucket"
    exc = FakeClientError("AccessDenied", 403, message)

    detail = error_detail(exc, ())

    assert sentinel not in detail["message"]
    assert "s3.example.test" in detail["message"]
    assert "<redacted>" in detail["message"]


def test_list_all_keys_exhausts_pages_with_small_max_keys() -> None:
    fake = FakeS3Client()
    prefix = "spike-test/page/"
    expected = {f"{prefix}{i}.txt" for i in range(5)}
    for key in expected:
        fake.put_object(Key=key, Body=b"x")

    assert set(list_all_keys(fake, "bucket", prefix, max_keys=2)) == expected


def test_classify_range_beyond_eof_against_fake() -> None:
    fake = FakeS3Client()
    fake.put_object(Key="k", Body=b"0123456789ABCDEF")

    result = classify_range_beyond_eof(fake, "bucket", "k")

    assert result["classification"] == "error_416_invalid_range"
    assert result["http_status"] == 416


# ------------------------------------------------------- cleanup regressions


class _FinalListingFailsFake(FakeS3Client):
    """Cleanup's initial prefix listing succeeds; the verification one fails."""

    def __init__(self) -> None:
        super().__init__()
        self._prefix_listing_calls = 0

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("Prefix") == "spike-test/":
            self._prefix_listing_calls += 1
            if self._prefix_listing_calls >= 2:
                raise FakeClientError("InternalError", 500, "final listing exploded")
        return super().list_objects_v2(**kwargs)


class _MultipartListingFailsFake(FakeS3Client):
    def list_multipart_uploads(self, **kwargs: Any) -> dict[str, Any]:
        raise FakeClientError("InternalError", 500, "multipart listing exploded")


def test_cleanup_final_listing_failure_is_not_a_pass() -> None:
    report = run_spike(
        _FinalListingFailsFake(), bucket="spike-bucket", prefix="spike-test/",
        pagination_keys=5,
    )

    cleanup = _probe(report, "cleanup")
    assert cleanup["status"] == FAIL
    assert cleanup["detail"]["confirmed_empty"] is False
    assert cleanup["detail"]["remaining_keys"] is None
    assert any(
        "verify listing (objects)" in error for error in cleanup["detail"]["errors"]
    )
    assert report["summary"][FAIL] == 1  # only cleanup failed


def test_tracked_upload_aborted_by_real_key_when_listing_fails() -> None:
    fake = _MultipartListingFailsFake()
    fake.put_object(Key="spike-test/obj.txt", Body=b"x")
    real_key = "spike-test/real-key.bin"
    upload_id = str(fake.create_multipart_upload(Key=real_key)["UploadId"])
    fake.upload_part(Key=real_key, UploadId=upload_id, PartNumber=1, Body=b"part")

    detail = cleanup_prefix(
        fake, "bucket", "spike-test/", uploads={upload_id: real_key}
    )

    assert fake.abort_calls == [(real_key, upload_id)]
    assert detail["uploads_aborted"] == 1
    assert fake.uploads == {}
    # The abort worked, but emptiness is unconfirmed (listing still fails).
    assert detail["confirmed_empty"] is False
    assert any(
        "list multipart uploads" in error for error in detail["errors"]
    )


def test_bulk_delete_per_key_errors_surfaced_and_counted() -> None:
    fake = FakeS3Client(versioning_enabled=False)
    fake.bulk_error_keys = {"spike-test/bad.txt"}
    for key in ("spike-test/good.txt", "spike-test/bad.txt"):
        fake.put_object(Key=key, Body=b"x")

    detail = cleanup_prefix(fake, "bucket", "spike-test/")

    assert detail["objects_deleted"] == 2  # one bulk + one individual retry
    assert any(
        "bulk delete spike-test/bad.txt" in error for error in detail["errors"]
    )
    assert fake.objects == {}
    assert detail["confirmed_empty"] is True


# ------------------------------------------------------------------ real endpoint (opt-in)


def _s3_ready() -> bool:
    return not spike_env_missing() and importlib.util.find_spec("boto3") is not None


requires_real_s3 = pytest.mark.skipif(
    not _s3_ready(),
    reason=(
        "set DOSSIER_S3_ENDPOINT_URL, DOSSIER_S3_BUCKET and file/env "
        "credentials, and install boto3 (`uv run --with boto3 ...`)"
    ),
)


@pytest.fixture
def real_s3() -> Any:
    config = load_config()
    client = create_client(config)
    prefix = f"spike-{uuid.uuid4().hex}/"
    try:
        yield client, config.bucket, prefix
    finally:
        detail = cleanup_prefix(
            client, config.bucket, prefix, secrets=config.secret_values
        )
        assert detail["confirmed_empty"] is True, detail


def _assert_client_error(call: Any) -> dict[str, Any]:
    """The provider answered with a botocore-shaped error (404 code varies)."""
    try:
        call()
    except Exception as exc:  # noqa: BLE001 - gated test asserts the shape below
        response = getattr(exc, "response", None)
        assert isinstance(response, dict), f"not a client error: {exc!r}"
        return response
    raise AssertionError("expected a client error, got success")


@requires_real_s3
def test_real_basic_put_get_head_delete(real_s3: Any) -> None:
    client, bucket, prefix = real_s3
    key = prefix + "basic.txt"
    client.put_object(Bucket=bucket, Key=key, Body=b"spike")
    assert client.get_object(Bucket=bucket, Key=key)["Body"].read() == b"spike"
    assert client.head_object(Bucket=bucket, Key=key)["ContentLength"] == 5
    client.delete_object(Bucket=bucket, Key=key)
    # Provider-shaped 404; the exact code is recorded by the spike harness.
    _assert_client_error(lambda: client.head_object(Bucket=bucket, Key=key))


@requires_real_s3
def test_real_conditional_put_is_coherent(real_s3: Any) -> None:
    """Either rejection-with-preservation or documented overwrite absence."""
    client, bucket, prefix = real_s3
    key = prefix + "conditional.txt"
    client.put_object(Bucket=bucket, Key=key, Body=b"version-1", IfNoneMatch="*")
    try:
        client.put_object(Bucket=bucket, Key=key, Body=b"version-2", IfNoneMatch="*")
    except Exception:
        body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        assert body == b"version-1"  # rejected and preserved
    else:
        body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        assert body == b"version-2"  # documented absence: silently overwrote


@requires_real_s3
def test_real_multipart_invisible_until_complete_and_abort_discards(real_s3: Any) -> None:
    client, bucket, prefix = real_s3
    key = prefix + "multipart.bin"
    upload_id = client.create_multipart_upload(Bucket=bucket, Key=key)["UploadId"]
    part = client.upload_part(Bucket=bucket, Key=key, UploadId=upload_id, PartNumber=1, Body=b"part-one")
    _assert_client_error(lambda: client.head_object(Bucket=bucket, Key=key))
    listed = _list_multipart_uploads(client, bucket, prefix)
    assert any(u["UploadId"] == upload_id for u in listed)
    client.complete_multipart_upload(
        Bucket=bucket, Key=key, UploadId=upload_id,
        MultipartUpload={"Parts": [{"PartNumber": 1, "ETag": part["ETag"]}]},
    )
    assert client.get_object(Bucket=bucket, Key=key)["Body"].read() == b"part-one"

    abort_key = prefix + "multipart-abort.bin"
    abort_id = client.create_multipart_upload(Bucket=bucket, Key=abort_key)["UploadId"]
    client.upload_part(Bucket=bucket, Key=abort_key, UploadId=abort_id, PartNumber=1, Body=b"discard")
    client.abort_multipart_upload(Bucket=bucket, Key=abort_key, UploadId=abort_id)
    listed = _list_multipart_uploads(client, bucket, prefix)
    assert all(u["UploadId"] != abort_id for u in listed)
    _assert_client_error(lambda: client.head_object(Bucket=bucket, Key=abort_key))


@requires_real_s3
def test_real_listing_pagination_exhaustive(real_s3: Any) -> None:
    client, bucket, prefix = real_s3
    page_prefix = prefix + "page/"
    expected = {f"{page_prefix}{i}.txt" for i in range(5)}
    for key in expected:
        client.put_object(Bucket=bucket, Key=key, Body=b"x")
    assert set(list_all_keys(client, bucket, page_prefix, max_keys=2)) == expected


@requires_real_s3
def test_real_range_beyond_eof_shape_is_documented(real_s3: Any) -> None:
    client, bucket, prefix = real_s3
    client.put_object(Bucket=bucket, Key=prefix + "range.bin", Body=b"0123456789ABCDEF")
    result = classify_range_beyond_eof(client, bucket, prefix + "range.bin")
    assert result["classification"] in {
        "error_416_invalid_range", "empty_body", "clamped_body",
    }


@requires_real_s3
def test_real_default_checksum_client_is_accepted(real_s3: Any) -> None:
    """A botocore-default client (checksum knobs omitted) round-trips."""
    _client, bucket, prefix = real_s3
    config = load_config()
    default_client = create_client(config, checksum_mode=None)
    key = prefix + "default-checksum.bin"
    content = b"default-checksum-probe"
    default_client.put_object(Bucket=bucket, Key=key, Body=content)
    assert default_client.get_object(Bucket=bucket, Key=key)["Body"].read() == content
    assert default_client.head_object(Bucket=bucket, Key=key)["ContentLength"] == len(content)


@requires_real_s3
def test_real_conditional_write_under_concurrent_delete_is_coherent(real_s3: Any) -> None:
    """No silent overwrite after rejection, no lost update after success.

    A 409 (412 on some providers) from the conditional PUT is coherent;
    the graded property is that the final body matches the reported
    outcome (see the spike's conditional_write_concurrent_delete probe).
    """
    client, bucket, prefix = real_s3
    for index in range(4):
        key = f"{prefix}race/{index}.txt"
        client.put_object(Bucket=bucket, Key=key, Body=b"version-1")
        barrier = threading.Barrier(3)
        outcomes: dict[str, Any] = {}

        def _conditional(
            _barrier: threading.Barrier = barrier, _key: str = key,
            _outcomes: dict[str, Any] = outcomes,
        ) -> None:
            try:
                _barrier.wait(timeout=30)
                client.put_object(Bucket=bucket, Key=_key, Body=b"version-2", IfNoneMatch="*")
                _outcomes["conditional"] = ("success", None, None)
            except Exception as exc:  # noqa: BLE001 - classified by assertion below
                info = error_detail(exc)
                _outcomes["conditional"] = (
                    "error", info.get("code"), info.get("http_status"),
                )

        def _deleter(
            _barrier: threading.Barrier = barrier, _key: str = key,
            _outcomes: dict[str, Any] = outcomes,
        ) -> None:
            try:
                _barrier.wait(timeout=30)
                client.delete_object(Bucket=bucket, Key=_key)
                _outcomes["delete"] = ("success", None, None)
            except Exception as exc:  # noqa: BLE001 - classified by assertion below
                info = error_detail(exc)
                _outcomes["delete"] = (
                    "error", info.get("code"), info.get("http_status"),
                )

        threads = [threading.Thread(target=_conditional), threading.Thread(target=_deleter)]
        for thread in threads:
            thread.start()
        barrier.wait(timeout=30)
        for thread in threads:
            thread.join(timeout=60)
        # Mirror the probe: a thread that never recorded an outcome is an
        # incoherent "error/no_outcome", never a KeyError masking the race.
        cond = outcomes.get("conditional", ("error", "no_outcome", None))
        dele = outcomes.get("delete", ("error", "no_outcome", None))
        assert dele[0] == "success", outcomes
        try:
            final: bytes | None = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        except Exception as exc:
            info = error_detail(exc)
            assert _is_not_found(info), f"final GET errored (not absent): {info}"
            final = None
        if cond[0] == "success":
            assert final in (b"version-2", None)
        elif cond[2] == 409:
            # Rejected conditional + successful racing DELETE: the object
            # must be absent - a surviving version-1 means the delete was lost.
            assert final is None
        else:
            assert cond[2] == 412, outcomes
            assert final is None


@requires_real_s3
def test_real_pagination_after_deletes_is_exact(real_s3: Any) -> None:
    client, bucket, prefix = real_s3
    page_prefix = prefix + "page-after-delete/"
    keys = [f"{page_prefix}{i:02d}.txt" for i in range(25)]
    for key in keys:
        client.put_object(Bucket=bucket, Key=key, Body=b"x")
    deleted = keys[::3]
    client.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in deleted]})
    listed = list_all_keys(client, bucket, page_prefix, max_keys=7)
    assert set(listed) == set(keys) - set(deleted)
    assert len(listed) == len(set(listed))  # no duplicates


@requires_real_s3
@pytest.mark.skipif(
    not os.environ.get("DOSSIER_S3_VERSIONED_BUCKET"),
    reason="set DOSSIER_S3_VERSIONED_BUCKET to a versioning-Enabled throwaway bucket",
)
def test_real_versioned_scratch_bucket_delete_marker_and_conditional(real_s3: Any) -> None:
    """Delete marker is latest + unreadable; conditional create vs marker wins."""
    client, _bucket, prefix = real_s3
    scratch = load_config().versioned_bucket
    assert scratch
    assert client.get_bucket_versioning(Bucket=scratch).get("Status") == "Enabled"
    key = prefix + "versioned.txt"
    try:
        client.put_object(Bucket=scratch, Key=key, Body=b"version-1")
        client.delete_object(Bucket=scratch, Key=key)
        _assert_client_error(lambda: client.head_object(Bucket=scratch, Key=key))
        entries = _list_versions(client, scratch, key)
        markers = [
            m for m in entries
            if m.get("_kind") == "DeleteMarkers" and m.get("Key") == key
        ]
        assert markers and any(m.get("IsLatest") for m in markers)
        # Current version is a delete marker = no live object: create wins.
        client.put_object(Bucket=scratch, Key=key, Body=b"version-2", IfNoneMatch="*")
        assert client.get_object(Bucket=scratch, Key=key)["Body"].read() == b"version-2"
    finally:
        # Paginated VersionId cleanup across every page, then assert empty.
        for entry in _list_versions(client, scratch, prefix):
            client.delete_object(
                Bucket=scratch, Key=entry["Key"], VersionId=entry["VersionId"]
            )
        assert _list_versions(client, scratch, prefix) == []
