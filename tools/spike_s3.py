"""Phase 0 S3 provider spike: verify provider-variable behaviors before use.

Standalone harness (stdlib + ``boto3`` for the spike only; boto3 is *not* an
app dependency in this task). It probes whatever endpoint is configured and
prints a structured capability report. A failed probe is a recorded result,
never a crash of the whole report; every object/upload created under a unique
``spike-<uuid>/`` prefix is cleaned up in a ``finally`` path.

Configuration comes from the environment:

- ``DOSSIER_S3_ENDPOINT_URL`` (required), ``DOSSIER_S3_BUCKET`` (required)
- ``DOSSIER_S3_REGION`` (optional, default ``us-east-1``)
- Credentials: file pair ``DOSSIER_S3_ACCESS_KEY_FILE`` /
  ``DOSSIER_S3_SECRET_KEY_FILE`` (preferred) or env pair
  ``DOSSIER_S3_ACCESS_KEY_ID`` / ``DOSSIER_S3_SECRET_ACCESS_KEY``
  (``AWS_*`` pair accepted as fallback)
- ``DOSSIER_S3_ADDRESSING_STYLE``: ``path`` (default), ``virtual`` or ``auto``
- ``DOSSIER_S3_VERSIONED_BUCKET`` (optional): a throwaway bucket with
  versioning *Enabled* for the delete-marker / conditional-vs-marker probe;
  unset leaves that probe UNVERIFIED

When run against the real process environment (no explicit env mapping),
values missing from the environment fall back to the persisted
``<DOSSIER_CONFIG_DIR>/settings.json`` operator file (schema version 1) -
the same env > persisted > defaults precedence as the app, so the spike
keeps working pre-setup via env override and post-setup via the wizard's
file. Explicit env mappings (tests, harnesses) are used verbatim.

Secret *values* are never printed; the report records only presence/source.

Exit codes: 0 = no FAIL probes, 1 = at least one FAIL, 2 = cannot run
(missing config or boto3 not installed)::

    uv run --with boto3 python tools/spike_s3.py [--format json]
    uv run --with boto3 python tools/spike_s3.py --check-config
    uv run --with boto3 python tools/spike_s3.py --pagination-keys 1005

The capability record for the last real run lives in ``docs/storage.md``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

PASS = "PASS"
FAIL = "FAIL"
UNVERIFIED = "UNVERIFIED"

_ENDPOINT_VAR = "DOSSIER_S3_ENDPOINT_URL"
_BUCKET_VAR = "DOSSIER_S3_BUCKET"
_REGION_VAR = "DOSSIER_S3_REGION"
_ACCESS_FILE_VAR = "DOSSIER_S3_ACCESS_KEY_FILE"
_SECRET_FILE_VAR = "DOSSIER_S3_SECRET_KEY_FILE"
_ACCESS_ENV_VAR = "DOSSIER_S3_ACCESS_KEY_ID"
_SECRET_ENV_VAR = "DOSSIER_S3_SECRET_ACCESS_KEY"
_ADDRESSING_VAR = "DOSSIER_S3_ADDRESSING_STYLE"
_VERSIONED_BUCKET_VAR = "DOSSIER_S3_VERSIONED_BUCKET"
_DEFAULT_REGION = "us-east-1"
_DEFAULT_ADDRESSING = "path"
_MIN_PART_BYTES = 5 * 1024 * 1024
_DEFAULT_PAGINATION_KEYS = 1005


class SpikeConfigError(ValueError):
    """Missing/invalid configuration (variable names only, never values)."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = tuple(problems)


class SpikeDependencyError(RuntimeError):
    """boto3 is not importable in this interpreter."""


class _ProbeFailure(Exception):
    def __init__(self, detail: dict[str, Any]) -> None:
        super().__init__(detail.get("message", "probe failed"))
        self.detail = detail


@dataclass(frozen=True, slots=True)
class SpikeConfig:
    endpoint_url: str
    bucket: str
    region: str = _DEFAULT_REGION
    addressing_style: str = _DEFAULT_ADDRESSING
    versioned_bucket: str | None = None
    credential_source: str = "none"
    access_key: str | None = field(default=None, repr=False)
    secret_key: str | None = field(default=None, repr=False)

    @property
    def secret_values(self) -> tuple[str, ...]:
        return tuple(v for v in (self.access_key, self.secret_key) if v)

    def public_dict(self) -> dict[str, Any]:
        return {
            "endpoint": _endpoint_label(self.endpoint_url),
            "bucket": self.bucket,
            "region": self.region,
            "addressing_style": self.addressing_style,
            "versioned_bucket": self.versioned_bucket,
            "credential_source": self.credential_source,
            "access_key_present": bool(self.access_key),
            "secret_key_present": bool(self.secret_key),
        }


def _endpoint_label(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    return f"{parsed.scheme or 'https'}://{host}" if host else "<unset>"


def _credential_state(env: dict[str, str]) -> tuple[str, str | None, str | None, list[str]]:
    access_file = env.get(_ACCESS_FILE_VAR, "").strip()
    secret_file = env.get(_SECRET_FILE_VAR, "").strip()
    if access_file or secret_file:
        missing: list[str] = []
        values: dict[str, str | None] = {"access": None, "secret": None}
        for label, var, path in (
            ("access", _ACCESS_FILE_VAR, access_file),
            ("secret", _SECRET_FILE_VAR, secret_file),
        ):
            if not path:
                missing.append(var)
                continue
            file_path = Path(path)
            if not file_path.is_file():
                missing.append(f"{var} (file not found: {path})")
                continue
            values[label] = file_path.read_text(encoding="utf-8").strip() or None
            if values[label] is None:
                missing.append(f"{var} (file is empty)")
        return "file", values["access"], values["secret"], missing
    access = env.get(_ACCESS_ENV_VAR, "").strip() or env.get("AWS_ACCESS_KEY_ID", "").strip()
    secret = env.get(_SECRET_ENV_VAR, "").strip() or env.get("AWS_SECRET_ACCESS_KEY", "").strip()
    missing = []
    if access and not secret:
        missing.append(_SECRET_ENV_VAR)
    if secret and not access:
        missing.append(_ACCESS_ENV_VAR)
    if not access and not secret:
        missing = [_ACCESS_ENV_VAR, _SECRET_ENV_VAR]
    return ("env" if access and secret else "none"), access or None, secret or None, missing


_PERSISTED_FIELD_TO_ENV = {
    "s3_endpoint_url": _ENDPOINT_VAR,
    "s3_bucket": _BUCKET_VAR,
    "s3_region": _REGION_VAR,
    "s3_addressing_style": _ADDRESSING_VAR,
    "s3_access_key_file": _ACCESS_FILE_VAR,
    "s3_secret_key_file": _SECRET_FILE_VAR,
}


def _with_persisted_overlay(environ: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Fill absent env keys from ``settings.json`` (env keeps precedence).

    Returns the merged mapping plus any problems (an unreadable/malformed
    persisted file is reported by name, never by content, and supplies no
    values). Only the real process environment is overlaid - explicit env
    mappings passed by callers are used verbatim.
    """

    merged = dict(environ)
    config_dir = merged.get("DOSSIER_CONFIG_DIR", "").strip() or "/config"
    path = Path(config_dir) / "settings.json"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return merged, []
    except OSError, UnicodeDecodeError:
        return merged, [f"persisted settings file {path} cannot be read"]
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return merged, [f"persisted settings file {path} is not valid JSON"]
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        return merged, [f"persisted settings file {path} has an unsupported schema_version"]
    for field_name, variable in _PERSISTED_FIELD_TO_ENV.items():
        if variable not in merged and field_name in raw and raw[field_name] is not None:
            merged[variable] = str(raw[field_name])
    return merged, []


def _effective_env(env: dict[str, str] | None) -> tuple[dict[str, str], list[str]]:
    if env is not None:
        return dict(env), []
    return _with_persisted_overlay(dict(os.environ))


def spike_env_missing(env: dict[str, str] | None = None) -> list[str]:
    environ, problems = _effective_env(env)
    missing: list[str] = list(problems)
    if not environ.get(_ENDPOINT_VAR, "").strip():
        missing.append(_ENDPOINT_VAR)
    if not environ.get(_BUCKET_VAR, "").strip():
        missing.append(_BUCKET_VAR)
    _, _, _, cred_missing = _credential_state(environ)
    missing.extend(cred_missing)
    addressing = environ.get(_ADDRESSING_VAR, "").strip()
    if addressing and addressing not in {"path", "virtual", "auto"}:
        missing.append(f"{_ADDRESSING_VAR} (must be path, virtual or auto)")
    return missing


def load_config(env: dict[str, str] | None = None) -> SpikeConfig:
    environ, _ = _effective_env(env)
    missing = spike_env_missing(env)
    if missing:
        raise SpikeConfigError(missing)
    source, access, secret, _ = _credential_state(environ)
    return SpikeConfig(
        endpoint_url=environ[_ENDPOINT_VAR].strip(),
        bucket=environ[_BUCKET_VAR].strip(),
        region=environ.get(_REGION_VAR, "").strip() or _DEFAULT_REGION,
        addressing_style=environ.get(_ADDRESSING_VAR, "").strip() or _DEFAULT_ADDRESSING,
        versioned_bucket=environ.get(_VERSIONED_BUCKET_VAR, "").strip() or None,
        credential_source=source,
        access_key=access,
        secret_key=secret,
    )


def describe_env(env: dict[str, str] | None = None) -> dict[str, Any]:
    environ, problems = _effective_env(env)
    source, access, secret, _ = _credential_state(environ)
    endpoint = environ.get(_ENDPOINT_VAR, "").strip()
    return {
        "endpoint": _endpoint_label(endpoint) if endpoint else None,
        "bucket": environ.get(_BUCKET_VAR, "").strip() or None,
        "region": environ.get(_REGION_VAR, "").strip() or _DEFAULT_REGION,
        "addressing_style": environ.get(_ADDRESSING_VAR, "").strip() or _DEFAULT_ADDRESSING,
        "versioned_bucket": environ.get(_VERSIONED_BUCKET_VAR, "").strip() or None,
        "credential_source": source,
        "access_key_present": bool(access),
        "secret_key_present": bool(secret),
        "missing": [*problems, *spike_env_missing(environ)],
    }


def create_client(config: SpikeConfig, *, checksum_mode: str | None = "when_required") -> Any:
    """Build a spike client.

    ``checksum_mode=None`` omits the checksum knobs entirely, i.e. current
    botocore defaults (``when_supported`` on recent releases); the default
    mode pins ``when_required`` because newest botocore sends checksum
    headers by default, which several S3-compatible stores reject.
    """
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:
        raise SpikeDependencyError(
            "boto3 is not installed in this interpreter; run with "
            "`uv run --with boto3 python tools/spike_s3.py`"
        ) from exc
    kwargs: dict[str, Any] = {
        "signature_version": "s3v4",
        "connect_timeout": 5,
        "read_timeout": 30,
        "retries": {"max_attempts": 2, "mode": "standard"},
    }
    if checksum_mode is not None:
        kwargs["request_checksum_calculation"] = checksum_mode
        kwargs["response_checksum_validation"] = checksum_mode
    if config.addressing_style in {"path", "virtual"}:
        kwargs["s3"] = {"addressing_style": config.addressing_style}
    try:
        client_config = Config(**kwargs)
    except TypeError:  # older botocore without checksum knobs
        kwargs.pop("request_checksum_calculation", None)
        kwargs.pop("response_checksum_validation", None)
        client_config = Config(**kwargs)
    endpoint = config.endpoint_url.strip()
    if endpoint and "://" not in endpoint:
        # Scheme-less endpoints are plain-http S3 (mirrors app/storage/s3.py).
        endpoint = "http://" + endpoint.lstrip("/")
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=config.region,
        aws_access_key_id=config.access_key,
        aws_secret_access_key=config.secret_key,
        config=client_config,
    )


# URL userinfo (``scheme://user:password@host``): provider errors may echo
# the endpoint URL with credentials embedded even when the password is not
# one of the configured secret values, so scrub the userinfo wholesale.
_USERINFO_PATTERN = re.compile(r"://[^\s/?#]*@")


def _scrub(text: str, secrets: tuple[str, ...]) -> str:
    cleaned = text
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "<redacted>")
    cleaned = _USERINFO_PATTERN.sub("://<redacted>@", cleaned)
    return cleaned[:300]


def error_detail(exc: BaseException, secrets: tuple[str, ...] = ()) -> dict[str, Any]:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error") or {}
        metadata = response.get("ResponseMetadata") or {}
        return {
            "error_type": type(exc).__name__,
            "code": error.get("Code"),
            "http_status": metadata.get("HTTPStatusCode"),
            "message": _scrub(str(error.get("Message", "")), secrets),
        }
    return {
        "error_type": type(exc).__name__,
        "code": getattr(exc, "code", None),
        "http_status": getattr(exc, "status_code", None),
        "message": _scrub(str(exc), secrets),
    }


def _is_not_found(detail: dict[str, Any]) -> bool:
    return detail.get("http_status") == 404 or detail.get("code") in {
        "404",
        "NoSuchKey",
        "NotFound",
        "NoSuchUpload",
    }


def _body_bytes(response: dict[str, Any]) -> bytes:
    data = response["Body"].read()
    return data if isinstance(data, bytes) else bytes(data)


def _iso(value: Any) -> str | None:
    return (
        value.isoformat()
        if isinstance(value, datetime)
        else (str(value) if value is not None else None)
    )


def _etag_shape(etag: Any) -> dict[str, Any]:
    text = str(etag or "")
    inner = text.strip('"')
    return {
        "present": bool(text),
        "quoted": len(text) >= 2 and text.startswith('"') and text.endswith('"'),
        "length": len(text),
        "multipart_suffix": "-" in inner,
        # Shape only: ETag is opaque on every provider, never a hash input.
        "looks_like_md5_hex": len(inner) == 32
        and all(c in "0123456789abcdef" for c in inner.lower()),
        "note": "ETag is opaque; never treat it as a content hash",
    }


def _botocore_version() -> str:
    try:
        import botocore

        return str(botocore.__version__)
    except Exception:
        return "unknown (injected client, no botocore)"


def _checksum_fields(response: Any) -> list[str]:
    """Checksum *field names* a response carried (values are content hashes,
    never credentials; names alone are the contract-level observation)."""
    if not isinstance(response, dict):
        return []
    return sorted(k for k in response if k.startswith("Checksum"))


def _default_checksum_client(ctx: _Context) -> tuple[Any, str]:
    """A client under botocore-default checksum behaviour for probing.

    With a real ``SpikeConfig`` that is a dedicated client built with the
    checksum knobs omitted; injected fake clients (offline tests) are used
    as-is and the probe records that source.
    """
    if ctx.config is not None:
        return create_client(ctx.config, checksum_mode=None), "dedicated_default_client"
    return ctx.client, "injected_client"


def list_all_keys(
    client: Any, bucket: str, prefix: str, *, max_keys: int | None = None
) -> list[str]:
    keys: list[str] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if max_keys is not None:
            kwargs["MaxKeys"] = max_keys
        if token:
            kwargs["ContinuationToken"] = token
        page = client.list_objects_v2(**kwargs)
        keys.extend(str(item["Key"]) for item in page.get("Contents", []))
        if not page.get("IsTruncated"):
            return keys
        token = page.get("NextContinuationToken")
        if not token:
            raise RuntimeError("truncated listing without a continuation token")


def _list_multipart_uploads(client: Any, bucket: str, prefix: str) -> list[dict[str, Any]]:
    uploads: list[dict[str, Any]] = []
    key_marker: str | None = None
    upload_marker: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if key_marker:
            kwargs["KeyMarker"] = key_marker
        if upload_marker:
            kwargs["UploadIdMarker"] = upload_marker
        page = client.list_multipart_uploads(**kwargs)
        uploads.extend(page.get("Uploads", []))
        if not page.get("IsTruncated"):
            return uploads
        key_marker = page.get("NextKeyMarker") or key_marker
        upload_marker = page.get("NextUploadIdMarker") or upload_marker
        if not upload_marker and not key_marker:
            raise RuntimeError("truncated multipart listing without markers")


def _list_versions(client: Any, bucket: str, prefix: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    key_marker: str | None = None
    version_marker: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if key_marker:
            kwargs["KeyMarker"] = key_marker
        if version_marker:
            kwargs["VersionIdMarker"] = version_marker
        page = client.list_object_versions(**kwargs)
        for field_name in ("Versions", "DeleteMarkers"):
            for item in page.get(field_name, []):
                entries.append({**item, "_kind": field_name})
        if not page.get("IsTruncated"):
            return entries
        key_marker = page.get("NextKeyMarker") or key_marker
        version_marker = page.get("NextVersionIdMarker") or version_marker
        if not key_marker and not version_marker:
            raise RuntimeError("truncated version listing without markers")


def cleanup_prefix(
    client: Any,
    bucket: str,
    prefix: str,
    *,
    uploads: dict[str, str] | None = None,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Abort spike uploads; delete every spike object/version under prefix.

    ``uploads`` maps tracked upload ids to their real keys (an abort needs
    both). Cleanup is only ``confirmed_empty`` when the final verification
    listings themselves succeed and show nothing left; a failed final
    listing is an error, never a pass.
    """
    detail: dict[str, Any] = {
        "objects_deleted": 0,
        "versions_deleted": 0,
        "uploads_aborted": 0,
        "remaining_keys": None,
        "remaining_uploads": None,
        "confirmed_empty": False,
        "errors": [],
    }
    errors: list[str] = detail["errors"]
    try:
        versions = _list_versions(client, bucket, prefix)
    except Exception as exc:
        versions = []
        errors.append(f"list_object_versions: {error_detail(exc, secrets)}")
    for item in versions:
        # list_object_versions also returns the spike prefix's own marker
        # objects when versioning is on; delete by VersionId to erase them.
        try:
            client.delete_object(Bucket=bucket, Key=item["Key"], VersionId=item["VersionId"])
            detail["versions_deleted"] += 1
        except Exception as exc:
            errors.append(f"delete version {item.get('Key')}: {error_detail(exc, secrets)}")
    try:
        keys = list_all_keys(client, bucket, prefix)
    except Exception as exc:
        keys = []
        errors.append(f"list objects: {error_detail(exc, secrets)}")
    for start in range(0, len(keys), 1000):
        chunk = keys[start : start + 1000]
        try:
            response = client.delete_objects(
                Bucket=bucket, Delete={"Objects": [{"Key": k} for k in chunk]}
            )
        except Exception:
            response = None
            for key in chunk:
                try:
                    client.delete_object(Bucket=bucket, Key=key)
                    detail["objects_deleted"] += 1
                except Exception as exc:
                    errors.append(f"delete {key}: {error_detail(exc, secrets)}")
        if response is not None:
            # DeleteObjects is partial: successes and per-key Errors are
            # both reported. Surface every per-key error; retry those keys
            # individually once, counting only confirmed deletes.
            failed = {
                str(e.get("Key")): e
                for e in (response.get("Errors") or [])
                if isinstance(e, dict) and e.get("Key")
            }
            detail["objects_deleted"] += sum(1 for k in chunk if k not in failed)
            for key, err in sorted(failed.items()):
                errors.append(
                    f"bulk delete {key}: code={err.get('Code')} "
                    f"message={_scrub(str(err.get('Message', '')), secrets)}"
                )
                try:
                    client.delete_object(Bucket=bucket, Key=key)
                    detail["objects_deleted"] += 1
                except Exception as exc:
                    errors.append(f"delete {key}: {error_detail(exc, secrets)}")
    # Abort by (key, upload_id): ids alone are not enough for the API, so
    # tracked uploads keep the key they were created under; the listing
    # (which reports keys) only adds uploads we did not track.
    wanted: dict[str, str] = dict(uploads or {})
    try:
        for item in _list_multipart_uploads(client, bucket, prefix):
            wanted[str(item["UploadId"])] = str(item["Key"])
    except Exception as exc:
        errors.append(f"list multipart uploads: {error_detail(exc, secrets)}")
    for upload_id, key in sorted(wanted.items()):
        try:
            client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
            detail["uploads_aborted"] += 1
        except Exception as exc:
            info = error_detail(exc, secrets)
            if info.get("code") != "NoSuchUpload":
                errors.append(f"abort upload {key}: {info}")
    # Final verification: emptiness counts only when both listings succeed.
    # A failed listing leaves the remaining_* fields at None (unknown),
    # records the error, and confirmed_empty stays False.
    keys_verified = False
    uploads_verified = False
    try:
        detail["remaining_keys"] = list_all_keys(client, bucket, prefix)
        keys_verified = True
    except Exception as exc:
        errors.append(f"verify listing (objects): {error_detail(exc, secrets)}")
    try:
        detail["remaining_uploads"] = [
            str(i.get("UploadId")) for i in _list_multipart_uploads(client, bucket, prefix)
        ]
        uploads_verified = True
    except Exception as exc:
        errors.append(f"verify listing (uploads): {error_detail(exc, secrets)}")
    detail["confirmed_empty"] = bool(
        keys_verified
        and uploads_verified
        and not detail["remaining_keys"]
        and not detail["remaining_uploads"]
    )
    return detail


def classify_range_beyond_eof(
    client: Any, bucket: str, key: str, *, secrets: tuple[str, ...] = ()
) -> dict[str, Any]:
    try:
        response = client.get_object(Bucket=bucket, Key=key, Range="bytes=100000-100100")
    except Exception as exc:
        info = error_detail(exc, secrets)
        return {
            "outcome": "error",
            "classification": "error_416_invalid_range"
            if info.get("http_status") == 416 or info.get("code") == "InvalidRange"
            else "error_other",
            **info,
        }
    body = _body_bytes(response)
    return {
        "outcome": "body",
        "classification": "empty_body" if not body else "clamped_body",
        "body_length": len(body),
        "content_range": response.get("ContentRange"),
    }


@dataclass(slots=True)
class _Context:
    client: Any
    bucket: str
    prefix: str
    secrets: tuple[str, ...] = ()
    pagination_keys: int = _DEFAULT_PAGINATION_KEYS
    versioning_status: str | None = None
    config: SpikeConfig | None = None
    versioned_bucket: str | None = None
    active_uploads: dict[str, str] = field(default_factory=dict)  # upload_id -> key


def _probe_bucket_access(ctx: _Context) -> tuple[str, dict[str, Any]]:
    ctx.client.head_bucket(Bucket=ctx.bucket)
    return PASS, {"bucket_accessible_with_configured_key": True}


def _probe_versioning(ctx: _Context) -> tuple[str, dict[str, Any]]:
    status = ctx.client.get_bucket_versioning(Bucket=ctx.bucket).get("Status")
    ctx.versioning_status = status
    return PASS, {
        "versioning_status": status or "NotEnabled (absent)",
        "versioning_enabled": status == "Enabled",
    }


def _probe_basic(ctx: _Context) -> tuple[str, dict[str, Any]]:
    key = ctx.prefix + "basic.txt"
    content = b"dossier spike basic\n"
    put = ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=content)
    if _body_bytes(ctx.client.get_object(Bucket=ctx.bucket, Key=key)) != content:
        raise _ProbeFailure({"stage": "get", "message": "GET bytes differ from PUT"})
    head = ctx.client.head_object(Bucket=ctx.bucket, Key=key)
    if head.get("ContentLength") != len(content):
        raise _ProbeFailure({"stage": "head", "message": "HEAD size differs"})
    ctx.client.delete_object(Bucket=ctx.bucket, Key=key)
    try:
        ctx.client.head_object(Bucket=ctx.bucket, Key=key)
    except Exception as exc:
        info = error_detail(exc, ctx.secrets)
        if not _is_not_found(info):
            raise _ProbeFailure(
                {"stage": "head_after_delete", "message": "unexpected error", **info}
            ) from exc
    else:
        raise _ProbeFailure(
            {"stage": "head_after_delete", "message": "object still readable after DELETE"}
        )
    return PASS, {
        "size": len(content),
        "etag": _etag_shape(head.get("ETag")),
        "put_etag_matches_head": put.get("ETag") == head.get("ETag"),
        "readable_after_delete": False,
    }


def _probe_default_checksum(ctx: _Context) -> tuple[str, dict[str, Any]]:
    """PUT/GET/HEAD under botocore-*default* checksum behaviour.

    The spike's main client pins ``when_required``; this probe builds a
    second client with the knobs omitted (what current botocore sends and
    validates by default, ``when_supported``) and records, contract-level
    only, whether the endpoint accepts the write and which checksum fields
    it returns/stores. Explicit-algorithm PUTs (CRC32, CRC64NVME) are
    recorded as sub-observations for the pinning decision; they do not
    gate this probe.
    """
    client, source = _default_checksum_client(ctx)
    content = b"dossier spike default-checksum\n" * 64
    detail: dict[str, Any] = {
        "client_source": source,
        "botocore_version": _botocore_version(),
        "checksum_knobs": "omitted (botocore defaults)",
    }
    key = ctx.prefix + "default-checksum.bin"
    try:
        put = client.put_object(Bucket=ctx.bucket, Key=key, Body=content)
    except Exception as exc:
        raise _ProbeFailure({"stage": "put", **detail, **error_detail(exc, ctx.secrets)}) from exc
    detail["put_response_checksum_fields"] = _checksum_fields(put)
    explicit: dict[str, Any] = {}
    for algorithm in ("CRC32", "CRC64NVME"):
        ekey = ctx.prefix + f"checksum-explicit-{algorithm.lower()}.bin"
        try:
            resp = client.put_object(
                Bucket=ctx.bucket, Key=ekey, Body=content, ChecksumAlgorithm=algorithm
            )
            matched = _body_bytes(client.get_object(Bucket=ctx.bucket, Key=ekey)) == content
            explicit[algorithm] = {
                "outcome": "accepted" if matched else "accepted_bytes_mismatch",
                "response_checksum_fields": _checksum_fields(resp),
            }
        except Exception as exc:
            explicit[algorithm] = {"outcome": "error", **error_detail(exc, ctx.secrets)}
    detail["explicit_algorithms"] = explicit
    try:
        head = client.head_object(Bucket=ctx.bucket, Key=key)
        body = _body_bytes(client.get_object(Bucket=ctx.bucket, Key=key))
    except Exception as exc:
        raise _ProbeFailure(
            {"stage": "head_or_get", **detail, **error_detail(exc, ctx.secrets)}
        ) from exc
    detail["head_response_checksum_fields"] = _checksum_fields(head)
    detail["bytes_match"] = body == content
    if body != content:
        raise _ProbeFailure({**detail, "message": "GET bytes differ under default checksums"})
    return PASS, detail


def _probe_default_checksum_multipart(ctx: _Context) -> tuple[str, dict[str, Any]]:
    """Multipart PUT under botocore-default checksum behaviour (per-part)."""
    client, source = _default_checksum_client(ctx)
    detail: dict[str, Any] = {
        "client_source": source,
        "botocore_version": _botocore_version(),
        "checksum_knobs": "omitted (botocore defaults)",
    }
    key = ctx.prefix + "default-checksum-multipart.bin"
    first = b"0123456789abcdef" * (_MIN_PART_BYTES // 16)
    second = b"tail-end"
    uid = str(client.create_multipart_upload(Bucket=ctx.bucket, Key=key)["UploadId"])
    ctx.active_uploads[uid] = key
    try:
        p1 = client.upload_part(Bucket=ctx.bucket, Key=key, UploadId=uid, PartNumber=1, Body=first)
        p2 = client.upload_part(Bucket=ctx.bucket, Key=key, UploadId=uid, PartNumber=2, Body=second)
        detail["part_response_checksum_fields"] = {
            "part1": _checksum_fields(p1),
            "part2": _checksum_fields(p2),
        }
        completed = client.complete_multipart_upload(
            Bucket=ctx.bucket,
            Key=key,
            UploadId=uid,
            MultipartUpload={
                "Parts": [
                    {"PartNumber": 1, "ETag": p1["ETag"]},
                    {"PartNumber": 2, "ETag": p2["ETag"]},
                ]
            },
        )
    except Exception as exc:
        raise _ProbeFailure({**detail, **error_detail(exc, ctx.secrets)}) from exc
    ctx.active_uploads.pop(uid, None)
    detail["complete_response_checksum_fields"] = _checksum_fields(completed)
    if _body_bytes(client.get_object(Bucket=ctx.bucket, Key=key)) != first + second:
        raise _ProbeFailure({**detail, "message": "completed bytes differ"})
    detail["bytes_match"] = True
    ctx.client.delete_object(Bucket=ctx.bucket, Key=key)
    return PASS, detail


def _probe_conditional(ctx: _Context) -> tuple[str, dict[str, Any]]:
    key = ctx.prefix + "conditional.txt"
    try:
        ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"version-1", IfNoneMatch="*")
    except Exception as exc:
        info = error_detail(exc, ctx.secrets)
        raise _ProbeFailure(
            {"stage": "create_on_missing_key", "message": "rejected on a missing key", **info}
        ) from exc
    detail: dict[str, Any] = {"create_on_missing_key_succeeded": True}
    try:
        ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"version-2", IfNoneMatch="*")
    except Exception as exc:
        info = error_detail(exc, ctx.secrets)
        current = _body_bytes(ctx.client.get_object(Bucket=ctx.bucket, Key=key))
        detail.update(
            {
                "existing_key_rejected": current == b"version-1",
                "preserved_original_content": current == b"version-1",
                "error_code": info.get("code"),
                "error_http_status": info.get("http_status"),
                "error_message": info.get("message"),
            }
        )
        if current != b"version-1":
            raise _ProbeFailure({**detail, "message": "rejected but object changed"}) from exc
        return PASS, detail
    current = _body_bytes(ctx.client.get_object(Bucket=ctx.bucket, Key=key))
    detail.update(
        {
            "existing_key_rejected": False,
            "overwrote_existing_key": current == b"version-2",
            "message": (
                "provider ignored If-None-Match on an existing key and overwrote "
                "it; conditional PUT is absent (feature-detect or fail closed)"
            ),
        }
    )
    return FAIL, detail


def _probe_conditional_concurrent_delete(ctx: _Context) -> tuple[str, dict[str, Any]]:
    """Conditional PUT racing a DELETE of the same key (the AWS 409 case).

    AWS documents that a conditional write concurrent with a delete can
    return 409 Conflict (the caller must retry the whole write). Whether
    that reproduces on this endpoint is opportunistic; what must hold is
    coherence: no silent overwrite after a rejection, no lost update after
    a reported success. Iterations are small and the race is released from
    a barrier so both operations genuinely overlap.
    """
    iterations = 8
    base = ctx.prefix + "conditional-delete-race/"
    counts = {"success": 0, "412": 0, "409": 0, "other_error": 0}
    violations: list[dict[str, Any]] = []

    for index in range(iterations):
        key = f"{base}{index:02d}.txt"
        ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"version-1")
        barrier = threading.Barrier(3)
        outcomes: dict[str, Any] = {}

        def _conditional(
            _barrier: threading.Barrier = barrier,
            _key: str = key,
            _outcomes: dict[str, Any] = outcomes,
        ) -> None:
            try:
                _barrier.wait(timeout=30)
                ctx.client.put_object(
                    Bucket=ctx.bucket, Key=_key, Body=b"version-2", IfNoneMatch="*"
                )
                _outcomes["conditional"] = ("success", None, None)
            except Exception as exc:  # noqa: BLE001 - classified below
                info = error_detail(exc, ctx.secrets)
                _outcomes["conditional"] = ("error", info.get("code"), info.get("http_status"))

        def _deleter(
            _barrier: threading.Barrier = barrier,
            _key: str = key,
            _outcomes: dict[str, Any] = outcomes,
        ) -> None:
            try:
                _barrier.wait(timeout=30)
                ctx.client.delete_object(Bucket=ctx.bucket, Key=_key)
                _outcomes["delete"] = ("success", None, None)
            except Exception as exc:  # noqa: BLE001 - classified below
                info = error_detail(exc, ctx.secrets)
                _outcomes["delete"] = ("error", info.get("code"), info.get("http_status"))

        threads = [threading.Thread(target=_conditional), threading.Thread(target=_deleter)]
        for thread in threads:
            thread.start()
        barrier.wait(timeout=30)
        for thread in threads:
            thread.join(timeout=60)
        cond = outcomes.get("conditional", ("error", "no_outcome", None))
        dele = outcomes.get("delete", ("error", "no_outcome", None))
        if cond[0] == "success":
            counts["success"] += 1
        elif cond[2] == 412:
            counts["412"] += 1
        elif cond[2] == 409:
            counts["409"] += 1
        else:
            counts["other_error"] += 1
        try:
            final: bytes | None = _body_bytes(ctx.client.get_object(Bucket=ctx.bucket, Key=key))
        except Exception as exc:
            final = None if _is_not_found(error_detail(exc, ctx.secrets)) else b"<error>"
        coherent = True
        if dele[0] != "success":
            coherent = False
        elif cond[0] == "success":
            # Won the race then (maybe) deleted, or created after the delete.
            coherent = final in (b"version-2", None)
        elif cond[2] == 412:
            # Saw version-1, so the delete landed after the check: absent.
            coherent = final is None
        elif cond[2] == 409:
            # Concurrent-delete conflict: the conditional write was
            # rejected, so it cannot have created version-2; a surviving
            # version-1 after the successful racing DELETE would mean the
            # delete was lost. The final state must be absent.
            coherent = final is None
        else:
            coherent = False
        if not coherent:
            violations.append(
                {
                    "key_index": index,
                    "conditional": {"outcome": cond[0], "code": cond[1], "http_status": cond[2]},
                    "delete": {"outcome": dele[0], "code": dele[1], "http_status": dele[2]},
                    "final_body": (
                        final.decode("ascii", "replace") if isinstance(final, bytes) else final
                    ),
                }
            )

    detail: dict[str, Any] = {
        "iterations": iterations,
        "conditional_outcome_counts": counts,
        "observed_409": counts["409"] > 0,
        "violations": violations,
        "note": (
            "409 reproduction is opportunistic (single endpoint, tiny race "
            "window); coherence is the graded property, a 409 when observed "
            "means the caller must retry the whole conditional write"
        ),
    }
    if violations:
        raise _ProbeFailure({**detail, "message": "incoherent conditional-write/delete races"})
    return PASS, detail


def _visible_upload_ids(ctx: _Context) -> set[str]:
    return {str(i["UploadId"]) for i in _list_multipart_uploads(ctx.client, ctx.bucket, ctx.prefix)}


def _probe_multipart(ctx: _Context) -> tuple[str, dict[str, Any]]:
    detail: dict[str, Any] = {"min_part": {}}
    failures: list[str] = []
    # Sub-probe: is the 5 MiB minimum non-final part size enforced?
    min_key = ctx.prefix + "multipart-min-size.bin"
    uid = str(ctx.client.create_multipart_upload(Bucket=ctx.bucket, Key=min_key)["UploadId"])
    ctx.active_uploads[uid] = min_key
    try:
        p1 = ctx.client.upload_part(
            Bucket=ctx.bucket, Key=min_key, UploadId=uid, PartNumber=1, Body=b"small"
        )
        p2 = ctx.client.upload_part(
            Bucket=ctx.bucket, Key=min_key, UploadId=uid, PartNumber=2, Body=b"tail"
        )
        try:
            ctx.client.complete_multipart_upload(
                Bucket=ctx.bucket,
                Key=min_key,
                UploadId=uid,
                MultipartUpload={
                    "Parts": [
                        {"PartNumber": 1, "ETag": p1["ETag"]},
                        {"PartNumber": 2, "ETag": p2["ETag"]},
                    ]
                },
            )
        except Exception as exc:
            info = error_detail(exc, ctx.secrets)
            detail["min_part"].update(
                {
                    "sub_5mib_nonfinal_part_accepted_on_complete": False,
                    "entity_too_small": info.get("code") == "EntityTooSmall",
                    "error_code": info.get("code"),
                    "error_http_status": info.get("http_status"),
                }
            )
            ctx.client.abort_multipart_upload(Bucket=ctx.bucket, Key=min_key, UploadId=uid)
            ctx.active_uploads.pop(uid, None)
        else:
            detail["min_part"]["sub_5mib_nonfinal_part_accepted_on_complete"] = True
            ctx.active_uploads.pop(uid, None)
            ctx.client.delete_object(Bucket=ctx.bucket, Key=min_key)
    except Exception as exc:
        detail["min_part"]["error"] = error_detail(exc, ctx.secrets)
        failures.append("min_part_size probe errored")

    key = ctx.prefix + "multipart.bin"
    first = b"0123456789abcdef" * (_MIN_PART_BYTES // 16)
    second = b"tail-end"
    uid = str(ctx.client.create_multipart_upload(Bucket=ctx.bucket, Key=key)["UploadId"])
    ctx.active_uploads[uid] = key
    p1 = ctx.client.upload_part(Bucket=ctx.bucket, Key=key, UploadId=uid, PartNumber=1, Body=first)
    p2 = ctx.client.upload_part(Bucket=ctx.bucket, Key=key, UploadId=uid, PartNumber=2, Body=second)
    try:
        ctx.client.head_object(Bucket=ctx.bucket, Key=key)
        visible_before = True
    except Exception as exc:
        visible_before = not _is_not_found(error_detail(exc, ctx.secrets))
    detail["parts_invisible_until_complete"] = not visible_before
    if visible_before:
        failures.append("object visible before Complete")
    detail["in_progress_listed"] = uid in _visible_upload_ids(ctx)
    if not detail["in_progress_listed"]:
        failures.append("in-progress upload not listed")
    try:
        completed = ctx.client.complete_multipart_upload(
            Bucket=ctx.bucket,
            Key=key,
            UploadId=uid,
            MultipartUpload={
                "Parts": [
                    {"PartNumber": 1, "ETag": p1["ETag"]},
                    {"PartNumber": 2, "ETag": p2["ETag"]},
                ]
            },
        )
    except Exception as exc:
        raise _ProbeFailure({"stage": "complete", **error_detail(exc, ctx.secrets)}) from exc
    ctx.active_uploads.pop(uid, None)
    detail["complete_etag"] = _etag_shape(completed.get("ETag") or p1.get("ETag"))
    if _body_bytes(ctx.client.get_object(Bucket=ctx.bucket, Key=key)) != first + second:
        failures.append("completed object bytes differ")
    ctx.client.delete_object(Bucket=ctx.bucket, Key=key)

    abort_key = ctx.prefix + "multipart-abort.bin"
    abort_uid = str(
        ctx.client.create_multipart_upload(Bucket=ctx.bucket, Key=abort_key)["UploadId"]
    )
    ctx.active_uploads[abort_uid] = abort_key
    ctx.client.upload_part(
        Bucket=ctx.bucket, Key=abort_key, UploadId=abort_uid, PartNumber=1, Body=b"discard me"
    )
    ctx.client.abort_multipart_upload(Bucket=ctx.bucket, Key=abort_key, UploadId=abort_uid)
    ctx.active_uploads.pop(abort_uid, None)
    discarded = abort_uid not in _visible_upload_ids(ctx)
    try:
        ctx.client.head_object(Bucket=ctx.bucket, Key=abort_key)
        discarded = False
    except Exception as exc:
        discarded = discarded and _is_not_found(error_detail(exc, ctx.secrets))
    detail["abort_discards"] = discarded
    if not discarded:
        failures.append("abort did not discard the upload")
    if failures:
        raise _ProbeFailure({**detail, "failures": failures})
    return PASS, detail


def _conditional_complete_classification(info: dict[str, Any]) -> str:
    """Classify a conditional-Complete error into the shared vocabulary.

    ``conditional_rejection`` is a 412/409 answer; ``client_side_rejection``
    is a codeless/statusless failure raised before any provider answer
    (this botocore shape does not carry the conditional parameter);
    anything else is an ``other_provider_error``. The two stages below
    consume the same vocabulary but grade it differently (see the probe
    docstring); both stay fail-closed - neither non-412/409 outcome on
    an existing key can ever PASS.
    """

    if info.get("http_status") in (412, 409):
        return "conditional_rejection"
    if info.get("http_status") is None and info.get("code") is None:
        return "client_side_rejection"
    return "other_provider_error"


def _probe_conditional_multipart(ctx: _Context) -> tuple[str, dict[str, Any]]:
    """Conditional CompleteMultipartUpload (``If-None-Match: *``).

    Recorded for the capability record: a coherent PASS is success on a
    missing key plus a 412/409 rejection that preserves an existing key.
    A provider that rejects the conditional parameter outright (non-
    conditional error) is UNVERIFIED for this feature, never assumed; a
    silent overwrite of an existing key is FAIL. Whether the conditional
    flip (Task 2) uses multipart at all is decided there - ``put_conditional``
    spools small marker bodies single-part today.

    Stage-specific grading over the shared classification above:

    - Missing-key stage: success is required to proceed. A
      ``client_side_rejection`` (the call never reached the provider) is
      UNVERIFIED; any provider answer that does not create the object -
      including a 412/409, which on a missing key is incoherent - is FAIL.
    - Existing-key stage: only a ``conditional_rejection`` that preserves
      the original bytes is PASS. A ``client_side_rejection`` is
      UNVERIFIED, and any other provider error that preserves the bytes
      is UNVERIFIED (rejected, but not by a recognized conditional code;
      fail closed, never assumed). Preserved-bytes checks apply in every
      error branch; a changed object is always FAIL.
    """
    detail: dict[str, Any] = {}
    missing_key = ctx.prefix + "conditional-multipart-missing.bin"
    uid = str(ctx.client.create_multipart_upload(Bucket=ctx.bucket, Key=missing_key)["UploadId"])
    ctx.active_uploads[uid] = missing_key
    part = ctx.client.upload_part(
        Bucket=ctx.bucket,
        Key=missing_key,
        UploadId=uid,
        PartNumber=1,
        Body=b"multipart-conditional-one",
    )
    try:
        ctx.client.complete_multipart_upload(
            Bucket=ctx.bucket,
            Key=missing_key,
            UploadId=uid,
            IfNoneMatch="*",
            MultipartUpload={"Parts": [{"PartNumber": 1, "ETag": part["ETag"]}]},
        )
    except Exception as exc:
        info = error_detail(exc, ctx.secrets)
        _abort_quietly(ctx.client, ctx.bucket, missing_key, uid)
        ctx.active_uploads.pop(uid, None)
        classification = _conditional_complete_classification(info)
        if classification == "client_side_rejection":
            return UNVERIFIED, {
                **detail,
                "missing_key_complete": {"outcome": "error", **info},
                "message": (
                    "client rejected the conditional-complete call before any "
                    "provider answer; conditional multipart is not supported "
                    "by this botocore shape"
                ),
            }
        raise _ProbeFailure(
            {
                **detail,
                "missing_key_complete": {
                    "outcome": "error",
                    "classification": classification,
                    **info,
                },
            }
        ) from exc
    ctx.active_uploads.pop(uid, None)
    detail["missing_key_complete"] = "success"
    if (
        _body_bytes(ctx.client.get_object(Bucket=ctx.bucket, Key=missing_key))
        != b"multipart-conditional-one"
    ):
        raise _ProbeFailure({**detail, "message": "completed bytes differ on missing key"})

    existing_key = ctx.prefix + "conditional-multipart-existing.txt"
    ctx.client.put_object(Bucket=ctx.bucket, Key=existing_key, Body=b"original")
    uid = str(ctx.client.create_multipart_upload(Bucket=ctx.bucket, Key=existing_key)["UploadId"])
    ctx.active_uploads[uid] = existing_key
    part = ctx.client.upload_part(
        Bucket=ctx.bucket,
        Key=existing_key,
        UploadId=uid,
        PartNumber=1,
        Body=b"replacement-content",
    )
    try:
        ctx.client.complete_multipart_upload(
            Bucket=ctx.bucket,
            Key=existing_key,
            UploadId=uid,
            IfNoneMatch="*",
            MultipartUpload={"Parts": [{"PartNumber": 1, "ETag": part["ETag"]}]},
        )
    except Exception as exc:
        info = error_detail(exc, ctx.secrets)
        classification = _conditional_complete_classification(info)
        detail["existing_key_complete"] = {
            "outcome": "error",
            "classification": classification,
            **info,
        }
        _abort_quietly(ctx.client, ctx.bucket, existing_key, uid)
        ctx.active_uploads.pop(uid, None)
        body = _body_bytes(ctx.client.get_object(Bucket=ctx.bucket, Key=existing_key))
        detail["preserved_original"] = body == b"original"
        if body != b"original":
            raise _ProbeFailure({**detail, "message": "rejected but object changed"}) from exc
        if classification == "conditional_rejection":
            return PASS, detail
        if classification == "client_side_rejection":
            return UNVERIFIED, {
                **detail,
                "message": (
                    "client rejected the conditional-complete call before any "
                    "provider answer; conditional multipart is not supported "
                    "by this botocore shape (fail closed)"
                ),
            }
        return UNVERIFIED, {
            **detail,
            "message": (
                "provider answered the conditional complete with a "
                "non-conditional error; conditional multipart Complete is "
                "not verified on this endpoint (fail closed)"
            ),
        }
    ctx.active_uploads.pop(uid, None)
    body = _body_bytes(ctx.client.get_object(Bucket=ctx.bucket, Key=existing_key))
    detail["existing_key_complete"] = "success"
    detail["preserved_original"] = body == b"original"
    raise _ProbeFailure(
        {
            **detail,
            "message": (
                "provider ignored If-None-Match on CompleteMultipartUpload and "
                "overwrote the existing key; conditional multipart is absent"
            ),
        }
    )


def _abort_quietly(client: Any, bucket: str, key: str, upload_id: str) -> None:
    """Best-effort abort of a rejected conditional upload; global cleanup
    also aborts anything left in ``active_uploads`` regardless."""
    # Already gone (e.g. consumed by the rejected complete) is fine.
    with contextlib.suppress(Exception):
        client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)


def _probe_listing_immediate(ctx: _Context) -> tuple[str, dict[str, Any]]:
    key = ctx.prefix + "listing/probe.txt"
    ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"probe")
    if key not in list_all_keys(ctx.client, ctx.bucket, key):
        raise _ProbeFailure(
            {"immediate_visibility": False, "message": "PUT not visible in next listing"}
        )
    return PASS, {"immediate_visibility": True}


def _probe_listing_pagination(ctx: _Context) -> tuple[str, dict[str, Any]]:
    page_prefix = ctx.prefix + "page/"
    expected = {f"{page_prefix}{i:05d}.txt" for i in range(ctx.pagination_keys)}
    listed: list[str] = []
    pages = 0
    try:
        for key in sorted(expected):
            ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"x")
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": ctx.bucket, "Prefix": page_prefix, "MaxKeys": 250}
            if token:
                kwargs["ContinuationToken"] = token
            page = ctx.client.list_objects_v2(**kwargs)
            pages += 1
            listed.extend(str(i["Key"]) for i in page.get("Contents", []))
            if not page.get("IsTruncated"):
                break
            token = page.get("NextContinuationToken")
            if not token:
                raise _ProbeFailure({"message": "truncated page without continuation token"})
    finally:
        try:
            existing = [
                k for k in list_all_keys(ctx.client, ctx.bucket, page_prefix) if k in expected
            ]
            for start in range(0, len(existing), 1000):
                ctx.client.delete_objects(
                    Bucket=ctx.bucket,
                    Delete={"Objects": [{"Key": k} for k in existing[start : start + 1000]]},
                )
        except Exception:
            pass  # global cleanup repeats under the whole prefix
    if set(listed) != expected:
        raise _ProbeFailure(
            {
                "expected_keys": len(expected),
                "listed_keys": len(listed),
                "missing": sorted(expected - set(listed))[:5],
                "extra": sorted(set(listed) - expected)[:5],
                "message": "pagination did not exhaust to the created key set",
            }
        )
    return PASS, {"keys_created": len(expected), "pages": pages, "exhaustive": True}


def _paginate(client: Any, bucket: str, prefix: str, max_keys: int) -> tuple[list[str], int]:
    listed: list[str] = []
    pages = 0
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix, "MaxKeys": max_keys}
        if token:
            kwargs["ContinuationToken"] = token
        page = client.list_objects_v2(**kwargs)
        pages += 1
        listed.extend(str(i["Key"]) for i in page.get("Contents", []))
        if not page.get("IsTruncated"):
            return listed, pages
        token = page.get("NextContinuationToken")
        if not token:
            raise RuntimeError("truncated page without continuation token")


def _bulk_delete(client: Any, keys: list[str], bucket: str) -> list[str]:
    """DeleteKeys in <=1000 chunks; returns keys whose delete errored/survived."""
    failed: list[str] = []
    for start in range(0, len(keys), 1000):
        chunk = keys[start : start + 1000]
        try:
            response = client.delete_objects(
                Bucket=bucket, Delete={"Objects": [{"Key": k} for k in chunk]}
            )
        except Exception:
            response = None
        if response is None:
            for key in chunk:
                try:
                    client.delete_object(Bucket=bucket, Key=key)
                except Exception:
                    failed.append(key)
            continue
        failed.extend(
            str(e.get("Key"))
            for e in (response.get("Errors") or [])
            if isinstance(e, dict) and e.get("Key")
        )
    return failed


def _probe_listing_pagination_after_deletes(ctx: _Context) -> tuple[str, dict[str, Any]]:
    """Pagination correctness over a key set that has already been thinned.

    Stage 1 (graded): create ``pagination_keys`` keys, delete every third,
    then paginate what remains - the listing must be exactly the survivors,
    no duplicates, no gaps. This is the GC's post-delete listing shape.

    Stage 2 (observational only): delete keys *during* pagination and
    record what happened. Listings are not snapshots, so appearance or
    disappearance mid-pagination is not by itself a defect; the numbers
    inform how much re-HEAD/re-list discipline the GC needs.
    """
    page_prefix = ctx.prefix + "pagination-after-delete/"
    keys = [f"{page_prefix}{i:05d}.txt" for i in range(ctx.pagination_keys)]
    detail: dict[str, Any] = {}
    try:
        for key in keys:
            ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"x")
        to_delete = [k for i, k in enumerate(keys) if i % 3 == 0]
        failed = _bulk_delete(ctx.client, to_delete, ctx.bucket)
        if failed:
            raise _ProbeFailure(
                {
                    "stage": "delete",
                    "failed_deletes": failed[:5],
                    "message": "bulk delete reported per-key errors",
                }
            )
        expected = set(keys) - set(to_delete)
        listed, pages = _paginate(ctx.client, ctx.bucket, page_prefix, 250)
        duplicates = len(listed) - len(set(listed))
        missing = sorted(expected - set(listed))
        extra = sorted(set(listed) - expected)
        detail["stage1_before_listing_deletes"] = {
            "keys_created": len(keys),
            "deleted": len(to_delete),
            "survivors_expected": len(expected),
            "pages": pages,
            "listed": len(listed),
            "duplicates": duplicates,
            "missing_sample": missing[:5],
            "extra_sample": extra[:5],
        }
        if duplicates or missing or extra:
            raise _ProbeFailure(
                {
                    **detail,
                    "message": "post-delete pagination is not exact (see stage1)",
                }
            )
    finally:
        try:
            existing = [
                k for k in list_all_keys(ctx.client, ctx.bucket, page_prefix) if k in set(keys)
            ]
            _bulk_delete(ctx.client, existing, ctx.bucket)
        except Exception:
            pass  # global cleanup repeats under the whole prefix

    # Stage 2: observational mid-pagination deletes.
    s2_prefix = ctx.prefix + "pagination-during-delete/"
    s2_count = max(12, min(300, ctx.pagination_keys))
    s2_keys = [f"{s2_prefix}{i:04d}.txt" for i in range(s2_count)]
    try:
        for key in s2_keys:
            ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"x")
        mid_deleted = s2_keys[10:35] if s2_count >= 35 else s2_keys[5:]
        listed2: list[str] = []
        token: str | None = None
        first_page = True
        while True:
            kwargs: dict[str, Any] = {"Bucket": ctx.bucket, "Prefix": s2_prefix, "MaxKeys": 50}
            if token:
                kwargs["ContinuationToken"] = token
            page = ctx.client.list_objects_v2(**kwargs)
            listed2.extend(str(i["Key"]) for i in page.get("Contents", []))
            if first_page:
                first_page = False
                _bulk_delete(ctx.client, mid_deleted, ctx.bucket)
            if not page.get("IsTruncated"):
                break
            token = page.get("NextContinuationToken")
            if not token:
                break
        listed2_set = set(listed2)
        survivors = set(s2_keys) - set(mid_deleted)
        detail["stage2_during_pagination_deletes"] = {
            "keys_created": s2_count,
            "deleted_after_first_page": len(mid_deleted),
            "deleted_keys_still_listed": len(listed2_set & set(mid_deleted)),
            "duplicates": len(listed2) - len(listed2_set),
            "survivors_never_listed": len(survivors - listed2_set),
            "note": "listings are not snapshots; observational only, not graded",
        }
    finally:
        try:
            existing = [
                k for k in list_all_keys(ctx.client, ctx.bucket, s2_prefix) if k in set(s2_keys)
            ]
            _bulk_delete(ctx.client, existing, ctx.bucket)
        except Exception:
            pass
    return PASS, detail


def _probe_concurrent(ctx: _Context) -> tuple[str, dict[str, Any]]:
    base = ctx.prefix + "concurrent/"
    seed = base + "seed.txt"
    ctx.client.put_object(Bucket=ctx.bucket, Key=seed, Body=b"seed")
    created = {f"{base}c{i:02d}.txt" for i in range(16)}

    def _put(key: str) -> None:
        ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"concurrent")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_put, sorted(created)))
        ctx.client.delete_object(Bucket=ctx.bucket, Key=seed)
    immediate = set(list_all_keys(ctx.client, ctx.bucket, base))
    settled = set(list_all_keys(ctx.client, ctx.bucket, base))
    matches = settled == created
    detail = {
        "immediately_listed": len(immediate & created),
        "settled_listed": len(settled & created),
        "seed_visible_after_delete": seed in settled,
        # One observation on one endpoint, not a guarantee Task 2 may assume.
        "observed_final_state_matches": matches,
        "note": "single-run observation; not a linearizability guarantee",
    }
    if not matches or seed in settled:
        raise _ProbeFailure({**detail, "message": "final listing differs from operations"})
    return PASS, detail


def _probe_last_modified(ctx: _Context) -> tuple[str, dict[str, Any]]:
    key = ctx.prefix + "lastmod.txt"
    ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"version-1")
    first = ctx.client.head_object(Bucket=ctx.bucket, Key=key).get("LastModified")
    time.sleep(1.05)
    ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"version-2")
    second = ctx.client.head_object(Bucket=ctx.bucket, Key=key).get("LastModified")
    listed = [
        i
        for i in ctx.client.list_objects_v2(Bucket=ctx.bucket, Prefix=key).get("Contents", [])
        if i.get("Key") == key
    ]
    detail = {
        "first_last_modified": _iso(first),
        "second_last_modified": _iso(second),
        "delta_seconds": (second - first).total_seconds()
        if isinstance(first, datetime) and isinstance(second, datetime)
        else None,
        "equal_timestamps": first == second,
        "tzinfo": str(getattr(second, "tzinfo", None)),
        "listed_last_modified": _iso(listed[0].get("LastModified")) if listed else None,
        "note": "PUTs ~1s apart; server clock: allow skew, never order sub-second",
    }
    if not isinstance(first, datetime) or not isinstance(second, datetime):
        raise _ProbeFailure({**detail, "message": "LastModified not a datetime"})
    return PASS, detail


def _probe_range(ctx: _Context) -> tuple[str, dict[str, Any]]:
    key = ctx.prefix + "range.bin"
    ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"0123456789ABCDEF")
    detail: dict[str, Any] = {}
    valid = ctx.client.get_object(Bucket=ctx.bucket, Key=key, Range="bytes=2-5")
    detail["valid_range"] = {
        "body": _body_bytes(valid).decode("ascii", "replace"),
        "content_range": valid.get("ContentRange"),
    }
    suffix = ctx.client.get_object(Bucket=ctx.bucket, Key=key, Range="bytes=-4")
    detail["suffix_range"] = {"body": _body_bytes(suffix).decode("ascii", "replace")}
    detail["beyond_eof"] = classify_range_beyond_eof(
        ctx.client, ctx.bucket, key, secrets=ctx.secrets
    )
    try:
        partial = ctx.client.get_object(Bucket=ctx.bucket, Key=key, Range="bytes=14-100")
        detail["partial_beyond_eof"] = {
            "outcome": "body",
            "body": _body_bytes(partial).decode("ascii", "replace"),
            "content_range": partial.get("ContentRange"),
        }
    except Exception as exc:
        detail["partial_beyond_eof"] = {"outcome": "error", **error_detail(exc, ctx.secrets)}
    head = ctx.client.head_object(Bucket=ctx.bucket, Key=key)
    try:
        ctx.client.head_object(Bucket=ctx.bucket, Key=ctx.prefix + "range-missing.bin")
        head_missing: dict[str, Any] = {"outcome": "no_error"}
    except Exception as exc:
        head_missing = {"outcome": "error", **error_detail(exc, ctx.secrets)}
    detail["head"] = {
        "size": head.get("ContentLength"),
        "etag": _etag_shape(head.get("ETag")),
        "last_modified_present": head.get("LastModified") is not None,
        "missing_key": head_missing,
    }
    if (
        detail["valid_range"]["body"] != "2345"
        or detail["suffix_range"]["body"] != "CDEF"
        or detail["beyond_eof"]["classification"] == "error_other"
    ):
        raise _ProbeFailure({**detail, "message": "range behavior deviates (see detail)"})
    return PASS, detail


def _probe_copy(ctx: _Context) -> tuple[str, dict[str, Any]]:
    source = ctx.prefix + "copy-source.txt"
    fresh = ctx.prefix + "copy-fresh.txt"
    existing = ctx.prefix + "copy-existing.txt"
    ctx.client.put_object(Bucket=ctx.bucket, Key=source, Body=b"source-content")
    ctx.client.copy_object(
        Bucket=ctx.bucket, Key=fresh, CopySource={"Bucket": ctx.bucket, "Key": source}
    )
    fresh_body = _body_bytes(ctx.client.get_object(Bucket=ctx.bucket, Key=fresh))
    ctx.client.put_object(Bucket=ctx.bucket, Key=existing, Body=b"old-content")
    try:
        ctx.client.copy_object(
            Bucket=ctx.bucket, Key=existing, CopySource={"Bucket": ctx.bucket, "Key": source}
        )
        after = _body_bytes(ctx.client.get_object(Bucket=ctx.bucket, Key=existing))
        overwrite: dict[str, Any] = {
            "outcome": "copied",
            "body_replaced": after == b"source-content",
        }
    except Exception as exc:
        overwrite = {"outcome": "error", **error_detail(exc, ctx.secrets)}
    detail = {
        "copy_to_new_key_content_matches": fresh_body == b"source-content",
        "overwrite_copy": overwrite,
    }
    if fresh_body != b"source-content" or overwrite.get("body_replaced") is not True:
        raise _ProbeFailure({**detail, "message": "copy behavior deviates (see detail)"})
    return PASS, detail


def _probe_delete_missing(ctx: _Context) -> tuple[str, dict[str, Any]]:
    try:
        ctx.client.delete_object(Bucket=ctx.bucket, Key=ctx.prefix + "never-existed.txt")
    except Exception as exc:
        info = error_detail(exc, ctx.secrets)
        raise _ProbeFailure(
            {
                "outcome": "error",
                "idempotent": False,
                "message": "DELETE of a missing key errored",
                **info,
            }
        ) from exc
    return PASS, {"outcome": "no_error", "idempotent": True}


def _probe_versioned_delete(ctx: _Context) -> tuple[str, dict[str, Any]]:
    if ctx.versioning_status != "Enabled":
        # Versioning-off semantics: DELETE must erase - HEAD 404 and no
        # version/delete-marker entries left behind for the key. (The
        # Enabled path below and the scratch-bucket probe cover markers.)
        key = ctx.prefix + "versioned-off.txt"
        ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"versioned-off")
        ctx.client.delete_object(Bucket=ctx.bucket, Key=key)
        try:
            ctx.client.head_object(Bucket=ctx.bucket, Key=key)
            readable = True
        except Exception as exc:
            readable = not _is_not_found(error_detail(exc, ctx.secrets))
        try:
            entries = [
                e for e in _list_versions(ctx.client, ctx.bucket, key) if e.get("Key") == key
            ]
            listing_error: dict[str, Any] | None = None
        except Exception as exc:
            entries = []
            listing_error = error_detail(exc, ctx.secrets)
        detail_off: dict[str, Any] = {
            "versioning_status": ctx.versioning_status or "NotEnabled (absent)",
            "mode": "versioning_not_enabled_erase_check",
            "readable_after_delete": readable,
            "version_entries_after_delete": len(entries),
            "version_listing_error": listing_error,
            "note": (
                "on this bucket DELETE erases; delete-marker behavior is "
                "spiked on the versioned scratch bucket instead "
                "(DOSSIER_S3_VERSIONED_BUCKET). When versioning is on, the "
                "adapter must list versions and must not assume DELETE "
                "erases history."
            ),
        }
        if readable or entries or listing_error is not None:
            raise _ProbeFailure({**detail_off, "message": "versioning-off delete did not erase"})
        return PASS, detail_off
    key = ctx.prefix + "versioned.txt"
    ctx.client.put_object(Bucket=ctx.bucket, Key=key, Body=b"versioned")
    ctx.client.delete_object(Bucket=ctx.bucket, Key=key)
    try:
        ctx.client.head_object(Bucket=ctx.bucket, Key=key)
        readable = True
    except Exception as exc:
        readable = not _is_not_found(error_detail(exc, ctx.secrets))
    markers = [
        i
        for i in _list_versions(ctx.client, ctx.bucket, key)
        if i.get("_kind") == "DeleteMarkers" and i.get("Key") == key
    ]
    detail = {
        "versioning_status": "Enabled",
        "readable_after_delete": readable,
        "delete_marker_listed": bool(markers),
    }
    if readable or not markers:
        raise _ProbeFailure({**detail, "message": "delete-marker behavior deviates"})
    return PASS, detail


def _probe_versioned_scratch_bucket(ctx: _Context) -> tuple[str, dict[str, Any]]:
    """Delete-marker + conditional-vs-marker semantics on a scratch bucket.

    Uses ``DOSSIER_S3_VERSIONED_BUCKET`` - a throwaway bucket the operator
    created with versioning Enabled - so the main bucket can stay
    unversioned. Unset leaves this UNVERIFIED; set-but-not-Enabled is FAIL
    (the probe's prerequisite is part of its contract). Every version and
    marker created here is deleted by VersionId in the ``finally`` cleanup
    and emptiness is re-listed before PASS; PASS additionally requires
    both PUTs to return a VersionId and both versions to be listed (a
    provider that versions silently without reporting ids cannot support
    VersionId-addressed cleanup, so counts are graded, not observational).
    The graded property includes
    ``If-None-Match: *`` against a key whose current version is a delete
    marker: a delete marker means "no live object", so conditional create
    should succeed (AWS semantics); a 412 there is recorded FAIL.
    """
    bucket = ctx.versioned_bucket
    if not bucket:
        return UNVERIFIED, {
            "message": (
                "DOSSIER_S3_VERSIONED_BUCKET is not set; delete-marker and "
                "conditional-vs-marker semantics cannot be verified. Point "
                "it at a throwaway bucket with versioning Enabled."
            ),
        }
    status = ctx.client.get_bucket_versioning(Bucket=bucket).get("Status")
    detail: dict[str, Any] = {
        "scratch_bucket": bucket,
        "versioning_status": status or "NotEnabled (absent)",
    }
    if status != "Enabled":
        raise _ProbeFailure(
            {
                **detail,
                "message": "scratch bucket must have versioning Enabled for this probe",
            }
        )
    prefix = ctx.prefix + "versioned-scratch/"
    key = prefix + "object.txt"
    failure: dict[str, Any] | None = None
    try:
        put1 = ctx.client.put_object(Bucket=bucket, Key=key, Body=b"version-1")
        put2 = ctx.client.put_object(Bucket=bucket, Key=key, Body=b"version-2")
        detail["put_returns_version_id"] = all(bool(r.get("VersionId")) for r in (put1, put2))
        ctx.client.delete_object(Bucket=bucket, Key=key)
        try:
            ctx.client.head_object(Bucket=bucket, Key=key)
            readable = True
        except Exception as exc:
            readable = not _is_not_found(error_detail(exc, ctx.secrets))
        entries = _list_versions(ctx.client, bucket, key)
        markers = [e for e in entries if e.get("_kind") == "DeleteMarkers" and e.get("Key") == key]
        versions = [e for e in entries if e.get("_kind") == "Versions" and e.get("Key") == key]
        detail.update(
            {
                "readable_after_delete": readable,
                "object_versions_listed": len(versions),
                "delete_markers_listed": len(markers),
                "delete_marker_is_latest": any(e.get("IsLatest") for e in markers),
            }
        )
        if (
            readable
            or not markers
            or not detail["delete_marker_is_latest"]
            or len(versions) != 2
            or not detail["put_returns_version_id"]
        ):
            failure = {**detail, "message": "delete-marker behavior deviates"}
        else:
            try:
                ctx.client.put_object(Bucket=bucket, Key=key, Body=b"version-3", IfNoneMatch="*")
                recreated = _body_bytes(ctx.client.get_object(Bucket=bucket, Key=key))
            except Exception as exc:
                info = error_detail(exc, ctx.secrets)
                detail["conditional_against_delete_marker"] = {"outcome": "error", **info}
                failure = {
                    **detail,
                    "message": (
                        "conditional create against a delete-marker current "
                        "version was rejected; provider does not treat a "
                        "marker as absent (fail closed for conditional PUT "
                        "on versioned buckets)"
                    ),
                }
            else:
                detail["conditional_against_delete_marker"] = "success"
                detail["conditional_put_body_matches"] = recreated == b"version-3"
                if recreated != b"version-3":
                    failure = {**detail, "message": "conditional create body mismatch"}
    except _ProbeFailure:
        raise
    except Exception as exc:
        failure = {**detail, "stage": "probe_body", **error_detail(exc, ctx.secrets)}
    finally:
        cleanup: dict[str, Any] = {}
        try:
            leftover = _list_versions(ctx.client, bucket, prefix)
            for entry in leftover:
                try:
                    ctx.client.delete_object(
                        Bucket=bucket, Key=entry["Key"], VersionId=entry["VersionId"]
                    )
                except Exception as exc:
                    cleanup.setdefault("errors", []).append(
                        f"delete version {entry.get('Key')}: {error_detail(exc, ctx.secrets)}"
                    )
            remaining = _list_versions(ctx.client, bucket, prefix)
            cleanup["versions_remaining"] = len(remaining)
        except Exception as exc:
            cleanup["errors"] = [f"cleanup listing: {error_detail(exc, ctx.secrets)}"]
            cleanup["versions_remaining"] = None
        detail["cleanup"] = cleanup
    # ``versions_remaining is None`` only ever accompanies a recorded
    # cleanup error (the listing-failure branch), so the errors check
    # below subsumes it: no separate None guard is needed.
    if detail.get("cleanup", {}).get("versions_remaining") not in (0, None) or detail.get(
        "cleanup", {}
    ).get("errors"):
        raise _ProbeFailure({**detail, "message": "scratch-bucket cleanup did not confirm empty"})
    if failure is not None:
        raise _ProbeFailure(failure)
    return PASS, detail


_PROBES: tuple[tuple[str, Any], ...] = (
    ("bucket_access", _probe_bucket_access),
    ("versioning_status", _probe_versioning),
    ("basic_put_get_head_delete", _probe_basic),
    ("default_checksum_acceptance", _probe_default_checksum),
    ("default_checksum_multipart", _probe_default_checksum_multipart),
    ("conditional_create_if_none_match", _probe_conditional),
    ("conditional_write_concurrent_delete", _probe_conditional_concurrent_delete),
    ("multipart_lifecycle", _probe_multipart),
    ("conditional_multipart_complete", _probe_conditional_multipart),
    ("listing_immediate_visibility", _probe_listing_immediate),
    ("listing_pagination", _probe_listing_pagination),
    ("listing_pagination_after_deletes", _probe_listing_pagination_after_deletes),
    ("concurrent_put_delete_listing", _probe_concurrent),
    ("last_modified_granularity", _probe_last_modified),
    ("range_get_and_head", _probe_range),
    ("copy_object", _probe_copy),
    ("delete_missing_key", _probe_delete_missing),
    ("versioned_delete_marker", _probe_versioned_delete),
    ("versioned_scratch_bucket", _probe_versioned_scratch_bucket),
)


def _summary(probes: list[dict[str, Any]]) -> dict[str, int]:
    counts = {PASS: 0, FAIL: 0, UNVERIFIED: 0}
    for probe in probes:
        counts[probe["status"]] = counts.get(probe["status"], 0) + 1
    return {**counts, "total": len(probes)}


def run_spike(
    client: Any,
    *,
    bucket: str,
    prefix: str | None = None,
    pagination_keys: int = _DEFAULT_PAGINATION_KEYS,
    secrets: tuple[str, ...] = (),
    config_summary: dict[str, Any] | None = None,
    config: SpikeConfig | None = None,
) -> dict[str, Any]:
    """Run every probe against ``client``; always appends a cleanup result."""
    run_prefix = prefix or f"spike-{uuid.uuid4().hex}/"
    ctx = _Context(
        client=client,
        bucket=bucket,
        prefix=run_prefix,
        secrets=secrets,
        pagination_keys=pagination_keys,
        config=config,
        versioned_bucket=config.versioned_bucket if config else None,
    )
    probes: list[dict[str, Any]] = []
    bucket_reachable = False
    try:
        for name, probe in _PROBES:
            if probes and not bucket_reachable:
                probes.append(
                    {
                        "probe": name,
                        "status": UNVERIFIED,
                        "detail": {"message": "skipped: bucket access failed"},
                    }
                )
                continue
            try:
                status, detail = probe(ctx)
            except _ProbeFailure as exc:
                status, detail = FAIL, exc.detail
            except Exception as exc:  # a failed probe never crashes the report
                status, detail = FAIL, {"message": "unexpected error", **error_detail(exc, secrets)}
            probes.append({"probe": name, "status": status, "detail": detail})
            if name == "bucket_access":
                bucket_reachable = status == PASS
    finally:
        cleanup = cleanup_prefix(
            client,
            bucket,
            run_prefix,
            uploads=dict(ctx.active_uploads),
            secrets=secrets,
        )
    cleanup_ok = bool(cleanup.get("confirmed_empty")) and not cleanup["errors"]
    probes.append({"probe": "cleanup", "status": PASS if cleanup_ok else FAIL, "detail": cleanup})
    return {
        "config": config_summary or {},
        "prefix": run_prefix,
        "bucket": bucket,
        "pagination_keys": pagination_keys,
        "probes": probes,
        "summary": _summary(probes),
    }


def format_report(report: dict[str, Any], *, fmt: str = "table") -> str:
    if fmt == "json":
        return json.dumps(report, indent=2, default=str)
    config = report.get("config") or {}
    lines = [
        "Dossier S3 provider spike",
        f"endpoint: {config.get('endpoint')}",
        f"bucket: {report.get('bucket')}",
        f"region: {config.get('region')}",
        f"addressing: {config.get('addressing_style')}",
        f"versioned_bucket: {config.get('versioned_bucket')}",
        f"prefix: {report.get('prefix')}",
        f"credentials: source={config.get('credential_source')} "
        f"access_present={config.get('access_key_present')} "
        f"secret_present={config.get('secret_key_present')}",
        "",
        f"{'PROBE':<36} {'STATUS':<11} DETAIL",
    ]
    for probe in report["probes"]:
        detail = json.dumps(probe["detail"], default=str)
        if len(detail) > 240:
            detail = detail[:237] + "..."
        lines.append(f"{probe['probe']:<36} {probe['status']:<11} {detail}")
    summary = report["summary"]
    lines += [
        "",
        f"summary: PASS={summary.get(PASS, 0)} FAIL={summary.get(FAIL, 0)} "
        f"UNVERIFIED={summary.get(UNVERIFIED, 0)} total={summary.get('total', 0)}",
    ]
    return "\n".join(lines)


def _cannot_run_report(
    config_summary: dict[str, Any], message: str, *, probe_status: str
) -> dict[str, Any]:
    probes = [
        {
            "probe": "config",
            "status": probe_status,
            "detail": {"message": message, "missing": config_summary.get("missing", [])},
        }
    ]
    probes.extend(
        {"probe": name, "status": UNVERIFIED, "detail": {"message": "skipped: spike could not run"}}
        for name in [n for n, _ in _PROBES] + ["cleanup"]
    )
    return {
        "config": config_summary,
        "prefix": None,
        "bucket": config_summary.get("bucket"),
        "pagination_keys": _DEFAULT_PAGINATION_KEYS,
        "probes": probes,
        "summary": _summary(probes),
    }


def main(argv: list[str] | None = None, env: dict[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/spike_s3.py")
    parser.add_argument("--format", choices=("table", "json"), default="table")
    parser.add_argument(
        "--pagination-keys",
        type=int,
        default=_DEFAULT_PAGINATION_KEYS,
        help="keys created for the >1000-key pagination probe (default 1005)",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="only validate env/credentials presence; no network calls",
    )
    args = parser.parse_args(argv)
    environ = dict(os.environ if env is None else env)
    summary = describe_env(environ)
    if args.check_config:
        print(
            json.dumps(
                {"ready": not summary["missing"], "missing": summary["missing"], "config": summary},
                indent=2,
            )
        )
        return 2 if summary["missing"] else 0
    if args.pagination_keys < 1:
        parser.error("--pagination-keys must be >= 1")
    if summary["missing"]:
        report = _cannot_run_report(
            summary,
            "missing configuration: " + ", ".join(summary["missing"]),
            probe_status=FAIL,
        )
        print(format_report(report, fmt=args.format))
        return 2
    config = load_config(environ)
    try:
        client = create_client(config)
    except SpikeDependencyError as exc:
        print(
            format_report(
                _cannot_run_report(summary, str(exc), probe_status=UNVERIFIED), fmt=args.format
            )
        )
        return 2
    report = run_spike(
        client,
        bucket=config.bucket,
        pagination_keys=args.pagination_keys,
        secrets=config.secret_values,
        config_summary=config.public_dict(),
        config=config,
    )
    print(format_report(report, fmt=args.format))
    return 1 if report["summary"].get(FAIL, 0) else 0


if __name__ == "__main__":
    sys.exit(main())
