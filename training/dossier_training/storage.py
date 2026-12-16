"""Minimal synchronous S3 client for the train profile.

Training lives in its own environment and must never import ``app/`` (the
import-linter contract), so the bucket access the train worker needs -
listing-based dataset discovery, per-episode materialization, and
run/model uploads - is duplicated here in miniature against boto3 directly.
The semantics intentionally mirror ``app/storage``: SHA-256 is computed
while streaming (an ETag is never a content hash), listings exhaust every
page before returning, and errors are fixed messages that never carry
credential material or provider text.

Configuration comes from the same PostgreSQL settings store the app uses:
the ``settings_values`` rows for S3 endpoint/bucket/region/addressing-style
and the encrypted ``settings_secrets`` rows for the access/secret key pair.
``DOSSIER_SETTINGS_KEY`` is bootstrap-only decryption material; the database
DSN is ``DOSSIER_DATABASE_URL``. Runtime ``DOSSIER_S3_*`` environment
variables are not live configuration (the API/worker one-time legacy import
moves old values into PostgreSQL). Secrets are held in memory only and never
logged; no settings.json or secret file is read here.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Callable, Iterable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import psycopg
from cryptography.fernet import Fernet, InvalidToken

DATASETS_PREFIX = "datasets"
MODELS_PREFIX = "models"
RUNS_PREFIX = "runs"
_CHUNK = 1024 * 1024

DEFAULT_DATABASE_URL = "postgresql+psycopg://dossier:dossier@localhost:5432/dossier"
DEFAULT_CONFIG_DIR = Path("/config")
_S3_KEYS = (
    "s3_endpoint_url",
    "s3_bucket",
    "s3_region",
    "s3_addressing_style",
)
_S3_SECRET_KEYS = ("s3_access_key", "s3_secret_key")
_TRAINING_LEGACY_FIELDS = (
    "s3_endpoint_url",
    "s3_bucket",
    "s3_region",
    "s3_addressing_style",
    "datasets_dir",
    "models_dir",
)
_LEGACY_SECRET_ENV: dict[str, tuple[str, ...]] = {
    "s3_access_key": ("DOSSIER_S3_ACCESS_KEY", "DOSSIER_S3_ACCESS_KEY_ID"),
    "s3_secret_key": ("DOSSIER_S3_SECRET_KEY", "DOSSIER_S3_SECRET_ACCESS_KEY"),
}
logger = logging.getLogger("dossier.train")


class TrainingStorageError(RuntimeError):
    """A bucket operation failed; the message is fixed and secret-free."""


def _failure() -> TrainingStorageError:
    return TrainingStorageError("object storage operation failed")


def _not_found() -> TrainingStorageError:
    return TrainingStorageError("object was not found in object storage")


def _error_code(exc: BaseException) -> str | None:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error") or {}
        if isinstance(error, dict) and error.get("Code") is not None:
            return str(error["Code"])
    return None


def _database_dsn() -> str:
    url = os.environ.get("DOSSIER_DATABASE_URL", DEFAULT_DATABASE_URL)
    for prefix in ("postgresql+psycopg://", "postgresql+asyncpg://"):
        if url.startswith(prefix):
            return "postgresql://" + url[len(prefix) :]
    return url


def _settings_key() -> str:
    return os.environ.get("DOSSIER_SETTINGS_KEY", "").strip()


def _fernet_key() -> bytes:
    key_text = _settings_key()
    if not key_text:
        raise TrainingStorageError("DOSSIER_SETTINGS_KEY is not configured")
    if len(key_text) < 32:
        raise TrainingStorageError("DOSSIER_SETTINGS_KEY is invalid")
    return base64.urlsafe_b64encode(hashlib.sha256(key_text.encode("utf-8")).digest())


def _encrypt_secret(plaintext: str) -> str:
    return Fernet(_fernet_key()).encrypt(plaintext.encode("utf-8")).decode("ascii")


def _decrypt_secret(ciphertext: str) -> str:
    try:
        return Fernet(_fernet_key()).decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except InvalidToken, ValueError, UnicodeError:
        raise TrainingStorageError("stored S3 credentials cannot be decrypted") from None


def _legacy_config_dir() -> Path:
    raw = os.environ.get("DOSSIER_CONFIG_DIR", "").strip()
    if raw and raw != ".":
        return Path(raw)
    return DEFAULT_CONFIG_DIR


def _read_legacy_secret_file(path: Path) -> str | None:
    try:
        if not path.is_file() or path.stat().st_size > 1024 * 1024:
            return None
        value = path.read_text(encoding="utf-8").strip()
    except OSError, UnicodeDecodeError:
        return None
    return value or None


def _read_legacy_settings_document(
    settings_path: Path, problems: list[str]
) -> dict[str, Any] | None:
    """Mirror app legacy settings.json guards (regular file, 1 MiB, schema, marker type)."""

    try:
        stat = settings_path.stat()
    except FileNotFoundError:
        return None
    except OSError:
        problems.append("legacy settings file settings.json cannot be read")
        return None
    if not settings_path.is_file():
        problems.append("legacy settings file settings.json is not a regular file")
        return None
    if stat.st_size > 1024 * 1024:
        problems.append("legacy settings file settings.json is too large")
        return None
    try:
        text = settings_path.read_text(encoding="utf-8")
    except OSError, UnicodeDecodeError:
        problems.append("legacy settings file settings.json cannot be read")
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        problems.append("legacy settings file settings.json is not valid JSON")
        return None
    if not isinstance(parsed, dict):
        problems.append("legacy settings file settings.json must contain a JSON object")
        return None
    version = parsed.get("schema_version")
    if not (isinstance(version, int) and not isinstance(version, bool) and version >= 1):
        problems.append("legacy settings file settings.json has an unsupported schema_version")
        return None
    marker = parsed.get("setup_completed_at")
    if marker is not None and not isinstance(marker, str):
        problems.append("legacy settings file settings.json has an invalid setup_completed_at")
        return None
    return parsed


def _normalize_training_value(name: str, value: Any) -> str | None:
    """Validate/normalize a legacy value exactly like app Settings validators.

    Returns the JSON-serializable normalized value, or None when the value
    would be rejected by ``Settings`` (caller skips it names-only).
    """

    if not isinstance(value, str):
        return None
    if name == "s3_endpoint_url":
        return value.strip()
    if name == "s3_bucket":
        return value.strip()
    if name == "s3_region":
        return value if value.strip() else "us-east-1"
    if name == "s3_addressing_style":
        if not value.strip():
            return "path"
        if value in {"path", "virtual", "auto"}:
            return value
        return None
    if name in {"datasets_dir", "models_dir"}:
        try:
            return str(Path(value))
        except TypeError, ValueError:
            return None
    return None


def _collect_training_legacy_sources() -> tuple[
    dict[str, Any], dict[str, str], str | None, list[str]
]:
    """Read legacy settings.json/env/secret files for training-owned fields."""

    config_dir = _legacy_config_dir()
    problems: list[str] = []
    marker: str | None = None
    settings_path = config_dir / "settings.json"
    document = _read_legacy_settings_document(settings_path, problems)
    raw: dict[str, Any] = document if document is not None else {}
    if document is not None:
        legacy_marker = document.get("setup_completed_at")
        if isinstance(legacy_marker, str) and legacy_marker.strip():
            marker = legacy_marker.strip()

    values: dict[str, Any] = {}
    for field_name in _TRAINING_LEGACY_FIELDS:
        if field_name in raw:
            values[field_name] = raw[field_name]
    env = os.environ
    for field_name in _TRAINING_LEGACY_FIELDS:
        env_value = env.get(f"DOSSIER_{field_name.upper()}")
        if isinstance(env_value, str) and env_value.strip():
            values[field_name] = env_value

    paths: dict[str, list[Path]] = {
        "s3_access_key": [config_dir / "secrets" / "s3_access_key"],
        "s3_secret_key": [config_dir / "secrets" / "s3_secret_key"],
    }
    for secret_name, field_name, env_name in (
        ("s3_access_key", "s3_access_key_file", "DOSSIER_S3_ACCESS_KEY_FILE"),
        ("s3_secret_key", "s3_secret_key_file", "DOSSIER_S3_SECRET_KEY_FILE"),
    ):
        for candidate in (env.get(env_name), raw.get(field_name)):
            if isinstance(candidate, str) and candidate.strip():
                paths[secret_name].append(Path(candidate.strip()))
    secrets: dict[str, str] = {}
    for secret_name in _S3_SECRET_KEYS:
        value: str | None = None
        for path in paths[secret_name]:
            value = _read_legacy_secret_file(path)
            if value:
                break
        for variable in _LEGACY_SECRET_ENV.get(secret_name, ()):
            candidate = env.get(variable)
            if isinstance(candidate, str) and candidate.strip():
                value = candidate.strip()
                break
        if value:
            secrets[secret_name] = value
    return values, secrets, marker, problems


def _coerce_legacy_marker(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _ensure_training_legacy_imported_sync() -> None:
    """Idempotently migrate legacy training settings into PostgreSQL.

    Does not set the app-wide ``legacy_imported_at`` marker (the API/worker
    perform the full all-field import); missing keys are filled transactionally
    under the state-row lock without overriding existing values.
    """

    try:
        with (
            psycopg.connect(_database_dsn(), connect_timeout=10) as connection,
            connection.transaction(),
        ):
            connection.execute(
                "INSERT INTO settings_state (id, revision) VALUES (1, 0) "
                "ON CONFLICT (id) DO NOTHING"
            )
            state_row = connection.execute(
                "SELECT legacy_imported_at, setup_completed_at "
                "FROM settings_state WHERE id = 1 FOR UPDATE"
            ).fetchone()
            if state_row is not None and state_row[0] is not None:
                return
            existing_rows = connection.execute(
                "SELECT key FROM settings_values WHERE key = ANY(%s)",
                (list(_TRAINING_LEGACY_FIELDS),),
            ).fetchall()
            existing_values = {str(row[0]) for row in existing_rows}
            existing_secret_rows = connection.execute(
                "SELECT key FROM settings_secrets WHERE key = ANY(%s)",
                (list(_S3_SECRET_KEYS),),
            ).fetchall()
            existing_secrets = {str(row[0]) for row in existing_secret_rows}

            values, secrets, marker_text, problems = _collect_training_legacy_sources()
            for problem in problems:
                logger.warning("legacy training settings import: %s", problem)
            accepted_values: dict[str, str] = {}
            for name, value in sorted(values.items()):
                if name in existing_values:
                    continue
                normalized = _normalize_training_value(name, value)
                if normalized is None:
                    logger.warning("legacy setting %s is invalid; skipped", name)
                    continue
                accepted_values[name] = normalized
            new_secrets = {
                name: value
                for name, value in secrets.items()
                if name not in existing_secrets and value
            }
            if new_secrets:
                # Fail closed before any write when the key is absent/invalid.
                _fernet_key()
            for name, value in accepted_values.items():
                connection.execute(
                    "INSERT INTO settings_values (key, value, updated_by) "
                    "VALUES (%s, %s::jsonb, 'legacy-import') "
                    "ON CONFLICT (key) DO NOTHING",
                    (name, json.dumps(value)),
                )
            for name, plaintext in new_secrets.items():
                connection.execute(
                    "INSERT INTO settings_secrets (key, ciphertext, updated_by) "
                    "VALUES (%s, %s, 'legacy-import') "
                    "ON CONFLICT (key) DO NOTHING",
                    (name, _encrypt_secret(plaintext)),
                )
            marker = _coerce_legacy_marker(marker_text)
            if marker is not None and state_row is not None and state_row[1] is None:
                connection.execute(
                    "UPDATE settings_state SET setup_completed_at = %s WHERE id = 1",
                    (marker,),
                )
            if accepted_values or new_secrets or marker is not None:
                connection.execute(
                    "UPDATE settings_state SET revision = revision + 1, "
                    "updated_at = now(), updated_by = 'legacy-import' WHERE id = 1"
                )
                logger.warning(
                    "imported legacy training settings into PostgreSQL: settings=%s secrets=%s",
                    ", ".join(sorted(accepted_values)) or "none",
                    ", ".join(sorted(new_secrets)) or "none",
                )
    except TrainingStorageError:
        raise
    except psycopg.Error:
        raise TrainingStorageError("settings store is unavailable") from None


def _json_value(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def read_persisted_value(key: str) -> Any | None:
    """Read one persisted non-secret settings value from PostgreSQL.

    Training paths/settings are UI-owned in PostgreSQL; ``DOSSIER_*``
    environment variables are not a live source. Raises a secret-free
    TrainingStorageError when the store is unavailable.
    """

    _ensure_training_legacy_imported_sync()
    try:
        with psycopg.connect(_database_dsn(), connect_timeout=10) as connection:
            row = connection.execute(
                "SELECT value FROM settings_values WHERE key = %s", (key,)
            ).fetchone()
    except psycopg.Error:
        raise TrainingStorageError("settings store is unavailable") from None
    if row is None:
        return None
    value = _json_value(row[0])
    if isinstance(value, str) and not value.strip():
        return None
    return value


def persisted_path_setting(key: str, default: Path) -> Path:
    """Resolve a persisted path setting from PostgreSQL, else ``default``."""

    value = read_persisted_value(key)
    return Path(str(value)) if value is not None else default


def resolve_s3_settings(config_dir: Path | str | None = None) -> dict[str, Any]:
    """Effective S3 settings from PostgreSQL (bootstrap DSN + settings key).

    Keys: ``endpoint_url``, ``bucket``, ``region``, ``addressing_style``,
    ``access_key``, ``secret_key``. A missing/invalid settings key or
    failed decryption fails closed with a secret-free error. ``config_dir``
    is accepted for caller compatibility and ignored (no file reads).
    """

    del config_dir
    _ensure_training_legacy_imported_sync()
    try:
        with psycopg.connect(_database_dsn(), connect_timeout=10) as connection:
            value_rows = connection.execute(
                "SELECT key, value FROM settings_values WHERE key = ANY(%s)",
                (list(_S3_KEYS),),
            ).fetchall()
            secret_rows = connection.execute(
                "SELECT key, ciphertext FROM settings_secrets WHERE key = ANY(%s)",
                (list(_S3_SECRET_KEYS),),
            ).fetchall()
    except psycopg.Error:
        raise TrainingStorageError("settings store is unavailable") from None

    values = {str(row[0]): _json_value(row[1]) for row in value_rows}
    secrets = {str(row[0]): str(row[1]) for row in secret_rows}
    endpoint = str(values.get("s3_endpoint_url", "") or "").strip()
    bucket = str(values.get("s3_bucket", "") or "").strip()
    region = str(values.get("s3_region", "us-east-1") or "").strip() or "us-east-1"
    addressing_style = (
        str(values.get("s3_addressing_style", "path") or "").strip().lower() or "path"
    )
    access_key = _decrypt_secret(secrets["s3_access_key"]) if "s3_access_key" in secrets else None
    secret_key = _decrypt_secret(secrets["s3_secret_key"]) if "s3_secret_key" in secrets else None
    return {
        "endpoint_url": endpoint,
        "bucket": bucket,
        "region": region,
        "addressing_style": addressing_style,
        "access_key": access_key,
        "secret_key": secret_key,
    }


class TrainingObjectStore:
    """Synchronous bucket client over an injected boto3-shaped client."""

    def __init__(self, client: Any, bucket: str) -> None:
        if not str(bucket).strip():
            raise TrainingStorageError("S3 bucket is not configured")
        self._client = client
        self._bucket = str(bucket).strip()

    @classmethod
    def from_env(cls) -> TrainingObjectStore:
        resolved = resolve_s3_settings()
        endpoint = resolved["endpoint_url"]
        # Scheme-less endpoints are plain-http S3 (mirrors app/storage/s3.py).
        if endpoint and "://" not in endpoint:
            endpoint = "http://" + endpoint.lstrip("/")
        if not endpoint:
            raise TrainingStorageError("S3 endpoint URL is not configured")
        bucket = resolved["bucket"]
        region = resolved["region"]
        addressing_style = resolved["addressing_style"]
        if addressing_style not in {"path", "virtual", "auto"}:
            raise TrainingStorageError("object storage is not configured")
        access_key = resolved["access_key"]
        if not access_key:
            raise TrainingStorageError("S3 access key is not configured")
        secret_key = resolved["secret_key"]
        if not secret_key:
            raise TrainingStorageError("S3 secret key is not configured")
        try:
            import boto3
            from botocore.config import Config
        except ImportError:
            raise TrainingStorageError("boto3 is not installed") from None
        kwargs: dict[str, Any] = {
            "signature_version": "s3v4",
            "connect_timeout": 5,
            "read_timeout": 120,
            "retries": {"max_attempts": 4, "mode": "standard"},
            "request_checksum_calculation": "when_required",
            "response_checksum_validation": "when_required",
        }
        if addressing_style in {"path", "virtual"}:
            kwargs["s3"] = {"addressing_style": addressing_style}
        try:
            client_config = Config(**kwargs)
        except TypeError:  # older botocore without checksum knobs
            kwargs.pop("request_checksum_calculation", None)
            kwargs.pop("response_checksum_validation", None)
            client_config = Config(**kwargs)
        try:
            client = boto3.client(
                "s3",
                endpoint_url=endpoint,
                region_name=region,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                config=client_config,
            )
        except Exception:
            raise TrainingStorageError("object storage is not configured") from None
        return cls(client, bucket)

    # -------------------------------------------------------------- queries

    def head_size(self, key: str) -> int | None:
        try:
            response = self._client.head_object(Bucket=self._bucket, Key=key)
        except Exception as exc:
            if _error_code(exc) in {"NoSuchKey", "NotFound", "404"}:
                return None
            raise _failure() from None
        size = response.get("ContentLength") if isinstance(response, dict) else None
        if not isinstance(size, int):
            raise _failure()
        return size

    def exists(self, key: str) -> bool:
        return self.head_size(key) is not None

    def list_keys(self, prefix: str = "") -> list[str]:
        """Every key under ``prefix``, exhausted page by page."""

        keys: list[str] = []
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self._bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            try:
                page = self._client.list_objects_v2(**kwargs)
            except Exception:
                raise _failure() from None
            if not isinstance(page, dict):
                raise _failure()
            for item in page.get("Contents") or []:
                if not isinstance(item, dict) or item.get("Key") is None:
                    raise _failure()
                keys.append(str(item["Key"]))
            if not page.get("IsTruncated"):
                return keys
            next_token = page.get("NextContinuationToken")
            if not next_token or str(next_token) == token:
                # A truncated page without a token can never be exhausted, and
                # a repeated token would loop forever: fail closed.
                raise _failure()
            token = str(next_token)

    # -------------------------------------------------------------- transfer

    def download(self, key: str, destination: Path) -> tuple[str, int]:
        """Stream ``key`` to ``destination`` (temp + replace), hashing en route."""

        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp-training")
        digest = hashlib.sha256()
        size = 0
        body = None
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
            body = response.get("Body") if isinstance(response, dict) else None
            if body is None:
                raise _failure()
            with temporary.open("wb") as handle:
                while chunk := body.read(_CHUNK):
                    digest.update(chunk)
                    size += len(chunk)
                    handle.write(chunk)
            os.replace(temporary, target)
        except TrainingStorageError:
            temporary.unlink(missing_ok=True)
            raise
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            if _error_code(exc) in {"NoSuchKey", "NotFound", "404"}:
                raise _not_found() from None
            raise _failure() from None
        finally:
            if body is not None:
                with suppress(Exception):
                    body.close()
        return digest.hexdigest(), size

    def read_bytes(self, key: str, *, max_bytes: int = 16 * 1024 * 1024) -> bytes:
        """Fetch one small object whole (labels pointers/manifests)."""

        body = None
        chunks: list[bytes] = []
        size = 0
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
            body = response.get("Body") if isinstance(response, dict) else None
            if body is None:
                raise _failure()
            while chunk := body.read(_CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise _failure()
                chunks.append(chunk)
        except TrainingStorageError:
            raise
        except Exception as exc:
            if _error_code(exc) in {"NoSuchKey", "NotFound", "404"}:
                raise _not_found() from None
            raise _failure() from None
        finally:
            if body is not None:
                with suppress(Exception):
                    body.close()
        return b"".join(chunks)

    def upload(self, path: Path, key: str) -> tuple[str, int]:
        """PUT one local file to ``key``; returns ``(sha256, size)``.

        The local digest is computed while reading for the size check and
        the transfer itself goes through boto3's multipart-capable
        ``upload_file``; the destination HEAD size must match afterwards.
        """

        source = Path(path)
        digest = hashlib.sha256()
        size = 0
        try:
            with source.open("rb") as handle:
                while chunk := handle.read(_CHUNK):
                    digest.update(chunk)
                    size += len(chunk)
        except OSError:
            raise TrainingStorageError("local read failed") from None
        try:
            self._client.upload_file(str(source), self._bucket, key)
        except Exception:
            raise _failure() from None
        if self.head_size(key) != size:
            raise _failure()
        return digest.hexdigest(), size

    def list_objects(self, prefix: str = "") -> list[tuple[str, int]]:
        """Every ``(key, size)`` under ``prefix``, exhausted page by page.

        Sizes are required (the scratch preflight sums them): a listing
        item without an integer ``Size`` fails closed instead of silently
        counting as zero bytes.
        """

        entries: list[tuple[str, int]] = []
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self._bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            try:
                page = self._client.list_objects_v2(**kwargs)
            except Exception:
                raise _failure() from None
            if not isinstance(page, dict):
                raise _failure()
            for item in page.get("Contents") or []:
                if not isinstance(item, dict) or item.get("Key") is None:
                    raise _failure()
                size = item.get("Size")
                if not isinstance(size, int):
                    raise _failure()
                entries.append((str(item["Key"]), size))
            if not page.get("IsTruncated"):
                return entries
            next_token = page.get("NextContinuationToken")
            if not next_token or str(next_token) == token:
                # No token (or a repeated one) can never exhaust the listing.
                raise _failure()
            token = str(next_token)

    def delete(self, key: str) -> None:
        """Delete one object; a missing key is not an error."""

        try:
            self._client.delete_object(Bucket=self._bucket, Key=key)
        except Exception as exc:
            if _error_code(exc) in {"NoSuchKey", "NotFound", "404"}:
                return
            raise _failure() from None

    def delete_prefix(self, prefix: str) -> int:
        """Delete every object under ``prefix``; returns the count removed.

        ``DeleteObjects`` is partial: per-object ``Errors`` are retried
        individually, and the prefix is re-listed afterwards - anything
        left (or any unrecoverable error) fails the cleanup loudly
        instead of reporting a half-cleaned prefix as done.
        """

        keys = self.list_keys(prefix)
        deleted = 0
        for start in range(0, len(keys), 1000):
            chunk = keys[start : start + 1000]
            failed: set[str] = set()
            try:
                response = self._client.delete_objects(
                    Bucket=self._bucket,
                    Delete={"Objects": [{"Key": key} for key in chunk]},
                )
                if isinstance(response, dict):
                    for error in response.get("Errors") or []:
                        if isinstance(error, dict) and error.get("Key"):
                            failed.add(str(error["Key"]))
            except Exception:
                failed = set(chunk)
            for key in chunk:
                if key not in failed:
                    deleted += 1
                    continue
                try:
                    self._client.delete_object(Bucket=self._bucket, Key=key)
                    deleted += 1
                except Exception:
                    raise _failure() from None
        if self.list_keys(prefix):
            raise _failure()
        return deleted


def create_store_from_env() -> TrainingObjectStore:
    """The bucket client (S3 is the only backend; unconfigured raises)."""

    return TrainingObjectStore.from_env()


# ------------------------------------------------------- labels generations
#
# In s3 mode the app publishes confirmed labels as a generation tree plus a
# pointer (``<episode>/labels/<gen>/<file>``,
# ``<episode>/labels/manifest-<gen>.json``, ``<episode>/labels/current``),
# while the training loaders read the flat local layout
# (``<episode>/labels/turns.rttm`` ...) directly. Materialization resolves
# the pointer (and verifies the manifest names the same generation) and
# maps only the current generation's files onto the flat layout, so a
# stale verbatim top-level copy (e.g. from a byte-for-byte datasets
# cutover) can never shadow the published generation. Episodes without a
# pointer keep the historical verbatim layout.

_LABELS_SEGMENT = "/labels/"
_POINTER_NAME = "current"
_MAX_POINTER_BYTES = 1024


def _is_generation_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 32
        and all(char in "0123456789abcdef" for char in value)
    )


def _object_bytes(store: TrainingObjectStore, key: str) -> bytes:
    read_bytes = getattr(store, "read_bytes", None)
    if callable(read_bytes):
        return read_bytes(key)
    # Minimal-store fallback: stage through a temp file via ``download``.
    with tempfile.TemporaryDirectory() as scratch:
        staged = Path(scratch) / "object"
        store.download(key, staged)
        return staged.read_bytes()


def resolve_label_generations(store: TrainingObjectStore, keys: Iterable[str]) -> dict[str, str]:
    """Map each workspace prefix with labels to its current generation.

    Only workspaces whose ``labels/current`` pointer appears in ``keys``
    are read. A malformed pointer, an unreadable/invalid manifest or a
    manifest naming a different generation fails closed (a readable
    pointer promises a complete generation; never fall back silently).
    """

    generations: dict[str, str] = {}
    for key in keys:
        if not key.endswith(f"{_LABELS_SEGMENT}{_POINTER_NAME}"):
            continue
        workspace = key[: -len(f"{_LABELS_SEGMENT}{_POINTER_NAME}")]
        try:
            raw = _object_bytes(store, key)
        except TrainingStorageError:
            raise
        except Exception:
            raise _failure() from None
        if len(raw) > _MAX_POINTER_BYTES:
            raise _failure()
        generation = raw.decode("utf-8", errors="replace").strip()
        if not _is_generation_id(generation):
            raise _failure()
        manifest_key = (
            f"{workspace}/labels/manifest-{generation}.json"
            if workspace
            else f"labels/manifest-{generation}.json"
        )
        try:
            manifest_raw = _object_bytes(store, manifest_key)
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except TrainingStorageError:
            raise
        except Exception:
            raise _failure() from None
        if not isinstance(manifest, dict) or manifest.get("generation") != generation:
            raise _failure()
        generations[workspace] = generation
    return generations


def materialized_relative(
    key: str, listing_prefix: str, generations: dict[str, str]
) -> PurePosixPath | None:
    """The local relative path ``key`` materializes to, or None to skip it.

    With a current labels generation for the workspace, only that
    generation's files land (top-level ``labels/<file>``), its
    ``manifest-<gen>.json`` becomes ``labels/manifest.json``, and the
    pointer, other generations and verbatim top-level label files are
    skipped so nothing stale can shadow the current generation. Without
    a pointer the key keeps its verbatim relative layout.
    """

    relative = key[len(listing_prefix) :] if listing_prefix else key
    marker_at = key.rfind(_LABELS_SEGMENT)
    if marker_at < 0:
        return PurePosixPath(relative)
    workspace = key[:marker_at]
    generation = generations.get(workspace)
    if generation is None:
        return PurePosixPath(relative)
    after = key[marker_at + len(_LABELS_SEGMENT) :]
    if after == _POINTER_NAME:
        return None
    relative_marker_at = relative.rfind(_LABELS_SEGMENT)
    head = relative[:relative_marker_at] if relative_marker_at >= 0 else ""
    labels_dir = f"{head}/labels" if head else "labels"
    if after == f"manifest-{generation}.json":
        return PurePosixPath(labels_dir) / "manifest.json"
    if after.startswith(f"{generation}/"):
        return PurePosixPath(labels_dir) / after[len(generation) + 1 :]
    first, separator, _rest = after.partition("/")
    if separator and _is_generation_id(first):
        return None  # a non-current generation never lands
    if not separator:
        return None  # verbatim top-level copy: the generation replaces it
    return PurePosixPath(relative)


def materialize_prefix(
    store: TrainingObjectStore,
    key_prefix: str,
    dest_root: Path,
    *,
    include: Callable[[str], bool] | None = None,
) -> list[Path]:
    """Download every object under ``key_prefix`` into ``dest_root``.

    The local tree mirrors the key layout below the prefix, so a datasets
    materialization lands at the exact relative paths the local loaders
    glob (``<episode>/episode.toml``, ``<episode>/labels/...``) - with
    current label generations flattened onto that layout (see
    :func:`materialized_relative`). ``include`` filters on the bucket
    key and is applied after generation resolution, so a filter like
    eval's can stay key-shaped while the pointer is still resolved.
    Returns the downloaded local paths in key order.
    """

    base = key_prefix.strip("/")
    listing_prefix = f"{base}/" if base else ""
    keys = store.list_keys(listing_prefix)
    generations = resolve_label_generations(store, keys)
    root = Path(dest_root)
    root.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for key in keys:
        if include is not None and not include(key):
            continue
        relative = materialized_relative(key, listing_prefix, generations)
        if relative is None:
            continue
        parts = relative.parts
        if not parts or any(part in {"", ".", ".."} for part in parts):
            raise _failure()
        target = root.joinpath(*parts)
        store.download(key, target)
        downloaded.append(target)
    return downloaded


__all__ = [
    "DATASETS_PREFIX",
    "MODELS_PREFIX",
    "RUNS_PREFIX",
    "TrainingObjectStore",
    "TrainingStorageError",
    "create_store_from_env",
    "materialize_prefix",
    "materialized_relative",
    "persisted_path_setting",
    "read_persisted_value",
    "resolve_label_generations",
    "resolve_s3_settings",
]
