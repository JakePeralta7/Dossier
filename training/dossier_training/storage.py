"""Minimal synchronous S3 client for the train profile.

Training lives in its own environment and must never import ``app/`` (the
import-linter contract), so the bucket access the train worker needs -
listing-based dataset discovery, per-episode materialization, and
run/model uploads - is duplicated here in miniature against boto3 directly.
The semantics intentionally mirror ``app/storage``: SHA-256 is computed
while streaming (an ETag is never a content hash), listings exhaust every
page before returning, and errors are fixed messages that never carry
credential material or provider text.

Configuration comes from the same places the app uses (environment
variables win over the persisted settings file, which wins over defaults;
see the persisted-settings reader below):
``DOSSIER_S3_ENDPOINT_URL``/``DOSSIER_S3_BUCKET``/``DOSSIER_S3_REGION``
select the bucket (S3 is the only backend), and the single shared key
arrives through the
``DOSSIER_S3_ACCESS_KEY_FILE``/``DOSSIER_S3_SECRET_KEY_FILE`` files. In
Compose those files are the wizard-written key pair on the `config` volume,
which the train service mounts read-only at ``/config`` — there are no host
S3 secret mounts (the persisted settings name the paths). Host runs point
the variables at local key files instead.

This module also implements its own minimal reader of the persisted
operator-settings contract (``<config_dir>/settings.json``, schema version
1 - the same document ``app/config.py`` reads and the Task 5 wizard writes):
environment variables win over the persisted file, which wins over code
defaults, exactly like the app. Training never imports ``app``; the small
amount of parsing is duplicated deliberately so the import-linter contract
holds. A missing file means defaults; a malformed file or a wrong schema
version fails closed naming the file (never its contents).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterable
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import Any

DATASETS_PREFIX = "datasets"
MODELS_PREFIX = "models"
RUNS_PREFIX = "runs"
_CHUNK = 1024 * 1024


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


PERSISTED_SETTINGS_SCHEMA_VERSION = 1
PERSISTED_SETTINGS_FILENAME = "settings.json"
_DEFAULT_CONFIG_DIR = "/config"

#: The persisted keys this reader consumes (the app's contract minus media
#: roots, which training never reads). Any other key in the file is ignored.
_PERSISTED_S3_FIELDS = {
    "s3_endpoint_url": "DOSSIER_S3_ENDPOINT_URL",
    "s3_bucket": "DOSSIER_S3_BUCKET",
    "s3_region": "DOSSIER_S3_REGION",
    "s3_addressing_style": "DOSSIER_S3_ADDRESSING_STYLE",
    "s3_access_key_file": "DOSSIER_S3_ACCESS_KEY_FILE",
    "s3_secret_key_file": "DOSSIER_S3_SECRET_KEY_FILE",
}


def _persisted_config_dir() -> Path:
    # Blank/dot values are absent, never Path(".").
    env_dir = os.environ.get("DOSSIER_CONFIG_DIR", "").strip()
    if env_dir and env_dir != ".":
        return Path(env_dir)
    return Path(_DEFAULT_CONFIG_DIR)


def read_persisted_s3_values(
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """The persisted S3 fields from ``settings.json`` ({} when absent).

    A malformed document, a non-object, or a missing/wrong schema version
    raises ``TrainingStorageError`` naming the file - never its contents.
    """

    directory = Path(config_dir) if config_dir is not None else _persisted_config_dir()
    path = directory / PERSISTED_SETTINGS_FILENAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError):
        raise TrainingStorageError(
            f"persisted settings file {path} cannot be read"
        ) from None
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        raise TrainingStorageError(
            f"persisted settings file {path} is not valid JSON"
        ) from None
    if not isinstance(raw, dict):
        raise TrainingStorageError(
            f"persisted settings file {path} must contain a JSON object"
        )
    version = raw.get("schema_version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != PERSISTED_SETTINGS_SCHEMA_VERSION
    ):
        raise TrainingStorageError(
            f"persisted settings file {path} has an unsupported schema_version"
        )
    return {field: raw[field] for field in _PERSISTED_S3_FIELDS if field in raw}


def resolve_s3_settings(
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Effective S3 settings: env > persisted file > defaults (app parity).

    Keys: ``endpoint_url``, ``bucket``, ``region``, ``addressing_style``,
    ``access_key_file``, ``secret_key_file`` (paths as :class:`Path`).
    """

    persisted = read_persisted_s3_values(config_dir)

    def pick(field: str, default: Any) -> Any:
        env_var = _PERSISTED_S3_FIELDS[field]
        if env_var in os.environ:
            env_value = os.environ[env_var]
            if isinstance(env_value, str) and env_value.strip():
                return env_value
            # Present-but-blank env is absent: fall through to persisted.
        return persisted.get(field, default)

    def path_or_none(value: Any) -> Path | None:
        if value is None:
            return None
        text = str(value)
        return Path(text) if text else None

    return {
        "endpoint_url": str(pick("s3_endpoint_url", "") or "").strip(),
        "bucket": str(pick("s3_bucket", "") or "").strip(),
        "region": str(pick("s3_region", "us-east-1") or "").strip() or "us-east-1",
        "addressing_style": (
            str(pick("s3_addressing_style", "path") or "").strip().lower() or "path"
        ),
        "access_key_file": path_or_none(pick("s3_access_key_file", None)),
        "secret_key_file": path_or_none(pick("s3_secret_key_file", None)),
    }


def _read_secret_file(variable: str, path: Path | None) -> str:
    """Read one resolved key file; errors name the setting, never contents."""

    if path is None:
        raise TrainingStorageError(f"{variable} is not configured")
    try:
        value = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        raise TrainingStorageError(f"{variable} cannot be read") from None
    if not value:
        raise TrainingStorageError(f"{variable} is empty")
    return value


class TrainingObjectStore:
    """Synchronous bucket client over an injected boto3-shaped client."""

    def __init__(self, client: Any, bucket: str) -> None:
        if not str(bucket).strip():
            raise TrainingStorageError("DOSSIER_S3_BUCKET is not configured")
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
            raise TrainingStorageError("DOSSIER_S3_ENDPOINT_URL is not configured")
        bucket = resolved["bucket"]
        region = resolved["region"]
        addressing_style = resolved["addressing_style"]
        if addressing_style not in {"path", "virtual", "auto"}:
            raise TrainingStorageError("object storage is not configured")
        access_key = _read_secret_file(
            "DOSSIER_S3_ACCESS_KEY_FILE", resolved["access_key_file"]
        )
        secret_key = _read_secret_file(
            "DOSSIER_S3_SECRET_KEY_FILE", resolved["secret_key_file"]
        )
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
        return read_bytes(key)  # type: ignore[no-any-return]
    # Minimal-store fallback: stage through a temp file via ``download``.
    with tempfile.TemporaryDirectory() as scratch:
        staged = Path(scratch) / "object"
        store.download(key, staged)
        return staged.read_bytes()


def resolve_label_generations(
    store: TrainingObjectStore, keys: Iterable[str]
) -> dict[str, str]:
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
    "read_persisted_s3_values",
    "resolve_label_generations",
    "resolve_s3_settings",
]
