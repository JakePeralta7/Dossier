"""First-run setup logic: token, loopback gate, S3 probe, completion writes.

No FastAPI here (house rule: services stay transport-free). The router maps
:class:`SetupProblem` onto the house error envelope. Secret values never
appear in exception messages, log lines, or status payloads: errors carry
fixed text or a closed S3 error-code vocabulary only, and provider
exceptions are classified by code/class-name without ever stringifying
them (a provider message may echo request or credential material).

Completion write order is the safety contract: first one atomic PostgreSQL
transaction stores the S3 values and encrypted secret rows *without* the
completion marker (which by itself is never ``setup_complete``), then the
pinned model artifacts are downloaded and uploaded to the bucket, then a
second transaction writes the completion marker and the per-boot in-memory
setup token is invalidated last. A crash or a model-download failure between
steps leaves a resumable, visibly incomplete setup - never a half-complete
one that reads complete. The download runs awaited inside completion (the
wizard polls status concurrently for progress); its failure withholds the
marker and keeps the token, including under ``force`` (force only skips the
S3 probe). No settings or secret files are written.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import secrets
import sys
import threading
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol

import anyio

from app.config import Settings
from app.core.exceptions import InvalidOperationError, StorageError
from app.core.settings_errors import (
    SettingsKeyInvalidError,
    SettingsKeyMissingError,
    SettingsStoreError,
)
from app.core.settings_runtime import resolve_stored_secret
from app.services.model_download import (
    ARTIFACTS,
    ModelDownloadError,
    download_and_upload_models,
)
from app.services.s3_draft import merge_s3_draft
from app.services.settings_store import SettingsStoreService
from app.services.uow import open_uow
from app.storage import create_s3_object_store, models_store, resolve_s3_config

if TYPE_CHECKING:
    from app.repositories.unit_of_work import UnitOfWork
    from app.storage import ObjectHead

logger = logging.getLogger("dossier.setup")

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

# Serializes the completion write section within this (single) API
# process: concurrent completes must never interleave secret/settings
# writes into a mismatched endpoint+credentials pair. Reentrant so the
# sync ``complete_setup`` wrapper (which holds it across the whole flow
# in its calling thread) composes with the per-section acquisitions in
# ``complete_setup_async`` on that same thread.
_COMPLETE_WRITE_LOCK = threading.RLock()

# Serializes whole ``complete_setup_async`` flows on one event loop: a
# second concurrent completion waits instead of interleaving its
# persist/download/marker steps with the first.
_COMPLETE_FLOW_LOCK = asyncio.Lock()

S3_ERROR_CODES = frozenset(
    {
        "unreachable",
        "bucket_not_found",
        "access_denied",
        "invalid_request",
        "not_configured",
    }
)


class SetupProblem(Exception):
    """A secret-free setup failure the router maps onto an HTTP response."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        *,
        error_code: str | None = None,
        fields: dict[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.error_code = error_code
        self.fields = fields


# --------------------------------------------------------------------- hosts


def parse_host_header(host: str | None) -> str:
    """Normalise a ``Host`` header to a bare hostname (no port/brackets)."""

    if not host:
        return ""
    text = host.strip().lower()
    if text.startswith("[") and "]" in text:
        return text[1 : text.index("]")].rstrip(".")
    if text.count(":") == 1:
        return text.split(":", 1)[0].rstrip(".")
    return text.rstrip(".")


def is_loopback_host(host: str | None) -> bool:
    return parse_host_header(host) in LOOPBACK_HOSTS


# --------------------------------------------------------------------- token
#
# Per-boot, in-memory only: the token is minted lazily (or at boot, via
# ``ensure_token_when_incomplete``) while setup is incomplete, lives solely
# in this process's memory, and dies with the process - no token file is
# ever written. Minting logs the token exactly once, at WARNING, as
# ``setup_token=<token>`` (the operator retrieves it host-side from the API
# logs, e.g. ``docker compose logs api``); the value is never logged
# anywhere else. The invalidation latch is set on budget exhaustion and on
# completion: once set, the getter returns ``None`` and never re-mints in
# this process - only a restart (fresh process state) or the test-only
# reset clears it.

SETUP_TOKEN_MAX_FAILED_ATTEMPTS = 10


class SetupAuthState:
    """This process's setup authorization state: token, latch, attempt budget.

    One concept, one object, one lock: the per-boot token and its
    invalidation latch (previously module globals here) and the failed-
    attempt budget keyed on the token's SHA-256 fingerprint (previously
    globals in ``app.api.setup``) live together, guarded by a single
    ``threading.Lock``. The router receives the process-wide instance
    through the ``get_setup_auth_state`` dependency; nothing else mutates
    it.
    """

    def __init__(self, *, max_failed_attempts: int = SETUP_TOKEN_MAX_FAILED_ATTEMPTS) -> None:
        self._max_failed_attempts = max_failed_attempts
        self._token: str | None = None
        self._invalidated = False
        self._failed_attempts = 0
        # SHA-256 digest of the token the failures are counted against; a
        # change means a new token was minted and the count restarts.
        self._attempt_fingerprint: str | None = None
        self._lock = threading.Lock()

    def get_or_create_token(self) -> str | None:
        """Return the per-boot setup token, minting it on first need.

        Minting (``secrets.token_urlsafe(32)``) happens at most once per
        boot and logs ``setup_token=<token>`` once at WARNING, under the
        state lock so concurrent first-needs cannot double-mint or
        double-log. Returns ``None`` when the token has been invalidated
        for this process (attempt budget exhausted or setup completed);
        the lazy mint must not recreate it in the same process.
        """

        with self._lock:
            return self._get_or_create_token_locked()

    def matches(self, provided: str | None) -> bool:
        """Constant-time check of the ``X-Setup-Token`` header against memory."""

        if not provided:
            return False
        with self._lock:
            return self._matches_locked(provided)

    def invalidate(self) -> None:
        """Invalidate the per-boot token for the rest of this process.

        Used when the failed-attempt budget is exhausted and on setup
        completion: the value is dropped and re-minting is blocked until
        restart, so a lazy ``get_or_create_token`` in the same process
        cannot immediately recreate a usable token.
        """

        with self._lock:
            self._invalidate_locked()

    def reset_token(self) -> None:
        """Reset token state. Test-only: simulates a process restart.

        Clears the minted token and the invalidation latch so the next
        ``get_or_create_token`` mints (and logs) a fresh token, exactly as
        a restarted API process would. The attempt budget and fingerprint
        are deliberately left alone: the next mint changes the fingerprint,
        which restarts the budget on the next verification. Production code
        must never call this - in production only a real restart clears the
        state.
        """

        with self._lock:
            self._token = None
            self._invalidated = False

    def reset_attempts(self) -> None:
        """Reset the failed-attempt budget (test isolation / fresh process)."""

        with self._lock:
            self._failed_attempts = 0
            self._attempt_fingerprint = None

    def verify(self, provided: str | None) -> bool:
        """Check a candidate token and maintain the failed-attempt budget.

        The whole check-and-update runs under the one state lock: the stored
        token's fingerprint restarts the budget when it changed, a match
        resets it, and a mismatch counts a failure - at the budget the token
        is invalidated and latched. Log messages and levels are unchanged
        from the router-owned counter this replaces.
        """

        with self._lock:
            stored = self._get_or_create_token_locked()
            fingerprint = hashlib.sha256(stored.encode("utf-8")).hexdigest() if stored else None
            if fingerprint != self._attempt_fingerprint:
                # Token changed (new mint after restart/reset) or was
                # invalidated: the budget restarts against the new value.
                self._failed_attempts = 0
                self._attempt_fingerprint = fingerprint
            if self._matches_locked(provided):
                self._failed_attempts = 0
                return True
            self._failed_attempts += 1
            attempts = self._failed_attempts
            if attempts >= self._max_failed_attempts:
                self._invalidate_locked()
                self._failed_attempts = 0
                self._attempt_fingerprint = None
                logger.warning(
                    "setup token invalidated after %d consecutive failed "
                    "attempts; restart the API to mint a new token",
                    self._max_failed_attempts,
                )
            else:
                logger.warning(
                    "setup token attempt failed (%d/%d consecutive failures)",
                    attempts,
                    self._max_failed_attempts,
                )
            return False

    def _get_or_create_token_locked(self) -> str | None:
        if self._invalidated:
            return None
        if self._token is None:
            self._token = secrets.token_urlsafe(32)
            logger.warning("setup_token=%s", self._token)
        return self._token

    def _matches_locked(self, provided: str | None) -> bool:
        if not provided:
            return False
        stored = None if self._invalidated else self._token
        if not stored:
            return False
        # Compare on encoded bytes: compare_digest rejects non-ASCII str,
        # so a non-ASCII header must be a plain mismatch (403), never a 500.
        return secrets.compare_digest(provided.strip().encode("utf-8"), stored.encode("utf-8"))

    def _invalidate_locked(self) -> None:
        self._token = None
        self._invalidated = True


_setup_auth = SetupAuthState()


def setup_auth_state() -> SetupAuthState:
    """The process-wide setup auth state (one object, one lock)."""

    return _setup_auth


def get_or_create_setup_token() -> str | None:
    """Compatibility wrapper over :meth:`SetupAuthState.get_or_create_token`."""

    return _setup_auth.get_or_create_token()


def setup_token_matches(provided: str | None) -> bool:
    """Compatibility wrapper over :meth:`SetupAuthState.matches`."""

    return _setup_auth.matches(provided)


def invalidate_setup_token() -> None:
    """Compatibility wrapper over :meth:`SetupAuthState.invalidate`."""

    _setup_auth.invalidate()


def reset_setup_token_state() -> None:
    """Compatibility wrapper over :meth:`SetupAuthState.reset_token`."""

    _setup_auth.reset_token()


def reset_setup_token_attempts() -> None:
    """Compatibility wrapper over :meth:`SetupAuthState.reset_attempts`."""

    _setup_auth.reset_attempts()


def verify_setup_token(provided: str | None) -> bool:
    """Compatibility wrapper over :meth:`SetupAuthState.verify`."""

    return _setup_auth.verify(provided)


def _stored_secret(config: Settings, *, access: bool) -> str | None:
    """The stored S3 credential from the live PostgreSQL-backed Settings layer."""

    field = "s3_access_key" if access else "s3_secret_key"
    return resolve_stored_secret(config, field).value or None


def _effective_secret(config: Settings, submitted: str, *, access: bool) -> str:
    """Submitted value if non-blank, else the stored one (blank = unchanged)."""

    if submitted:
        return submitted
    return _stored_secret(config, access=access) or ""


# --------------------------------------------------------- model download state


# ``partial`` is a derived-only status (bucket probe found some but not all
# artifacts while this process has not run a download); the in-memory run
# state itself only ever holds the other four.
ModelDownloadStatus = Literal["not_started", "downloading", "complete", "failed", "partial"]


@dataclass
class ModelDownloadState:
    """Live progress of the (single-flight) model download/upload run."""

    status: ModelDownloadStatus = "not_started"
    total: int = 0
    done: int = 0
    current: str | None = None
    error_code: str | None = None


class ModelDownloadProgress:
    """Live progress of the model download run and its single-flight locks.

    One object owns the in-memory state, the asyncio lock held for the
    whole run (a second caller fails fast with InvalidOperationError
    instead of queueing a duplicate multi-GB download) and the threading
    admission guard checked before it (the sync completion wrapper runs
    the download on per-thread loops, so the already-downloading
    rejection stays immediate and loop-independent).
    """

    def __init__(self) -> None:
        self.state = ModelDownloadState()
        self.lock = asyncio.Lock()
        self._guard = threading.Lock()

    def snapshot(self) -> dict[str, Any]:
        """Secret-free ``models_*`` status fields for the status payloads."""

        state = self.state
        return {
            "models_state": state.status,
            "models_total": state.total,
            "models_done": state.done,
            "models_current": state.current,
            "models_error_code": state.error_code,
        }

    def reset(self) -> None:
        """Reset progress to ``not_started`` (test isolation / fresh process)."""

        state = self.state
        state.status = "not_started"
        state.total = 0
        state.done = 0
        state.current = None
        state.error_code = None

    def record(self, done: int, total: int, current: str | None) -> None:
        state = self.state
        state.status = "downloading"
        state.done = done
        state.total = total
        state.current = current

    def admit(self) -> bool:
        """Non-blocking admission: False while a run already holds the guard."""

        return self._guard.acquire(blocking=False)

    def release(self) -> None:
        self._guard.release()


_model_download = ModelDownloadProgress()


def model_download_snapshot() -> dict[str, Any]:
    """Secret-free ``models_*`` status fields for the status payloads."""

    return _model_download.snapshot()


def reset_model_download_state() -> None:
    """Reset progress to ``not_started`` (test isolation / fresh process)."""

    _model_download.reset()


def _record_model_progress(done: int, total: int, current: str | None) -> None:
    _model_download.record(done, total, current)


async def _run_model_download() -> None:
    """Download+upload every pinned artifact via the live S3 factories.

    The one seam tests monkeypatch (success no-op / ModelDownloadError
    failure): resolve the live config, build the bucket store, then run
    the shared downloader against ``settings.models_dir`` with live
    progress recording. Raises ModelDownloadError secret-free.
    """

    from app.config import settings as live_settings

    resolved = resolve_s3_config(live_settings)
    if not resolved.configured or resolved.secrets_error:
        raise ModelDownloadError("not_configured", "object storage is not configured")
    try:
        store = create_s3_object_store(
            endpoint_url=resolved.endpoint_url,
            bucket=resolved.bucket,
            region=resolved.region,
            addressing_style=resolved.addressing_style,
            access_key=(
                resolved.access_key.get_secret_value() if resolved.access_key is not None else None
            ),
            secret_key=(
                resolved.secret_key.get_secret_value() if resolved.secret_key is not None else None
            ),
        )
    except StorageError:
        raise ModelDownloadError("not_configured", "object storage is not configured") from None
    await download_and_upload_models(
        store, live_settings.models_dir, progress=_record_model_progress
    )


async def run_model_download() -> dict[str, Any]:
    """Run the single-flight model download; return the status snapshot.

    Raises InvalidOperationError when a run is already in progress and
    ModelDownloadError (state ``failed``) on download/upload failure.
    """

    progress = _model_download
    if not progress.admit():
        raise InvalidOperationError("model download already in progress")
    try:
        async with progress.lock:
            state = progress.state
            state.status = "downloading"
            state.total = len(ARTIFACTS)
            state.done = 0
            state.current = None
            state.error_code = None
            try:
                outcome = _run_model_download()
                if inspect.isawaitable(outcome):
                    await outcome
            except ModelDownloadError as exc:
                state.status = "failed"
                state.error_code = exc.code
                raise
            except Exception:  # noqa: BLE001 - mapped secret-free
                state.status = "failed"
                state.error_code = "download_failed"
                raise ModelDownloadError("download_failed", "model download failed") from None
            state.status = "complete"
            if state.total:
                state.done = state.total
            state.current = None
            return progress.snapshot()
    finally:
        progress.release()


# -------------------------------------------------------------------- status


def build_status(config: Settings) -> dict[str, Any]:
    """Secret-free status facts from the live PostgreSQL-backed settings layer.

    ``setup_complete`` comes from the persisted PostgreSQL state and the S3
    fields/credential-presence come through :func:`resolve_s3_config`. A store
    failure raises its fail-closed ``SettingsStoreError`` (a ValueError) for
    the caller to map onto 503.
    """

    resolved = resolve_s3_config(config)
    configured = resolved.configured
    return {
        "setup_complete": bool(config.setup_complete),
        "s3_configured": configured,
        "s3_endpoint_url": resolved.endpoint_url if configured else None,
        "s3_bucket": resolved.bucket if configured else None,
        "s3_region": resolved.region if configured else None,
        "s3_addressing_style": resolved.addressing_style if configured else None,
        "access_key_present": resolved.access_key_present,
        "secret_key_present": resolved.secret_key_present,
        **model_download_snapshot(),
    }


class ModelProbeStore(Protocol):
    """The single store operation the bucket model probe needs."""

    async def head(self, key: str) -> ObjectHead | None: ...


async def probe_bucket_model_count(
    config: Settings, *, store: ModelProbeStore | None = None
) -> int:
    """Count catalog artifacts already present in the bucket (HEAD each).

    Keys are the ``models/<relative_path>`` keys the downloader uploads.
    Absence is ``head()`` returning ``None``; any store/HEAD failure raises
    for the caller to fall back on. Tests inject a fake ``store`` (or stub
    the module-level ``models_store`` factory) so no real bucket is probed.
    """

    actual = store if store is not None else models_store(config)
    present = 0
    for artifact in ARTIFACTS:
        head = await actual.head(f"models/{artifact.relative_path.as_posix()}")
        if head is not None:
            present += 1
    return present


async def build_status_async(
    config: Settings, *, model_store: ModelProbeStore | None = None
) -> dict[str, Any]:
    """Status with bucket-derived model facts when this process never ran.

    The in-memory download state resets on API restart, so a populated
    bucket would otherwise read ``not_started`` forever. When (and only
    when) that in-memory state is ``not_started`` and S3 is configured, the
    bucket is probed: all artifacts present derive ``complete`` (done =
    total = catalog count), some present derive ``partial`` with done/total
    counts, and none present keeps ``not_started``. ``downloading`` /
    ``failed`` / ``complete`` in-memory states keep precedence. Any probe
    failure (store construction or a HEAD error) falls back to the plain
    in-memory snapshot - a HEAD failure never fails the settings read.
    """

    status = build_status(config)
    if status["models_state"] != "not_started":
        return status
    total = len(ARTIFACTS)
    if not total:
        return status
    if model_store is None and not resolve_s3_config(config).configured:
        return status
    try:
        present = await probe_bucket_model_count(config, store=model_store)
    except Exception:  # noqa: BLE001 - probe failures fall back, never fail
        return status
    if present <= 0:
        return status
    return {
        **status,
        "models_state": "complete" if present >= total else "partial",
        "models_total": total,
        "models_done": present,
        "models_current": None,
        "models_error_code": None,
    }


def build_operator_facts(config: Settings) -> dict[str, Any]:
    """Secret-free, read-only operator facts for ``GET /api/settings/operator``.

    Effective values only: no credential values, no file contents, no paths
    to secret files. ``voice_floor`` / ``voice_margin`` are the legacy
    ``match_floor`` / ``match_margin`` settings; each ``face_*`` gate is its
    face-specific setting (``face_match_floor`` / ``face_match_margin``)
    when set, else the legacy counterpart - the settings layer of
    ``app.services.thresholds.resolve_face_thresholds``, without reading any
    DB model. A calibrated model's measured thresholds, when present,
    override these settings at match time and are shown in Identity review
    (``threshold_source`` / ``face_threshold_source``), not here.
    """

    face_floor = (
        config.face_match_floor if config.face_match_floor is not None else config.match_floor
    )
    face_margin = (
        config.face_match_margin if config.face_match_margin is not None else config.match_margin
    )
    return {
        "asr_backend": config.asr_backend,
        "asr_language": config.asr_language,
        "diarizer_backend": config.diarizer_backend,
        "face_backend": config.face_backend,
        "face_embed_backend": config.face_embed_backend,
        "voice_backend": config.voice_backend,
        "asd_backend": config.asd_backend,
        "include_asd": bool(config.include_asd),
        "vad_backend": config.vad_backend,
        "voice_floor": float(config.match_floor),
        "voice_margin": float(config.match_margin),
        "face_floor": float(face_floor),
        "face_margin": float(face_margin),
        "voice_asnorm": bool(config.voice_asnorm),
        "voice_qmf_k": float(config.voice_qmf_k),
        "asd_aggregation": config.asd_aggregation,
        "asd_smoothing_frames": int(config.asd_smoothing_frames),
        "asd_competition": bool(config.asd_competition),
        "asd_tracked_crops": bool(config.asd_tracked_crops),
        "voice_window_s": float(config.voice_window_s),
        "voice_min_window_s": float(config.voice_min_window_s),
        "voice_max_windows": int(config.voice_max_windows),
        "upload_max_bytes": int(config.upload_max_bytes),
        "upload_max_files": int(config.upload_max_files),
        "queue_names": config.queue_names,
        "models_dir": str(config.models_dir),
    }


# ---------------------------------------------------------------------- probe

_BUCKET_NOT_FOUND_CODES = frozenset({"NoSuchBucket", "404"})
_ACCESS_DENIED_CODES = frozenset(
    {
        "AccessDenied",
        "InvalidAccessKeyId",
        "SignatureDoesNotMatch",
        "AuthFailure",
        "401",
        "403",
        "InvalidClientTokenId",
        "RequestTokenNotProvided",
    }
)
_INVALID_REQUEST_CODES = frozenset(
    {
        "InvalidRequest",
        "MalformedXML",
        "InvalidArgument",
        "ValidationError",
        "400",
        "InvalidBucketName",
        "PermanentRedirect",
        "AuthorizationHeaderMalformed",
    }
)
_NOT_CONFIGURED_NAMES = frozenset({"NoCredentialsError", "PartialCredentialsError"})
_UNREACHABLE_NAMES = frozenset(
    {
        "EndpointConnectionError",
        "ConnectTimeoutError",
        "ReadTimeoutError",
        "ConnectionError",
        "ConnectTimeout",
        "NewConnectionError",
        "MaxRetryError",
        "ProxyConnectionError",
        "SSLError",
        "SSLCertVerificationError",
        "NameResolutionError",
        "InterfaceError",
        "TimeoutError",
        "ConnectionResetError",
    }
)


def classify_s3_error(exc: BaseException) -> str:
    """Map a provider failure onto the closed vocabulary, message-free."""

    name = type(exc).__name__
    if name in _NOT_CONFIGURED_NAMES:
        return "not_configured"
    code: str | None = None
    status: int | None = None
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error") or {}
        if isinstance(error, dict) and error.get("Code") is not None:
            code = str(error["Code"]).strip() or None
        metadata = response.get("ResponseMetadata") or {}
        if isinstance(metadata, dict) and isinstance(metadata.get("HTTPStatusCode"), int):
            status = metadata["HTTPStatusCode"]
    if code is not None:
        if code in _BUCKET_NOT_FOUND_CODES:
            return "bucket_not_found"
        if code in _ACCESS_DENIED_CODES:
            return "access_denied"
        if code in _INVALID_REQUEST_CODES:
            return "invalid_request"
        if code.isdigit():
            numeric = int(code)
            if numeric == 404:
                return "bucket_not_found"
            if numeric in {401, 403}:
                return "access_denied"
            if 400 <= numeric < 500:
                return "invalid_request"
            return "unreachable"
        return "invalid_request"
    if status is not None:
        if status == 404:
            return "bucket_not_found"
        if status in {401, 403}:
            return "access_denied"
        if 400 <= status < 500:
            return "invalid_request"
        return "unreachable"
    if name in _UNREACHABLE_NAMES:
        return "unreachable"
    return "unreachable"


def build_s3_client(
    *,
    endpoint_url: str,
    region: str,
    access_key: str,
    secret_key: str,
    addressing_style: str = "path",
) -> Any:
    """The boto3 client for a probe. A seam: tests stub this (or
    ``app.storage.s3._build_client``) so no real endpoint is contacted.
    """

    from app.storage import s3 as s3_module

    return s3_module._build_client(  # noqa: SLF001 - shared probe seam
        endpoint_url=endpoint_url,
        region=region,
        access_key=access_key,
        secret_key=secret_key,
        addressing_style=addressing_style,
    )


def probe_s3_bucket(
    *,
    endpoint_url: str,
    bucket: str,
    region: str = "us-east-1",
    addressing_style: str = "path",
    access_key: str,
    secret_key: str,
) -> str | None:
    """Read-only HeadBucket probe; returns an error code or ``None`` when ok.

    Persists nothing and never surfaces provider message text.
    """

    if not endpoint_url.strip() or not bucket.strip() or not access_key or not secret_key:
        return "not_configured"
    try:
        client = build_s3_client(
            endpoint_url=endpoint_url.strip(),
            region=region.strip() or "us-east-1",
            access_key=access_key,
            secret_key=secret_key,
            addressing_style=addressing_style,
        )
    except Exception as exc:  # noqa: BLE001 - classified, never propagated
        return classify_s3_error(exc)
    try:
        client.head_bucket(Bucket=bucket.strip())
    except Exception as exc:  # noqa: BLE001 - classified, never propagated
        return classify_s3_error(exc)
    return None


def test_connection(
    config: Settings,
    *,
    endpoint_url: str,
    bucket: str,
    region: str,
    addressing_style: str,
    access_key: str,
    secret_key: str,
) -> dict[str, Any]:
    """Probe submitted values (blank fields fall back to stored secrets)."""

    draft = merge_s3_draft(
        config,
        endpoint_url=endpoint_url,
        bucket=bucket,
        region=region,
        addressing_style=addressing_style,
        access_key=access_key,
        secret_key=secret_key,
    )
    error_code = probe_s3_bucket(
        endpoint_url=draft.endpoint_url,
        bucket=draft.bucket,
        region=draft.region,
        addressing_style=draft.addressing_style,
        access_key=draft.access_key,
        secret_key=draft.secret_key,
    )
    return {"ok": error_code is None, "error_code": error_code}


# ------------------------------------------------------------------ complete


async def _store_call(
    config: Settings,
    uow: UnitOfWork | None,
    operation: Any,
) -> Any:
    """Run one SettingsStoreService operation with the request UoW or a fresh one."""

    if uow is not None:
        return await operation(SettingsStoreService(uow, config=config))
    async with open_uow() as fresh_uow:
        return await operation(SettingsStoreService(fresh_uow, config=config))


async def _release_uow_read_phase(uow: UnitOfWork | None) -> None:
    """Release any autobegun read transaction before slow probe/download work."""

    if uow is None:
        return
    with suppress(RuntimeError):
        await uow.end_read_transaction()


def _stored_secret_error(config: Settings, *, access: bool) -> str | None:
    field = "s3_access_key" if access else "s3_secret_key"
    return resolve_stored_secret(config, field).error


def _unreadable_secret_problem(code: str) -> SetupProblem:
    if code in {"settings_key_missing", "settings_key_invalid"}:
        return SetupProblem(
            503,
            "setup encryption key is not configured",
            error_code=code,
        )
    return SetupProblem(
        503,
        "setup configuration is unavailable",
        error_code=code,
    )


def _store_problem(exc: SettingsStoreError) -> SetupProblem:
    if isinstance(exc, (SettingsKeyMissingError, SettingsKeyInvalidError)):
        return SetupProblem(
            503,
            "setup encryption key is not configured",
            error_code=exc.code,
        )
    return SetupProblem(503, "setup configuration is unavailable", error_code=exc.code)


async def _refresh_store(
    config: Settings,
    uow: UnitOfWork | None,
    *,
    ensure_legacy: bool = True,
) -> None:
    try:
        await _store_call(
            config,
            uow,
            lambda service: service.refresh_live(config, ensure_legacy=ensure_legacy, force=True),
        )
    except SettingsStoreError as exc:
        raise _store_problem(exc) from None


async def _persist_without_marker(
    config: Settings,
    *,
    endpoint_url: str,
    bucket: str,
    region: str,
    addressing_style: str,
    access_key: str,
    secret_key: str,
    effective_access: str,
    effective_secret: str,
    uow: UnitOfWork | None = None,
) -> dict[str, Any]:
    """Persist S3 values + encrypted secrets *without* the completion marker.

    Serialized in-process by the completion flow lock. The markerless state is
    never ``setup_complete`` and lets the model download resolve the just-written
    S3 config through the normal factories; a failed download leaves the values
    in place for the wizard's retry.
    """

    del access_key, secret_key  # effective values are already resolved
    values: dict[str, Any] = {
        "s3_endpoint_url": endpoint_url.strip(),
        "s3_bucket": bucket.strip(),
        "s3_region": region.strip() or "us-east-1",
        "s3_addressing_style": addressing_style,
    }
    secret_updates = {
        "s3_access_key": effective_access,
        "s3_secret_key": effective_secret,
    }
    try:
        await _store_call(
            config,
            uow,
            lambda service: service.update_settings(
                values=values,
                secrets=secret_updates,
                actor="setup",
            ),
        )
    except SettingsStoreError as exc:
        raise _store_problem(exc) from None
    return values


async def _write_completion_marker(
    config: Settings,
    *,
    uow: UnitOfWork | None = None,
) -> None:
    """Marker last, then the per-boot token is invalidated (final step)."""

    marker = datetime.now(UTC)
    try:
        await _store_call(
            config,
            uow,
            lambda service: service.set_setup_completed(marker, actor="setup"),
        )
    except SettingsStoreError as exc:
        raise _store_problem(exc) from None
    invalidate_setup_token()


async def complete_setup_async(
    config: Settings,
    *,
    endpoint_url: str,
    bucket: str,
    region: str,
    addressing_style: str,
    access_key: str,
    secret_key: str,
    force: bool = False,
    uow: UnitOfWork | None = None,
) -> dict[str, Any]:
    """Persist a completed setup. See the module docstring for write order.

    Probe (unless ``force``) -> S3 values+encrypted secrets without marker ->
    awaited model download -> marker + in-memory token invalidation. A
    download failure raises a secret-free 422 SetupProblem with the marker
    withheld and the token still valid (``force`` does not skip the download).
    """

    async with _COMPLETE_FLOW_LOCK:
        await _refresh_store(config, uow)
        await _release_uow_read_phase(uow)
        if not access_key:
            access_error = _stored_secret_error(config, access=True)
            if access_error is not None:
                raise _unreadable_secret_problem(access_error)
        if not secret_key:
            secret_error = _stored_secret_error(config, access=False)
            if secret_error is not None:
                raise _unreadable_secret_problem(secret_error)
        effective_access = _effective_secret(config, access_key, access=True)
        effective_secret = _effective_secret(config, secret_key, access=False)

        missing: dict[str, str] = {}
        if not effective_access:
            missing["s3_access_key"] = "access key is required on first setup"
        if not effective_secret:
            missing["s3_secret_key"] = "secret key is required on first setup"
        if missing:
            raise SetupProblem(
                422,
                "request validation failed",
                fields=missing,
            )

        if not force:
            # Read-only probe; stays off the event loop so status polling
            # keeps answering while it runs.
            error_code = await anyio.to_thread.run_sync(
                lambda: probe_s3_bucket(
                    endpoint_url=endpoint_url,
                    bucket=bucket,
                    region=region,
                    addressing_style=addressing_style,
                    access_key=effective_access,
                    secret_key=effective_secret,
                )
            )
            if error_code is not None:
                raise SetupProblem(
                    422,
                    f"S3 connection test failed ({error_code})",
                    error_code=error_code,
                    fields={"s3_endpoint_url": f"S3 connection test failed ({error_code})"},
                )

        await _persist_without_marker(
            config,
            endpoint_url=endpoint_url,
            bucket=bucket,
            region=region,
            addressing_style=addressing_style,
            access_key=access_key,
            secret_key=secret_key,
            effective_access=effective_access,
            effective_secret=effective_secret,
            uow=uow,
        )
        await _release_uow_read_phase(uow)

        try:
            await run_model_download()
        except ModelDownloadError as exc:
            raise SetupProblem(
                422,
                f"model download failed ({exc.code})",
                error_code=exc.code,
            ) from None
        except InvalidOperationError:
            raise SetupProblem(
                422,
                "model download failed (download_failed)",
                error_code="download_failed",
            ) from None

        await _write_completion_marker(config, uow=uow)
        return build_status(config)


def complete_setup(
    config: Settings,
    *,
    endpoint_url: str,
    bucket: str,
    region: str,
    addressing_style: str,
    access_key: str,
    secret_key: str,
    force: bool = False,
) -> dict[str, Any]:
    """Synchronous completion wrapper over :func:`complete_setup_async`.

    Preserves the thread-friendly call shape (callers may invoke it from worker
    threads): runs the async flow with a loop-local async engine and UnitOfWork.
    """

    kwargs: dict[str, Any] = {
        "endpoint_url": endpoint_url,
        "bucket": bucket,
        "region": region,
        "addressing_style": addressing_style,
        "access_key": access_key,
        "secret_key": secret_key,
        "force": force,
    }

    async def _run_flow() -> dict[str, Any]:
        from sqlalchemy.ext.asyncio import AsyncSession
        from sqlalchemy.pool import NullPool

        from app.db.engine import create_async_db_engine
        from app.repositories.unit_of_work import UnitOfWork

        engine = create_async_db_engine(config.database_url, config, poolclass=NullPool)
        try:
            async with (
                AsyncSession(engine, expire_on_commit=False, autoflush=False) as session,
                UnitOfWork(session) as uow,
            ):
                return await complete_setup_async(config, uow=uow, **kwargs)
        finally:
            await engine.dispose()

    def _run_isolated() -> dict[str, Any]:
        if sys.platform == "win32":
            import selectors

            loop = asyncio.SelectorEventLoop(selectors.SelectSelector())
            try:
                return loop.run_until_complete(_run_flow())
            finally:
                loop.close()
        return asyncio.run(_run_flow())

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        with _COMPLETE_WRITE_LOCK:
            return _run_isolated()

    outcome: dict[str, Any] = {}

    def _run() -> None:
        try:
            with _COMPLETE_WRITE_LOCK:
                outcome["value"] = _run_isolated()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the loop
            outcome["error"] = exc

    thread = threading.Thread(target=_run, name="setup-complete")
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def ensure_token_when_incomplete(config: Settings) -> str | None:
    """Mint the per-boot token when setup is incomplete; return it or None.

    Thin incomplete-guard over :func:`get_or_create_setup_token` (the single
    minting getter): the boot lifespan and the setup routes call this so a
    token exists exactly while setup is pending, and never after completion
    or after budget invalidation (the getter returns ``None`` then). An
    unreadable persisted setup state surfaces on the setup routes themselves
    as 503; here it must not wedge boot, must not mint (fail closed), and is
    warned without naming token material for diagnosability.
    """

    try:
        if not config.setup_complete:
            return get_or_create_setup_token()
    except ValueError:
        logger.warning("setup token not minted: persisted setup state is unavailable")
    return None


__all__ = [
    "LOOPBACK_HOSTS",
    "S3_ERROR_CODES",
    "SETUP_TOKEN_MAX_FAILED_ATTEMPTS",
    "ModelDownloadProgress",
    "ModelDownloadState",
    "ModelDownloadStatus",
    "ModelProbeStore",
    "SetupAuthState",
    "SetupProblem",
    "build_operator_facts",
    "build_s3_client",
    "build_status",
    "build_status_async",
    "classify_s3_error",
    "complete_setup",
    "complete_setup_async",
    "ensure_token_when_incomplete",
    "get_or_create_setup_token",
    "invalidate_setup_token",
    "is_loopback_host",
    "model_download_snapshot",
    "parse_host_header",
    "probe_bucket_model_count",
    "probe_s3_bucket",
    "reset_model_download_state",
    "reset_setup_token_attempts",
    "reset_setup_token_state",
    "run_model_download",
    "setup_auth_state",
    "setup_token_matches",
    "test_connection",
    "verify_setup_token",
]
