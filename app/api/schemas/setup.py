"""First-run setup wizard request and response models.

Secret material is write-only: the request models carry the submitted
access/secret keys, but no response model has a field for a secret value -
only ``*_present`` booleans. Field names accept the unprefixed wizard
spellings (``endpoint_url``, ``bucket``, ...) as well as the persisted
``s3_*`` spellings, so both client generations keep working.
"""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlparse

from pydantic import AliasChoices, ConfigDict, Field, field_validator

from app.api.schemas.common import APIModel

AddressingStyle = Literal["path", "virtual", "auto"]

# Structured S3-probe outcomes shared by test-s3 and complete. The endpoint
# never echoes provider messages (they may embed request/credential data);
# this closed vocabulary is all a client ever sees.
S3ErrorCode = Literal[
    "unreachable",
    "bucket_not_found",
    "access_denied",
    "invalid_request",
    "not_configured",
]


ModelsState = Literal["not_started", "downloading", "complete", "failed", "partial"]


class SetupStatusOut(APIModel):
    """Secret-free setup facts: what is configured, never credential values."""

    setup_complete: bool = False
    s3_configured: bool = False
    s3_endpoint_url: str | None = None
    s3_bucket: str | None = None
    s3_region: str | None = None
    s3_addressing_style: str | None = None
    access_key_present: bool = False
    secret_key_present: bool = False
    # Live model-download progress (setup completion downloads/uploads the
    # pinned artifacts before writing the completion marker).
    models_state: ModelsState = "not_started"
    models_total: int = 0
    models_done: int = 0
    models_current: str | None = None
    models_error_code: str | None = None


class SetupCompleteOut(SetupStatusOut):
    ok: bool = True


class OperatorSettingsOut(APIModel):
    """Read-only operator facts for the Settings page (no secrets).

    Effective values from the live ``Settings``: ``voice_*`` gates are the
    legacy ``match_floor`` / ``match_margin`` settings, and each ``face_*``
    gate is its face-specific setting when set, else the legacy counterpart
    (the settings layer of the face-threshold resolver; a calibrated face
    model's measured thresholds, when present, override these and are shown
    in Identity review). ``asr_language=None`` means auto (detect per
    episode). No credential values or file contents appear here.
    """

    asr_backend: str
    asr_language: str | None
    diarizer_backend: str
    face_backend: str
    face_embed_backend: str | None
    voice_backend: str
    asd_backend: str
    include_asd: bool
    vad_backend: str
    voice_floor: float
    voice_margin: float
    face_floor: float
    face_margin: float
    voice_asnorm: bool
    voice_qmf_k: float
    asd_aggregation: str
    asd_smoothing_frames: int
    asd_competition: bool
    asd_tracked_crops: bool
    voice_window_s: float
    voice_min_window_s: float
    voice_max_windows: int
    upload_max_bytes: int
    upload_max_files: int
    queue_names: str
    models_dir: str


def normalize_s3_endpoint_url(value: str) -> str:
    """Normalize/validate an S3 endpoint input (shared by setup and settings)."""

    text = value.strip()
    # Scheme-less endpoints ("truenas.example:9000", as NAS UIs show
    # them) are plain-http S3: normalize to an explicit http URL so the
    # stored value is canonical. https stays explicit-only.
    if "://" not in text:
        text = "http://" + text.lstrip("/")
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("endpoint must be an http(s) URL")
    if any(char.isspace() for char in text):
        raise ValueError("endpoint must be an http(s) URL")
    # Credentials-in-URL must never be accepted (and then echoed by
    # status): the wizard takes keys in their own fields. Query and
    # fragment have no meaning for an S3 endpoint either. (The spike
    # tool's env loader is a separate, operator-side surface and
    # keeps accepting userinfo endpoints; only this input is refused.)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("endpoint URL must not contain credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("endpoint URL must not contain a query or fragment")
    return text


def normalize_s3_bucket(value: str) -> str:
    text = value.strip()
    if not text or any(char.isspace() or char in "/\\" for char in text):
        raise ValueError("bucket must be a non-empty bucket name")
    return text


def normalize_s3_region(value: str) -> str:
    text = value.strip() or "us-east-1"
    if any(char.isspace() for char in text):
        raise ValueError("region must be a non-empty region name")
    return text


def strip_s3_secret(value: str) -> str:
    return value.strip()


class S3ConnectionRequest(APIModel):
    """Submitted S3 values for a probe (test-s3) or completion (complete).

    Blank access/secret fields mean "keep the stored volume secret"; see
    :mod:`app.services.setup` for the fallback rules.
    """

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    s3_endpoint_url: str = Field(
        validation_alias=AliasChoices("s3_endpoint_url", "endpoint_url", "endpoint"),
    )
    s3_bucket: str = Field(
        validation_alias=AliasChoices("s3_bucket", "bucket"),
    )
    s3_region: str = Field(
        default="us-east-1",
        validation_alias=AliasChoices("s3_region", "region"),
    )
    s3_addressing_style: AddressingStyle = Field(
        default="path",
        validation_alias=AliasChoices("s3_addressing_style", "addressing_style", "addressing"),
    )
    s3_access_key: str = Field(
        default="",
        validation_alias=AliasChoices("s3_access_key", "access_key", "access_key_id"),
    )
    s3_secret_key: str = Field(
        default="",
        validation_alias=AliasChoices("s3_secret_key", "secret_key", "secret_access_key"),
    )

    @field_validator("s3_endpoint_url", mode="after")
    @classmethod
    def _endpoint_must_be_http_url(cls, value: str) -> str:
        return normalize_s3_endpoint_url(value)

    @field_validator("s3_bucket", mode="after")
    @classmethod
    def _bucket_must_be_non_empty(cls, value: str) -> str:
        return normalize_s3_bucket(value)

    @field_validator("s3_region", mode="after")
    @classmethod
    def _region_must_be_token(cls, value: str) -> str:
        return normalize_s3_region(value)

    @field_validator("s3_access_key", "s3_secret_key", mode="after")
    @classmethod
    def _secret_must_be_token(cls, value: str) -> str:
        # Secrets are accepted verbatim (only surrounding whitespace from a
        # form paste is trimmed); never include the value in any message.
        return strip_s3_secret(value)


class SetupTestS3Request(S3ConnectionRequest):
    """Probe-only submission; persists nothing."""


class SetupCompleteRequest(S3ConnectionRequest):
    """Completion submission. ``force`` is the save-anyway hatch that skips
    the live probe when the bucket is temporarily unreachable."""

    force: bool = False


class S3ConnectionTestOut(APIModel):
    """Structured, secret-free probe result."""

    ok: bool
    error_code: S3ErrorCode | None = None


__all__ = [
    "ModelsState",
    "normalize_s3_bucket",
    "normalize_s3_endpoint_url",
    "normalize_s3_region",
    "strip_s3_secret",
    "OperatorSettingsOut",
    "S3ConnectionRequest",
    "S3ConnectionTestOut",
    "SetupCompleteOut",
    "SetupCompleteRequest",
    "SetupStatusOut",
    "SetupTestS3Request",
]
