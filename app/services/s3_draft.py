"""One merge primitive for the S3 connection-test drafts.

Both probe endpoints (/setup/test-s3 and /api/settings/test-s3) build their
effective endpoint, bucket, region, addressing style and credentials through
this pure function instead of re-implementing the merge. Posted non-secret
values win (even when blank); a blank posted secret means "keep the stored
one". Unreadable stored secrets are reported as error codes on the draft,
never raised and never echoed as plaintext.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from app.config import Settings
from app.core.settings_runtime import resolve_stored_secret


@dataclass(frozen=True, slots=True)
class S3Draft:
    endpoint_url: str
    bucket: str
    region: str
    addressing_style: str
    access_key: str
    secret_key: str
    access_key_error: str | None = None
    secret_key_error: str | None = None


def _merged_text(posted: str | None, stored: object, default: str = "") -> str:
    if posted is not None:
        return posted.strip()
    text = str(stored if stored is not None else default)
    return text.strip()


def _merged_secret(
    config: Settings,
    name: str,
    posted: str | None,
    *,
    secret_keys: frozenset[str] | None,
    secret_errors: Mapping[str, str] | None,
) -> tuple[str, str | None]:
    if posted is not None and posted.strip():
        return posted.strip(), None
    state = resolve_stored_secret(
        config,
        name,
        secret_keys=secret_keys,
        secret_errors=secret_errors,
    )
    return state.value, state.error


def merge_s3_draft(
    config: Settings,
    *,
    endpoint_url: str | None = None,
    bucket: str | None = None,
    region: str | None = None,
    addressing_style: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
    secret_keys: frozenset[str] | None = None,
    secret_errors: Mapping[str, str] | None = None,
) -> S3Draft:
    """Merge a posted S3 draft over the live stored configuration.

    Pure: no I/O, no logging and no raising for unreadable stored secrets -
    their coded error is carried on the draft instead. secret_keys and
    secret_errors let a caller pass a snapshot's private markers; when
    omitted the resolver reads the live ones from config.
    """

    merged_access, access_error = _merged_secret(
        config,
        "s3_access_key",
        access_key,
        secret_keys=secret_keys,
        secret_errors=secret_errors,
    )
    merged_secret, secret_error = _merged_secret(
        config,
        "s3_secret_key",
        secret_key,
        secret_keys=secret_keys,
        secret_errors=secret_errors,
    )
    return S3Draft(
        endpoint_url=_merged_text(endpoint_url, config.s3_endpoint_url),
        bucket=_merged_text(bucket, config.s3_bucket),
        region=_merged_text(region, config.s3_region, "us-east-1") or "us-east-1",
        addressing_style=(
            addressing_style
            if addressing_style is not None
            else str(config.s3_addressing_style or "path")
        ),
        access_key=merged_access,
        secret_key=merged_secret,
        access_key_error=access_error,
        secret_key_error=secret_error,
    )
