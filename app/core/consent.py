"""Consent records: classify, validate and gate ``person.consent``.

``person.consent`` is free-form JSONB, so every reader goes through this module
instead of trusting the raw object. Standard library only: this lives in
``app.core``, below services and the API.

A record's state is derived, never trusted, with this precedence:

- ``invalid``: the value is not an object, or it claims ``granted: false``;
- ``withdrawn``: ``withdrawn_at`` is set, or ``status`` is ``withdrawn``/``revoked``;
- ``expired``: ``status`` is ``expired``, or ``expires_at`` is at or before now;
- ``active``: ``granted is true`` or ``status == "granted"``;
- ``missing``: no record, or nothing that grants consent.

Withdrawal therefore beats a stale ``granted: true``, and an expiry beats it
too. Purposes in use are ``labels`` and ``pensieve``; when ``scopes`` is present
a purpose must be listed in it. The legacy ``{"granted": true}`` record has no
scopes and stays active for every purpose.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

KNOWN_CONSENT_KEYS = (
    "granted",
    "status",
    "scopes",
    "granted_at",
    "expires_at",
    "withdrawn_at",
    "evidence",
)
"""Keys the stored schema understands; anything else is dropped on write."""

_DATE_KEYS = ("granted_at", "expires_at", "withdrawn_at")
_INACTIVE_STATUSES = frozenset({"withdrawn", "revoked", "expired"})


class ConsentError(ValueError):
    """A consent record is malformed or does not permit the requested purpose."""


def consent_state(
    raw: Mapping[str, Any] | None, *, now: datetime | None = None
) -> str:
    """One of ``missing``, ``active``, ``withdrawn``, ``expired`` or ``invalid``."""

    if raw is None:
        return "missing"
    if not isinstance(raw, Mapping):
        return "invalid"

    if _present(raw.get("withdrawn_at")):
        return "withdrawn"

    status = raw.get("status")
    if status is not None and not isinstance(status, str):
        return "invalid"
    if status == "expired":
        return "expired"
    if status in {"withdrawn", "revoked"}:
        return "withdrawn"

    expires_at = raw.get("expires_at")
    if _present(expires_at):
        expires = _as_datetime(expires_at)
        if expires is None:
            # An unreadable expiry must never fall through to "active".
            return "invalid"
        if expires <= _moment(now):
            return "expired"

    granted = raw.get("granted")
    if granted is False:
        return "invalid"
    if granted is True or status == "granted":
        return "active"
    return "missing"


def require_active(
    raw: Mapping[str, Any] | None,
    *,
    purpose: str,
    now: datetime | None = None,
) -> None:
    """Raise :class:`ConsentError` unless ``purpose`` may use this record."""

    state = consent_state(raw, now=now)
    if state != "active":
        raise ConsentError(f"consent is {state} for purpose {purpose!r}")
    scopes = raw.get("scopes") if isinstance(raw, Mapping) else None
    if scopes is None:
        return
    if not isinstance(scopes, list) or not all(
        isinstance(scope, str) for scope in scopes
    ):
        raise ConsentError("consent scopes must be a list of strings")
    if purpose not in scopes:
        raise ConsentError(f"consent does not cover purpose {purpose!r}")


def normalize_consent(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep the known keys, canonicalise them and reject contradictions.

    This runs before a record is stored (person create/update). Evidence and
    dates are kept in the database; :func:`minimal_consent` is what may leave it.
    """

    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConsentError("consent must be an object")

    normalized: dict[str, Any] = {
        key: raw[key] for key in KNOWN_CONSENT_KEYS if key in raw
    }

    granted = normalized.get("granted")
    if "granted" in normalized and not isinstance(granted, bool):
        raise ConsentError("consent granted must be a boolean")

    status = normalized.get("status")
    if "status" in normalized and (
        not isinstance(status, str) or not status.strip()
    ):
        raise ConsentError("consent status must be a non-empty string")

    if "scopes" in normalized:
        scopes = normalized["scopes"]
        if not isinstance(scopes, list) or not all(
            isinstance(scope, str) for scope in scopes
        ):
            raise ConsentError("consent scopes must be a list of strings")
        normalized["scopes"] = sorted(set(scopes))

    for key in _DATE_KEYS:
        if key not in normalized:
            continue
        value = normalized[key]
        if _as_datetime(value) is None:
            raise ConsentError(
                f"consent {key} must be an ISO 8601 date or datetime"
            )
        if isinstance(value, datetime):
            normalized[key] = value.isoformat()

    withdrawn = _present(normalized.get("withdrawn_at"))
    if granted is True and withdrawn:
        raise ConsentError("consent cannot be granted and withdrawn together")
    if granted is True and status in _INACTIVE_STATUSES:
        raise ConsentError(
            f"consent cannot be granted while its status is {status!r}"
        )
    if granted is False and status == "granted":
        raise ConsentError("consent cannot be refused while status is 'granted'")
    if withdrawn and status == "granted":
        raise ConsentError("consent cannot be withdrawn while status is 'granted'")

    if granted is True and "status" not in normalized:
        # The legacy {"granted": true} shape keeps working with one canonical
        # spelling instead of a second interpretation at every reader.
        normalized["status"] = "granted"
    return normalized


def minimal_consent(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """The only consent shape that may leave Dossier in an export.

    ``granted`` reflects the derived state (not the raw claim), ``status`` is
    that state, and ``scopes`` is a sorted list only when the record had the
    key. Evidence, dates and unknown keys never reach the payload.
    """

    state = consent_state(raw)
    payload: dict[str, Any] = {"granted": state == "active", "status": state}
    if isinstance(raw, Mapping) and "scopes" in raw:
        scopes = raw.get("scopes")
        payload["scopes"] = (
            sorted(set(scopes))
            if isinstance(scopes, list)
            and all(isinstance(scope, str) for scope in scopes)
            else []
        )
    return payload


def _present(value: Any) -> bool:
    """A date field counts as set unless it is absent/empty (fail closed)."""

    return value is not None and value != ""


def _moment(now: datetime | None) -> datetime:
    return _as_aware(datetime.now(UTC) if now is None else now)


def _as_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return _as_aware(value)
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _as_aware(parsed)


def _as_aware(value: datetime) -> datetime:
    """Naive timestamps are read as UTC so comparisons never raise."""

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


__all__ = [
    "KNOWN_CONSENT_KEYS",
    "ConsentError",
    "consent_state",
    "minimal_consent",
    "normalize_consent",
    "require_active",
]
