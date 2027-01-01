"""Consent parsing, precedence and the minimal export shape.

Pure unit tests: ``app.core.consent`` is standard-library only, so no database
or fixtures are involved.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from app.core.consent import (
    ConsentError,
    consent_state,
    minimal_consent,
    normalize_consent,
    require_active,
)

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)


# --------------------------------------------------------------------------- state


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "missing"),
        ({}, "missing"),
        ({"status": "pending"}, "missing"),
        ({"granted": True}, "active"),
        ({"status": "granted"}, "active"),
        ({"granted": True, "status": "granted"}, "active"),
        ({"granted": False}, "invalid"),
        ({"granted": "yes"}, "missing"),
        ({"status": "withdrawn"}, "withdrawn"),
        ({"status": "revoked"}, "withdrawn"),
        ({"status": "expired"}, "expired"),
        ({"withdrawn_at": "2026-01-01T00:00:00Z"}, "withdrawn"),
        # Withdrawal beats a stale grant claim.
        ({"granted": True, "withdrawn_at": "2026-01-01T00:00:00Z"}, "withdrawn"),
        ({"granted": True, "status": "withdrawn"}, "withdrawn"),
        # Expiry: strictly at or before now.
        ({"granted": True, "expires_at": "2026-05-31T23:59:59Z"}, "expired"),
        ({"granted": True, "expires_at": "2026-06-01T12:00:00Z"}, "expired"),
        ({"granted": True, "expires_at": "2026-12-31T00:00:00Z"}, "active"),
        ({"granted": True, "expires_at": "not-a-date"}, "invalid"),
        # Precedence: withdrawal before expiry before the granted claim.
        (
            {"granted": True, "status": "withdrawn", "expires_at": "2026-12-31"},
            "withdrawn",
        ),
        ({"granted": False, "withdrawn_at": "2026-01-01"}, "withdrawn"),
        ({"granted": False, "expires_at": "2026-01-01"}, "expired"),
    ],
)
def test_state_matrix(raw: dict[str, Any] | None, expected: str) -> None:
    assert consent_state(raw, now=NOW) == expected


def test_non_mapping_consent_is_invalid() -> None:
    assert consent_state("granted") == "invalid"  # type: ignore[arg-type]
    assert consent_state(["granted"]) == "invalid"  # type: ignore[arg-type]
    assert consent_state({"status": ["granted"]}) == "invalid"


def test_naive_timestamps_are_read_as_utc() -> None:
    assert (
        consent_state({"granted": True, "expires_at": "2026-06-01T12:00:00"}, now=NOW) == "expired"
    )
    assert (
        consent_state(
            {"granted": True, "expires_at": datetime(2026, 6, 2)},
            now=datetime(2026, 6, 1),
        )
        == "active"
    )


# --------------------------------------------------------------------------- purposes


@pytest.mark.parametrize("purpose", ["labels", "pensieve", "anything"])
def test_legacy_grant_is_active_for_every_purpose(purpose: str) -> None:
    require_active({"granted": True}, purpose=purpose)


def test_scopes_restrict_purposes() -> None:
    raw = {"granted": True, "scopes": ["labels"]}
    require_active(raw, purpose="labels")
    with pytest.raises(ConsentError, match="does not cover"):
        require_active(raw, purpose="pensieve")


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        {"status": "pending"},
        {"status": "withdrawn"},
        {"status": "expired"},
        {"granted": False},
        {"granted": True, "expires_at": "2020-01-01T00:00:00Z"},
        {"granted": True, "scopes": "labels"},
    ],
)
def test_require_active_refuses_non_active_records(
    raw: dict[str, Any] | None,
) -> None:
    with pytest.raises(ConsentError, match="consent"):
        require_active(raw, purpose="labels", now=NOW)


# --------------------------------------------------------------------------- normalize


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            {
                "granted": True,
                "status": "granted",
                "scopes": ["pensieve", "labels", "labels"],
                "evidence": {"kind": "signed-form"},
                "signed": True,
                "note": "never stored",
            },
            {
                "granted": True,
                "status": "granted",
                "scopes": ["labels", "pensieve"],
                "evidence": {"kind": "signed-form"},
            },
        ),
        ({"granted": True}, {"granted": True, "status": "granted"}),
        (None, {}),
        ({}, {}),
    ],
)
def test_normalize_keeps_known_keys_and_drops_unknown(
    raw: dict[str, Any] | None, expected: dict[str, Any]
) -> None:
    assert normalize_consent(raw) == expected


def test_normalize_serialises_datetime_fields() -> None:
    normalized = normalize_consent(
        {"granted": True, "expires_at": datetime(2027, 1, 1, tzinfo=UTC)}
    )
    assert normalized["expires_at"] == "2027-01-01T00:00:00+00:00"


@pytest.mark.parametrize(
    "raw",
    [
        {"granted": True, "withdrawn_at": "2026-01-01T00:00:00Z"},
        {"granted": True, "status": "withdrawn"},
        {"granted": True, "status": "revoked"},
        {"granted": True, "status": "expired"},
        {"granted": False, "status": "granted"},
        {"status": "granted", "withdrawn_at": "2026-01-01T00:00:00Z"},
    ],
)
def test_normalize_rejects_contradictions(raw: dict[str, Any]) -> None:
    with pytest.raises(ConsentError):
        normalize_consent(raw)


@pytest.mark.parametrize(
    "raw",
    [
        {"granted": "yes"},
        {"status": 3},
        {"status": ""},
        {"scopes": "labels"},
        {"scopes": ["labels", 3]},
        {"expires_at": "soon"},
        {"withdrawn_at": ["2026-01-01"]},
    ],
)
def test_normalize_rejects_bad_types(raw: dict[str, Any]) -> None:
    with pytest.raises(ConsentError):
        normalize_consent(raw)


def test_normalize_rejects_a_non_mapping() -> None:
    with pytest.raises(ConsentError, match="object"):
        normalize_consent(["granted"])  # type: ignore[arg-type]


# --------------------------------------------------------------------------- export shape


def test_minimal_export_shape_is_derived_not_trusted() -> None:
    assert minimal_consent(None) == {"granted": False, "status": "missing"}
    assert minimal_consent({"granted": True}) == {
        "granted": True,
        "status": "active",
    }
    assert minimal_consent({"granted": True, "status": "withdrawn"}) == {
        "granted": False,
        "status": "withdrawn",
    }
    assert minimal_consent({"granted": True, "expires_at": "2020-01-01T00:00:00Z"}) == {
        "granted": False,
        "status": "expired",
    }


def test_minimal_export_keeps_only_sorted_scopes() -> None:
    raw = {
        "granted": True,
        "scopes": ["pensieve", "labels"],
        "evidence": {"signature": "SECRET"},
        "granted_at": "2026-01-01T00:00:00Z",
        "expires_at": (datetime.now(UTC) + timedelta(days=3650)).isoformat(),
        "unknown": "never exported",
    }
    exported = minimal_consent(raw)
    assert exported == {
        "granted": True,
        "status": "active",
        "scopes": ["labels", "pensieve"],
    }
    assert "SECRET" not in str(exported)
    assert "unknown" not in exported
    assert "granted_at" not in exported


def test_minimal_export_omits_absent_scopes() -> None:
    assert "scopes" not in minimal_consent({"granted": True})
    assert minimal_consent({"granted": True, "scopes": []}) == {
        "granted": True,
        "status": "active",
        "scopes": [],
    }
