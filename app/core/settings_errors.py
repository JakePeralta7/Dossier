"""Coded, secret-free errors for the PostgreSQL settings/secrets store.

Every class owns its HTTP mapping - status, problem ``code``, fixed detail and
optional field map - so the API layer renders one envelope without
re-dispatching on types or code strings. All messages name settings or fields
only: values, ciphertexts, plaintexts and key material never appear in
exception text or logs.
"""

from __future__ import annotations

from collections.abc import Mapping

_UNAVAILABLE_DETAIL = "settings store is unavailable"
# Ad-hoc codes the service layer constructs the base class with when a stored
# secret cannot be read; they keep the decryption detail.
_SECRET_CODE_DETAILS: Mapping[str, str] = {
    "settings_secret_unreadable": "stored secret cannot be decrypted",
    "settings_key_missing": "stored secret cannot be decrypted",
    "settings_key_invalid": "stored secret cannot be decrypted",
}


class SettingsStoreError(ValueError):
    """Base error for the persisted settings store (fail-closed, coded)."""

    code = "settings_store_error"
    status_code = 503
    detail = _UNAVAILABLE_DETAIL

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        fields: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.fields: dict[str, str] = dict(fields or {})
        # Only the base class derives its detail from an ad-hoc code; every
        # subclass keeps its own fixed detail whatever code it carries.
        if type(self) is SettingsStoreError:
            self.detail = _SECRET_CODE_DETAILS.get(self.code, _UNAVAILABLE_DETAIL)

    @property
    def api_code(self) -> str:
        """Problem-document code; defaults to the store code."""
        return self.code

    @property
    def api_fields(self) -> dict[str, str] | None:
        """Problem-document field map; only validation errors carry one."""
        return None


class SettingsKeyMissingError(SettingsStoreError):
    code = "settings_key_missing"
    status_code = 503
    detail = "settings encryption key is not configured"

    def __init__(self) -> None:
        super().__init__("DOSSIER_SETTINGS_KEY is not configured")


class SettingsKeyInvalidError(SettingsStoreError):
    code = "settings_key_invalid"
    status_code = 503
    detail = "settings encryption key is not configured"

    def __init__(self) -> None:
        super().__init__("DOSSIER_SETTINGS_KEY is invalid")


class SettingsSecretUnavailableError(SettingsStoreError):
    code = "settings_secret_unreadable"
    status_code = 503
    detail = "stored secret cannot be decrypted"

    def __init__(self) -> None:
        super().__init__("stored secret cannot be decrypted")


class SettingsStoreUnavailableError(SettingsStoreError):
    code = "settings_store_unavailable"
    status_code = 503
    detail = "settings store is unavailable"

    def __init__(self) -> None:
        super().__init__("settings store is unavailable")


class SettingsValidationError(SettingsStoreError):
    code = "settings_invalid"
    status_code = 422
    detail = "settings validation failed"

    def __init__(self, fields: Mapping[str, str], message: str | None = None) -> None:
        names = ", ".join(sorted(fields))
        super().__init__(
            message or ("invalid settings: " + names if names else "invalid settings"),
            fields=fields,
        )

    @property
    def api_code(self) -> str:
        return "ValidationError"

    @property
    def api_fields(self) -> dict[str, str] | None:
        return self.fields


class SettingsConflictError(SettingsStoreError):
    code = "settings_conflict"
    status_code = 409
    detail = "settings revision conflict"

    def __init__(self) -> None:
        super().__init__("settings revision conflict")


__all__ = [
    "SettingsConflictError",
    "SettingsKeyInvalidError",
    "SettingsKeyMissingError",
    "SettingsSecretUnavailableError",
    "SettingsStoreError",
    "SettingsStoreUnavailableError",
    "SettingsValidationError",
]
