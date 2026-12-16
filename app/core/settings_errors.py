"""Coded, secret-free errors for the PostgreSQL settings/secrets store.

All messages name settings or fields only: values, ciphertexts, plaintexts and
key material never appear in exception text or logs.
"""

from __future__ import annotations

from collections.abc import Mapping


class SettingsStoreError(ValueError):
    """Base error for the persisted settings store (fail-closed, coded)."""

    code = "settings_store_error"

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


class SettingsKeyMissingError(SettingsStoreError):
    code = "settings_key_missing"

    def __init__(self) -> None:
        super().__init__("DOSSIER_SETTINGS_KEY is not configured")


class SettingsKeyInvalidError(SettingsStoreError):
    code = "settings_key_invalid"

    def __init__(self) -> None:
        super().__init__("DOSSIER_SETTINGS_KEY is invalid")


class SettingsSecretUnavailableError(SettingsStoreError):
    code = "settings_secret_unreadable"

    def __init__(self) -> None:
        super().__init__("stored secret cannot be decrypted")


class SettingsStoreUnavailableError(SettingsStoreError):
    code = "settings_store_unavailable"

    def __init__(self) -> None:
        super().__init__("settings store is unavailable")


class SettingsValidationError(SettingsStoreError):
    code = "settings_invalid"

    def __init__(self, fields: Mapping[str, str], message: str | None = None) -> None:
        names = ", ".join(sorted(fields))
        super().__init__(
            message or ("invalid settings: " + names if names else "invalid settings"),
            fields=fields,
        )


class SettingsConflictError(SettingsStoreError):
    code = "settings_conflict"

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
