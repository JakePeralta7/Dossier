"""At-rest encryption helpers for secrets stored in PostgreSQL.

``DOSSIER_SETTINGS_KEY`` is bootstrap-only SecretStr material (>= 32 chars).
The Fernet key is derived as ``base64url(sha256(key))``; plaintext, key
material and ciphertexts are never logged or placed in error messages.
"""

from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet, InvalidToken
from pydantic import SecretStr

from app.core.settings_errors import (
    SettingsKeyInvalidError,
    SettingsKeyMissingError,
    SettingsSecretUnavailableError,
)

MIN_SETTINGS_KEY_LENGTH = 32


def _key_text(settings_key: str | SecretStr | None) -> str:
    if settings_key is None:
        return ""
    if isinstance(settings_key, SecretStr):
        return settings_key.get_secret_value().strip()
    return str(settings_key).strip()


def derive_fernet_key(settings_key: str | SecretStr | None) -> bytes:
    text = _key_text(settings_key)
    if not text:
        raise SettingsKeyMissingError()
    if len(text) < MIN_SETTINGS_KEY_LENGTH:
        raise SettingsKeyInvalidError()
    return base64.urlsafe_b64encode(hashlib.sha256(text.encode("utf-8")).digest())


def encrypt_secret(settings_key: str | SecretStr | None, plaintext: str) -> str:
    """Encrypt one non-empty secret value (raises if key missing/invalid)."""

    if not isinstance(plaintext, str) or not plaintext:
        raise ValueError("secret value must be a non-empty string")
    key = derive_fernet_key(settings_key)
    return Fernet(key).encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_secret(settings_key: str | SecretStr | None, ciphertext: str) -> str:
    """Decrypt one stored secret; fail closed without leaking material."""

    key = derive_fernet_key(settings_key)
    try:
        raw = Fernet(key).decrypt(ciphertext.encode("ascii"))
        return raw.decode("utf-8")
    except InvalidToken, ValueError, UnicodeError:
        raise SettingsSecretUnavailableError() from None


def settings_key_fingerprint(settings_key: str | SecretStr | None) -> str:
    """Opaque fingerprint for cache keys (never reversible/logged)."""

    return hashlib.sha256(_key_text(settings_key).encode("utf-8")).hexdigest()


__all__ = [
    "MIN_SETTINGS_KEY_LENGTH",
    "decrypt_secret",
    "derive_fernet_key",
    "encrypt_secret",
    "settings_key_fingerprint",
]
