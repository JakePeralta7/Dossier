"""The object-store key vocabulary storage owns.

Storage is infrastructure: it sits below the application layers (API,
services, repositories, models), so it never imports them. Key builders shared
with the layers above live here and are re-exported by their former homes
(``app.services.paths``) so every existing importer keeps working unchanged.
"""

from __future__ import annotations

from app.storage.base import validate_object_key

MODELS_KEY_PREFIX = "models"


def object_key(prefix: str, *parts: str) -> str:
    """Join a workspace prefix and suffix parts into one validated key."""

    segments = [prefix, *[part.strip("/") for part in parts if part.strip("/")]]
    return validate_object_key("/".join(segments))


def model_key(relative_path: str) -> str:
    """One model artifact: ``models/<models_dir-relative path>``."""

    return object_key(MODELS_KEY_PREFIX, relative_path)


__all__ = ["MODELS_KEY_PREFIX", "model_key", "object_key"]
