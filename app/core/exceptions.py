"""Domain exceptions. Services raise these; the API layer maps them to HTTP.

No FastAPI or ``HTTPException`` is imported here or in any service.
"""

from __future__ import annotations

from typing import Any


class DomainError(Exception):
    """Base class for expected, user-facing domain failures."""

    status_code = 422

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(DomainError):
    status_code = 404

    def __init__(self, resource: str, key: Any) -> None:
        super().__init__(f"{resource} {key!r} was not found")
        self.resource = resource
        self.key = key


class ConflictError(DomainError):
    status_code = 409


class UnauthorizedError(DomainError):
    """A missing, invalid or expired capability token."""

    status_code = 401


class PreconditionRequiredError(DomainError):
    """A required optimistic-concurrency precondition was not supplied."""

    status_code = 428


class InvalidOperationError(DomainError):
    status_code = 422


class TranslationError(DomainError):
    """A stored project cannot be translated without exposing host data.

    A server-side inconsistency (never a caller mistake), so it answers 500:
    the message says what failed and never echoes a path.
    """

    status_code = 500


class InvalidMediaError(DomainError):
    """The supplied file or bundle cannot be read as media."""

    status_code = 422


class PayloadTooLargeError(DomainError):
    """The uploaded payload exceeds a configured size cap."""

    status_code = 413


class UnsupportedMediaTypeError(DomainError):
    """The uploaded file's extension or content is not accepted for its kind."""

    status_code = 415


class StorageError(DomainError):
    """An object-store operation failed.

    Messages are deliberately generic: they never carry credential material,
    endpoint secrets or absolute host paths from the underlying backend.
    """

    status_code = 500


class StorageNotFoundError(StorageError):
    """The requested object does not exist in the object store."""

    status_code = 404


class StorageAlreadyExistsError(StorageError):
    """A conditional create found the object already present."""

    status_code = 409


class StorageUnsupportedError(StorageError):
    """The selected backend does not support the requested operation."""

    status_code = 501


class StorageRangeNotSatisfiableError(StorageError):
    """The requested byte range lies outside the stored object."""

    status_code = 416
