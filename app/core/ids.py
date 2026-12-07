"""UUIDv7 helpers.

The database default is ``uuidv7()``. When an id is needed before a flush (or in
tests), generate a v7 here and convert to the standard-library ``UUID`` type
that SQLAlchemy's PGUUID accepts.
"""

from __future__ import annotations

from uuid import UUID

from uuid_utils import uuid7


def new_uuid7() -> UUID:
    return UUID(int=uuid7().int)


__all__ = ["new_uuid7"]
