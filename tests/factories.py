"""Polyfactory factories for the M1 models.

Every unique column is overridden explicitly so parallel or repeated builds
never collide. Ids use UUIDv7 to match the database defaults.
"""

from __future__ import annotations

from datetime import UTC, datetime

from polyfactory import Use
from polyfactory.factories.sqlalchemy_factory import SQLAlchemyFactory

from app.core.ids import new_uuid7
from app.models.episode import Episode
from app.models.person import Person
from app.models.show import Show
from app.models.source import Source


def _now() -> datetime:
    return datetime.now(UTC)


class ShowFactory(SQLAlchemyFactory[Show]):
    __model__ = Show
    __set_relationships__ = False
    __set_foreign_keys__ = False

    id = Use(new_uuid7)
    name = Use(lambda: f"Show {new_uuid7().hex[:8]}")
    language = "he"
    created_at = Use(_now)
    updated_at = Use(_now)


class EpisodeFactory(SQLAlchemyFactory[Episode]):
    __model__ = Episode
    __set_relationships__ = False
    __set_foreign_keys__ = False

    id = Use(new_uuid7)
    title = Use(lambda: f"Episode {new_uuid7().hex[:8]}")
    source_hash = None
    status = "pending"
    storage = "managed"
    workspace = ""
    media_root = ""
    media_path = ""
    transcript_generation = 0
    transcript_sha256 = ""
    captions_sha256 = ""
    created_at = Use(_now)
    updated_at = Use(_now)


class SourceFactory(SQLAlchemyFactory[Source]):
    __model__ = Source
    __set_relationships__ = False
    __set_foreign_keys__ = False

    id = Use(new_uuid7)
    kind = "angle"
    key = Use(lambda: f"cam-{new_uuid7().hex[:6]}")
    path = Use(lambda: f"angles/{new_uuid7().hex[:8]}.mp4")
    sha256 = ""
    stream_index = None
    root = ""
    role = ""


class PersonFactory(SQLAlchemyFactory[Person]):
    __model__ = Person
    __set_relationships__ = False
    __set_foreign_keys__ = False

    id = Use(new_uuid7)
    name = Use(lambda: f"Person {new_uuid7().hex[:8]}")
    role = ""
    aliases = Use(list)
    consent = Use(dict)
    created_at = Use(_now)
    updated_at = Use(_now)
