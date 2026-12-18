"""SQLAlchemy column types for the closed vocabularies.

The database stays text + CHECK (see app.core.enums); these types only
translate between the stored string and the enum at the ORM boundary. They
are deliberately source-kind-specific for now: a generic enum-backed text
type is a follow-up once another column adopts one.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import Text
from sqlalchemy.engine import Dialect
from sqlalchemy.types import TypeDecorator

from app.core.enums import SourceKind


class SourceKindText(TypeDecorator[SourceKind]):
    """A text column that reads back as SourceKind.

    Writes accept the enum or its plain string value, so pre-transaction
    copies and legacy callers keep working; reads always return the enum.
    The DDL is unchanged: impl is Text.
    """

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: SourceKind | str | None, dialect: Dialect) -> str | None:
        if value is None:
            return None
        return SourceKind(value).value

    def process_result_value(self, value: Any, dialect: Dialect) -> SourceKind | None:
        if value is None:
            return None
        return SourceKind(value)


__all__ = ["SourceKindText"]
