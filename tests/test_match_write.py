"""Unit tests for MatchWrite.conflict_on_retryable (no database needed).

The wrapper is exercised directly with fabricated DBAPIError instances:
retryable sqlstates and integrity errors become ConflictError carrying the
call-site message; anything else propagates unchanged.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.core.exceptions import ConflictError
from app.repositories.unit_of_work import UnitOfWork
from app.services.match_reads import MatchReads
from app.services.match_write import MatchWrite
from app.storage.base import ObjectStore

_MESSAGE = "face cluster 'c1' was updated concurrently; retry the operation"


def _write() -> MatchWrite:
    # The wrapper never touches its collaborators, so inert stand-ins suffice
    # to construct the real MatchWrite.
    return MatchWrite(
        cast(UnitOfWork, object()),
        store=cast(ObjectStore, object()),
        reads=cast(MatchReads, object()),
    )


def _dbapi_error(sqlstate: str | None) -> DBAPIError:
    orig = SimpleNamespace(sqlstate=sqlstate)
    return DBAPIError("INSERT INTO job VALUES (%s)", (1,), orig)


async def test_conflict_on_retryable_maps_retryable_sqlstate_to_conflict() -> None:
    err = _dbapi_error("40001")  # serialization_failure is retryable
    with pytest.raises(ConflictError) as excinfo:
        async with _write().conflict_on_retryable(_MESSAGE):
            raise err

    assert str(excinfo.value) == _MESSAGE
    assert excinfo.value.__cause__ is err


async def test_conflict_on_retryable_maps_integrity_error_to_conflict() -> None:
    err = IntegrityError("INSERT INTO job VALUES (%s)", (1,), SimpleNamespace(sqlstate="23505"))
    with pytest.raises(ConflictError) as excinfo:
        async with _write().conflict_on_retryable(_MESSAGE):
            raise err

    assert str(excinfo.value) == _MESSAGE
    assert excinfo.value.__cause__ is err


async def test_conflict_on_retryable_reraises_non_retryable_unchanged() -> None:
    err = _dbapi_error("23514")  # check_violation is not a retryable sqlstate
    with pytest.raises(DBAPIError) as excinfo:
        async with _write().conflict_on_retryable(_MESSAGE):
            raise err

    assert excinfo.value is err
