"""Test doubles: a recording Dossier client and deterministic results."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from dossier_client import OperationResult


@dataclass(frozen=True, slots=True)
class Call:
    """One recorded ``execute`` call."""

    operation_id: str
    path_params: dict[str, Any] | None
    query: dict[str, Any] | None
    body: Any


@dataclass
class FakeClient:
    """Records execute() calls and returns scripted outcomes in order.

    An outcome may be an :class:`OperationResult` or an exception to raise.
    Running out of scripted outcomes is an assertion failure, not a silent
    empty response.
    """

    outcomes: deque[Any] = field(default_factory=deque)
    calls: list[Call] = field(default_factory=list)
    closed: bool = False

    def __init__(self, outcomes: Iterable[Any] = ()) -> None:
        self.outcomes = deque(outcomes)
        self.calls = []
        self.closed = False

    def queue(self, *outcomes: Any) -> None:
        """Append more scripted outcomes."""
        self.outcomes.extend(outcomes)

    def execute(
        self,
        operation_id: str,
        *,
        path_params: dict[str, Any] | None = None,
        query: dict[str, Any] | None = None,
        body: Any = None,
    ) -> OperationResult:
        """Record the call and return (or raise) the next scripted outcome."""
        self.calls.append(
            Call(
                operation_id=operation_id,
                path_params=path_params,
                query=query,
                body=body,
            )
        )
        if not self.outcomes:
            raise AssertionError("FakeClient has no scripted outcome left")
        outcome = self.outcomes.popleft()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def close(self) -> None:
        self.closed = True


def make_result(
    operation_id: str = "shows_list",
    *,
    status: int = 200,
    data: Any = None,
    headers: dict[str, str] | None = None,
    request_id: str | None = None,
    attempts: int = 1,
) -> OperationResult:
    """Build a deterministic OperationResult."""
    return OperationResult(
        operation_id=operation_id,
        status=status,
        data=data,
        headers=headers or {},
        request_id=request_id,
        attempts=attempts,
    )
