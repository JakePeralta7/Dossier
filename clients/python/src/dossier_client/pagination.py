"""Pagination: normalize Dossier list responses and iterate with a hard cap.

Dossier list endpoints are not uniform: most return a ``Page[T]`` envelope
(``items``, ``total``, ``limit``, ``offset``), some return a bare array and a
single-object response can be iterated as a one-item page.
:meth:`Page.from_result` normalizes all of them; :func:`iter_all` never loops
forever: the offset always advances and a hard row cap bounds the total.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from .errors import ProtocolError
from .transport import RawResponse

__all__ = [
    "DEFAULT_MAX_ROWS",
    "DEFAULT_PAGE_SIZE",
    "Page",
    "aiter_all",
    "iter_all",
]

#: Plan decision: a single logical listing never yields more than this.
DEFAULT_MAX_ROWS = 1000
DEFAULT_PAGE_SIZE = 100


@dataclass(frozen=True, slots=True)
class Page[T]:
    """One normalized page of a Dossier list response."""

    items: tuple[T, ...]
    total: int | None = None
    limit: int | None = None
    offset: int = 0

    @property
    def next_offset(self) -> int:
        """Offset to request for the following page."""
        return self.offset + len(self.items)

    @property
    def has_more(self) -> bool:
        """Whether another page may exist.

        Uses the server's exact ``total`` when present; otherwise a full page
        (``len(items) >= limit``) is the signal. A short or empty page ends.
        """
        if not self.items:
            return False
        if self.total is not None:
            return self.offset + len(self.items) < self.total
        if self.limit is not None:
            return len(self.items) >= self.limit
        return False

    @classmethod
    def from_result(cls, result: object) -> Page[T]:
        """Normalize an ``OperationResult``, ``RawResponse``, envelope, array or object.

        - an ``OperationResult`` contributes its ``data``;
        - a ``RawResponse`` is decoded as JSON;
        - an object with an ``items`` list is a ``Page[T]`` envelope;
        - a list or tuple is a bare array;
        - any other object is a one-item page;
        - ``None`` is an empty page.
        """
        payload = _payload(result)
        if payload is None:
            return cls(items=())
        if isinstance(payload, (list, tuple)):
            return cls(items=tuple(payload))
        if isinstance(payload, Mapping):
            return _from_mapping(payload)
        items = getattr(payload, "items", None)
        if isinstance(items, (list, tuple)):
            return cls(
                items=tuple(items),
                total=_optional_int(getattr(payload, "total", None)),
                limit=_optional_int(getattr(payload, "limit", None)),
                offset=_optional_int(getattr(payload, "offset", None)) or 0,
            )
        return cls(items=(payload,))


def iter_all[T](
    fetch: Callable[[int, int], object],
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> Iterator[T]:
    """Yield every row, requesting one page at a time.

    ``fetch(offset, limit)`` performs the call with the given offset and limit
    and returns anything :meth:`Page.from_result` accepts. Iteration stops when
    the server reports no more rows, when a page is empty, or when ``max_rows``
    rows have been yielded, whichever comes first.
    """
    _validate(page_size, max_rows)
    offset = 0
    rows = 0
    while rows < max_rows:
        limit = min(page_size, max_rows - rows)
        page: Page[T] = Page.from_result(fetch(offset, limit))
        remaining = max_rows - rows
        yield from page.items[:remaining]
        rows += len(page.items)
        offset = page.next_offset
        if not page.items or not page.has_more:
            return


async def aiter_all[T](
    fetch: Callable[[int, int], Awaitable[object]],
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> AsyncIterator[T]:
    """Async variant of :func:`iter_all` for an awaitable ``fetch``."""
    _validate(page_size, max_rows)
    offset = 0
    rows = 0
    while rows < max_rows:
        limit = min(page_size, max_rows - rows)
        page: Page[T] = Page.from_result(await fetch(offset, limit))
        remaining = max_rows - rows
        for item in page.items[:remaining]:
            yield item
        rows += len(page.items)
        offset = page.next_offset
        if not page.items or not page.has_more:
            return


def _validate(page_size: int, max_rows: int) -> None:
    if page_size < 1:
        raise ValueError("page_size must be >= 1")
    if max_rows < 0:
        raise ValueError("max_rows must be >= 0")


def _payload(result: object) -> Any:
    if isinstance(result, RawResponse):
        if not result.content:
            return None
        try:
            return json.loads(result.content)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ProtocolError(
                "Dossier returned a list response that is not valid JSON.",
                status=result.status_code,
                request_id=result.request_id,
            ) from exc
    data = getattr(result, "data", result)
    return data


_ENVELOPE_KEYS = frozenset({"items", "total", "limit", "offset"})


def _from_mapping(payload: Mapping[str, Any]) -> Page[Any]:
    if not (_ENVELOPE_KEYS & set(payload)):
        # A single JSON object (not an envelope): iterate it as one item.
        return Page(items=(payload,))
    items = payload.get("items")
    if not isinstance(items, (list, tuple)):
        raise ProtocolError("Dossier list envelope has no items array.")
    return Page(
        items=tuple(items),
        total=_optional_int(payload.get("total")),
        limit=_optional_int(payload.get("limit")),
        offset=_optional_int(payload.get("offset")) or 0,
    )


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool) or not isinstance(value, int):
        return None
    return value
