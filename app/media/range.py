"""HTTP ``Range`` parsing for media playback.

Only single byte ranges are accepted. A malformed or unsatisfiable range raises
:class:`RangeNotSatisfiable`, which the router turns into a 416 with a
``Content-Range: bytes */<size>`` header. Multi-range requests are deliberately
not supported: the browser players Dossier serves send one range at a time.
"""

from __future__ import annotations

from dataclasses import dataclass


class RangeNotSatisfiable(ValueError):
    """The requested byte range cannot be served for this file size."""


@dataclass(frozen=True, slots=True)
class ByteRange:
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1


def parse_range(header: str | None, size: int) -> ByteRange | None:
    """Parse a ``Range`` header into an inclusive byte range.

    Returns ``None`` when there is no range header (the full file is served).
    """

    if header is None or not header.strip():
        return None
    if size <= 0:
        raise RangeNotSatisfiable("empty file")
    if not header.lower().startswith("bytes="):
        raise RangeNotSatisfiable("only byte ranges are supported")

    spec = header[len("bytes=") :].strip()
    if not spec or "," in spec:
        raise RangeNotSatisfiable("exactly one byte range is supported")

    first, separator, last = spec.partition("-")
    if not separator:
        raise RangeNotSatisfiable("malformed byte range")
    first = first.strip()
    last = last.strip()

    if not first:
        suffix = _number(last)
        if suffix <= 0:
            raise RangeNotSatisfiable("malformed suffix range")
        start = max(0, size - suffix)
        end = size - 1
    else:
        start = _number(first)
        end = size - 1 if not last else _number(last)
        if start > end:
            raise RangeNotSatisfiable("range start is after its end")

    if start >= size or start < 0:
        raise RangeNotSatisfiable("range starts past the end of the file")
    return ByteRange(start=start, end=min(end, size - 1))


def _number(value: str) -> int:
    if not value.isdigit():
        raise RangeNotSatisfiable(f"not a byte offset: {value!r}")
    return int(value)


__all__ = ["ByteRange", "RangeNotSatisfiable", "parse_range"]
