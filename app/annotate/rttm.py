"""RTTM speaker-turn writer and parser.

RTTM is the interchange format for the label export. The writer emits the
standard ten-column ``SPEAKER`` record with NIST's three decimal places, and
the parser accepts both the ten-field record and the nine-field form where the
trailing confidence field is omitted, so an exported file can be read back
without loss.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

NA = "<NA>"
_DECIMALS = 3
_MIN_FIELDS = 9
_MAX_FIELDS = 10


@dataclass(frozen=True, slots=True)
class RttmTurn:
    """One speaker interval; ``person_id`` is the confirmed roster id."""

    file_id: str
    start_s: float
    duration_s: float
    person_id: str


class RttmParseError(ValueError):
    """A line is not a valid ``SPEAKER`` record."""


def format_rttm(turns: Iterable[RttmTurn]) -> str:
    """Render records as RTTM text with a trailing newline when non-empty."""

    lines = [
        (
            f"SPEAKER {turn.file_id} 1 "
            f"{turn.start_s:.{_DECIMALS}f} {turn.duration_s:.{_DECIMALS}f} "
            f"{NA} {NA} {turn.person_id} {NA} {NA}"
        )
        for turn in turns
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def parse_rttm(text: str) -> list[RttmTurn]:
    """Parse ``SPEAKER`` records, ignoring blank lines and ``#`` comments."""

    turns: list[RttmTurn] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if not _MIN_FIELDS <= len(fields) <= _MAX_FIELDS or fields[0] != "SPEAKER":
            raise RttmParseError(
                f"line {lineno}: expected a {_MIN_FIELDS}- or {_MAX_FIELDS}-field "
                "SPEAKER record"
            )
        try:
            start_s = float(fields[3])
            duration_s = float(fields[4])
        except ValueError as exc:
            raise RttmParseError(
                f"line {lineno}: start and duration must be numeric"
            ) from exc
        if start_s < 0.0 or duration_s < 0.0:
            raise RttmParseError(
                f"line {lineno}: start and duration must not be negative"
            )
        turns.append(
            RttmTurn(
                file_id=fields[1],
                start_s=start_s,
                duration_s=duration_s,
                person_id=fields[7],
            )
        )
    return turns


__all__ = ["RttmParseError", "RttmTurn", "format_rttm", "parse_rttm"]
