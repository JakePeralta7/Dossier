"""Frame and tick arithmetic shared by the rough-cut planner and the builder.

FilmCraft keeps time in integer ticks: 254,016,000,000 per second. Every
broadcast frame rate divides that exactly, so a frame is always a whole number
of ticks and every timestamp we write is exact - no float drift between the plan
and what the editor sees.

Ported from Pensieve's ``edit/ticks.py``; the timebase is fixed by FilmCraft and
must not be re-derived here.
"""

from __future__ import annotations

from fractions import Fraction

TICKS_PER_SECOND = 254_016_000_000
TICKS_PER_MS = 254_016_000

# Rates that reach the timeline expressed as NTSC rationals rather than their
# decimal spelling.
_NTSC = {
    Fraction(24000, 1001): 23.976,
    Fraction(30000, 1001): 29.97,
    Fraction(60000, 1001): 59.94,
}


class FrameRateError(ValueError):
    """The rate cannot be expressed exactly in FilmCraft ticks."""


def rate_fraction(fps: float) -> Fraction:
    """Snap a decimal FPS to the rational the editor actually stores."""

    if not fps or fps <= 0:
        raise FrameRateError(f"frame rate must be positive, got {fps!r}")
    for rational, decimal in _NTSC.items():
        if abs(fps - decimal) < 0.01:
            return rational
    return Fraction(fps).limit_denominator(1001)


def ticks_per_frame(fps: float) -> int:
    """Whole ticks in one frame at ``fps``; raises when the rate is not tick-exact."""

    rational = rate_fraction(fps)
    ticks = Fraction(TICKS_PER_SECOND) / rational
    if ticks.denominator != 1:
        raise FrameRateError(
            f"{fps} fps does not divide {TICKS_PER_SECOND} ticks into whole frames"
        )
    return int(ticks)


def seconds_to_ticks(seconds: float) -> int:
    return round(float(seconds) * TICKS_PER_SECOND)


def ticks_to_seconds(ticks: int) -> float:
    return ticks / TICKS_PER_SECOND


def ms_to_ticks(milliseconds: int) -> int:
    return milliseconds * TICKS_PER_MS


def ticks_to_ms(ticks: int) -> int:
    """Milliseconds for captions, rounded to the tick grid the editor stores."""

    return round(ticks / TICKS_PER_MS)


def floor_frame(ticks: int, tpf: int) -> int:
    """Largest frame boundary at or before ``ticks``."""

    return (ticks // tpf) * tpf


def ceil_frame(ticks: int, tpf: int) -> int:
    """Smallest frame boundary at or after ``ticks``."""

    return -((-ticks) // tpf) * tpf


def frame_of(ticks: int, tpf: int) -> int:
    return ticks // tpf


def srt_clock(ticks: int) -> str:
    """``HH:MM:SS,mmm`` for a tick count, using the tick grid rather than float seconds."""

    total_ms = max(0, ticks_to_ms(ticks))
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, milliseconds = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


__all__ = [
    "TICKS_PER_MS",
    "TICKS_PER_SECOND",
    "FrameRateError",
    "ceil_frame",
    "floor_frame",
    "frame_of",
    "ms_to_ticks",
    "rate_fraction",
    "seconds_to_ticks",
    "srt_clock",
    "ticks_per_frame",
    "ticks_to_ms",
    "ticks_to_seconds",
]
