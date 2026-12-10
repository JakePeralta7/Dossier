"""On-demand QC stills for a stored revision.

The FilmCraft CLI renders one PNG per requested second through the Task 10
runner (``render --seconds S --out f.png``). The times are deterministic: a
caller may name them explicitly, otherwise one still per cut boundary plus
evenly spaced frames are chosen from the stored sequence. Rendering into a
private directory and publishing only after every still validated keeps a
failed or cancelled render from leaving partial images next to the revision.

This module never opens the revision for writing and never names a host path
in an error: the service owns where the stills are published.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from app.edit.export import SequenceFacts
from app.edit.qc import QcError, StillRunner, render_stills

# One still of a bounded project should take seconds; a hung CLI is killed by
# the runner. A render set is capped so the worst case fits the task timeout.
MAX_STILLS = 8


@dataclass(frozen=True, slots=True)
class RenderedStill:
    """One validated still: where it sits in the program and what it is."""

    seconds: float
    name: str
    width: int
    height: int
    size_bytes: int


@dataclass(frozen=True, slots=True)
class RenderOutcome:
    """Every still of one successful on-demand render."""

    stills: tuple[RenderedStill, ...]


def default_times(
    facts: SequenceFacts, *, max_stills: int = MAX_STILLS
) -> tuple[float, ...]:
    """Cut boundaries plus evenly spaced frames, bounded and deduplicated.

    One still per cut start would explode on a long episode, so the cuts are
    sampled evenly into the room left after three mid-sequence frames. Every
    time is clamped to the sequence and rounded to milliseconds so the command
    line and the still names repeat exactly.
    """

    if max_stills < 1:
        raise ValueError("max_stills must be positive")
    duration = max(0.0, facts.duration_s)
    # Reserve one slot for 0.0 and up to three for evenly spaced frames; the
    # rest goes to (evenly sampled) cut boundaries.
    evenly_count = min(3, max(0, max_stills - 1))
    evenly = [
        duration * (index + 0.5) / max(1, evenly_count)
        for index in range(evenly_count)
    ]
    cuts = [start for start in facts.cut_starts if 0.0 <= start <= duration]
    room = max(0, max_stills - 1 - evenly_count)
    if room:
        step = max(1, math.ceil(len(cuts) / room))
        cuts = cuts[::step][:room]
    else:
        cuts = []
    return _normalized([0.0, *cuts, *evenly], duration=duration, max_stills=max_stills)


def requested_times(
    seconds: Sequence[float],
    facts: SequenceFacts,
    *,
    max_stills: int = MAX_STILLS,
) -> tuple[float, ...]:
    """Validate and normalize caller-chosen render times.

    Every value must be a finite number inside the sequence; the set is
    deduplicated, sorted and capped so one render stays inside its budget.
    """

    if not seconds:
        raise ValueError("at least one render time is required")
    duration = max(0.0, facts.duration_s)
    for value in seconds:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("render times must be numbers")
        if not math.isfinite(value) or value < 0 or value > duration:
            raise ValueError(
                f"render time {value!r} is outside the sequence (0..{duration:g}s)"
            )
    return _normalized(seconds, duration=duration, max_stills=max_stills)


def _normalized(
    values: Sequence[float], *, duration: float, max_stills: int
) -> tuple[float, ...]:
    times = sorted(
        {
            round(min(max(0.0, float(value)), duration), 3)
            for value in values
        }
    )
    if not times:
        return (0.0,)
    if len(times) > max_stills:
        raise ValueError(
            f"{len(times)} stills were requested; at most {max_stills} fit one render"
        )
    return tuple(times)


async def render_frames(
    runner: StillRunner,
    *,
    project: Path,
    times: Sequence[float],
    directory: Path,
    timeout_s: float,
    log_path: Path | None = None,
) -> RenderOutcome:
    """Render and validate every still into ``directory``.

    ``runner`` is the Task 10 runner surface (``run``); the service supplies a
    real :class:`~app.edit.runner.FilmCraftRunner` or a fake. A CLI failure, an
    empty file or a non-PNG raises :class:`~app.edit.qc.QcError`; the caller
    removes the partial directory.
    """

    result = await render_stills(
        runner,
        project=project,
        times=times,
        directory=directory,
        timeout_s=timeout_s,
        log_path=log_path,
    )
    return RenderOutcome(
        stills=tuple(
            RenderedStill(
                seconds=still.seconds,
                name=still.info.name,
                width=still.info.width,
                height=still.info.height,
                size_bytes=still.info.size_bytes,
            )
            for still in result.stills
        )
    )


__all__ = [
    "MAX_STILLS",
    "QcError",
    "RenderOutcome",
    "RenderedStill",
    "default_times",
    "render_frames",
    "requested_times",
]
