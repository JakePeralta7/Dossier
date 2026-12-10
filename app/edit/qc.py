"""The QC still gate: render deterministic program frames, require real PNGs.

Before a revision is published the build renders one still at 0, the middle of
the program, the last cut and (when there is one) the end-card start, through
the same FilmCraft runner. Every still must be a non-empty, readable PNG with
positive dimensions; one bad still aborts publication.

The still directory is chosen by the caller: the build renders into a private
temporary folder and only moves it next to the stored revision after the store
succeeds. Error messages name the still file, never its host path.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import anyio

from app.edit.runner import FilmCraftResult

# One frame of a bounded project should take seconds; a hung CLI is killed by
# the runner. Four stills plus three build passes stay inside the task budget.
QC_TIMEOUT_S = 60.0

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_HEADER_BYTES = 24  # signature + IHDR length/type + width/height


class QcError(Exception):
    """A QC still could not be rendered or is not a readable image."""


class StillRunner(Protocol):
    """The runner surface QC needs; :class:`FilmCraftRunner` satisfies it."""

    async def run(
        self,
        args: Sequence[str],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> FilmCraftResult: ...


@dataclass(frozen=True, slots=True)
class StillInfo:
    """What the PNG header proves about one rendered still."""

    name: str
    width: int
    height: int
    size_bytes: int


@dataclass(frozen=True, slots=True)
class QcStill:
    """One rendered frame and where it sits in the program."""

    seconds: float
    info: StillInfo


@dataclass(frozen=True, slots=True)
class QcResult:
    """Every still of one successful gate."""

    stills: tuple[QcStill, ...]


def qc_times(
    *,
    program_duration_s: float,
    last_cut_start_s: float,
    end_card_start_s: float | None = None,
) -> tuple[float, ...]:
    """The deterministic still times: 0, middle, last cut, end-card start.

    Times are clamped to the program and rounded to milliseconds, so the
    command line and the still names are identical on every run; duplicates
    (a one-cut program) are rendered once.
    """

    candidates = [0.0, program_duration_s / 2.0, last_cut_start_s]
    if end_card_start_s is not None:
        candidates.append(end_card_start_s)
    return tuple(sorted({round(max(0.0, value), 3) for value in candidates}))


async def render_stills(
    runner: StillRunner,
    *,
    project: Path,
    times: Sequence[float],
    directory: Path,
    timeout_s: float = QC_TIMEOUT_S,
    log_path: Path | None = None,
) -> QcResult:
    """Render and validate one still per time; the first failure raises.

    ``directory`` is created (the caller clears a stale one first). A missing
    output, an empty file or a file without a PNG header is a :class:`QcError`.
    """

    await anyio.to_thread.run_sync(lambda: directory.mkdir(parents=True, exist_ok=True))
    stills: list[QcStill] = []
    for index, seconds in enumerate(times):
        name = f"qc-{index:02d}-{seconds:09.3f}.png"
        target = directory / name
        result = await runner.run(
            [
                "--project",
                str(project),
                "render",
                "--seconds",
                f"{seconds:.3f}",
                "--out",
                str(target),
            ],
            timeout_s=timeout_s,
            log_path=log_path,
        )
        if result.exit_code != 0:
            raise QcError(f"the QC render at {seconds:.3f}s failed")
        info = await anyio.to_thread.run_sync(read_still, target)
        stills.append(QcStill(seconds=seconds, info=info))
    return QcResult(stills=tuple(stills))


def read_still(path: Path) -> StillInfo:
    """Validate one rendered PNG by its header and return its dimensions."""

    try:
        size = path.stat().st_size
    except OSError as exc:
        raise QcError(f"the QC still {path.name} is missing") from exc
    if size <= 0:
        raise QcError(f"the QC still {path.name} is empty")
    try:
        with path.open("rb") as handle:
            header = handle.read(_HEADER_BYTES)
    except OSError as exc:
        raise QcError(f"the QC still {path.name} cannot be read") from exc
    if (
        len(header) < _HEADER_BYTES
        or header[:8] != PNG_SIGNATURE
        or header[12:16] != b"IHDR"
    ):
        raise QcError(f"the QC still {path.name} is not a readable PNG")
    width = int.from_bytes(header[16:20])
    height = int.from_bytes(header[20:24])
    if width <= 0 or height <= 0:
        raise QcError(f"the QC still {path.name} has no frame dimensions")
    return StillInfo(name=path.name, width=width, height=height, size_bytes=size)


__all__ = [
    "QC_TIMEOUT_S",
    "PNG_SIGNATURE",
    "QcError",
    "QcResult",
    "QcStill",
    "StillInfo",
    "StillRunner",
    "qc_times",
    "read_still",
    "render_stills",
]
