"""Caption import and styling for the finish pass.

Captions are added only when the transcribe task already wrote
``<episode>/analysis/captions.srt``; this module never runs ASR. That file is
in absolute program time, so the build remaps its cues onto the plan's
gap-compressed output timeline (:func:`remap_cues`) before importing them. The
style uses the show's active font family when one exists and FilmCraft's
bundled fallback family otherwise, plus the configured size, margin and colour.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from app.annotate.srt import Cue, format_srt, parse_srt
from app.edit.commands import Command
from app.edit.plan import Cut
from app.edit.ticks import ticks_to_seconds

# A family FilmCraft and the edit image both ship (fonts-noto-core). Used when
# the show has no font resource, or its font carries no readable family name.
BUNDLED_FONT_FALLBACK = "Noto Sans"

DEFAULT_SIZE = 42.0
# FilmCraft takes the margin as a fraction of the frame height (0..0.45).
DEFAULT_MARGIN = 0.06
DEFAULT_COLOR = "#ffffff"


@dataclass(frozen=True, slots=True)
class CaptionStyle:
    """The caption track style one build applies."""

    font: str = BUNDLED_FONT_FALLBACK
    size: float = DEFAULT_SIZE
    margin: float = DEFAULT_MARGIN
    color: str = DEFAULT_COLOR


def captions_source(root: Path) -> Path | None:
    """``<episode>/analysis/captions.srt`` when it exists, else None."""

    path = root / "analysis" / "captions.srt"
    return path if path.is_file() else None


def remap_cues(cues: Iterable[Cue], cuts: Iterable[Cut]) -> list[Cue]:
    """Move cues from source time onto the gap-compressed output timeline.

    Each cue is intersected with every cut's source interval
    ``[cut.start_s, cut.end_s]``; a piece inside a cut is emitted at
    ``cut.start_seconds + (piece_start - cut.start_s)`` with its end clamped
    to the cut's output end. Cue parts in removed gaps produce nothing, and a
    cue spanning a cut boundary is split into one piece per cut it touches.
    Pieces land on the millisecond grid SRT uses, so a sub-millisecond sliver
    at a boundary drops instead of becoming a zero-length cue. A plan that is
    one contiguous cut from zero leaves every cue unchanged. The pieces are
    returned in chronological ``(start_s, end_s)`` order: cuts whose source
    intervals overlap (crosstalk turns on different angles are not merged)
    can otherwise emit a later piece before an earlier one.
    """

    cut_list = list(cuts)
    remapped: list[Cue] = []
    for cue in cues:
        if cue.end_s <= cue.start_s:
            continue
        for cut in cut_list:
            start = max(cue.start_s, cut.start_s)
            end = min(cue.end_s, cut.end_s)
            if end <= start:
                continue
            out_start = _on_ms_grid(cut.start_seconds + (start - cut.start_s))
            out_end = _on_ms_grid(
                min(
                    cut.start_seconds + (end - cut.start_s),
                    ticks_to_seconds(cut.end),
                )
            )
            if out_end <= out_start:
                continue
            remapped.append(Cue(start_s=out_start, end_s=out_end, text=cue.text))
    return sorted(remapped, key=lambda cue: (cue.start_s, cue.end_s))


def remap_srt(text: str, cuts: Iterable[Cut]) -> str:
    """Remap one SRT document through ``cuts``; no overlapping cue gives ``\"\"``."""

    return format_srt(remap_cues(parse_srt(text), cuts))


def _on_ms_grid(seconds: float) -> float:
    """Round to whole milliseconds, the grid SRT timestamps live on."""

    return max(0, round(seconds * 1000)) / 1000


def caption_commands(*, srt_path: Path, style: CaptionStyle) -> list[Command]:
    """Import the SRT onto a caption track and style it.

    ``captions.import`` creates the first caption track (C1) in the same run,
    so ``captions.setStyle`` can address it by name on the next line.
    """

    return [
        Command(
            id="captions.import",
            params={"path": str(srt_path)},
        ),
        Command(
            id="captions.setStyle",
            params={
                "track": "C1",
                "font": style.font,
                "size": style.size,
                "margin": style.margin,
                "color": style.color,
            },
        ),
    ]


__all__ = [
    "BUNDLED_FONT_FALLBACK",
    "CaptionStyle",
    "caption_commands",
    "captions_source",
    "remap_cues",
    "remap_srt",
]
