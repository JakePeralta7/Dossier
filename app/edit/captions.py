"""Caption import and styling for the finish pass.

Captions are added only when the transcribe task already wrote
``<episode>/analysis/captions.srt``; this module never runs ASR. The style uses
the show's active font family when one exists and FilmCraft's bundled fallback
family otherwise, plus the configured size, margin and colour.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.edit.commands import Command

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
]
