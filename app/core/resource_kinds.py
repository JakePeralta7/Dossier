"""The show-resource kind vocabulary and per-kind extension allowlist.

One definition shared by the storage/validation layer (app.media.resources),
the finish-pass selector (app.edit.resources) and the web display table
(pinned by kinds.contract.test.ts). Adding a kind or extension happens here.
"""

from __future__ import annotations

RESOURCE_KINDS: tuple[str, ...] = ("font", "end_card", "brand", "sfx")
# The finish passes consume one row per single-use kind; sfx is repeatable.
SINGLE_KINDS: tuple[str, ...] = ("font", "end_card", "brand")
SFX_KIND = "sfx"

# Per-kind extension allowlists. SVG is deliberately absent everywhere.
KIND_EXTENSIONS: dict[str, frozenset[str]] = {
    "font": frozenset({".ttf", ".otf", ".ttc"}),
    "end_card": frozenset({".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm"}),
    "brand": frozenset({".png", ".jpg", ".jpeg", ".webp"}),
    "sfx": frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aif", ".aiff", ".opus"}),
}

__all__ = ["KIND_EXTENSIONS", "RESOURCE_KINDS", "SFX_KIND", "SINGLE_KINDS"]
