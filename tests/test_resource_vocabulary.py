"""One resource-kind vocabulary: golden tables and one-definition ratchets.

The show-resource kinds and their per-kind extension allowlists are defined
once in app/core/resource_kinds.py. app.media.resources (upload validation) and
app.edit.resources (finish-pass selection) must expose that same definition
object, and the extension tables that hang off it must stay complete. These
tests are DB-free on purpose: no fixtures, run with --noconftest.
"""

from __future__ import annotations

from pathlib import Path

from app.core import resource_kinds
from app.edit import resources as edit_resources
from app.media import resources as media_resources

APP_DIR = Path(__file__).resolve().parents[1]

GOLDEN_KINDS: tuple[str, ...] = ("font", "end_card", "brand", "sfx")
GOLDEN_EXTENSIONS: dict[str, set[str]] = {
    "font": {".ttf", ".otf", ".ttc"},
    "end_card": {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm"},
    "brand": {".png", ".jpg", ".jpeg", ".webp"},
    "sfx": {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aif", ".aiff", ".opus"},
}


def test_kinds_keep_the_golden_display_order() -> None:
    assert resource_kinds.RESOURCE_KINDS == GOLDEN_KINDS
    assert resource_kinds.SINGLE_KINDS + (resource_kinds.SFX_KIND,) == resource_kinds.RESOURCE_KINDS


def test_every_consumer_shares_the_one_definition() -> None:
    assert media_resources.RESOURCE_KINDS is resource_kinds.RESOURCE_KINDS
    assert media_resources.KIND_EXTENSIONS is resource_kinds.KIND_EXTENSIONS
    assert edit_resources.RESOURCE_KINDS is resource_kinds.RESOURCE_KINDS
    assert edit_resources.SINGLE_KINDS is resource_kinds.SINGLE_KINDS
    assert edit_resources.SFX_KIND == resource_kinds.SFX_KIND


def test_extension_allowlist_is_the_golden_table() -> None:
    actual = {kind: set(exts) for kind, exts in resource_kinds.KIND_EXTENSIONS.items()}
    assert actual == GOLDEN_EXTENSIONS
    assert set(resource_kinds.KIND_EXTENSIONS) == set(resource_kinds.RESOURCE_KINDS)
    for extensions in resource_kinds.KIND_EXTENSIONS.values():
        assert extensions


def test_every_allowed_extension_has_a_mime_and_family() -> None:
    allowed = set().union(*resource_kinds.KIND_EXTENSIONS.values())
    assert allowed == set(media_resources.EXTENSION_MIME)
    assert allowed == set(media_resources.EXTENSION_FAMILY)


def test_no_consumer_redeclares_the_vocabulary() -> None:
    edit_source = (APP_DIR / "app" / "edit" / "resources.py").read_text(encoding="utf-8")
    media_source = (APP_DIR / "app" / "media" / "resources.py").read_text(encoding="utf-8")

    assert "SINGLE_KINDS: tuple[str, ...] =" not in edit_source
    assert "SFX_KIND =" not in edit_source
    assert '("font", "end_card", "brand")' not in edit_source
    assert 'RESOURCE_KINDS: tuple[str, ...] = ("font"' not in media_source
