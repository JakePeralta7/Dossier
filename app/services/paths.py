"""Safe episode-relative paths shared by analysis services and playback.

``source.path`` is stored relative to ``settings.datasets_dir``. The episode
root is the nearest ancestor that contains an ``episode.toml`` manifest; every
analysis artifact (``analysis/``, thumbnails) lives below it. Nothing here
touches the database or the API, so both a service and a router helper can use
it without breaking the layer contract.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from app.core.exceptions import InvalidMediaError, InvalidOperationError
from app.media.bundle import SPEC_NAME
from app.media.storage import resolve_under
from app.models.source import Source


def find_episode_root(
    datasets_dir: Path, sources: Sequence[Source]
) -> Path | None:
    """Return the first source's nearest ancestor with an ``episode.toml``."""

    base = datasets_dir.resolve()
    for source in sources:
        try:
            path = resolve_under(base, source.path)
        except ValueError:
            continue
        for parent in (path.parent, *path.parents):
            if not parent.is_relative_to(base):
                break
            if (parent / SPEC_NAME).is_file():
                return parent
    return None


def require_episode_root(
    datasets_dir: Path, sources: Sequence[Source]
) -> Path:
    """Like :func:`find_episode_root` but raises a domain error when absent."""

    root = find_episode_root(datasets_dir, sources)
    if root is None:
        raise InvalidOperationError(
            "the episode has no stored bundle root; re-ingest it with a manifest"
        )
    return root


def source_file(datasets_dir: Path, source: Source) -> Path:
    """Resolve one stored source inside the dataset, rejecting traversal."""

    try:
        path = resolve_under(datasets_dir, source.path)
    except ValueError as exc:
        raise InvalidOperationError(
            f"source path is outside the dataset: {source.path}"
        ) from exc
    if not path.is_file():
        raise InvalidMediaError(f"source file is missing: {source.path}")
    return path


def analysis_dir(root: Path) -> Path:
    """``<episode>/analysis``; creation is the caller's (threaded) job."""

    return root / "analysis"


def analysis_file(root: Path, *parts: str) -> Path:
    """A file below ``<episode>/analysis``; ``parts`` must stay relative."""

    return analysis_dir(root).joinpath(*parts)


def labels_dir(root: Path) -> Path:
    """``<episode>/labels``: the exportable, human-confirmed ground truth."""

    return root / "labels"


def thumbnail_file(root: Path, track_id: object) -> Path:
    return analysis_file(root, "thumbs", f"{track_id}.jpg")


__all__ = [
    "analysis_dir",
    "analysis_file",
    "find_episode_root",
    "labels_dir",
    "require_episode_root",
    "source_file",
    "thumbnail_file",
]
