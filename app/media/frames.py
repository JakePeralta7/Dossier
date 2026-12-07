"""Sample video frames for detection.

OpenCV is imported inside the function, never at module scope: the API image
does not install the worker extra and must still be able to import ``app.main``.
The blocking iterator is the primitive; :func:`sample_frames_async` is the
event-loop-safe wrapper used by tasks.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

import anyio

from app.core.protocols import Frame
from app.media.probe import MediaError

DEFAULT_SAMPLE_EVERY_S = 2.0
DEFAULT_MAX_FRAMES = 40
_FALLBACK_FPS = 25.0


def iter_frames(
    path: Path | str,
    *,
    sample_every_s: float = DEFAULT_SAMPLE_EVERY_S,
    max_frames: int = DEFAULT_MAX_FRAMES,
    source_id: UUID | None = None,
) -> Iterator[Frame]:
    """Yield at most ``max_frames`` frames, one every ``sample_every_s``.

    ``Frame.index`` is the ordinal of the sample (0-based), not the absolute
    frame number; ``timestamp_s`` is derived from the absolute frame position.
    The iterator seeks with ``CAP_PROP_POS_FRAMES`` so a long reel does not have
    to be decoded end to end.
    """

    if sample_every_s <= 0:
        raise ValueError("sample_every_s must be positive")
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1")

    media_path = Path(path).expanduser()
    if not media_path.is_file():
        raise MediaError(f"media file is missing: {media_path}")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is not installed; install the Dossier worker extra "
            "(`uv sync --extra worker`)"
        ) from exc

    capture = cv2.VideoCapture(str(media_path))
    try:
        if not capture.isOpened():
            raise MediaError(f"OpenCV could not open {media_path.name}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = _FALLBACK_FPS
        step = max(1, int(round(fps * sample_every_s)))

        position = 0
        for index in range(max_frames):
            if position > 0:
                capture.set(cv2.CAP_PROP_POS_FRAMES, float(position))
            ok, image = capture.read()
            if not ok or image is None:
                break
            yield Frame(
                image=image,
                timestamp_s=round(position / fps, 3),
                source_id=source_id,
                index=index,
            )
            position += step
    finally:
        capture.release()


def sample_frames(
    path: Path | str,
    *,
    sample_every_s: float = DEFAULT_SAMPLE_EVERY_S,
    max_frames: int = DEFAULT_MAX_FRAMES,
    source_id: UUID | None = None,
) -> list[Frame]:
    """Materialise :func:`iter_frames`."""

    return list(
        iter_frames(
            path,
            sample_every_s=sample_every_s,
            max_frames=max_frames,
            source_id=source_id,
        )
    )


async def sample_frames_async(
    path: Path | str,
    *,
    sample_every_s: float = DEFAULT_SAMPLE_EVERY_S,
    max_frames: int = DEFAULT_MAX_FRAMES,
    source_id: UUID | None = None,
) -> list[Frame]:
    """Run the blocking sampler on a worker thread."""

    return await anyio.to_thread.run_sync(
        lambda: sample_frames(
            path,
            sample_every_s=sample_every_s,
            max_frames=max_frames,
            source_id=source_id,
        )
    )


__all__ = [
    "DEFAULT_MAX_FRAMES",
    "DEFAULT_SAMPLE_EVERY_S",
    "iter_frames",
    "sample_frames",
    "sample_frames_async",
]
