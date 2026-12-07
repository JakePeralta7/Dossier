"""Face thumbnails via ffmpeg.

Thumbnails are produced by the CPU face task, never by the API image (which has
no OpenCV). ``ffmpeg`` is already a runtime dependency for audio, so a single
``crop`` filter keeps the detector path free of another image library. Boxes are
normalised to ``0..1`` and multiplied by the source dimensions here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


class ThumbnailError(RuntimeError):
    """ffmpeg could not write the crop (missing tool, bad seek, no frame)."""


def crop_geometry(
    width: int,
    height: int,
    *,
    cx: float,
    cy: float,
    w: float,
    h: float,
    scale: float = 1.5,
) -> tuple[int, int, int, int]:
    """Pixel ``(crop_w, crop_h, x, y)`` for a normalised box at ``1.5x``."""

    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    crop_w = max(2, min(width, int(round(w * scale * width))))
    crop_h = max(2, min(height, int(round(h * scale * height))))
    x = int(round(cx * width - crop_w / 2))
    y = int(round(cy * height - crop_h / 2))
    x = max(0, min(x, width - crop_w))
    y = max(0, min(y, height - crop_h))
    return crop_w, crop_h, x, y


def write_thumbnail(
    video: Path | str,
    output: Path | str,
    *,
    timestamp_s: float,
    width: int,
    height: int,
    cx: float,
    cy: float,
    w: float,
    h: float,
) -> Path:
    """Write one JPEG crop; blocking, so use :func:`write_thumbnail_async`."""

    source = Path(video)
    target = Path(output)
    if not source.is_file():
        raise ThumbnailError(f"source file is missing: {source}")
    crop_w, crop_h, x, y = crop_geometry(
        width, height, cx=cx, cy=cy, w=w, h=h
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, timestamp_s):.3f}",
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-vf",
        f"crop={crop_w}:{crop_h}:{x}:{y}",
        "-q:v",
        "3",
        str(target),
    ]
    try:
        completed = subprocess.run(argv, capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise ThumbnailError("ffmpeg was not found on PATH") from exc
    except OSError as exc:
        raise ThumbnailError(f"could not run ffmpeg: {exc}") from exc

    if completed.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        detail = (completed.stderr or b"").decode("utf-8", "replace").strip()
        reason = detail.splitlines()[-1] if detail else "ffmpeg produced no frame"
        raise ThumbnailError(f"could not write {target.name}: {reason}")
    return target


async def write_thumbnail_async(
    video: Path | str,
    output: Path | str,
    *,
    timestamp_s: float,
    width: int,
    height: int,
    cx: float,
    cy: float,
    w: float,
    h: float,
) -> Path:
    from functools import partial

    import anyio

    return await anyio.to_thread.run_sync(
        partial(
            write_thumbnail,
            video,
            output,
            timestamp_s=timestamp_s,
            width=width,
            height=height,
            cx=cx,
            cy=cy,
            w=w,
            h=h,
        )
    )


__all__ = [
    "ThumbnailError",
    "crop_geometry",
    "write_thumbnail",
    "write_thumbnail_async",
]
