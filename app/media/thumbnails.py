"""Frame thumbnails via PyAV (libavformat/libavcodec, in-process).

Thumbnails are produced by the CPU face task, never by the API image (which has
no OpenCV). The requested frame is decoded in-process: seek to the timestamp,
decode forward to the first frame at or after it, crop with numpy, and encode
JPEG with libavcodec's mjpeg encoder. ``av`` is imported lazily inside the
decode/encode helpers, so importing this module stays light. No error raised
here carries a host path or backend detail: callers learn the output file name
and a short reason only.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np


class ThumbnailError(RuntimeError):
    """A thumbnail frame could not be decoded or written."""


class ThumbnailTimeoutError(ThumbnailError):
    """Decoding the thumbnail frame exceeded its deadline."""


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


def _is_url(value: object) -> bool:
    """True for http(s) URL strings (presigned object-store URLs)."""

    return isinstance(value, str) and value.lower().startswith(
        ("http://", "https://")
    )


def _failure_reason(exc: BaseException, source: Path | str) -> str:
    """The exception's short reason, without the host path it may carry."""

    strerror = getattr(exc, "strerror", None)
    if isinstance(strerror, str) and strerror.strip():
        return strerror.strip().split("?", 1)[0].strip() or "invalid media data"
    message = str(exc).strip()
    candidates: set[str] = set()
    if isinstance(source, Path):
        candidates = {str(source), source.as_posix()}
    elif isinstance(source, str) and source:
        # A URL source: strip the full URL (and its query) so a presigned
        # URL's signature is unrecoverable from the reason.
        candidates = {source}
        parts = urlsplit(source)
        if parts.query:
            candidates.add("?" + parts.query)
            candidates.add(parts._replace(query="", fragment="").geturl())
    for candidate in sorted(candidates, key=len, reverse=True):
        message = message.replace(candidate, "")
    message = message.split("?", 1)[0]
    message = re.sub(r"\s+", " ", message).strip(" :'\"")
    return message or "invalid media data"


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise ThumbnailTimeoutError("decoding the frame took too long")


def _is_attached_pic(stream: Any) -> bool:
    disposition = getattr(stream, "disposition", None)
    if isinstance(disposition, Mapping):
        return bool(disposition.get("attached_pic"))
    if type(disposition) is int:
        return bool(disposition & 0x400)
    try:
        return any(
            member == "attached_pic" or getattr(member, "name", None) == "attached_pic"
            for member in disposition or ()
        )
    except Exception:  # noqa: BLE001 - a disposition we cannot read is simply absent
        return False


def _select_video_stream(container: Any) -> Any | None:
    videos = [
        stream
        for stream in container.streams
        if str(getattr(stream, "type", "") or "").lower().rsplit(".", 1)[-1] == "video"
    ]
    for stream in videos:
        if not _is_attached_pic(stream):
            return stream
    return videos[0] if videos else None


def _scan_for_frame(
    container: Any,
    stream: Any,
    timestamp_s: float,
    deadline: float | None,
) -> Any | None:
    """The first decoded frame at or after ``timestamp_s`` in demux order."""

    try:
        packet_iter = iter(container.demux(stream))
    except Exception:
        return None
    while True:
        try:
            packet = next(packet_iter)
        except StopIteration:
            return None
        except Exception:  # noqa: BLE001 - a broken stream simply yields no frame
            return None
        _check_deadline(deadline)
        try:
            decoded = packet.decode()
        except Exception:  # noqa: BLE001 - skip the corrupt packet, keep looking
            continue
        for frame in decoded:
            stamp = getattr(frame, "time", None)
            if stamp is None:
                stamp_time = None
            else:
                try:
                    stamp_time = float(stamp)
                except (TypeError, ValueError):
                    stamp_time = None
            if timestamp_s <= 0 or stamp_time is None or stamp_time >= timestamp_s - 1e-6:
                return frame


def grab_frame(
    source: Path | str,
    timestamp_s: float,
    *,
    timeout_s: float | None = None,
) -> Any:
    """Decode the first video frame at or after ``timestamp_s`` (0 = the first).

    Raises :class:`ThumbnailTimeoutError` past ``timeout_s`` and
    :class:`ThumbnailError` when no frame can be decoded. The returned frame
    owns its buffers, so it stays valid after the container is closed.
    """

    import av

    # URL sources: never chain provider errors - they can echo the full
    # presigned URL, and a traceback would log the bearer credential.
    is_url = isinstance(source, str) and _is_url(source)
    if not is_url:
        source = Path(source)
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    _check_deadline(deadline)
    try:
        if timeout_s is None:
            container = av.open(str(source), metadata_errors="ignore")
        else:
            container = av.open(
                str(source), metadata_errors="ignore", timeout=timeout_s
            )
    except TypeError:
        try:
            container = av.open(str(source))
        except Exception as exc:
            raise ThumbnailError(
                f"could not decode a frame: {_failure_reason(exc, source)}"
            ) from (None if is_url else exc)
    except Exception as exc:
        raise ThumbnailError(
            f"could not decode a frame: {_failure_reason(exc, source)}"
        ) from (None if is_url else exc)
    try:
        stream = _select_video_stream(container)
        if stream is None:
            raise ThumbnailError("could not decode a frame: no video stream")
        timestamp_s = max(0.0, float(timestamp_s))
        if timestamp_s > 0 and getattr(stream, "time_base", None) is not None:
            with suppress(Exception):
                container.seek(
                    int(timestamp_s / float(stream.time_base)),
                    backward=True,
                    stream=stream,
                )
        frame = _scan_for_frame(container, stream, timestamp_s, deadline)
        if frame is None and timestamp_s > 0:
            # The seek landed past the last frame (or nowhere useful): one
            # linear scan from the top either finds the frame or proves the
            # timestamp is beyond the stream.
            with suppress(Exception):
                container.close()
            if timeout_s is None:
                container = av.open(str(source), metadata_errors="ignore")
            else:
                container = av.open(
                    str(source), metadata_errors="ignore", timeout=timeout_s
                )
            stream = _select_video_stream(container)
            if stream is not None:
                frame = _scan_for_frame(container, stream, timestamp_s, deadline)
        if frame is None:
            raise ThumbnailError(
                "could not decode a frame: no frame at the requested timestamp"
            )
        return frame
    except ThumbnailError:
        raise
    except Exception as exc:
        raise ThumbnailError(
            f"could not decode a frame: {_failure_reason(exc, source)}"
        ) from (None if is_url else exc)
    finally:
        with suppress(Exception):
            container.close()


def write_frame_jpeg(frame: Any, target: Path, *, max_width: int | None = None) -> None:
    """Encode one frame as JPEG, downscaling to ``max_width`` when wider.

    The width cap never upscales; the height follows the aspect ratio rounded
    to an even number, as the old scale filter's ``-2`` height did.
    """

    width = int(frame.width)
    height = int(frame.height)
    if width <= 0 or height <= 0:
        raise ThumbnailError("could not encode the frame: no readable dimensions")
    if max_width is not None:
        # Never upscale; the height keeps the aspect and rounds to even, as
        # the old scale filter's ``-2`` height did even at unchanged width.
        out_width = min(max_width, width)
        scaled = height * out_width / width
        out_height = max(2, int((scaled + 1) // 2) * 2)
        image = frame.reformat(
            width=out_width, height=out_height, format="yuvj420p"
        )
    else:
        image = frame.reformat(format="yuvj420p")
    target = Path(target)
    try:
        image.save(str(target), qscale=3)
    except Exception as exc:
        raise ThumbnailError(
            f"could not encode the frame: {_failure_reason(exc, target)}"
        ) from exc
    if not target.is_file() or target.stat().st_size == 0:
        raise ThumbnailError("could not encode the frame: no output was written")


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

    import av

    is_url = isinstance(video, str) and _is_url(video)
    source: Path | str = video if is_url else Path(video)
    target = Path(output)
    if isinstance(source, Path) and not source.is_file():
        raise ThumbnailError(f"source file is missing: {source.name}")
    crop_w, crop_h, x, y = crop_geometry(
        width, height, cx=cx, cy=cy, w=w, h=h
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame = grab_frame(source, timestamp_s)
        array = frame.to_ndarray(format="rgb24")
        cropped = array[y : y + crop_h, x : x + crop_w]
        if cropped.shape[:2] != (crop_h, crop_w):
            raise ThumbnailError(
                "could not decode a frame: the frame does not match the "
                "reported dimensions"
            )
        image = av.VideoFrame.from_ndarray(
            np.ascontiguousarray(cropped), format="rgb24"
        )
        write_frame_jpeg(image, target)
    except ThumbnailError as exc:
        reason = str(exc)
        prefix = "could not decode a frame: "
        if reason.startswith(prefix):
            reason = reason[len(prefix) :]
        raise ThumbnailError(
            f"could not write {target.name}: {reason}"
        ) from (None if is_url else exc)
    except Exception as exc:
        raise ThumbnailError(
            f"could not write {target.name}: {_failure_reason(exc, source)}"
        ) from (None if is_url else exc)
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
    "ThumbnailTimeoutError",
    "crop_geometry",
    "grab_frame",
    "write_frame_jpeg",
    "write_thumbnail",
    "write_thumbnail_async",
]
