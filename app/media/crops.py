"""Face crops for active-speaker scoring and optional face embeddings.

OpenCV is imported inside the functions, so the API image can import this
module and the real-model paths fail cleanly when the worker extra is absent.
The helpers work in normalised coordinates, matching ``face_track``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from app.core.protocols import FaceTrackData


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the image
        raise RuntimeError(
            "OpenCV is not installed; install the Dossier worker extra "
            "(`uv sync --extra worker`)"
        ) from exc
    return cv2


def _crop(
    image: np.ndarray,
    *,
    cx: float,
    cy: float,
    w: float,
    h: float,
    size: tuple[int, int],
    scale: float,
) -> np.ndarray:
    height, width = image.shape[:2]
    crop_w = max(2, min(width, int(round(w * scale * width))))
    crop_h = max(2, min(height, int(round(h * scale * height))))
    x = max(0, min(int(round(cx * width - crop_w / 2)), width - crop_w))
    y = max(0, min(int(round(cy * height - crop_h / 2)), height - crop_h))
    patch = image[y : y + crop_h, x : x + crop_w]
    cv2 = _cv2()
    return cv2.resize(patch, size, interpolation=cv2.INTER_LINEAR)


def _read_frame(path: Path, timestamp_s: float) -> np.ndarray | None:
    cv2 = _cv2()
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_s) * 1000.0)
        ok, image = capture.read()
        return image if ok and image is not None else None
    finally:
        capture.release()


def crop_at(
    path: Path,
    *,
    timestamp_s: float,
    cx: float,
    cy: float,
    w: float,
    h: float,
    size: tuple[int, int] = (112, 112),
    scale: float = 1.5,
) -> np.ndarray:
    """One square-ish crop around ``(cx, cy)`` at ``timestamp_s``."""

    image = _read_frame(Path(path), timestamp_s)
    if image is None:
        raise RuntimeError(f"could not read a frame at {timestamp_s:.3f}s")
    return _crop(image, cx=cx, cy=cy, w=w, h=h, size=size, scale=scale)


def track_crops(
    path: Path,
    track: FaceTrackData,
    *,
    fps: float = 25.0,
    size: tuple[int, int] = (112, 112),
    max_frames: int = 750,
) -> list[np.ndarray]:
    """25 fps crops over one track's interval for Light-ASD."""

    if fps <= 0:
        raise ValueError("fps must be positive")
    cv2 = _cv2()
    capture = cv2.VideoCapture(str(path))
    crops: list[np.ndarray] = []
    try:
        if not capture.isOpened():
            return crops
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, track.start_s) * 1000.0)
        while len(crops) < max_frames:
            ok, image = capture.read()
            if not ok or image is None:
                break
            position_s = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            if position_s > track.end_s + 1e-6:
                break
            crops.append(
                _crop(
                    image,
                    cx=track.cx,
                    cy=track.cy,
                    w=track.w,
                    h=track.h,
                    size=size,
                    scale=1.5,
                )
            )
    finally:
        capture.release()
    return crops


def make_track_crop_provider(
    path: Path, *, fps: float = 25.0, size: tuple[int, int] = (112, 112)
) -> Callable[[FaceTrackData], list[np.ndarray]]:
    """The ``crop_provider`` Light-ASD expects."""

    def provider(track: FaceTrackData) -> list[np.ndarray]:
        return track_crops(Path(path), track, fps=fps, size=size)

    return provider


__all__ = ["crop_at", "make_track_crop_provider", "track_crops"]
