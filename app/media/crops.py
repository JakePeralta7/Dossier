"""Face crops for active-speaker scoring and optional face embeddings.

OpenCV is imported inside the functions, so the API image can import this
module and the real-model paths fail cleanly when the worker extra is absent.
The helpers work in normalised coordinates, matching ``face_track``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.core.protocols import FaceTrackData

# ArcFace's canonical 112x112 five-point template (right eye, left eye, nose,
# right mouth corner, left mouth corner). Coordinates are scaled when a caller
# asks for a different output size.
ARCFACE_TEMPLATE = np.array(
    [
        (38.2946, 51.6963),
        (73.5318, 51.5014),
        (56.0252, 71.7366),
        (41.5493, 92.3655),
        (70.7299, 92.2041),
    ],
    dtype=np.float32,
)
FACE_SIZE = (112, 112)


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the image
        raise RuntimeError(
            "OpenCV is not installed; install the Dossier worker extra "
            "(`uv sync --extra worker`)"
        ) from exc
    return cv2


def _landmark_array(
    landmarks: Sequence[tuple[float, float]],
) -> np.ndarray:
    """Validate five finite landmark points as a ``(5, 2)`` float array."""

    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("face alignment needs exactly five finite landmark points")
    return points


def _has_five_finite(
    landmarks: Sequence[tuple[float, float]] | None,
) -> bool:
    if landmarks is None:
        return False
    try:
        points = np.asarray(landmarks, dtype=np.float32)
    except (TypeError, ValueError):
        return False
    return points.shape == (5, 2) and bool(np.isfinite(points).all())


def _face_affine(
    landmarks: Sequence[tuple[float, float]],
    size: tuple[int, int] = FACE_SIZE,
) -> np.ndarray:
    """The 2x3 similarity transform from five landmarks to the ArcFace template.

    ``size`` is ``(width, height)`` like OpenCV; the template is scaled from its
    native 112x112 to that size. LMEDS tolerates one badly placed point.
    """

    cv2 = _cv2()
    src = _landmark_array(landmarks)
    scale = np.array(
        [size[0] / FACE_SIZE[0], size[1] / FACE_SIZE[1]], dtype=np.float32
    )
    dst = ARCFACE_TEMPLATE * scale
    matrix, _inliers = cv2.estimateAffinePartial2D(
        np.float32(src), np.float32(dst), method=cv2.LMEDS
    )
    if matrix is None:
        raise RuntimeError("could not estimate a face alignment transform")
    return np.asarray(matrix, dtype=np.float32)


def align_face(
    image: np.ndarray,
    landmarks: Sequence[tuple[float, float]],
    size: tuple[int, int] = FACE_SIZE,
) -> np.ndarray:
    """Warp a face onto ArcFace's canonical five-point template."""

    cv2 = _cv2()
    matrix = _face_affine(landmarks, size)
    return cv2.warpAffine(
        np.asarray(image),
        matrix,
        (int(size[0]), int(size[1])),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def laplacian_variance(image: np.ndarray) -> float:
    """Variance of the grayscale Laplacian: the usual sharpness/blur score."""

    cv2 = _cv2()
    array = np.asarray(image)
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(array, cv2.CV_64F).var())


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
    size: tuple[int, int] = FACE_SIZE,
    scale: float = 1.5,
    landmarks: Sequence[tuple[float, float]] | None = None,
) -> np.ndarray:
    """One face crop around ``(cx, cy)`` at ``timestamp_s``.

    With exactly five finite ``landmarks`` the full frame is similarity-warped
    onto the ArcFace template (``align_face``), which ignores the box. Without
    usable landmarks it falls back to resizing a ``scale``-expanded box, the
    pre-alignment behaviour for detectors that do not report points.
    """

    image = _read_frame(Path(path), timestamp_s)
    if image is None:
        raise RuntimeError(f"could not read a frame at {timestamp_s:.3f}s")
    if landmarks is not None and _has_five_finite(landmarks):
        return align_face(image, landmarks, size=size)
    return _crop(image, cx=cx, cy=cy, w=w, h=h, size=size, scale=scale)


def track_crops(
    path: Path,
    track: FaceTrackData,
    *,
    fps: float = 25.0,
    size: tuple[int, int] = FACE_SIZE,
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
    path: Path, *, fps: float = 25.0, size: tuple[int, int] = FACE_SIZE
) -> Callable[[FaceTrackData], list[np.ndarray]]:
    """The ``crop_provider`` Light-ASD expects."""

    def provider(track: FaceTrackData) -> list[np.ndarray]:
        return track_crops(Path(path), track, fps=fps, size=size)

    return provider


__all__ = [
    "ARCFACE_TEMPLATE",
    "FACE_SIZE",
    "align_face",
    "crop_at",
    "laplacian_variance",
    "make_track_crop_provider",
    "track_crops",
]
