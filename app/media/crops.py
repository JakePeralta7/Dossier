"""Face crops for active-speaker scoring and optional face embeddings.

OpenCV is imported inside the functions, so the API image can import this
module and the real-model paths fail cleanly when the worker extra is absent.
The helpers work in normalised coordinates, matching ``face_track``.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.core.protocols import FaceTrackData
from app.media.probe import MediaError, probe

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
# How far a target timestamp may sit from a stored detection before the
# track's median box wins instead. Callers that know the face sampling
# interval (the ASD service passes the episode's effective interval) pass
# it explicitly; this is the fallback when they do not. Tracked crops are
# always capped at this value regardless of the sampling interval, so a
# long episode's widened interval cannot license stale detections.
DEFAULT_MAX_DETECTION_GAP_S = 2.0
# Hard cap on detection staleness for tracked crops (see above).
MAX_TRACKED_DETECTION_GAP_S = 2.0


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


# PyAV spike (task 6, 2026-12-12): sequential PyAV decode measured faster
# than VideoCapture here (0.72x on a 10 s 30 fps track, bit-identical BGR)
# and single seeks at parity, but its exact-pts labelling differs from the
# POS_MSEC-derived ``frame_start`` in :func:`track_crops` by one frame
# duration at grid boundaries, and frames.py sampling failed the 2x gate,
# so crops stay on VideoCapture (see the spike note in app/media/frames.py).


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


def _target_count(start_s: float, end_s: float, *, fps: float) -> int:
    """Number of fps-grid targets in [start_s, end_s) (see _target_times)."""

    start = max(0.0, float(start_s))
    end = max(start, float(end_s))
    if end <= start:
        return 1
    return max(1, math.ceil((end - start) * fps - 1e-9))


def _target_times(
    start_s: float, end_s: float, *, fps: float, max_frames: int
) -> list[float]:
    """Target timestamps on the ``fps`` grid inside ``[start_s, end_s)``.

    Frame ``i`` sits at ``start_s + i / fps``. A target at or past the track end
    is not emitted, so the last frame's audio window stays inside the track; a
    zero-length track still yields its one frame at ``start_s``. ``max_frames``
    caps the result.
    """

    start = max(0.0, float(start_s))
    count = _target_count(start_s, end_s, fps=fps)
    return [start + index / fps for index in range(min(count, max_frames))]


def _source_fps(path: Path) -> float | None:
    """The first video stream's frame rate, or ``None`` when it cannot be read."""

    try:
        info = probe(path)
    except MediaError:
        return None
    if info.video is None or info.video.fps <= 0:
        return None
    return info.video.fps


@dataclass(frozen=True, slots=True)
class _TrackedDetection:
    """One stored per-track detection in normalised coordinates."""

    ts: float
    cx: float
    cy: float
    w: float
    h: float
    landmarks: tuple[tuple[float, float], ...] | None = None


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _normalised_landmarks(
    raw: object,
) -> tuple[tuple[float, float], ...] | None:
    """Five finite normalised landmark points, or ``None`` when unusable."""

    if raw is None or isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return None
    points = list(raw)
    if len(points) != 5:
        return None
    landmarks: list[tuple[float, float]] = []
    for point in points:
        if isinstance(point, (str, bytes)) or not isinstance(point, Sequence):
            return None
        if len(point) != 2:
            return None
        x = _finite_float(point[0])
        y = _finite_float(point[1])
        if x is None or y is None:
            return None
        landmarks.append((x, y))
    return tuple(landmarks)


def _tracked_detections(
    detections: Sequence[Mapping[str, object]] | None,
) -> list[_TrackedDetection]:
    """Validate stored detections and return them in timestamp order.

    ``face_track.detections`` rows are trusted JSON written by the face
    pipeline, but a malformed entry (missing or non-finite box fields, a
    non-positive size) is skipped rather than failing crops: the median
    box remains usable. Unusable landmarks degrade a detection to its
    box instead of discarding the box.
    """

    if not detections:
        return []
    tracked: list[_TrackedDetection] = []
    for entry in detections:
        if not isinstance(entry, Mapping):
            continue
        ts = _finite_float(entry.get("ts"))
        cx = _finite_float(entry.get("cx"))
        cy = _finite_float(entry.get("cy"))
        w = _finite_float(entry.get("w"))
        h = _finite_float(entry.get("h"))
        if ts is None or cx is None or cy is None or w is None or h is None:
            continue
        if w <= 0 or h <= 0:
            continue
        tracked.append(
            _TrackedDetection(
                ts=ts,
                cx=cx,
                cy=cy,
                w=w,
                h=h,
                landmarks=_normalised_landmarks(entry.get("landmarks")),
            )
        )
    tracked.sort(key=lambda detection: detection.ts)
    return tracked


def _nearest_tracked_detection(
    tracked: Sequence[_TrackedDetection],
    timestamp_s: float,
    *,
    max_gap_s: float,
) -> _TrackedDetection | None:
    """The detection nearest ``timestamp_s`` within ``max_gap_s`` (inclusive).

    Equidistant neighbours prefer the earlier detection. ``tracked`` must
    be timestamp-sorted (see :func:`_tracked_detections`).
    """

    if max_gap_s < 0 or not math.isfinite(max_gap_s):
        raise ValueError("max_gap_s must be finite and non-negative")
    if not tracked:
        return None
    index = bisect_left(tracked, timestamp_s, key=lambda detection: detection.ts)
    before = tracked[index - 1] if index > 0 else None
    after = tracked[index] if index < len(tracked) else None
    nearest: _TrackedDetection | None
    if before is not None and after is not None:
        nearest = (
            before
            if timestamp_s - before.ts <= after.ts - timestamp_s
            else after
        )
    else:
        nearest = before if before is not None else after
    if nearest is None or abs(nearest.ts - timestamp_s) > max_gap_s + 1e-9:
        return None
    return nearest


def _tracked_crop_geometry(
    tracked: Sequence[_TrackedDetection],
    timestamp_s: float,
    *,
    fallback: tuple[float, float, float, float],
    max_gap_s: float,
) -> tuple[float, float, float, float, tuple[tuple[float, float], ...] | None]:
    """Box/geometric choice for one target timestamp.

    Returns the nearest detection's ``(cx, cy, w, h)`` and its normalised
    landmarks within ``max_gap_s`` of ``timestamp_s``, else the track's
    median ``fallback`` box with no landmarks -- exactly the pre-tracking
    behaviour.
    """

    detection = _nearest_tracked_detection(
        tracked, timestamp_s, max_gap_s=max_gap_s
    )
    if detection is None:
        return (*fallback, None)
    return (
        detection.cx,
        detection.cy,
        detection.w,
        detection.h,
        detection.landmarks,
    )


# Crops per streamed chunk: 750 frames = 30 s of 25 fps video, one
# Light-ASD scoring window. Chunked iteration bounds the crops held in
# memory at any moment regardless of track length.
TRACK_CROP_CHUNK_FRAMES = 750


def _iter_track_crop_chunks(
    path: Path,
    track: FaceTrackData,
    *,
    fps: float = 25.0,
    size: tuple[int, int] = FACE_SIZE,
    chunk_frames: int = TRACK_CROP_CHUNK_FRAMES,
    source_fps: float | None = None,
    detections: Sequence[Mapping[str, object]] | None = None,
    max_detection_gap_s: float | None = None,
    tracked_crops: bool = False,
    asd_tracked_crops: bool | None = None,
) -> Iterator[tuple[float, list[np.ndarray]]]:
    """Yield (chunk_start_s, crops) chunks on the fps grid over one track.

    Single sequential decode from track.start_s: each decoded frame is
    mapped to the fps grid exactly as track_crops documents, and crops
    are yielded in groups of at most chunk_frames so callers can score
    and discard chunk by chunk instead of holding a whole track. The
    chunk start is the timestamp of its first crop (track.start_s plus
    the frame index over fps), so chunk starts plus the 25 fps grid
    reproduce every crop timestamp. Tracked-crop behaviour (opt-in,
    gap-capped detections, median-box fallback) matches track_crops.
    """

    if fps <= 0:
        raise ValueError("fps must be positive")
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be at least 1")
    enabled = bool(tracked_crops if asd_tracked_crops is None else asd_tracked_crops)
    max_gap_s = (
        DEFAULT_MAX_DETECTION_GAP_S
        if max_detection_gap_s is None
        else float(max_detection_gap_s)
    )
    if not math.isfinite(max_gap_s) or max_gap_s < 0:
        raise ValueError("max_detection_gap_s must be finite and non-negative")
    if enabled:
        max_gap_s = min(max_gap_s, MAX_TRACKED_DETECTION_GAP_S)
        tracked = _tracked_detections(
            detections
            if detections is not None
            else getattr(track, "detections", None)
        )
    else:
        tracked = []
    fallback = (track.cx, track.cy, track.w, track.h)
    targets = _target_times(
        track.start_s,
        track.end_s,
        fps=fps,
        max_frames=_target_count(track.start_s, track.end_s, fps=fps),
    )
    if not targets:
        return
    cv2 = _cv2()
    capture = cv2.VideoCapture(str(path))
    buffer: list[np.ndarray] = []
    buffer_start = targets[0]
    try:
        if not capture.isOpened():
            return
        rate = float(source_fps) if source_fps and source_fps > 0 else 0.0
        if rate <= 0:
            rate = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(rate) or rate <= 0:
            return
        frame_duration = 1.0 / rate
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, track.start_s) * 1000.0)
        next_target = 0
        while next_target < len(targets):
            ok, image = capture.read()
            if not ok or image is None:
                break
            position_s = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            frame_start = (
                position_s - frame_duration if position_s > 0.0 else targets[0]
            )
            if frame_start > track.end_s + 1e-6:
                break
            frame_end = frame_start + frame_duration
            while (
                next_target < len(targets)
                and targets[next_target] < frame_end - 1e-9
            ):
                cx, cy, w, h, landmarks = _tracked_crop_geometry(
                    tracked,
                    targets[next_target],
                    fallback=fallback,
                    max_gap_s=max_gap_s,
                )
                crop: np.ndarray | None = None
                if landmarks is not None:
                    height, width = image.shape[:2]
                    try:
                        crop = align_face(
                            image,
                            [(x * width, y * height) for x, y in landmarks],
                            size=size,
                        )
                    except (RuntimeError, ValueError):
                        crop = None
                if crop is None:
                    crop = _crop(
                        image,
                        cx=cx,
                        cy=cy,
                        w=w,
                        h=h,
                        size=size,
                        scale=1.5,
                    )
                if not buffer:
                    buffer_start = targets[next_target]
                buffer.append(crop)
                next_target += 1
                if len(buffer) >= chunk_frames:
                    yield buffer_start, buffer
                    buffer = []
    finally:
        capture.release()
    if buffer:
        yield buffer_start, buffer


def track_crops(
    path: Path,
    track: FaceTrackData,
    *,
    fps: float = 25.0,
    size: tuple[int, int] = FACE_SIZE,
    max_frames: int | None = None,
    source_fps: float | None = None,
    detections: Sequence[Mapping[str, object]] | None = None,
    max_detection_gap_s: float | None = None,
    tracked_crops: bool = False,
    asd_tracked_crops: bool | None = None,
) -> list[np.ndarray]:
    """Crops on the fps grid over one track interval for Light-ASD.

    Uncapped by default: every grid target inside the track is returned,
    however long the track. Pass max_frames to stop after that many
    crops (the historical first-750 behaviour is max_frames=750). For
    long tracks prefer _iter_track_crop_chunks (or the chunk provider),
    which streams the same crops in bounded chunks; see there for the
    tracked-crop rules this collector inherits unchanged.
    """

    if max_frames is not None and max_frames <= 0:
        return []
    collected: list[np.ndarray] = []
    chunks = _iter_track_crop_chunks(
        path,
        track,
        fps=fps,
        size=size,
        source_fps=source_fps,
        detections=detections,
        max_detection_gap_s=max_detection_gap_s,
        tracked_crops=tracked_crops,
        asd_tracked_crops=asd_tracked_crops,
    )
    for _chunk_start, chunk in chunks:
        collected.extend(chunk)
        if max_frames is not None and len(collected) >= max_frames:
            return collected[:max_frames]
    return collected


def make_track_crop_provider(
    path: Path,
    *,
    fps: float = 25.0,
    size: tuple[int, int] = FACE_SIZE,
    source_fps: float | None = None,
    sampling_interval_s: float | None = None,
    tracked_crops: bool = False,
    asd_tracked_crops: bool | None = None,
) -> Callable[[FaceTrackData], list[np.ndarray]]:
    """The ``crop_provider`` Light-ASD expects.

    One provider exists per angle, so the source frame rate is read once and
    reused for every track of that angle. ``sampling_interval_s`` is the
    face sampling interval the caller knows (the episode's effective
    interval); a target uses a stored detection only within one interval
    of it, capped at ``MAX_TRACKED_DETECTION_GAP_S`` (2.0 s) regardless of
    how wide the interval is. Without it, :func:`track_crops` falls back
    to the 2.0 s default. Per-track detections ride on each
    ``FaceTrackData`` (see :func:`track_crops`).

    Tracked crops are opt-in via ``tracked_crops`` (alias
    ``asd_tracked_crops``, matching the ``DOSSIER_ASD_TRACKED_CROPS``
    setting) and default off: with them off every crop is the historical
    median-box 1.5x crop regardless of stored detections.
    """

    enabled = bool(tracked_crops if asd_tracked_crops is None else asd_tracked_crops)
    # Cap staleness at 2.0 s here as well as in track_crops, so the
    # effective interval handed down can never license a stale detection.
    effective_gap_s = (
        None
        if sampling_interval_s is None
        else min(float(sampling_interval_s), MAX_TRACKED_DETECTION_GAP_S)
        if enabled
        else float(sampling_interval_s)
    )
    resolved = source_fps
    probed = source_fps is not None

    def provider(track: FaceTrackData) -> list[np.ndarray]:
        nonlocal resolved, probed
        if not probed:
            resolved = _source_fps(Path(path))
            probed = True
        return track_crops(
            Path(path),
            track,
            fps=fps,
            size=size,
            source_fps=resolved,
            max_detection_gap_s=effective_gap_s,
            tracked_crops=enabled,
        )

    return provider


def make_track_chunk_provider(
    path: Path,
    *,
    fps: float = 25.0,
    size: tuple[int, int] = FACE_SIZE,
    chunk_frames: int = TRACK_CROP_CHUNK_FRAMES,
    source_fps: float | None = None,
    sampling_interval_s: float | None = None,
    tracked_crops: bool = False,
    asd_tracked_crops: bool | None = None,
) -> Callable[[FaceTrackData], Iterator[tuple[float, list[np.ndarray]]]]:
    """Chunk-streaming sibling of make_track_crop_provider.

    One provider per angle (the source frame rate is probed once and
    reused). provider(track) yields (chunk_start_s, crops) chunks of at
    most chunk_frames crops from a single sequential decode, so the ASD
    service can score a whole track while holding one chunk at a time.
    Tracked-crop staleness is capped exactly as in
    make_track_crop_provider.
    """

    enabled = bool(tracked_crops if asd_tracked_crops is None else asd_tracked_crops)
    effective_gap_s = (
        None
        if sampling_interval_s is None
        else min(float(sampling_interval_s), MAX_TRACKED_DETECTION_GAP_S)
        if enabled
        else float(sampling_interval_s)
    )
    resolved = source_fps
    probed = source_fps is not None

    def provider(track: FaceTrackData) -> Iterator[tuple[float, list[np.ndarray]]]:
        nonlocal resolved, probed
        if not probed:
            resolved = _source_fps(Path(path))
            probed = True
        return _iter_track_crop_chunks(
            Path(path),
            track,
            fps=fps,
            size=size,
            chunk_frames=chunk_frames,
            source_fps=resolved,
            max_detection_gap_s=effective_gap_s,
            tracked_crops=enabled,
        )

    return provider


__all__ = [
    "ARCFACE_TEMPLATE",
    "DEFAULT_MAX_DETECTION_GAP_S",
    "FACE_SIZE",
    "MAX_TRACKED_DETECTION_GAP_S",
    "align_face",
    "crop_at",
    "laplacian_variance",
    "TRACK_CROP_CHUNK_FRAMES",
    "make_track_crop_provider",
    "make_track_chunk_provider",
    "track_crops",
]
