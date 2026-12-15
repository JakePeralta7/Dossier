"""Pure face-track math: normalise, associate, agglomerate and pool.

Extracted verbatim from app.services.tracks. Detection acceptance reads
the face settings through the same settings singleton the facade used.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from app.config import settings
from app.core.protocols import FaceDetection, Frame
from app.detect.faces import filter_detections
from app.media.crops import FACE_SIZE, _crop, align_face
from app.services.track_refs import (
    AGGLOMERATION_MAX_DISTANCE,
    TRACKLET_CENTER_SCALE,
    TRACKLET_CENTER_WEIGHT,
    TRACKLET_IOU_WEIGHT,
    TRACKLET_MAX_COST,
    TRACKLET_MAX_GAP_FACTOR,
    _norm,
    _TrackRef,
    _unit_array,
)


@dataclass(frozen=True, slots=True)
class _NormalisedDetection:
    """One accepted detection in normalised frame coordinates."""

    ts: float
    cx: float
    cy: float
    w: float
    h: float
    score: float
    frame_width: int
    frame_height: int
    landmarks: list[list[float]] | None

    @property
    def box(self) -> tuple[float, float, float, float]:
        """The box as ``(x, y, w, h)`` for IoU."""

        return (self.cx - self.w / 2.0, self.cy - self.h / 2.0, self.w, self.h)


@dataclass(slots=True)
class _Tracklet:
    """A temporally ordered run of detections that may be one face."""

    index: int
    detections: list[_NormalisedDetection]

    @property
    def start_s(self) -> float:
        return self.detections[0].ts

    @property
    def end_s(self) -> float:
        return self.detections[-1].ts

    @property
    def last(self) -> _NormalisedDetection:
        return self.detections[-1]

    def feature(self) -> tuple[float, float, float, float]:
        """Median ``(cx, cy, w, h)`` over the tracklet's detections."""

        return _feature(self.detections)


def _normalise_detections(
    frames: Sequence[Frame], detections: Sequence[FaceDetection]
) -> list[_NormalisedDetection]:
    """Apply the detector's acceptance filters and normalise to the frame."""

    by_frame: dict[tuple[int, float], list[FaceDetection]] = defaultdict(list)
    for detection in detections:
        key = (detection.frame.index, round(detection.frame.timestamp_s, 6))
        by_frame[key].append(detection)

    normalised: list[_NormalisedDetection] = []
    for frame in frames:
        image = np.asarray(frame.image)
        if image.ndim < 2:
            continue
        height, width = int(image.shape[0]), int(image.shape[1])
        raw = by_frame.get((frame.index, round(frame.timestamp_s, 6)), [])
        kept = filter_detections(
            raw,
            frame_width=width,
            frame_height=height,
            score_floor=settings.face_score_floor,
            min_width_ratio=settings.face_min_width,
            max_cy_ratio=settings.face_max_cy,
            min_aspect=settings.face_min_aspect,
            max_aspect=settings.face_max_aspect,
        )
        for detection in kept:
            normalised.append(
                _NormalisedDetection(
                    ts=frame.timestamp_s,
                    cx=detection.cx / width,
                    cy=detection.cy / height,
                    w=detection.w / width,
                    h=detection.h / height,
                    score=detection.score,
                    frame_width=width,
                    frame_height=height,
                    landmarks=_normalise_landmarks(detection.landmarks, width, height),
                )
            )
    return normalised


def _associate_tracklets(
    detections: Sequence[_NormalisedDetection], every_s: float
) -> list[_Tracklet]:
    """Greedily follow faces across frames, one detection per tracklet per frame.

    Detections are visited timestamp by timestamp and, within a frame, left to
    right by centre then by descending score, so association is deterministic.
    A tracklet is a candidate only when its last detection is from an earlier
    frame and at most ``TRACKLET_MAX_GAP_FACTOR`` sampling intervals ago.
    """

    by_timestamp: dict[float, list[_NormalisedDetection]] = defaultdict(list)
    for detection in detections:
        by_timestamp[detection.ts].append(detection)

    max_gap = TRACKLET_MAX_GAP_FACTOR * every_s
    tracklets: list[_Tracklet] = []
    for timestamp in sorted(by_timestamp):
        group = sorted(by_timestamp[timestamp], key=lambda item: (item.cx, -item.score))
        for detection in group:
            best_key: tuple[float, float, int] | None = None
            best_tracklet: _Tracklet | None = None
            for tracklet in tracklets:
                if tracklet.end_s >= timestamp:
                    continue
                if timestamp - tracklet.end_s > max_gap:
                    continue
                cost = _association_cost(tracklet.last, detection)
                if cost > TRACKLET_MAX_COST:
                    continue
                # Cheapest match wins; ties prefer the earliest tracklet and
                # then the one created first.
                key = (cost, tracklet.start_s, tracklet.index)
                if best_key is None or key < best_key:
                    best_key = key
                    best_tracklet = tracklet
            if best_tracklet is None:
                tracklets.append(_Tracklet(index=len(tracklets), detections=[detection]))
            else:
                best_tracklet.detections.append(detection)
    return tracklets


def _association_cost(first: _NormalisedDetection, second: _NormalisedDetection) -> float:
    """Weighted IoU and centre-distance cost between two normalised boxes."""

    iou = _iou(first.box, second.box)
    center_distance = math.hypot(first.cx - second.cx, first.cy - second.cy)
    center_term = min(1.0, center_distance / TRACKLET_CENTER_SCALE)
    return TRACKLET_IOU_WEIGHT * (1.0 - iou) + TRACKLET_CENTER_WEIGHT * center_term


def _agglomerate(tracklets: Sequence[_Tracklet]) -> list[list[_Tracklet]]:
    """Average-linkage merge of tracklets that never overlap in time.

    Temporal overlap is a hard cannot-link: two tracklets that co-existed may
    only be the same person after an association split, so they stay apart.
    Cluster statistics are derived from the members on demand, so a merge is
    reflected immediately.
    """

    clusters: list[list[_Tracklet]] = [[tracklet] for tracklet in tracklets]
    while True:
        best_key: tuple[float, float, tuple[int, ...]] | None = None
        best_pair: tuple[int, int] | None = None
        for left in range(len(clusters)):
            for right in range(left + 1, len(clusters)):
                if _clusters_overlap(clusters[left], clusters[right]):
                    continue
                distance = _average_linkage(clusters[left], clusters[right])
                members = clusters[left] + clusters[right]
                # Stable tie-break: earliest start, then member creation order.
                key = (
                    distance,
                    min(tracklet.start_s for tracklet in members),
                    tuple(sorted(tracklet.index for tracklet in members)),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (left, right)
        if best_key is None or best_pair is None or best_key[0] >= AGGLOMERATION_MAX_DISTANCE:
            break
        left, right = best_pair
        clusters[left] = clusters[left] + clusters[right]
        del clusters[right]
    return clusters


def _clusters_overlap(first: Sequence[_Tracklet], second: Sequence[_Tracklet]) -> bool:
    """Whether any tracklet of one cluster shares a timestamp with one of the other.

    Bounds are inclusive: a tracklet ending at ``t`` and one starting at ``t``
    both have a detection at that timestamp, so they may be two co-visible
    faces and never merge. A split tracklet resumes at a later timestamp, so
    inclusive bounds do not prevent re-joining separate appearances.
    """

    return any(a.start_s <= b.end_s and b.start_s <= a.end_s for a in first for b in second)


def _average_linkage(first: Sequence[_Tracklet], second: Sequence[_Tracklet]) -> float:
    """Mean pairwise tracklet distance between two clusters."""

    return statistics.fmean(_tracklet_distance(a, b) for a in first for b in second)


def _tracklet_distance(first: _Tracklet, second: _Tracklet) -> float:
    """Euclidean distance between the median ``(cx, cy, w, h)`` features."""

    return math.dist(first.feature(), second.feature())


def _feature(
    detections: Sequence[_NormalisedDetection],
) -> tuple[float, float, float, float]:
    """Median ``(cx, cy, w, h)`` of the detections."""

    return (
        _median(item.cx for item in detections),
        _median(item.cy for item in detections),
        _median(item.w for item in detections),
        _median(item.h for item in detections),
    )


def _median(values: Iterable[float]) -> float:
    return float(statistics.median(values))


def _face_sample_quality(
    *,
    score: float,
    laplacian: float,
    blur_min_variance: float,
    width_px: float,
    height_px: float,
) -> float:
    """Composite quality factor in [0, 1] for one accepted face sample.

    ``score`` is the detector confidence clamped to [0, 1]; the blur
    factor is ``min(1, laplacian / blur_min_variance)`` (1.0 when the
    blur floor is disabled at 0, so no division by zero); the size
    factor is ``min(width_px, height_px)`` relative to the 112 px aligned
    crop, capped at 1.0 - a face whose short side reaches the native
    crop size saturates, smaller faces are down-weighted in proportion
    to the detail their upsampled crop actually carries. The composite
    is the product of the three factors, clamped to [0, 1]; non-finite
    inputs score 0.
    """

    def _clamped(value: float) -> float:
        return min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0

    score_factor = _clamped(float(score))
    if blur_min_variance > 0:
        blur_factor = _clamped(float(laplacian) / float(blur_min_variance))
    else:
        blur_factor = 1.0 if math.isfinite(float(laplacian)) else 0.0
    short_side = min(float(width_px), float(height_px))
    size_factor = _clamped(short_side / min(FACE_SIZE)) if math.isfinite(short_side) else 0.0
    return _clamped(score_factor * blur_factor * size_factor)


def _pool_face_vectors(vectors: Sequence[np.ndarray], qualities: Sequence[float]) -> np.ndarray:
    """Robust trimmed quality-weighted mean of per-sample unit vectors.

    Mirrors :func:`_pool_voice_windows`: each vector is unit-normalised
    first (weights are the per-sample composite qualities), and with at
    least four samples the ``floor(n / 4)`` samples whose cosine to the
    (re-normalised) component-wise median vector is lowest are trimmed
    (ties drop the earlier sample first; a degenerate median skips
    trimming). The surviving weighted mean is re-normalised to unit
    length; when every surviving quality is 0 the plain mean is used so
    the centroid stays defined.
    """

    if len(vectors) != len(qualities) or not vectors:
        raise ValueError("vectors and qualities must be non-empty and aligned")
    units = tuple(_unit_array(vector) for vector in vectors)
    weights = [min(1.0, max(0.0, float(q))) if math.isfinite(float(q)) else 0.0 for q in qualities]
    kept = list(range(len(units)))
    if len(units) >= 4:
        median = np.asarray(np.median(np.stack(units), axis=0), dtype=np.float64)
        median_norm = float(np.linalg.norm(median))
        if median_norm > 0.0 and math.isfinite(median_norm):
            median_unit = median / median_norm
            cosines = [float(unit @ median_unit) for unit in units]
            drop_count = len(units) // 4
            lowest = sorted(range(len(units)), key=lambda i: (cosines[i], i))[:drop_count]
            kept = [index for index in kept if index not in set(lowest)]
    total_weight = sum(weights[index] for index in kept)
    if total_weight <= 0.0:
        mean = np.asarray(np.mean([units[index] for index in kept], axis=0), dtype=np.float32)
    else:
        mean = np.asarray(
            sum(weights[index] * units[index] for index in kept) / total_weight,
            dtype=np.float32,
        )
    return (mean / _norm(mean)).astype(np.float32)


def _sample_timestamps(start_s: float, end_s: float, count: int) -> list[float]:
    """Evenly spaced timestamps across a track, clamped to >= 0.

    ``np.linspace`` repeats the same value for a zero-length interval;
    deduplicating keeps that case at exactly one sample.
    """

    return list(
        dict.fromkeys(
            max(0.0, float(value)) for value in np.linspace(float(start_s), float(end_s), count)
        )
    )


def _normalise_landmarks(
    landmarks: Sequence[tuple[float, float]] | None,
    width: int,
    height: int,
) -> list[list[float]] | None:
    """Five pixel landmarks as clamped 0..1 points, or ``None`` when unusable."""

    if landmarks is None or len(landmarks) != 5 or width <= 0 or height <= 0:
        return None
    points: list[list[float]] = []
    for x, y in landmarks:
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        points.append(
            [
                min(1.0, max(0.0, float(x) / width)),
                min(1.0, max(0.0, float(y) / height)),
            ]
        )
    return points


def _iou(first: Sequence[float], second: Sequence[float]) -> float:
    """Intersection over union of two ``(x, y, w, h)`` boxes."""

    ax2, ay2 = first[0] + first[2], first[1] + first[3]
    bx2, by2 = second[0] + second[2], second[1] + second[3]
    intersection_w = max(0.0, min(ax2, bx2) - max(first[0], second[0]))
    intersection_h = max(0.0, min(ay2, by2) - max(first[1], second[1]))
    intersection = intersection_w * intersection_h
    union = (
        max(0.0, first[2]) * max(0.0, first[3])
        + max(0.0, second[2]) * max(0.0, second[3])
        - intersection
    )
    return intersection / union if union > 0.0 else 0.0


def _best_detection(
    detections: Sequence[FaceDetection], track: _TrackRef, image: np.ndarray
) -> FaceDetection | None:
    """The detection overlapping the track box most, ties by score."""

    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return None
    track_box = (track.cx - track.w / 2.0, track.cy - track.h / 2.0, track.w, track.h)
    best: FaceDetection | None = None
    best_key = (-1.0, -1.0)
    for detection in detections:
        box = (
            detection.x / width,
            detection.y / height,
            detection.w / width,
            detection.h / height,
        )
        key = (_iou(box, track_box), detection.score)
        if best is None or key > best_key:
            best = detection
            best_key = key
    return best


def _face_crop(
    image: np.ndarray,
    detection: FaceDetection,
    size: tuple[int, int] = FACE_SIZE,
) -> np.ndarray:
    """Align on five landmarks, else resize the detection's own box."""

    height, width = image.shape[:2]
    if detection.landmarks is not None and len(detection.landmarks) == 5:
        return align_face(image, detection.landmarks, size=size)
    return _crop(
        image,
        cx=detection.cx / width,
        cy=detection.cy / height,
        w=detection.w / width,
        h=detection.h / height,
        size=size,
        scale=1.0,
    )
