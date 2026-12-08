"""YuNet face detection (OpenCV) with the plan's acceptance filters.

OpenCV is imported lazily. The detector keeps one ``FaceDetectorYN`` instance and
serialises calls with a lock because OpenCV's detector is not documented as
thread-safe.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import anyio
import numpy as np

from app.core.protocols import FaceDetection, Frame
from app.core.registry import register
from app.detect.registry import FACE_DETECTORS

DEFAULT_SCORE_FLOOR = 0.8
DEFAULT_MIN_WIDTH_RATIO = 0.03
DEFAULT_MAX_CY_RATIO = 0.68
DEFAULT_MIN_ASPECT = 0.55
DEFAULT_MAX_ASPECT = 3.4
DEFAULT_EDGE_MARGIN = 0.01


def filter_detections(
    detections: Iterable[FaceDetection],
    *,
    frame_width: int,
    frame_height: int,
    score_floor: float = DEFAULT_SCORE_FLOOR,
    min_width_ratio: float = DEFAULT_MIN_WIDTH_RATIO,
    max_cy_ratio: float = DEFAULT_MAX_CY_RATIO,
    min_aspect: float = DEFAULT_MIN_ASPECT,
    max_aspect: float = DEFAULT_MAX_ASPECT,
    edge_margin: float = DEFAULT_EDGE_MARGIN,
) -> list[FaceDetection]:
    """Apply the Â§9.1 acceptance rules and return the surviving detections.

    Thresholds are exposed as arguments so M3c can apply the rules to raw
    detections from any detector, not only :class:`YuNetDetector`.
    """

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive")
    if not 0.0 <= edge_margin < 0.5:
        raise ValueError("edge_margin must be in [0, 0.5)")
    if min_aspect <= 0 or max_aspect < min_aspect:
        raise ValueError("invalid aspect range")

    left_edge = edge_margin * frame_width
    right_edge = (1.0 - edge_margin) * frame_width
    minimum_width = min_width_ratio * frame_width
    maximum_cy = max_cy_ratio * frame_height

    kept: list[FaceDetection] = []
    for detection in detections:
        if detection.score < score_floor:
            continue
        if detection.w < minimum_width or detection.h <= 0:
            continue
        if detection.cy > maximum_cy:
            continue
        aspect = detection.w / detection.h
        if not min_aspect <= aspect <= max_aspect:
            continue
        if detection.x < left_edge or detection.x + detection.w > right_edge:
            continue
        kept.append(detection)
    return kept


def _landmarks(values: np.ndarray) -> tuple[tuple[float, float], ...] | None:
    """Five finite x/y pairs from a YuNet row, or ``None``.

    YuNet emits the landmarks between the box and the score. A short or
    non-finite row is not a detection failure: the face is still usable
    without alignment, so the field is simply left empty.
    """

    points = np.asarray(values, dtype=np.float32).reshape(-1)
    if points.size != 10 or not np.isfinite(points).all():
        return None
    return tuple(
        (float(points[index]), float(points[index + 1]))
        for index in range(0, 10, 2)
    )


@register(FACE_DETECTORS, "yunet")
class YuNetDetector:
    """``FaceDetector`` backed by OpenCV Zoo's YuNet ONNX model."""

    name = "yunet"

    def __init__(
        self,
        model_path: Path | str,
        *,
        name: str = "yunet",
        score_threshold: float = DEFAULT_SCORE_FLOOR,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        score_floor: float = DEFAULT_SCORE_FLOOR,
        min_width_ratio: float = DEFAULT_MIN_WIDTH_RATIO,
        max_cy_ratio: float = DEFAULT_MAX_CY_RATIO,
        min_aspect: float = DEFAULT_MIN_ASPECT,
        max_aspect: float = DEFAULT_MAX_ASPECT,
        edge_margin: float = DEFAULT_EDGE_MARGIN,
    ) -> None:
        self.name = name
        self.model_path = Path(model_path)
        self.score_threshold = float(score_threshold)
        self.score_floor = float(score_floor)
        self.min_width_ratio = float(min_width_ratio)
        self.max_cy_ratio = float(max_cy_ratio)
        self.min_aspect = float(min_aspect)
        self.max_aspect = float(max_aspect)
        self.edge_margin = float(edge_margin)

        if not self.model_path.is_file():
            raise RuntimeError(
                f"YuNet model file is missing: {self.model_path}; run "
                "`uv run python tools/fetch_models.py`"
            )
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV is not installed; install the Dossier worker extra "
                "(`uv sync --extra worker`)"
            ) from exc

        factory = getattr(cv2, "FaceDetectorYN_create", None)
        if factory is None:
            detector_yn = getattr(cv2, "FaceDetectorYN", None)
            factory = getattr(detector_yn, "create", None)
        if factory is None:
            raise RuntimeError(
                "OpenCV does not expose FaceDetectorYN; install "
                "opencv-python-headless >= 4.5.4"
            )

        self._cv2: Any = cv2
        self._lock = threading.Lock()
        self._detector: Any = factory(
            str(self.model_path),
            "",
            (320, 320),
            self.score_threshold,
            float(nms_threshold),
            int(top_k),
        )

    async def detect(self, frames: Iterable[Frame]) -> list[FaceDetection]:
        frame_list = list(frames)
        if not frame_list:
            return []
        return await anyio.to_thread.run_sync(self._detect_many, frame_list)

    def detect_blocking(self, frames: Iterable[Frame]) -> list[FaceDetection]:
        """Synchronous form for a worker thread or a unit test."""

        return self._detect_many(list(frames))

    def _detect_many(self, frames: list[Frame]) -> list[FaceDetection]:
        detections: list[FaceDetection] = []
        for frame in frames:
            detections.extend(self._detect_frame(frame))
        return detections

    def _detect_frame(self, frame: Frame) -> list[FaceDetection]:
        image = np.asarray(frame.image)
        if image.ndim == 2:
            image = self._cv2.cvtColor(image, self._cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = self._cv2.cvtColor(image, self._cv2.COLOR_BGRA2BGR)
        elif image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("frames must be HxW grayscale or HxWx3 BGR images")

        height, width = image.shape[:2]
        with self._lock:
            self._detector.setInputSize((int(width), int(height)))
            _retval, raw = self._detector.detect(np.ascontiguousarray(image))

        detections: list[FaceDetection] = []
        if raw is None:
            return detections
        for row in raw:
            values = np.asarray(row, dtype=np.float32).reshape(-1)
            if values.size < 5:
                continue
            x, y, w, h = (float(value) for value in values[:4])
            score = float(values[-1])
            detections.append(
                FaceDetection(
                    frame=frame,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    score=score,
                    landmarks=_landmarks(values[4:14]),
                )
            )

        return filter_detections(
            detections,
            frame_width=int(width),
            frame_height=int(height),
            score_floor=self.score_floor,
            min_width_ratio=self.min_width_ratio,
            max_cy_ratio=self.max_cy_ratio,
            min_aspect=self.min_aspect,
            max_aspect=self.max_aspect,
            edge_margin=self.edge_margin,
        )


__all__ = [
    "DEFAULT_EDGE_MARGIN",
    "DEFAULT_MAX_ASPECT",
    "DEFAULT_MAX_CY_RATIO",
    "DEFAULT_MIN_ASPECT",
    "DEFAULT_MIN_WIDTH_RATIO",
    "DEFAULT_SCORE_FLOOR",
    "YuNetDetector",
    "filter_detections",
]
