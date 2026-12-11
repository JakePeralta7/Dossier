"""Contracts between the pipeline and the detection/embedding backends.

Only the standard library and numpy may be imported here. Concrete backends in
``app.detect`` / ``app.embed`` implement these Protocols and register by name;
the rest of the app never imports them directly (see section 9.0 of the plan).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from uuid import UUID

import numpy as np


@dataclass(frozen=True, slots=True)
class Frame:
    """One sampled video frame with its position in the source timeline."""

    image: np.ndarray
    timestamp_s: float
    source_id: UUID | None = None
    index: int = 0


@dataclass(frozen=True, slots=True)
class FaceDetection:
    """A face box in pixel coordinates plus the detector's confidence.

    ``landmarks`` are the detector's five facial points in pixel coordinates
    (right eye, left eye, nose, right mouth corner, left mouth corner, matching
    YuNet and the ArcFace template order). They are optional because a detector
    or a malformed row may not provide them.
    """

    frame: Frame
    x: float
    y: float
    w: float
    h: float
    score: float
    landmarks: tuple[tuple[float, float], ...] | None = None

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0


@dataclass(frozen=True, slots=True)
class SpeakerTurnData:
    """A diarized speaker interval before it is written to ``speaker_turn``."""

    cluster: str
    start_s: float
    end_s: float
    confidence: float = 1.0
    # True when another cluster speaks over this turn (cross-mic bleed or a
    # diarizer that reports overlap). Both turns are kept.
    overlap: bool = False


@dataclass(frozen=True, slots=True)
class FaceTrackData:
    """A clustered face track, optionally carrying an ArcFace embedding.

    ``detections`` mirrors ``face_track.detections``: the track's accepted
    detections as ``{ts, cx, cy, w, h, score, landmarks}`` mappings in
    normalised coordinates and timestamp order. ``None`` (the default, and
    legacy tracks) means no per-frame boxes are known, so crop providers
    fall back to the track's median ``(cx, cy, w, h)`` box.
    """

    source_id: UUID
    start_s: float
    end_s: float
    cx: float
    cy: float
    w: float
    h: float
    quality: float = 0.0
    embedding: np.ndarray | None = field(default=None)
    detections: Sequence[Mapping[str, object]] | None = field(default=None)


class FaceDetector(Protocol):
    name: str

    async def detect(self, frames: Iterable[Frame]) -> list[FaceDetection]: ...


class Diarizer(Protocol):
    async def turns(
        self, audio: Path, *, speakers: int | None = None
    ) -> list[SpeakerTurnData]: ...


class ActiveSpeakerDetector(Protocol):
    async def scores(
        self,
        face_tracks: Sequence[FaceTrackData],
        audio: Path,
        *,
        crops: Sequence[Sequence[np.ndarray]] | None = None,
        samples: np.ndarray | None = None,
    ) -> list[float]: ...

    async def frame_scores(
        self,
        face_track: FaceTrackData,
        audio: Path,
        *,
        crops: Sequence[np.ndarray] | None = None,
        samples: np.ndarray | None = None,
    ) -> list[float]: ...


class Embedder(Protocol):
    dimension: int

    async def embed(self, samples: Sequence[np.ndarray]) -> list[list[float]]: ...
