"""Shared track constants, snapshots and tiny numeric helpers.

Leaf home for values and plain snapshots shared by the track math modules
(track_voice_math, track_asd_math, track_faces_math), TrackService and
StatsService, so no service imports privates from tracks. Extracted
verbatim from app.services.tracks.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO
from uuid import UUID

import anyio
import numpy as np

from app.core.exceptions import InvalidOperationError
from app.models.face_track import FaceTrack
from app.models.source import Source
from app.services.paths import analysis_file
from app.storage.base import ObjectStore

# Tracklet association. A detection joins an open tracklet only when the gap
# since its last detection is at most this many sampling intervals.
TRACKLET_MAX_GAP_FACTOR = 2.0
# Association cost weights: overlap (IoU) and normalised centre distance.
TRACKLET_IOU_WEIGHT = 0.5
TRACKLET_CENTER_WEIGHT = 0.5
# Centre distance at which the centre term saturates at 1.0.
TRACKLET_CENTER_SCALE = 0.5
# A detection joins a tracklet only when its association cost is at most this.
TRACKLET_MAX_COST = 0.6
# Average-linkage distance below which two non-overlapping tracklets merge.
AGGLOMERATION_MAX_DISTANCE = 0.20

# Pooling weight for a window cut from a turn another cluster speaks over
# (cross-mic bleed): such a window still counts, at this fraction.
VOICE_OVERLAP_WEIGHT = 0.35
# ASD frame timeline: Light-ASD scores 25 fps crops, so frame ``i`` of a track
# sits at ``track.start_s + i / ASD_FPS``. Turn boundaries compare with a
# small tolerance so an endpoint frame is not dropped by float noise.
ASD_FPS = 25.0
ASD_TIME_EPSILON = 1e-6
# Two turns from different clusters overlap when they share more than this
# much airtime. Both turns are kept; overlap is a signal, not a dedupe rule.
OVERLAP_MIN_S = 0.05
# A voice-window cut may move this far to land on a VAD pause boundary
# (a constituent turn edge inside a joined segment) instead of cutting
# mid-word at the exact window target.
VOICE_WINDOW_SNAP_S = 1.0


@dataclass(frozen=True, slots=True)
class _SourceRef:
    """Plain snapshot of a ``Source`` row, safe after the read phase ends."""

    id: UUID
    key: str
    kind: str
    role: str
    path: str
    stream_index: int | None
    sample_rate: int | None
    # Row digest for working-set SHA verification ("" on stream rows; the
    # sibling angle/mixed row for the same file supplies it - see
    # digest_sources at the pin call sites).
    sha256: str = ""

    @classmethod
    def of(cls, source: Source) -> _SourceRef:
        return cls(
            id=source.id,
            key=source.key,
            kind=source.kind,
            role=source.role,
            path=source.path,
            stream_index=source.stream_index,
            sample_rate=source.sample_rate,
            sha256=source.sha256 or "",
        )


@dataclass(frozen=True, slots=True)
class _TrackRef:
    """Plain snapshot of a ``FaceTrack`` row used across the inference phase."""

    id: UUID
    source_id: UUID
    start_s: float
    end_s: float
    cx: float
    cy: float
    w: float
    h: float
    quality: float
    # ``face_track.detections`` (normalised, timestamp order); ``None`` on
    # legacy rows, where tracked crops fall back to the median box above.
    detections: list[dict[str, Any]] | None = None

    @classmethod
    def of(cls, track: FaceTrack) -> _TrackRef:
        detections = getattr(track, "detections", None)
        return cls(
            id=track.id,
            source_id=track.source_id,
            start_s=track.start_s,
            end_s=track.end_s,
            cx=track.cx,
            cy=track.cy,
            w=track.w,
            h=track.h,
            quality=track.quality,
            detections=list(detections) if detections else None,
        )


def _norm(vector: np.ndarray) -> float:
    value = float(np.linalg.norm(vector))
    if value == 0.0:
        raise InvalidOperationError("the embedder returned a zero vector")
    return value


def _unit_array(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    """One vector as a float32 unit array (zero vectors raise via ``_norm``)."""

    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    return (array / _norm(array)).astype(np.float32)


def _read_all(stream: BinaryIO) -> bytes:
    chunks: list[bytes] = []
    while chunk := stream.read(1024 * 1024):
        chunks.append(chunk)
    return b"".join(chunks)


async def _get_store_bytes(store: ObjectStore, key: str) -> bytes:
    """Read one small object as bytes (streams closed shielded)."""

    streamed = await store.get_stream(key)
    try:
        return await anyio.to_thread.run_sync(partial(_read_all, streamed.stream))
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(streamed.stream.close)


async def _get_store_text(store: ObjectStore, key: str) -> str:
    """Read one small object as UTF-8 text (streams closed shielded)."""

    return (await _get_store_bytes(store, key)).decode("utf-8")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class _TrackDraft:
    id: UUID
    source_id: UUID
    cluster: str
    start_s: float
    end_s: float
    cx: float
    cy: float
    w: float
    h: float
    quality: float
    frame_width: int
    frame_height: int
    landmarks: list[list[float]] | None = None
    detections: list[dict[str, Any]] | None = None


async def _write_json(root: Path, name: str, payload: Any) -> Path:
    target = analysis_file(root, name)
    body = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return await anyio.to_thread.run_sync(partial(_write_text, target, body))


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _write_text(target: Path, body: str) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(body, encoding="utf-8", newline="\n")
    temporary.replace(target)
    return target


async def _noop_progress(_value: float, _message: str) -> None:
    return None
