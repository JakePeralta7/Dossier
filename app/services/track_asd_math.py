"""Pure ASD frame math: aggregation, smoothing, competition and fusion.

Extracted verbatim from app.services.tracks. The resume fingerprint
reads the configured ASD model and settings through the same settings
singleton the facade used, so cache keys are unchanged.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast
from uuid import UUID

from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.models.speaker_turn import SpeakerTurn
from app.services.track_refs import ASD_FPS, ASD_TIME_EPSILON, _SourceRef, _TrackRef

logger = logging.getLogger("dossier.tracks")


AsdAggregation = Literal["max", "mean", "top_quartile", "median"]
_ASD_AGGREGATIONS: tuple[AsdAggregation, ...] = (
    "max",
    "mean",
    "top_quartile",
    "median",
)


def _aggregate_asd_scores(frame_scores: Sequence[float], mode: AsdAggregation) -> float:
    """Reduce one track's frame scores to a single score.

    ``max`` is the historical fusion; ``mean`` and ``median`` are the plain
    statistics (an even count medians to the mean of the middle two);
    ``top_quartile`` means the top ``ceil(n / 4)`` scores (at least one),
    averaged. Values are aggregated as given -- turn fusion clamps to
    ``[0, 1]`` first. An empty sequence or an unknown mode raises
    ``ValueError``.
    """

    values = list(frame_scores)
    if not values:
        raise ValueError("cannot aggregate an empty ASD score sequence")
    if mode == "max":
        return float(max(values))
    if mode == "mean":
        return float(statistics.fmean(values))
    if mode == "median":
        return float(statistics.median(values))
    if mode == "top_quartile":
        count = max(1, math.ceil(len(values) / 4))
        return float(statistics.fmean(sorted(values, reverse=True)[:count]))
    raise ValueError(f"unknown ASD aggregation mode: {mode!r}")


def _smooth_asd_scores(scores: Sequence[float], window: int) -> list[float]:
    """Median-smooth ``scores`` over a centred ``window`` of frames.

    Window 1 is off (a copy is returned); a zero or negative window raises
    ``ValueError``. The window is centred on each frame -- for an even
    window it reaches one frame further left than right -- and shrinks at
    the edges instead of padding, so an edge frame medians fewer values.
    """

    if window < 1:
        raise ValueError("ASD smoothing window must be at least 1")
    values = [float(score) for score in scores]
    if window == 1 or len(values) <= 1:
        return values
    half = window // 2
    smoothed: list[float] = []
    for index in range(len(values)):
        start = max(0, index - half)
        end = min(len(values), index - half + window)
        smoothed.append(float(statistics.median(values[start:end])))
    return smoothed


def _compete_asd_scores(
    frames_by_track: dict[UUID, list[float]],
    tracks: Sequence[_TrackRef],
    *,
    origins: dict[UUID, float] | None = None,
) -> dict[UUID, list[float]]:
    """Divide contested timestamps by their max score, per source angle.

    Frame ``i`` of a track sits at ``start_s + i / ASD_FPS``; frames from
    different tracks of the same source sharing a timestamp (to microsecond
    rounding, matching the frame-timestamp matching used elsewhere)
    compete: each score is divided by the largest score at that timestamp,
    so the leader becomes 1.0 and the rest shrink towards it. Tracks on
    other sources never compete with these, a timestamp with a single
    active track is left unchanged (dividing a lone score by itself would
    erase its magnitude), and a contested timestamp whose max is not
    positive is left unchanged. The input is not mutated.
    """

    result = {track_id: list(scores) for track_id, scores in frames_by_track.items()}
    by_track: dict[UUID, _TrackRef] = {}
    for track in tracks:
        by_track.setdefault(track.id, track)
    groups: dict[tuple[UUID, float], list[tuple[UUID, int]]] = defaultdict(list)
    for track_id, track in by_track.items():
        origin = track.start_s if origins is None else origins.get(track_id, track.start_s)
        for index in range(len(result.get(track_id, []))):
            timestamp_s = origin + index / ASD_FPS
            groups[(track.source_id, round(timestamp_s, 6))].append((track_id, index))
    for entries in groups.values():
        if len({track_id for track_id, _index in entries}) < 2:
            continue
        peak = max(result[track_id][index] for track_id, index in entries)
        if not math.isfinite(peak) or peak <= 0:
            continue
        for track_id, index in entries:
            result[track_id][index] = result[track_id][index] / peak
    return result


def _prepare_asd_frames(
    frames: dict[UUID, list[float]],
    tracks: Sequence[_TrackRef],
    *,
    smoothing_frames: int = 1,
    competition: bool = False,
    origins: dict[UUID, float] | None = None,
) -> dict[UUID, list[float]]:
    """Apply the configured smoothing then competition to fusion frames.

    Only the given tracks' scores are transformed (turn fusion ignores any
    other entries); window 1 and no competition return plain copies, which
    is the behaviour-preserving default.
    """

    prepared: dict[UUID, list[float]] = {}
    seen: set[UUID] = set()
    for track in tracks:
        if track.id in seen:
            continue
        seen.add(track.id)
        scores = frames.get(track.id)
        if scores is not None:
            prepared[track.id] = _smooth_asd_scores(scores, smoothing_frames)
    for track_id, scores in frames.items():
        prepared.setdefault(track_id, list(scores))
    if competition:
        prepared = _compete_asd_scores(prepared, tracks, origins=origins)
    return prepared


def _turn_asd_score(
    turn: SpeakerTurn,
    program_id: UUID | None,
    tracks: Sequence[_TrackRef],
    frames: dict[UUID, list[float]],
    *,
    aggregation: AsdAggregation = "max",
    origins: dict[UUID, float] | None = None,
) -> tuple[float | None, UUID | None]:
    """Aggregated in-turn score over the program angle's overlapping tracks.

    Frame i of a track sits at its origin (the stored start_s when
    given, else track.start_s) plus i / ASD_FPS. A track
    contributes only when its interval positively overlaps the turn
    (``max(starts) < min(ends)``), and a frame only when its timestamp is
    inside ``[turn.start_s, turn.end_s]`` up to ``ASD_TIME_EPSILON``. Each
    contributing track's in-turn frames are clamped to ``[0, 1]`` and
    reduced with :func:`_aggregate_asd_scores`; with no candidate both
    results are ``None``. The default ``max`` aggregation reproduces the
    historical maximum-in-turn-frame fusion exactly.

    Ties are deterministic: the highest aggregated score wins, then the
    earliest representative timestamp (for ``max``, the earliest frame
    attaining the track's score; for the other modes, the track's earliest
    contributing frame), then the lexicographically smallest
    ``str(track.id)``.
    """

    if aggregation not in _ASD_AGGREGATIONS:
        raise ValueError(f"unknown ASD aggregation mode: {aggregation!r}")
    if program_id is None:
        return None, None
    turn_start = float(cast(Any, turn.start_s))
    turn_end = float(cast(Any, turn.end_s))
    best: tuple[float, float, str] | None = None
    best_track_id: UUID | None = None
    for track in tracks:
        if track.source_id != program_id:
            continue
        if max(turn_start, track.start_s) >= min(turn_end, track.end_s):
            continue
        frame_scores = frames.get(track.id)
        if not frame_scores:
            continue
        origin = track.start_s if origins is None else origins.get(track.id, track.start_s)
        in_turn: list[tuple[float, float]] = []
        for index, score in enumerate(frame_scores):
            timestamp_s = origin + index / ASD_FPS
            if not (turn_start - ASD_TIME_EPSILON <= timestamp_s <= turn_end + ASD_TIME_EPSILON):
                continue
            in_turn.append((timestamp_s, min(1.0, max(0.0, float(score)))))
        if not in_turn:
            continue
        value = _aggregate_asd_scores([score for _ts, score in in_turn], aggregation)
        if aggregation == "max":
            representative_ts = min(ts for ts, score in in_turn if score == value)
        else:
            representative_ts = in_turn[0][0]
        candidate = (value, representative_ts, str(track.id))
        if _asd_frame_better(candidate, best):
            best = candidate
            best_track_id = track.id
    if best is None:
        return None, None
    return best[0], best_track_id


def _asd_frame_better(
    candidate: tuple[float, float, str], best: tuple[float, float, str] | None
) -> bool:
    """Rank candidates by highest score, then earliest timestamp, then smallest id."""

    if best is None:
        return True
    score, timestamp_s, track_id = candidate
    best_score, best_timestamp_s, best_track_id = best
    if score != best_score:
        return score > best_score
    if timestamp_s != best_timestamp_s:
        return timestamp_s < best_timestamp_s
    return track_id < best_track_id


# Bump when scoring logic changes (chunking, crops, MFCC, scorer
# wiring): cached partial entries from older score logic must not
# be resumed under a new scorer.
ASD_SCORER_CODE_VERSION = "asd-code-v2"


# Per-scope ASD partial files. The all scope keeps the historical
# filename so an interrupted legacy run resumes across this split;
# the scoped passes write their own files so a mid-program kill never
# invalidates (or is invalidated by) a mid-others kill.
_ASD_PARTIAL_FILENAMES: dict[str, str] = {
    "program": "asd.program.partial.json",
    "others": "asd.others.partial.json",
    "all": "asd.partial.json",
}


def _resolve_program_angle(angles: Sequence[_SourceRef]) -> _SourceRef:
    """The program angle: role ``"program"`` if present, else ``angles[0]``."""

    return next((source for source in angles if source.role == "program"), angles[0])


def _asd_payload(
    source_id: str,
    fingerprint: str,
    frame_entries: list[dict[str, Any]],
    entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """The ``asd.json`` payload shape backfill and stats already read."""

    if frame_entries:
        return {
            "source_id": source_id,
            "fps": 25,
            "fingerprint": fingerprint,
            "tracks": frame_entries,
            "scores": entries,
        }
    return {"source_id": source_id, "scores": [], "tracks": []}


def _asd_resume_fingerprint(
    tracks: Sequence[_TrackRef],
    *,
    duration_s: float | None = None,
    scope: str = "all",
) -> str:
    """Resume key for incremental ASD scoring (see detect_asd).

    Covers score-affecting inputs only: scorer code version, model
    artifact bytes (size+mtime when unreadable, so a replaced weights
    file at the same path invalidates), backend name, configured
    device, tracked-crops switch plus the face-sampling inputs when
    tracked crops are on, and the full track set (ids, intervals,
    boxes, detections). Fusion-only settings (smoothing,
    competition, aggregation) are excluded on purpose: they
    re-apply at fuse time and must not invalidate stored scores. The
    scope label and the track subset passed in partition the resume
    space by ASD scope: a program-track change reshapes only the
    program (and all) fingerprints, never the others one.
    """

    digest = hashlib.sha256()
    digest.update(ASD_SCORER_CODE_VERSION.encode("utf-8"))
    digest.update(b"scope:" + scope.encode("utf-8"))
    model_path = Path(settings.asd_model_path)
    try:
        digest.update(model_path.read_bytes())
    except OSError:
        try:
            stat = model_path.stat()
            identity = f"{model_path}:{stat.st_size}:{stat.st_mtime_ns}"
        except OSError:
            identity = str(model_path)
        digest.update(identity.encode("utf-8"))
    digest.update(settings.asd_backend.encode("utf-8"))
    digest.update(b"device:" + str(settings.asd_device).encode("utf-8"))
    digest.update(b"tracked:" + str(bool(settings.asd_tracked_crops)).encode("utf-8"))
    if settings.asd_tracked_crops:
        # _face_sampling inputs steer the crop gap cap; changing them
        # changes tracked crops, hence scores.
        for value in (
            settings.face_sample_every_s,
            settings.face_max_frames,
            settings.face_max_coverage_frames,
            duration_s or 0.0,
        ):
            digest.update(repr(float(value)).encode("utf-8"))
    for track in sorted(tracks, key=lambda item: str(item.id)):
        digest.update(str(track.id).encode("utf-8"))
        digest.update(str(track.source_id).encode("utf-8"))
        for value in (
            track.start_s,
            track.end_s,
            track.cx,
            track.cy,
            track.w,
            track.h,
        ):
            digest.update(repr(float(value)).encode("utf-8"))
        if track.detections:
            digest.update(json.dumps(track.detections, sort_keys=True, default=str).encode("utf-8"))
        else:
            digest.update(b"none")
    return digest.hexdigest()


def _program_frame_scores(
    payload: Any,
    *,
    program_id: UUID,
    tracks: Sequence[_TrackRef],
) -> tuple[dict[UUID, list[float]], dict[UUID, float]]:
    """Validate ``analysis/asd.json`` and keep the program angle's frame arrays.

    The file is written by :meth:`TrackService.detect_asd`; its ``tracks``
    entries carry source_id, track_id, start_s/end_s/fps
    and frame_scores. Only timestamped program-angle entries are kept,
    keyed by track id, with their start_s origins; legacy entries
    without start_s are unknown-time and excluded. Anything malformed
    raises before any turn is touched, so a stale file can never half-link.
    """

    if not isinstance(payload, dict):
        raise InvalidOperationError(
            "analysis/asd.json must contain a JSON object; run detect_asd first"
        )
    error = payload.get("error")
    if error is not None:
        if isinstance(error, dict):
            error_type = str(error.get("type") or "Error")
            message = str(error.get("message") or "")
        else:
            error_type, message = "Error", str(error)
        raise InvalidOperationError(
            f"analysis/asd.json records a failed ASD run ({error_type}: "
            f"{message}); re-run detect_asd first"
        )
    entries = payload.get("tracks")
    if not isinstance(entries, list):
        raise InvalidOperationError("analysis/asd.json has no tracks list; run detect_asd first")
    known = {track.id for track in tracks}
    frames: dict[UUID, list[float]] = {}
    origins: dict[UUID, float] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise InvalidOperationError(
                "analysis/asd.json has a malformed track entry; run detect_asd first"
            )
        try:
            source_id = UUID(str(entry["source_id"]))
            track_id = UUID(str(entry["track_id"]))
        except (KeyError, ValueError, TypeError) as exc:
            raise InvalidOperationError(
                "analysis/asd.json has a track entry without valid ids; run detect_asd first"
            ) from exc
        raw_scores = entry.get("frame_scores")
        if not isinstance(raw_scores, list):
            raise InvalidOperationError(
                f"analysis/asd.json track {track_id} has no frame_scores list; run detect_asd first"
            )
        scores: list[float] = []
        for value in raw_scores:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidOperationError(
                    f"analysis/asd.json track {track_id} has a non-numeric "
                    "frame score; run detect_asd first"
                )
            score = float(value)
            if not math.isfinite(score):
                raise InvalidOperationError(
                    f"analysis/asd.json track {track_id} has a non-finite "
                    "frame score; run detect_asd first"
                )
            scores.append(score)
        if source_id != program_id:
            continue
        if "start_s" not in entry:
            # Legacy entry written before per-entry timestamps: its
            # frames have no known time origin, so they stay readable
            # but never fuse. Re-running detect_asd rewrites the entry
            # with start_s/end_s.
            logger.warning(
                "analysis/asd.json track %s has no start_s (legacy "
                "unknown-time entry); excluded from ASD fusion",
                track_id,
            )
            continue
        raw_origin = entry.get("start_s")
        if (
            isinstance(raw_origin, bool)
            or not isinstance(raw_origin, (int, float))
            or not math.isfinite(float(raw_origin))
        ):
            raise InvalidOperationError(
                f"analysis/asd.json track {track_id} has an invalid start_s; run detect_asd first"
            )
        if track_id not in known:
            raise InvalidOperationError(
                f"analysis/asd.json references face track {track_id}, which is "
                "no longer on the program angle; re-run detect_asd"
            )
        if track_id in frames:
            raise InvalidOperationError(
                f"analysis/asd.json repeats face track {track_id}; re-run detect_asd"
            )
        frames[track_id] = scores
        origins[track_id] = float(raw_origin)
    return frames, origins
