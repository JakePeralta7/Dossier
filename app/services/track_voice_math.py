"""Pure voice-window math: join, cut, crosstalk gate and pooling.

Extracted verbatim from app.services.tracks (the TrackService
voice-embedding path). No database, store or settings access: callers pass
turns and sample arrays in and get windows and pooled vectors out.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.core.protocols import SpeakerTurnData
from app.media.audio import DEFAULT_SAMPLE_RATE
from app.services.track_refs import (
    OVERLAP_MIN_S,
    VOICE_OVERLAP_WEIGHT,
    VOICE_WINDOW_SNAP_S,
    _norm,
    _unit_array,
)


@dataclass(frozen=True, slots=True)
class _VoiceWindow:
    """One cut of a cluster's speech, before embedding.

    ``overlap`` is True when the source turn was flagged overlapped or the
    window itself shares more than ``OVERLAP_MIN_S`` with another cluster's
    turn (cross-mic bleed made visible at window granularity).
    """

    start_s: float
    end_s: float
    overlap: bool = False
    pause_bounded_end: bool = False

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def _voice_window_quality(window: _VoiceWindow, window_s: float) -> float:
    """Per-window quality factor in [0, 1]; also its pooling weight.

    ``min(1, duration / window_s) * (VOICE_OVERLAP_WEIGHT if overlap else 1)``:
    a full-length clean window scores 1.0, a half-length one 0.5, and any
    overlapped window is scaled by ``VOICE_OVERLAP_WEIGHT``.
    """

    if window_s <= 0:
        raise ValueError("voice window length must be positive")
    factor = min(1.0, max(0.0, window.duration_s) / window_s)
    if window.overlap:
        factor *= VOICE_OVERLAP_WEIGHT
    return min(1.0, max(0.0, factor))


def _voice_evidence_factor(surviving_speech_s: float, window_s: float) -> float:
    """Evidence-amount factor for a pooled voiceprint quality, in [0, 1].

    ``min(1, surviving_speech_s / (4 * window_s))``: the amount of speech
    that survived pooling, saturating at four full windows (16 s at the
    default 4 s window). A single full window contributes 0.25 and a
    single 1 s window 1/16, so a thin cluster's stored quality stays well
    below a full cluster's even when every window is individually clean.
    """

    if window_s <= 0:
        raise ValueError("voice window length must be positive")
    return min(1.0, max(0.0, float(surviving_speech_s)) / (4.0 * window_s))


@dataclass(frozen=True, slots=True)
class _JoinedSegment:
    """Same-cluster turns joined across short pauses, for window cutting.

    turns are the constituent VAD turns in time order; their start/end
    points are the pause boundaries window cuts snap to.
    """

    start_s: float
    end_s: float
    turns: tuple[SpeakerTurnData, ...]


@dataclass(frozen=True, slots=True)
class _VoiceWindowBatch:
    """Cut windows plus provenance counters for voiceprints.json."""

    windows: list[_VoiceWindow]
    stats: dict[str, int]


def _join_same_cluster_turns(
    turns: Sequence[SpeakerTurnData], join_gap_s: float
) -> list[_JoinedSegment]:
    """Join same-cluster turns whose gap is at most join_gap_s seconds.

    Overlapping same-cluster turns (negative gap) join too. Materialised
    speaker_turn rows are untouched: joining is a voice-window-layer
    decision, so short backchannel turns survive as events.
    """

    if join_gap_s < 0:
        raise ValueError("voice join gap must be non-negative")
    segments: list[_JoinedSegment] = []
    for turn in sorted(turns, key=lambda item: (item.start_s, item.end_s)):
        if turn.end_s <= turn.start_s:
            continue
        if segments and turn.start_s - segments[-1].end_s <= join_gap_s:
            previous = segments[-1]
            segments[-1] = _JoinedSegment(
                start_s=previous.start_s,
                end_s=max(previous.end_s, float(turn.end_s)),
                turns=previous.turns + (turn,),
            )
        else:
            segments.append(
                _JoinedSegment(
                    start_s=float(turn.start_s),
                    end_s=float(turn.end_s),
                    turns=(turn,),
                )
            )
    return segments


def _segment_window_spans(
    segment: _JoinedSegment, *, window_s: float, min_window_s: float
) -> list[tuple[float, float, bool]]:
    """Cut one joined segment into (start, end, pause_bounded_end) spans.

    Windows target window_s from the previous cut. A cut snaps to the
    nearest constituent turn boundary (a VAD pause) within
    VOICE_WINDOW_SNAP_S of the target when one exists, so windows end at
    pauses instead of mid-word. A remaining tail of at most
    window_s + min_window_s becomes one final pause-bounded window, and
    a shorter tail after a snapped or hard cut is absorbed into the
    current window rather than dropped.
    """

    start_s, end_s = segment.start_s, segment.end_s
    boundaries = sorted(
        {
            point
            for turn in segment.turns
            for point in (float(turn.start_s), float(turn.end_s))
            if start_s < point < end_s
        }
    )
    spans: list[tuple[float, float, bool]] = []
    cursor = start_s
    while cursor < end_s:
        remaining = end_s - cursor
        if remaining <= window_s + min_window_s:
            spans.append((cursor, end_s, True))
            break
        target = cursor + window_s
        snapped = min(
            (
                point
                for point in boundaries
                if point > cursor + min_window_s and abs(point - target) <= VOICE_WINDOW_SNAP_S
            ),
            key=lambda point: (abs(point - target), point),
            default=None,
        )
        window_end = snapped if snapped is not None else target
        pause_bounded = snapped is not None
        if 0.0 < end_s - window_end < min_window_s - 1e-9:
            window_end = end_s
            pause_bounded = True
        spans.append((cursor, window_end, pause_bounded))
        cursor = window_end
    return spans


def _voice_windows_detailed(
    turns: Sequence[SpeakerTurnData],
    *,
    window_s: float,
    min_window_s: float,
    max_windows: int,
    other_turns: Sequence[SpeakerTurnData] = (),
    join_gap_s: float = 0.3,
) -> _VoiceWindowBatch:
    """Join, cut, flag, filter and spread-select voice windows for one cluster.

    Pipeline, in order:

    1. Join same-cluster turns across gaps of at most join_gap_s into
       segments (breath pauses inside one utterance).
    2. Cut windows inside each segment (see _segment_window_spans);
       segments shorter than min_window_s are dropped whole.
    3. Flag a window overlapped when a constituent turn is flagged or it
       shares more than OVERLAP_MIN_S with a turn in other_turns.
       Overlapped windows are kept; pooling weights them down via
       VOICE_OVERLAP_WEIGHT.
    4. Spread-select at most max_windows over the speech timeline:
       each window's coordinate is its start on the concatenated speech
       axis (segment gaps excluded), targets sit at the quantiles
       k / (max_windows - 1), nearest window wins (ties go to the
       earlier window; duplicates collapse, so the result holds up to
       max_windows windows, in time order).

    stats keys: segments, joined_turns (turns absorbed into a segment
    beyond its first), dropped_segments, candidates (pre-spread),
    truncated (candidates shorter than window_s whose end is not a
    pause boundary), pause_bounded_ends, selected.
    """

    if window_s <= 0:
        raise ValueError("voice window length must be positive")
    if max_windows < 1:
        raise ValueError("voice window cap must be at least 1")
    segments = _join_same_cluster_turns(turns, join_gap_s)
    candidates: list[_VoiceWindow] = []
    dropped_segments = 0
    for segment in segments:
        if segment.end_s - segment.start_s < min_window_s - 1e-9:
            dropped_segments += 1
            continue
        for start_s, end_s, pause_bounded in _segment_window_spans(
            segment, window_s=window_s, min_window_s=min_window_s
        ):
            overlap = any(
                turn.overlap and turn.start_s < end_s and turn.end_s > start_s
                for turn in segment.turns
            ) or any(
                other.cluster != segment.turns[0].cluster
                and min(end_s, other.end_s) - max(start_s, other.start_s) > OVERLAP_MIN_S
                for other in other_turns
            )
            candidates.append(
                _VoiceWindow(
                    start_s=start_s,
                    end_s=end_s,
                    overlap=overlap,
                    pause_bounded_end=pause_bounded,
                )
            )
    stats: dict[str, int] = {
        "segments": len(segments),
        "joined_turns": sum(len(segment.turns) - 1 for segment in segments),
        "dropped_segments": dropped_segments,
        "candidates": len(candidates),
        "truncated": sum(
            1
            for window in candidates
            if window.duration_s < window_s - 1e-9 and not window.pause_bounded_end
        ),
        "pause_bounded_ends": sum(1 for window in candidates if window.pause_bounded_end),
        "selected": 0,
    }
    if len(candidates) <= max_windows:
        stats["selected"] = len(candidates)
        return _VoiceWindowBatch(windows=candidates, stats=stats)
    # Speech-timeline coordinates: cumulative duration of preceding windows.
    coordinates: list[float] = []
    cursor_s = 0.0
    for window in candidates:
        coordinates.append(cursor_s)
        cursor_s += max(0.0, window.duration_s)
    total_s = cursor_s
    selected: list[int] = []
    for step in range(max_windows):
        fraction = step / (max_windows - 1) if max_windows > 1 else 0.5
        target = fraction * total_s
        nearest = min(
            range(len(candidates)),
            key=lambda index: (abs(coordinates[index] - target), index),
        )
        if nearest not in selected:
            selected.append(nearest)
    windows = [candidates[index] for index in sorted(selected)]
    stats["selected"] = len(windows)
    return _VoiceWindowBatch(windows=windows, stats=stats)


def _voice_windows(
    turns: Sequence[SpeakerTurnData],
    *,
    window_s: float,
    min_window_s: float,
    max_windows: int,
    other_turns: Sequence[SpeakerTurnData] = (),
    join_gap_s: float = 0.3,
) -> list[_VoiceWindow]:
    """Cut voice windows for one cluster; see _voice_windows_detailed."""

    return _voice_windows_detailed(
        turns,
        window_s=window_s,
        min_window_s=min_window_s,
        max_windows=max_windows,
        other_turns=other_turns,
        join_gap_s=join_gap_s,
    ).windows


def _window_dbfs(samples: np.ndarray, start_s: float, end_s: float, *, sample_rate: int) -> float:
    """RMS level of one window in dBFS (silence floors at 1e-12 RMS)."""

    wave = np.asarray(samples).reshape(-1)
    start = max(0, int(round(start_s * sample_rate)))
    end = min(wave.size, int(round(end_s * sample_rate)))
    if end <= start:
        return 20.0 * math.log10(1e-12)
    segment = wave[start:end].astype(np.float64, copy=False)
    rms = float(np.sqrt(np.mean(np.square(segment))))
    return 20.0 * math.log10(max(rms, 1e-12))


def _apply_crosstalk_gate(
    windows: Sequence[_VoiceWindow],
    own_samples: np.ndarray,
    other_samples: Sequence[np.ndarray],
    gate_db: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> list[_VoiceWindow]:
    """Keep only windows where the own mic dominates every other mic.

    A window survives when ``own_dbfs >= max_other_dbfs + gate_db``, with
    all levels measured at the window's own timestamps. ``gate_db`` follows
    the sign convention documented on
    ``Settings.voice_crosstalk_gate_db``: positive requires the own mic to
    be louder than the loudest competing mic by at least that many dB.
    With no competing samples the gate cannot judge, so every window
    passes (the caller only invokes this with at least one other mic).
    """

    others = [np.asarray(samples) for samples in other_samples]
    if not others:
        return list(windows)
    kept: list[_VoiceWindow] = []
    for window in windows:
        own_dbfs = _window_dbfs(own_samples, window.start_s, window.end_s, sample_rate=sample_rate)
        max_other_dbfs = max(
            _window_dbfs(other, window.start_s, window.end_s, sample_rate=sample_rate)
            for other in others
        )
        if own_dbfs >= max_other_dbfs + gate_db:
            kept.append(window)
    return kept


@dataclass(frozen=True, slots=True)
class _PooledVoice:
    """Result of pooling per-window vectors into one centroid.

    ``unit_vectors`` aligns with the input windows; ``kept_indices`` are
    the windows that survived trimming and contributed to ``vector``.
    ``quality`` combines the weighted mean of the kept windows' quality
    factors (weights are those same factors) with an evidence-amount
    factor over the surviving speech (see :func:`_voice_evidence_factor`),
    clamped to [0, 1]. Pooling weights and centroid math are unchanged;
    only this stored value carries the evidence amount.
    """

    vector: np.ndarray
    quality: float
    kept_indices: tuple[int, ...]
    unit_vectors: tuple[np.ndarray, ...]


def _pool_voice_windows(
    vectors: Sequence[np.ndarray],
    windows: Sequence[_VoiceWindow],
    *,
    window_s: float,
) -> _PooledVoice:
    """Robust trimmed quality-weighted mean of per-window unit vectors.

    Each vector is unit-normalised first (weights are the per-window
    quality factors from :func:`_voice_window_quality`). With at least
    four windows, the ``floor(n / 4)`` windows whose cosine to the
    (re-normalised) component-wise median vector is lowest are trimmed
    (ties drop the earlier window first); a degenerate median (zero norm)
    skips trimming rather than discarding the pool. The surviving weighted
    mean is re-normalised to unit length. ``quality`` is
    ``(Σq² / Σq) * evidence`` clamped to [0, 1], where ``q`` are the
    surviving per-window quality factors and ``evidence`` is
    :func:`_voice_evidence_factor` over the surviving speech duration:
    the weighted-mean factor alone saturates at 1.0 for clean full-length
    windows regardless of how little speech a cluster has, so the stored
    quality must also retain how much evidence backs the centroid (the
    consumption QMF-lite in ``IdentityService`` expects).
    """

    if len(vectors) != len(windows) or not vectors:
        raise ValueError("vectors and windows must be non-empty and aligned")
    units = tuple(_unit_array(vector) for vector in vectors)
    weights = [_voice_window_quality(window, window_s) for window in windows]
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
        # Every kept window scored 0 (e.g. zero-duration at a 0 minimum);
        # fall back to a plain mean so the centroid stays defined.
        mean = np.asarray(np.mean([units[index] for index in kept], axis=0), dtype=np.float32)
        weighted_quality = 0.0
    else:
        mean = np.asarray(
            sum(weights[index] * units[index] for index in kept) / total_weight,
            dtype=np.float32,
        )
        weighted_quality = sum(weights[index] * weights[index] for index in kept) / total_weight
    # Evidence amount: how much speech survived, saturating at four full
    # windows. The centroid/weights above are untouched by this factor.
    surviving_speech_s = sum(max(0.0, windows[index].duration_s) for index in kept)
    quality = weighted_quality * _voice_evidence_factor(surviving_speech_s, window_s)
    mean = (mean / _norm(mean)).astype(np.float32)
    return _PooledVoice(
        vector=mean,
        quality=min(1.0, max(0.0, float(quality))),
        kept_indices=tuple(kept),
        unit_vectors=units,
    )
