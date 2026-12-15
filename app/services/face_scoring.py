"""Pure scoring for faceprints, seeds and auto-assignment.

No database, settings or store access: callers pass embeddings, detection
timestamps, mic intervals and ASD-linked turn tuples in, and get scores out.
That keeps every threshold rule here unit-testable without Postgres and
keeps biometric vectors out of results (only ids, names and scalars leave).

Auto-assign policy, in one place:

- The embedding score (cluster centroid vs enrolled-person centroid cosine)
  and its margin over the runner-up person are the *gate*. Nothing assigns
  without them.
- Mic-timing lift and ASD seat votes are *bounded boosts only*: they may
  lower the effective floor by at most ``MAX_TOTAL_BOOST``, they never waive
  the margin gate, and a cluster far below the floor can never be assigned
  by corroboration alone. ``decide`` below is the whole rule.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from uuid import UUID

from app.services.face_clusters import unit_vector

# Preliminary ASD corroboration floor from the Task 2 sampled-replay
# calibration (tools/calibration/s7e10_asd_calibration.json, floor clamped
# to the 0.35-0.55 brief band). There is deliberately no ASD threshold
# resolver or writer in the app; this constant is corroboration-only and
# must be refitted once full-episode chunked ASD scores exist.
ASD_CORROBORATION_FLOOR = 0.55
ASD_MIN_VOTES = 3
MIC_MAX_BOOST = 0.03
ASD_MAX_BOOST = 0.02
MAX_TOTAL_BOOST = MIC_MAX_BOOST + ASD_MAX_BOOST


@dataclass(frozen=True, slots=True)
class RankedPerson:
    """One enrolled person scored against a cluster centroid."""

    person_id: UUID
    person_name: str
    score: float


def centroid(embeddings: Sequence[Sequence[float] | None]) -> tuple[float, ...] | None:
    """Mean of unit vectors, re-normalised; ``None`` when nothing usable."""
    units = [unit for emb in embeddings if (unit := unit_vector(emb)) is not None]
    if not units:
        return None
    mean = [sum(values) / len(units) for values in zip(*units, strict=True)]
    return unit_vector(mean)


def cosine(left: Sequence[float] | None, right: Sequence[float] | None) -> float | None:
    """Cosine of two vectors (unit-normalised copies), or ``None``."""
    a = unit_vector(left)
    b = unit_vector(right)
    if a is None or b is None or len(a) != len(b):
        return None
    return sum(x * y for x, y in zip(a, b, strict=True))


def rank_persons(
    query: Sequence[float] | None,
    persons: Mapping[UUID, tuple[str, Sequence[float] | None]],
) -> list[RankedPerson]:
    """Score every enrolled person; deterministic score/name/id order."""
    scored: list[tuple[float, str, UUID]] = []
    for person_id, (name, centre) in persons.items():
        score = cosine(query, centre)
        if score is None:
            continue
        scored.append((score, name, person_id))
    scored.sort(key=lambda item: (-item[0], item[1], str(item[2])))
    return [
        RankedPerson(person_id=pid, person_name=name, score=score) for score, name, pid in scored
    ]


def merge_intervals(
    intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sorted, disjoint union of ``[start, end]`` intervals (empty dropped)."""
    ordered = sorted((float(s), float(e)) for s, e in intervals if e > s)
    merged: list[tuple[float, float]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _inside(ts: float, merged: Sequence[tuple[float, float]], starts: Sequence[float]) -> bool:
    index = bisect.bisect_right(starts, ts) - 1
    return index >= 0 and merged[index][0] <= ts < merged[index][1]


def presence_rate(
    samples: Sequence[float], intervals: Sequence[tuple[float, float]]
) -> float | None:
    """Fraction of detection timestamps falling inside the mic intervals."""
    if not samples:
        return None
    merged = merge_intervals(intervals)
    starts = [start for start, _end in merged]
    hits = sum(1 for ts in samples if _inside(float(ts), merged, starts))
    return hits / len(samples)


def mic_lift(
    samples_by_camera: Mapping[str, Sequence[float]],
    baseline_by_camera: Mapping[str, Sequence[float]],
    mic_intervals: Sequence[tuple[float, float]],
) -> float | None:
    """Per-camera normalised mic co-occurrence lift for one cluster/person.

    For each camera the cluster's detection-in-mic rate is compared with
    that camera's pooled baseline rate over every track on the camera, so
    a camera that simply always faces the (hot) microphone cannot inflate
    the score. The per-camera lifts are averaged weighted by detection
    counts. ``None`` when the cluster has no detection timestamps. On
    per-mic-VAD episodes (lav bleed) every mic is hot most of the time and
    lifts collapse towards zero; that is the honest answer, and the boost
    in :func:`corroboration_boosts` then contributes nothing.
    """
    merged = merge_intervals(mic_intervals)
    starts = [start for start, _end in merged]

    def rate(samples: Sequence[float]) -> float:
        return sum(1 for ts in samples if _inside(float(ts), merged, starts)) / len(samples)

    weighted = 0.0
    total = 0
    for camera, samples in samples_by_camera.items():
        if not samples:
            continue
        baseline = baseline_by_camera.get(camera) or []
        base_rate = rate(baseline) if baseline else 0.0
        weighted += (rate(samples) - base_rate) * len(samples)
        total += len(samples)
    if total == 0:
        return None
    return weighted / total


def asd_vote_counts(
    turns: Sequence[tuple[str, UUID | None, float | None]],
    track_ids: set[UUID],
    mic_cluster: str | None,
) -> tuple[int, int, bool]:
    """(votes, linked, available) of ASD seat votes for one mic/person.

    A *linked* turn is a scored turn of the person's mic cluster whose
    winning ASD track belongs to the cluster; a *vote* is a linked turn at
    or above :data:`ASD_CORROBORATION_FLOOR`. ``available`` is False when
    the person has no mic cluster or no scored linked turn exists, so
    callers can tell "ASD said no" from "ASD never spoke".
    """
    if mic_cluster is None:
        return 0, 0, False
    linked = 0
    votes = 0
    for cluster, face_track_id, score in turns:
        if cluster != mic_cluster or face_track_id not in track_ids or score is None:
            continue
        linked += 1
        if score >= ASD_CORROBORATION_FLOOR:
            votes += 1
    return votes, linked, linked > 0


def corroboration_boosts(
    mic_lift_value: float | None, asd_votes: int
) -> tuple[float, float, float]:
    """Bounded floor relief from corroboration: (mic, asd, total), each >= 0."""
    mic_boost = 0.0
    if mic_lift_value is not None and mic_lift_value > 0.0:
        mic_boost = MIC_MAX_BOOST * min(1.0, mic_lift_value)
    asd_boost = ASD_MAX_BOOST if asd_votes >= ASD_MIN_VOTES else 0.0
    total = min(MAX_TOTAL_BOOST, mic_boost + asd_boost)
    return mic_boost, asd_boost, total


def decide(
    score: float, margin: float, floor: float, margin_bar: float, total_boost: float
) -> bool:
    """The auto-assign gate. Corroboration only ever lowers the floor a
    little; the margin gate is never boosted, and the score must always
    clear ``floor - MAX_TOTAL_BOOST`` by construction of the boost cap."""
    if not (math.isfinite(score) and math.isfinite(margin)):
        return False
    boost = max(0.0, min(MAX_TOTAL_BOOST, total_boost))
    return score >= floor - boost and margin >= margin_bar


def fit_floor_margin(
    genuine_scores: Sequence[float],
    impostor_scores: Sequence[float],
    genuine_margins: Sequence[float],
) -> tuple[float, float]:
    """Midpoint fit between labelled genuine and impostor distributions.

    The floor is the midpoint between the worst genuine score and the best
    impostor score; the margin bar is half the worst genuine margin. Both
    distributions must be non-empty: with no genuine example there is
    nothing to fit against, and silently falling back would fabricate a
    bar. Raises ``ValueError`` with the reason.
    """
    genuine = [float(v) for v in genuine_scores if math.isfinite(float(v))]
    impostor = [float(v) for v in impostor_scores if math.isfinite(float(v))]
    margins = [float(v) for v in genuine_margins if math.isfinite(float(v))]
    if not genuine:
        raise ValueError(
            "cannot fit auto-assign thresholds: no genuine labelled examples "
            "(confirm a face cluster and enrol its exemplar first)"
        )
    if not impostor:
        raise ValueError(
            "cannot fit auto-assign thresholds: no impostor examples "
            "(at least two enrolled people are required)"
        )
    if not margins:
        raise ValueError("cannot fit auto-assign thresholds: no genuine margins")
    floor = (min(genuine) + max(impostor)) / 2.0
    margin_bar = min(margins) / 2.0
    return floor, margin_bar


def precision_recall_at_gate(
    genuine_scores: Sequence[float],
    genuine_margins: Sequence[float],
    impostor_scores: Sequence[float],
    floor: float,
    margin_bar: float,
) -> tuple[float, float, bool]:
    """Fit-set precision/recall of the (floor, margin) gate, pair-level.

    A genuine example fires when its score and margin both clear the bar;
    an impostor pair fires when its score clears the floor (impostor
    examples carry no margin of their own, so this is pair-level
    precision, not a cluster-decision precision). ``separable`` is True
    only when every genuine example fires and no impostor does. These
    numbers describe the fit set only; they are not a generalisation
    estimate and must be labelled preliminary wherever they are shown.
    """
    pairs = list(zip(genuine_scores, genuine_margins, strict=True))
    tp = sum(1 for score, margin in pairs if score >= floor and margin >= margin_bar)
    fp = sum(1 for score in impostor_scores if score >= floor)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / len(pairs) if pairs else 0.0
    separable = bool(pairs) and fp == 0 and tp == len(pairs)
    return precision, recall, separable


__all__ = [
    "ASD_CORROBORATION_FLOOR",
    "ASD_MAX_BOOST",
    "ASD_MIN_VOTES",
    "MAX_TOTAL_BOOST",
    "MIC_MAX_BOOST",
    "RankedPerson",
    "asd_vote_counts",
    "centroid",
    "corroboration_boosts",
    "cosine",
    "decide",
    "fit_floor_margin",
    "merge_intervals",
    "mic_lift",
    "precision_recall_at_gate",
    "presence_rate",
    "rank_persons",
]
