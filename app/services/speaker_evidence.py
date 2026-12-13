"""Pure scoring and precedence rules for person-resolved speaker turns.

No database, settings or store access: callers pass turn intervals,
enrolled voiceprints, stored voice windows, face-track intervals and the
materialised ASD score in, and get candidate assessments out. Keeping the
rules pure makes the precedence chain unit-testable without Postgres and
keeps biometric vectors out of every result (only ids, names and scalars
leave these functions).

Resolution precedence (first accepted candidate wins):

1. ``manual`` -- an operator override row; auto-resolution never
   overwrites it.
2. ``mic`` -- the turn's cluster is a confirmed mic match. Near-certain.
3. ``voiceprint`` -- the turn's pooled stored voice windows score at or
   above the match floor against the nearest enrolled person, with a
   margin over the runner-up. Below either gate the assessment abstains:
   voiceprint discrimination on bleed-heavy windows measured near chance
   (Task 4: EER 45%), so a coin-flip nearest neighbour must never be
   force-assigned.
4. ``face_voice`` -- face tracks assigned to a person overlap the turn
   interval. Scored by per-camera overlap fraction; corroboration-grade
   only. Face-track intervals on long recordings cover most of the
   episode for every person, so a top score shared with a runner-up
   abstains rather than guessing.
5. ``asd`` -- the turn's materialised top-track ASD score (fused by
   Task 2 from chunked entries that carry timestamps; legacy
   timestampless entries are excluded there) is at or above the
   preliminary 0.55 floor and the winning track is assigned to a person.
6. Otherwise the turn is unattributed. The deciding evidence row records
   every attempted kind's candidate and score in its detail, so "why
   unattributed" is answerable without inventing a person.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from app.services.face_clusters import unit_vector
from app.services.face_scoring import ASD_CORROBORATION_FLOOR

MIC_CONFIDENCE = 0.99
MANUAL_CONFIDENCE = 1.0
FACE_VOICE_MIN_FRACTION = 0.5
UNATTRIBUTED_KIND = "unattributed"
EVIDENCE_KINDS = (
    "mic",
    "voiceprint",
    "face_voice",
    "asd",
    "manual",
    UNATTRIBUTED_KIND,
)
# Precedence order, best first. ``unattributed`` is the absence of a win,
# never an attempt.
PRECEDENCE = ("manual", "mic", "voiceprint", "face_voice", "asd")
# Inherited from TranscribeService.speaker_for: a turn only labels a
# segment when it covers at least half of it.
SEGMENT_COVERAGE = 0.5
UNKNOWN_SPEAKER = "Unknown speaker"


@dataclass(frozen=True, slots=True)
class CandidateAssessment:
    """One kind's best candidate for a turn, accepted or abstaining."""

    kind: str
    person_id: UUID | None
    person_name: str | None
    score: float | None
    accepted: bool
    detail: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TurnDecision:
    """The precedence outcome for one turn.

    ``attempts`` holds every candidate tried in precedence order up to
    and including the winner (or all of them when unattributed), so the
    evidence trail can store losing attempts next to the deciding row.
    """

    kind: str
    person_id: UUID | None
    person_name: str | None
    confidence: float | None
    score: float | None
    attempts: tuple[CandidateAssessment, ...]


@dataclass(frozen=True, slots=True)
class ResolvedTurnRef:
    """A turn reduced to what segment attribution needs."""

    cluster: str
    start_s: float
    end_s: float
    person_id: UUID | None = None
    person_name: str | None = None
    confidence: float | None = None
    kind: str | None = None


@dataclass(frozen=True, slots=True)
class SegmentAttribution:
    """Person attribution for one transcript segment (never blank label)."""

    person_id: UUID | None
    person_name: str | None
    confidence: float | None
    kind: str | None
    speaker_label: str
    tie: bool


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def cosine(
    left: Sequence[float] | None, right: Sequence[float] | None
) -> float | None:
    """Cosine similarity, or None for missing/mismatched/non-finite inputs."""

    a = unit_vector(left)
    b = unit_vector(right)
    if a is None or b is None or len(a) != len(b):
        return None
    return float(sum(x * y for x, y in zip(a, b, strict=True)))


def pool_window_vectors(
    windows: Sequence[tuple[Sequence[float], float]],
) -> tuple[float, ...] | None:
    """Quality-weighted mean of unit-normalised window vectors, renormalised."""

    total_weight = 0.0
    pooled: list[float] | None = None
    for vector, quality in windows:
        unit = unit_vector(vector)
        if unit is None:
            continue
        weight = float(quality) if math.isfinite(float(quality)) else 0.0
        weight = max(0.0, weight)
        if pooled is None:
            pooled = [0.0] * len(unit)
        if len(unit) != len(pooled):
            continue
        total_weight += weight
        for index, value in enumerate(unit):
            pooled[index] += weight * value
    if pooled is None or total_weight <= 0:
        return None
    return unit_vector(pooled)


def voiceprint_assessment(
    windows: Sequence[tuple[Sequence[float], float]],
    enrolled: Mapping[UUID, tuple[str, Sequence[float], str]],
    *,
    floor: float,
    margin_bar: float,
    threshold_source: str,
) -> CandidateAssessment | None:
    """Nearest enrolled person by pooled-window cosine, margin-gated.

    ``enrolled`` maps person_id to (name, embedding, voiceprint model).
    Returns None when there is no usable window evidence or nobody is
    enrolled -- the caller records that absence in the deciding detail.
    """

    pooled = pool_window_vectors(windows)
    if pooled is None or not enrolled:
        return None
    scored: list[tuple[UUID, str, str, float]] = []
    for person_id, (name, embedding, model) in enrolled.items():
        score = cosine(pooled, embedding)
        if score is None:
            continue
        scored.append((person_id, name, model, score))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[3], item[1], str(item[0])))
    top_id, top_name, top_model, top_score = scored[0]
    runner = scored[1] if len(scored) > 1 else None
    # With a single enrolled person there is no runner-up to margin
    # against; the floor alone gates, and the margin reads as the score.
    margin = top_score - runner[3] if runner is not None else top_score
    accepted = top_score >= floor and margin >= margin_bar
    detail: dict[str, Any] = {
        "outcome": "accepted"
        if accepted
        else ("below_floor" if top_score < floor else "below_margin"),
        "floor": float(floor),
        "margin_bar": float(margin_bar),
        "margin": float(margin),
        "threshold_source": threshold_source,
        "model": top_model,
        "window_count": len(windows),
        "runner_up": None
        if runner is None
        else {
            "person_id": str(runner[0]),
            "person_name": runner[1],
            "score": float(runner[3]),
        },
    }
    return CandidateAssessment(
        kind="voiceprint",
        person_id=top_id,
        person_name=top_name,
        score=float(top_score),
        accepted=accepted,
        detail=detail,
    )


def merge_intervals(
    intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sorted, disjoint union of finite intervals with end >= start."""

    clean = sorted(
        (float(s), float(e))
        for s, e in intervals
        if math.isfinite(float(s)) and math.isfinite(float(e)) and float(e) >= float(s)
    )
    merged: list[tuple[float, float]] = []
    for start, end in clean:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def face_voice_fractions(
    turn_start_s: float,
    turn_end_s: float,
    tracks: Sequence[tuple[UUID, str, float, float]],
) -> dict[UUID, dict[str, float]]:
    """Per (person, camera) fraction of the turn covered by assigned tracks.

    ``tracks`` is (person_id, camera_key, start_s, end_s) for tracks whose
    cluster is assigned to that person. Overlapping tracks of one person
    on one camera union instead of double-counting.
    """

    duration = float(turn_end_s) - float(turn_start_s)
    if duration <= 0 or not math.isfinite(duration):
        return {}
    grouped: dict[tuple[UUID, str], list[tuple[float, float]]] = {}
    for person_id, camera_key, start_s, end_s in tracks:
        clipped = (max(float(start_s), float(turn_start_s)), min(float(end_s), turn_end_s))
        if clipped[1] < clipped[0]:
            continue
        grouped.setdefault((person_id, str(camera_key)), []).append(clipped)
    fractions: dict[UUID, dict[str, float]] = {}
    for (person_id, camera_key), intervals in grouped.items():
        covered = sum(end - start for start, end in merge_intervals(intervals))
        fractions.setdefault(person_id, {})[camera_key] = _clip01(covered / duration)
    return fractions


def face_voice_assessment(
    fractions: Mapping[UUID, Mapping[str, float]],
    names: Mapping[UUID, str],
) -> CandidateAssessment | None:
    """Best per-camera overlap fraction, accepted only when unique on top.

    A person's score is their best single-camera fraction. The winner
    needs that fraction at or above FACE_VOICE_MIN_FRACTION and strictly
    above the runner-up -- interval overlap is saturated on long
    recordings (every assigned track covers almost every turn), and a
    shared top score is no evidence at all.
    """

    if not fractions:
        return None
    scored: list[tuple[UUID, str, float]] = []
    for person_id, cameras in fractions.items():
        if not cameras:
            continue
        best = max(float(value) for value in cameras.values())
        scored.append((person_id, names.get(person_id, ""), best))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[2], item[1], str(item[0])))
    top_id, top_name, top_score = scored[0]
    runner = scored[1] if len(scored) > 1 else None
    accepted = top_score >= FACE_VOICE_MIN_FRACTION and (
        runner is None or top_score > runner[2]
    )
    detail: dict[str, Any] = {
        "outcome": "accepted"
        if accepted
        else ("below_fraction" if top_score < FACE_VOICE_MIN_FRACTION else "tie"),
        "min_fraction": FACE_VOICE_MIN_FRACTION,
        "per_camera": {
            str(person_id): {camera: float(value) for camera, value in cameras.items()}
            for person_id, cameras in fractions.items()
        },
        "runner_up": None
        if runner is None
        else {
            "person_id": str(runner[0]),
            "person_name": runner[1],
            "score": float(runner[2]),
        },
    }
    return CandidateAssessment(
        kind="face_voice",
        person_id=top_id,
        person_name=top_name or None,
        score=float(top_score),
        accepted=accepted,
        detail=detail,
    )


def asd_assessment(
    score: float | None,
    person_id: UUID | None,
    person_name: str | None,
    *,
    floor: float = ASD_CORROBORATION_FLOOR,
) -> CandidateAssessment | None:
    """Materialised top-track ASD score against the preliminary floor."""

    if score is None or not math.isfinite(float(score)):
        return None
    if person_id is None:
        return CandidateAssessment(
            kind="asd",
            person_id=None,
            person_name=None,
            score=float(score),
            accepted=False,
            detail={"outcome": "track_unassigned", "floor": float(floor)},
        )
    accepted = float(score) >= floor
    return CandidateAssessment(
        kind="asd",
        person_id=person_id,
        person_name=person_name,
        score=float(score),
        accepted=accepted,
        detail={
            "outcome": "accepted" if accepted else "below_floor",
            "floor": float(floor),
        },
    )


def mic_assessment(person_id: UUID, person_name: str | None) -> CandidateAssessment:
    """A confirmed mic match: near-certain by construction."""

    return CandidateAssessment(
        kind="mic",
        person_id=person_id,
        person_name=person_name,
        score=MIC_CONFIDENCE,
        accepted=True,
        detail={"outcome": "accepted", "basis": "confirmed mic match"},
    )


def manual_assessment(person_id: UUID, person_name: str | None) -> CandidateAssessment:
    """An operator override: always wins, never scored against a gate."""

    return CandidateAssessment(
        kind="manual",
        person_id=person_id,
        person_name=person_name,
        score=MANUAL_CONFIDENCE,
        accepted=True,
        detail={"outcome": "accepted", "basis": "operator override"},
    )


def _confidence_for(assessment: CandidateAssessment) -> float:
    if assessment.kind == "manual":
        return MANUAL_CONFIDENCE
    if assessment.kind == "mic":
        return MIC_CONFIDENCE
    if assessment.score is None:
        return 0.0
    return _clip01(float(assessment.score))


def decide_turn(
    *,
    manual: CandidateAssessment | None = None,
    mic: CandidateAssessment | None = None,
    voiceprint: CandidateAssessment | None = None,
    face_voice: CandidateAssessment | None = None,
    asd: CandidateAssessment | None = None,
) -> TurnDecision:
    """Apply the precedence chain; the first accepted attempt decides."""

    ordered = [item for item in (manual, mic, voiceprint, face_voice, asd) if item is not None]
    tried: list[CandidateAssessment] = []
    for assessment in ordered:
        tried.append(assessment)
        if assessment.accepted and assessment.person_id is not None:
            return TurnDecision(
                kind=assessment.kind,
                person_id=assessment.person_id,
                person_name=assessment.person_name,
                confidence=_confidence_for(assessment),
                score=assessment.score,
                attempts=tuple(tried),
            )
    return TurnDecision(
        kind=UNATTRIBUTED_KIND,
        person_id=None,
        person_name=None,
        confidence=None,
        score=None,
        attempts=tuple(tried),
    )


def _overlap_s(
    seg_start: float, seg_end: float, turn: ResolvedTurnRef
) -> float:
    if seg_end > seg_start:
        return max(
            0.0,
            min(seg_end, float(turn.end_s)) - max(seg_start, float(turn.start_s)),
        )
    return 1.0 if float(turn.start_s) <= seg_start <= float(turn.end_s) else 0.0


def segment_attribution(
    start_s: float,
    end_s: float,
    turns: Sequence[ResolvedTurnRef],
    stored_speaker: str | None = None,
) -> SegmentAttribution:
    """Attribute one transcript segment to a person by turn overlap.

    Rule (stated deliberately): each person's overlap is their *union*
    overlap -- the wall-clock duration of the segment covered by at
    least one of their resolved turns (overlapping turns of one person
    union instead of double-counting). The person with the largest
    union ("majority" overlap) wins, but only when that union covers at
    least SEGMENT_COVERAGE (50%) of the segment -- the same gate
    TranscribeService.speaker_for applies to clusters, so a stray
    overlap in a pause never attributes speech. Ties in union overlap
    are common under concurrent mic bleed (every lav's turns cover the
    whole segment, so unions saturate at the segment duration) and are
    broken by evidence, never by name alone: longest single covering
    turn first (the producer's own criterion), then earliest turn start;
    person name is only the deterministic last resort.

    Gate and dilution are orthogonal: the 50% gate tests the winner's
    *absolute* union coverage, while confidence measures the winner's
    *share* of all competing overlap mass -- winner union divided by
    (the sum of every person's union overlap plus the union overlap of
    unattributed competing turns). A saturated five-way bleed segment
    therefore still attributes (winner union = 100% passes the gate) at
    plurality-share confidence (~1/5), while a segment whose best person
    covers under half never attributes however large that share is.
    Confidence is otherwise the overlap-weighted mean of the winning
    turns' resolution confidences.
    The speaker label is the person name when attributed; otherwise the
    stored producer label, else the cluster with the longest overlap,
    else UNKNOWN_SPEAKER -- never blank once resolution has run.
    """

    start_s = float(start_s)
    end_s = float(end_s)
    duration = end_s - start_s
    per_person_intervals: dict[tuple[UUID, str], list[tuple[float, float]]] = {}
    per_person_sum: dict[tuple[UUID, str], float] = {}
    unattributed_intervals: list[tuple[float, float]] = []
    per_person_single: dict[tuple[UUID, str], float] = {}
    per_person_earliest: dict[tuple[UUID, str], float] = {}
    weighted_conf: dict[tuple[UUID, str], float] = {}
    per_kind: dict[tuple[UUID, str], dict[str, float]] = {}
    best_cluster: tuple[float, float, str] | None = None
    for turn in turns:
        overlap = _overlap_s(start_s, end_s, turn)
        if overlap <= 0:
            continue
        candidate = (overlap, float(turn.start_s), turn.cluster)
        if best_cluster is None or _cluster_ranks_before(candidate, best_cluster):
            best_cluster = candidate
        if duration > 0:
            clipped = (
                max(start_s, float(turn.start_s)),
                min(end_s, float(turn.end_s)),
            )
        else:
            clipped = (0.0, 1.0)
        if turn.person_id is None or turn.person_name is None:
            # Unattributed competing turns dilute confidence (below)
            # instead of being skipped: their union mass joins the
            # denominator even though they name nobody.
            unattributed_intervals.append(clipped)
            continue
        key = (turn.person_id, turn.person_name)
        per_person_intervals.setdefault(key, []).append(clipped)
        per_person_sum[key] = per_person_sum.get(key, 0.0) + overlap
        per_person_single[key] = max(per_person_single.get(key, 0.0), overlap)
        per_person_earliest[key] = min(
            per_person_earliest.get(key, float("inf")), float(turn.start_s)
        )
        weighted_conf[key] = weighted_conf.get(key, 0.0) + overlap * _clip01(
            float(turn.confidence or 0.0)
        )
        kinds = per_kind.setdefault(key, {})
        if turn.kind:
            kinds[turn.kind] = kinds.get(turn.kind, 0.0) + overlap
    per_person: dict[tuple[UUID, str], float] = {
        key: sum(end - start for start, end in merge_intervals(intervals))
        for key, intervals in per_person_intervals.items()
    }
    unattributed_mass = sum(
        end - start for start, end in merge_intervals(unattributed_intervals)
    )
    fallback = stored_speaker or (best_cluster[2] if best_cluster else None) or UNKNOWN_SPEAKER
    if not per_person:
        return SegmentAttribution(None, None, None, None, fallback, False)
    ranked = sorted(
        per_person.items(),
        key=lambda item: (
            -item[1],
            -per_person_single[item[0]],
            per_person_earliest[item[0]],
            item[0][1],
            str(item[0][0]),
        ),
    )
    (winner_id, winner_name), winner_overlap = ranked[0]
    runner_overlap = ranked[1][1] if len(ranked) > 1 else 0.0
    tie = runner_overlap > 0 and abs(winner_overlap - runner_overlap) <= 1e-9
    covers = winner_overlap > 0 if duration <= 0 else winner_overlap >= SEGMENT_COVERAGE * duration
    if not covers:
        return SegmentAttribution(None, None, None, None, fallback, tie)
    mean_confidence = weighted_conf[(winner_id, winner_name)] / per_person_sum[
        (winner_id, winner_name)
    ]
    competing_mass = sum(per_person.values()) + unattributed_mass
    ambiguity = winner_overlap / competing_mass if competing_mass > 0 else 1.0
    confidence = _clip01(mean_confidence * ambiguity)
    kinds = per_kind.get((winner_id, winner_name), {})
    kind = max(kinds.items(), key=lambda item: (item[1], item[0]))[0] if kinds else None
    return SegmentAttribution(
        person_id=winner_id,
        person_name=winner_name,
        confidence=confidence,
        kind=kind,
        speaker_label=winner_name,
        tie=tie,
    )

def _cluster_ranks_before(
    candidate: tuple[float, float, str], best: tuple[float, float, str]
) -> bool:
    """More overlap wins, then the earlier turn, then the first cluster."""

    if candidate[0] != best[0]:
        return candidate[0] > best[0]
    if candidate[1] != best[1]:
        return candidate[1] < best[1]
    return candidate[2] < best[2]


def attribute_segments(
    segments: Sequence[tuple[float, float]],
    turns: Sequence[ResolvedTurnRef],
    stored_speakers: Sequence[str | None] | None = None,
) -> list[SegmentAttribution]:
    """Attribute every segment in input order with a sweep over turns.

    Turns are added to the active set as segments advance in time, so the
    cost stays near O(segments x concurrent turns) instead of the
    quadratic segments x turns scan overlapping mic VAD would need.
    """

    speakers: Sequence[str | None] = stored_speakers or [None] * len(segments)
    ordered_turns = sorted(
        turns, key=lambda turn: (float(turn.start_s), float(turn.end_s), turn.cluster)
    )
    order = sorted(
        range(len(segments)),
        key=lambda index: (float(segments[index][0]), float(segments[index][1]), index),
    )
    results: list[SegmentAttribution | None] = [None] * len(segments)
    active: list[ResolvedTurnRef] = []
    cursor = 0
    for index in order:
        start_s, end_s = float(segments[index][0]), float(segments[index][1])
        while cursor < len(ordered_turns) and float(ordered_turns[cursor].start_s) <= max(
            start_s, end_s
        ):
            active.append(ordered_turns[cursor])
            cursor += 1
        active = [turn for turn in active if float(turn.end_s) >= start_s]
        results[index] = segment_attribution(
            start_s, end_s, active, speakers[index] if index < len(speakers) else None
        )
    return [result for result in results if result is not None]


__all__ = [
    "ASD_CORROBORATION_FLOOR",
    "EVIDENCE_KINDS",
    "FACE_VOICE_MIN_FRACTION",
    "MANUAL_CONFIDENCE",
    "MIC_CONFIDENCE",
    "PRECEDENCE",
    "SEGMENT_COVERAGE",
    "UNATTRIBUTED_KIND",
    "UNKNOWN_SPEAKER",
    "CandidateAssessment",
    "ResolvedTurnRef",
    "SegmentAttribution",
    "TurnDecision",
    "asd_assessment",
    "attribute_segments",
    "cosine",
    "decide_turn",
    "face_voice_assessment",
    "face_voice_fractions",
    "manual_assessment",
    "merge_intervals",
    "mic_assessment",
    "pool_window_vectors",
    "segment_attribution",
    "voiceprint_assessment",
]