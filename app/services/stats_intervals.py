"""Pure interval rules for speaking/overlap statistics.

Extracted verbatim from app.services.stats: union, intersection,
gap-joining and the interruption, backchannel and latency rules.
"""

from __future__ import annotations

import bisect
import math
import statistics
from uuid import UUID

from app.services.speaker_evidence import merge_intervals

# Same-speaker fragments separated by at most this gap are one utterance
# for event counting (the Task 4 voice-window join precedent). Speaking
# seconds still use the raw resolved-turn union.
SEGMENT_JOIN_GAP_S = 0.3
# Intersections shorter than this are turn-transition micro-overlaps, not
# talk-over events.
MIN_OVERLAP_EVENT_S = 0.3
# Interruption: the interrupted speaker must stop within this long after
# the interrupter's onset, and the interrupter must continue at least
# INTERRUPT_MIN_CONTINUE_S past the interrupted speaker's end.
INTERRUPT_GRACE_S = 1.0
INTERRUPT_MIN_CONTINUE_S = 1.0
# Backchannels are short overlapping turns under this duration.
BACKCHANNEL_MAX_S = 1.0

Interval = tuple[float, float]


# ---------------------------------------------------------------------------
# Pure interval rules
# ---------------------------------------------------------------------------


def union_seconds(intervals: list[Interval]) -> float:
    """Total seconds covered by the union of intervals."""

    return sum(end - start for start, end in merge_intervals(intervals))


def clip_intervals(intervals: list[Interval], lo: float, hi: float) -> list[Interval]:
    """Intervals clipped to [lo, hi], dropping empty results."""

    clipped: list[Interval] = []
    for start, end in intervals:
        s = max(lo, float(start))
        e = min(hi, float(end))
        if e > s:
            clipped.append((s, e))
        elif e == s and end > start:
            # A boundary-touching interval keeps no duration; skip it.
            continue
    return clipped


def join_segments(intervals: list[Interval], gap_s: float) -> list[Interval]:
    """Merge intervals separated by at most gap_s (utterance segments)."""

    clean = sorted(
        (float(s), float(e))
        for s, e in intervals
        if math.isfinite(float(s)) and math.isfinite(float(e)) and float(e) > float(s)
    )
    merged: list[Interval] = []
    for start, end in clean:
        if merged and start <= merged[-1][1] + gap_s:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def intersection_intervals(left: list[Interval], right: list[Interval]) -> list[Interval]:
    """Merged intersections of two sorted disjoint interval lists."""

    result: list[Interval] = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if end > start:
            if result and start <= result[-1][1]:
                result[-1] = (result[-1][0], max(result[-1][1], end))
            else:
                result.append((start, end))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return result


def intersection_seconds(left: list[Interval], right: list[Interval]) -> float:
    """Seconds covered by both interval lists (each already union-merged)."""

    return sum(
        end - start
        for start, end in intersection_intervals(merge_intervals(left), merge_intervals(right))
    )


def overlapped_seconds(unions_by_person: dict[UUID, list[Interval]]) -> float:
    """Seconds at least two people's raw speaking unions overlap.

    Raw unions only: gap-joined segments would fill same-speaker gaps
    (<= SEGMENT_JOIN_GAP_S) and manufacture overlap seconds across a
    gap where nobody was speaking. A stretch of >=2-way activity
    counts only when it lasts at least MIN_OVERLAP_EVENT_S, matching
    the pairwise-seconds rule below, so sub-0.3 s brushes never enter
    the headline either.
    """

    events: list[tuple[float, int]] = []
    for union in unions_by_person.values():
        for start, end in union:
            events.append((start, 1))
            events.append((end, -1))
    if not events:
        return 0.0
    events.sort()
    stretches: list[Interval] = []
    active = 0
    previous: float | None = None
    index = 0
    while index < len(events):
        moment = events[index][0]
        if previous is not None and moment > previous and active >= 2:
            if stretches and stretches[-1][1] == previous:
                stretches[-1] = (stretches[-1][0], moment)
            else:
                stretches.append((previous, moment))
        # Apply every event at this moment (ends sort before starts).
        while index < len(events) and events[index][0] == moment:
            active += events[index][1]
            index += 1
        previous = moment
    return sum(end - start for start, end in stretches if end - start >= MIN_OVERLAP_EVENT_S)


def pairwise_overlap(
    unions_by_person: dict[UUID, list[Interval]],
    segments_by_person: dict[UUID, list[Interval]],
) -> dict[tuple[UUID, UUID], tuple[float, int]]:
    """Ordered-pair (seconds, directional onset events) per pair.

    Seconds come from the raw speaking unions: intersection intervals
    of the two unions (at or above MIN_OVERLAP_EVENT_S) summed, and
    symmetric across directions. Gap-joined segments never contribute
    seconds. Events come from the gap-joined segments: an onset event
    counts for (A over B) when an A segment starts at a counted
    joined-segment intersection start (A joined, or both started
    together).
    """

    result: dict[tuple[UUID, UUID], tuple[float, int]] = {}
    ids = list(segments_by_person)
    for pos, first in enumerate(ids):
        first_starts = {start for start, _end in segments_by_person[first]}
        for second in ids[pos + 1 :]:
            second_starts = {start for start, _end in segments_by_person[second]}
            raw_counted = [
                (s, e)
                for s, e in intersection_intervals(
                    unions_by_person.get(first, []),
                    unions_by_person.get(second, []),
                )
                if e - s >= MIN_OVERLAP_EVENT_S
            ]
            seconds = sum(e - s for s, e in raw_counted)
            counted = [
                (s, e)
                for s, e in intersection_intervals(
                    segments_by_person[first], segments_by_person[second]
                )
                if e - s >= MIN_OVERLAP_EVENT_S
            ]
            first_events = sum(1 for s, _e in counted if s in first_starts)
            second_events = sum(1 for s, _e in counted if s in second_starts)
            result[(first, second)] = (seconds, first_events)
            result[(second, first)] = (seconds, second_events)
    return result


def _covering(segments: list[Interval], starts: list[float], moment: float) -> Interval | None:
    """The segment covering moment (start <= moment < end), if any."""

    index = bisect.bisect_right(starts, moment) - 1
    if index < 0:
        return None
    segment = segments[index]
    return segment if segment[1] > moment else None


def interruption_counts(
    segments_by_person: dict[UUID, list[Interval]],
) -> dict[UUID, tuple[int, int]]:
    """Per interrupter (B): (attempts, successful) onset counts.

    An attempt is a B segment onset while A's segment is active (per
    (B segment, A person) pair; one onset against four active bleed
    segments counts four attempts, so attempts are an upper bound,
    not a conversation count). It succeeds only when all of: the
    actual overlap between B's onset and A's active stretch lasts at
    least MIN_OVERLAP_EVENT_S (A does not stop within 0.3 s of the
    onset), A stops within INTERRUPT_GRACE_S of the onset, and B
    continues at least INTERRUPT_MIN_CONTINUE_S past A's end.
    """

    starts = {pid: [start for start, _end in segs] for pid, segs in segments_by_person.items()}
    counts: dict[UUID, tuple[int, int]] = {pid: (0, 0) for pid in segments_by_person}
    for interrupter, own in segments_by_person.items():
        attempts = 0
        successes = 0
        for b_start, b_end in own:
            for other, other_segs in segments_by_person.items():
                if other == interrupter:
                    continue
                covering = _covering(other_segs, starts[other], b_start)
                if covering is None:
                    continue
                attempts += 1
                a_end = covering[1]
                if (
                    a_end - b_start >= MIN_OVERLAP_EVENT_S
                    and a_end - b_start <= INTERRUPT_GRACE_S
                    and b_end - a_end >= INTERRUPT_MIN_CONTINUE_S
                ):
                    successes += 1
        counts[interrupter] = (attempts, successes)
    return counts


def backchannel_counts(
    segments_by_person: dict[UUID, list[Interval]],
) -> dict[UUID, int]:
    """Per person: short segments inside another person's ongoing segment.

    A segment counts when it is shorter than BACKCHANNEL_MAX_S and some
    other person's segment is active at its start and still active at
    its end (the other speaker keeps the floor throughout).
    """

    starts = {pid: [start for start, _end in segs] for pid, segs in segments_by_person.items()}
    counts: dict[UUID, int] = {pid: 0 for pid in segments_by_person}
    for pid, own in segments_by_person.items():
        total = 0
        for start, end in own:
            if end - start >= BACKCHANNEL_MAX_S:
                continue
            for other, other_segs in segments_by_person.items():
                if other == pid:
                    continue
                covering = _covering(other_segs, starts[other], start)
                if covering is not None and covering[1] > end:
                    total += 1
                    break
        counts[pid] = total
    return counts


def response_latencies(
    sequence: list[tuple[float, float, UUID]],
) -> list[float]:
    """Gaps between consecutive different-person segments (floor changes).

    ``sequence`` is (start, end, person_id) in start order. Only
    non-negative gaps count; overlapping onsets are talk-over, not a
    response.
    """

    gaps: list[float] = []
    for (_prev_start, prev_end, prev_pid), (next_start, _next_end, next_pid) in zip(
        sequence, sequence[1:], strict=False
    ):
        if next_pid == prev_pid:
            continue
        gap = next_start - prev_end
        if gap >= 0:
            gaps.append(gap)
    return gaps


def longest_pause(merged_union: list[Interval]) -> float:
    """Largest internal gap of a merged speech union (0 when none)."""

    longest = 0.0
    for (_s1, end1), (start2, _e2) in zip(merged_union, merged_union[1:], strict=False):
        longest = max(longest, start2 - end1)
    return longest


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def _pct(part: float, whole: float) -> float:
    return (100.0 * part / whole) if whole > 0 else 0.0
