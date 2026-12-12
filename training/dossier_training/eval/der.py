"""Frame-based diarization error rate (DER).

Definition
----------

Frames come from :mod:`dossier_training.eval.frames`: frame ``i`` starts at
``i * frame_s`` and a turn is active when ``start_s <= i * frame_s < end_s``.
Let ``R(f)`` be the set of reference speakers active in frame ``f`` and
``H(f)`` the set of (mapped) hypothesis speakers. Each scored frame falls into
exactly one of four buckets:

=====================  =====================================================
bucket                 condition
=====================  =====================================================
correct                ``R(f) != {}``, ``H(f) != {}``, ``R(f) & H(f) != {}``
miss                   ``R(f) != {}``, ``H(f) == {}``
false alarm            ``R(f) == {}``, ``H(f) != {}``
confusion              ``R(f) != {}``, ``H(f) != {}``, ``R(f) & H(f) == {}``
=====================  =====================================================

Frames outside the scoring mask (collar around reference boundaries, and
reference-overlap frames when ``ignore_overlap`` is true) are discarded before
bucketing; see :func:`dossier_training.eval.frames.scoring_mask`.

With ``S`` the frame length in seconds::

    total_reference_s = frame_s * |{f : R(f) != {}}|
    der = (miss_s + false_alarm_s + confusion_s) / total_reference_s

A reference with no speech has ``total_reference_s == 0``; DER is then defined
as ``0.0`` and there is nothing to measure.

Cluster mapping
---------------

A hypothesis cluster must be mapped to a reference person before a frame can
be scored as *correct*. When the caller supplies ``mapping`` (cluster name to
person id or ``None`` for unknown) that mapping is used verbatim. When it is
omitted, a deterministic optimal one-to-one assignment is derived with the
Hungarian algorithm (plain Python, O(n^3); no SciPy dependency).

The assignment cost is the per-speaker co-active **frame count** (equivalently
duration: ``frame_s`` is constant, so it scales every entry and cannot change
the assignment): entry ``(cluster, person)`` of the cost matrix is the number
of frames in which both that cluster and that person are active. Maximising the
sum over an assignment therefore maximises correctly attributed speaker time.
A cluster that is split across two reference people only earns the overlap it
is assigned to, so a second parallel hypothesis is not forgiven by counting
each frame once. The matrix is padded to a square with zeros; an assignment
with zero overlap is discarded. Clusters that receive no assignment keep their
own name and therefore score as confusion or false alarm. The mapping actually
used is returned in :attr:`DerResult.cluster_mapping`.

Worst confusion
---------------

For every scored confusion frame each active hypothesis cluster is credited
with the co-active reference speaker. ``worst_confusion`` is the pair with the
largest credited duration, ties broken by cluster name then reference person.
The report turns that pair into the plan's sentence, for example
``cluster 3 confused with person 1 (12.4 s)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .frames import (
    activity_matrix,
    frame_count,
    labels_for,
    scoring_mask,
)
from .types import EvalInputError, Segment
from .util import round_metric


@dataclass(frozen=True, slots=True)
class ConfusionPair:
    """Worst cluster/person confusion, aggregated over frames."""

    cluster: str
    reference_person: str
    seconds: float

    def as_dict(self) -> dict[str, object]:
        return {
            "cluster": self.cluster,
            "reference_person": self.reference_person,
            "seconds": round_metric(self.seconds),
        }


@dataclass(frozen=True, slots=True)
class DerResult:
    """Output of :func:`compute_der`."""

    der: float
    miss_s: float
    false_alarm_s: float
    confusion_s: float
    correct_s: float
    total_reference_s: float
    frame_s: float
    collar_s: float
    ignore_overlap: bool
    n_frames: int
    scored_frames: int
    cluster_mapping: dict[str, str | None]
    worst_confusion: ConfusionPair | None

    def as_dict(self) -> dict[str, object]:
        return {
            "der": round_metric(self.der),
            "miss_s": round_metric(self.miss_s),
            "false_alarm_s": round_metric(self.false_alarm_s),
            "confusion_s": round_metric(self.confusion_s),
            "correct_s": round_metric(self.correct_s),
            "total_reference_s": round_metric(self.total_reference_s),
            "frame_s": round_metric(self.frame_s),
            "collar_s": round_metric(self.collar_s),
            "ignore_overlap": self.ignore_overlap,
            "n_frames": self.n_frames,
            "scored_frames": self.scored_frames,
            "cluster_mapping": {
                cluster: self.cluster_mapping[cluster]
                for cluster in sorted(self.cluster_mapping)
            },
            "worst_confusion": (
                None if self.worst_confusion is None else self.worst_confusion.as_dict()
            ),
        }


def _hungarian_mapping(
    reference: Sequence[Segment], hypothesis: Sequence[Segment], frame_s: float
) -> dict[str, str | None]:
    """One-to-one cluster/person assignment that maximises co-active time."""

    reference_labels = labels_for(reference)
    hypothesis_labels = labels_for(hypothesis)
    if not reference_labels or not hypothesis_labels:
        return {}
    n_frames = max(
        frame_count(reference, frame_s), frame_count(hypothesis, frame_s)
    )
    reference_matrix = activity_matrix(
        reference, reference_labels, n_frames, frame_s
    ).astype(np.int64)
    hypothesis_matrix = activity_matrix(
        hypothesis, hypothesis_labels, n_frames, frame_s
    ).astype(np.int64)
    # rows are hypothesis clusters, columns are reference people; both are
    # padded to a square by ``_max_assignment``.
    overlaps = hypothesis_matrix.T @ reference_matrix
    rows, columns = _max_assignment(overlaps)
    mapping: dict[str, str | None] = {}
    for row, column in zip(rows, columns, strict=True):
        if row >= len(hypothesis_labels) or column >= len(reference_labels):
            continue
        if int(overlaps[row, column]) <= 0:
            continue
        mapping[hypothesis_labels[row]] = reference_labels[column]
    return mapping


def _max_assignment(weights: np.ndarray) -> tuple[list[int], list[int]]:
    """Maximum-weight assignment for a rectangular matrix.

    Returns ``(rows, columns)`` with one column per row. The matrix is padded to
    a square with zero weight, then the O(n^3) Hungarian algorithm minimises
    ``max_weight - weight``. Pure Python so the training package needs no SciPy.
    """

    matrix = np.asarray(weights, dtype=np.int64)
    if matrix.ndim != 2:
        raise EvalInputError("the assignment matrix must be two-dimensional")
    size = max(matrix.shape[0], matrix.shape[1])
    if size == 0:
        return [], []
    padded = np.zeros((size, size), dtype=np.int64)
    padded[: matrix.shape[0], : matrix.shape[1]] = matrix
    largest = int(padded.max())
    cost = [[largest - int(padded[i, j]) for j in range(size)] for i in range(size)]

    # Hungarian algorithm with potentials (1-indexed bookkeeping).
    infinity = float("inf")
    u: list[float] = [0.0] * (size + 1)
    v: list[float] = [0.0] * (size + 1)
    matched_row = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        matched_row[0] = i
        j0 = 0
        minv = [infinity] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = matched_row[j0]
            delta = infinity
            j1 = 0
            for j in range(1, size + 1):
                if used[j]:
                    continue
                current = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if current < minv[j]:
                    minv[j] = current
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[matched_row[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if matched_row[j0] == 0:
                break
        while True:
            j1 = way[j0]
            matched_row[j0] = matched_row[j1]
            j0 = j1
            if j0 == 0:
                break

    column_of_row = [-1] * size
    for column in range(1, size + 1):
        if matched_row[column]:
            column_of_row[matched_row[column] - 1] = column - 1
    # Drop assignments into the zero padding: they carry no weight.
    rows = [
        row
        for row in range(matrix.shape[0])
        if 0 <= column_of_row[row] < matrix.shape[1]
    ]
    return rows, [column_of_row[row] for row in rows]


def _effective_segments(
    hypothesis: Sequence[Segment], mapping: Mapping[str, str | None]
) -> list[Segment]:
    effective: list[Segment] = []
    for segment in hypothesis:
        person = mapping.get(segment.speaker)
        speaker = person if person is not None else segment.speaker
        effective.append(Segment(segment.start_s, segment.end_s, speaker))
    return effective


def _worst_confusion(
    reference: Sequence[Segment],
    hypothesis: Sequence[Segment],
    confusion_frames: np.ndarray,
    n_frames: int,
    frame_s: float,
) -> ConfusionPair | None:
    reference_labels = labels_for(reference)
    hypothesis_labels = labels_for(hypothesis)
    if not reference_labels or not hypothesis_labels or not confusion_frames.any():
        return None
    selected = confusion_frames
    reference_matrix = activity_matrix(
        reference, reference_labels, n_frames, frame_s
    )[selected].astype(np.int64)
    hypothesis_matrix = activity_matrix(
        hypothesis, hypothesis_labels, n_frames, frame_s
    )[selected].astype(np.int64)
    counts = reference_matrix.T @ hypothesis_matrix
    best_seconds = -1.0
    best_pair: tuple[str, str] | None = None
    for row, person in enumerate(reference_labels):
        for column, cluster in enumerate(hypothesis_labels):
            count = int(counts[row, column])
            if not count:
                continue
            seconds = count * frame_s
            if best_pair is None or seconds > best_seconds or (
                seconds == best_seconds and (cluster, person) < best_pair
            ):
                best_seconds = seconds
                best_pair = (cluster, person)
    if best_pair is None:
        return None
    cluster, person = best_pair
    return ConfusionPair(
        cluster=cluster, reference_person=person, seconds=best_seconds
    )


def compute_der(
    reference: Sequence[Segment],
    hypothesis: Sequence[Segment],
    mapping: Mapping[str, str | None] | None = None,
    *,
    frame_s: float = 0.01,
    collar_s: float = 0.25,
    ignore_overlap: bool = True,
) -> DerResult:
    """Compute frame-based DER for one file.

    ``reference`` carries confirmed person ids in ``Segment.speaker`` and
    ``hypothesis`` carries diarizer cluster names. ``mapping`` optionally names
    the person each cluster is predicted to be; ``None`` derives the optimal
    Hungarian mapping documented in the module docstring. All durations are
    seconds and all frame arithmetic follows the module docstring exactly.
    """

    if not frame_s or frame_s <= 0.0:
        raise EvalInputError("frame_s must be a positive number")
    if collar_s < 0.0:
        raise EvalInputError("collar_s must not be negative")
    n_frames = max(
        frame_count(reference, frame_s), frame_count(hypothesis, frame_s)
    )
    resolved_mapping: dict[str, str | None]
    if mapping is None:
        resolved_mapping = _hungarian_mapping(reference, hypothesis, frame_s)
    else:
        resolved_mapping = {
            cluster: person for cluster, person in mapping.items()
        }

    reference_labels = labels_for(reference)
    effective_hypothesis = _effective_segments(hypothesis, resolved_mapping)
    all_labels = sorted(
        set(reference_labels) | {segment.speaker for segment in effective_hypothesis}
    )
    reference_matrix = activity_matrix(reference, all_labels, n_frames, frame_s)
    hypothesis_matrix = activity_matrix(
        effective_hypothesis, all_labels, n_frames, frame_s
    )

    scored = scoring_mask(reference, n_frames, frame_s, collar_s, ignore_overlap)
    reference_present = reference_matrix.any(axis=1) & scored
    hypothesis_present = hypothesis_matrix.any(axis=1) & scored
    shared = (reference_matrix & hypothesis_matrix).any(axis=1)

    miss_frames = reference_present & ~hypothesis_present
    false_alarm_frames = ~reference_present & hypothesis_present
    correct_frames = reference_present & hypothesis_present & shared
    confusion_frames = reference_present & hypothesis_present & ~shared

    total_reference_s = float(reference_present.sum()) * frame_s
    miss_s = float(miss_frames.sum()) * frame_s
    false_alarm_s = float(false_alarm_frames.sum()) * frame_s
    confusion_s = float(confusion_frames.sum()) * frame_s
    correct_s = float(correct_frames.sum()) * frame_s
    der = (
        (miss_s + false_alarm_s + confusion_s) / total_reference_s
        if total_reference_s > 0.0
        else 0.0
    )

    return DerResult(
        der=der,
        miss_s=miss_s,
        false_alarm_s=false_alarm_s,
        confusion_s=confusion_s,
        correct_s=correct_s,
        total_reference_s=total_reference_s,
        frame_s=frame_s,
        collar_s=collar_s,
        ignore_overlap=ignore_overlap,
        n_frames=n_frames,
        scored_frames=int(scored.sum()),
        cluster_mapping=resolved_mapping,
        worst_confusion=_worst_confusion(
            reference, hypothesis, confusion_frames, n_frames, frame_s
        ),
    )
