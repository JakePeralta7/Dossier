"""Frame-based speaker identification metrics.

Task
----

Diarization asks *who spoke when*; identification asks whether the predicted
roster name is right. The reference RTTM carries confirmed person ids, the
hypothesis RTTM carries cluster names, and a cluster-to-person mapping says
what the system predicted. A cluster mapped to ``None`` (or missing from an
explicit mapping) is an **unknown** prediction.

Counting
--------

The same frame grid as DER is used (:mod:`dossier_training.eval.frames`), but
identification does not apply collars: it is a labelling metric over the whole
timeline. Frames with two or more active reference speakers are ambiguous and
are skipped. For every remaining frame with exactly one reference person
``r`` and a set ``P`` of predicted persons (unknowns removed):

* ``r in P``: true positive for ``r``; every other person in ``P`` is a false
  positive.
* ``P == {}``: false negative ("missed").
* ``r not in P`` and ``P != {}``: false negative for ``r`` and a false
  positive for each predicted person ("wrong name").

Frames with no reference speech still count: each predicted person is a false
positive, and an unknown prediction contributes to the unknown rate.

For each person::

    precision = TP / (TP + FP)
    recall    = TP / (TP + FN)
    F1        = 2 * precision * recall / (precision + recall)

with ``0.0`` for any zero denominator. Micro scores sum TP/FP/FN over the union
of reference people and predicted people. Macro scores are the unweighted mean
of the per-person scores over people with reference support (``TP + FN > 0``);
predicted-only people appear in the per-speaker table and in the micro sums but
do not drag macro recall.

Additional diagnostics:

* ``unknown_rate`` = unknown predicted frames / predicted frames (both counted
  over unambiguous frames). A system that refuses to name anyone has recall 0
  and unknown rate 1.
* ``missed_s`` is reference speech with no prediction at all; ``wrong_name_s``
  is reference speech with a prediction that does not include the right person.
  The report keeps them separate because a wrong name is worse than a miss.
* ``jer`` (Jaccard Error Rate) matches every reference person with the predicted
  person that maximises frame intersection-over-union and averages
  ``1 - Jaccard`` over reference people: a diarization-aware score that does not
  reward splitting one person into many clusters.
* ``worst_confusion`` is the ``(cluster, predicted person, reference person)``
  triple with the largest wrong-name duration. The report renders it as
  ``cluster 3 confused with person 1 (12.4 s)``.

Collar
------

DER applies a 0.25 s collar around reference boundaries (see
:mod:`dossier_training.eval.der`); identification deliberately does not. The
two are reported side by side, never summed: identification measures how much
speech is named correctly over the whole timeline, DER measures diarization
including boundary placement. Applying the DER collar here would hide exactly
the boundary mistakes identification is meant to expose.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .frames import activity_matrix, frame_count, labels_for
from .types import EvalInputError, Segment
from .util import prf, round_metric


@dataclass(frozen=True, slots=True)
class ScoreSummary:
    """Precision/recall/F1 for a person or an aggregate."""

    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict[str, float]:
        return {
            "precision": round_metric(self.precision),
            "recall": round_metric(self.recall),
            "f1": round_metric(self.f1),
        }


@dataclass(frozen=True, slots=True)
class SpeakerScore:
    """Per-person identification score and its second counts."""

    precision: float
    recall: float
    f1: float
    support_s: float
    predicted_s: float
    true_positive_s: float
    false_positive_s: float
    false_negative_s: float

    def as_dict(self) -> dict[str, float]:
        return {
            "precision": round_metric(self.precision),
            "recall": round_metric(self.recall),
            "f1": round_metric(self.f1),
            "support_s": round_metric(self.support_s),
            "predicted_s": round_metric(self.predicted_s),
            "true_positive_s": round_metric(self.true_positive_s),
            "false_positive_s": round_metric(self.false_positive_s),
            "false_negative_s": round_metric(self.false_negative_s),
        }


@dataclass(frozen=True, slots=True)
class IdentificationConfusion:
    """A cluster whose predicted person does not match the reference."""

    cluster: str
    predicted_person: str
    reference_person: str
    seconds: float

    def as_dict(self) -> dict[str, object]:
        return {
            "cluster": self.cluster,
            "predicted_person": self.predicted_person,
            "reference_person": self.reference_person,
            "seconds": round_metric(self.seconds),
        }


@dataclass(frozen=True, slots=True)
class MissedSpeaker:
    """A reference person heard for ``seconds`` but never named."""

    person: str
    seconds: float

    def as_dict(self) -> dict[str, object]:
        return {"person": self.person, "seconds": round_metric(self.seconds)}


@dataclass(frozen=True, slots=True)
class IdentificationResult:
    """Output of :func:`compute_identification`."""

    micro: ScoreSummary
    macro: ScoreSummary
    speakers: dict[str, SpeakerScore]
    unknown_rate: float
    unknown_s: float
    missed_s: float
    wrong_name_s: float
    frame_s: float
    n_frames: int
    worst_confusion: IdentificationConfusion | None
    worst_missed_speaker: MissedSpeaker | None
    jer: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "micro": self.micro.as_dict(),
            "macro": self.macro.as_dict(),
            "jer": round_metric(self.jer),
            "unknown_rate": round_metric(self.unknown_rate),
            "unknown_s": round_metric(self.unknown_s),
            "missed_s": round_metric(self.missed_s),
            "wrong_name_s": round_metric(self.wrong_name_s),
            "frame_s": round_metric(self.frame_s),
            "n_frames": self.n_frames,
            "speakers": {
                person: self.speakers[person].as_dict()
                for person in sorted(self.speakers)
            },
            "worst_confusion": (
                None if self.worst_confusion is None else self.worst_confusion.as_dict()
            ),
            "worst_missed_speaker": (
                None
                if self.worst_missed_speaker is None
                else self.worst_missed_speaker.as_dict()
            ),
        }


def _person_of_cluster(
    cluster: str, mapping: Mapping[str, str | None] | None
) -> str | None:
    if mapping is None:
        return cluster
    return mapping.get(cluster)


def compute_identification(
    reference: Sequence[Segment],
    hypothesis: Sequence[Segment],
    mapping: Mapping[str, str | None] | None = None,
    *,
    frame_s: float = 0.01,
) -> IdentificationResult:
    """Compute per-person and micro/macro identification scores.

    When ``mapping`` is omitted each hypothesis cluster name is treated as the
    predicted person id (the convenient identity case, and what the CLI uses
    for a reference-against-itself smoke test). Explicit mappings that omit a
    cluster, or map it to ``None``, mark that cluster's predictions unknown.
    """

    if not frame_s or frame_s <= 0.0:
        raise EvalInputError("frame_s must be a positive number")
    n_frames = max(
        frame_count(reference, frame_s), frame_count(hypothesis, frame_s)
    )
    reference_labels = labels_for(reference)
    hypothesis_labels = labels_for(hypothesis)

    predicted_people = sorted(
        {
            person
            for cluster in hypothesis_labels
            if (person := _person_of_cluster(cluster, mapping)) is not None
        }
    )
    people = sorted(set(reference_labels) | set(predicted_people))

    reference_matrix = activity_matrix(reference, people, n_frames, frame_s)
    hypothesis_matrix = activity_matrix(
        hypothesis, hypothesis_labels, n_frames, frame_s
    )
    prediction_matrix = activity_matrix(
        [
            Segment(segment.start_s, segment.end_s, person)
            for segment in hypothesis
            if (person := _person_of_cluster(segment.speaker, mapping)) is not None
        ],
        people,
        n_frames,
        frame_s,
    )

    valid = reference_matrix.sum(axis=1) <= 1
    reference_any = reference_matrix.any(axis=1)
    prediction_any = prediction_matrix.any(axis=1)
    correct_any = (reference_matrix & prediction_matrix).any(axis=1)
    predicted_frames = hypothesis_matrix.any(axis=1) & valid

    reference_counts = reference_matrix[valid].astype(np.int64)
    prediction_counts = prediction_matrix[valid].astype(np.int64)
    true_positive = np.diag(reference_counts.T @ prediction_counts)
    false_positive = np.diag(
        (1 - reference_counts).T @ prediction_counts
    )
    false_negative = np.diag(
        reference_counts.T @ (1 - prediction_counts)
    )

    speakers: dict[str, SpeakerScore] = {}
    for column, person in enumerate(people):
        tp = float(true_positive[column]) * frame_s
        fp = float(false_positive[column]) * frame_s
        fn = float(false_negative[column]) * frame_s
        precision, recall, f1 = prf(tp, fp, fn)
        speakers[person] = SpeakerScore(
            precision=precision,
            recall=recall,
            f1=f1,
            support_s=(tp + fn),
            predicted_s=(tp + fp),
            true_positive_s=tp,
            false_positive_s=fp,
            false_negative_s=fn,
        )

    total_tp = float(true_positive.sum()) * frame_s
    total_fp = float(false_positive.sum()) * frame_s
    total_fn = float(false_negative.sum()) * frame_s
    micro_precision, micro_recall, micro_f1 = prf(total_tp, total_fp, total_fn)

    macro_people = [
        speakers[person] for person in reference_labels if person in speakers
    ]
    if macro_people:
        macro_precision = sum(score.precision for score in macro_people) / len(
            macro_people
        )
        macro_recall = sum(score.recall for score in macro_people) / len(
            macro_people
        )
        macro_f1 = sum(score.f1 for score in macro_people) / len(macro_people)
    else:
        macro_precision = macro_recall = macro_f1 = 0.0

    jer = _jaccard_error_rate(reference_matrix, prediction_matrix)

    unknown_frames = predicted_frames & ~prediction_any
    unknown_rate = (
        float(unknown_frames.sum()) / float(predicted_frames.sum())
        if predicted_frames.any()
        else 0.0
    )
    missed_frames = reference_any & valid & ~prediction_any
    wrong_name_frames = reference_any & valid & prediction_any & ~correct_any

    worst_confusion = _worst_confusion(
        reference,
        hypothesis,
        mapping,
        valid,
        frame_s,
        n_frames,
    )
    worst_missed = _worst_missed_speaker(
        reference, missed_frames, frame_s, n_frames
    )

    return IdentificationResult(
        micro=ScoreSummary(micro_precision, micro_recall, micro_f1),
        macro=ScoreSummary(macro_precision, macro_recall, macro_f1),
        speakers=speakers,
        unknown_rate=unknown_rate,
        unknown_s=float(unknown_frames.sum()) * frame_s,
        missed_s=float(missed_frames.sum()) * frame_s,
        wrong_name_s=float(wrong_name_frames.sum()) * frame_s,
        frame_s=frame_s,
        n_frames=n_frames,
        worst_confusion=worst_confusion,
        worst_missed_speaker=worst_missed,
        jer=jer,
    )


def _jaccard_error_rate(
    reference_matrix: np.ndarray, prediction_matrix: np.ndarray
) -> float:
    """Mean ``1 - best Jaccard`` over reference people with support.

    For every reference person the best-matching predicted person maximises
    ``intersection / union`` of their active frames; a reference person with no
    prediction at all scores Jaccard 0. Splitting one reference across several
    clusters therefore cannot improve the score.
    """

    reference_counts = reference_matrix.sum(axis=0)
    predicted_counts = prediction_matrix.sum(axis=0)
    if not reference_counts.any():
        return 0.0
    intersection = reference_matrix.T.astype(np.int64) @ prediction_matrix.astype(np.int64)
    totals = reference_counts[:, None] + predicted_counts[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard = np.where(totals > 0, intersection / totals, 0.0)
    best = jaccard.max(axis=1) if jaccard.size else np.zeros_like(reference_counts)
    supported = reference_counts > 0
    return float(1.0 - best[supported].mean())


def _worst_confusion(
    reference: Sequence[Segment],
    hypothesis: Sequence[Segment],
    mapping: Mapping[str, str | None] | None,
    valid: np.ndarray,
    frame_s: float,
    n_frames: int,
) -> IdentificationConfusion | None:
    reference_labels = labels_for(reference)
    hypothesis_labels = labels_for(hypothesis)
    if not reference_labels or not hypothesis_labels:
        return None
    reference_matrix = activity_matrix(
        reference, reference_labels, n_frames, frame_s
    )
    hypothesis_matrix = activity_matrix(
        hypothesis, hypothesis_labels, n_frames, frame_s
    )
    best: IdentificationConfusion | None = None
    for row, reference_person in enumerate(reference_labels):
        for column, cluster in enumerate(hypothesis_labels):
            predicted_person = _person_of_cluster(cluster, mapping)
            if predicted_person is None or predicted_person == reference_person:
                continue
            count = int(
                (
                    reference_matrix[:, row]
                    & hypothesis_matrix[:, column]
                    & valid
                ).sum()
            )
            if not count:
                continue
            seconds = count * frame_s
            candidate = IdentificationConfusion(
                cluster=cluster,
                predicted_person=predicted_person,
                reference_person=reference_person,
                seconds=seconds,
            )
            if best is None or _confusion_key(candidate) < _confusion_key(best):
                best = candidate
    return best


def _confusion_key(
    confusion: IdentificationConfusion,
) -> tuple[float, str, str, str]:
    return (
        -confusion.seconds,
        confusion.cluster,
        confusion.predicted_person,
        confusion.reference_person,
    )


def _worst_missed_speaker(
    reference: Sequence[Segment],
    missed_frames: np.ndarray,
    frame_s: float,
    n_frames: int,
) -> MissedSpeaker | None:
    reference_labels = labels_for(reference)
    if not reference_labels:
        return None
    reference_matrix = activity_matrix(
        reference, reference_labels, n_frames, frame_s
    )
    best: MissedSpeaker | None = None
    for column, person in enumerate(reference_labels):
        count = int((reference_matrix[:, column] & missed_frames).sum())
        if not count:
            continue
        seconds = count * frame_s
        if best is None or seconds > best.seconds or (
            seconds == best.seconds and person < best.person
        ):
            best = MissedSpeaker(person=person, seconds=seconds)
    return best
