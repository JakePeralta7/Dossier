"""Frame-level active-speaker-detection (ASD) metrics.

Accepted input shape
--------------------

The canonical JSON document is a single object with a ``frames`` list::

    {"frames": [
        {"t": 12.34, "ref": 1, "score": 0.87},
        {"t": 12.38, "ref": 0, "score": 0.12}
    ]}

``t`` is the frame time in seconds (informational; the metrics do not resample
or reorder), ``ref`` is the binary ground truth (0 or 1), and ``score`` is the
model's speaking probability. Parallel arrays are accepted as a convenience::

    {"t": [12.34, 12.38], "ref": [1, 0], "score": [0.87, 0.12]}

Metrics
-------

At a threshold ``tau`` a frame is positive when ``score >= tau``. Then::

    precision = TP / (TP + FP)
    recall    = TP / (TP + FN)
    F1        = 2 * precision * recall / (precision + recall)

where TP/FP/FN are frame counts; zero denominators yield ``0.0``.

Average precision (reported as ``ap``; ``map`` is kept as a deprecated alias
for older consumers) uses the standard ranking formula. Sort
frames by descending score, breaking ties by input order (a stable sort), and
let ``TP_k`` be the number of positives among the first ``k`` frames::

    AP = (1 / P) * sum_{k : ref_k == 1} (TP_k / k)

with ``P`` the number of positive frames; ``AP = 0.0`` when ``P == 0``. The
area under the ROC curve (``auc``) is the tie-aware Mann-Whitney statistic and
is ``None`` when only one class is present. ``map`` is an alias of ``ap`` kept
because the web models page still reads it; new code should read ``ap``.

Threshold sweep
---------------

The sweep evaluates every distinct score in the input (descending order) and
the report returns the threshold with the highest F1. Ties are broken by the
lower threshold, i.e. the more inclusive cutoff.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .types import EvalInputError
from .util import prf, round_metric


@dataclass(frozen=True, slots=True)
class AsdFrame:
    """One scored ASD frame."""

    t: float
    ref: int
    score: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.t):
            raise EvalInputError("asd frame t must be finite")
        if self.ref not in (0, 1):
            raise EvalInputError("asd frame ref must be 0 or 1")
        if not math.isfinite(self.score):
            raise EvalInputError("asd frame score must be finite")


@dataclass(frozen=True, slots=True)
class ThresholdScore:
    """Precision/recall/F1 at one threshold."""

    threshold: float
    precision: float
    recall: float
    f1: float
    true_positive: int
    false_positive: int
    false_negative: int

    def as_dict(self) -> dict[str, object]:
        return {
            "threshold": round_metric(self.threshold),
            "precision": round_metric(self.precision),
            "recall": round_metric(self.recall),
            "f1": round_metric(self.f1),
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
        }


@dataclass(frozen=True, slots=True)
class AsdResult:
    """Output of :func:`compute_asd`."""

    n_frames: int
    positives: int
    f1: float
    mean_average_precision: float
    best_threshold: float
    best_precision: float
    best_recall: float
    sweep: tuple[ThresholdScore, ...]
    roc_auc: float | None = None

    @property
    def average_precision(self) -> float:
        return self.mean_average_precision

    def as_dict(self) -> dict[str, object]:
        return {
            "available": True,
            "n_frames": self.n_frames,
            "positives": self.positives,
            "f1": round_metric(self.f1),
            "ap": round_metric(self.mean_average_precision),
            # Deprecated alias; the web models page still reads ``map``.
            "map": round_metric(self.mean_average_precision),
            "auc": None if self.roc_auc is None else round_metric(self.roc_auc),
            "best_threshold": round_metric(self.best_threshold),
            "best_precision": round_metric(self.best_precision),
            "best_recall": round_metric(self.best_recall),
            "sweep": [point.as_dict() for point in self.sweep],
        }


def compute_asd(frames: Sequence[AsdFrame]) -> AsdResult:
    """Compute per-frame F1, average precision, and the threshold sweep."""

    if not frames:
        raise EvalInputError("asd input contains no frames")
    positives = sum(frame.ref for frame in frames)

    scored: list[ThresholdScore] = []
    for threshold in sorted({frame.score for frame in frames}, reverse=True):
        tp = sum(1 for frame in frames if frame.score >= threshold and frame.ref == 1)
        fp = sum(1 for frame in frames if frame.score >= threshold and frame.ref == 0)
        fn = positives - tp
        precision, recall, f1 = prf(tp, fp, fn)
        scored.append(
            ThresholdScore(
                threshold=threshold,
                precision=precision,
                recall=recall,
                f1=f1,
                true_positive=tp,
                false_positive=fp,
                false_negative=fn,
            )
        )

    best = max(scored, key=lambda point: (point.f1, -point.threshold))

    average_precision = 0.0
    if positives:
        order = sorted(
            range(len(frames)),
            key=lambda index: (-frames[index].score, index),
        )
        true_positives = 0
        for rank, index in enumerate(order, start=1):
            if frames[index].ref == 1:
                true_positives += 1
                average_precision += true_positives / rank
        average_precision /= positives

    return AsdResult(
        n_frames=len(frames),
        positives=positives,
        f1=best.f1,
        mean_average_precision=average_precision,
        best_threshold=best.threshold,
        best_precision=best.precision,
        best_recall=best.recall,
        sweep=tuple(scored),
        roc_auc=roc_auc(frames),
    )


def roc_auc(frames: Sequence[AsdFrame]) -> float | None:
    """Tie-aware area under the ROC curve, or ``None`` with one class only."""

    positives = sum(frame.ref for frame in frames)
    negatives = len(frames) - positives
    if not positives or not negatives:
        return None
    # Ascending ranks with ties sharing their average rank.
    order = sorted(range(len(frames)), key=lambda index: frames[index].score)
    ranks = [0.0] * len(frames)
    position = 0
    while position < len(order):
        end = position
        while (
            end + 1 < len(order)
            and frames[order[end + 1]].score == frames[order[position]].score
        ):
            end += 1
        average = (position + end) / 2.0 + 1.0
        for index in order[position : end + 1]:
            ranks[index] = average
        position = end + 1
    positive_rank_sum = sum(
        ranks[index] for index, frame in enumerate(frames) if frame.ref == 1
    )
    return float(
        (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    )


def per_video_metrics(
    videos: Mapping[str, Sequence[AsdFrame]],
) -> list[dict[str, object]]:
    """AP/AUC per video, skipping videos with no frames.

    A video is one face track or clip window. AP needs at least one positive
    frame (else it is 0.0 by definition) and AUC needs both classes; ``auc`` is
    ``None`` when the video has only positives or only negatives.
    """

    rows: list[dict[str, object]] = []
    for name in sorted(videos):
        frames = list(videos[name])
        if not frames:
            continue
        result = compute_asd(frames)
        rows.append(
            {
                "video": name,
                "n_frames": result.n_frames,
                "positives": result.positives,
                "ap": round_metric(result.mean_average_precision),
                "auc": None if result.roc_auc is None else round_metric(result.roc_auc),
            }
        )
    return rows
