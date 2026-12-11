"""Phase 0 scoreboard: pure verification and linkage metrics.

Everything here is lists/dicts in, floats/dicts out: no database, object
store, FastAPI or training-package imports, so the helpers are unit-testable
without any external service and importable from both the app and the
``tools/eval_episode.py`` CLI (``app`` never imports ``training/``; the
EER/minDCF definitions below mirror the training verifier by
reimplementation, not by import).

Definitions (shared with the identity suggester and the voice calibrator):

* A *centroid* is the mean of a person's unit-normalised sample vectors,
  re-normalised (the calibrator's centroid definition).
* A *trial* scores one labelled query vector against one gallery centroid;
  it is a *target* trial when the centroid's label is the query's true
  label, otherwise a non-target trial. Scores are cosine similarities
  (higher = more likely the same person).
* *EER* and *minDCF* sweep the DET operating points in descending-threshold
  order with linear interpolation between adjacent points (the NIST
  definitions), ``p_target`` defaulting to 0.05 with equal miss/false-alarm
  costs. Both return ``None`` when either class is empty: a metric on a
  single class would be fabricated, not measured.
* *TAR@FAR*: the highest true-accept rate over thresholds whose empirical
  false-accept rate does not exceed the requested FAR (reject-all, TAR 0,
  is always feasible). With few non-target trials the achievable FAR
  values are coarse (multiples of ``1/n_non_target``), so TAR@1e-3 on a
  handful of trials reads the FAR-0 operating point, never an interpolated
  one. ``None`` when either class is empty.
* *Cluster purity*: for assignments ``(cluster, true_label)`` per item,
  the (micro) purity is ``sum(majority count per cluster) / n_items``.
* *ASD turn-link accuracy*: links are ``(expected_label, linked_label)``
  per turn; accuracy is the fraction of turns with a known expected label
  whose linked label matches it. An unlinked turn (``linked_label`` is
  ``None``) counts as incorrect, because the link was the ASD pass's job.

Biometric vectors never leave this module's callers as results: the helpers
return scores, counts and labels only.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

#: Prior probability of a target trial for minDCF (the calibrator's default).
P_TARGET = 0.05

#: False-accept rates reported by :func:`verification_summary`.
FAR_POINTS: tuple[float, ...] = (1e-3, 1e-4)

Vector = Sequence[float]


@dataclass(frozen=True, slots=True)
class TrialScores:
    """Target/non-target cosine scores from :func:`build_verification_trials`.

    ``skipped_pairs`` counts ``(query, centroid)`` pairs that could not be
    scored (unusable vector, dimension mismatch); those pairs produce no
    trial in either class.
    """

    target: tuple[float, ...] = ()
    non_target: tuple[float, ...] = ()
    skipped_pairs: int = 0

    @property
    def available(self) -> bool:
        """Both classes present: the only state where metrics are defined."""
        return bool(self.target) and bool(self.non_target)


@dataclass(frozen=True, slots=True)
class LabelMaps:
    """Operator/confirmation labels: cluster -> person label, per evidence.

    ``voice`` keys are diarization (speaker) clusters (``"mic:moran"`` for a
    per-mic cluster), ``face`` keys are face-track clusters. Values are
    person labels; for DB-enrolled people they must be the roster person
    names the gallery centroids are keyed by.
    """

    voice: dict[str, str] = field(default_factory=dict)
    face: dict[str, str] = field(default_factory=dict)


def parse_labels(payload: object) -> LabelMaps:
    """Validate a ``--labels`` JSON document into :class:`LabelMaps`.

    Shape: ``{"voice": {"mic:moran": "moran"}, "face": {"<cluster>": "<person>"}}``
    with either section optional. Unknown top-level keys, non-object
    sections and empty/non-string entries are rejected (``ValueError``)
    rather than silently ignored, so a typo cannot masquerade as an
    unlabelled run. Keys and values are stripped of surrounding whitespace.
    """

    if not isinstance(payload, Mapping):
        raise ValueError("labels must be a JSON object with voice/face sections")
    unknown = sorted(str(key) for key in payload if key not in {"voice", "face"})
    if unknown:
        raise ValueError(f"labels has unknown section(s): {', '.join(unknown)}")
    parsed: dict[str, dict[str, str]] = {}
    for section in ("voice", "face"):
        raw = payload.get(section, {})
        if not isinstance(raw, Mapping):
            raise ValueError(f"labels.{section} must be an object mapping cluster to person")
        entries: dict[str, str] = {}
        for key, value in raw.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"labels.{section} keys must be non-empty strings")
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"labels.{section}[{key.strip()!r}] must be a non-empty string")
            entries[key.strip()] = value.strip()
        parsed[section] = entries
    return LabelMaps(voice=parsed["voice"], face=parsed["face"])


def unit_vector(vector: Vector) -> tuple[float, ...] | None:
    """A finite, non-zero vector L2-normalised, or ``None`` when unusable."""
    values: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        if not math.isfinite(number):
            return None
        values.append(number)
    if not values:
        return None
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0 or not math.isfinite(norm):
        return None
    return tuple(value / norm for value in values)


def cosine_similarity(left: Vector, right: Vector) -> float | None:
    """Cosine similarity, or ``None`` for unusable/mismatched vectors."""
    if len(left) != len(right):
        return None
    left_unit = unit_vector(left)
    right_unit = unit_vector(right)
    if left_unit is None or right_unit is None:
        return None
    return sum(a * b for a, b in zip(left_unit, right_unit, strict=True))


def centroids_from_gallery(
    gallery: Mapping[str, Iterable[Vector]],
) -> dict[str, tuple[float, ...]]:
    """Per-person centroids: mean of unit samples, re-normalised.

    Samples that are unusable (zero, non-finite, non-numeric) or whose
    dimension differs from the person's first usable sample are ignored;
    a person with no usable sample gets no centroid.
    """
    centroids: dict[str, tuple[float, ...]] = {}
    for label, samples in gallery.items():
        units: list[tuple[float, ...]] = []
        dimension: int | None = None
        for sample in samples:
            vector = unit_vector(sample)
            if vector is None:
                continue
            if dimension is None:
                dimension = len(vector)
            if len(vector) != dimension:
                continue
            units.append(vector)
        if not units:
            continue
        mean = tuple(
            sum(vector[index] for vector in units) / len(units) for index in range(len(units[0]))
        )
        centroid = unit_vector(mean)
        if centroid is not None:
            centroids[label] = centroid
    return centroids


def build_verification_trials(
    centroids: Mapping[str, Vector],
    labelled_queries: Iterable[tuple[str, Vector]],
) -> TrialScores:
    """All target/non-target trials of labelled queries vs gallery centroids.

    Each query is scored against every centroid (in sorted label order for
    determinism). A query whose true label is not enrolled contributes only
    non-target trials, exactly like the calibrator's cross-split trials.
    """

    target: list[float] = []
    non_target: list[float] = []
    skipped_pairs = 0
    ordered_labels = sorted(centroids)
    for true_label, vector in labelled_queries:
        query = unit_vector(vector)
        for label in ordered_labels:
            if query is None:
                skipped_pairs += 1
                continue
            score = cosine_similarity(query, centroids[label])
            if score is None:
                skipped_pairs += 1
            elif label == true_label:
                target.append(score)
            else:
                non_target.append(score)
    return TrialScores(
        target=tuple(target), non_target=tuple(non_target), skipped_pairs=skipped_pairs
    )


def _clean_scores(scores: Iterable[float]) -> list[float]:
    """Finite numeric scores only; bools and non-finite values are dropped."""
    cleaned: list[float] = []
    for value in scores:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            cleaned.append(number)
    return cleaned


def _operating_points(
    target: Sequence[float], non_target: Sequence[float]
) -> list[tuple[float, float]]:
    """``(false-accept rate, miss rate)`` from strictest to loosest threshold.

    Thresholds are the unique scores in descending order, bracketed by the
    reject-all point ``(0, 1)`` and the accept-all point ``(1, 0)``. The
    walk order is load-bearing: EER interpolation relies on adjacent points
    in threshold order, never on sorting by rate.
    """
    sorted_target = sorted(target)
    sorted_non_target = sorted(non_target)
    thresholds = sorted(set(target) | set(non_target), reverse=True)
    points: list[tuple[float, float]] = [(0.0, 1.0)]
    for threshold in thresholds:
        false_accepts = len(sorted_non_target) - bisect_left(sorted_non_target, threshold)
        misses = bisect_left(sorted_target, threshold)
        points.append(
            (
                false_accepts / len(sorted_non_target),
                misses / len(sorted_target),
            )
        )
    points.append((1.0, 0.0))
    return points


def equal_error_rate(target: Iterable[float], non_target: Iterable[float]) -> float | None:
    """EER by linear interpolation on the DET curve, or ``None`` if a class is empty."""
    clean_target = _clean_scores(target)
    clean_non_target = _clean_scores(non_target)
    if not clean_target or not clean_non_target:
        return None
    points = _operating_points(clean_target, clean_non_target)
    for (fa_a, miss_a), (fa_b, miss_b) in zip(points, points[1:], strict=False):
        difference_a = miss_a - fa_a
        difference_b = miss_b - fa_b
        if difference_a == 0.0:
            return fa_a
        if difference_a > 0.0 >= difference_b:
            share = difference_a / (difference_a - difference_b)
            return fa_a + share * (fa_b - fa_a)
    return 1.0


def min_dcf(
    target: Iterable[float],
    non_target: Iterable[float],
    *,
    p_target: float = P_TARGET,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> float | None:
    """Normalised minimum DCF at ``p_target``, or ``None`` if a class is empty."""
    if isinstance(p_target, bool) or not isinstance(p_target, (int, float)):
        raise ValueError("p_target must be a number in (0, 1)")
    if not 0.0 < float(p_target) < 1.0 or not math.isfinite(float(p_target)):
        raise ValueError("p_target must be in (0, 1)")
    for name, cost in (("c_miss", c_miss), ("c_fa", c_fa)):
        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            raise ValueError(f"{name} must be a positive number")
        if not math.isfinite(float(cost)) or float(cost) <= 0.0:
            raise ValueError(f"{name} must be a positive number")
    clean_target = _clean_scores(target)
    clean_non_target = _clean_scores(non_target)
    if not clean_target or not clean_non_target:
        return None
    prior = float(p_target)
    default_cost = min(float(c_miss) * prior, float(c_fa) * (1.0 - prior))
    best = math.inf
    for false_alarm, miss in _operating_points(clean_target, clean_non_target):
        cost = float(c_miss) * prior * miss + float(c_fa) * (1.0 - prior) * false_alarm
        best = min(best, cost)
    return best / default_cost


def tar_at_far(target: Iterable[float], non_target: Iterable[float], far: float) -> float | None:
    """True-accept rate at the loosest threshold with empirical FAR <= ``far``.

    Conservative by construction (see the module docstring): thresholds are
    the observed scores plus reject-all, ties stay together at one
    threshold, and no interpolation invents a finer FAR than the trials
    support. ``None`` when either class is empty.
    """
    if isinstance(far, bool) or not isinstance(far, (int, float)):
        raise ValueError("far must be a number in [0, 1]")
    limit = float(far)
    if not math.isfinite(limit) or not 0.0 <= limit <= 1.0:
        raise ValueError("far must be in [0, 1]")
    clean_target = _clean_scores(target)
    clean_non_target = _clean_scores(non_target)
    if not clean_target or not clean_non_target:
        return None
    sorted_target = sorted(clean_target)
    sorted_non_target = sorted(clean_non_target)
    best_tar = 0.0  # reject-all is always feasible at FAR 0.
    for threshold in sorted(set(clean_target) | set(clean_non_target), reverse=True):
        false_accepts = len(sorted_non_target) - bisect_left(sorted_non_target, threshold)
        far_rate = false_accepts / len(sorted_non_target)
        if far_rate <= limit + 1e-12:
            accepts = len(sorted_target) - bisect_left(sorted_target, threshold)
            best_tar = max(best_tar, accepts / len(sorted_target))
    return best_tar


def verification_summary(
    target: Iterable[float],
    non_target: Iterable[float],
    *,
    p_target: float = P_TARGET,
) -> dict[str, object]:
    """EER, minDCF (at ``p_target``) and TAR@FAR for one trial set, as a JSON-ready dict."""
    clean_target = _clean_scores(target)
    clean_non_target = _clean_scores(non_target)
    return {
        "eer": equal_error_rate(clean_target, clean_non_target),
        "min_dcf": min_dcf(clean_target, clean_non_target, p_target=p_target),
        "p_target": float(p_target),
        "tar_at_far": {
            f"{far:g}": tar_at_far(clean_target, clean_non_target, far) for far in FAR_POINTS
        },
        "n_target": len(clean_target),
        "n_non_target": len(clean_non_target),
    }


def _clean_assignments(
    assignments: Iterable[tuple[str, str]],
) -> list[tuple[str, str]]:
    cleaned: list[tuple[str, str]] = []
    for cluster, label in assignments:
        if (
            isinstance(cluster, str)
            and isinstance(label, str)
            and cluster.strip()
            and label.strip()
        ):
            cleaned.append((cluster, label))
    return cleaned


def cluster_purity_details(
    assignments: Iterable[tuple[str, str]],
) -> dict[str, object]:
    """Purity overall and per cluster from ``(cluster, true_label)`` per item.

    Majority ties break to the lexicographically smallest label so the
    report is deterministic. Empty input reports ``purity`` as ``None``.
    """
    cleaned = _clean_assignments(assignments)
    by_cluster: dict[str, Counter[str]] = {}
    for cluster, label in cleaned:
        by_cluster.setdefault(cluster, Counter())[label] += 1
    clusters: dict[str, dict[str, object]] = {}
    majority_total = 0
    for cluster in sorted(by_cluster):
        counts = by_cluster[cluster]
        majority_label, majority_count = sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )[0]
        majority_total += majority_count
        size = sum(counts.values())
        clusters[cluster] = {
            "size": size,
            "majority_label": majority_label,
            "majority_count": majority_count,
            "purity": majority_count / size,
        }
    total = len(cleaned)
    return {
        "purity": (majority_total / total) if total else None,
        "n_items": total,
        "n_clusters": len(clusters),
        "clusters": clusters,
    }


def cluster_purity(assignments: Iterable[tuple[str, str]]) -> float | None:
    """Micro cluster purity, or ``None`` when there are no assignments."""
    value = cluster_purity_details(assignments)["purity"]
    return value if isinstance(value, float) else None


def asd_turn_link_summary(
    links: Iterable[tuple[str | None, str | None]],
) -> dict[str, object]:
    """ASD turn-link counts from ``(expected_label, linked_label)`` per turn.

    Only turns with a known expected label are evaluated; an unlinked turn
    (linked label ``None``) is evaluated and incorrect.
    """
    evaluated = 0
    correct = 0
    linked = 0
    for expected, linked_label in links:
        if not isinstance(expected, str) or not expected.strip():
            continue
        evaluated += 1
        if isinstance(linked_label, str) and linked_label.strip():
            linked += 1
            if linked_label == expected:
                correct += 1
    return {
        "accuracy": (correct / evaluated) if evaluated else None,
        "n_evaluated": evaluated,
        "n_correct": correct,
        "n_linked": linked,
        "link_rate": (linked / evaluated) if evaluated else None,
    }


def asd_turn_link_accuracy(
    links: Iterable[tuple[str | None, str | None]],
) -> float | None:
    """Share of evaluable turns whose ASD-linked label is the expected one."""
    value = asd_turn_link_summary(links)["accuracy"]
    return value if isinstance(value, float) else None


__all__ = [
    "FAR_POINTS",
    "P_TARGET",
    "LabelMaps",
    "TrialScores",
    "asd_turn_link_accuracy",
    "asd_turn_link_summary",
    "build_verification_trials",
    "centroids_from_gallery",
    "cluster_purity",
    "cluster_purity_details",
    "cosine_similarity",
    "equal_error_rate",
    "min_dcf",
    "parse_labels",
    "tar_at_far",
    "unit_vector",
    "verification_summary",
]
