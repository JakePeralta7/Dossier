"""Verification metrics for voice calibration: EER, minDCF, Cllr, bootstrap CIs.

The vendor's ``speakerlab/utils/score_metrics.py`` imports SciPy and Matplotlib,
which the Dossier training environment does not have (and must not add). These
are the same NIST-style definitions in plain NumPy:

* **trials** are every ``(cluster sample, person centroid)`` pair from the
  leave-one-episode-out setup: the centroid is built from the other episodes,
  and the pair is a target trial when the centroid's person is the sample's
  confirmed person.
* **EER** is the point on the DET curve where the false-negative and
  false-positive rates are equal (linear interpolation between adjacent
  operating points in threshold order, as in the vendor's NIST ``compute_eer``).
* **minDCF** sweeps the same operating points with ``p_target`` (default 0.05),
  ``c_miss = c_fa = 1`` and normalises by the cost of the trivial system.
* **Cllr** is the cost of the log-likelihood ratio after a two-parameter
  logistic calibration fitted on the same trials (scores are cosine
  similarities, not LLRs); the calibration is documented, not hidden.

Bootstrap confidence intervals resample trials with replacement. They are
returned as ``None`` when either class has fewer than
``BOOTSTRAP_MIN_TRIALS`` trials, because a percentile interval on a handful of
points is noise, not an estimate.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class _ClusterSampleLike(Protocol):
    """The duck-typed sample shape the trial builders consume."""

    @property
    def episode_id(self) -> str: ...

    @property
    def cluster(self) -> str: ...

    @property
    def person_id(self) -> str: ...

    @property
    def vector(self) -> Any: ...

BOOTSTRAP_MIN_TRIALS = 10
BOOTSTRAP_SAMPLES = 500
BOOTSTRAP_SEED = 0
P_TARGET = 0.05

_ConfidenceInterval = tuple[float, float]


@dataclass(frozen=True, slots=True)
class TrialScores:
    """Target and non-target trial scores (higher means more likely target)."""

    target: np.ndarray
    non_target: np.ndarray

    @property
    def available(self) -> bool:
        return self.target.size > 0 and self.non_target.size > 0


@dataclass(frozen=True, slots=True)
class VerificationMetrics:
    """Verification scores with their bootstrap confidence intervals."""

    eer: float | None
    min_dcf: float | None
    cllr: float | None
    eer_ci: _ConfidenceInterval | None
    min_dcf_ci: _ConfidenceInterval | None
    cllr_ci: _ConfidenceInterval | None
    n_target: int
    n_non_target: int

    def as_dict(self) -> dict[str, object]:
        def entry(
            value: float | None, interval: _ConfidenceInterval | None
        ) -> dict[str, object]:
            return {
                "value": None if value is None else round(value, 6),
                "ci95": (
                    None
                    if interval is None
                    else [round(interval[0], 6), round(interval[1], 6)]
                ),
            }

        return {
            "eer": entry(self.eer, self.eer_ci),
            "min_dcf": entry(self.min_dcf, self.min_dcf_ci),
            "cllr": entry(self.cllr, self.cllr_ci),
            "n_target": self.n_target,
            "n_non_target": self.n_non_target,
            "p_target": P_TARGET,
            "bootstrap": {
                "samples": BOOTSTRAP_SAMPLES,
                "seed": BOOTSTRAP_SEED,
                "min_trials": BOOTSTRAP_MIN_TRIALS,
            },
        }


def trial_scores(samples: Sequence[_ClusterSampleLike]) -> TrialScores:
    """All target/non-target trials from leave-one-episode-out centroids.

    ``samples`` must expose ``episode_id``, ``person_id`` and ``vector`` (the
    :class:`dossier_training.voice.calibrate.ClusterSample` shape); the duck
    typing keeps this module importable from both the trainer and calibration.
    """

    by_episode: dict[str, list[_ClusterSampleLike]] = {}
    for sample in samples:
        by_episode.setdefault(str(sample.episode_id), []).append(sample)
    target: list[float] = []
    non_target: list[float] = []
    for episode_id in sorted(by_episode):
        vectors: dict[str, list[np.ndarray]] = {}
        for sample in samples:
            if str(sample.episode_id) == episode_id:
                continue
            vectors.setdefault(str(sample.person_id), []).append(
                _unit(np.asarray(sample.vector, dtype=np.float64))
            )
        centroids = {
            person: _unit(np.mean(items, axis=0))
            for person, items in sorted(vectors.items())
        }
        if not centroids:
            continue
        for sample in sorted(by_episode[episode_id], key=lambda item: str(item.cluster)):
            vector = _unit(np.asarray(sample.vector, dtype=np.float64))
            person_id = str(sample.person_id)
            for person in sorted(centroids):
                score = float(np.dot(vector, centroids[person]))
                if person == person_id:
                    target.append(score)
                else:
                    non_target.append(score)
    return TrialScores(
        target=np.asarray(target, dtype=np.float64),
        non_target=np.asarray(non_target, dtype=np.float64),
    )


def verification_metrics(samples: Sequence[_ClusterSampleLike]) -> VerificationMetrics:
    """EER, minDCF and Cllr with bootstrap intervals over the trial set."""

    trials = trial_scores(samples)
    return _metrics(trials)


def cross_split_trials(
    centroid_samples: Sequence[_ClusterSampleLike],
    scored_samples: Sequence[_ClusterSampleLike],
) -> TrialScores:
    """Trials scoring one split against centroids built from another.

    The centroid split never contains a scored episode (the caller checks
    disjointness), so this is the two-split analogue of :func:`trial_scores`
    and is what voice epoch selection uses on validation episodes.
    """

    vectors: dict[str, list[np.ndarray]] = {}
    for sample in centroid_samples:
        vectors.setdefault(str(sample.person_id), []).append(
            _unit(np.asarray(sample.vector, dtype=np.float64))
        )
    centroids = {
        person: _unit(np.mean(items, axis=0))
        for person, items in sorted(vectors.items())
    }
    target: list[float] = []
    non_target: list[float] = []
    for sample in sorted(
        scored_samples,
        key=lambda item: (str(item.episode_id), str(item.cluster)),
    ):
        vector = _unit(np.asarray(sample.vector, dtype=np.float64))
        person_id = str(sample.person_id)
        for person in sorted(centroids):
            score = float(np.dot(vector, centroids[person]))
            if person == person_id:
                target.append(score)
            else:
                non_target.append(score)
    return TrialScores(
        target=np.asarray(target, dtype=np.float64),
        non_target=np.asarray(non_target, dtype=np.float64),
    )


def cross_split_metrics(
    centroid_samples: Sequence[_ClusterSampleLike],
    scored_samples: Sequence[_ClusterSampleLike],
) -> VerificationMetrics:
    """Verification metrics for one split scored against another."""

    return _metrics(cross_split_trials(centroid_samples, scored_samples))


def _metrics(trials: TrialScores) -> VerificationMetrics:
    target, non_target = trials.target, trials.non_target
    return VerificationMetrics(
        eer=equal_error_rate(target, non_target),
        min_dcf=min_dcf(target, non_target),
        cllr=cllr(target, non_target),
        eer_ci=bootstrap_ci(
            [target, non_target],
            lambda t, n: equal_error_rate(t, n),
        ),
        min_dcf_ci=bootstrap_ci(
            [target, non_target],
            lambda t, n: min_dcf(t, n),
        ),
        cllr_ci=bootstrap_ci(
            [target, non_target],
            lambda t, n: cllr(t, n),
        ),
        n_target=int(target.size),
        n_non_target=int(non_target.size),
    )


def _operating_points(
    target: np.ndarray, non_target: np.ndarray
) -> list[tuple[float, float]]:
    """``(false-positive rate, false-negative rate)`` from strictest to loosest.

    The walk is in threshold order (descending score): the false-positive rate
    is non-decreasing and the false-negative rate non-increasing, exactly the
    DET curve the vendor's ``compute_pmiss_pfa_rbst`` walks in the opposite
    direction. Do not sort by rate: reordering breaks the adjacency the EER
    interpolation relies on.
    """

    points: list[tuple[float, float]] = [(0.0, 1.0)]
    for threshold in np.unique(np.concatenate([target, non_target]))[::-1]:
        points.append(
            (
                float(np.mean(non_target >= threshold)),
                float(np.mean(target < threshold)),
            )
        )
    points.append((1.0, 0.0))
    return points


def equal_error_rate(target: np.ndarray, non_target: np.ndarray) -> float | None:
    """The equal-error rate, or ``None`` without both classes.

    Interpolates between the two adjacent DET points that bracket the crossing
    of miss and false-alarm, the same operating points and linear
    interpolation as the vendor's NIST ``compute_eer``.
    """

    if target.size == 0 or non_target.size == 0:
        return None
    points = _operating_points(target, non_target)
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
    target: np.ndarray,
    non_target: np.ndarray,
    *,
    p_target: float = P_TARGET,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> float | None:
    """Normalised minimum detection cost, or ``None`` without both classes."""

    if target.size == 0 or non_target.size == 0:
        return None
    default = min(c_miss * p_target, c_fa * (1.0 - p_target))
    if default <= 0.0:
        return None
    best = math.inf
    for false_alarm, miss in _operating_points(target, non_target):
        cost = c_miss * p_target * miss + c_fa * (1.0 - p_target) * false_alarm
        best = min(best, cost)
    return best / default


def cllr(target: np.ndarray, non_target: np.ndarray) -> float | None:
    """Cost of the log-likelihood ratio after logistic calibration."""

    if target.size == 0 or non_target.size == 0:
        return None
    scale, bias = _logistic_calibration(target, non_target)
    llr_target = scale * target + bias
    llr_non_target = scale * non_target + bias
    cost_target = np.mean(np.logaddexp(0.0, -llr_target)) / math.log(2.0)
    cost_non_target = np.mean(np.logaddexp(0.0, llr_non_target)) / math.log(2.0)
    return float(0.5 * (cost_target + cost_non_target))


def _logistic_calibration(
    target: np.ndarray, non_target: np.ndarray
) -> tuple[float, float]:
    """Newton fit of ``P(target | score) = sigmoid(scale * score + bias)``."""

    scores = np.concatenate([target, non_target])
    labels = np.concatenate(
        [np.ones(target.size, dtype=np.float64), np.zeros(non_target.size)]
    )
    design = np.stack([scores, np.ones_like(scores)], axis=1)
    weights = np.zeros(2, dtype=np.float64)
    for _ in range(100):
        logits = np.clip(design @ weights, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        gradient = design.T @ (probabilities - labels)
        curvature = probabilities * (1.0 - probabilities)
        hessian = design.T @ (design * curvature[:, None])
        hessian += np.eye(2) * 1e-9
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    return float(weights[0]), float(weights[1])


def bootstrap_ci(
    arrays: Sequence[np.ndarray],
    statistic: Callable[..., float | None],
    *,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
    min_count: int = BOOTSTRAP_MIN_TRIALS,
) -> _ConfidenceInterval | None:
    """Percentile 95% interval of ``statistic(*resampled arrays)``.

    ``None`` when an array has fewer than ``min_count`` values or fewer than
    80% of the resamples produce a finite value.
    """

    if any(array.size < min_count for array in arrays):
        return None
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_boot):
        resampled = [
            array[rng.integers(0, array.size, array.size)] for array in arrays
        ]
        value = statistic(*resampled)
        if value is not None and math.isfinite(float(value)):
            values.append(float(value))
    if len(values) < max(1, int(0.8 * n_boot)):
        return None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _unit(vector: np.ndarray) -> np.ndarray:
    flat = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError("a verification embedding is zero or non-finite")
    return flat / norm


__all__ = [
    "BOOTSTRAP_MIN_TRIALS",
    "BOOTSTRAP_SAMPLES",
    "BOOTSTRAP_SEED",
    "P_TARGET",
    "TrialScores",
    "VerificationMetrics",
    "bootstrap_ci",
    "cllr",
    "cross_split_metrics",
    "cross_split_trials",
    "equal_error_rate",
    "min_dcf",
    "trial_scores",
    "verification_metrics",
]
