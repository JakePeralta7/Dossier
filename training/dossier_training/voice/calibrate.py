"""Threshold calibration for the voice matcher (plan §9.2 and §11).

The calibration input is one unit embedding per diarization cluster plus the
confirmed person label and the episode it came from. For every **held-out
episode**, person centroids are built from the *other* episodes only; each
cluster in the held-out episode is scored by cosine against those centroids.
That is leave-one-episode-out identification: no embedding ever votes for the
centroid that scores it, so a speaker cannot leak through the episode split.

Two-split calibration
---------------------

When the caller has a second, disjoint set of clusters (the validation
episodes), it passes them as ``report_samples``. Thresholds are then swept on
the selection split only, and every reported metric is measured on the report
split, with report clusters scored against centroids built from the selection
split. EER/minDCF/Cllr are likewise trials of the report split against the
selection centroids (single-split mode: leave-one-episode-out). The JSON always
names both splits under ``"splits"``; intersecting episode sets are a hard
error. Without a second split the scores are leave-one-episode-out and the JSON
says ``{"selection": "loo", "report": "oof"}``.

The sweep tries ``match_floor`` 0.30-0.95 and ``match_margin`` 0.00-0.30 in
0.01 steps. A prediction is accepted only when ``score >= floor`` **and**
``margin >= margin``; otherwise it is unknown. The chosen pair maximises F1
subject to a precision floor (default 0.8), with a deterministic tie-break that
prefers higher precision, then the stricter floor, then the stricter margin.
A wrong name is worse than a missed one, which is why precision leads. F1 is
reported next to EER, minDCF and Cllr: the threshold sweep optimises F1, but a
matcher is also judged by how well it separates target from non-target trials.

``thresholds.toml`` follows the Pensieve export contract in plan §11 exactly:
measured ``[show]`` values plus the configured framing/ASD values. Nothing here
imports torch, so ``calibrate`` is fully testable with synthetic vectors.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..eval.identification import compute_identification
from ..eval.types import Segment
from ..eval.util import format_seconds, prf, round_metric
from .verification import (
    BOOTSTRAP_MIN_TRIALS,
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    VerificationMetrics,
    cross_split_metrics,
    verification_metrics,
)

FLOOR_START = 30
FLOOR_STOP = 95
MARGIN_START = 0
MARGIN_STOP = 30
STEP = 1
DEFAULT_PRECISION_FLOOR = 0.8
_EPS = 1e-12


class CalibrationError(ValueError):
    """The clusters cannot be calibrated (empty, malformed or duplicate)."""


@dataclass(frozen=True, slots=True)
class ClusterSample:
    """One diarization cluster embedding and its confirmed person label."""

    episode_id: str
    cluster: str
    person_id: str
    vector: np.ndarray


@dataclass(frozen=True, slots=True)
class SampleScore:
    """A held-out cluster scored against other-episode person centroids."""

    episode_id: str
    cluster: str
    person_id: str
    best_person: str | None
    best_score: float
    second_score: float
    margin: float


@dataclass(frozen=True, slots=True)
class FoldMetrics:
    episode_id: str
    n: int
    precision: float
    recall: float
    f1: float
    unknown_rate: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "n": self.n,
            "precision": round_metric(self.precision),
            "recall": round_metric(self.recall),
            "f1": round_metric(self.f1),
            "unknown_rate": round_metric(self.unknown_rate),
        }


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    floor: float
    margin: float
    precision: float
    recall: float
    f1: float
    unknown_rate: float
    unknown: int
    n: int
    precision_floor: float
    precision_floor_met: bool
    scores: tuple[SampleScore, ...]
    folds: tuple[FoldMetrics, ...]
    identification: Mapping[str, Any]
    worst_failure: str
    selection_split: str = "loo"
    report_split: str = "oof"
    verification: VerificationMetrics | None = None
    f1_ci: tuple[float, float] | None = None

    @property
    def n_episodes(self) -> int:
        return len(self.folds)

    def thresholds(self) -> dict[str, float]:
        return {
            "match_floor": round(self.floor, 6),
            "match_margin": round(self.margin, 6),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "thresholds": self.thresholds(),
            "splits": {
                "selection": self.selection_split,
                "report": self.report_split,
            },
            "selection": {
                "precision_floor": round_metric(self.precision_floor),
                "precision_floor_met": self.precision_floor_met,
                "objective": "max_f1",
                "tie_break": "precision,floor,margin",
            },
            "overall": {
                "precision": round_metric(self.precision),
                "recall": round_metric(self.recall),
                "f1": round_metric(self.f1),
                "f1_ci95": (
                    None
                    if self.f1_ci is None
                    else [round_metric(self.f1_ci[0]), round_metric(self.f1_ci[1])]
                ),
                "unknown_rate": round_metric(self.unknown_rate),
                "unknown": self.unknown,
                "n": self.n,
            },
            "verification": (
                None if self.verification is None else self.verification.as_dict()
            ),
            "folds": [fold.as_dict() for fold in self.folds],
            "identification": dict(self.identification),
            "worst_failure": self.worst_failure,
            "n_samples": self.n,
            "n_episodes": self.n_episodes,
        }


@dataclass(frozen=True, slots=True)
class FramingConfig:
    """``[edit.framing]`` values; defaults are plan §11."""

    min_score: float = 0.8
    min_face_width: float = 0.03
    max_cy: float = 0.68
    min_track_support: float = 0.25


@dataclass(frozen=True, slots=True)
class AsdConfig:
    """``[edit.framing.asd]`` values; defaults are plan §9.3/§11."""

    floor: float = 0.5
    ratio: float = 1.4
    hold_s: float = 0.4
    min_run_s: float = 0.3


# -------------------------------------------------------------------- loading


def load_samples(path: Path | str) -> list[ClusterSample]:
    """Read a calibration JSON file.

    Accepted shapes: a list of records, or an object with a ``clusters`` list.
    A record needs ``episode_id`` (or ``episode``), ``cluster``, ``person_id``
    (or ``person``) and ``vector``.
    """

    source = Path(path)
    if not source.is_file():
        raise CalibrationError(f"calibration input is missing: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"{source} is not valid JSON: {exc}") from exc
    if isinstance(payload, dict):
        payload = payload.get("clusters")
    if not isinstance(payload, list):
        raise CalibrationError("calibration input must be a list of clusters")
    samples: list[ClusterSample] = []
    for index, record in enumerate(payload):
        if not isinstance(record, dict):
            raise CalibrationError(f"clusters[{index}] must be an object")
        episode_id = record.get("episode_id", record.get("episode"))
        person_id = record.get("person_id", record.get("person"))
        cluster = record.get("cluster")
        vector = record.get("vector")
        if not isinstance(episode_id, str) or not episode_id:
            raise CalibrationError(f"clusters[{index}].episode_id must be a non-empty string")
        if not isinstance(person_id, str) or not person_id:
            raise CalibrationError(f"clusters[{index}].person_id must be a non-empty string")
        if not isinstance(cluster, str) or not cluster:
            raise CalibrationError(f"clusters[{index}].cluster must be a non-empty string")
        array = _vector(vector, f"clusters[{index}].vector")
        samples.append(
            ClusterSample(
                episode_id=episode_id,
                cluster=cluster,
                person_id=person_id,
                vector=_unit(array),
            )
        )
    _validate_samples(samples)
    return samples


def _validate_samples(samples: Sequence[ClusterSample]) -> None:
    if not samples:
        raise CalibrationError("calibration needs at least one cluster")
    seen: set[tuple[str, str]] = set()
    dimension = int(np.asarray(samples[0].vector).size)
    for sample in samples:
        key = (sample.episode_id, sample.cluster)
        if key in seen:
            raise CalibrationError(
                f"duplicate cluster {sample.cluster!r} in episode {sample.episode_id!r}"
            )
        seen.add(key)
        size = int(np.asarray(sample.vector).size)
        if size != dimension:
            raise CalibrationError(
                f"cluster {sample.cluster!r} has dimension {size}, expected {dimension}"
            )
        _unit(sample.vector)


# ------------------------------------------------------------------- scoring


def loo_scores(samples: Sequence[ClusterSample]) -> list[SampleScore]:
    """Score every cluster against centroids from the other episodes."""

    _validate_samples(samples)
    by_episode: dict[str, list[ClusterSample]] = {}
    for sample in samples:
        by_episode.setdefault(sample.episode_id, []).append(sample)

    scores: list[SampleScore] = []
    for episode_id in sorted(by_episode):
        vectors: dict[str, list[np.ndarray]] = {}
        for sample in samples:
            if sample.episode_id == episode_id:
                continue
            vectors.setdefault(sample.person_id, []).append(_unit(sample.vector))
        centroids = {
            person: _unit(np.mean(vectors[person], axis=0)) for person in sorted(vectors)
        }
        for sample in sorted(by_episode[episode_id], key=lambda item: item.cluster):
            best_person, best_score, second_score = _best_and_second(
                _unit(sample.vector), centroids
            )
            scores.append(
                SampleScore(
                    episode_id=episode_id,
                    cluster=sample.cluster,
                    person_id=sample.person_id,
                    best_person=best_person,
                    best_score=best_score,
                    second_score=second_score,
                    margin=best_score - second_score,
                )
            )
    scores.sort(key=lambda item: (item.episode_id, item.cluster))
    return scores


def predict(sample: SampleScore, floor: float, margin: float) -> str | None:
    """Apply the matcher gate: floor and margin, otherwise unknown."""

    if sample.best_person is None:
        return None
    if sample.best_score + _EPS < floor:
        return None
    if sample.margin + _EPS < margin:
        return None
    return sample.best_person


def _best_and_second(
    vector: np.ndarray, centroids: Mapping[str, np.ndarray]
) -> tuple[str | None, float, float]:
    if not centroids:
        return None, -1.0, -1.0
    ranked = sorted(
        (
            (float(np.dot(vector, centroids[person])), person)
            for person in sorted(centroids)
        ),
        key=lambda item: (-item[0], item[1]),
    )
    best_score, best_person = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else -1.0
    return best_person, best_score, second_score


# --------------------------------------------------------------------- sweep


def calibrate(
    samples: Sequence[ClusterSample],
    *,
    report_samples: Sequence[ClusterSample] | None = None,
    selection_split: str = "loo",
    report_split: str = "oof",
    precision_floor: float = DEFAULT_PRECISION_FLOOR,
) -> CalibrationResult:
    """Sweep the gate on the selection split and report on a held-out split.

    ``samples`` is the selection split (in the training pipeline: clusters from
    the training episodes). ``report_samples`` is an optional disjoint split
    (the validation episodes); its clusters are scored against centroids from
    ``samples`` and every metric in the result is measured on them. Without it,
    both fields are out-of-fold leave-one-episode-out scores and the JSON says
    so explicitly.
    """

    if not 0.0 <= precision_floor <= 1.0:
        raise CalibrationError("precision_floor must be between 0 and 1")
    selection = loo_scores(samples)
    if not selection:
        raise CalibrationError("calibration produced no held-out clusters")
    if report_samples is not None:
        _require_disjoint_episodes(samples, report_samples)
        report = _score_against(samples, report_samples)
        if not report:
            raise CalibrationError("the report split produced no clusters")
    else:
        report = selection
        selection_split = "loo"
        report_split = "oof"

    floors = [index / 100.0 for index in range(FLOOR_START, FLOOR_STOP + 1, STEP)]
    margins = [index / 100.0 for index in range(MARGIN_START, MARGIN_STOP + 1, STEP)]

    best: tuple[tuple[float, float, float, float], float, float] | None = None
    best_any: tuple[tuple[float, float, float, float], float, float] | None = None
    for floor in floors:
        for margin in margins:
            tp, fp, fn, unknown = _counts(selection, floor, margin)
            precision, recall, f1 = prf(tp, fp, fn)
            key = (round(f1, 12), round(precision, 12), floor, margin)
            if best_any is None or key > best_any[0]:
                best_any = (key, floor, margin)
            if precision + _EPS >= precision_floor and (best is None or key > best[0]):
                best = (key, floor, margin)

    met = best is not None
    if best is None:
        assert best_any is not None  # the grid is non-empty
        best = best_any
    floor, margin = best[1], best[2]
    # Verification metrics describe the report split, scored against the
    # selection split; they are never a pool of both splits under a
    # selection/report label. The single-split CLI falls back to LOO.
    verification = (
        cross_split_metrics(samples, report_samples)
        if report_samples is not None
        else verification_metrics(samples)
    )
    return _result(
        report,
        floor=floor,
        margin=margin,
        precision_floor=precision_floor,
        precision_floor_met=met,
        selection_split=selection_split,
        report_split=report_split,
        verification=verification,
    )


def _require_disjoint_episodes(
    selection: Sequence[ClusterSample], report: Sequence[ClusterSample]
) -> None:
    shared = sorted(
        {sample.episode_id for sample in selection}
        & {sample.episode_id for sample in report}
    )
    if shared:
        raise CalibrationError(
            "selection and report episodes overlap: " + ", ".join(shared)
        )


def _score_against(
    centroids_source: Sequence[ClusterSample], items: Sequence[ClusterSample]
) -> list[SampleScore]:
    """Score ``items`` against person centroids built only from the other split."""

    vectors: dict[str, list[np.ndarray]] = {}
    for sample in centroids_source:
        vectors.setdefault(sample.person_id, []).append(_unit(sample.vector))
    centroids = {
        person: _unit(np.mean(items_for_person, axis=0))
        for person, items_for_person in sorted(vectors.items())
    }
    scores: list[SampleScore] = []
    for sample in sorted(items, key=lambda item: (item.episode_id, item.cluster)):
        best_person, best_score, second_score = _best_and_second(
            _unit(sample.vector), centroids
        )
        scores.append(
            SampleScore(
                episode_id=sample.episode_id,
                cluster=sample.cluster,
                person_id=sample.person_id,
                best_person=best_person,
                best_score=best_score,
                second_score=second_score,
                margin=best_score - second_score,
            )
        )
    return scores


def _result(
    scores: Sequence[SampleScore],
    *,
    floor: float,
    margin: float,
    precision_floor: float,
    precision_floor_met: bool,
    selection_split: str,
    report_split: str,
    verification: VerificationMetrics | None,
) -> CalibrationResult:
    tp, fp, fn, unknown = _counts(scores, floor, margin)
    precision, recall, f1 = prf(tp, fp, fn)
    total = len(scores)

    folds: list[FoldMetrics] = []
    for episode_id in sorted({score.episode_id for score in scores}):
        subset = [score for score in scores if score.episode_id == episode_id]
        fold_tp, fold_fp, fold_fn, fold_unknown = _counts(subset, floor, margin)
        fold_precision, fold_recall, fold_f1 = prf(fold_tp, fold_fp, fold_fn)
        folds.append(
            FoldMetrics(
                episode_id=episode_id,
                n=len(subset),
                precision=fold_precision,
                recall=fold_recall,
                f1=fold_f1,
                unknown_rate=fold_unknown / len(subset) if subset else 0.0,
            )
        )

    identification = _identification(scores, floor, margin)
    worst = _worst_failure(identification, unknown)
    return CalibrationResult(
        floor=floor,
        margin=margin,
        precision=precision,
        recall=recall,
        f1=f1,
        unknown_rate=unknown / total if total else 0.0,
        unknown=unknown,
        n=total,
        precision_floor=precision_floor,
        precision_floor_met=precision_floor_met,
        scores=tuple(scores),
        folds=tuple(folds),
        identification=identification,
        worst_failure=worst,
        selection_split=selection_split,
        report_split=report_split,
        verification=verification,
        f1_ci=_bootstrap_f1(scores, floor, margin),
    )


def _bootstrap_f1(
    scores: Sequence[SampleScore],
    floor: float,
    margin: float,
    *,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float] | None:
    """Percentile 95% interval of F1 at the fixed thresholds, or ``None``."""

    if len(scores) < BOOTSTRAP_MIN_TRIALS:
        return None
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(scores), len(scores))
        tp, fp, fn, _unknown = _counts([scores[int(index)] for index in pick], floor, margin)
        values.append(prf(tp, fp, fn)[2])
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _counts(
    scores: Sequence[SampleScore], floor: float, margin: float
) -> tuple[int, int, int, int]:
    tp = fp = fn = unknown = 0
    for score in scores:
        predicted = predict(score, floor, margin)
        if predicted is None:
            unknown += 1
            fn += 1
        elif predicted == score.person_id:
            tp += 1
        else:
            fp += 1
            fn += 1
    return tp, fp, fn, unknown


def _identification(
    scores: Sequence[SampleScore], floor: float, margin: float
) -> dict[str, Any]:
    """Reuse the M5 identification report on one-second synthetic segments."""

    reference: list[Segment] = []
    hypothesis: list[Segment] = []
    mapping: dict[str, str | None] = {}
    for index, score in enumerate(scores):
        start = float(index)
        reference.append(Segment(start_s=start, end_s=start + 1.0, speaker=score.person_id))
        cluster = f"{score.episode_id}:{score.cluster}"
        hypothesis.append(Segment(start_s=start, end_s=start + 1.0, speaker=cluster))
        mapping[cluster] = predict(score, floor, margin)
    result = compute_identification(
        reference, hypothesis, mapping, frame_s=1.0
    )
    return result.as_dict()


def _worst_failure(identification: Mapping[str, Any], unknown: int) -> str:
    confusion = identification.get("worst_confusion")
    if isinstance(confusion, dict):
        return (
            f"cluster {confusion['cluster']} confused with person "
            f"{confusion['reference_person']} "
            f"({format_seconds(float(confusion['seconds']))})"
        )
    if unknown:
        return f"no wrong names; {unknown} cluster(s) left unknown"
    return "no failures: every held-out cluster was named correctly"


# -------------------------------------------------------------------- outputs


def render_thresholds_toml(
    result: CalibrationResult,
    *,
    framing: FramingConfig | None = None,
    asd: AsdConfig | None = None,
) -> str:
    """Render plan §11's ``thresholds.toml`` with the measured thresholds."""

    frame = framing or FramingConfig()
    asd_config = asd or AsdConfig()
    floor = f"{float(result.floor):.2f}"
    margin = f"{float(result.margin):.2f}"
    return (
        "[show]\n"
        f"match_floor = {floor}\n"
        f"match_margin = {margin}\n"
        "\n"
        "[edit.framing]\n"
        f"min_score = {_fmt(frame.min_score)}\n"
        f"min_face_width = {_fmt(frame.min_face_width)}\n"
        f"max_cy = {_fmt(frame.max_cy)}\n"
        f"min_track_support = {_fmt(frame.min_track_support)}\n"
        "\n"
        "[edit.framing.asd]\n"
        f"floor = {_fmt(asd_config.floor)}\n"
        f"ratio = {_fmt(asd_config.ratio)}\n"
        f"hold_s = {_fmt(asd_config.hold_s)}\n"
        f"min_run_s = {_fmt(asd_config.min_run_s)}\n"
    )


def render_calibration_json(result: CalibrationResult) -> str:
    """Serialise the per-fold calibration report deterministically."""

    return json.dumps(result.as_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_outputs(
    directory: Path | str,
    result: CalibrationResult,
    *,
    framing: FramingConfig | None = None,
    asd: AsdConfig | None = None,
) -> tuple[Path, Path]:
    """Write ``thresholds.toml`` and ``calibration.json``; return both paths."""

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    thresholds = root / "thresholds.toml"
    calibration = root / "calibration.json"
    thresholds.write_text(
        render_thresholds_toml(result, framing=framing, asd=asd),
        encoding="utf-8",
        newline="\n",
    )
    calibration.write_text(
        render_calibration_json(result), encoding="utf-8", newline="\n"
    )
    return thresholds, calibration


# --------------------------------------------------------------------- helpers


def _vector(value: Any, label: str) -> np.ndarray:
    if not isinstance(value, list) or not value:
        raise CalibrationError(f"{label} must be a non-empty list of numbers")
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{label} must contain only numbers") from exc
    if not np.isfinite(array).all():
        raise CalibrationError(f"{label} contains a non-finite value")
    return array


def _unit(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise CalibrationError("an embedding has no dimensions")
    if not np.isfinite(array).all():
        raise CalibrationError("an embedding contains a non-finite value")
    norm = float(np.linalg.norm(array))
    if norm == 0.0 or not math.isfinite(norm):
        raise CalibrationError("an embedding is a zero vector")
    return array / norm


def _fmt(value: float, *, places: int = 4) -> str:
    text = f"{float(value):.{places}f}".rstrip("0").rstrip(".")
    if text in ("", "-0"):
        return "0"
    return text


def samples_from_mapping(records: Iterable[Mapping[str, Any]]) -> list[ClusterSample]:
    """Build validated samples from already-decoded records (worker helper)."""

    samples: list[ClusterSample] = []
    for index, record in enumerate(records):
        episode_id = str(record.get("episode_id", ""))
        cluster = str(record.get("cluster", ""))
        person_id = str(record.get("person_id", ""))
        if not episode_id or not cluster or not person_id:
            raise CalibrationError(f"sample {index} is missing episode/cluster/person")
        samples.append(
            ClusterSample(
                episode_id=episode_id,
                cluster=cluster,
                person_id=person_id,
                vector=_unit(_vector(record.get("vector"), f"sample[{index}].vector")),
            )
        )
    _validate_samples(samples)
    return samples


__all__ = [
    "AsdConfig",
    "CalibrationError",
    "CalibrationResult",
    "ClusterSample",
    "DEFAULT_PRECISION_FLOOR",
    "FoldMetrics",
    "FramingConfig",
    "SampleScore",
    "calibrate",
    "load_samples",
    "loo_scores",
    "predict",
    "render_calibration_json",
    "render_thresholds_toml",
    "samples_from_mapping",
    "write_outputs",
]
