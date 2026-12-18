"""Shared vector pooling math for the track pipelines.

One home for the robust trimmed quality-weighted centroid used by the face
and voice embedding paths. Weights are supplied by the caller (already
clamped to [0, 1]); nothing here reads settings, the database or a store.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.services.track_refs import _norm

#: Minimum sample count before the lowest-cosine quartile is trimmed.
TRIM_MIN_SAMPLES = 4


@dataclass(frozen=True, slots=True)
class PooledCentroid:
    """A unit centroid plus the samples that survived trimming."""

    vector: np.ndarray
    kept_indices: tuple[int, ...]
    total_weight: float


def unit_vector(values: Sequence[float] | None) -> tuple[float, ...] | None:
    """L2-normalised copy, or ``None`` when missing/empty/unusable.

    One rule for every caller: ``None``/empty input, booleans, non-numeric
    elements (no string coercion), non-finite values and a zero or
    non-finite norm all return ``None`` instead of raising. Integers,
    floats and numpy floating scalars are accepted through
    :class:`numbers.Real`.
    """

    if values is None or len(values) == 0:
        return None
    normalised: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            return None
        number = float(value)
        if not math.isfinite(number):
            return None
        normalised.append(number)
    norm = math.sqrt(sum(number * number for number in normalised))
    if norm == 0.0 or not math.isfinite(norm):
        return None
    return tuple(number / norm for number in normalised)


def cosine(left: Sequence[float] | None, right: Sequence[float] | None) -> float | None:
    """Cosine similarity, or ``None`` for missing/mismatched/unusable vectors."""

    if left is None or right is None or len(left) != len(right):
        return None
    left_unit = unit_vector(left)
    right_unit = unit_vector(right)
    if left_unit is None or right_unit is None:
        return None
    return float(sum(a * b for a, b in zip(left_unit, right_unit, strict=True)))


def trimmed_weighted_centroid(
    units: Sequence[np.ndarray], weights: Sequence[float]
) -> PooledCentroid:
    """Robust trimmed quality-weighted mean of unit vectors, re-normalised.

    With at least four samples the ``floor(n / 4)`` samples whose cosine to the
    (re-normalised) component-wise median is lowest are trimmed (ties drop the
    earlier sample first); a degenerate median skips trimming. The surviving
    weighted mean is re-normalised; when every surviving weight is 0 the plain
    mean is used so the centroid stays defined.
    """

    if len(units) != len(weights) or not units:
        raise ValueError("units and weights must be non-empty and aligned")
    kept = list(range(len(units)))
    if len(units) >= TRIM_MIN_SAMPLES:
        median = np.asarray(np.median(np.stack(units), axis=0), dtype=np.float64)
        median_norm = float(np.linalg.norm(median))
        if median_norm > 0.0 and math.isfinite(median_norm):
            median_unit = median / median_norm
            cosines = [float(unit @ median_unit) for unit in units]
            drop_count = len(units) // TRIM_MIN_SAMPLES
            lowest = set(sorted(range(len(units)), key=lambda i: (cosines[i], i))[:drop_count])
            kept = [index for index in kept if index not in lowest]
    total_weight = sum(float(weights[index]) for index in kept)
    if total_weight <= 0.0:
        mean = np.asarray(np.mean([units[index] for index in kept], axis=0), dtype=np.float32)
    else:
        mean = np.asarray(
            sum(float(weights[index]) * units[index] for index in kept) / total_weight,
            dtype=np.float32,
        )
    return PooledCentroid(
        vector=(mean / _norm(mean)).astype(np.float32),
        kept_indices=tuple(kept),
        total_weight=total_weight,
    )
