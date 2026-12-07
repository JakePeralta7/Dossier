"""Small numeric helpers used by the report renderers."""

from __future__ import annotations

_DECIMALS = 6


def round_metric(value: float) -> float:
    """Round a metric for a deterministic, compact report.

    Negative zero is normalised to ``0.0`` so two runs cannot produce different
    JSON text for the same underlying value.
    """

    rounded = round(float(value), _DECIMALS)
    return 0.0 if rounded == 0.0 else rounded


def format_seconds(value: float) -> str:
    """Format seconds with one decimal place for human-readable sentences."""

    return f"{float(value):.1f} s"


def prf(
    true_positive: float, false_positive: float, false_negative: float
) -> tuple[float, float, float]:
    """Return ``(precision, recall, f1)`` from second or frame counts.

    ``precision = TP / (TP + FP)`` and ``recall = TP / (TP + FN)``. A zero
    denominator yields ``0.0``; ``F1 = 2PR / (P + R)`` and is ``0.0`` when
    ``P + R == 0``.
    """

    predicted = true_positive + false_positive
    supported = true_positive + false_negative
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / supported if supported else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
