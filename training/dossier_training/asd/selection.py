"""Torch-free epoch selection and threshold calibration for the ASD trainer.

Keeping this out of :mod:`dossier_training.asd.train` means the selection rules
are testable in the base environment, without torch or a GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..eval.asd import AsdFrame
from ..eval.util import prf

#: Threshold ties prefer the higher threshold, then the higher precision.
THRESHOLD_TIE_BREAK = "f1, then precision, then threshold"


class SelectionError(ValueError):
    """There is nothing to select from."""


def select_best_epoch(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The validation-best epoch record.

    Primary metric is ``val_ap`` (higher is better). Ties break on the lower
    ``val_loss``, then on the earlier epoch, so the choice is deterministic and
    a later epoch with worse validation never wins.
    """

    if not records:
        raise SelectionError("cannot select an epoch from an empty history")
    return max(
        records,
        key=lambda record: (
            float(record["val_ap"]),
            -float(record["val_loss"]),
            -int(record["epoch"]),
        ),
    )


def calibrate_threshold(frames: Sequence[AsdFrame]) -> float:
    """The threshold with the best F1 on these frames.

    Ties prefer the higher precision, then the higher threshold (more
    conservative). Callers must pass a split disjoint from the one they report
    on.
    """

    if not frames:
        raise SelectionError("cannot calibrate a threshold without frames")
    best_key: tuple[float, float, float] | None = None
    best_threshold = 0.0
    for threshold in sorted({frame.score for frame in frames}, reverse=True):
        precision, recall, f1 = prf_at(frames, threshold)
        key = (f1, precision, threshold)
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
    return best_threshold


def prf_at(frames: Sequence[AsdFrame], threshold: float) -> tuple[float, float, float]:
    """``(precision, recall, f1)`` for a positive decision at ``threshold``."""

    true_positive = sum(1 for frame in frames if frame.ref and frame.score >= threshold)
    false_positive = sum(
        1 for frame in frames if not frame.ref and frame.score >= threshold
    )
    false_negative = sum(1 for frame in frames if frame.ref and frame.score < threshold)
    return prf(true_positive, false_positive, false_negative)


__all__ = [
    "SelectionError",
    "THRESHOLD_TIE_BREAK",
    "calibrate_threshold",
    "prf_at",
    "select_best_epoch",
]
