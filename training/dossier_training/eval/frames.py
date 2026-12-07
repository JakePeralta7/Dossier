"""Frame-grid helpers shared by the evaluation metrics.

Frame model
-----------

A frame is the half-open interval ``[i * frame_s, (i + 1) * frame_s)``. A turn
is active in frame ``i`` when::

    start_s <= i * frame_s < end_s

and the number of frames covering a timeline is
``ceil(end / frame_s)`` for the latest end over all segments. Frames that start
before a turn starts are not active, so a turn that begins at 0.25 s with a
0.1 s grid first covers frame 3 (t = 0.30 s).

This is the only frame definition used by DER, speaker identification, and the
collar mask. Keeping it in one module is what makes the three metrics agree
about "the same 10 ms" of audio.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from .types import EvalInputError, Segment


def frame_count(segments: Iterable[Segment], frame_s: float) -> int:
    """Number of frames needed to cover ``segments`` at ``frame_s`` seconds."""

    if not math.isfinite(frame_s) or frame_s <= 0.0:
        raise EvalInputError("frame_s must be a positive finite number")
    end_s = max((segment.end_s for segment in segments), default=0.0)
    if end_s <= 0.0:
        return 0
    return int(math.ceil(end_s / frame_s - 1e-9))


def frame_span(segment: Segment, frame_s: float, n_frames: int) -> tuple[int, int]:
    """Half-open frame index range ``[start, stop)`` covered by ``segment``."""

    start = int(math.ceil(segment.start_s / frame_s - 1e-9))
    stop = int(math.ceil(segment.end_s / frame_s - 1e-9))
    return max(0, min(n_frames, start)), max(0, min(n_frames, stop))


def labels_for(segments: Iterable[Segment]) -> list[str]:
    """Sorted, unique speaker or cluster labels in ``segments``."""

    return sorted({segment.speaker for segment in segments})


def activity_matrix(
    segments: Sequence[Segment],
    labels: Sequence[str],
    n_frames: int,
    frame_s: float,
) -> np.ndarray:
    """Boolean ``(n_frames, len(labels))`` matrix of active labels per frame."""

    index = {label: column for column, label in enumerate(labels)}
    matrix = np.zeros((n_frames, len(labels)), dtype=np.bool_)
    for segment in segments:
        column = index[segment.speaker]
        start, stop = frame_span(segment, frame_s, n_frames)
        if stop > start:
            matrix[start:stop, column] = True
    return matrix


def scoring_mask(
    reference: Sequence[Segment],
    n_frames: int,
    frame_s: float,
    collar_s: float,
    ignore_overlap: bool,
) -> np.ndarray:
    """Boolean mask of frames that DER is allowed to score.

    Two exclusions are applied, in this order:

    1. **Collar.** A frame is excluded when its start time is strictly closer
       than ``collar_s`` seconds to any reference turn boundary (a start or an
       end). Collars are anchored on the reference, never on the hypothesis:
       ``|i * frame_s - boundary| < collar_s``.
    2. **Overlap.** When ``ignore_overlap`` is true, a frame is excluded when
       two or more reference speakers are active. Frames with no reference
       speech are *kept*: false alarms are scored there.
    """

    if not math.isfinite(collar_s) or collar_s < 0.0:
        raise EvalInputError("collar_s must be a non-negative finite number")
    mask = np.ones(n_frames, dtype=np.bool_)
    if collar_s > 0.0 and n_frames > 0:
        times = np.arange(n_frames, dtype=np.float64) * frame_s
        for segment in reference:
            for boundary in (segment.start_s, segment.end_s):
                first = max(0, int(math.floor((boundary - collar_s) / frame_s)) - 1)
                last = min(n_frames, int(math.ceil((boundary + collar_s) / frame_s)) + 1)
                if last > first:
                    close = np.abs(times[first:last] - boundary) < collar_s
                    mask[first:last] &= ~close
    if ignore_overlap and n_frames > 0:
        reference_labels = labels_for(reference)
        reference_matrix = activity_matrix(reference, reference_labels, n_frames, frame_s)
        mask &= reference_matrix.sum(axis=1) < 2
    return mask
