"""Value types shared by the Dossier evaluation core.

The evaluation code is deliberately dependency-light: the only third-party
package is ``numpy``. Inputs are plain Python dataclasses so the metrics can be
driven from RTTM files, from tests, or from a future training loop without
pulling in the web application.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class EvalInputError(ValueError):
    """An evaluation input is malformed or internally inconsistent."""


@dataclass(frozen=True, slots=True)
class Segment:
    """One labelled speaker interval, in seconds.

    ``speaker`` is a confirmed person id in a reference file and a cluster name
    in a hypothesis file. Intervals are half-open at the frame level: see
    :mod:`dossier_training.eval.frames`.
    """

    start_s: float
    end_s: float
    speaker: str

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_s) or not math.isfinite(self.end_s):
            raise EvalInputError("segment bounds must be finite")
        if self.start_s < 0.0:
            raise EvalInputError("segment start must not be negative")
        if self.end_s < self.start_s:
            raise EvalInputError("segment end must be greater than or equal to start")
        if not isinstance(self.speaker, str) or not self.speaker:
            raise EvalInputError("segment speaker must be a non-empty string")

    @property
    def duration_s(self) -> float:
        """Length of the interval in seconds."""

        return self.end_s - self.start_s


@dataclass(frozen=True, slots=True)
class SpeakerPrediction:
    """A hypothesis cluster assigned to a roster person.

    ``person_id`` is ``None`` when the cluster is unknown: the diarizer found a
    speaker but no confirmed roster identity matched it.
    """

    cluster: str
    person_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.cluster, str) or not self.cluster:
            raise EvalInputError("prediction cluster must be a non-empty string")
        if self.person_id is not None and (
            not isinstance(self.person_id, str) or not self.person_id
        ):
            raise EvalInputError("prediction person_id must be a non-empty string or None")
