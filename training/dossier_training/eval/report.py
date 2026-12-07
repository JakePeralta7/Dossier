"""Deterministic report assembly and human text for the eval CLI.

``build_report`` runs the three metrics on one episode and returns a JSON-safe
dictionary with ``der``, ``identification``, ``asd``, ``worst_failure``, and a
short ``summary``. There are no clock timestamps, paths, host names, or random
values in the report body: two runs over the same inputs produce byte-identical
JSON when serialised with :func:`dumps_report`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from .asd import AsdFrame, compute_asd
from .der import compute_der
from .identification import compute_identification
from .types import Segment
from .util import format_seconds


def build_report(
    reference: Sequence[Segment],
    hypothesis: Sequence[Segment],
    mapping: Mapping[str, str | None] | None = None,
    asd_frames: Sequence[AsdFrame] | None = None,
    *,
    frame_s: float = 0.01,
    collar_s: float = 0.25,
    ignore_overlap: bool = True,
) -> dict[str, Any]:
    """Evaluate one episode and return the report dictionary.

    ``hypothesis`` may be the same list as ``reference`` (the CLI does this
    when ``--hypothesis`` is omitted): that is a useful smoke test with DER 0
    and identification F1 1. ``worst_failure`` prefers a wrong name over a
    missed speaker, then a diarization confusion, and finally reports that
    there was no failure.
    """

    der = compute_der(
        reference,
        hypothesis,
        mapping,
        frame_s=frame_s,
        collar_s=collar_s,
        ignore_overlap=ignore_overlap,
    )
    identification = compute_identification(
        reference, hypothesis, mapping, frame_s=frame_s
    )
    if asd_frames is None:
        asd: dict[str, Any] = {
            "available": False,
            "reason": "no asd input supplied",
        }
    else:
        asd = compute_asd(asd_frames).as_dict()

    worst_failure = _worst_failure(der, identification)
    report: dict[str, Any] = {
        "der": der.as_dict(),
        "identification": identification.as_dict(),
        "asd": asd,
        "worst_failure": worst_failure,
    }
    report["summary"] = render_text(report)
    return report


def _worst_failure(der: Any, identification: Any) -> str:
    confusion = identification.worst_confusion
    if confusion is not None:
        return (
            f"cluster {confusion.cluster} confused with person "
            f"{confusion.reference_person} ({format_seconds(confusion.seconds)})"
        )
    missed = identification.worst_missed_speaker
    if missed is not None:
        return f"person {missed.person} missed ({format_seconds(missed.seconds)})"
    diarization = der.worst_confusion
    if diarization is not None:
        return (
            f"cluster {diarization.cluster} confused with person "
            f"{diarization.reference_person} "
            f"({format_seconds(diarization.seconds)})"
        )
    return "no failures: diarization and identification agree"


def render_text(report: Mapping[str, Any]) -> str:
    """Render the short human summary embedded in the report."""

    der = report["der"]
    identification = report["identification"]
    asd = report["asd"]
    lines = [
        "Dossier eval report",
        (
            f"DER {der['der']:.4f} "
            f"(miss {der['miss_s']:.2f} s, "
            f"false alarm {der['false_alarm_s']:.2f} s, "
            f"confusion {der['confusion_s']:.2f} s)"
        ),
        (
            f"ID micro P {identification['micro']['precision']:.4f} / "
            f"R {identification['micro']['recall']:.4f} / "
            f"F1 {identification['micro']['f1']:.4f}; "
            f"unknown rate {identification['unknown_rate']:.4f}"
        ),
    ]
    if asd.get("available"):
        lines.append(
            f"ASD F1 {asd['f1']:.4f} at threshold {asd['best_threshold']:.4f}; "
            f"AP {asd['map']:.4f}"
        )
    else:
        lines.append("ASD not evaluated")
    lines.append(f"Worst failure: {report['worst_failure']}")
    return "\n".join(lines)


def dumps_report(report: Mapping[str, Any]) -> str:
    """Serialise a report deterministically (sorted keys, trailing newline)."""

    return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
