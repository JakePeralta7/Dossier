"""File readers for the eval CLI.

The reference files are the M4 export shapes:

* ``turns.rttm`` / any RTTM: ten-column ``SPEAKER`` records where field 8 is a
  confirmed person id (reference) or a diarizer cluster name (hypothesis).
* a cluster mapping JSON object ``{"<cluster>": "<person id>" | null}``.
* an ASD JSON document in one of the shapes documented in
  :mod:`dossier_training.eval.asd`.

Every reader raises :class:`EvalInputError` with a line or field in the message
so the CLI can exit 2 with a useful explanation instead of a traceback.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .asd import AsdFrame
from .types import EvalInputError, Segment

_RTTM_FIELDS = 10


def _read_text(path: str | Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise EvalInputError(f"cannot read {path}: {exc}") from exc


def parse_rttm(text: str) -> list[Segment]:
    """Parse ten-field ``SPEAKER`` records into :class:`Segment` values.

    Blank lines and lines starting with ``#`` are ignored, matching the M4
    writer/parser. Field 8 (index 7) carries the person id or cluster name.
    """

    segments: list[Segment] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != _RTTM_FIELDS or fields[0] != "SPEAKER":
            raise EvalInputError(
                f"line {lineno}: expected a {_RTTM_FIELDS}-field SPEAKER record"
            )
        try:
            start_s = float(fields[3])
            duration_s = float(fields[4])
        except ValueError as exc:
            raise EvalInputError(
                f"line {lineno}: start and duration must be numeric"
            ) from exc
        if not math.isfinite(start_s) or not math.isfinite(duration_s):
            raise EvalInputError(f"line {lineno}: start and duration must be finite")
        if start_s < 0.0 or duration_s < 0.0:
            raise EvalInputError(
                f"line {lineno}: start and duration must not be negative"
            )
        speaker = fields[7]
        if not speaker or speaker == "<NA>":
            raise EvalInputError(
                f"line {lineno}: field 8 must name a person or cluster"
            )
        segments.append(
            Segment(start_s=start_s, end_s=start_s + duration_s, speaker=speaker)
        )
    return segments


def load_rttm(path: str | Path) -> list[Segment]:
    """Read and parse an RTTM file."""

    return parse_rttm(_read_text(path))


def parse_mapping(text: str) -> dict[str, str | None]:
    """Parse a cluster-to-person mapping JSON object.

    The document is a single object::

        {"cluster_3": "person_123", "cluster_4": null}

    ``null`` means the cluster is a known diarization cluster whose person is
    unknown. A cluster omitted from the object is unknown too.
    """

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EvalInputError(f"mapping is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvalInputError("mapping must be a JSON object of cluster to person")
    mapping: dict[str, str | None] = {}
    for cluster, person in payload.items():
        if not isinstance(cluster, str) or not cluster:
            raise EvalInputError("mapping keys must be non-empty strings")
        if person is not None and (not isinstance(person, str) or not person):
            raise EvalInputError(
                f"mapping[{cluster!r}] must be a non-empty string or null"
            )
        mapping[cluster] = person
    return mapping


def load_mapping(path: str | Path) -> dict[str, str | None]:
    """Read and parse a cluster mapping file."""

    return parse_mapping(_read_text(path))


def _frame_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvalInputError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise EvalInputError(f"{label} must be finite")
    return number


def _frame_label(value: Any, label: str) -> int:
    number = _frame_number(value, label)
    if number not in (0.0, 1.0):
        raise EvalInputError(f"{label} must be 0 or 1")
    return int(number)


def _asd_frame(record: Any, index: int) -> AsdFrame:
    if not isinstance(record, dict):
        raise EvalInputError(f"asd frames[{index}] must be an object")
    for key in ("t", "ref", "score"):
        if key not in record:
            raise EvalInputError(f"asd frames[{index}] is missing {key!r}")
    return AsdFrame(
        t=_frame_number(record["t"], f"asd frames[{index}].t"),
        ref=_frame_label(record["ref"], f"asd frames[{index}].ref"),
        score=_frame_number(record["score"], f"asd frames[{index}].score"),
    )


def parse_asd(text: str) -> list[AsdFrame]:
    """Parse the canonical ``{"frames": [...]}`` or parallel-array ASD JSON."""

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EvalInputError(f"asd input is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvalInputError("asd input must be a JSON object")
    if "frames" in payload:
        records = payload["frames"]
        if not isinstance(records, list):
            raise EvalInputError("asd frames must be a list")
        return [_asd_frame(record, index) for index, record in enumerate(records)]
    keys = ("t", "ref", "score")
    if all(key in payload for key in keys):
        columns = [payload[key] for key in keys]
        if not all(isinstance(column, list) for column in columns):
            raise EvalInputError("asd t/ref/score must all be lists")
        lengths = {len(column) for column in columns}
        if len(lengths) != 1:
            raise EvalInputError("asd t/ref/score lists must have equal length")
        return [
            AsdFrame(
                t=_frame_number(t, f"asd t[{index}]"),
                ref=_frame_label(ref, f"asd ref[{index}]"),
                score=_frame_number(score, f"asd score[{index}]"),
            )
            for index, (t, ref, score) in enumerate(zip(*columns, strict=True))
        ]
    raise EvalInputError(
        "asd input must contain either a 'frames' list or parallel t/ref/score lists"
    )


def load_asd(path: str | Path) -> list[AsdFrame]:
    """Read and parse an ASD JSON file."""

    return parse_asd(_read_text(path))
