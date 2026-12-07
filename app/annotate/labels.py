"""``labels/people.json`` and ``labels/faces.json`` read/write helpers.

The label JSON files are the exportable half of an episode: only confirmed
person matches reach them. The renderers are deterministic (sorted keys, no
timestamps) so exporting the same rows twice produces byte-identical files.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


class LabelParseError(ValueError):
    """A label JSON file does not have the expected shape."""


def consent_granted(consent: Mapping[str, Any] | None) -> bool:
    """Whether a ``person.consent`` object records a grant.

    M4 label exports include the consent object but do not block on it; the M8
    Pensieve export will refuse a person whose consent is not granted.
    """

    if not consent:
        return False
    return consent.get("granted") is True or consent.get("status") == "granted"


@dataclass(frozen=True, slots=True)
class PersonLabel:
    id: str
    name: str
    role: str
    aliases: tuple[str, ...]
    consent: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FaceLabel:
    person_id: str
    track_id: str
    source_id: str
    source_key: str
    start_s: float
    end_s: float
    cx: float
    cy: float
    w: float
    h: float
    quality: float


def render_people(people: Iterable[PersonLabel]) -> str:
    payload = [
        {
            "id": person.id,
            "name": person.name,
            "role": person.role,
            "aliases": list(person.aliases),
            "consent": person.consent,
        }
        for person in people
    ]
    return _dump(payload)


def parse_people(text: str) -> list[PersonLabel]:
    payload = _load_list(text, "people.json")
    people: list[PersonLabel] = []
    for index, item in enumerate(payload):
        record = _record(item, "people.json", index)
        people.append(
            PersonLabel(
                id=_required_str(record, "id", "people.json", index),
                name=_required_str(record, "name", "people.json", index),
                role=_optional_str(record, "role", "people.json", index),
                aliases=tuple(_string_list(record, "aliases", "people.json", index)),
                consent=_consent(record, "people.json", index),
            )
        )
    return people


def render_faces(faces: Iterable[FaceLabel]) -> str:
    payload = [
        {
            "person_id": face.person_id,
            "track_id": face.track_id,
            "source_id": face.source_id,
            "source_key": face.source_key,
            "start_s": face.start_s,
            "end_s": face.end_s,
            "box": {
                "cx": face.cx,
                "cy": face.cy,
                "w": face.w,
                "h": face.h,
            },
            "quality": face.quality,
        }
        for face in faces
    ]
    return _dump(payload)


def parse_faces(text: str) -> list[FaceLabel]:
    payload = _load_list(text, "faces.json")
    faces: list[FaceLabel] = []
    for index, item in enumerate(payload):
        record = _record(item, "faces.json", index)
        box = record.get("box")
        if not isinstance(box, dict):
            raise LabelParseError(f"faces.json[{index}].box must be an object")
        faces.append(
            FaceLabel(
                person_id=_required_str(record, "person_id", "faces.json", index),
                track_id=_required_str(record, "track_id", "faces.json", index),
                source_id=_required_str(record, "source_id", "faces.json", index),
                source_key=_optional_str(record, "source_key", "faces.json", index),
                start_s=_required_float(record, "start_s", "faces.json", index),
                end_s=_required_float(record, "end_s", "faces.json", index),
                cx=_number(box, "cx", f"faces.json[{index}].box.cx"),
                cy=_number(box, "cy", f"faces.json[{index}].box.cy"),
                w=_number(box, "w", f"faces.json[{index}].box.w"),
                h=_number(box, "h", f"faces.json[{index}].box.h"),
                quality=_required_float(record, "quality", "faces.json", index),
            )
        )
    return faces


def _dump(payload: Any) -> str:
    return json.dumps(
        payload, indent=2, ensure_ascii=False, sort_keys=True
    ) + "\n"


def _load_list(text: str, name: str) -> list[Any]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LabelParseError(f"{name} is not valid JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise LabelParseError(f"{name} must contain a top-level list")
    return payload


def _record(item: Any, name: str, index: int) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise LabelParseError(f"{name}[{index}] must be an object")
    return item


def _required_str(
    record: Mapping[str, Any], key: str, name: str, index: int
) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise LabelParseError(f"{name}[{index}].{key} must be a non-empty string")
    return value


def _optional_str(
    record: Mapping[str, Any], key: str, name: str, index: int
) -> str:
    value = record.get(key, "")
    if not isinstance(value, str):
        raise LabelParseError(f"{name}[{index}].{key} must be a string")
    return value


def _required_float(
    record: Mapping[str, Any], key: str, name: str, index: int
) -> float:
    return _number(record, key, f"{name}[{index}].{key}")


def _number(record: Mapping[str, Any], key: str, label: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LabelParseError(f"{label} must be a number")
    return float(value)


def _string_list(
    record: Mapping[str, Any], key: str, name: str, index: int
) -> list[str]:
    value = record.get(key, [])
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise LabelParseError(f"{name}[{index}].{key} must be a list of strings")
    return value


def _consent(
    record: Mapping[str, Any], name: str, index: int
) -> dict[str, Any]:
    value = record.get("consent", {})
    if not isinstance(value, dict):
        raise LabelParseError(f"{name}[{index}].consent must be an object")
    return value


__all__ = [
    "FaceLabel",
    "LabelParseError",
    "PersonLabel",
    "consent_granted",
    "parse_faces",
    "parse_people",
    "render_faces",
    "render_people",
]
