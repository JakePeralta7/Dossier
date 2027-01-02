"""Roster export bundle helpers and Dossier-owned manifest/rendering.

This module holds the neutral, Dossier-owned bundle format: roster JSON rows,
thresholds/README/notices rendering, and manifest materialisation. It contains
no database or object-store access and no foreign application schema.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID

from app.config import settings
from app.core.consent import ConsentError, consent_state, require_active
from app.core.exceptions import InvalidOperationError
from app.media.storage import slugify
from app.models.mic import Mic
from app.models.person import Person
from app.models.seat import Seat
from app.models.show import Show
from app.services.exporting import file_digest

BUNDLE_KIND = "dossier.roster_export_bundle"
BUNDLE_SCHEMA_VERSION = "1.0.0"
MANIFEST_NAME = "manifest.json"
ROSTER_NAME = "roster.json"
THRESHOLDS_NAME = "thresholds.json"
README_NAME = "README.md"
NOTICES_NAME = "THIRD_PARTY_NOTICES.md"
WEIGHTS_DIR_NAME = "weights"

WEIGHT_NAMES: dict[str, str] = {"voice": "voice.onnx", "asd": "asd.pt"}

FRAMING_MIN_TRACK_SUPPORT = 0.25
"""``framing.min_track_support`` default; plan §11 fixed it and Settings has
no knob for it (yet)."""


@dataclass(frozen=True, slots=True)
class WeightSource:
    """One copied model file and the ``model`` row it came from."""

    kind: str
    filename: str
    model_id: UUID
    model_name: str
    model_version: str
    source_path: Path
    size_bytes: int


def split_by_consent(
    people: Sequence[Person],
    *,
    purpose: str = "roster_export",
) -> tuple[list[Person], list[str]]:
    """Partition the roster for a consent purpose.

    Each skipped entry names the person, their id and why: the derived consent
    state, or that an active record is not scoped for the purpose.
    """

    exported: list[Person] = []
    skipped: list[str] = []
    for person in sorted(people, key=lambda row: (row.name.casefold(), str(row.id))):
        state = consent_state(person.consent)
        if state != "active":
            skipped.append(f"{person.name} ({person.id}): {state}")
            continue
        try:
            require_active(person.consent, purpose=purpose)
        except ConsentError as exc:
            skipped.append(f"{person.name} ({person.id}): {exc}")
            continue
        exported.append(person)
    return exported, skipped


def person_rows(people: Sequence[Person]) -> list[dict[str, object]]:
    return [
        {
            "id": str(person.id),
            "name": person.name,
            "role": person.role,
            "aliases": list(person.aliases),
            "created_at": _iso(person.created_at),
        }
        for person in people
    ]


def seat_rows(seats: Sequence[Seat]) -> list[dict[str, object]]:
    return [
        {
            "person_id": str(seat.person_id),
            "camera_key": seat.camera_key,
            "cx": float(seat.cx),
            "cy": float(seat.cy),
            "confidence": float(seat.confidence),
            "updated_at": _iso(seat.updated_at),
        }
        for seat in seats
    ]


def mic_rows(mics: Sequence[Mic]) -> list[dict[str, object]]:
    return [
        {
            "person_id": str(mic.person_id),
            "track_title": mic.track_title,
            "gain_db": None if mic.gain_db is None else float(mic.gain_db),
        }
        for mic in mics
    ]


def _iso(value: datetime) -> str:
    return value.isoformat()


def export_directory(exports_dir: Path | str, show_name: str) -> Path:
    """``<exports>/<show-slug>``, with the shared slug helper as the guard."""

    root = Path(exports_dir).resolve()
    name = slugify(show_name, fallback="show")
    target = (root / name).resolve()
    if target.parent != root or target.name in {"", ".", ".."}:
        raise InvalidOperationError(
            f"show name {show_name!r} does not produce a safe export directory"
        )
    return target


def render_thresholds(*, floor: float, margin: float) -> dict[str, object]:
    """Structured thresholds payload (Dossier-owned)."""

    return {
        "match": {"match_floor": round(float(floor), 6), "match_margin": round(float(margin), 6)},
        "framing": {
            "min_score": round(float(settings.face_score_floor), 6),
            "min_face_width": round(float(settings.face_min_width), 6),
            "max_cy": round(float(settings.face_max_cy), 6),
            "min_track_support": round(float(FRAMING_MIN_TRACK_SUPPORT), 6),
        },
        "asd": {
            "floor": round(float(settings.asd_floor), 6),
            "ratio": round(float(settings.asd_ratio), 6),
            "hold_s": round(float(settings.asd_hold_s), 6),
            "min_run_s": round(float(settings.asd_min_run_s), 6),
        },
    }


def render_readme(
    *,
    show: Show,
    person_count: int,
    seat_count: int,
    mic_count: int,
    skipped: Sequence[str],
    warnings: Sequence[str],
    threshold_source: str,
    floor: float,
    margin: float,
    weights: Sequence[WeightSource],
    weights_note: str | None,
) -> str:
    lines = [
        f"# Dossier roster export bundle — {show.name}",
        "",
        "Written by Dossier's roster export bundle. This bundle is Dossier-owned",
        "and contains roster mapping data only (no biometrics, no media).",
        "",
        "## Roster",
        "",
        f"- People: {person_count}",
        f"- Seats: {seat_count}",
        f"- Microphones: {mic_count}",
        f"- Skipped (no active consent for roster_export): {len(skipped)}",
    ]
    lines.extend(f"  - {name}" for name in skipped)
    lines += [
        "",
        "## Thresholds",
        "",
        f"Source: {threshold_source}",
        f"- match_floor: {floor}",
        f"- match_margin: {margin}",
        "",
        "## Weights",
        "",
    ]
    if weights:
        for weight in weights:
            lines.append(
                f"- `{WEIGHTS_DIR_NAME}/{weight.filename}` <- {weight.kind} model "
                f"{weight.model_name!r} version {weight.model_version!r} "
                f"({weight.size_bytes} bytes, sha256 recorded in manifest)"
            )
    else:
        lines.append("- No model files were copied.")
    if weights_note:
        lines += ["", weights_note]
    lines += ["", "## Warnings", ""]
    lines.extend(f"- {warning}" for warning in warnings)
    if not warnings:
        lines.append("- None.")
    lines += [
        "",
        "## Contents",
        "",
        f"- `{MANIFEST_NAME}`: Dossier-owned bundle manifest (kind/version/provenance/checksums).",
        f"- `{ROSTER_NAME}`: neutral roster mapping data (people, seats, mics).",
        f"- `{THRESHOLDS_NAME}`: match/framing/ASD thresholds used for this export.",
        f"- `{WEIGHTS_DIR_NAME}/`: requested model weight files (when available).",
        f"- `{NOTICES_NAME}`: third-party notices for tools/model families used by Dossier.",
        "",
        "No faceprints, no voiceprints, no embeddings, no media and no masters are included.",
        "",
    ]
    return "\n".join(lines)


def render_notices() -> str:
    return (
        "# Third-party notices\n"
        "\n"
        "This bundle was produced by Dossier. The following third-party "
        "components and model families are used by Dossier's analysis and "
        "training pipeline. Read each upstream model card and licence before "
        "redistributing anything listed here.\n"
        "\n"
        "- **Light-ASD** (active speaker detection): MIT.\n"
        "- **3D-Speaker** (speaker embeddings, ERes2Net): Apache-2.0.\n"
        "- **YuNet** face detection (OpenCV Zoo): MIT.\n"
        "- **sherpa-onnx** (segmentation and embedding runtime): Apache-2.0.\n"
        "- **ffmpeg** (media decode): LGPL by default; builds with GPL "
        "components are GPL. Dossier invokes ffmpeg but does not redistribute "
        "it.\n"
        "\n"
        "Model weights are not part of Dossier's source and keep their upstream "
        "terms; this file makes no new licence claims.\n"
    )


def build_roster_payload(
    *,
    show: Show,
    people: Sequence[Person],
    seats: Sequence[Seat],
    mics: Sequence[Mic],
) -> dict[str, object]:
    return {
        "roster_kind": "dossier.roster",
        "roster_schema_version": "1.0.0",
        "show": {"id": str(show.id), "name": show.name},
        "people": person_rows(people),
        "seats": seat_rows(seats),
        "mics": mic_rows(mics),
    }


def file_inventory(root: Path) -> dict[str, dict[str, int | str]]:
    """SHA-256 and size of every file under ``root``, keyed by POSIX path."""

    digests: dict[str, dict[str, int | str]] = {}
    for path in sorted(path for path in root.rglob("*") if path.is_file()):
        digests[path.relative_to(root).as_posix()] = file_digest(path)
    return digests


def build_manifest(
    *,
    bundle_id: str,
    created_at: str,
    dossier_version: str,
    git_sha: str | None,
    show: Show,
    exported_people: Sequence[Person],
    seat_count: int,
    mic_count: int,
    skipped: Sequence[str],
    warnings: Sequence[str],
    threshold_source: str,
    floor: float,
    margin: float,
    weights: Sequence[WeightSource],
    files: dict[str, dict[str, int | str]],
) -> dict[str, object]:
    producer: dict[str, object] = {"app": "dossier", "version": dossier_version}
    if git_sha:
        producer["git_sha"] = git_sha
    return {
        "bundle_kind": BUNDLE_KIND,
        "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "created_at": created_at,
        "producer": producer,
        "source": {"show_id": str(show.id), "show_name": show.name},
        "counts": {
            "people": len(exported_people),
            "seats": seat_count,
            "mics": mic_count,
            "skipped_people": len(skipped),
        },
        "skipped_people": list(skipped),
        "warnings": list(warnings),
        "thresholds": {
            "source": threshold_source,
            "match_floor": float(floor),
            "match_margin": float(margin),
        },
        "weights": [
            {
                "kind": weight.kind,
                "filename": f"{WEIGHTS_DIR_NAME}/{weight.filename}",
                "model_id": str(weight.model_id),
                "model_name": weight.model_name,
                "model_version": weight.model_version,
                "size_bytes": weight.size_bytes,
                "sha256": files.get(f"{WEIGHTS_DIR_NAME}/{weight.filename}", {}).get("sha256"),
            }
            for weight in weights
        ],
        "files": files,
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
