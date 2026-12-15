"""Pensieve seed/render helpers and the frozen SHOW_V1 schema.

Extracted verbatim from app.services.pensieve: the schema constants,
roster row building, thresholds/README/notices rendering and seed-tree
materialisation from caller-supplied rows and paths. No Dossier database
or object-store access (the seed SQLite file is the export artefact itself).
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sqlite3
import time
from collections.abc import Sequence
from contextlib import suppress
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

logger = logging.getLogger("dossier.pensieve")


# `PENS` in ASCII, so Pensieve recognises the file by its header. Copied from
# E:\Git\Pensieve\src\pensieve\store\db.py (do not edit there from Dossier).
PENSIEVE_APPLICATION_ID = 0x50454E53
PENSIEVE_SHOW_SCHEMA_VERSION = 1

# Frozen copy of Pensieve's SHOW_V1 (see the module docstring). Keeping the DDL
# verbatim means the exported file is indistinguishable from one Pensieve
# created itself; a future Pensieve migration is a deliberate edit here.
SHOW_V1 = """
CREATE TABLE person (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT '',
    aliases_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE voiceprint (
    id INTEGER PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES person(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    quality REAL NOT NULL DEFAULT 0,
    episode_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX voiceprint_person ON voiceprint (person_id, model);

CREATE TABLE faceprint (
    id INTEGER PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES person(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    quality REAL NOT NULL DEFAULT 0,
    episode_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX faceprint_person ON faceprint (person_id, model);

CREATE TABLE seat (
    person_id TEXT NOT NULL REFERENCES person(id) ON DELETE CASCADE,
    camera_key TEXT NOT NULL,
    cx REAL NOT NULL,
    cy REAL,
    confidence REAL NOT NULL DEFAULT 0,
    episode_id TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (person_id, camera_key)
);

CREATE TABLE mic (
    person_id TEXT NOT NULL REFERENCES person(id) ON DELETE CASCADE,
    track_title TEXT NOT NULL,
    gain_db REAL,
    PRIMARY KEY (person_id, track_title)
);

CREATE TABLE term (
    term TEXT PRIMARY KEY,
    variants_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE profile (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL DEFAULT 'null'
);
"""

WEIGHT_NAMES: dict[str, str] = {"voice": "voice.onnx", "asd": "asd.pt"}

MANIFEST_NAME = "manifest.json"
THIRD_PARTY_NOTICES = "THIRD_PARTY_NOTICES.md"

STALE_EXPORT_AGE_S = 24 * 60 * 60
"""A leftover ``.old``/``.tmp`` export directory older than this is removed."""

FRAMING_MIN_TRACK_SUPPORT = 0.25
"""``[edit.framing] min_track_support``; plan §11 fixes it and Settings has
no knob for it (yet)."""

_INSERT_PERSON = (
    "INSERT INTO person (id, name, role, aliases_json, created_at) VALUES (?, ?, ?, ?, ?)"
)
_INSERT_SEAT = (
    "INSERT INTO seat "
    "(person_id, camera_key, cx, cy, confidence, episode_id, updated_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?)"
)
_INSERT_MIC = "INSERT INTO mic (person_id, track_title, gain_db) VALUES (?, ?, ?)"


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


# ---------------------------------------------------------------------- helpers


def _split_by_consent(
    people: Sequence[Person],
) -> tuple[list[Person], list[str]]:
    """Partition the roster for the Pensieve purpose.

    Each skipped entry names the person, their id and why: the derived consent
    state, or that an active record is not scoped for Pensieve.
    """

    exported: list[Person] = []
    skipped: list[str] = []
    for person in sorted(people, key=lambda row: (row.name.casefold(), str(row.id))):
        state = consent_state(person.consent)
        if state != "active":
            skipped.append(f"{person.name} ({person.id}): {state}")
            continue
        try:
            require_active(person.consent, purpose="pensieve")
        except ConsentError as exc:
            skipped.append(f"{person.name} ({person.id}): {exc}")
            continue
        exported.append(person)
    return exported, skipped


def _person_rows(people: Sequence[Person]) -> list[tuple[str, str, str, str, str]]:
    return [
        (
            str(person.id),
            str(person.name),
            person.role,
            json.dumps(list(person.aliases), ensure_ascii=False),
            _iso(person.created_at),
        )
        for person in people
    ]


def _seat_rows(seats: Sequence[Seat]) -> list[tuple[str, str, float, float, float, str, str]]:
    # A camera-named seat: ``episode_id`` stays empty because Pensieve only
    # trusts a seat measured on a named camera, not a per-episode cut.
    return [
        (
            str(seat.person_id),
            seat.camera_key,
            float(seat.cx),
            float(seat.cy),
            float(seat.confidence),
            "",
            _iso(seat.updated_at),
        )
        for seat in seats
    ]


def _mic_rows(mics: Sequence[Mic]) -> list[tuple[str, str, float | None]]:
    return [
        (
            str(mic.person_id),
            mic.track_title,
            None if mic.gain_db is None else float(mic.gain_db),
        )
        for mic in mics
    ]


def _iso(value: datetime) -> str:
    return value.isoformat()


def _close_stream_quietly(stream: object) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        with suppress(Exception):
            close()


def _model_file(raw: str, models_dir: Path) -> Path | None:
    """Resolve a ``model.path``: absolute as-is, relative under ``models_dir``.

    ``models_dir`` is the caller's injected root (never the global
    settings), so tests and non-default deployments resolve alike.
    """

    if not raw:
        return None
    path = Path(raw)
    candidates = [path] if path.is_absolute() else [Path(models_dir) / path, path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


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


def _render_thresholds_toml(floor: float, margin: float) -> str:
    """Plan §11's file, formatted like the training calibrator's writer."""

    return (
        "[show]\n"
        f"match_floor = {floor:.2f}\n"
        f"match_margin = {margin:.2f}\n"
        "\n"
        "[edit.framing]\n"
        f"min_score = {_fmt(settings.face_score_floor)}\n"
        f"min_face_width = {_fmt(settings.face_min_width)}\n"
        f"max_cy = {_fmt(settings.face_max_cy)}\n"
        f"min_track_support = {_fmt(FRAMING_MIN_TRACK_SUPPORT)}\n"
        "\n"
        "[edit.framing.asd]\n"
        f"floor = {_fmt(settings.asd_floor)}\n"
        f"ratio = {_fmt(settings.asd_ratio)}\n"
        f"hold_s = {_fmt(settings.asd_hold_s)}\n"
        f"min_run_s = {_fmt(settings.asd_min_run_s)}\n"
    )


def _fmt(value: float, *, places: int = 4) -> str:
    text = f"{float(value):.{places}f}".rstrip("0").rstrip(".")
    if text in ("", "-0"):
        return "0"
    return text


def _render_readme(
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
        f"# Pensieve handoff — {show.name}",
        "",
        "Written by Dossier's Pensieve export (plan §11).",
        "",
        "## Roster",
        "",
        f"- People: {person_count}",
        f"- Seats: {seat_count}",
        f"- Microphones: {mic_count}",
        f"- Skipped (no active consent for pensieve): {len(skipped)}",
    ]
    lines.extend(f"  - {name}" for name in skipped)
    lines += [
        "",
        "## Thresholds",
        "",
        f"Source: {threshold_source}",
        "",
        "```toml",
        _render_thresholds_toml(floor, margin).rstrip("\n"),
        "```",
        "",
        "## Weights",
        "",
    ]
    if weights:
        for weight in weights:
            lines.append(
                f"- `weights/{weight.filename}` ← {weight.kind} model "
                f"{weight.model_name!r} version {weight.model_version!r} "
                f"({weight.source_path}, {weight.size_bytes} bytes)"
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
        "## What is in this handoff",
        "",
        "`show.db.seed` is a SQLite database with Pensieve's SHOW_V1 schema "
        f"(`application_id = {PENSIEVE_APPLICATION_ID:#x}`, `user_version = "
        f"{PENSIEVE_SHOW_SCHEMA_VERSION}`). It contains only `person`, `seat` "
        "and `mic` roster rows, plus a `profile` metadata row naming the "
        "Dossier version and export time. The `voiceprint` and `faceprint` "
        "tables exist but are empty: those vectors are biometric data and stay "
        "in Dossier.",
        "",
        "`manifest.json` lists every file in this handoff with its SHA-256 and "
        "byte size. `THIRD_PARTY_NOTICES.md` records the licences of the tools "
        "and model families Dossier builds on.",
        "",
        "No media, no masters and no embeddings are included.",
        "",
    ]
    return "\n".join(lines)


def _render_notices() -> str:
    """The licences already recorded in ``docs/data-governance.md``."""

    return (
        "# Third-party notices\n"
        "\n"
        "This handoff was produced by Dossier. The following third-party "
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


def _ddl_sha256() -> str:
    return hashlib.sha256(SHOW_V1.encode("utf-8")).hexdigest()


def _tree_digests(root: Path) -> dict[str, dict[str, int | str]]:
    """SHA-256 and size of every file under ``root``, keyed by POSIX path."""

    digests: dict[str, dict[str, int | str]] = {}
    for path in sorted(path for path in root.rglob("*") if path.is_file()):
        digests[path.relative_to(root).as_posix()] = file_digest(path)
    return digests


def _write_seed(
    path: Path,
    person_rows: Sequence[tuple[str, str, str, str, str]],
    seat_rows: Sequence[tuple[str, str, float, float, float, str, str]],
    mic_rows: Sequence[tuple[str, str, float | None]],
    *,
    version: str,
    exported_at: str,
) -> None:
    """Build the seed with foreign keys enforced, then verify it by reading back.

    ``PRAGMA foreign_keys`` is per connection and off by default, so it is set
    before the DDL and stays on for the inserts. Integrity, foreign keys and the
    two schema pragmas are checked before the file can be published; any
    failure raises :class:`InvalidOperationError`.
    """

    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SHOW_V1)
        connection.execute(f"PRAGMA application_id = {PENSIEVE_APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {PENSIEVE_SHOW_SCHEMA_VERSION}")
        with connection:
            connection.executemany(_INSERT_PERSON, person_rows)
            connection.executemany(_INSERT_SEAT, seat_rows)
            connection.executemany(_INSERT_MIC, mic_rows)
            _write_profile_metadata(connection, version=version, exported_at=exported_at)
        _verify_seed(connection)
    except sqlite3.Error as exc:
        raise InvalidOperationError(f"could not write the Pensieve seed: {exc}") from exc
    finally:
        connection.close()


def _write_profile_metadata(
    connection: sqlite3.Connection, *, version: str, exported_at: str
) -> None:
    """Record the writer and time in ``profile`` when it is key/value shaped."""

    columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(profile)")}
    if not {"key", "value_json"} <= columns:
        return
    connection.execute(
        "INSERT INTO profile (key, value_json) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
        (
            "dossier",
            json.dumps({"version": version, "exported_at": exported_at}, sort_keys=True),
        ),
    )


def _verify_seed(connection: sqlite3.Connection) -> None:
    integrity = [str(row[0]) for row in connection.execute("PRAGMA integrity_check")]
    if integrity != ["ok"]:
        raise InvalidOperationError(
            "the Pensieve seed failed SQLite integrity_check: " + "; ".join(integrity)
        )
    violations = connection.execute("PRAGMA foreign_key_check").fetchall()
    if violations:
        raise InvalidOperationError(
            f"the Pensieve seed has {len(violations)} foreign key violation(s)"
        )
    application_id = int(connection.execute("PRAGMA application_id").fetchone()[0])
    if application_id != PENSIEVE_APPLICATION_ID:
        raise InvalidOperationError(
            "the Pensieve seed has application_id "
            f"{application_id:#x}, expected {PENSIEVE_APPLICATION_ID:#x}"
        )
    user_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if user_version != PENSIEVE_SHOW_SCHEMA_VERSION:
        raise InvalidOperationError(
            f"the Pensieve seed has user_version {user_version}, "
            f"expected {PENSIEVE_SHOW_SCHEMA_VERSION}"
        )


def _cleanup_stale(root: Path, name: str) -> None:
    """Remove this export's old/temp directories after they are a day old."""

    cutoff = time.time() - STALE_EXPORT_AGE_S
    try:
        entries = list(root.iterdir())
    except OSError as exc:
        logger.warning("could not list %s for stale export cleanup: %s", root, exc)
        return
    prefixes = (f".{name}.old-", f".{name}.tmp-")
    for entry in entries:
        if not entry.is_dir() or not entry.name.startswith(prefixes):
            continue
        try:
            if entry.stat().st_mtime >= cutoff:
                continue
            shutil.rmtree(entry)
        except OSError as exc:
            logger.warning("could not remove stale export directory %s: %s", entry, exc)


async def _noop_progress(_value: float, _message: str) -> None:
    return None
