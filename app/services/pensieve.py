"""Pensieve handoff export: roster seed, thresholds, weights and a README.

Pensieve owns the edit side of a show; Dossier owns the roster. This service
writes the one-way handoff described in plan §11::

    exports/<show-slug>/
      weights/voice.onnx
      weights/asd.pt
      thresholds.toml
      show.db.seed
      README.md

Only ``person``, ``seat`` and ``mic`` rows leave Dossier. Voiceprints and
faceprints are biometric data and are never read here; the seed still carries
Pensieve's empty ``voiceprint``/``faceprint`` tables so the file opens as a
show database. People without active consent for the Pensieve purpose are
skipped, and the skip is reported (with each person's consent state) in the
README and the returned manifest.

``show.db.seed`` is SQLite built with Pensieve's SHOW_V1 schema. The DDL below
is a deliberately frozen copy of ``E:\\Git\\Pensieve\\src\\pensieve\\store\\schema.py``
(``SHOW_V1``) and ``APPLICATION_ID`` from ``.../store/db.py``; the app does not
import Pensieve and must not start depending on it.

The whole tree is written into a sibling temporary directory and then moved
into place, so a failed export never leaves a half-written handoff.
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from uuid import UUID, uuid4

import anyio

from app.config import settings
from app.core.consent import ConsentError, consent_state, require_active
from app.core.exceptions import InvalidOperationError
from app.media.storage import slugify
from app.models.mic import Mic
from app.models.model import Model
from app.models.person import Person
from app.models.seat import Seat
from app.models.show import Show
from app.repositories.model import ModelRepository
from app.repositories.person import (
    MicRepository,
    PersonRepository,
    SeatRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService

logger = logging.getLogger("dossier.pensieve")

Progress = Callable[[float, str], Awaitable[None]]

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

FRAMING_MIN_TRACK_SUPPORT = 0.25
"""``[edit.framing] min_track_support``; plan §11 fixes it and Settings has
no knob for it (yet)."""

_INSERT_PERSON = (
    "INSERT INTO person (id, name, role, aliases_json, created_at) "
    "VALUES (?, ?, ?, ?, ?)"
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


@dataclass(frozen=True, slots=True)
class PensieveExportManifest:
    """Everything the export wrote, plus what it deliberately left behind."""

    show_id: UUID
    show_name: str
    directory: Path
    person_count: int
    seat_count: int
    mic_count: int
    skipped_people: tuple[str, ...]
    warnings: tuple[str, ...]
    threshold_source: str
    match_floor: float
    match_margin: float
    weights: tuple[WeightSource, ...]


class PensieveExportService(BaseService):
    """Write the Pensieve handoff for one show.

    The service reads through repositories and performs every file write off
    the event loop. It never starts a transaction: the caller (a task or a
    request) owns the unit of work.
    """

    def __init__(self, uow: UnitOfWork, *, exports_dir: Path | None = None) -> None:
        super().__init__(uow)
        self._exports_dir = Path(
            settings.exports_dir if exports_dir is None else exports_dir
        )

    # ------------------------------------------------------------------ reads

    async def require_show(self, show_id: UUID) -> Show:
        return await self._uow.repository(Show).require(show_id)

    # ------------------------------------------------------------------ export

    async def export(
        self,
        show_id: UUID,
        *,
        voice_model_id: UUID | None = None,
        asd_model_id: UUID | None = None,
        include_weights: bool = True,
        progress: Progress | None = None,
    ) -> PensieveExportManifest:
        report = progress or _noop_progress
        show = await self.require_show(show_id)
        await report(0.05, "reading roster")

        people = await self._uow.repo(PersonRepository).list_by_show(show_id)
        seats = await self._uow.repo(SeatRepository).list_for_show(show_id)
        mics = await self._uow.repo(MicRepository).list_for_show(show_id)

        exported, skipped = _split_by_consent(people)
        exported_ids = {person.id for person in exported}
        seat_rows = [seat for seat in seats if seat.person_id in exported_ids]
        mic_rows = [mic for mic in mics if mic.person_id in exported_ids]

        warnings: list[str] = []
        if skipped:
            warnings.append(
                f"skipped {len(skipped)} person(s) without active consent for "
                "pensieve: " + ", ".join(skipped)
            )

        await report(0.25, "reading thresholds and weights")
        floor, margin, threshold_source = await self._thresholds(voice_model_id)

        weights: tuple[WeightSource, ...] = ()
        weights_note: str | None = None
        if include_weights:
            weights, weight_warnings, weights_note = await self._copy_weights(
                voice_model_id=voice_model_id,
                asd_model_id=asd_model_id,
            )
            warnings.extend(weight_warnings)
        else:
            warnings.append("weights were not requested; weights/ is empty")
            weights_note = (
                "Weights were omitted by request. Copy `voice.onnx` and "
                "`asd.pt` into this directory before importing into Pensieve."
            )

        target = export_directory(self._exports_dir, show.name)
        temporary = target.parent / f".{target.name}.tmp-{uuid4().hex}"
        await report(0.4, "writing export tree")

        try:
            await anyio.to_thread.run_sync(
                partial(
                    _write_tree,
                    temporary,
                    person_rows=_person_rows(exported),
                    seat_rows=_seat_rows(seat_rows),
                    mic_rows=_mic_rows(mic_rows),
                    weights=weights,
                    thresholds=_render_thresholds_toml(floor, margin),
                    readme=_render_readme(
                        show=show,
                        person_count=len(exported),
                        seat_count=len(seat_rows),
                        mic_count=len(mic_rows),
                        skipped=skipped,
                        warnings=warnings,
                        threshold_source=threshold_source,
                        floor=floor,
                        margin=margin,
                        weights=weights,
                        weights_note=weights_note,
                    ),
                    weights_note=weights_note,
                )
            )
            await report(0.85, "publishing export")
            await anyio.to_thread.run_sync(partial(_publish, temporary, target))
        except BaseException:
            await anyio.to_thread.run_sync(
                partial(shutil.rmtree, temporary, True)
            )
            raise

        await report(1.0, "Pensieve export written")
        logger.info(
            "exported show %s to %s (%d people, %d seats, %d mics, %d skipped)",
            show_id,
            target,
            len(exported),
            len(seat_rows),
            len(mic_rows),
            len(skipped),
        )
        return PensieveExportManifest(
            show_id=show.id,
            show_name=show.name,
            directory=target,
            person_count=len(exported),
            seat_count=len(seat_rows),
            mic_count=len(mic_rows),
            skipped_people=tuple(skipped),
            warnings=tuple(warnings),
            threshold_source=threshold_source,
            match_floor=floor,
            match_margin=margin,
            weights=weights,
        )

    # ------------------------------------------------------------------ internals

    async def _thresholds(
        self, voice_model_id: UUID | None
    ) -> tuple[float, float, str]:
        """Measured thresholds from the voice model, else the app settings.

        The M7 train worker stores ``metrics["thresholds"]`` as
        ``{"match_floor": ..., "match_margin": ...}``. Both keys must be
        numbers for the model to win; a partial object falls back as a whole so
        the two gates always come from one calibration.
        """

        models = self._uow.repo(ModelRepository)
        model: Model | None
        if voice_model_id is not None:
            model = await self._uow.repository(Model).require(voice_model_id)
            if model.kind != "voice":
                raise InvalidOperationError(
                    f"model {voice_model_id} is {model.kind!r}, not a voice model"
                )
        else:
            candidates = await models.list_by_kind("voice")
            model = candidates[0] if candidates else None

        measured = _measured_thresholds(model)
        if model is not None and measured is not None:
            floor, margin = measured
            source = (
                f'model {model.name!r} version {model.version!r} '
                '(metrics["thresholds"])'
            )
            return floor, margin, source
        return (
            float(settings.match_floor),
            float(settings.match_margin),
            "settings (no calibrated voice model thresholds on record)",
        )

    async def _copy_weights(
        self,
        *,
        voice_model_id: UUID | None,
        asd_model_id: UUID | None,
    ) -> tuple[tuple[WeightSource, ...], list[str], str | None]:
        """Pick one file per kind and copy it into the temp tree later.

        The copy happens in :func:`_write_tree`; here only the readable source
        is resolved so a missing file becomes a warning, not a failed export.
        """

        explicit = {"voice": voice_model_id, "asd": asd_model_id}
        selected: list[WeightSource] = []
        warnings: list[str] = []
        for kind, filename in WEIGHT_NAMES.items():
            model, source = await self._pick_model(kind, explicit[kind])
            if model is None or source is None:
                if explicit[kind] is not None:
                    warnings.append(
                        f"weights/{filename} was not written: the requested "
                        f"{kind} model has no readable file on disk"
                    )
                else:
                    warnings.append(
                        f"weights/{filename} was not written: no registered "
                        f"{kind} model has a readable file on disk"
                    )
                continue
            selected.append(
                WeightSource(
                    kind=kind,
                    filename=filename,
                    model_id=model.id,
                    model_name=model.name,
                    model_version=model.version,
                    source_path=source,
                    size_bytes=source.stat().st_size,
                )
            )
        note = None
        if len(selected) < len(WEIGHT_NAMES):
            note = (
                "Only the files above were copied. A missing weight is a "
                "warning, not an export failure: register the model with a "
                "readable `path`, then re-export."
            )
        return tuple(selected), warnings, note

    async def _pick_model(
        self, kind: str, explicit_id: UUID | None
    ) -> tuple[Model | None, Path | None]:
        if explicit_id is not None:
            model = await self._uow.repository(Model).require(explicit_id)
            if model.kind != kind:
                raise InvalidOperationError(
                    f"model {explicit_id} is {model.kind!r}, not {kind!r}"
                )
            return model, _model_file(model.path)

        for candidate in await self._uow.repo(ModelRepository).list_by_kind(kind):
            path = _model_file(candidate.path)
            if path is not None:
                return candidate, path
        return None, None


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


def _measured_thresholds(model: Model | None) -> tuple[float, float] | None:
    if model is None:
        return None
    raw = model.metrics.get("thresholds")
    if not isinstance(raw, dict):
        return None
    floor = raw.get("match_floor")
    margin = raw.get("match_margin")
    if isinstance(floor, bool) or isinstance(margin, bool):
        return None
    if not isinstance(floor, (int, float)) or not isinstance(margin, (int, float)):
        return None
    return float(floor), float(margin)


def _model_file(raw: str) -> Path | None:
    """Resolve a ``model.path``: absolute as-is, relative under ``models_dir``."""

    if not raw:
        return None
    path = Path(raw)
    candidates = [path] if path.is_absolute() else [Path(settings.models_dir) / path, path]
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
        "and `mic` rows. The `voiceprint` and `faceprint` tables exist but are "
        "empty: those vectors are biometric data and stay in Dossier.",
        "",
        "No media, no masters and no embeddings are included.",
        "",
    ]
    return "\n".join(lines)


def _write_tree(
    root: Path,
    *,
    person_rows: Sequence[tuple[str, str, str, str, str]],
    seat_rows: Sequence[tuple[str, str, float, float, float, str, str]],
    mic_rows: Sequence[tuple[str, str, float | None]],
    weights: Sequence[WeightSource],
    thresholds: str,
    readme: str,
    weights_note: str | None,
) -> None:
    """Materialise the complete tree under ``root`` (blocking; call in a thread)."""

    root.mkdir(parents=True, exist_ok=False)
    _write_seed(root / "show.db.seed", person_rows, seat_rows, mic_rows)
    (root / "thresholds.toml").write_text(thresholds, encoding="utf-8", newline="\n")
    (root / "README.md").write_text(readme, encoding="utf-8", newline="\n")

    weights_dir = root / "weights"
    weights_dir.mkdir()
    for weight in weights:
        shutil.copyfile(weight.source_path, weights_dir / weight.filename)
    if len(weights) < len(WEIGHT_NAMES):
        note = weights_note or (
            "Not every weight could be copied. Register the model with a "
            "readable path, then re-export."
        )
        (weights_dir / "README.md").write_text(
            note.rstrip("\n") + "\n", encoding="utf-8", newline="\n"
        )


def _write_seed(
    path: Path,
    person_rows: Sequence[tuple[str, str, str, str, str]],
    seat_rows: Sequence[tuple[str, str, float, float, float, str, str]],
    mic_rows: Sequence[tuple[str, str, float | None]],
) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.executescript(SHOW_V1)
        connection.execute(f"PRAGMA application_id = {PENSIEVE_APPLICATION_ID}")
        connection.execute(f"PRAGMA user_version = {PENSIEVE_SHOW_SCHEMA_VERSION}")
        with connection:
            connection.executemany(_INSERT_PERSON, person_rows)
            connection.executemany(_INSERT_SEAT, seat_rows)
            connection.executemany(_INSERT_MIC, mic_rows)
    finally:
        connection.close()


def _publish(temporary: Path, target: Path) -> None:
    """Swap ``temporary`` in for ``target`` with directory renames.

    ``os.replace`` cannot replace a non-empty directory on Windows, so an
    existing export is first renamed aside, then removed. Both renames are
    atomic; a failure between them restores the old tree.
    """

    backup = target.parent / f".{target.name}.old-{uuid4().hex}"
    moved_aside = False
    if target.exists():
        target.rename(backup)
        moved_aside = True
    try:
        temporary.rename(target)
    except BaseException:
        if moved_aside and backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if moved_aside:
        shutil.rmtree(backup, ignore_errors=True)


async def _noop_progress(_value: float, _message: str) -> None:
    return None


__all__ = [
    "PENSIEVE_APPLICATION_ID",
    "PENSIEVE_SHOW_SCHEMA_VERSION",
    "SHOW_V1",
    "PensieveExportManifest",
    "PensieveExportService",
    "WeightSource",
    "export_directory",
]
