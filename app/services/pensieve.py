"""Pensieve handoff export: roster seed, thresholds, weights and a README.

Pensieve owns the edit side of a show; Dossier owns the roster. This service
writes the one-way handoff described in plan §11::

    exports/<show-slug>/
      weights/voice.onnx
      weights/asd.pt
      thresholds.toml
      show.db.seed
      README.md
      THIRD_PARTY_NOTICES.md
      manifest.json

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

Object-store mode (``storage_backend_exports=s3``, Phase 3) keeps that
local build (the SQLite seed needs a seekable file) and then PUTs the tree
to a unique generation prefix, ``manifest.json`` (the existing object
digests) last inside the generation, and a ``current`` pointer object
after it - the Task 3 labels pattern. There is no local tree to consume
and no download API in this phase: retrieval is the Phase 5
copy/download tooling, and the job result states the generation written.

Model weights resolve through the models download cache when the models
backend is ``s3`` (Phase 5): a bucket-relative ``model.path`` row is
materialized (SHA-verified against the row's metrics when recorded)
before copying; absolute legacy rows keep resolving as local host files.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from uuid import UUID, uuid4

import anyio

from app import __version__
from app.config import settings
from app.core.consent import ConsentError, consent_state, require_active
from app.core.exceptions import InvalidOperationError, StorageError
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
from app.services.exporting import (
    canonical_digest,
    file_digest,
    publish_directory,
)
from app.services.paths import model_key, pensieve_current_key, pensieve_file_key
from app.services.thresholds import resolve_match_thresholds
from app.storage import exports_store_or_none, models_store_or_none, put_stream_file
from app.storage.base import CHUNK_SIZE, ObjectStore
from app.storage.models import shared_model_cache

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

MANIFEST_NAME = "manifest.json"
THIRD_PARTY_NOTICES = "THIRD_PARTY_NOTICES.md"

STALE_EXPORT_AGE_S = 24 * 60 * 60
"""A leftover ``.old``/``.tmp`` export directory older than this is removed."""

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
    # Local mode: the published directory. Object-store mode: None, and
    # ``generation`` names the published generation instead.
    directory: Path | None
    person_count: int
    seat_count: int
    mic_count: int
    skipped_people: tuple[str, ...]
    warnings: tuple[str, ...]
    threshold_source: str
    match_floor: float
    match_margin: float
    weights: tuple[WeightSource, ...]
    generation: str | None = None


class PensieveExportService(BaseService):
    """Write the Pensieve handoff for one show.

    The service reads through repositories and performs every file write off
    the event loop. It never starts a transaction: the caller (a task or a
    request) owns the unit of work.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        exports_dir: Path | None = None,
        exports_store: ObjectStore | None = None,
        models_dir: Path | None = None,
        models_store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._exports_dir = Path(
            settings.exports_dir if exports_dir is None else exports_dir
        )
        self._exports_store = exports_store_or_none(
            settings, injected=exports_store
        )
        self._models_dir = Path(
            settings.models_dir if models_dir is None else models_dir
        )
        self._models_store = models_store_or_none(settings, injected=models_store)
        # Bucket weights downloaded to scratch for one export (deleted after).
        self._temp_model_files: list[Path] = []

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
        generated_at = datetime.now(UTC).isoformat()
        roster_ids = sorted(str(person.id) for person in exported)
        await report(0.4, "writing export tree")

        directory: Path | None = target
        generation: str | None = None
        try:
            await anyio.to_thread.run_sync(
                partial(
                    _write_tree,
                    temporary,
                    show_id=show.id,
                    roster_ids=roster_ids,
                    generated_at=generated_at,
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
            if self._exports_store is not None:
                generation = uuid4().hex
                await self._publish_to_store(temporary, target.name, generation)
                await anyio.to_thread.run_sync(
                    partial(shutil.rmtree, temporary, ignore_errors=True)
                )
                directory = None
            else:
                await anyio.to_thread.run_sync(partial(_publish, temporary, target))
                directory = target
        except BaseException:
            await anyio.to_thread.run_sync(
                partial(shutil.rmtree, temporary, True)
            )
            raise
        finally:
            self._cleanup_temp_models()

        await report(1.0, "Pensieve export written")
        if generation is not None:
            logger.info(
                "exported show %s generation %s (%d people, %d seats, %d mics, %d skipped)",
                show_id,
                generation,
                len(exported),
                len(seat_rows),
                len(mic_rows),
                len(skipped),
            )
        else:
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
            directory=directory,
            person_count=len(exported),
            seat_count=len(seat_rows),
            mic_count=len(mic_rows),
            skipped_people=tuple(skipped),
            warnings=tuple(warnings),
            threshold_source=threshold_source,
            match_floor=floor,
            match_margin=margin,
            weights=weights,
            generation=generation,
        )

    async def _publish_to_store(
        self, temporary: Path, slug: str, generation: str
    ) -> None:
        """PUT the built tree to one generation; manifest, then pointer, last."""

        store = self._exports_store
        assert store is not None  # narrowed by export()
        files = await anyio.to_thread.run_sync(
            partial(
                sorted,
                (path for path in temporary.rglob("*") if path.is_file()),
            )
        )
        for path in files:
            relative = path.relative_to(temporary).as_posix()
            if relative == MANIFEST_NAME:
                continue
            await put_stream_file(
                store, pensieve_file_key(slug, generation, relative), path
            )
        manifest_path = temporary / MANIFEST_NAME
        await put_stream_file(
            store, pensieve_file_key(slug, generation, MANIFEST_NAME), manifest_path
        )
        pointer = generation.encode("utf-8")
        await store.put_stream(
            pensieve_current_key(slug), io.BytesIO(pointer), size_hint=len(pointer)
        )

    # ------------------------------------------------------------------ internals

    async def _thresholds(
        self, voice_model_id: UUID | None
    ) -> tuple[float, float, str]:
        """Measured thresholds from the voice model, else the app settings."""

        return await resolve_match_thresholds(self._uow, voice_model_id)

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
            return model, await self._resolve_model_file(model)

        for candidate in await self._uow.repo(ModelRepository).list_by_kind(kind):
            path = await self._resolve_model_file(candidate)
            if path is not None:
                return candidate, path
        return None, None

    async def _resolve_model_file(self, model: Model) -> Path | None:
        """Resolve one ``model.path`` row to a readable local file.

        Resolution order: absolute rows are legacy host files and resolve
        locally only, in every mode. Relative rows in ``s3`` models mode
        go through the download cache **first** - the bucket copy is
        authoritative and SHA-verified against ``metrics["sha256"]``
        when recorded - so a stale local download-cache file can never
        shadow a newer trained artifact. Only when the bucket has no
        usable copy does a local file under the injected ``models_dir``
        serve, and then only if its digest matches the row's recorded
        SHA-256 (when one is recorded); the last resort is a scratch
        download (deleted after export) for processes whose
        ``models_dir`` is not writable (the API mounts no models volume).
        In local mode relative rows resolve under ``models_dir`` as
        before, with the same digest check when recorded.
        """

        raw = model.path
        if not raw:
            return None
        expect = model.metrics.get("sha256")
        expect_sha256 = expect if isinstance(expect, str) and expect else None
        if Path(raw).is_absolute():
            return _model_file(raw, self._models_dir)
        if self._models_store is not None:
            relative = raw.removeprefix("models/")
            try:
                key = model_key(relative)
            except StorageError:
                key = None
            if key is not None:
                try:
                    cache = shared_model_cache(
                        self._models_dir, settings.storage_cache_max_bytes
                    )
                    return await cache.materialize_file(
                        self._models_store, relative, expect_sha256=expect_sha256
                    )
                except (StorageError, OSError):
                    pass  # verified-local / scratch fallbacks below
                local = _model_file(raw, self._models_dir)
                if local is not None and await self._local_matches(
                    local, expect_sha256
                ):
                    return local
                return await self._download_model_temp(
                    key, expect_sha256=expect_sha256
                )
        local = _model_file(raw, self._models_dir)
        if local is not None and await self._local_matches(local, expect_sha256):
            return local
        return None

    async def _local_matches(self, path: Path, expect_sha256: str | None) -> bool:
        """A local candidate is usable when it matches the recorded digest."""

        if expect_sha256 is None:
            return True
        try:
            digest = await anyio.to_thread.run_sync(partial(file_digest, path))
        except OSError:
            return False
        return digest["sha256"] == expect_sha256

    async def _download_model_temp(
        self, key: str, *, expect_sha256: str | None
    ) -> Path | None:
        """Download one bucket weight to scratch (deleted after the export)."""

        store = self._models_store
        assert store is not None  # narrowed by _resolve_model_file
        try:
            streamed = await store.get_stream(key)
        except StorageError:
            return None
        descriptor, name = tempfile.mkstemp(prefix="dossier-model-")
        path = Path(name)
        self._temp_model_files.append(path)
        digest = hashlib.sha256()

        def _copy() -> None:
            with path.open("wb") as handle:
                while chunk := streamed.stream.read(CHUNK_SIZE):
                    digest.update(chunk)
                    handle.write(chunk)

        os.close(descriptor)

        try:
            await anyio.to_thread.run_sync(_copy)
        except OSError:
            logger.warning("could not download a model weight for the export")
            return None
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(
                    partial(_close_stream_quietly, streamed.stream)
                )
        if expect_sha256 is not None and digest.hexdigest() != expect_sha256:
            return None
        return path

    def _cleanup_temp_models(self) -> None:
        for path in self._temp_model_files:
            with suppress(OSError):
                path.unlink(missing_ok=True)
        self._temp_model_files.clear()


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


def _write_tree(
    root: Path,
    *,
    show_id: UUID,
    roster_ids: Sequence[str],
    generated_at: str,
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
    _write_seed(
        root / "show.db.seed",
        person_rows,
        seat_rows,
        mic_rows,
        version=__version__,
        exported_at=generated_at,
    )
    (root / "thresholds.toml").write_text(thresholds, encoding="utf-8", newline="\n")
    (root / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    (root / THIRD_PARTY_NOTICES).write_text(
        _render_notices(), encoding="utf-8", newline="\n"
    )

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

    # The manifest is written last: it describes every other file in the tree,
    # so it cannot describe itself.
    manifest = {
        "schema": 1,
        "show_id": str(show_id),
        "generated_at": generated_at,
        "dossier_version": __version__,
        "pensieve_schema": {
            "application_id": PENSIEVE_APPLICATION_ID,
            "user_version": PENSIEVE_SHOW_SCHEMA_VERSION,
            "ddl_sha256": _ddl_sha256(),
        },
        "roster": {
            "digest": canonical_digest(list(roster_ids)),
            "person_ids": list(roster_ids),
        },
        "files": _tree_digests(root),
    }
    (root / MANIFEST_NAME).write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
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
            json.dumps(
                {"version": version, "exported_at": exported_at}, sort_keys=True
            ),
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


def _publish(temporary: Path, target: Path) -> None:
    """Fsync and swap the finished tree in, then sweep stale leftovers.

    The swap itself lives in :func:`app.services.exporting.publish_directory`;
    cleanup is best effort and never fails the export.
    """

    publish_directory(temporary, target)
    _cleanup_stale(target.parent, target.name)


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


__all__ = [
    "MANIFEST_NAME",
    "PENSIEVE_APPLICATION_ID",
    "PENSIEVE_SHOW_SCHEMA_VERSION",
    "SHOW_V1",
    "THIRD_PARTY_NOTICES",
    "PensieveExportManifest",
    "PensieveExportService",
    "WeightSource",
    "export_directory",
]
