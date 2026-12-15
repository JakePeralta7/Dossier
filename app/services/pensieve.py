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

Object-store mode (Phase 3) keeps that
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
import tempfile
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
from app.core.exceptions import InvalidOperationError, StorageError
from app.models.model import Model
from app.models.show import Show
from app.repositories.model import ModelRepository
from app.repositories.person import (
    MicRepository,
    PersonRepository,
    SeatRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.exporting import canonical_digest
from app.services.paths import model_key, pensieve_current_key, pensieve_file_key
from app.services.pensieve_seed import (
    MANIFEST_NAME,
    PENSIEVE_APPLICATION_ID,
    PENSIEVE_SHOW_SCHEMA_VERSION,
    SHOW_V1,
    THIRD_PARTY_NOTICES,
    WEIGHT_NAMES,
    WeightSource,
    _close_stream_quietly,
    _ddl_sha256,
    _mic_rows,
    _model_file,
    _noop_progress,
    _person_rows,
    _render_notices,
    _render_readme,
    _render_thresholds_toml,
    _seat_rows,
    _split_by_consent,
    _tree_digests,
    export_directory,
)
from app.services.pensieve_seed import (
    _write_seed as _write_seed,
)
from app.services.thresholds import resolve_match_thresholds
from app.storage import exports_store as make_exports_store
from app.storage import models_store as make_models_store
from app.storage import put_stream_file
from app.storage.base import CHUNK_SIZE, ObjectStore
from app.storage.models import shared_model_cache

logger = logging.getLogger("dossier.pensieve")

Progress = Callable[[float, str], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class PensieveExportManifest:
    """Everything the export wrote, plus what it deliberately left behind."""

    show_id: UUID
    show_name: str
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
        self._exports_dir = Path(settings.exports_dir if exports_dir is None else exports_dir)
        self._exports_store_injected = exports_store
        self._exports_store_cache: ObjectStore | None = None
        self._models_dir = Path(settings.models_dir if models_dir is None else models_dir)
        self._models_store_injected = models_store
        self._models_store_cache: ObjectStore | None = None
        # Bucket weights downloaded to scratch for one export (deleted after).
        self._temp_model_files: list[Path] = []

    @property
    def _exports_store(self) -> ObjectStore:
        """The exports store, built on first use (mirrors ``_models_store``)."""

        if self._exports_store_cache is None:
            self._exports_store_cache = make_exports_store(
                settings, injected=self._exports_store_injected
            )
        return self._exports_store_cache

    @property
    def _models_store(self) -> ObjectStore:
        """The models store, built on first use (see EditProjectService)."""

        if self._models_store_cache is None:
            self._models_store_cache = make_models_store(
                settings, injected=self._models_store_injected
            )
        return self._models_store_cache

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
            generation = uuid4().hex
            await self._publish_to_store(temporary, target.name, generation)
            await anyio.to_thread.run_sync(partial(shutil.rmtree, temporary, ignore_errors=True))
        except BaseException:
            await anyio.to_thread.run_sync(partial(shutil.rmtree, temporary, True))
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

    async def _publish_to_store(self, temporary: Path, slug: str, generation: str) -> None:
        """PUT the built tree to one generation; manifest, then pointer, last."""

        store = self._exports_store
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
            await put_stream_file(store, pensieve_file_key(slug, generation, relative), path)
        manifest_path = temporary / MANIFEST_NAME
        await put_stream_file(
            store, pensieve_file_key(slug, generation, MANIFEST_NAME), manifest_path
        )
        pointer = generation.encode("utf-8")
        await store.put_stream(
            pensieve_current_key(slug), io.BytesIO(pointer), size_hint=len(pointer)
        )

    # ------------------------------------------------------------------ internals

    async def _thresholds(self, voice_model_id: UUID | None) -> tuple[float, float, str]:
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
                raise InvalidOperationError(f"model {explicit_id} is {model.kind!r}, not {kind!r}")
            return model, await self._resolve_model_file(model)

        for candidate in await self._uow.repo(ModelRepository).list_by_kind(kind):
            path = await self._resolve_model_file(candidate)
            if path is not None:
                return candidate, path
        return None, None

    async def _resolve_model_file(self, model: Model) -> Path | None:
        """Resolve one ``model.path`` row to a readable local file.

        Resolution order: absolute rows are legacy host files and resolve
        locally only. Relative rows go through the download cache - the
        bucket copy is authoritative and SHA-verified against
        ``metrics["sha256"]`` when recorded; the fallback is a scratch
        download (deleted after export) for processes whose
        ``models_dir`` is not writable.
        """

        raw = model.path
        if not raw:
            return None
        expect = model.metrics.get("sha256")
        expect_sha256 = expect if isinstance(expect, str) and expect else None
        if Path(raw).is_absolute():
            return _model_file(raw, self._models_dir)
        relative = raw.removeprefix("models/")
        try:
            key = model_key(relative)
        except StorageError:
            return None
        try:
            cache = shared_model_cache(self._models_dir, settings.storage_cache_max_bytes)
            return await cache.materialize_file(
                self._models_store, relative, expect_sha256=expect_sha256
            )
        except StorageError, OSError:
            pass  # scratch-download fallback below
        return await self._download_model_temp(key, expect_sha256=expect_sha256)

    async def _download_model_temp(self, key: str, *, expect_sha256: str | None) -> Path | None:
        """Download one bucket weight to scratch (deleted after the export)."""

        store = self._models_store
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
                await anyio.to_thread.run_sync(partial(_close_stream_quietly, streamed.stream))
        if expect_sha256 is not None and digest.hexdigest() != expect_sha256:
            return None
        return path

    def _cleanup_temp_models(self) -> None:
        for path in self._temp_model_files:
            with suppress(OSError):
                path.unlink(missing_ok=True)
        self._temp_model_files.clear()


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
    (root / THIRD_PARTY_NOTICES).write_text(_render_notices(), encoding="utf-8", newline="\n")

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
