"""Roster export bundle: neutral roster mapping, thresholds, weights, manifest.

Dossier owns this bundle format. It contains only roster/seat/mic mapping data
(no biometrics, no media, no embeddings), calibrated thresholds, and optionally
model weight files. People without active consent for the ``roster_export``
purpose are skipped and reported.

The whole tree is written into a sibling temporary directory and then published
to the exports object store as a unique generation (``manifest.json`` last, then
``current`` pointer) so a failed export never leaves a half-written handoff.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import shutil
import tempfile
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from uuid import UUID, uuid4

import anyio

from app import __version__
from app.config import settings
from app.core.exceptions import ConflictError, InvalidOperationError, StorageError
from app.models.mic import Mic
from app.models.model import Model
from app.models.person import Person
from app.models.seat import Seat
from app.models.show import Show
from app.repositories.model import ModelRepository
from app.repositories.person import MicRepository, PersonRepository, SeatRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.paths import model_key, roster_bundle_current_key, roster_bundle_file_key
from app.services.roster_export_bundle import (
    MANIFEST_NAME,
    NOTICES_NAME,
    README_NAME,
    ROSTER_NAME,
    THRESHOLDS_NAME,
    WEIGHT_NAMES,
    WEIGHTS_DIR_NAME,
    WeightSource,
    build_manifest,
    build_roster_payload,
    export_directory,
    file_inventory,
    render_notices,
    render_readme,
    render_thresholds,
    split_by_consent,
    write_json,
)
from app.services.thresholds import resolve_match_thresholds
from app.storage import exports_store as make_exports_store
from app.storage import models_store as make_models_store
from app.storage import put_stream_file
from app.storage.base import CHUNK_SIZE, ObjectStore
from app.storage.models import shared_model_cache

logger = logging.getLogger("dossier.roster_export")

Progress = Callable[[float, str], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class RosterExportBundleManifest:
    """Everything the export wrote, plus what it deliberately left behind."""

    show_id: UUID
    show_name: str
    bundle_id: str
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


def _close_stream_quietly(stream: object) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        with suppress(Exception):
            close()


async def _noop_progress(_value: float, _message: str) -> None:
    return None


class RosterExportBundleService(BaseService):
    """Write the Dossier-owned roster export bundle for one show."""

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
        self._temp_model_files: list[Path] = []

    @property
    def _exports_store(self) -> ObjectStore:
        if self._exports_store_cache is None:
            self._exports_store_cache = make_exports_store(
                settings, injected=self._exports_store_injected
            )
        return self._exports_store_cache

    @property
    def _models_store(self) -> ObjectStore:
        if self._models_store_cache is None:
            self._models_store_cache = make_models_store(
                settings, injected=self._models_store_injected
            )
        return self._models_store_cache

    async def require_show(self, show_id: UUID) -> Show:
        return await self._uow.repository(Show).require(show_id)

    async def require_exportable(self, show_id: UUID) -> None:
        """Refuse export when nobody can be exported for ``roster_export`` consent.

        Loads the roster and raises before any job is enqueued or any bundle is
        written. The error carries actionable skipped evidence so the operator
        knows who was excluded and why.
        """

        await self.require_show(show_id)
        people = await self._uow.repo(PersonRepository).list_by_show(show_id)
        self._raise_if_none_exportable(people)

    @staticmethod
    def _raise_if_none_exportable(people: list[Person]) -> tuple[list[Person], list[str]]:
        exported, skipped = split_by_consent(people, purpose="roster_export")
        if exported:
            return exported, skipped

        if skipped:
            evidence = (
                f"skipped {len(skipped)} person(s) without active consent for "
                "roster_export: " + ", ".join(skipped)
            )
        else:
            evidence = "the show has no people to export for roster_export consent"
        raise ConflictError(
            "roster export requires at least one person with active consent for "
            "roster_export; " + evidence
        )

    async def export(
        self,
        show_id: UUID,
        *,
        voice_model_id: UUID | None = None,
        asd_model_id: UUID | None = None,
        include_weights: bool = True,
        progress: Progress | None = None,
    ) -> RosterExportBundleManifest:
        report = progress or _noop_progress
        show = await self.require_show(show_id)
        await report(0.05, "reading roster")

        people = await self._uow.repo(PersonRepository).list_by_show(show_id)
        seats = await self._uow.repo(SeatRepository).list_for_show(show_id)
        mics = await self._uow.repo(MicRepository).list_for_show(show_id)

        exported, skipped = self._raise_if_none_exportable(people)
        exported_ids = {person.id for person in exported}
        exported_seats = [seat for seat in seats if seat.person_id in exported_ids]
        exported_mics = [mic for mic in mics if mic.person_id in exported_ids]

        warnings: list[str] = []
        if skipped:
            warnings.append(
                f"skipped {len(skipped)} person(s) without active consent for "
                "roster_export: " + ", ".join(skipped)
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
                "`asd.pt` into this directory before using the bundle."
            )

        target = export_directory(self._exports_dir, show.name)
        temporary = target.parent / f".{target.name}.tmp-{uuid4().hex}"
        generated_at = datetime.now(UTC).isoformat()
        bundle_id = uuid4().hex
        await report(0.4, "writing export tree")

        generation: str | None = None
        try:
            await anyio.to_thread.run_sync(
                partial(
                    _write_tree,
                    temporary,
                    bundle_id=bundle_id,
                    generated_at=generated_at,
                    dossier_version=__version__,
                    git_sha=_git_sha(),
                    show=show,
                    exported_people=exported,
                    exported_seats=exported_seats,
                    exported_mics=exported_mics,
                    skipped=skipped,
                    warnings=warnings,
                    threshold_source=threshold_source,
                    floor=floor,
                    margin=margin,
                    weights=weights,
                    weights_note=weights_note,
                )
            )
            await report(0.85, "publishing export")
            generation = uuid4().hex
            await self._publish_to_store(temporary, target.name, generation)
            try:
                await anyio.to_thread.run_sync(partial(shutil.rmtree, temporary))
            except OSError:
                logger.warning(
                    "roster export published but could not remove local temp dir %s",
                    temporary.name,
                )
        except BaseException:
            await anyio.to_thread.run_sync(partial(shutil.rmtree, temporary, True))
            raise
        finally:
            self._cleanup_temp_models()

        await report(1.0, "Roster export bundle written")
        logger.info(
            "exported roster bundle for show %s generation %s (%d people, %d seats, %d mics, %d skipped)",
            show_id,
            generation,
            len(exported),
            len(exported_seats),
            len(exported_mics),
            len(skipped),
        )
        return RosterExportBundleManifest(
            show_id=show.id,
            show_name=show.name,
            bundle_id=bundle_id,
            person_count=len(exported),
            seat_count=len(exported_seats),
            mic_count=len(exported_mics),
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
            partial(sorted, (path for path in temporary.rglob("*") if path.is_file()))
        )
        for path in files:
            relative = path.relative_to(temporary).as_posix()
            if relative == MANIFEST_NAME:
                continue
            await put_stream_file(store, roster_bundle_file_key(slug, generation, relative), path)
        manifest_path = temporary / MANIFEST_NAME
        await put_stream_file(
            store, roster_bundle_file_key(slug, generation, MANIFEST_NAME), manifest_path
        )
        pointer = generation.encode("utf-8")
        await store.put_stream(
            roster_bundle_current_key(slug), io.BytesIO(pointer), size_hint=len(pointer)
        )

    async def _thresholds(self, voice_model_id: UUID | None) -> tuple[float, float, str]:
        return await resolve_match_thresholds(self._uow, voice_model_id)

    async def _copy_weights(
        self,
        *,
        voice_model_id: UUID | None,
        asd_model_id: UUID | None,
    ) -> tuple[tuple[WeightSource, ...], list[str], str | None]:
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
                # unreachable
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
        raw = model.path
        if not raw:
            return None
        expect = model.metrics.get("sha256")
        expect_sha256 = expect if isinstance(expect, str) and expect else None
        if Path(raw).is_absolute():
            path = Path(raw)
            if not path.is_file():
                return None
            # Never copy arbitrary host files: absolute DB paths must live
            # under the configured models root.
            try:
                path.resolve().relative_to(self._models_dir.resolve())
            except OSError, ValueError:
                logger.warning(
                    "rejecting absolute model path outside models dir for %s model %s",
                    model.kind,
                    model.id,
                )
                return None
            if expect_sha256 is not None:
                actual = await anyio.to_thread.run_sync(partial(_sha256_file, path))
                if actual != expect_sha256:
                    logger.warning(
                        "model %s (%s) sha256 mismatch for absolute path; skipping",
                        model.id,
                        model.kind,
                    )
                    return None
            return path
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
            pass
        return await self._download_model_temp(
            key,
            expect_sha256=expect_sha256,
            model_id=model.id,
            model_kind=model.kind,
        )

    async def _download_model_temp(
        self,
        key: str,
        *,
        expect_sha256: str | None,
        model_id: UUID | None = None,
        model_kind: str | None = None,
    ) -> Path | None:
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
            logger.warning(
                "model download sha256 mismatch; skipping (model_id=%s kind=%s)",
                model_id,
                model_kind,
            )
            with suppress(OSError):
                path.unlink(missing_ok=True)
            return None
        return path

    def _cleanup_temp_models(self) -> None:
        for path in self._temp_model_files:
            with suppress(OSError):
                path.unlink(missing_ok=True)
        self._temp_model_files.clear()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_sha() -> str | None:
    # Best-effort only: provenance should not fail the export.
    sha = os.environ.get("DOSSIER_GIT_SHA") or os.environ.get("GIT_SHA")
    if isinstance(sha, str) and sha.strip():
        return sha.strip()
    return None


def _write_tree(
    root: Path,
    *,
    bundle_id: str,
    generated_at: str,
    dossier_version: str,
    git_sha: str | None,
    show: Show,
    exported_people: list[Person],
    exported_seats: list[Seat],
    exported_mics: list[Mic],
    skipped: list[str],
    warnings: list[str],
    threshold_source: str,
    floor: float,
    margin: float,
    weights: tuple[WeightSource, ...],
    weights_note: str | None,
) -> None:
    root.mkdir(parents=True, exist_ok=False)

    write_json(
        root / ROSTER_NAME,
        build_roster_payload(
            show=show, people=exported_people, seats=exported_seats, mics=exported_mics
        ),
    )
    write_json(root / THRESHOLDS_NAME, render_thresholds(floor=floor, margin=margin))
    (root / README_NAME).write_text(
        render_readme(
            show=show,
            person_count=len(exported_people),
            seat_count=len(exported_seats),
            mic_count=len(exported_mics),
            skipped=skipped,
            warnings=warnings,
            threshold_source=threshold_source,
            floor=floor,
            margin=margin,
            weights=weights,
            weights_note=weights_note,
        ),
        encoding="utf-8",
        newline="\n",
    )
    (root / NOTICES_NAME).write_text(render_notices(), encoding="utf-8", newline="\n")

    weights_dir = root / WEIGHTS_DIR_NAME
    weights_dir.mkdir()
    for weight in weights:
        shutil.copyfile(weight.source_path, weights_dir / weight.filename)

    files = file_inventory(root)
    manifest = build_manifest(
        bundle_id=bundle_id,
        created_at=generated_at,
        dossier_version=dossier_version,
        git_sha=git_sha,
        show=show,
        exported_people=exported_people,
        seat_count=len(exported_seats),
        mic_count=len(exported_mics),
        skipped=skipped,
        warnings=warnings,
        threshold_source=threshold_source,
        floor=floor,
        margin=margin,
        weights=weights,
        files=files,
    )
    write_json(root / MANIFEST_NAME, manifest)
