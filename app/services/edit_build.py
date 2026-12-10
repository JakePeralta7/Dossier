"""Build and publish one episode's canonical FilmCraft project.

The service loads the episode's sources, speaker turns, confirmed matches,
show seats and active show resources, probes the program angle, plans the v1
multicam cut, finishes it (seat framing, optional brand/end card/SFX from the
catalog, captions when a transcript exists), runs a QC still gate and only
then stores the saved project as an immutable revision with its manifest.

It is transport-free: the ``filmcraft_build`` queue task calls :meth:`build`,
and the API only reads the revisions it publishes. A failed build or a failed
QC gate publishes nothing and removes its staged project and stills.

On the object store (``storage_backend_datasets=s3``) the SRT is resolved
through the episode's transcript pointer columns to its generation object,
SHA-verified, and remapped exactly as from the local file; the remapped copy
is still staged on local scratch for the CLI and its digest lands in the
revision manifest unchanged in shape. QC stills publish as a generation
(Phase 3: files, ``manifest.json``, ``current`` pointer last) with the same
best-effort posture as the local move - their metadata is already in the
manifest either way.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import shutil
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, cast
from uuid import UUID, uuid4

import anyio

from app.annotate.srt import SrtParseError
from app.config import settings
from app.core.exceptions import (
    InvalidMediaError,
    InvalidOperationError,
    StorageNotFoundError,
)
from app.core.redact import redact_paths
from app.edit import captions, graphics, inputs, sfx
from app.edit.build import (
    DEFAULT_TIMEOUT_S,
    CaptionRequest,
    FinishRequest,
    MediaImport,
    RoughCutBuilder,
    ScriptRunner,
    SequenceSettings,
    SfxCue,
)
from app.edit.errors import FilmCraftError
from app.edit.plan import RoughCutPlan, TurnSpan, build_plan, cut_framing
from app.edit.qc import QC_TIMEOUT_S, QcError, QcResult, qc_times, render_stills
from app.edit.resources import (
    RESOURCE_KINDS,
    ResourceRecord,
    ResourceSelection,
    SelectedResource,
    select_resources,
)
from app.edit.runner import FilmCraftRunner
from app.edit.ticks import FrameRateError, ticks_to_seconds
from app.media.probe import MediaError, probe_async
from app.media.storage import sha256_file_async
from app.models.edit_project import EditProjectRevision
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.repositories.person import SeatRepository
from app.repositories.resource import ResourceRepository
from app.repositories.track import PersonMatchRepository, SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.edit_exports import publish_qc_stills_to_store
from app.services.edit_projects import PROJECT_SCHEMA_VERSION, EditProjectService
from app.services.paths import (
    captions_key,
    edit_dir,
    job_dir,
    qc_dir,
    require_workspace,
    resolve_workspace_prefix,
    scratch_workspace_path,
    source_file,
)
from app.services.selection import (
    select_angles,
    select_audio_source,
    select_microphones,
    select_program,
)
from app.services.workcache import (
    pin_resources,
    pin_sources,
    pinned_source_path,
    working_set_cache,
)
from app.storage import datasets_store_or_none, resources_store_or_none
from app.storage.base import ObjectStore
from app.storage.cache import WorkingSetCache

Progress = Callable[[float, str], Awaitable[None]]

# Same channel as the runner: build diagnostics, never media or biometrics.
logger = logging.getLogger("dossier.edit")

# A fallback sequence rate when the probe cannot read one; FilmCraft needs a
# positive rate and 25 is the neutral broadcast default.
_FALLBACK_FPS = 25.0
_FALLBACK_SAMPLE_RATE = 48_000


@dataclass(frozen=True, slots=True)
class BuildOutcome:
    """What the queue task returns about one published rough cut."""

    revision: int
    sha256: str
    cut_count: int
    skipped_count: int


@dataclass(frozen=True, slots=True)
class _SourceRef:
    """The plain copy of a source row kept after the read phase.

    It carries ``root``/``path`` so :func:`source_file` accepts it like the ORM
    row, without holding a session-bound instance across the CLI run.
    """

    id: UUID
    kind: str
    key: str
    path: str
    root: str
    role: str
    sha256: str

    @classmethod
    def of(cls, source: Source) -> _SourceRef:
        return cls(
            id=source.id,
            kind=source.kind,
            key=source.key,
            path=source.path,
            root=source.root,
            role=source.role,
            sha256=source.sha256,
        )

    def manifest_record(self) -> dict[str, str]:
        """Only dataset-relative paths and digests leave the service here."""

        return {
            "id": str(self.id),
            "kind": self.kind,
            "key": self.key,
            "path": self.path,
            "sha256": self.sha256,
        }


class EditBuildService(BaseService):
    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        resources_dir: Path | None = None,
        runner: ScriptRunner | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        store: ObjectStore | None = None,
        resources_store: ObjectStore | None = None,
        cache: WorkingSetCache | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(settings.datasets_dir if datasets_dir is None else datasets_dir)
        self._resources_dir = Path(
            settings.resources_dir if resources_dir is None else resources_dir
        )
        self._runner = runner
        self._timeout_s = timeout_s
        self._store = datasets_store_or_none(settings, injected=store)
        self._resources_store = resources_store_or_none(
            settings, injected=resources_store
        )
        # Masters and finish resources materialize pinned in the cache for
        # the CLI passes; present when either root is bucket-backed.
        self._cache = working_set_cache(self._store or self._resources_store, cache)

    async def build(
        self,
        episode_id: UUID,
        *,
        job_id: UUID | None = None,
        progress: Progress | None = None,
    ) -> BuildOutcome:
        """Plan, cut, finish, QC and publish one revision."""

        await _report(progress, 0.05, "loading the episode")
        episode = await self._uow.repository(Episode).require(episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(episode_id)
        seats = await self._uow.repo(SeatRepository).list_for_show(episode.show_id)
        resources = await self._uow.repo(ResourceRepository).list_for_show(
            episode.show_id, limit=settings.resources_max_per_show
        )

        # Copy the transcript pointer out before the read transaction ends:
        # in s3 mode the finish pass resolves the SRT through it, never a path.
        prefix: str | None = None
        transcript_generation = 0
        captions_sha256 = ""
        if self._store is not None:
            prefix = await resolve_workspace_prefix(self._store, episode, sources)
            transcript_generation = int(episode.transcript_generation or 0)
            captions_sha256 = episode.captions_sha256 or ""
            root = scratch_workspace_path(self._datasets_dir, prefix)
        else:
            root = require_workspace(self._datasets_dir, episode, sources)
        title = episode.title
        duration_hint = episode.duration_s

        # Copy every row value the build still needs, then release the read
        # transaction before the (potentially minutes-long) probe and CLI run.
        source_refs = [_SourceRef.of(source) for source in sources]
        spans = [
            TurnSpan(
                cluster=turn.cluster,
                start_s=float(cast(Any, turn.start_s)),
                end_s=float(cast(Any, turn.end_s)),
            )
            for turn in turns
        ]
        confirmed = {
            match.cluster: match.person_id
            for match in matches
            if match.confirmed and match.person_id is not None
        }
        seat_map: dict[UUID, list[str]] = defaultdict(list)
        seat_centers: dict[tuple[UUID, str], tuple[float, float]] = {}
        for seat in seats:
            seat_map[seat.person_id].append(seat.camera_key)
            seat_centers[(seat.person_id, seat.camera_key)] = (
                float(cast(Any, seat.cx)),
                float(cast(Any, seat.cy)),
            )
        resource_records = [
            ResourceRecord(
                id=resource.id,
                kind=resource.kind,
                name=resource.name,
                sha256=resource.sha256,
                storage_path=resource.storage_path,
                mime=resource.mime,
                details=dict(resource.details or {}),
                archived=resource.archived_at is not None,
            )
            for resource in resources
        ]
        await self._uow.end_read_transaction()

        await _report(progress, 0.10, "selecting show resources")
        # Phase 4: bucket-backed finish resources materialize pinned before
        # selection (selection then reads cache paths); the pins are held
        # until the CLI passes and QC are done, then released shielded.
        pinned: list[Path] = []
        try:
            resource_paths: dict[UUID, Path] | None = None
            if self._resources_store is not None:
                # Narrowed derivation: pin only what selection can pick -
                # the first active row per single-use kind (by the same
                # (name, id) ordering select_resources uses) plus every
                # active SFX row. Unselected duplicates never pin.
                candidates = _resource_candidates(resource_records)
                resource_paths, pinned_resources = await pin_resources(
                    self._resources_store,
                    self._cache,
                    self._resources_dir,
                    candidates,
                )
                pinned.extend(pinned_resources)
            selection = await anyio.to_thread.run_sync(
                partial(
                    select_resources,
                    resource_records,
                    resources_dir=self._resources_dir,
                    resolved_paths=resource_paths,
                )
            )
            if selection.missing_end_card:
                raise InvalidOperationError(
                    "the active end card resource has no readable file"
                )
            warnings = list(selection.warnings)

            program = select_program(source_refs)
            angles = select_angles(source_refs)
            microphones = select_microphones(source_refs)

            await _report(progress, 0.15, "probing the program source")
            async with pinned_source_path(
                self._store, self._cache, self._datasets_dir, [program], program.id
            ) as program_file:
                try:
                    probe = await probe_async(program_file)
                except MediaError as exc:
                    raise InvalidMediaError(
                        f"cannot read the program source {program.path} as media"
                    ) from exc
            video = probe.video
            if video is None or video.width <= 0 or video.height <= 0:
                raise InvalidMediaError(f"the program source {program.path} has no readable video")
            fps = video.fps if video.fps > 0 else _FALLBACK_FPS
            sample_rate = (
                probe.audio.sample_rate
                if probe.audio is not None and probe.audio.sample_rate > 0
                else _FALLBACK_SAMPLE_RATE
            )
            duration = probe.duration_s if probe.duration_s > 0 else (duration_hint or 0.0)
            if duration <= 0:
                raise InvalidMediaError(f"the program source {program.path} has no readable duration")

            await _report(progress, 0.25, "planning the rough cut")
            try:
                plan = build_plan(
                    turns=spans,
                    matches=confirmed,
                    seats=seat_map,
                    angles=[source.key for source in angles],
                    program=program.key,
                    duration_s=duration,
                    fps=fps,
                )
            except FrameRateError as exc:
                raise InvalidOperationError(f"cannot plan the rough cut at {fps} fps: {exc}") from exc
            if not plan.cuts:
                raise InvalidOperationError("no speaker turn produced a usable rough-cut clip")

            # Preflight + pin the exact import set at cache paths before any
            # CLI launch; unpinned shielded in the finally below.
            import_refs, audio_key = self._import_refs(
                plan,
                angles=angles,
                program=program,
                microphones=microphones,
                probe_audio=probe.audio is not None,
            )
            import_paths, pinned_imports = await pin_sources(
                self._store,
                self._cache,
                self._datasets_dir,
                [entry for _key, entry in import_refs],
                digest_sources=source_refs,
            )
            pinned.extend(pinned_imports)
            imports = tuple(
                MediaImport(key=key, path=entry.path, media_path=import_paths[entry.id])
                for key, entry in import_refs
            )
            program_duration = ticks_to_seconds(plan.duration)

            await _report(progress, 0.30, "finishing the rough cut")
            finish, extra_imports, caption_manifest = await self._finish(
                plan,
                selection,
                root=root,
                seat_centers=seat_centers,
                program_duration=program_duration,
                warnings=warnings,
                workspace_prefix=prefix,
                transcript_generation=transcript_generation,
                captions_sha256=captions_sha256,
            )
            imports = (*imports, *extra_imports)

            runner = self._runner or FilmCraftRunner(settings.filmcraft_cli_path)
            staging = edit_dir(root) / ".staging" / f"{uuid4().hex}.fcproj"
            log_path = job_dir(root, job_id) / "filmcraft.log" if job_id is not None else None
            builder = RoughCutBuilder(
                runner,
                staging=staging,
                timeout_s=self._timeout_s,
                log_path=log_path,
            )
            sequence = SequenceSettings(
                name=_sequence_name(title),
                width=video.width,
                height=video.height,
                fps=fps,
                sample_rate=sample_rate,
            )
            project_name = title.strip() or "Rough cut"

            await anyio.to_thread.run_sync(partial(staging.parent.mkdir, parents=True, exist_ok=True))
            projects = EditProjectService(
                self._uow, datasets_dir=self._datasets_dir, store=self._store
            )
            qc_tmp = edit_dir(root) / "qc" / f".tmp-{uuid4().hex}"
            published: EditProjectRevision | None = None
            try:
                await _report(progress, 0.35, "running the FilmCraft build passes")
                built = await builder.build(
                    plan,
                    imports=imports,
                    audio_key=audio_key,
                    sequence=sequence,
                    project_name=project_name,
                    finish=finish,
                )
                await _report(progress, 0.80, "rendering QC stills")
                times = qc_times(
                    program_duration_s=program_duration,
                    last_cut_start_s=plan.cuts[-1].start_seconds,
                    end_card_start_s=(
                        program_duration if selection.end_card is not None else None
                    ),
                )
                qc_result = await render_stills(
                    runner,
                    project=staging,
                    times=times,
                    directory=qc_tmp,
                    timeout_s=QC_TIMEOUT_S,
                    log_path=log_path,
                )
                await _report(progress, 0.90, "storing the rough-cut revision")
                head = await projects.head(episode_id)
                published = await projects.store(
                    episode_id,
                    content=built.content,
                    source="worker",
                    base_revision=None,
                    schema_version=PROJECT_SCHEMA_VERSION,
                    expected_head=None if head is None else head.head_revision,
                    manifest=inputs.build_manifest(
                        episode_id=str(episode_id),
                        sources=[source.manifest_record() for source in source_refs],
                        resources=selection.manifest_records(),
                        captions=caption_manifest,
                        qc=_qc_record(qc_result),
                        warnings=warnings,
                        turns_hash=plan.turns_hash,
                        plan_hash=plan.digest(),
                        command_hash=built.command_hash,
                        filmcraft_version=built.filmcraft_version,
                        program_angle=program.key,
                        audio_angle=audio_key,
                        cut_count=plan.cut_count,
                        skipped_count=plan.skipped,
                    ),
                )
            except QcError as exc:
                raise InvalidOperationError(f"the QC still gate failed: {exc}") from exc
            except FilmCraftError as exc:
                raise InvalidOperationError(
                    f"the FilmCraft build failed: "
                    f"{redact_paths(str(exc), staging, *pinned)}"
                ) from exc
            finally:
                await anyio.to_thread.run_sync(partial(staging.unlink, missing_ok=True))
                if published is None:
                    await anyio.to_thread.run_sync(
                        partial(shutil.rmtree, qc_tmp, ignore_errors=True)
                    )
            if published is None:  # pragma: no cover - the store above raises instead
                raise InvalidOperationError("the revision was not stored")
            if self._store is not None and prefix is not None:
                await self._publish_qc_to_store(qc_tmp, prefix, published.revision)
            else:
                await anyio.to_thread.run_sync(
                    partial(_publish_qc, qc_tmp, qc_dir(root, published.revision))
                )

            await _report(progress, 1.0, "rough cut stored")
            return BuildOutcome(
                revision=published.revision,
                sha256=published.sha256,
                cut_count=plan.cut_count,
                skipped_count=plan.skipped,
            )
        finally:
            if pinned and self._cache is not None:
                self._cache.unpin(pinned)
                with anyio.CancelScope(shield=True), suppress(Exception):
                    await anyio.to_thread.run_sync(self._cache.evict)

    async def _publish_qc_to_store(
        self, source: Path, prefix: str, revision: int
    ) -> None:
        """Publish the build-gate stills as a QC generation, best effort.

        Mirrors :func:`_publish_qc`'s posture: the revision is already
        stored, so a storage failure is logged redacted and never fails
        the build - the manifest already records that the gate passed.
        """

        store = self._store
        assert store is not None  # narrowed by build()
        try:
            await publish_qc_stills_to_store(store, prefix, revision, None, source)
        except Exception as exc:  # noqa: BLE001 - diagnostic stills, never fatal
            logger.warning(
                "cannot publish QC stills next to a stored revision: %s",
                redact_paths(str(exc), source),
            )
        await anyio.to_thread.run_sync(
            partial(shutil.rmtree, source, ignore_errors=True)
        )

    async def _finish(
        self,
        plan: RoughCutPlan,
        selection: ResourceSelection,
        *,
        root: Path,
        seat_centers: dict[tuple[UUID, str], tuple[float, float]],
        program_duration: float,
        warnings: list[str],
        workspace_prefix: str | None = None,
        transcript_generation: int = 0,
        captions_sha256: str = "",
    ) -> tuple[FinishRequest, list[MediaImport], dict[str, Any]]:
        """Select the optional finish assets and build the finish request."""

        font_family = captions.BUNDLED_FONT_FALLBACK
        font_source = "fallback"
        if selection.font is not None:
            family = str(selection.font.record.details.get("family") or "").strip()
            if family:
                font_family = family
                font_source = "resource"
            else:
                warnings.append(
                    f"the font resource {selection.font.record.name!r} has no "
                    "family name; using the bundled fallback"
                )

        imports: list[MediaImport] = []
        brand = None
        if selection.brand is not None:
            brand = _resource_import(selection.brand)
            imports.append(brand)
        end_card = None
        end_card_duration = graphics.END_CARD_DEFAULT_S
        end_card_audio = False
        end_card_transition = False
        if selection.end_card is not None:
            end_card = _resource_import(selection.end_card)
            imports.append(end_card)
            duration = _positive(selection.end_card.record.details.get("duration_s"))
            if selection.end_card.record.mime.startswith("video/"):
                end_card_transition = True
                try:
                    end_probe = await probe_async(selection.end_card.path)
                except MediaError:
                    warnings.append(
                        f"cannot probe the end card "
                        f"{selection.end_card.record.name!r}; using its stored metadata"
                    )
                else:
                    if end_probe.duration_s > 0:
                        duration = end_probe.duration_s
                    end_card_audio = end_probe.audio is not None
            end_card_duration = min(
                graphics.END_CARD_MAX_S,
                max(
                    graphics.END_CARD_MIN_S,
                    duration or graphics.END_CARD_DEFAULT_S,
                ),
            )

        cue_times = [0.0]
        if end_card is not None:
            cue_times.append(program_duration)
        sfx_cues: list[SfxCue] = []
        for index, selected in enumerate(selection.sfx):
            if index >= len(cue_times):
                warnings.append(
                    f"{len(selection.sfx) - index} SFX resources had no free "
                    "cue and were not placed"
                )
                break
            media = _resource_import(selected)
            imports.append(media)
            duration = (
                _positive(selected.record.details.get("duration_s"))
                or sfx.SFX_DEFAULT_S
            )
            if index + 1 < len(cue_times):
                gap = cue_times[index + 1] - cue_times[index]
            else:
                gap = program_duration + end_card_duration - cue_times[index]
            duration = max(sfx.SFX_MIN_S, min(duration, max(sfx.SFX_MIN_S, gap)))
            sfx_cues.append(
                SfxCue(media=media, start_s=cue_times[index], duration_s=duration)
            )

        # Resolve the SRT text in this backend's mode: the fixed local file, or
        # the generation object the episode pointer names (SHA-verified). The
        # remap/stage below is identical either way, so the manifest's captions
        # section keeps its exact shape.
        source_text: str | None = None
        if self._store is not None and workspace_prefix is not None:
            source_text = await self._captions_text_from_store(
                workspace_prefix, transcript_generation, captions_sha256
            )
        else:
            srt_path = captions.captions_source(root)
            if srt_path is not None:
                try:
                    source_text = await anyio.to_thread.run_sync(
                        partial(srt_path.read_text, encoding="utf-8")
                    )
                except (OSError, UnicodeDecodeError) as exc:
                    raise InvalidOperationError(
                        "the captions transcript is not a readable SRT file"
                    ) from exc
        caption_request = None
        caption_manifest: dict[str, Any] = {"applied": False}
        if source_text is not None:
            style = captions.CaptionStyle(
                font=font_family,
                size=settings.captions_font_size,
                margin=settings.captions_margin,
                color=settings.captions_color,
            )
            # The stored SRT is in absolute program time; the rough cut drops
            # the gaps between turns, so import a copy remapped onto the
            # output timeline. The original stays untouched as the transcript
            # artifact (file in local mode, generation object in s3 mode).
            try:
                remapped_text = captions.remap_srt(source_text, plan.cuts)
            except SrtParseError as exc:
                raise InvalidOperationError(
                    "the captions transcript is not a readable SRT file"
                ) from exc
            if remapped_text:
                staging_dir = edit_dir(root) / ".staging"
                remapped_path = staging_dir / f"captions-{uuid4().hex}.srt"
                await anyio.to_thread.run_sync(
                    partial(staging_dir.mkdir, parents=True, exist_ok=True)
                )
                await anyio.to_thread.run_sync(
                    partial(remapped_path.write_text, remapped_text, encoding="utf-8")
                )
                srt_sha = await sha256_file_async(remapped_path)
                caption_request = CaptionRequest(
                    srt_path=remapped_path, style=style, sha256=srt_sha
                )
                caption_manifest = {
                    "applied": True,
                    "font": style.font,
                    "font_source": font_source,
                    "size": style.size,
                    "margin": style.margin,
                    "color": style.color,
                    "sha256": srt_sha,
                }
            else:
                warnings.append(
                    "captions transcript has no cues within the rough cut; "
                    "captions omitted"
                )
        else:
            warnings.append("no captions transcript; captions omitted")

        finish = FinishRequest(
            brand=brand,
            end_card=end_card,
            end_card_duration_s=end_card_duration,
            end_card_audio=end_card_audio,
            end_card_transition=end_card_transition,
            sfx=tuple(sfx_cues),
            captions=caption_request,
            framing=cut_framing(plan, seat_centers),
        )
        return finish, imports, caption_manifest

    async def _captions_text_from_store(
        self, workspace_prefix: str, generation: int, expected_sha256: str
    ) -> str | None:
        """The pointed SRT generation as text, or None when never transcribed.

        A pointer naming a missing or digest-mismatched object fails the build
        like an unreadable local SRT: silently omitting captions would hide a
        corrupt pointer. Generation 0 means no transcription was published.
        """

        if generation <= 0:
            return None
        store = self._store
        assert store is not None  # narrowed by _finish
        key = captions_key(workspace_prefix, generation)
        try:
            streamed = await store.get_stream(key)
        except StorageNotFoundError as exc:
            raise InvalidOperationError(
                "the captions transcript is not a readable SRT file"
            ) from exc
        try:
            data = await anyio.to_thread.run_sync(partial(_read_all, streamed.stream))
        finally:
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(streamed.stream.close)
        if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise InvalidOperationError(
                "the captions transcript does not match its recorded sha256"
            )
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InvalidOperationError(
                "the captions transcript is not a readable SRT file"
            ) from exc

    def _import_refs(
        self,
        plan: RoughCutPlan,
        *,
        angles: Sequence[_SourceRef],
        program: _SourceRef,
        microphones: Sequence[_SourceRef],
        probe_audio: bool,
    ) -> tuple[tuple[tuple[str, _SourceRef], ...], str]:
        """The import set as ``(key, source)`` pairs plus the audio key.

        Program audio is used for every cut; when the program angle has no
        audio stream the first microphone stands in. Keys are source keys, so
        a microphone that shares an angle's key gets a namespaced entry rather
        than silently stealing its item.
        """

        chosen: dict[str, _SourceRef] = {}
        for source in sorted(
            (*angles, *microphones),
            key=lambda source: (source.kind != "angle", source.key, str(source.id)),
        ):
            chosen.setdefault(source.key, source)
        audio = select_audio_source(
            program=program, microphones=microphones, probe_audio=probe_audio
        )
        audio_key = ""
        if audio is not None:
            audio_key = audio.key
            existing = chosen.get(audio_key)
            if existing is not None and existing.id != audio.id:
                audio_key = f"audio:{audio_key}"
            chosen.setdefault(audio_key, audio)

        imports: list[tuple[str, _SourceRef]] = []
        for key in [*plan.angles, audio_key]:
            if not key or any(existing == key for existing, _entry in imports):
                continue
            entry = chosen.get(key)
            if entry is None:
                raise InvalidOperationError(f"no source is available for the chosen angle {key!r}")
            imports.append((key, entry))
        return tuple(imports), audio_key

    def _imports(
        self,
        plan: RoughCutPlan,
        *,
        angles: Sequence[_SourceRef],
        program: _SourceRef,
        microphones: Sequence[_SourceRef],
        probe_audio: bool,
        source_paths: dict[UUID, Path] | None = None,
    ) -> tuple[tuple[MediaImport, ...], str]:
        """The media files to import once, at resolved local paths."""

        refs, audio_key = self._import_refs(
            plan,
            angles=angles,
            program=program,
            microphones=microphones,
            probe_audio=probe_audio,
        )
        imports = tuple(
            MediaImport(
                key=key,
                path=entry.path,
                media_path=(
                    source_paths[entry.id]
                    if source_paths is not None
                    else source_file(self._datasets_dir, entry)
                ),
            )
            for key, entry in refs
        )
        return imports, audio_key


def _resource_candidates(
    records: Sequence[ResourceRecord],
) -> list[ResourceRecord]:
    """The rows selection may pick, in selection order (see build())."""

    active: dict[str, list[ResourceRecord]] = {
        kind: [] for kind in RESOURCE_KINDS
    }
    for record in records:
        if not record.archived and record.kind in active:
            active[record.kind].append(record)
    candidates: list[ResourceRecord] = []
    for kind, rows in active.items():
        rows.sort(key=lambda record: (record.name.casefold(), str(record.id)))
        if kind == "sfx":
            candidates.extend(rows)
        elif rows:
            candidates.append(rows[0])
    return candidates


def _read_all(stream: BinaryIO) -> bytes:
    chunks: list[bytes] = []
    while chunk := stream.read(1024 * 1024):
        chunks.append(chunk)
    return b"".join(chunks)


def _resource_import(resource: SelectedResource) -> MediaImport:
    """One catalog blob as an import; the digest path carries no host path."""

    record: ResourceRecord = resource.record
    return MediaImport(
        key=f"resource:{record.kind}:{record.id}",
        path=f"resource:{record.kind}/{record.name}",
        media_path=resource.path,
    )


def _positive(value: object) -> float:
    try:
        number = float(cast(Any, value))
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


def _qc_record(result: QcResult) -> dict[str, Any]:
    """The manifest's QC section: still metadata, never a host path."""

    return {
        "passed": True,
        "stills": [
            {
                "seconds": still.seconds,
                "name": still.info.name,
                "width": still.info.width,
                "height": still.info.height,
                "bytes": still.info.size_bytes,
            }
            for still in result.stills
        ],
    }


def _publish_qc(source: Path, target: Path) -> None:
    """Move validated stills next to the revision they gated.

    The revision is already stored, so a filesystem hiccup must not fail the
    build: the stills are diagnostic and the manifest already records that the
    gate passed.
    """

    try:
        if target.exists():
            shutil.rmtree(target)
        os.replace(source, target)
    except OSError as exc:
        # No exc_info: a traceback would carry the QC source/target host paths
        # into the worker log. The redacted message says what failed; the
        # stills themselves are diagnostic only.
        logger.warning(
            "cannot publish QC stills next to a stored revision: %s",
            redact_paths(str(exc), source, target),
        )
        shutil.rmtree(source, ignore_errors=True)


async def _report(progress: Progress | None, value: float, message: str) -> None:
    if progress is not None:
        await progress(value, message)


def _sequence_name(title: str) -> str:
    clean = " ".join(title.split())
    if len(clean) > 60:
        clean = clean[:57].rstrip() + "..."
    return f"Rough cut - {clean}" if clean else "Rough cut"


__all__ = ["BuildOutcome", "EditBuildService", "Progress"]
