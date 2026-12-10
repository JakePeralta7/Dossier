"""Build and publish one episode's canonical FilmCraft rough cut.

The service loads the episode's sources, speaker turns, confirmed matches and
show seats, probes the program angle, plans the v1 multicam cut, runs the
builder against a staging file inside the episode workspace, and stores the
saved project as an immutable revision with its manifest.

It is transport-free: the ``filmcraft_build`` queue task calls :meth:`build`,
and the API only reads the revisions it publishes. A failed build publishes
nothing and removes its staged project.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import anyio

from app.config import settings
from app.core.exceptions import InvalidMediaError, InvalidOperationError
from app.edit import inputs
from app.edit.build import (
    DEFAULT_TIMEOUT_S,
    MediaImport,
    RoughCutBuilder,
    ScriptRunner,
    SequenceSettings,
)
from app.edit.errors import FilmCraftError
from app.edit.plan import RoughCutPlan, TurnSpan, build_plan
from app.edit.runner import FilmCraftRunner
from app.edit.ticks import FrameRateError
from app.media.probe import MediaError, probe_async
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.repositories.person import SeatRepository
from app.repositories.track import PersonMatchRepository, SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.edit_projects import PROJECT_SCHEMA_VERSION, EditProjectService
from app.services.paths import edit_dir, job_dir, require_workspace, source_file

Progress = Callable[[float, str], Awaitable[None]]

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
        runner: ScriptRunner | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(settings.datasets_dir if datasets_dir is None else datasets_dir)
        self._runner = runner
        self._timeout_s = timeout_s

    async def build(
        self,
        episode_id: UUID,
        *,
        job_id: UUID | None = None,
        progress: Progress | None = None,
    ) -> BuildOutcome:
        """Plan, cut and publish one rough cut; returns the stored revision."""

        await _report(progress, 0.05, "loading the episode")
        episode = await self._uow.repository(Episode).require(episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(episode_id)
        seats = await self._uow.repo(SeatRepository).list_for_show(episode.show_id)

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
        for seat in seats:
            seat_map[seat.person_id].append(seat.camera_key)
        await self._uow.end_read_transaction()

        angles = sorted(
            (source for source in source_refs if source.kind == "angle"),
            key=lambda source: (source.key, str(source.id)),
        )
        if not angles:
            raise InvalidOperationError("the episode has no angle source to cut")
        program = next((source for source in angles if source.role == "program"), angles[0])
        microphones = sorted(
            (source for source in source_refs if source.kind == "mic"),
            key=lambda source: (source.key, str(source.id)),
        )

        await _report(progress, 0.15, "probing the program source")
        program_file = source_file(self._datasets_dir, program)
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

        imports, audio_key = self._imports(
            plan,
            angles=angles,
            program=program,
            microphones=microphones,
            probe_audio=probe.audio is not None,
        )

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
        projects = EditProjectService(self._uow, datasets_dir=self._datasets_dir)
        try:
            await _report(progress, 0.35, "running the FilmCraft import pass")
            built = await builder.build(
                plan,
                imports=imports,
                audio_key=audio_key,
                sequence=sequence,
                project_name=project_name,
            )
            await _report(progress, 0.80, "storing the rough-cut revision")
            head = await projects.head(episode_id)
            revision = await projects.store(
                episode_id,
                content=built.content,
                source="worker",
                base_revision=None,
                schema_version=PROJECT_SCHEMA_VERSION,
                expected_head=None if head is None else head.head_revision,
                manifest=inputs.build_manifest(
                    episode_id=str(episode_id),
                    sources=[source.manifest_record() for source in source_refs],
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
        except FilmCraftError as exc:
            raise InvalidOperationError(f"the FilmCraft build failed: {exc}") from exc
        finally:
            await anyio.to_thread.run_sync(partial(staging.unlink, missing_ok=True))

        await _report(progress, 1.0, "rough cut stored")
        return BuildOutcome(
            revision=revision.revision,
            sha256=revision.sha256,
            cut_count=plan.cut_count,
            skipped_count=plan.skipped,
        )

    def _imports(
        self,
        plan: RoughCutPlan,
        *,
        angles: Sequence[_SourceRef],
        program: _SourceRef,
        microphones: Sequence[_SourceRef],
        probe_audio: bool,
    ) -> tuple[tuple[MediaImport, ...], str]:
        """The media files to import once and the key that supplies the audio.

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
        audio = program if probe_audio else (microphones[0] if microphones else None)
        audio_key = ""
        if audio is not None:
            audio_key = audio.key
            existing = chosen.get(audio_key)
            if existing is not None and existing.id != audio.id:
                audio_key = f"audio:{audio_key}"
            chosen.setdefault(audio_key, audio)

        imports: list[MediaImport] = []
        for key in [*plan.angles, audio_key]:
            if not key or any(media.key == key for media in imports):
                continue
            entry = chosen.get(key)
            if entry is None:
                raise InvalidOperationError(f"no source is available for the chosen angle {key!r}")
            imports.append(
                MediaImport(
                    key=key,
                    path=entry.path,
                    media_path=source_file(self._datasets_dir, entry),
                )
            )
        return tuple(imports), audio_key


async def _report(progress: Progress | None, value: float, message: str) -> None:
    if progress is not None:
        await progress(value, message)


def _sequence_name(title: str) -> str:
    clean = " ".join(title.split())
    if len(clean) > 60:
        clean = clean[:57].rstrip() + "..."
    return f"Rough cut - {clean}" if clean else "Rough cut"


__all__ = ["BuildOutcome", "EditBuildService", "Progress"]
