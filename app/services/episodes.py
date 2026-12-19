"""Episode use cases, including the M2 synchronous ingest entry point."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from uuid import UUID

from app.config import settings
from app.core.enums import EpisodeStatus, SourceKind
from app.core.exceptions import ConflictError, InvalidOperationError, NotFoundError
from app.media.storage import UploadItem
from app.models.episode import Episode
from app.models.show import Show
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.job import JobRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService, PageResult
from app.services.episode_dtos import (
    EpisodeDetailDTO,
    EpisodeDTO,
    episode_detail_dto,
    episode_dto,
)
from app.services.ingest import IngestService
from app.services.jobs import JobService, is_chain_root
from app.services.paths import resolve_workspace_prefix, workspace_prefix_for
from app.services.seasons import SeasonService
from app.storage import datasets_store

if TYPE_CHECKING:
    from app.models.source import Source
    from app.queue.client import JobQueue
    from app.storage.base import ObjectStore

_VALID_STATUSES = {status.value for status in EpisodeStatus}


def _is_synthesized_mix(source: Source) -> bool:
    """The derived normalized-sum mix, as opposed to a recorded program stream."""

    return source.key == "program-mix" and source.path.endswith("analysis/audio/program-mix.wav")


class EpisodeService(BaseService):
    def __init__(self, uow: UnitOfWork, *, store: ObjectStore | None = None) -> None:
        super().__init__(uow)
        # Threaded to IngestService children (an injected store wins in tests).
        self._store = store

    async def create(
        self,
        show_id: UUID,
        title: str = "",
        *,
        season_id: UUID,
    ) -> Episode:
        await self._uow.repository(Show).require(show_id)
        await SeasonService(self._uow).require_for_show(show_id, season_id)

        episodes = self._uow.repository(Episode)
        async with self._uow.transaction():
            episode = await episodes.add(Episode(show_id=show_id, season_id=season_id, title=title))
        return await self.detail(episode.id)

    async def create_from_upload(
        self,
        show_id: UUID,
        title: str,
        uploads: Sequence[UploadItem],
        *,
        season_id: UUID,
    ) -> tuple[Episode, bool]:
        return await IngestService(self._uow, store=self._store).create_from_upload(
            show_id, title, uploads, season_id=season_id
        )

    async def move_to_season(self, episode_id: UUID, season_id: UUID | None) -> Episode:
        """Assign an episode to a season of its show, or unassign it.

        ``None`` returns the episode to "Needs season" (allowed here even
        though creation requires a season). A non-null target must exist
        (404) and belong to the episode's show (422).
        """

        episode = await self._uow.repository(Episode).require(episode_id)
        season = None
        if season_id is not None:
            season = await SeasonService(self._uow).require_for_show(episode.show_id, season_id)
        async with self._uow.transaction():
            current = await self._uow.repository(Episode).require(episode_id)
            # Assign the relationship (not just the FK) so the in-session
            # ``season`` cache matches the column when detail re-reads it.
            current.season = season
            current.season_id = season_id
            await self._uow.session.flush()
        return await self.detail(episode_id)

    async def set_source_kind(self, episode_id: UUID, source_id: UUID, kind: SourceKind) -> Source:
        """Flip one audio source between microphone and program mix.

        Ingest classifies streams by content; when that verdict is wrong for a
        recording, the operator overrides it here. Angles are never
        reclassified and the synthesized program mix is derived (it is
        deleted, never flipped). At most one real mix may exist: marking a
        second stream as the mix while a real one is present is refused, but
        a synthesized mix is simply replaced. Refused while episode jobs are
        active and whenever the change would leave the episode with no audio
        source. Existing turns are not rewritten; re-running analysis or
        transcription applies the new layout.
        """

        episode = await self._uow.repository(Episode).require(episode_id)
        sources = list(await self._uow.repo(SourceRepository).list_for_episode(episode.id))
        source = next((row for row in sources if row.id == source_id), None)
        if source is None:
            raise NotFoundError("source", source_id)
        if kind not in (SourceKind.MIC, SourceKind.MIXED):
            raise InvalidOperationError(f"unknown source kind {kind!r}")
        if source.kind == kind:
            return source
        if source.kind not in (SourceKind.MIC, SourceKind.MIXED):
            raise InvalidOperationError(
                f"a {source.kind!r} source cannot be reclassified as {kind!r}"
            )
        if _is_synthesized_mix(source):
            raise InvalidOperationError(
                "the synthesized program mix is derived from the microphones "
                "and cannot be reclassified; reclassify a microphone as the "
                "program mix to replace it"
            )
        active = await self._uow.repo(JobRepository).active_for_episode(episode.id)
        if active:
            kinds = ", ".join(sorted({job.kind for job in active}))
            raise InvalidOperationError(
                f"episode {episode.id} has queued or running jobs ({kinds}); "
                "wait for them to finish before reclassifying its sources"
            )
        others = [row for row in sources if row.id != source.id]
        if kind == SourceKind.MIXED:
            real_mix = next(
                (
                    row
                    for row in others
                    if row.kind == SourceKind.MIXED and not _is_synthesized_mix(row)
                ),
                None,
            )
            if real_mix is not None:
                raise InvalidOperationError(
                    f"source {real_mix.key!r} is already the program mix; "
                    "reclassify it as a microphone first"
                )
        elif not [row for row in others if row.kind in (SourceKind.MIC, SourceKind.MIXED)]:
            raise InvalidOperationError(
                "the episode would have no audio source left; another source "
                "must stay a microphone or the program mix"
            )

        async with self._uow.transaction():
            current = await self._uow.repository(Episode).require(episode.id)
            fresh = list(await self._uow.repo(SourceRepository).list_for_episode(current.id))
            target = next((row for row in fresh if row.id == source_id), None)
            if target is None:  # pragma: no cover - deleted between read and write
                raise NotFoundError("source", source_id)
            if kind == SourceKind.MIXED:
                for row in fresh:
                    if (
                        row.id != target.id
                        and row.kind == SourceKind.MIXED
                        and _is_synthesized_mix(row)
                    ):
                        await self._uow.session.delete(row)
            target.kind = SourceKind(kind)
            await self._uow.session.flush()
            await self._uow.session.refresh(target)
        return target

    async def ingest(self, episode_id: UUID, *, rebuild: bool = False) -> Episode:
        return await IngestService(self._uow, store=self._store).ingest(episode_id, rebuild=rebuild)

    async def list_for_show(
        self, show_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> PageResult[EpisodeDTO]:
        await self._uow.repository(Show).require(show_id)
        episodes = self._uow.repo(EpisodeRepository)
        rows = await episodes.list_for_show(show_id, limit=limit, offset=offset)
        return PageResult(
            items=[episode_dto(row) for row in rows],
            total=await episodes.count_for_show(show_id),
        )

    async def detail(self, episode_id: UUID) -> Episode:
        episode = await self._uow.repo(EpisodeRepository).with_sources(episode_id)
        if episode is None:
            raise NotFoundError("episode", episode_id)
        return episode

    async def detail_view(self, episode_id: UUID) -> EpisodeDetailDTO:
        """The API read model; eager loading stays in the repository."""

        return episode_detail_dto(await self.detail(episode_id))

    async def by_source_hash(self, show_id: UUID, source_hash: str) -> Episode:
        episode = await self._uow.repo(EpisodeRepository).get_by_source_hash(show_id, source_hash)
        if episode is None:
            raise NotFoundError("episode", source_hash)
        return episode

    async def update(
        self,
        episode_id: UUID,
        *,
        status: str | None = None,
        duration_s: float | None = None,
    ) -> Episode:
        if status is not None and status not in _VALID_STATUSES:
            raise InvalidOperationError(f"unknown episode status {status!r}")
        episodes = self._uow.repository(Episode)
        async with self._uow.transaction():
            episode = await episodes.require(episode_id)
            if status is not None:
                episode.status = status
            if duration_s is not None:
                episode.duration_s = duration_s
            await self._uow.session.flush()
            await self._uow.session.refresh(episode)
        return episode

    async def delete(self, episode_id: UUID, *, queue: JobQueue | None = None) -> None:
        """Hard-delete an episode: cancel work, empty its bucket prefix, drop the row.

        The order is the inverse of ingest's publish-before-commit: the row
        goes last, so an object-store failure leaves the episode in place and
        the delete retryable. Queued/running jobs are cancelled DB-first (the
        row is the source of truth, exactly like the jobs route) and the arq
        abort is best-effort through ``queue`` when the router could thread
        one. FK cascades then remove sources, tracks, turns, matches, labels,
        match events and the edit project; voiceprints/faceprints and jobs
        survive with ``episode_id`` nulled (show-level prints, detached
        history).
        """

        episodes = self._uow.repo(EpisodeRepository)
        episode = await episodes.with_sources(episode_id)
        if episode is None:
            raise NotFoundError("episode", episode_id)
        sources = list(episode.sources)
        await self._cancel_active_jobs(episode_id, queue)
        await self._delete_workspace_objects(episode, sources)
        async with self._uow.transaction():
            current = await episodes.require(episode_id)
            await episodes.delete(current)

    async def _cancel_active_jobs(self, episode_id: UUID, queue: JobQueue | None) -> None:
        """Cancel DB-first, then best-effort abort in arq (mirrors the jobs route)."""

        jobs = JobService(self._uow)
        for job in await self._uow.repo(JobRepository).active_for_episode(episode_id):
            try:
                cancelled = await jobs.cancel(job.id)
            except ConflictError:
                # Raced to a terminal state between the listing and the
                # cancel; a finished job is not writing to the workspace.
                continue
            if queue is not None and not is_chain_root(cancelled):
                # A chain root holds no arq job; its child stage (cancelled
                # by the same cascade) aborts under its own id in this loop.
                await queue.abort(job_id=cancelled.id, queue=JobService.queue_for(cancelled.kind))

    async def _delete_workspace_objects(self, episode: Episode, sources: Sequence[Source]) -> None:
        """Abort multipart uploads, then delete every object under the workspace.

        Failures propagate: the episode row still exists afterwards, so the
        operator can fix storage and retry the delete.
        """

        store: ObjectStore | None = None
        if episode.workspace.strip():
            prefix = workspace_prefix_for(episode.workspace)
        elif sources:
            store = datasets_store(settings, injected=self._store)
            prefix = await resolve_workspace_prefix(store, episode, sources)
        else:
            # A title-created episode that was never ingested owns no objects.
            return
        if store is None:
            store = datasets_store(settings, injected=self._store)
        prefix = f"{prefix.rstrip('/')}/"
        uploads = [entry async for entry in store.list_multipart_uploads(prefix)]
        for upload in uploads:
            await store.abort_multipart_upload(upload.key, upload.upload_id)
        keys = [entry.key async for entry in store.list_objects(prefix) if not entry.is_prefix]
        for key in keys:
            await store.delete(key)
