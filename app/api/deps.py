"""FastAPI dependency providers.

This module only wires sessions, UoWs and service constructors. Routers never
import ``AsyncSession`` or repositories themselves.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.requests import HTTPConnection

from app.config import Settings, settings
from app.core.settings_runtime import RuntimeSettings, current_runtime_settings
from app.db.session import SessionFactory
from app.queue.client import JobQueue
from app.repositories.unit_of_work import UnitOfWork
from app.services.edit_bundles import EditBundleService
from app.services.edit_projects import EditProjectService
from app.services.edit_sessions import EditSessionService
from app.services.edit_translation import EditTranslationService
from app.services.episodes import EpisodeService
from app.services.identity import IdentityService
from app.services.jobs import JobService
from app.services.matches import MatchService
from app.services.media import MediaService
from app.services.models import TrainingRunService
from app.services.people import PersonService
from app.services.resources import ResourceService
from app.services.roster_export import RosterExportBundleService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from app.services.stats import StatsService
from app.services.stats_readmodel import AsdCoverageCache, StatsReadModel
from app.services.tracks import TrackService
from app.storage import datasets_store

# HEAD-keyed ASD coverage cache shared by every StatsService in this
# process: the read model is request-scoped, the cache is not. Moved
# verbatim (same bound, same semantics) from app/services/stats.py.
_ASD_COVERAGE_CACHE = AsdCoverageCache(max_entries=128)


def get_settings() -> Settings:
    return settings


SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_runtime_settings(connection: HTTPConnection) -> RuntimeSettings:
    """The request-scoped settings snapshot published by the middleware.

    ``HTTPConnection`` covers both HTTP requests and WebSocket handshakes, so
    one dependency serves every route that has a scope state. Falls back to
    the latest process snapshot for callers outside a request (direct service
    construction, scripts, unit tests), which preserves the pre-existing
    behavior.
    """

    runtime = getattr(connection.state, "settings_runtime", None)
    if isinstance(runtime, RuntimeSettings):
        return runtime
    return current_runtime_settings()


RuntimeSettingsDep = Annotated[RuntimeSettings, Depends(get_runtime_settings)]


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionFactory() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]


async def get_uow(session: SessionDep) -> AsyncIterator[UnitOfWork]:
    async with UnitOfWork(session) as uow:
        yield uow


UoWDep = Annotated[UnitOfWork, Depends(get_uow)]


def get_show_service(uow: UoWDep) -> ShowService:
    return ShowService(uow)


def get_season_service(uow: UoWDep) -> SeasonService:
    return SeasonService(uow)


def get_episode_service(uow: UoWDep) -> EpisodeService:
    return EpisodeService(uow)


def get_edit_project_service(uow: UoWDep) -> EditProjectService:
    return EditProjectService(uow)


def get_edit_session_service(uow: UoWDep) -> EditSessionService:
    return EditSessionService(uow)


def get_edit_translation_service(uow: UoWDep) -> EditTranslationService:
    return EditTranslationService(uow)


def get_edit_bundle_service(uow: UoWDep) -> EditBundleService:
    return EditBundleService(uow)


def get_person_service(uow: UoWDep) -> PersonService:
    return PersonService(uow)


def get_media_service(uow: UoWDep) -> MediaService:
    return MediaService(uow)


def get_job_service(uow: UoWDep) -> JobService:
    return JobService(uow)


def get_track_service(uow: UoWDep) -> TrackService:
    return TrackService(uow)


def get_stats_service(uow: UoWDep, settings: SettingsDep) -> StatsService:
    return StatsService(
        uow,
        read_model=StatsReadModel(
            uow,
            store=datasets_store(settings),
            asd_coverage_cache=_ASD_COVERAGE_CACHE,
        ),
    )


def get_match_service(uow: UoWDep) -> MatchService:
    async def recompute_speaker_audit(episode_id: UUID) -> None:
        await TrackService(uow).audit_episode_speakers(episode_id)

    async def recompute_speaker_resolution(episode_id: UUID) -> None:
        await TrackService(uow).resolve_speaker_turns(episode_id)

    return MatchService(
        uow,
        audit_recomputer=recompute_speaker_audit,
        resolution_recomputer=recompute_speaker_resolution,
    )


def get_identity_service(uow: UoWDep) -> IdentityService:
    return IdentityService(uow)


def get_training_run_service(uow: UoWDep) -> TrainingRunService:
    return TrainingRunService(uow)


def get_roster_export_bundle_service(uow: UoWDep) -> RosterExportBundleService:
    return RosterExportBundleService(uow)


def get_resource_service(uow: UoWDep) -> ResourceService:
    return ResourceService(uow)


async def get_job_queue(request: Request) -> JobQueue:
    """The arq pool created in the application lifespan.

    API tests override this dependency with a fake queue; importing the app and
    building the OpenAPI schema never touch Valkey.
    """

    pool = getattr(request.app.state, "arq_pool", None)
    if pool is None:
        raise RuntimeError("the arq pool is not available (lifespan did not run)")
    return JobQueue(pool)


ShowServiceDep = Annotated[ShowService, Depends(get_show_service)]
SeasonServiceDep = Annotated[SeasonService, Depends(get_season_service)]
EpisodeServiceDep = Annotated[EpisodeService, Depends(get_episode_service)]
PersonServiceDep = Annotated[PersonService, Depends(get_person_service)]
MediaServiceDep = Annotated[MediaService, Depends(get_media_service)]
JobServiceDep = Annotated[JobService, Depends(get_job_service)]
JobQueueDep = Annotated[JobQueue, Depends(get_job_queue)]
TrackServiceDep = Annotated[TrackService, Depends(get_track_service)]
StatsServiceDep = Annotated[StatsService, Depends(get_stats_service)]
MatchServiceDep = Annotated[MatchService, Depends(get_match_service)]
IdentityServiceDep = Annotated[IdentityService, Depends(get_identity_service)]
TrainingRunServiceDep = Annotated[TrainingRunService, Depends(get_training_run_service)]
RosterExportBundleServiceDep = Annotated[
    RosterExportBundleService, Depends(get_roster_export_bundle_service)
]
ResourceServiceDep = Annotated[ResourceService, Depends(get_resource_service)]
EditProjectServiceDep = Annotated[EditProjectService, Depends(get_edit_project_service)]
EditSessionServiceDep = Annotated[EditSessionService, Depends(get_edit_session_service)]
EditTranslationServiceDep = Annotated[EditTranslationService, Depends(get_edit_translation_service)]
EditBundleServiceDep = Annotated[EditBundleService, Depends(get_edit_bundle_service)]
