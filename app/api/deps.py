"""FastAPI dependency providers.

This module only wires sessions, UoWs and service constructors. Routers never
import ``AsyncSession`` or repositories themselves.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, settings
from app.db.session import SessionFactory
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.media import MediaService
from app.services.people import PersonService
from app.services.shows import ShowService


def get_settings() -> Settings:
    return settings


SettingsDep = Annotated[Settings, Depends(get_settings)]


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


def get_episode_service(uow: UoWDep) -> EpisodeService:
    return EpisodeService(uow)


def get_person_service(uow: UoWDep) -> PersonService:
    return PersonService(uow)


def get_media_service(uow: UoWDep) -> MediaService:
    return MediaService(uow)


ShowServiceDep = Annotated[ShowService, Depends(get_show_service)]
EpisodeServiceDep = Annotated[EpisodeService, Depends(get_episode_service)]
PersonServiceDep = Annotated[PersonService, Depends(get_person_service)]
MediaServiceDep = Annotated[MediaService, Depends(get_media_service)]
