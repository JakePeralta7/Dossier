"""Person, biometric print, seat and microphone queries."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, delete, func, or_, select
from sqlalchemy.orm import selectinload

from app.models.faceprint import Faceprint
from app.models.mic import Mic
from app.models.person import Person
from app.models.seat import Seat
from app.models.voiceprint import Voiceprint
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(Person)
class PersonRepository(BaseRepository[Person]):
    model = Person

    def _order_by(self) -> Sequence[Any]:
        return (Person.name, Person.id)

    def _filters(
        self, show_id: UUID | None, search: str | None
    ) -> list[ColumnElement[bool]]:
        filters: list[ColumnElement[bool]] = []
        if show_id is not None:
            filters.append(Person.show_id == show_id)
        if search:
            pattern = f"%{search}%"
            # Substring alias search over the array; exact alias lookups can use
            # the GIN index with the array operators.
            filters.append(
                or_(
                    Person.name.ilike(pattern),
                    func.array_to_string(Person.aliases, " ").ilike(pattern),
                )
            )
        return filters

    async def search(
        self,
        *,
        show_id: UUID | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Person]:
        stmt = (
            self._select()
            .options(selectinload(Person.mics))
            .where(*self._filters(show_id, search))
            .order_by(*self._order_by())
            .limit(limit)
            .offset(offset)
        )
        return list((await self._session.scalars(stmt)).all())

    async def count_search(
        self, *, show_id: UUID | None = None, search: str | None = None
    ) -> int:
        stmt = (
            select(func.count())
            .select_from(Person)
            .where(*self._filters(show_id, search))
        )
        return int((await self._session.scalar(stmt)) or 0)

    async def with_prints(self, person_id: UUID) -> Person | None:
        stmt = (
            self._select()
            .options(
                selectinload(Person.voiceprints),
                selectinload(Person.faceprints),
                selectinload(Person.seats),
                selectinload(Person.mics),
            )
            .where(Person.id == person_id)
        )
        return await self._session.scalar(stmt)

    async def list_by_ids(self, person_ids: Collection[UUID]) -> list[Person]:
        if not person_ids:
            return []
        stmt = (
            self._select()
            .where(Person.id.in_(list(person_ids)))
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def list_by_show(self, show_id: UUID) -> list[Person]:
        """Every roster member of one show, without pagination.

        The Pensieve export hands off the whole roster; a 100-row page would
        silently drop the tail of a large ensemble.
        """

        stmt = (
            self._select()
            .where(Person.show_id == show_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())


@register_repository(Voiceprint)
class VoiceprintRepository(BaseRepository[Voiceprint]):
    model = Voiceprint

    def _order_by(self) -> Sequence[Any]:
        return (Voiceprint.created_at.desc(), Voiceprint.id.desc())

    async def list_for_person(self, person_id: UUID) -> list[Voiceprint]:
        stmt = (
            self._select()
            .where(Voiceprint.person_id == person_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def list_for_persons(
        self, person_ids: Collection[UUID]
    ) -> list[Voiceprint]:
        """Every voiceprint of a set of people, across all their episodes."""

        if not person_ids:
            return []
        stmt = (
            self._select()
            .where(Voiceprint.person_id.in_(list(person_ids)))
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def list_for_show(
        self, show_id: UUID, model: str
    ) -> list[tuple[UUID, str, list[float]]]:
        """Every voiceprint of one show's roster in one model space.

        Rows are ``(person_id, person_name, embedding)`` joined to ``Person``
        so a caller can aggregate per person without a second query. A show
        roster is small: no pagination and no HNSW, exactly like calibration.
        """

        stmt = (
            select(Voiceprint.person_id, Person.name, Voiceprint.embedding)
            .join(Person, Person.id == Voiceprint.person_id)
            .where(Person.show_id == show_id, Voiceprint.model == model)
            .order_by(
                Person.name,
                Voiceprint.person_id,
                Voiceprint.created_at,
                Voiceprint.id,
            )
        )
        rows = (await self._session.execute(stmt)).all()
        return [
            (person_id, person_name, embedding)
            for person_id, person_name, embedding in rows
        ]

    async def list_for_episode(
        self, person_id: UUID, episode_id: UUID
    ) -> list[Voiceprint]:
        stmt = (
            self._select()
            .where(
                Voiceprint.person_id == person_id,
                Voiceprint.episode_id == episode_id,
            )
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def delete_for_episode(self, person_id: UUID, episode_id: UUID) -> None:
        """Drop the sample-per-episode rows before storing a fresh one."""

        await self._session.execute(
            delete(Voiceprint).where(
                Voiceprint.person_id == person_id,
                Voiceprint.episode_id == episode_id,
            )
        )


@register_repository(Faceprint)
class FaceprintRepository(BaseRepository[Faceprint]):
    model = Faceprint

    def _order_by(self) -> Sequence[Any]:
        return (Faceprint.created_at.desc(), Faceprint.id.desc())

    async def list_for_person(self, person_id: UUID) -> list[Faceprint]:
        stmt = (
            self._select()
            .where(Faceprint.person_id == person_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def list_for_scope(
        self, person_id: UUID, model: str, episode_id: UUID
    ) -> list[Faceprint]:
        """One person's face samples for a model and episode."""

        stmt = (
            self._select()
            .where(
                Faceprint.person_id == person_id,
                Faceprint.model == model,
                Faceprint.episode_id == episode_id,
            )
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def list_for_show(
        self, show_id: UUID, model: str
    ) -> list[tuple[UUID, str, list[float]]]:
        """Every faceprint of one show's roster in one model space.

        ``(person_id, person_name, embedding)`` rows; the service aggregates
        them per person, so there is no pagination or ANN index here.
        """

        stmt = (
            select(Faceprint.person_id, Person.name, Faceprint.embedding)
            .join(Person, Person.id == Faceprint.person_id)
            .where(Person.show_id == show_id, Faceprint.model == model)
            .order_by(
                Person.name,
                Faceprint.person_id,
                Faceprint.created_at,
                Faceprint.id,
            )
        )
        rows = (await self._session.execute(stmt)).all()
        return [
            (person_id, person_name, embedding)
            for person_id, person_name, embedding in rows
        ]


@register_repository(Seat)
class SeatRepository(BaseRepository[Seat]):
    model = Seat

    def _order_by(self) -> Sequence[Any]:
        return (Seat.person_id, Seat.camera_key)

    async def list_for_show(self, show_id: UUID) -> list[Seat]:
        """Seats of every person on one show, ordered deterministically."""

        stmt = (
            self._select()
            .where(
                Seat.person_id.in_(
                    select(Person.id).where(Person.show_id == show_id)
                )
            )
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())


@register_repository(Mic)
class MicRepository(BaseRepository[Mic]):
    model = Mic

    def _order_by(self) -> Sequence[Any]:
        return (Mic.person_id, Mic.track_title)

    async def list_for_show(self, show_id: UUID) -> list[Mic]:
        """Microphones of every person on one show, ordered deterministically."""

        stmt = (
            self._select()
            .where(
                Mic.person_id.in_(
                    select(Person.id).where(Person.show_id == show_id)
                )
            )
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())
