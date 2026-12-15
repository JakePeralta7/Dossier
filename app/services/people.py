"""Person use cases: roster CRUD, seats, mics and biometric prints."""

from __future__ import annotations

import builtins
from typing import Any
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from app.core.consent import ConsentError, normalize_consent
from app.core.exceptions import ConflictError, InvalidOperationError, NotFoundError
from app.models.mic import Mic
from app.models.person import Person
from app.models.seat import Seat
from app.models.show import Show
from app.models.voiceprint import Voiceprint
from app.repositories.person import (
    MicRepository,
    PersonRepository,
    SeatRepository,
    VoiceprintRepository,
)
from app.services.base import BaseService, PageResult


class PersonService(BaseService):
    async def create(
        self,
        show_id: UUID,
        name: str,
        *,
        role: str = "",
        aliases: list[str] | None = None,
        consent: dict[str, Any] | None = None,
    ) -> Person:
        record = _consent_or_422(consent)
        await self._uow.repository(Show).require(show_id)
        people = self._uow.repository(Person)
        try:
            async with self._uow.transaction():
                person = await people.add(
                    Person(
                        show_id=show_id,
                        name=name,
                        role=role,
                        aliases=aliases or [],
                        consent=record,
                    )
                )
                await self._uow.session.refresh(person, attribute_names=["mics"])
        except IntegrityError as exc:
            raise ConflictError(f"person {name!r} already exists on this show") from exc
        return person

    async def list(
        self,
        *,
        show_id: UUID | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> PageResult[Person]:
        people = self._uow.repo(PersonRepository)
        return PageResult(
            items=await people.search(show_id=show_id, search=search, limit=limit, offset=offset),
            total=await people.count_search(show_id=show_id, search=search),
        )

    async def detail(self, person_id: UUID) -> Person:
        person = await self._uow.repo(PersonRepository).with_prints(person_id)
        if person is None:
            raise NotFoundError("person", person_id)
        return person

    async def update(
        self,
        person_id: UUID,
        *,
        name: str | None = None,
        role: str | None = None,
        aliases: builtins.list[str] | None = None,
        consent: dict[str, Any] | None = None,
    ) -> Person:
        record = _consent_or_422(consent) if consent is not None else None
        people = self._uow.repository(Person)
        try:
            async with self._uow.transaction():
                person = await people.require(person_id)
                if name is not None:
                    person.name = name
                if role is not None:
                    person.role = role
                if aliases is not None:
                    person.aliases = aliases
                if record is not None:
                    person.consent = record
                if (
                    name is not None
                    or role is not None
                    or aliases is not None
                    or record is not None
                ):
                    await self._uow.session.flush()
                    await self._uow.session.refresh(person)
                await self._uow.session.refresh(person, attribute_names=["mics"])
        except IntegrityError as exc:
            raise ConflictError(f"person {name!r} already exists on this show") from exc
        return person

    async def set_seat(
        self,
        person_id: UUID,
        camera_key: str,
        cx: float,
        cy: float,
        confidence: float = 0.0,
    ) -> Seat:
        """Upsert a person's seat centre on one camera (manual adjustment).

        Replaces the former add-only ``add_seat``, which no route, task or
        UI ever reached: seat derivation writes through the same upsert
        semantics (``MatchService.derive_seats``), and this method is the
        operator-adjustment path on top of derived rows.
        """

        camera = camera_key.strip()
        if not camera:
            raise InvalidOperationError("seat camera_key must not be empty")
        if not 0.0 <= confidence <= 1.0:
            raise InvalidOperationError("seat confidence must be between 0 and 1")
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            raise InvalidOperationError("seat centre must be within the frame")
        await self._uow.repository(Person).require(person_id)
        seats = self._uow.repo(SeatRepository)
        async with self._uow.transaction():
            seat = await seats.get(person_id, camera)
            if seat is None:
                seat = await seats.add(
                    Seat(
                        person_id=person_id,
                        camera_key=camera,
                        cx=float(cx),
                        cy=float(cy),
                        confidence=float(confidence),
                        origin="manual",
                    )
                )
            else:
                seat.cx = float(cx)
                seat.cy = float(cy)
                seat.confidence = float(confidence)
                seat.origin = "manual"
                await self._uow.session.flush()
        return seat

    async def add_mic(self, person_id: UUID, track_title: str, gain_db: float | None = None) -> Mic:
        await self._uow.repository(Person).require(person_id)
        mics = self._uow.repo(MicRepository)
        try:
            async with self._uow.transaction():
                mic = await mics.add(
                    Mic(
                        person_id=person_id,
                        track_title=track_title,
                        gain_db=gain_db,
                    )
                )
        except IntegrityError as exc:
            raise ConflictError(f"mic {track_title!r} already exists for this person") from exc
        return mic

    async def voiceprints(self, person_id: UUID) -> builtins.list[Voiceprint]:
        await self._uow.repository(Person).require(person_id)
        return await self._uow.repo(VoiceprintRepository).list_for_person(person_id)

    async def delete(self, person_id: UUID) -> None:
        people = self._uow.repository(Person)
        async with self._uow.transaction():
            person = await people.require(person_id)
            await people.delete(person)


def _consent_or_422(consent: dict[str, Any] | None) -> dict[str, Any]:
    """Validate a consent write; a bad record is a 422, like other bad input."""

    try:
        return normalize_consent(consent)
    except ConsentError as exc:
        raise InvalidOperationError(str(exc)) from exc
