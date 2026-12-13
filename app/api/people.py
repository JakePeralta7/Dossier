"""People routes."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Response, status

from app.api.deps import MatchServiceDep, PersonServiceDep
from app.api.schemas.common import Page
from app.api.schemas.errors import errors
from app.api.schemas.matches import EnrollRequest
from app.api.schemas.people import (
    PersonCreate,
    PersonDetailOut,
    PersonOut,
    PersonUpdate,
    SeatOut,
    SeatUpsert,
    VoiceprintOut,
)

router = APIRouter(tags=["people"])


@router.get("/api/people", response_model=Page[PersonOut], responses=errors(422))
async def list_people(
    service: PersonServiceDep,
    show_id: Annotated[UUID | None, Query()] = None,
    search: Annotated[str | None, Query(max_length=200)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[PersonOut]:
    result = await service.list(
        show_id=show_id, search=search, limit=limit, offset=offset
    )
    return Page(
        items=[PersonOut.model_validate(person) for person in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/api/people",
    response_model=PersonOut,
    status_code=201,
    responses=errors(404, 409, 422),
)
async def create_person(payload: PersonCreate, service: PersonServiceDep) -> PersonOut:
    person = await service.create(
        payload.show_id,
        payload.name,
        role=payload.role,
        aliases=payload.aliases,
        consent=payload.consent,
    )
    return PersonOut.model_validate(person)


@router.get(
    "/api/people/{person_id}",
    response_model=PersonDetailOut,
    responses=errors(404, 422),
)
async def get_person(
    person_id: UUID, service: PersonServiceDep
) -> PersonDetailOut:
    person = await service.detail(person_id)
    return PersonDetailOut.model_validate(person)


@router.patch(
    "/api/people/{person_id}",
    response_model=PersonOut,
    responses=errors(404, 409, 422),
)
async def update_person(
    person_id: UUID, payload: PersonUpdate, service: PersonServiceDep
) -> PersonOut:
    person = await service.update(person_id, **payload.model_dump(exclude_unset=True))
    return PersonOut.model_validate(person)


@router.get(
    "/api/people/{person_id}/voiceprints",
    response_model=list[VoiceprintOut],
    responses=errors(404, 422),
)
async def list_voiceprints(
    person_id: UUID, service: PersonServiceDep
) -> list[VoiceprintOut]:
    prints = await service.voiceprints(person_id)
    return [VoiceprintOut.model_validate(item) for item in prints]


@router.delete(
    "/api/people/{person_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses=errors(404, 422),
)
async def delete_person(person_id: UUID, service: PersonServiceDep) -> Response:
    """Forget a person and every biometric sample attached to them."""

    await service.delete(person_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.put(
    "/api/people/{person_id}/seats/{camera_key}",
    response_model=SeatOut,
    responses=errors(404, 422),
)
async def set_person_seat(
    person_id: UUID,
    camera_key: str,
    payload: SeatUpsert,
    service: PersonServiceDep,
) -> SeatOut:
    """Create or adjust one person's seat centre on one camera."""

    seat = await service.set_seat(
        person_id,
        camera_key,
        payload.cx,
        payload.cy,
        payload.confidence,
    )
    return SeatOut(
        camera_key=seat.camera_key,
        cx=float(seat.cx),
        cy=float(seat.cy),
        confidence=float(seat.confidence),
    )

@router.post(
    "/api/people/{person_id}/enroll",
    response_model=VoiceprintOut,
    responses=errors(404, 409, 422),
)
async def enroll_voiceprint(
    person_id: UUID, payload: EnrollRequest, service: MatchServiceDep
) -> VoiceprintOut:
    """Store the episode's cluster voiceprint for this person.

    ``analysis/voiceprints.json`` must exist (the ``embed_voices`` task writes
    it). The sample-per-episode rule replaces the previous row from the same
    episode and leaves samples from other episodes alone.
    """

    voiceprint = await service.enroll(person_id, payload.episode_id, payload.cluster)
    return VoiceprintOut.model_validate(voiceprint)
