"""Regression: GET /api/shows/{id} must round-trip each person's mics."""

from __future__ import annotations

from httpx import AsyncClient

from app.repositories.unit_of_work import UnitOfWork
from app.services.people import PersonService


async def test_show_detail_includes_person_mics(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    show = await client.post("/api/shows", json={"name": "Mic Show"})
    assert show.status_code == 201, show.text
    show_id = show.json()["id"]

    person = await client.post(
        "/api/people",
        json={
            "show_id": show_id,
            "name": "Dana",
            "role": "host",
            "aliases": [],
            "consent": {"status": "granted"},
        },
    )
    assert person.status_code == 201, person.text
    person_id = person.json()["id"]

    # There is no mic route; seed through the service, as other tests do.
    await PersonService(uow).add_mic(person_id, "Mic 1", -6.0)

    # The shared test session would otherwise reuse identity-mapped objects
    # whose mics were already loaded; expire so the detail query alone must
    # carry Person.mics, exactly like a fresh request session.
    uow.session.expire_all()

    detail = await client.get(f"/api/shows/{show_id}")
    assert detail.status_code == 200, detail.text
    people = detail.json()["people"]
    assert len(people) == 1
    assert people[0]["mics"][0]["track_title"] == "Mic 1"
