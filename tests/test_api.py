"""Thin router tests: schemas serialise ORM entities and domain errors map."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.deps import get_uow
from app.main import app
from app.repositories.unit_of_work import UnitOfWork


@pytest.fixture
async def client(uow: UnitOfWork) -> AsyncIterator[AsyncClient]:
    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    app.dependency_overrides[get_uow] = override_uow
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


async def test_show_routes(client: AsyncClient) -> None:
    created = await client.post("/api/shows", json={"name": "API Show"})
    assert created.status_code == 201
    show = created.json()
    assert show["name"] == "API Show"

    listed = await client.get("/api/shows")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["id"] == show["id"]

    detail = await client.get(f"/api/shows/{show['id']}")
    assert detail.status_code == 200
    assert detail.json()["people"] == []

    people = await client.get(f"/api/shows/{show['id']}/people")
    assert people.status_code == 200
    assert people.json()["items"] == []

    conflict = await client.post("/api/shows", json={"name": "API Show"})
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "ConflictError"

    missing = await client.get("/api/shows/01a251e0-0000-7000-8000-000000000000")
    assert missing.status_code == 404


async def test_person_and_episode_routes(client: AsyncClient) -> None:
    show = (await client.post("/api/shows", json={"name": "Roster API"})).json()

    person = await client.post(
        "/api/people",
        json={
            "show_id": show["id"],
            "name": "Dana",
            "role": "host",
            "aliases": ["Dani"],
            "consent": {"status": "granted"},
        },
    )
    assert person.status_code == 201
    person_id = person.json()["id"]

    refused = await client.patch(
        f"/api/people/{person_id}",
        json={"consent": {"granted": True, "withdrawn_at": "2026-01-01T00:00:00Z"}},
    )
    assert refused.status_code == 422
    assert refused.json()["code"] == "InvalidOperationError"

    patched = await client.patch(
        f"/api/people/{person_id}", json={"role": "guest", "name": "Dana B"}
    )
    assert patched.status_code == 200
    assert patched.json()["role"] == "guest"
    assert patched.json()["name"] == "Dana B"

    detail = await client.get(f"/api/people/{person_id}")
    assert detail.status_code == 200
    assert detail.json()["voiceprints"] == []
    assert detail.json()["seats"] == []

    prints = await client.get(f"/api/people/{person_id}/voiceprints")
    assert prints.status_code == 200
    assert prints.json() == []

    deleted = await client.delete(f"/api/people/{person_id}")
    assert deleted.status_code == 204
    assert (await client.get(f"/api/people/{person_id}")).status_code == 404

    episode = await client.post(
        f"/api/shows/{show['id']}/episodes", json={"title": "Episode One"}
    )
    assert episode.status_code == 201
    episode_id = episode.json()["id"]
    assert episode.json()["status"] == "pending"

    episodes = await client.get(f"/api/shows/{show['id']}/episodes")
    assert episodes.status_code == 200
    assert episodes.json()["total"] == 1

    episode_detail = await client.get(f"/api/episodes/{episode_id}")
    assert episode_detail.status_code == 200
    assert episode_detail.json()["sources"] == []


async def test_storage_roots_and_browse(
    client: AsyncClient, monkeypatch, tmp_path
) -> None:  # type: ignore[no-untyped-def]
    import json

    from app.config import settings

    root = tmp_path / "podcasts"
    (root / "Pottercast" / "S7" / "E10").mkdir(parents=True)
    (root / "Pottercast" / "S7" / "E10" / "all.mov").write_bytes(b"x")
    monkeypatch.setattr(settings, "media_roots_file", None)
    monkeypatch.setattr(
        settings,
        "media_roots",
        json.dumps(
            [
                {
                    "name": "podcasts",
                    "kind": "smb",
                    "path": root.as_posix(),
                }
            ]
        ),
    )

    roots = await client.get("/api/storage/roots")
    assert roots.status_code == 200
    assert roots.json()[0]["name"] == "podcasts"
    assert roots.json()[0]["kind"] == "smb"

    browsed = await client.get("/api/storage/roots/podcasts/browse")
    assert browsed.status_code == 200
    assert [row["name"] for row in browsed.json()] == ["Pottercast"]

    nested = await client.get(
        "/api/storage/roots/podcasts/browse",
        params={"path": "Pottercast/S7/E10"},
    )
    assert nested.status_code == 200
    assert nested.json()[0]["name"] == "all.mov"
    assert nested.json()[0]["is_dir"] is False

    escaped = await client.get(
        "/api/storage/roots/podcasts/browse", params={"path": "../"}
    )
    assert escaped.status_code == 422
