"""Season CRUD, required-season creation, episode move and EpisodeOut fields."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import update

from app.api.deps import get_episode_service, get_uow
from app.core.ids import new_uuid7
from app.main import app
from app.models.episode import Episode
from app.models.season import Season
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from tests.fakes import FakeObjectStore


@pytest.fixture
async def client(uow: UnitOfWork) -> AsyncIterator[AsyncClient]:
    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    app.dependency_overrides[get_uow] = override_uow
    # Uploads construct an IngestService eagerly; the fake store keeps the
    # season-validation failure ahead of any real object-store wiring.
    app.dependency_overrides[get_episode_service] = lambda: EpisodeService(
        uow, store=FakeObjectStore()
    )
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


async def _show(client: AsyncClient, name: str = "Season Show") -> dict[str, object]:
    response = await client.post("/api/shows", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()


async def _season(
    client: AsyncClient, show_id: object, name: str = "Season 1"
) -> dict[str, object]:
    response = await client.post(
        f"/api/shows/{show_id}/seasons", json={"name": name}
    )
    assert response.status_code == 201, response.text
    return response.json()


async def _episode(
    client: AsyncClient, show_id: object, season_id: object, title: str = "Pilot"
) -> dict[str, object]:
    response = await client.post(
        f"/api/shows/{show_id}/episodes",
        json={"title": title, "season_id": season_id},
    )
    assert response.status_code == 201, response.text
    return response.json()


async def test_season_crud_counts_and_ordering(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    show = await _show(client)
    # Names are trimmed on create.
    first = await _season(client, show["id"], "  Season 2  ")
    assert first["name"] == "Season 2"
    assert first["show_id"] == show["id"]
    assert first["episode_count"] == 0
    assert first["created_at"] and first["updated_at"]

    second = await _season(client, show["id"], "Season 1")
    # Force distinct created_at values: every row in this test shares the
    # outer transaction timestamp, so the API order would otherwise be an
    # id tie-break rather than a created_at ordering check.
    await uow.session.execute(
        update(Season)
        .where(Season.id == first["id"])
        .values(created_at=datetime(2026, 2, 1, tzinfo=UTC))
    )
    await uow.session.execute(
        update(Season)
        .where(Season.id == second["id"])
        .values(created_at=datetime(2026, 1, 1, tzinfo=UTC))
    )
    await uow.session.flush()

    listed = await client.get(f"/api/shows/{show['id']}/seasons")
    assert listed.status_code == 200, listed.text
    assert [row["name"] for row in listed.json()] == ["Season 1", "Season 2"]

    await _episode(client, show["id"], second["id"], "One")
    await _episode(client, show["id"], second["id"], "Two")
    await _episode(client, show["id"], first["id"], "Three")

    listed = await client.get(f"/api/shows/{show['id']}/seasons")
    counts = {row["id"]: row["episode_count"] for row in listed.json()}
    assert counts == {second["id"]: 2, first["id"]: 1}

    renamed = await client.patch(
        f"/api/shows/{show['id']}/seasons/{second['id']}",
        json={"name": "  Season One  "},
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["name"] == "Season One"
    assert renamed.json()["episode_count"] == 2

    deleted = await client.delete(f"/api/shows/{show['id']}/seasons/{first['id']}")
    assert deleted.status_code == 204
    listed = await client.get(f"/api/shows/{show['id']}/seasons")
    assert [row["id"] for row in listed.json()] == [second["id"]]


async def test_season_name_validation_and_duplicates(client: AsyncClient) -> None:
    show = await _show(client, "Validation Show")

    missing_show = await client.post(
        f"/api/shows/{new_uuid7()}/seasons", json={"name": "Season 1"}
    )
    assert missing_show.status_code == 404

    missing_list = await client.get(f"/api/shows/{new_uuid7()}/seasons")
    assert missing_list.status_code == 404

    empty = await client.post(
        f"/api/shows/{show['id']}/seasons", json={"name": ""}
    )
    assert empty.status_code == 422

    blank = await client.post(
        f"/api/shows/{show['id']}/seasons", json={"name": "   "}
    )
    assert blank.status_code == 422
    assert blank.json()["code"] == "InvalidOperationError"

    season = await _season(client, show["id"], "Season 1")
    for duplicate in ("Season 1", "season 1", "  Season 1  "):
        response = await client.post(
            f"/api/shows/{show['id']}/seasons", json={"name": duplicate}
        )
        assert response.status_code == 409, duplicate
        assert response.json()["code"] == "ConflictError"

    # The same name under another show is fine (uniqueness is per show).
    other_show = await _show(client, "Other Validation Show")
    assert (await _season(client, other_show["id"], "Season 1"))["name"] == "Season 1"

    # Renaming onto an existing name conflicts too; blank renames are 422.
    second = await _season(client, show["id"], "Season 2")
    conflict = await client.patch(
        f"/api/shows/{show['id']}/seasons/{second['id']}",
        json={"name": "season 1"},
    )
    assert conflict.status_code == 409

    blank_rename = await client.patch(
        f"/api/shows/{show['id']}/seasons/{season['id']}", json={"name": "  "}
    )
    assert blank_rename.status_code == 422

    missing_name = await client.patch(
        f"/api/shows/{show['id']}/seasons/{season['id']}", json={}
    )
    assert missing_name.status_code == 422


async def test_season_item_routes_reject_cross_show(client: AsyncClient) -> None:
    show = await _show(client, "Mine Show")
    other = await _show(client, "Theirs Show")
    season = await _season(client, show["id"], "Season 1")

    renamed = await client.patch(
        f"/api/shows/{other['id']}/seasons/{season['id']}",
        json={"name": "Hijacked"},
    )
    assert renamed.status_code == 404
    assert renamed.json()["code"] == "NotFoundError"

    deleted = await client.delete(f"/api/shows/{other['id']}/seasons/{season['id']}")
    assert deleted.status_code == 404

    # The season is untouched under its own show.
    listed = await client.get(f"/api/shows/{show['id']}/seasons")
    assert [row["name"] for row in listed.json()] == ["Season 1"]

    missing = new_uuid7()
    assert (
        await client.patch(
            f"/api/shows/{show['id']}/seasons/{missing}", json={"name": "Nope"}
        )
    ).status_code == 404
    assert (
        await client.delete(f"/api/shows/{show['id']}/seasons/{missing}")
    ).status_code == 404


async def test_delete_season_unseasons_episodes_but_keeps_them(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    show = await _show(client, "Delete Season Show")
    season = await _season(client, show["id"], "Season 7")
    episode = await _episode(client, show["id"], season["id"], "S7E11")

    deleted = await client.delete(f"/api/shows/{show['id']}/seasons/{season['id']}")
    assert deleted.status_code == 204

    # The FK SET NULL happened in the database; expire the shared test
    # session so the reads below re-read it (a fresh request session would).
    uow.session.expire_all()
    stored = await uow.repository(Episode).get(episode["id"])
    assert stored is not None
    assert stored.season_id is None

    detail = await client.get(f"/api/episodes/{episode['id']}")
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["season_id"] is None
    assert body["season_name"] is None
    assert body["show_name"] == "Delete Season Show"

    listed = await client.get(f"/api/shows/{show['id']}/episodes")
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["season_id"] is None
    assert listed.json()["items"][0]["season_name"] is None


async def test_episode_create_requires_a_season_of_the_show(
    client: AsyncClient,
) -> None:
    show = await _show(client, "Create Season Show")
    other = await _show(client, "Foreign Show")
    season = await _season(client, show["id"], "Season 3")
    foreign = await _season(client, other["id"], "Foreign Season")

    missing = await client.post(
        f"/api/shows/{show['id']}/episodes", json={"title": "No season"}
    )
    assert missing.status_code == 422
    assert missing.json()["fields"] is not None
    assert "season_id" in missing.json()["fields"]

    unknown = await client.post(
        f"/api/shows/{show['id']}/episodes",
        json={"title": "Ghost season", "season_id": str(new_uuid7())},
    )
    assert unknown.status_code == 404
    assert unknown.json()["code"] == "NotFoundError"

    cross_show = await client.post(
        f"/api/shows/{show['id']}/episodes",
        json={"title": "Wrong show", "season_id": foreign["id"]},
    )
    assert cross_show.status_code == 422
    assert cross_show.json()["code"] == "InvalidOperationError"

    created = await client.post(
        f"/api/shows/{show['id']}/episodes",
        json={"title": "Right", "season_id": season["id"]},
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["season_id"] == season["id"]
    assert body["season_name"] == "Season 3"
    assert body["show_name"] == "Create Season Show"


async def test_upload_requires_a_season_of_the_show(client: AsyncClient) -> None:
    show = await _show(client, "Upload Season Show")
    other = await _show(client, "Upload Foreign Show")
    foreign = await _season(client, other["id"], "Foreign Season")
    files = [("files", ("clip.mp4", b"not media", "video/mp4"))]

    missing = await client.post(
        f"/api/shows/{show['id']}/episodes/upload",
        data={"title": "No season"},
        files=files,
    )
    assert missing.status_code == 422
    assert missing.json()["fields"] is not None
    assert "season_id" in missing.json()["fields"]

    unknown = await client.post(
        f"/api/shows/{show['id']}/episodes/upload",
        data={"title": "Ghost", "season_id": str(new_uuid7())},
        files=files,
    )
    assert unknown.status_code == 404
    assert unknown.json()["code"] == "NotFoundError"

    cross_show = await client.post(
        f"/api/shows/{show['id']}/episodes/upload",
        data={"title": "Wrong show", "season_id": foreign["id"]},
        files=files,
    )
    assert cross_show.status_code == 422
    assert cross_show.json()["code"] == "InvalidOperationError"


async def test_move_episode_between_seasons(client: AsyncClient) -> None:
    show = await _show(client, "Move Show")
    other = await _show(client, "Move Foreign Show")
    season_a = await _season(client, show["id"], "Season A")
    season_b = await _season(client, show["id"], "Season B")
    foreign = await _season(client, other["id"], "Foreign Season")
    episode = await _episode(client, show["id"], season_a["id"])
    url = f"/api/episodes/{episode['id']}/season"

    moved = await client.patch(url, json={"season_id": season_b["id"]})
    assert moved.status_code == 200, moved.text
    assert moved.json()["season_id"] == season_b["id"]
    assert moved.json()["season_name"] == "Season B"
    assert moved.json()["show_name"] == "Move Show"

    unassigned = await client.patch(url, json={"season_id": None})
    assert unassigned.status_code == 200, unassigned.text
    assert unassigned.json()["season_id"] is None
    assert unassigned.json()["season_name"] is None

    missing_field = await client.patch(url, json={})
    assert missing_field.status_code == 422

    unknown = await client.patch(url, json={"season_id": str(new_uuid7())})
    assert unknown.status_code == 404
    assert unknown.json()["code"] == "NotFoundError"

    cross_show = await client.patch(url, json={"season_id": foreign["id"]})
    assert cross_show.status_code == 422
    assert cross_show.json()["code"] == "InvalidOperationError"

    # Rejected moves changed nothing, and a missing episode is a 404.
    detail = await client.get(f"/api/episodes/{episode['id']}")
    assert detail.json()["season_id"] is None
    assert (
        await client.patch(
            f"/api/episodes/{new_uuid7()}/season", json={"season_id": None}
        )
    ).status_code == 404

    # Assign again: both detail and list carry the season fields.
    await client.patch(url, json={"season_id": season_a["id"]})
    detail = await client.get(f"/api/episodes/{episode['id']}")
    assert detail.json()["season_id"] == season_a["id"]
    assert detail.json()["season_name"] == "Season A"
    assert detail.json()["show_name"] == "Move Show"

    listed = await client.get(f"/api/shows/{show['id']}/episodes")
    item = listed.json()["items"][0]
    assert item["season_id"] == season_a["id"]
    assert item["season_name"] == "Season A"
    assert item["show_name"] == "Move Show"


async def test_episode_out_for_unseasoned_legacy_episode(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    show = await _show(client, "Legacy Show")
    # Direct-row legacy episodes start unseasoned; reads must still populate
    # show_name (and null season fields) without lazy-load errors.
    episode = await uow.repository(Episode).add(
        Episode(show_id=UUID(str(show["id"])), title="Legacy")
    )

    detail = await client.get(f"/api/episodes/{episode.id}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["season_id"] is None
    assert detail.json()["season_name"] is None
    assert detail.json()["show_name"] == "Legacy Show"

    listed = await client.get(f"/api/shows/{show['id']}/episodes")
    item = listed.json()["items"][0]
    assert item["season_id"] is None
    assert item["season_name"] is None
    assert item["show_name"] == "Legacy Show"
