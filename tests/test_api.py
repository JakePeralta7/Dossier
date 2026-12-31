"""Thin router tests: schemas serialise ORM entities and domain errors map."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import AsyncClient, Response

from app.api.deps import get_match_service, get_media_service
from app.api.errors import install_error_handlers
from app.api.schemas.errors import ErrorOut
from app.main import app
from app.models.episode import Episode
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.matches import MatchService
from app.services.media import MediaService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from tests.fakes import FakeObjectStore
from tests.settings_support import apply_settings

MISSING_ID = "01a251e0-0000-7000-8000-000000000000"


def assert_error(response: Response, status: int, code: str | None = None) -> ErrorOut:
    """Assert the status and that the body validates against the one schema."""

    assert response.status_code == status, response.text
    error = ErrorOut.model_validate(response.json())
    # Canonical members are authoritative for every handled error.
    assert error.type == "about:blank"
    assert error.title
    assert error.status == status
    assert error.instance is not None
    if code is not None:
        assert error.code == code
    return error


async def _season_id(client: AsyncClient, show_id: object) -> str:
    response = await client.post(
        f"/api/shows/{show_id}/seasons",
        json={"name": f"Season {uuid4().hex[:8]}"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def api_overrides(uow: UnitOfWork, fake_store: FakeObjectStore) -> dict[Any, Any]:
    return {
        get_match_service: lambda: MatchService(uow, store=fake_store),
        get_media_service: lambda: MediaService(uow, store=fake_store),
    }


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


async def test_validation_errors_use_the_canonical_envelope(client: AsyncClient) -> None:
    response = await client.post("/api/shows", json={}, headers={"X-Request-ID": "corr-validation"})

    assert response.status_code == 422
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    error = ErrorOut.model_validate(body)
    assert error.code == "ValidationError"
    assert error.title
    assert error.status == 422
    assert error.instance == "/api/shows"
    assert error.request_id == "corr-validation"
    # Field-level failures are canonical entries only.
    assert error.errors
    assert [(item.field, item.code, item.detail) for item in error.errors] == [
        ("name", "missing", "Field required")
    ]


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
        f"/api/shows/{show['id']}/episodes",
        json={
            "title": "Episode One",
            "season_id": await _season_id(client, show["id"]),
        },
    )
    assert episode.status_code == 201
    episode_id = episode.json()["id"]
    assert episode.json()["status"] == "pending"
    # The removed storage discriminators are no longer echoed.
    assert "storage" not in episode.json()
    assert "media_root" not in episode.json()

    episodes = await client.get(f"/api/shows/{show['id']}/episodes")
    assert episodes.status_code == 200
    assert episodes.json()["total"] == 1

    episode_detail = await client.get(f"/api/episodes/{episode_id}")
    assert episode_detail.status_code == 200
    assert episode_detail.json()["sources"] == []


async def test_storage_roots_routes_are_gone(client: AsyncClient) -> None:
    # Storage-root ingest was removed (feat(storage)!): no roots list or
    # browse endpoint — a re-added route answering 200 must fail here.
    assert (await client.get("/api/storage/roots")).status_code == 404
    assert (await client.get("/api/storage/roots/podcasts/browse")).status_code == 404


async def test_create_and_ingest_reject_removed_path_fields(
    client: AsyncClient,
) -> None:
    # The removed fields fail loudly (extra="forbid") instead of being
    # silently ignored: creation is upload-only, re-ingest takes no path.
    show = (await client.post("/api/shows", json={"name": "Path Rejection"})).json()

    season_id = await _season_id(client, show["id"])
    created = await client.post(
        f"/api/shows/{show['id']}/episodes",
        json={
            "title": "Old",
            "season_id": season_id,
            "storage_root": "podcasts",
            "source_path": "E10",
        },
    )
    assert created.status_code == 422

    # The legacy server-path key is rejected on its own too.
    legacy = await client.post(
        f"/api/shows/{show['id']}/episodes",
        json={
            "title": "Old",
            "season_id": season_id,
            "server_path": "shows/old/episode-1",
        },
    )
    assert legacy.status_code == 422

    episode = (
        await client.post(
            f"/api/shows/{show['id']}/episodes",
            json={"title": "Episode One", "season_id": season_id},
        )
    ).json()
    ingested = await client.post(
        f"/api/episodes/{episode['id']}/ingest", json={"source_path": "E10"}
    )
    assert ingested.status_code == 422


async def test_split_route(client: AsyncClient, uow: UnitOfWork) -> None:
    show = await ShowService(uow).create("Split API Show")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    episode = await EpisodeService(uow).create(show.id, "Split API Episode", season_id=season.id)
    first = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0)
    second = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=1.0, end_s=2.0)
    third = SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=2.0, end_s=3.0)
    async with uow.transaction():
        uow.session.add_all([first, second, third])
        await uow.session.flush()
    episode_id = episode.id
    first_id, second_id, third_id = first.id, second.id, third.id

    response = await client.post(
        f"/api/episodes/{episode_id}/matches/S0/split",
        json={"turn_ids": [str(first_id)]},
    )
    assert response.status_code == 200
    assert response.json() == {"cluster": "S0:s1", "moved": 1}

    named = await client.post(
        f"/api/episodes/{episode_id}/matches/S0/split",
        json={"turn_ids": [str(second_id)], "new_cluster": "S0:manual"},
    )
    assert named.status_code == 200
    assert named.json() == {"cluster": "S0:manual", "moved": 1}

    collision = await client.post(
        f"/api/episodes/{episode_id}/matches/S0/split",
        json={"turn_ids": [str(third_id)], "new_cluster": "S0:manual"},
    )
    assert collision.status_code == 422
    assert collision.json()["code"] == "InvalidOperationError"

    foreign = await client.post(
        f"/api/episodes/{episode_id}/matches/S0/split",
        json={"turn_ids": [str(first_id)]},
    )
    assert foreign.status_code == 422
    assert foreign.json()["code"] == "InvalidOperationError"

    vanished = await client.post(
        f"/api/episodes/{episode_id}/matches/S9/split",
        json={"turn_ids": [str(third_id)]},
    )
    assert vanished.status_code == 409
    assert vanished.json()["code"] == "ConflictError"

    empty = await client.post(
        f"/api/episodes/{episode_id}/matches/S0/split",
        json={"turn_ids": []},
    )
    assert empty.status_code == 422


async def test_domain_failures_use_the_error_contract(client: AsyncClient) -> None:
    missing = await client.get(f"/api/shows/{MISSING_ID}")
    not_found = assert_error(missing, 404, "NotFoundError")
    assert not_found.errors is None

    created = await client.post("/api/shows", json={"name": "Contract Show"})
    assert created.status_code == 201
    conflict = await client.post("/api/shows", json={"name": "Contract Show"})
    assert_error(conflict, 409, "ConflictError")


async def test_http_exceptions_use_the_error_contract(client: AsyncClient) -> None:
    # An unknown path is answered by FastAPI's own 404 HTTPException.
    response = await client.get("/api/does-not-exist")

    assert_error(response, 404, "HTTPError")


async def test_validation_errors_flatten_to_canonical_entries(client: AsyncClient) -> None:
    response = await client.post("/api/shows", json={"name": ""})

    error = assert_error(response, 422, "ValidationError")
    assert error.errors is not None
    assert {item.field for item in error.errors} == {"name"}

    query = await client.get("/api/shows", params={"limit": 0})
    query_error = assert_error(query, 422, "ValidationError")
    assert query_error.errors is not None
    assert {item.field for item in query_error.errors} == {"limit"}


async def test_nested_validation_errors_use_dotted_keys(client: AsyncClient) -> None:
    response = await client.post(
        f"/api/episodes/{MISSING_ID}/matches/S0/split",
        json={"turn_ids": ["not-a-uuid"]},
    )

    error = assert_error(response, 422, "ValidationError")
    assert error.errors is not None
    assert {(item.field, item.code, item.detail) for item in error.errors} == {
        ("turn_ids.0", "uuid_parsing", "invalid value")
    }
    assert "not-a-uuid" not in response.text


async def test_unsatisfiable_range_uses_the_error_contract(
    client: AsyncClient,
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> None:
    apply_settings(monkeypatch, datasets_dir=tmp_path)
    show = (await client.post("/api/shows", json={"name": "Range Show"})).json()
    episode = (
        await client.post(
            f"/api/shows/{show['id']}/episodes",
            json={
                "title": "Range Episode",
                "season_id": await _season_id(client, show["id"]),
            },
        )
    ).json()
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"0123456789")
    fake_store.objects["datasets/clip.mp4"] = b"0123456789"
    source = await uow.repository(Source).add(
        Source(
            episode_id=UUID(episode["id"]),
            kind="angle",
            key="camera",
            path=media.name,
            sha256="",
        )
    )

    response = await client.get(
        f"/api/episodes/{episode['id']}/media/{source.id}",
        headers={"Range": "bytes=999999-"},
    )

    assert response.status_code == 416
    assert response.headers["content-range"] == "bytes */10"
    error = ErrorOut.model_validate(response.json())
    assert error.code == "RangeNotSatisfiable"


async def test_unavailable_queue_uses_the_error_contract(
    client: AsyncClient, uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An explicitly unavailable queue (no pool on app.state), not merely the
    # absence left by the lifespan-less test transport.
    monkeypatch.setattr(app.state, "arq_pool", None, raising=False)
    show = (await client.post("/api/shows", json={"name": "Analyze Show"})).json()
    episode = await uow.repository(Episode).add(
        Episode(show_id=UUID(show["id"]), title="Ready", status="ready")
    )

    response = await client.post(f"/api/episodes/{episode.id}/analyze")

    assert_error(response, 503, "HTTPError")


def test_internal_error_handler_hides_details() -> None:
    test_app = FastAPI()
    install_error_handlers(test_app)

    @test_app.get("/boom")
    def boom() -> None:
        raise RuntimeError("secret detail")

    with TestClient(test_app, raise_server_exceptions=False) as test_client:
        response = test_client.get("/boom")

    assert response.status_code == 500
    assert response.json()["code"] == "InternalError"
    assert "secret detail" not in response.text


def test_canonical_error_envelope_contract_table() -> None:
    """The backend-only JSON table (web/src/test/error-envelopes.contract.json)
    validates against ErrorOut per status. The frontend now consumes the shared
    errorEnvelopes table from @jakeperalta7/ui-components/test/errorEnvelopes."""

    table_path = (
        Path(__file__).resolve().parents[1]
        / "web"
        / "src"
        / "test"
        / "error-envelopes.contract.json"
    )
    table = json.loads(table_path.read_text(encoding="utf-8"))
    assert set(table) == {"400", "401", "403", "404", "409", "422"}

    for status, body in table.items():
        error = ErrorOut.model_validate(body)
        assert error.status == int(status)
        assert error.type == "about:blank"
        assert error.title
        assert error.instance
        assert error.request_id
        if error.errors:
            assert all(item.field and item.code and item.detail for item in error.errors)


def test_error_responses_are_documented() -> None:
    schema = app.openapi()
    expected = {
        ("/api/shows", "post"): {409, 422},
        ("/api/shows/{show_id}", "get"): {404, 422},
        ("/api/episodes/{episode_id}/media/{source_id}", "get"): {404, 416, 422},
        ("/api/episodes/{episode_id}/analyze", "post"): {404, 422, 503},
        ("/api/episodes/{episode_id}/edit/session", "post"): {404, 422},
    }
    for (path, method), statuses in expected.items():
        responses = schema["paths"][path][method]["responses"]
        for status in statuses:
            content = responses[str(status)]["content"]["application/json"]
            assert content["schema"]["$ref"] == "#/components/schemas/ErrorOut"

    assert "ErrorOut" in schema["components"]["schemas"]

    # The raw-bytes project PUT must document its binary request body (the
    # generated web types need it; FastAPI cannot infer a body here).
    put_body = schema["paths"]["/api/episodes/{episode_id}/edit/project"]["put"]["requestBody"]
    assert put_body["required"] is True
    assert put_body["content"]["application/octet-stream"]["schema"] == {
        "type": "string",
        "format": "binary",
    }

    # Every documented error response is the single envelope.
    structured: dict[tuple[str, str, str], str] = {}

    # No route documents FastAPI's default validation shape any more. /readyz
    # keeps its setup-mode ReadyzIncompleteOut 503 contract.
    for path, operations in schema["paths"].items():
        for method, operation in operations.items():
            if method == "parameters":
                continue
            for status, response in operation.get("responses", {}).items():
                if status.startswith("2") or (path in {"/readyz"} and status == "503"):
                    continue
                for media, content in (response.get("content") or {}).items():
                    expected_ref = structured.get(
                        (path, method, status), "#/components/schemas/ErrorOut"
                    )
                    assert content.get("schema", {}).get("$ref") == expected_ref, (
                        method,
                        path,
                        status,
                        media,
                    )
