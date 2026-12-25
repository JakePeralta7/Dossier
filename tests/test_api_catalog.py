"""HTTP contract for the read-only catalog metadata route."""

from __future__ import annotations

from httpx import AsyncClient

from app.repositories.unit_of_work import UnitOfWork
from tests.test_api_auth_tokens import _configure_oidc, _session_headers, _sign_in


async def test_catalog_route_returns_catalog_metadata_without_secrets(
    client: AsyncClient,
) -> None:
    response = await client.get("/api/catalog")

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"tasks", "providers"}
    assert body["tasks"]
    task_keys = {task["key"] for task in body["tasks"]}
    assert {"detect_faces", "transcribe", "analyze_episode"} <= task_keys
    providers = {provider["catalog"]: provider for provider in body["providers"]}
    assert {
        "face-detectors",
        "diarizers",
        "asd-backends",
        "voice-embedders",
        "face-embedders",
        "transcribers",
        "vad-backends",
    } <= set(providers)
    assert providers["transcribers"]["label"] == "asr"
    assert providers["transcribers"]["settings_field"] == "asr_backend"
    assert providers["vad-backends"]["label"] == "vad"
    assert providers["vad-backends"]["settings_field"] == "vad_backend"
    assert {entry["key"] for entry in providers["vad-backends"]["entries"]} == {
        "silero",
        "energy",
    }
    assert "secret" not in response.text.lower()
    assert "password" not in response.text.lower()


async def test_catalog_route_follows_the_oidc_session_gate(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    await _configure_oidc(uow)

    unauth = await client.get("/api/catalog")
    assert unauth.status_code == 401, unauth.text
    assert unauth.json()["code"] == "auth_required"

    _user, _session, raw = await _sign_in(uow)
    authed = await client.get("/api/catalog", headers=_session_headers(raw))
    assert authed.status_code == 200, authed.text
    assert authed.json()["tasks"]
