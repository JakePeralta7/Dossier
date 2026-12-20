"""The sync/async facades, raw requests and the token's secrecy."""

from __future__ import annotations

import pytest
from fakes import make_operation
from pydantic import SecretStr

from dossier_client.client import AsyncDossierClient, DossierClient
from dossier_client.errors import ConfigurationError, PermissionDeniedError, TransportError
from dossier_client.models import MicOut
from dossier_client.plugins.builtin import AuthPlugin, CorrelationPlugin
from dossier_client.registry import OperationRegistry, Scope
from dossier_client.testing import AsyncFakeTransport, FakeTransport, make_response
from dossier_client.transport import Timeout

BASE = "https://dossier.example.com"
TOKEN = "dos_fake_token_value_1234567890"


def operation(**overrides):
    values = {
        "id": "mic_get",
        "method": "GET",
        "path": "/mic",
        "resource": "mic",
        "required_scope": Scope.READ,
        "request_model": None,
        "response_model": MicOut,
        "path_params": (),
    }
    values.update(overrides)
    return make_operation(**values)


def sync_client(responses, **kwargs):
    transport = FakeTransport(responses)
    registry = kwargs.pop("registry", OperationRegistry((operation(),)))
    client = DossierClient(
        BASE,
        SecretStr(TOKEN),
        transport=transport,
        registry=registry,
        **kwargs,
    )
    return client, transport


def test_base_url_is_normalized() -> None:
    client, _ = sync_client([])
    assert client.base_url == f"{BASE}/api/v1"
    client.close()


def test_token_is_optional() -> None:
    transport = FakeTransport([make_response(200, {"track_title": "x"})])
    client = DossierClient(BASE, transport=transport, registry=OperationRegistry((operation(),)))
    assert client.token_configured is False
    client.execute("mic_get")
    assert "Authorization" not in transport.requests[0].headers
    client.close()


def test_token_must_be_a_secret_str() -> None:
    with pytest.raises(ConfigurationError):
        DossierClient(BASE, "plain-token")  # type: ignore[arg-type]


def test_token_never_appears_in_the_client_repr() -> None:
    client, _ = sync_client([])
    assert TOKEN not in repr(client)
    assert client.token_configured is True
    client.close()


def test_execute_runs_through_the_registry() -> None:
    client, transport = sync_client([make_response(200, {"track_title": "Mic"})])
    result = client.execute("mic_get")
    assert isinstance(result.data, MicOut)
    request = transport.requests[0]
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert TOKEN not in request.url
    assert TOKEN not in repr(request.headers.get("Accept"))
    client.close()


def test_typed_resources_are_exposed() -> None:
    client, _ = sync_client([])
    for name in (
        "shows",
        "seasons",
        "episodes",
        "stats",
        "resources",
        "people",
        "identity",
        "exports",
        "jobs",
        "tracks",
        "turns",
        "transcript",
        "training",
    ):
        assert getattr(client, name) is not None
    client.close()


def test_context_manager_closes_the_transport() -> None:
    transport = FakeTransport([])
    with DossierClient(BASE, transport=transport) as client:
        assert client.base_url == f"{BASE}/api/v1"
    assert transport.closed is True


def test_caller_plugins_can_replace_non_protected_defaults() -> None:
    client, _ = sync_client([], plugins=(CorrelationPlugin(generator=lambda: "custom"),))
    ids = client._executor._chain.plugin_ids()
    assert ids.count("correlation") == 1
    client.close()


def test_protected_defaults_cannot_be_replaced() -> None:
    with pytest.raises(ConfigurationError, match="duplicate plugin id"):
        sync_client([], plugins=(AuthPlugin(SecretStr("other")),))


def test_read_only_client_blocks_writes() -> None:
    registry = OperationRegistry(
        (
            operation(
                id="mic_post",
                method="POST",
                required_scope=Scope.WRITE,
                response_model=MicOut,
            ),
        )
    )
    client, transport = sync_client(
        [make_response(200, {"track_title": "x"})], registry=registry, read_only=True
    )
    with pytest.raises(PermissionDeniedError):
        client.execute("mic_post")
    assert transport.requests == []
    client.close()


# -- raw requests -----------------------------------------------------------


def test_raw_request_uses_the_origin_and_the_token() -> None:
    client, transport = sync_client([make_response(200, {"raw": True})])
    response = client.request_raw("GET", "/api/episodes/abc/media", query={"download": True})
    assert response.status_code == 200
    request = transport.requests[0]
    assert request.url == f"{BASE}/api/episodes/abc/media?download=true"
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert request.timeout == Timeout()
    client.close()


def test_raw_request_preserves_a_deployment_prefix() -> None:
    transport = FakeTransport([make_response(200)])
    client = DossierClient("https://dossier.example.com/dossier", transport=transport)
    client.request_raw("GET", "/api/jobs")
    assert transport.requests[0].url == "https://dossier.example.com/dossier/api/jobs"
    client.close()


@pytest.mark.parametrize(
    "path",
    [
        "https://evil.example.com/api/shows",
        "/shows",
        "/api/../settings",
        "/api/shows?x=1",
        "/api//evil",
        "/api/settings",
        "/api/auth/oidc/login",
        "/api/auth/tokens",
        "/api/episodes/abc/edit/session",
        "/setup",
    ],
)
def test_raw_request_refuses_unsafe_paths(path: str) -> None:
    client, transport = sync_client([])
    with pytest.raises(ConfigurationError):
        client.request_raw("GET", path)
    assert transport.requests == []
    client.close()


def test_raw_request_refuses_reserved_headers_and_bad_methods() -> None:
    client, _ = sync_client([])
    with pytest.raises(ConfigurationError, match="reserved"):
        client.request_raw("GET", "/api/shows", headers={"Authorization": "Bearer other"})
    with pytest.raises(ConfigurationError, match="unsupported raw HTTP method"):
        client.request_raw("TRACE", "/api/shows")
    with pytest.raises(ConfigurationError, match="bytes"):
        client.request_raw("POST", "/api/shows", content="text")  # type: ignore[arg-type]
    client.close()


def test_raw_request_wraps_transport_failures() -> None:
    client, _ = sync_client([RuntimeError("boom")])
    with pytest.raises(TransportError, match="RuntimeError: boom"):
        client.request_raw("GET", "/api/shows")
    client.close()


# -- async facade -----------------------------------------------------------


async def test_async_client_execute_raw_and_close() -> None:
    transport = AsyncFakeTransport(
        [make_response(200, {"track_title": "x"}), make_response(200, {"raw": 1})]
    )
    async with AsyncDossierClient(
        BASE, SecretStr(TOKEN), transport=transport, registry=OperationRegistry((operation(),))
    ) as client:
        result = await client.execute("mic_get")
        assert isinstance(result.data, MicOut)
        raw = await client.request_raw("GET", "/api/episodes/abc/media")
        assert raw.status_code == 200
        assert transport.requests[1].headers["Authorization"] == f"Bearer {TOKEN}"
    assert transport.closed is True
