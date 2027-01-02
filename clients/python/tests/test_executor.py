"""Executor behaviour: success shapes, problem envelopes, retries, plugins."""

from __future__ import annotations

import json
from typing import Any

import pytest

from dossier_client.errors import (
    AuthenticationError,
    ConfigurationError,
    ConflictError,
    DossierClientError,
    NotFoundError,
    PayloadTooLargeError,
    PermissionDeniedError,
    PreconditionRequiredError,
    ProtocolError,
    RangeNotSatisfiableError,
    RateLimitedError,
    ServerError,
    TransportError,
    UnsupportedMediaTypeError,
    ValidationFailedError,
)
from dossier_client.executor import AsyncExecutor, SyncExecutor
from dossier_client.models import MicOut, PageShowOut, ShowCreate, ShowOut
from dossier_client.pagination import Page
from dossier_client.plugins.base import (
    ErrorContext,
    Plugin,
    PluginChain,
    PluginSlot,
    RequestContext,
    ResponseContext,
)
from dossier_client.plugins.builtin import ReadOnlyGuardPlugin, RedactionPlugin
from dossier_client.registry import (
    Operation,
    OperationRegistry,
    PaginationKind,
    ResponseKind,
    Scope,
)
from dossier_client.retry import RetryPolicy
from dossier_client.testing import AsyncFakeTransport, FakeTransport, make_problem, make_response
from dossier_client.transport import Timeout

BASE = "https://dossier.example.com/api/v1"


def op(**overrides: Any) -> Operation:
    values: dict[str, Any] = {
        "id": "mic_get",
        "method": "GET",
        "path": "/mic",
        "resource": "mic",
        "required_scope": Scope.READ,
        "request_model": None,
        "response_model": MicOut,
    }
    values.update(overrides)
    return Operation(**values)


def make_executor(
    responses: list[Any],
    *,
    operations: tuple[Operation, ...] | None = None,
    plugins: tuple[Plugin, ...] = (),
    retry: RetryPolicy | None = None,
    sleeps: list[float] | None = None,
) -> tuple[SyncExecutor, FakeTransport]:
    transport = FakeTransport(responses)
    recorded = sleeps if sleeps is not None else []
    executor = SyncExecutor(
        transport,
        registry=OperationRegistry(operations or (op(),)),
        base_url=BASE,
        chain=PluginChain.build(plugins),
        retry=retry,
        sleep=recorded.append,
        clock=lambda: 0.0,
    )
    return executor, transport


# -- success shapes ---------------------------------------------------------


def test_model_response_is_validated_and_returned() -> None:
    executor, transport = make_executor([make_response(200, {"track_title": "Mic 1"})])
    result = executor.execute("mic_get")
    assert isinstance(result.data, MicOut)
    assert result.data.track_title == "Mic 1"
    assert result.operation_id == "mic_get"
    assert result.status == 200
    assert result.attempts == 1
    request = transport.requests[0]
    assert request.method == "GET"
    assert request.url == f"{BASE}/mic"
    assert request.headers["Accept"] == "application/json"
    assert request.content is None


def test_no_content_response_returns_none() -> None:
    executor, _ = make_executor(
        [make_response(204)],
        operations=(
            op(
                id="episodes_delete",
                method="DELETE",
                path="/episodes/{episode_id}",
                required_scope=Scope.WRITE,
                response_model=None,
                response_kind=ResponseKind.NO_CONTENT,
                path_params=("episode_id",),
            ),
        ),
    )
    result = executor.execute("episodes_delete", path_params={"episode_id": "abc"})
    assert result.data is None
    assert result.status == 204


def test_page_response_is_a_typed_page() -> None:
    payload = {
        "items": [
            {
                "id": "0190f2c0-0000-7000-8000-000000000001",
                "name": "Show",
                "language": "en",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
            }
        ],
        "total": 1,
        "limit": 50,
        "offset": 0,
    }
    executor, _ = make_executor(
        [make_response(200, payload)],
        operations=(
            op(
                id="shows_list",
                path="/shows",
                response_model=PageShowOut,
                response_kind=ResponseKind.PAGE,
                pagination=PaginationKind.PAGE,
                query_params=("limit", "offset"),
            ),
        ),
    )
    result = executor.execute("shows_list", query={"limit": 50, "offset": 0})
    assert isinstance(result.data, PageShowOut)
    page = Page.from_result(result)
    assert len(page.items) == 1
    assert page.total == 1
    assert page.has_more is False


def test_array_response_is_a_tuple_of_models() -> None:
    executor, _ = make_executor(
        [make_response(200, [{"track_title": "a"}, {"track_title": "b"}])],
        operations=(
            op(
                id="mic_list",
                path="/mic",
                response_model=MicOut,
                response_kind=ResponseKind.ARRAY,
            ),
        ),
    )
    result = executor.execute("mic_list")
    assert isinstance(result.data, tuple)
    assert [item.track_title for item in result.data] == ["a", "b"]


# -- problem envelopes ------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, ValidationFailedError),
        (401, AuthenticationError),
        (403, PermissionDeniedError),
        (404, NotFoundError),
        (409, ConflictError),
        (413, PayloadTooLargeError),
        (415, UnsupportedMediaTypeError),
        (416, RangeNotSatisfiableError),
        (422, ValidationFailedError),
        (428, PreconditionRequiredError),
        (429, RateLimitedError),
        (500, ServerError),
        (502, ServerError),
        (503, ServerError),
    ],
)
def test_problem_envelopes_map_to_the_hierarchy(
    status: int, expected: type[DossierClientError]
) -> None:
    executor, transport = make_executor(
        [
            make_problem(
                status,
                code="SomeCode",
                detail="the detail",
                request_id="req-1",
                errors=[{"field": "name", "code": "missing", "detail": "Field required"}],
            )
        ],
        retry=RetryPolicy(max_attempts=1),
    )
    with pytest.raises(expected) as excinfo:
        executor.execute("mic_get")
    error = excinfo.value
    assert error.status == status
    assert error.code == "SomeCode"
    assert error.message == "the detail"
    assert error.request_id == "req-1"
    assert error.fields == {"name": ["Field required"]}
    assert len(transport.requests) == 1


def test_429_retries_with_retry_after_and_then_succeeds() -> None:
    sleeps: list[float] = []
    executor, transport = make_executor(
        [
            make_problem(429, headers={"Retry-After": "1"}),
            make_response(200, {"track_title": "ok"}),
        ],
        retry=RetryPolicy(max_attempts=2),
        sleeps=sleeps,
    )
    result = executor.execute("mic_get")
    assert result.attempts == 2
    assert sleeps == [1.0]
    assert len(transport.requests) == 2


def test_503_retries_then_succeeds() -> None:
    sleeps: list[float] = []
    executor, transport = make_executor(
        [make_problem(503), make_response(200, {"track_title": "ok"})],
        retry=RetryPolicy(max_attempts=2),
        sleeps=sleeps,
    )
    result = executor.execute("mic_get")
    assert result.attempts == 2
    assert len(sleeps) == 1
    assert len(transport.requests) == 2


def test_500_is_not_retried() -> None:
    executor, transport = make_executor(
        [make_problem(500), make_response(200, {"track_title": "never"})]
    )
    with pytest.raises(ServerError):
        executor.execute("mic_get")
    assert len(transport.requests) == 1


def test_unsafe_methods_are_not_retried_on_transient_errors() -> None:
    executor, transport = make_executor(
        [make_problem(503), make_response(200, {"name": "x"})],
        operations=(
            op(
                id="shows_create",
                method="POST",
                path="/shows",
                required_scope=Scope.WRITE,
                request_model=ShowCreate,
                response_model=ShowOut,
            ),
        ),
        retry=RetryPolicy(max_attempts=3),
    )
    with pytest.raises(ServerError):
        executor.execute("shows_create", body=ShowCreate(name="x"))
    assert len(transport.requests) == 1


# -- transport errors -------------------------------------------------------


def test_transport_error_is_retried_for_safe_methods() -> None:
    sleeps: list[float] = []
    executor, transport = make_executor(
        [RuntimeError("boom"), make_response(200, {"track_title": "ok"})],
        retry=RetryPolicy(max_attempts=2),
        sleeps=sleeps,
    )
    result = executor.execute("mic_get")
    assert result.attempts == 2
    assert len(sleeps) == 1
    assert len(transport.requests) == 2


def test_transport_error_exhausted_raises_transport_error() -> None:
    executor, _ = make_executor([RuntimeError("boom")], retry=RetryPolicy(max_attempts=1))
    with pytest.raises(TransportError) as excinfo:
        executor.execute("mic_get")
    assert "RuntimeError: boom" in str(excinfo.value)
    assert excinfo.value.retryable is True


# -- protocol errors --------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "fragment"),
    [
        (make_response(200, None), "empty body"),
        (make_response(200, None, headers={"content-type": "application/json"}), "empty body"),
        (
            type(make_response(200, {}))(
                status_code=200, headers={}, content=b"not json", request_id=None
            ),
            "not valid JSON",
        ),
        (make_response(200, {"wrong": 1}), "did not match"),
        (make_response(200, [1, 2]), "did not match"),
        (make_response(200, ["not-an-object"]), "did not match"),
    ],
)
def test_protocol_errors_on_malformed_success_bodies(response: Any, fragment: str) -> None:
    executor, _ = make_executor([response])
    with pytest.raises(ProtocolError, match=fragment):
        executor.execute("mic_get")


def test_array_operation_rejects_a_non_array_body() -> None:
    executor, _ = make_executor(
        [make_response(200, {"track_title": "x"})],
        operations=(
            op(id="mic_list", path="/mic", response_model=MicOut, response_kind=ResponseKind.ARRAY),
        ),
    )
    with pytest.raises(ProtocolError, match="JSON array"):
        executor.execute("mic_list")


def test_204_with_a_body_is_a_protocol_error() -> None:
    executor, _ = make_executor(
        [make_response(204, {"unexpected": True})],
        operations=(
            op(
                id="episodes_delete",
                method="DELETE",
                path="/episodes/{episode_id}",
                required_scope=Scope.WRITE,
                response_model=None,
                response_kind=ResponseKind.NO_CONTENT,
                path_params=("episode_id",),
            ),
        ),
    )
    with pytest.raises(ProtocolError, match="with a body"):
        executor.execute("episodes_delete", path_params={"episode_id": "abc"})


# -- request validation -----------------------------------------------------


def test_unknown_operation_id_is_a_configuration_error() -> None:
    executor, _ = make_executor([make_response(200, {"track_title": "x"})])
    with pytest.raises(ConfigurationError, match="unknown operation"):
        executor.execute("nope")


def test_missing_and_unexpected_path_parameters() -> None:
    executor, _ = make_executor(
        [make_response(200, {"track_title": "x"})],
        operations=(op(path="/shows/{show_id}", path_params=("show_id",)),),
    )
    with pytest.raises(ConfigurationError, match="missing path parameter"):
        executor.execute("mic_get")
    with pytest.raises(ConfigurationError, match="unexpected path parameter"):
        executor.execute("mic_get", path_params={"show_id": "1", "other": "2"})


def test_path_parameters_are_percent_encoded() -> None:
    executor, transport = make_executor(
        [make_response(200, {"track_title": "x"})],
        operations=(op(path="/shows/{show_id}", path_params=("show_id",)),),
    )
    executor.execute("mic_get", path_params={"show_id": "a b/c"})
    assert transport.requests[0].url == f"{BASE}/shows/a%20b%2Fc"


def test_unknown_query_parameters_are_rejected() -> None:
    executor, _ = make_executor(
        [make_response(200, {"track_title": "x"})],
        operations=(op(query_params=("limit",)),),
    )
    with pytest.raises(ConfigurationError, match="unknown query parameter"):
        executor.execute("mic_get", query={"limit": 1, "nope": 2})


def test_query_parameters_are_encoded_and_none_is_dropped() -> None:
    executor, transport = make_executor(
        [make_response(200, {"track_title": "x"})],
        operations=(op(query_params=("limit", "offset", "flag", "tags")),),
    )
    executor.execute(
        "mic_get",
        query={"limit": 5, "offset": None, "flag": True, "tags": ["a", "b"]},
    )
    url = transport.requests[0].url
    assert "limit=5" in url
    assert "offset" not in url
    assert "flag=true" in url
    assert "tags=a&tags=b" in url


def test_body_is_validated_against_the_request_model() -> None:
    executor, transport = make_executor(
        [make_response(201, {"track_title": "created"})],
        operations=(
            op(
                id="shows_create",
                method="POST",
                path="/shows",
                required_scope=Scope.WRITE,
                request_model=ShowCreate,
                response_model=MicOut,
            ),
        ),
    )
    executor.execute("shows_create", body={"name": "Show"})
    request = transport.requests[0]
    assert request.headers["Content-Type"] == "application/json"
    assert json.loads(request.content or b"{}") == {"name": "Show"}


def test_body_rejects_the_wrong_type_missing_and_unexpected_bodies() -> None:
    executor, _ = make_executor(
        [make_response(201, {"track_title": "created"}), make_response(201, {"track_title": "x"})],
        operations=(
            op(
                id="shows_create",
                method="POST",
                path="/shows",
                required_scope=Scope.WRITE,
                request_model=ShowCreate,
                response_model=MicOut,
            ),
            op(
                id="mic_post",
                method="POST",
                path="/mic",
                required_scope=Scope.WRITE,
                response_model=MicOut,
            ),
        ),
    )
    with pytest.raises(ConfigurationError, match="requires a ShowCreate"):
        executor.execute("shows_create")
    with pytest.raises(ConfigurationError, match="body must be ShowCreate"):
        executor.execute("shows_create", body="not a model")
    with pytest.raises(ConfigurationError, match="does not match ShowCreate"):
        executor.execute("shows_create", body={"wrong": 1})
    with pytest.raises(ConfigurationError, match="takes no request body"):
        executor.execute("mic_post", body={"x": 1})


def test_optional_request_body_may_be_omitted() -> None:
    executor, transport = make_executor(
        [make_response(202, {"track_title": "queued"})],
        operations=(
            op(
                id="exports_show_roster_bundle",
                method="POST",
                path="/shows/{show_id}/export/roster-bundle",
                required_scope=Scope.WRITE,
                request_model=ShowCreate,
                request_optional=True,
                response_model=MicOut,
                path_params=("show_id",),
            ),
        ),
    )
    # Deliberately use the model as a stand-in for an optional body model.
    executor.execute("exports_show_roster_bundle", path_params={"show_id": "1"})
    assert transport.requests[0].content is None


def test_per_operation_timeout_overrides_the_default() -> None:
    executor, transport = make_executor(
        [make_response(200, {"track_title": "x"})],
        operations=(op(timeout_seconds=7),),
    )
    executor.execute("mic_get")
    assert transport.requests[0].timeout == Timeout(read=7)


# -- plugins ----------------------------------------------------------------


class RecordingPlugin(Plugin):
    id = "recording"
    slot = PluginSlot.OBSERVABILITY

    def __init__(self) -> None:
        self.calls: list[str] = []

    def before_request(self, ctx: RequestContext) -> None:
        self.calls.append("before_request")

    def after_response(self, ctx: ResponseContext) -> None:
        self.calls.append("after_response")

    def after_success(self, ctx: ResponseContext) -> None:
        self.calls.append("after_success")

    def on_error(self, ctx: ErrorContext) -> None:
        self.calls.append("on_error")


def test_plugin_hooks_run_in_order_on_success() -> None:
    plugin = RecordingPlugin()
    executor, _ = make_executor([make_response(200, {"track_title": "x"})], plugins=(plugin,))
    executor.execute("mic_get")
    assert plugin.calls == ["before_request", "after_response", "after_success"]


def test_plugin_error_hook_runs_on_failure() -> None:
    plugin = RecordingPlugin()
    executor, _ = make_executor([make_problem(404)], plugins=(plugin,))
    with pytest.raises(NotFoundError):
        executor.execute("mic_get")
    assert plugin.calls == ["before_request", "on_error"]


def test_redaction_removes_the_token_from_the_raised_error() -> None:
    executor, _ = make_executor(
        [make_problem(500, detail="leaked dos_ABCDEFGH12345678 here")],
        plugins=(RedactionPlugin(secrets=["dos_ABCDEFGH12345678"]),),
    )
    with pytest.raises(ServerError) as excinfo:
        executor.execute("mic_get")
    assert "dos_ABCDEFGH" not in str(excinfo.value)
    assert "[REDACTED]" in str(excinfo.value)


def test_redaction_recognizes_the_dossier_token_shape_without_configuration() -> None:
    executor, _ = make_executor(
        [make_problem(500, detail="leaked dos_ABCDEFGH12345678 here")],
        plugins=(RedactionPlugin(),),
    )
    with pytest.raises(ServerError) as excinfo:
        executor.execute("mic_get")
    assert "dos_ABCDEFGH" not in str(excinfo.value)


def test_read_only_guard_blocks_unsafe_methods() -> None:
    executor, transport = make_executor(
        [make_response(201, {"name": "Show"})],
        operations=(
            op(
                id="shows_create",
                method="POST",
                path="/shows",
                required_scope=Scope.WRITE,
                request_model=ShowCreate,
                response_model=MicOut,
            ),
        ),
        plugins=(ReadOnlyGuardPlugin(True),),
    )
    with pytest.raises(PermissionDeniedError) as excinfo:
        executor.execute("shows_create", body=ShowCreate(name="x"))
    assert excinfo.value.code == "read_only_violation"
    assert transport.requests == []


# -- async parity -----------------------------------------------------------


async def test_async_executor_success_and_error() -> None:
    ok_transport = AsyncFakeTransport([make_response(200, {"track_title": "x"})])
    executor = AsyncExecutor(
        ok_transport,
        registry=OperationRegistry((op(),)),
        base_url=BASE,
        chain=PluginChain.build(()),
    )
    result = await executor.execute("mic_get")
    assert isinstance(result.data, MicOut)

    failing = AsyncExecutor(
        AsyncFakeTransport([make_problem(404, code="NotFound", detail="gone")]),
        registry=OperationRegistry((op(),)),
        base_url=BASE,
        chain=PluginChain.build(()),
    )
    with pytest.raises(NotFoundError) as excinfo:
        await failing.execute("mic_get")
    assert excinfo.value.code == "NotFound"


# -- quoin error mapping (review regression) -------------------------------


def test_sync_executor_maps_quoin_response_too_large_to_protocol_error() -> None:
    from quoin_client.errors import ResponseTooLargeError as QuoinResponseTooLargeError

    transport = FakeTransport([QuoinResponseTooLargeError("body exceeded limit")])
    executor = SyncExecutor(
        transport,
        registry=OperationRegistry((op(),)),
        base_url=BASE,
        chain=PluginChain(()),
        retry=RetryPolicy(max_attempts=3),
    )

    with pytest.raises(ProtocolError) as excinfo:
        executor.execute("mic_get")

    error = excinfo.value
    assert not isinstance(error, TransportError)
    assert error.status is None
    assert error.retryable is False
    assert "size limit" in str(error)
    assert len(transport.requests) == 1


async def test_async_executor_maps_quoin_response_too_large_to_protocol_error() -> None:
    from quoin_client.errors import ResponseTooLargeError as QuoinResponseTooLargeError

    transport = AsyncFakeTransport([QuoinResponseTooLargeError("body exceeded limit")])
    executor = AsyncExecutor(
        transport,
        registry=OperationRegistry((op(),)),
        base_url=BASE,
        chain=PluginChain(()),
        retry=RetryPolicy(max_attempts=3),
    )

    with pytest.raises(ProtocolError) as excinfo:
        await executor.execute("mic_get")

    error = excinfo.value
    assert not isinstance(error, TransportError)
    assert error.status is None
    assert error.retryable is False
    assert "size limit" in str(error)
    assert len(transport.requests) == 1


def test_sync_executor_maps_quoin_configuration_error() -> None:
    from quoin_client.errors import ConfigurationError as QuoinConfigurationError

    transport = FakeTransport([QuoinConfigurationError("bad transport config")])
    executor = SyncExecutor(
        transport,
        registry=OperationRegistry((op(),)),
        base_url=BASE,
        chain=PluginChain(()),
    )

    with pytest.raises(ConfigurationError) as excinfo:
        executor.execute("mic_get")

    error = excinfo.value
    assert not isinstance(error, TransportError)
    assert "bad transport config" in str(error)
    assert len(transport.requests) == 1


async def test_async_executor_maps_quoin_configuration_error() -> None:
    from quoin_client.errors import ConfigurationError as QuoinConfigurationError

    transport = AsyncFakeTransport([QuoinConfigurationError("bad transport config")])
    executor = AsyncExecutor(
        transport,
        registry=OperationRegistry((op(),)),
        base_url=BASE,
        chain=PluginChain(()),
    )

    with pytest.raises(ConfigurationError) as excinfo:
        await executor.execute("mic_get")

    error = excinfo.value
    assert not isinstance(error, TransportError)
    assert "bad transport config" in str(error)
    assert len(transport.requests) == 1
