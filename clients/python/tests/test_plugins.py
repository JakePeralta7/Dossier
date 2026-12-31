"""Built-in plugins and the ordered, fail-closed plugin chain."""

from __future__ import annotations

import pytest
from fakes import make_operation
from pydantic import SecretStr

from dossier_client.errors import (
    ConfigurationError,
    NotFoundError,
    PermissionDeniedError,
    PluginError,
)
from dossier_client.plugins.base import (
    ErrorContext,
    OperationView,
    Plugin,
    PluginChain,
    PluginSlot,
    RequestContext,
    ResponseContext,
)
from dossier_client.plugins.builtin import (
    AuthPlugin,
    CorrelationPlugin,
    ReadOnlyGuardPlugin,
    RedactionPlugin,
    UrlGuardPlugin,
)

BASE = "https://dossier.example.com/api/v1"


def context(
    *,
    method: str = "GET",
    path: str = "/shows",
    headers: dict[str, str] | None = None,
    query: dict[str, object] | None = None,
) -> RequestContext:
    return RequestContext(
        operation=OperationView(make_operation(method=method)),
        base_url=BASE,
        path=path,
        headers=headers,
        query=query,  # type: ignore[arg-type]
    )


# -- auth -------------------------------------------------------------------


def test_auth_plugin_injects_the_bearer_header() -> None:
    ctx = context()
    AuthPlugin(SecretStr("dos_fake_token")).before_request(ctx)
    assert ctx.headers.get("Authorization") == "Bearer dos_fake_token"


def test_auth_plugin_without_a_token_adds_nothing() -> None:
    ctx = context()
    AuthPlugin().before_request(ctx)
    assert ctx.headers.get("Authorization") is None


def test_auth_plugin_requires_a_secret_str() -> None:
    with pytest.raises(ConfigurationError):
        AuthPlugin("plain")  # type: ignore[arg-type]


def test_auth_plugin_repr_never_contains_the_token() -> None:
    plugin = AuthPlugin(SecretStr("dos_super_secret_value"))
    assert "dos_super_secret_value" not in repr(plugin)
    assert plugin.token_configured is True


# -- correlation ------------------------------------------------------------


def test_correlation_plugin_sets_a_request_id_once() -> None:
    ctx = context()
    CorrelationPlugin(generator=lambda: "generated").before_request(ctx)
    assert ctx.headers.get("X-Request-ID") == "generated"

    existing = context(headers={"X-Request-ID": "caller-supplied"})
    CorrelationPlugin(generator=lambda: "generated").before_request(existing)
    assert existing.headers.get("X-Request-ID") == "caller-supplied"


def test_correlation_plugin_prefers_the_context_request_id() -> None:
    ctx = RequestContext(
        operation=OperationView(make_operation()),
        base_url=BASE,
        path="/shows",
        request_id="explicit",
    )
    CorrelationPlugin(generator=lambda: "generated").before_request(ctx)
    assert ctx.headers.get("X-Request-ID") == "explicit"


# -- redaction --------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "secret_fragment"),
    [
        ("token dos_ABCDEFGH12345678", "dos_ABCDEFGH12345678"),
        ("Authorization: Bearer abc.def.ghi", "abc.def.ghi"),
        ("api_key=super-secret", "super-secret"),
        ("Cookie: dossier_session=deadbeef", "deadbeef"),
        ("refresh_token=abcd1234", "abcd1234"),
        ("ghp_0123456789abcdefghij", "ghp_0123456789abcdefghij"),
        ("see https://user:hunter2@example.com/x", "hunter2"),
    ],
)
def test_redaction_removes_token_shapes(text: str, secret_fragment: str) -> None:
    redacted = RedactionPlugin().redact(text)
    assert secret_fragment not in redacted
    assert "[REDACTED]" in redacted


def test_redaction_removes_configured_secrets_longest_first() -> None:
    plugin = RedactionPlugin(secrets=[SecretStr("abcdef"), "abc"])
    assert plugin.redact("xxabcdefyy") == "xx[REDACTED]yy"


def test_redaction_removes_bearer_key_shapes() -> None:
    plugin = RedactionPlugin()
    assert plugin.redact("bearer=abc123secret") == "bearer=[REDACTED]"
    assert plugin.redact("BEARER: abc123secret") == "BEARER=[REDACTED]"
    assert "abc123secret" not in plugin.redact("note bearer: abc123secret")


def test_redaction_never_clears_the_error_and_sets_a_safe_message() -> None:
    ctx = ErrorContext(
        operation=OperationView(make_operation()),
        error=NotFoundError("missing dos_ABCDEFGH12345678"),
        request_id=None,
        attempts=1,
        duration_ms=1.0,
        issues=[],
    )
    RedactionPlugin().on_error(ctx)
    assert ctx.redacted_message is not None
    assert "dos_ABCDEFGH" not in ctx.redacted_message
    assert ctx.details["error_message"] == ctx.redacted_message
    assert isinstance(ctx.error, NotFoundError)


# -- url guard --------------------------------------------------------------


def test_url_guard_pins_the_origin() -> None:
    guard = UrlGuardPlugin(BASE, resolver=lambda host: ("93.184.216.34",))
    guard.validate_url("https://dossier.example.com/api/v1/shows")
    with pytest.raises(ConfigurationError, match="leaves the configured origin"):
        guard.validate_url("https://evil.example.com/api/v1/shows")
    with pytest.raises(ConfigurationError, match="userinfo"):
        guard.validate_url("https://user:pass@dossier.example.com/api/v1/shows")


def test_url_guard_blocks_private_networks_by_default() -> None:
    with pytest.raises(ConfigurationError, match="non-public address"):
        UrlGuardPlugin(BASE, resolver=lambda host: ("10.0.0.5",))
    guard = UrlGuardPlugin(BASE, resolver=lambda host: ("10.0.0.5",), allow_private_network=True)
    guard.validate_url("https://dossier.example.com/api/v1/shows")


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "169.254.169.254", "192.168.1.10", "0.0.0.0", "::1", "fd00::1"],
)
def test_url_guard_blocks_literal_non_public_addresses(address: str) -> None:
    url = f"https://[{address}]" if ":" in address else f"https://{address}"
    with pytest.raises(ConfigurationError):
        UrlGuardPlugin(url, resolver=lambda host: ())


@pytest.mark.parametrize("host", ["localhost", "metadata.google.internal", "app.localhost"])
def test_url_guard_blocks_local_hostnames(host: str) -> None:
    with pytest.raises(ConfigurationError, match="local hostname"):
        UrlGuardPlugin(f"https://{host}", resolver=lambda name: ("93.184.216.34",))


@pytest.mark.parametrize("host", ["2130706433", "0x7f.1", "0177.0.0.1"])
def test_url_guard_blocks_non_canonical_numeric_hosts(host: str) -> None:
    with pytest.raises(ConfigurationError, match="non-canonical"):
        UrlGuardPlugin(f"https://{host}", resolver=lambda name: ("93.184.216.34",))


def test_url_guard_fails_closed_when_resolution_fails_or_is_empty() -> None:
    with pytest.raises(ConfigurationError, match="could not resolve"):
        UrlGuardPlugin(BASE, resolver=lambda host: ())
    with pytest.raises(ConfigurationError, match="could not resolve"):
        UrlGuardPlugin(BASE, resolver=lambda host: (_ for _ in ()).throw(OSError("dns down")))


def test_url_guard_repr_names_only_the_origin() -> None:
    guard = UrlGuardPlugin(BASE, resolver=lambda host: ("93.184.216.34",))
    assert "dossier.example.com" in repr(guard)
    assert "token" not in repr(guard).lower()


# -- read-only guard --------------------------------------------------------


def test_read_only_guard_blocks_unsafe_methods() -> None:
    guard = ReadOnlyGuardPlugin(True)
    guard.before_request(context(method="GET"))
    with pytest.raises(PermissionDeniedError) as excinfo:
        guard.before_request(context(method="POST"))
    assert excinfo.value.code == "read_only_violation"


def test_read_only_guard_disabled_allows_writes() -> None:
    ReadOnlyGuardPlugin(False).before_request(context(method="POST"))


# -- chain ------------------------------------------------------------------


class _OrderPlugin(Plugin):
    def __init__(
        self, plugin_id: str, slot: PluginSlot, calls: list[str], *, protected: bool = False
    ) -> None:
        self.id = plugin_id
        self.slot = slot
        self.protected = protected
        self._calls = calls

    def before_request(self, ctx: RequestContext) -> None:
        self._calls.append(f"request:{self.id}")

    def after_response(self, ctx: ResponseContext) -> None:
        self._calls.append(f"response:{self.id}")

    def on_error(self, ctx: ErrorContext) -> None:
        self._calls.append(f"error:{self.id}")


def test_chain_defers_security_to_the_end_of_the_request_phase() -> None:
    calls: list[str] = []
    chain = PluginChain.build(
        (
            _OrderPlugin("obs", PluginSlot.OBSERVABILITY, calls),
            _OrderPlugin("guard", PluginSlot.SECURITY, calls, protected=True),
            _OrderPlugin("policy", PluginSlot.POLICY, calls),
        )
    )
    ctx = context()
    chain.before_request(ctx)
    assert calls == ["request:policy", "request:obs", "request:guard"]


def test_chain_runs_response_hooks_in_reverse() -> None:
    calls: list[str] = []
    chain = PluginChain.build(
        (
            _OrderPlugin("a", PluginSlot.OBSERVABILITY, calls),
            _OrderPlugin("b", PluginSlot.OBSERVABILITY, calls),
        )
    )
    response = ResponseContext(
        operation=OperationView(make_operation()),
        status=200,
        headers={},
        request_id=None,
        attempts=1,
        duration_ms=0.0,
        data=None,
        issues=[],
    )
    chain.after_response(response)
    assert calls == ["response:b", "response:a"]


def test_chain_rejects_duplicate_ids_and_missing_required_plugins() -> None:
    plugin = _OrderPlugin("a", PluginSlot.OBSERVABILITY, [])
    with pytest.raises(ConfigurationError, match="duplicate plugin id"):
        PluginChain.build((plugin, plugin))
    with pytest.raises(ConfigurationError, match="required plugin"):
        PluginChain.build((plugin,), required=frozenset({"auth"}))


def test_chain_rejects_reserved_slots_for_consumer_plugins() -> None:
    with pytest.raises(ConfigurationError, match="reserved AUTH slot"):
        PluginChain.build((_OrderPlugin("auth", PluginSlot.AUTH, []),))


def test_chain_rejects_best_effort_protected_plugins() -> None:
    class Protected(Plugin):
        id = "protected"
        protected = True
        best_effort = True

    with pytest.raises(ConfigurationError, match="cannot be best-effort"):
        PluginChain.build((Protected(),))


def test_best_effort_plugin_failure_is_recorded() -> None:
    class Broken(Plugin):
        id = "broken"
        best_effort = True

        def before_request(self, ctx: RequestContext) -> None:
            raise RuntimeError("nope")

    chain = PluginChain.build((Broken(),))
    ctx = context()
    chain.before_request(ctx)
    assert [issue.plugin_id for issue in ctx.plugin_issues] == ["broken"]


def test_non_best_effort_plugin_failure_is_a_plugin_error() -> None:
    class Broken(Plugin):
        id = "broken"

        def before_request(self, ctx: RequestContext) -> None:
            raise RuntimeError("nope")

    chain = PluginChain.build((Broken(),))
    with pytest.raises(PluginError, match="failed in before_request"):
        chain.before_request(context())


def test_typed_plugin_errors_propagate_unchanged() -> None:
    class Guarded(Plugin):
        id = "guarded"

        def before_request(self, ctx: RequestContext) -> None:
            raise PermissionDeniedError("blocked", code="read_only_violation")

    with pytest.raises(PermissionDeniedError) as excinfo:
        PluginChain.build((Guarded(),)).before_request(context())
    assert excinfo.value.code == "read_only_violation"


@pytest.mark.parametrize(
    "replacement",
    [PermissionDeniedError("replacement", code="read_only_violation"), RuntimeError("replacement")],
)
def test_on_error_never_replaces_the_original_error(replacement: Exception) -> None:
    class FailingOnError(Plugin):
        id = "failing_on_error"

        def on_error(self, ctx: ErrorContext) -> None:
            raise replacement

    original = NotFoundError("original failure")
    ctx = ErrorContext(
        operation=OperationView(make_operation()),
        error=original,
        request_id=None,
        attempts=1,
        duration_ms=1.0,
        issues=[],
    )
    PluginChain.build((FailingOnError(),)).on_error(ctx)
    assert ctx.error is original
    assert any("failed during on_error" in note for note in getattr(original, "__notes__", []))
