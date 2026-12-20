"""Plugin protocol, contexts and the ordered chain.

Plugins are the only place that mutates a request after the executor rendered
it. Contexts expose a deliberately narrow surface: request headers, query and
body can be changed, the method and path cannot; a response or error is
read-only apart from attaching redacted details and issues.

Ordering: protected plugins sort first, then by slot and id. During the
request phase SECURITY-slot plugins run last so the URL guard sees the final
URL after every other mutation. Response and error hooks run in reverse order.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Iterable, Mapping
from enum import IntEnum
from typing import Any, ClassVar
from urllib.parse import urlencode

from pydantic import BaseModel

from ..errors import ConfigurationError, DossierClientError, PluginError

__all__ = [
    "BodyMutator",
    "BodyValue",
    "ErrorContext",
    "HeadersMutator",
    "Plugin",
    "PluginChain",
    "PluginIssue",
    "PluginSlot",
    "QueryMutator",
    "QueryValue",
    "RequestContext",
    "ResponseContext",
]

BodyValue = BaseModel | Mapping[str, Any] | None
QueryValue = str | int | float | bool | None | list[str] | tuple[str, ...]


class PluginSlot(IntEnum):
    """Ordered hook slots; SECURITY runs last in the request phase."""

    SECURITY = 0
    AUTH = 1
    POLICY = 2
    OBSERVABILITY = 3


class PluginIssue:
    """A non-fatal plugin failure recorded on a best-effort plugin."""

    __slots__ = ("message", "plugin_id")

    def __init__(self, plugin_id: str, message: str) -> None:
        self.plugin_id = plugin_id
        self.message = message

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, PluginIssue)
            and other.plugin_id == self.plugin_id
            and other.message == self.message
        )

    def __repr__(self) -> str:
        return f"PluginIssue({self.plugin_id!r}, {self.message!r})"


class OperationView:
    """The read-only metadata a plugin may see about the operation."""

    __slots__ = ("_operation",)

    def __init__(self, operation: Any) -> None:
        self._operation = operation

    @property
    def id(self) -> str:
        return self._operation.id

    @property
    def method(self) -> str:
        return self._operation.method

    @property
    def path(self) -> str:
        return self._operation.path

    @property
    def resource(self) -> str:
        return self._operation.resource

    @property
    def required_scope(self) -> str:
        return self._operation.required_scope.value

    @property
    def mcp_exposed(self) -> bool:
        return bool(self._operation.mcp_exposed)

    @property
    def destructive(self) -> bool:
        return bool(self._operation.destructive)

    def __repr__(self) -> str:
        return f"OperationView(id={self.id!r}, method={self.method!r}, path={self.path!r})"


class HeadersMutator:
    """Case-insensitive header view over a mutable mapping."""

    __slots__ = ("_headers",)

    def __init__(self, headers: Mapping[str, str] | None = None) -> None:
        self._headers: dict[str, str] = {}
        for key, value in (headers or {}).items():
            self.set(key, value)

    def set(self, name: str, value: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("header name must be a non-empty string")
        if not isinstance(value, str):
            raise ValueError("header value must be a string")
        for key in [key for key in self._headers if key.lower() == name.lower()]:
            del self._headers[key]
        self._headers[name] = value

    def get(self, name: str) -> str | None:
        wanted = name.lower()
        for key, value in self._headers.items():
            if key.lower() == wanted:
                return value
        return None

    def remove(self, name: str) -> None:
        for key in [key for key in self._headers if key.lower() == name.lower()]:
            del self._headers[key]

    def as_dict(self) -> dict[str, str]:
        return dict(self._headers)


class QueryMutator:
    """Mutable query parameters with a deterministic encoding."""

    __slots__ = ("_params",)

    def __init__(self, query: Mapping[str, QueryValue] | None = None) -> None:
        self._params: dict[str, QueryValue] = dict(query or {})

    def set(self, name: str, value: QueryValue) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("query parameter name must be a non-empty string")
        self._params[name] = value

    def get(self, name: str) -> QueryValue:
        return self._params.get(name)

    def remove(self, name: str) -> None:
        self._params.pop(name, None)

    def items(self) -> tuple[tuple[str, QueryValue], ...]:
        return tuple(self._params.items())

    def encoded(self) -> str:
        pairs: list[tuple[str, Any]] = []
        for name, value in self._params.items():
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                pairs.extend((name, _query_value(item)) for item in value)
            else:
                pairs.append((name, _query_value(value)))
        return urlencode(pairs, doseq=True) if pairs else ""


class BodyMutator:
    """Controlled mutator for the request body."""

    __slots__ = ("_value",)

    def __init__(self, value: BodyValue = None) -> None:
        self._value = value

    def replace(self, value: BodyValue) -> None:
        self._value = value

    def get(self) -> BodyValue:
        return self._value


def _query_value(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return [_query_value(item) for item in value]
    return value


class RequestContext:
    """What a plugin may see and mutate before the request is sent.

    ``operation``, ``method`` and ``path`` are read-only; the only mutators are
    ``headers.set``, ``query.set`` and ``body.replace``.
    """

    __slots__ = (
        "_base_url",
        "_body",
        "_headers",
        "_issues",
        "_operation",
        "_path",
        "_query",
        "_request_id",
    )

    def __init__(
        self,
        *,
        operation: OperationView,
        base_url: str,
        path: str,
        headers: Mapping[str, str] | None = None,
        query: Mapping[str, QueryValue] | None = None,
        body: BodyValue = None,
        request_id: str | None = None,
        issues: list[PluginIssue] | None = None,
    ) -> None:
        self._operation = operation
        self._base_url = base_url
        self._path = path
        self._headers = HeadersMutator(headers)
        self._query = QueryMutator(query)
        self._body = BodyMutator(body)
        self._request_id = request_id
        self._issues: list[PluginIssue] = issues if issues is not None else []

    @property
    def operation(self) -> OperationView:
        return self._operation

    @property
    def method(self) -> str:
        return self._operation.method

    @property
    def path(self) -> str:
        return self._path

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def url(self) -> str:
        """The URL as it currently stands, including the mutated query string."""
        query = self._query.encoded()
        return f"{self._base_url}{self._path}" + (f"?{query}" if query else "")

    @property
    def headers(self) -> HeadersMutator:
        return self._headers

    @property
    def query(self) -> QueryMutator:
        return self._query

    @property
    def body(self) -> BodyMutator:
        return self._body

    @property
    def request_id(self) -> str | None:
        return self._request_id

    @property
    def plugin_issues(self) -> tuple[PluginIssue, ...]:
        return tuple(self._issues)

    def _record_issue(self, issue: PluginIssue) -> None:
        self._issues.append(issue)


class ResponseContext:
    """Read-only view of a successful response for ``after_response`` hooks."""

    __slots__ = (
        "_attempts",
        "_data",
        "_duration_ms",
        "_headers",
        "_issues",
        "_operation",
        "_request_id",
        "_status",
    )

    def __init__(
        self,
        *,
        operation: OperationView,
        status: int,
        headers: Mapping[str, str],
        request_id: str | None,
        attempts: int,
        duration_ms: float,
        data: BaseModel | Mapping[str, Any] | tuple[BaseModel, ...] | None,
        issues: list[PluginIssue],
    ) -> None:
        self._operation = operation
        self._status = status
        self._headers = dict(headers)
        self._request_id = request_id
        self._attempts = attempts
        self._duration_ms = duration_ms
        self._data = data
        self._issues = issues

    @property
    def operation(self) -> OperationView:
        return self._operation

    @property
    def status(self) -> int:
        return self._status

    @property
    def headers(self) -> Mapping[str, str]:
        return dict(self._headers)

    @property
    def request_id(self) -> str | None:
        return self._request_id

    @property
    def attempts(self) -> int:
        return self._attempts

    @property
    def duration_ms(self) -> float:
        return self._duration_ms

    @property
    def data(self) -> BaseModel | Mapping[str, Any] | tuple[BaseModel, ...] | None:
        return self._data

    @property
    def plugin_issues(self) -> tuple[PluginIssue, ...]:
        return tuple(self._issues)

    def _record_issue(self, issue: PluginIssue) -> None:
        self._issues.append(issue)


class ErrorContext:
    """The original typed error plus a place to attach redacted details.

    There is deliberately no way to clear the error or turn it into a success.
    """

    __slots__ = (
        "_attempts",
        "_details",
        "_duration_ms",
        "_error",
        "_issues",
        "_operation",
        "_redacted_message",
        "_request_id",
    )

    def __init__(
        self,
        *,
        operation: OperationView,
        error: Exception,
        request_id: str | None,
        attempts: int,
        duration_ms: float,
        issues: list[PluginIssue],
    ) -> None:
        self._operation = operation
        self._error = error
        self._request_id = request_id
        self._attempts = attempts
        self._duration_ms = duration_ms
        self._issues = issues
        self._details: dict[str, str] = {}
        self._redacted_message: str | None = None

    @property
    def operation(self) -> OperationView:
        return self._operation

    @property
    def error(self) -> Exception:
        return self._error

    @property
    def request_id(self) -> str | None:
        return self._request_id

    @property
    def attempts(self) -> int:
        return self._attempts

    @property
    def duration_ms(self) -> float:
        return self._duration_ms

    @property
    def details(self) -> Mapping[str, str]:
        return dict(self._details)

    def add_detail(self, name: str, value: str) -> None:
        """Attach one detail; callers are responsible for redacting it first."""
        if not isinstance(name, str) or not name:
            raise ValueError("detail name must be a non-empty string")
        self._details[name] = str(value)

    @property
    def redacted_message(self) -> str | None:
        """A secret-free copy of the error message, applied by the executor."""
        return self._redacted_message

    def set_redacted_message(self, message: str) -> None:
        """Record a redacted copy of the error message.

        The executor applies it to the raised error after every ``on_error``
        hook ran. There is deliberately no way to clear the error itself.
        """
        if not isinstance(message, str) or not message:
            raise ValueError("the redacted message must be a non-empty string")
        self._redacted_message = message

    @property
    def plugin_issues(self) -> tuple[PluginIssue, ...]:
        return tuple(self._issues)

    def _record_issue(self, issue: PluginIssue) -> None:
        self._issues.append(issue)


class Plugin(ABC):  # noqa: B024 - every hook is optional by design
    """Base class for request/response plugins."""

    id: ClassVar[str] = ""
    slot: ClassVar[PluginSlot] = PluginSlot.OBSERVABILITY
    protected: ClassVar[bool] = False
    best_effort: ClassVar[bool] = False

    def before_request(self, ctx: RequestContext) -> None:  # noqa: B027
        """Mutate the outgoing request; raising aborts before it is sent."""

    def after_response(self, ctx: ResponseContext) -> None:  # noqa: B027
        """Observe a successful response."""

    def after_success(self, ctx: ResponseContext) -> None:  # noqa: B027
        """Observe an operation that succeeded; runs after every response hook."""

    def on_error(self, ctx: ErrorContext) -> None:  # noqa: B027
        """Observe a failed call; raising never replaces the original error."""


class PluginChain:
    """An immutable, ordered set of plugins."""

    __slots__ = ("_plugins",)

    def __init__(self, plugins: Iterable[Plugin]) -> None:
        self._plugins: tuple[Plugin, ...] = tuple(plugins)

    @classmethod
    def build(
        cls, plugins: Iterable[Plugin], *, required: frozenset[str] = frozenset()
    ) -> PluginChain:
        """Sort ``plugins`` and enforce the chain invariants.

        Raises :class:`ConfigurationError` for duplicate ids, a missing
        ``required`` plugin, a protected plugin marked best-effort, or a
        consumer plugin trying to enter the reserved SECURITY/AUTH slots.
        """
        candidates = tuple(plugins)
        seen: set[str] = set()
        for plugin in candidates:
            if not plugin.id:
                raise ConfigurationError("every plugin needs a non-empty id")
            if plugin.id in seen:
                raise ConfigurationError(f"duplicate plugin id {plugin.id!r}")
            seen.add(plugin.id)
            if plugin.protected and plugin.best_effort:
                raise ConfigurationError(f"protected plugin {plugin.id!r} cannot be best-effort")
            if not plugin.protected and plugin.slot in (PluginSlot.SECURITY, PluginSlot.AUTH):
                raise ConfigurationError(
                    f"plugin {plugin.id!r} cannot use the reserved {plugin.slot.name} slot"
                )
        missing = sorted(required - seen)
        if missing:
            raise ConfigurationError(f"required plugin(s) missing: {', '.join(missing)}")
        ordered = sorted(
            candidates, key=lambda plugin: (not plugin.protected, int(plugin.slot), plugin.id)
        )
        return cls(ordered)

    @property
    def plugins(self) -> tuple[Plugin, ...]:
        return self._plugins

    def plugin_ids(self) -> tuple[str, ...]:
        return tuple(plugin.id for plugin in self._plugins)

    def before_request(self, ctx: RequestContext) -> None:
        """Run request hooks; SECURITY plugins run last on the final URL."""
        for plugin in self._request_order():
            self._invoke(plugin, "before_request", ctx)

    def after_response(self, ctx: ResponseContext) -> None:
        """Run response hooks in reverse order."""
        for plugin in reversed(self._plugins):
            self._invoke(plugin, "after_response", ctx)

    def after_success(self, ctx: ResponseContext) -> None:
        """Run final success hooks in reverse order, after response hooks pass."""
        for plugin in reversed(self._plugins):
            self._invoke(plugin, "after_success", ctx)

    def on_error(self, ctx: ErrorContext) -> None:
        """Run error hooks in reverse order; never raises or replaces the error.

        A plugin that raises from `on_error` (including a typed
        `DossierClientError` such as the read-only guard's
        `PermissionDeniedError`) only gets a note attached to the original
        error: `ErrorContext` deliberately has no way to clear or replace it.
        """
        for plugin in reversed(self._plugins):
            try:
                self._invoke(plugin, "on_error", ctx)
            except DossierClientError as exc:
                # Keep the message out of the note: it is not redacted here.
                ctx.error.add_note(
                    f"plugin {getattr(exc, 'plugin_id', None) or plugin.id!r}"
                    f" failed during on_error ({type(exc).__name__})"
                )
            except Exception as exc:  # noqa: BLE001 - on_error never raises
                ctx.error.add_note(
                    f"plugin {plugin.id!r} failed during on_error ({type(exc).__name__})"
                )

    def _request_order(self) -> tuple[Plugin, ...]:
        # The URL guard is the last line of defence: SECURITY-slot plugins are
        # deferred to the end of the request phase so they see the final URL
        # after every other mutation.
        deferred = tuple(p for p in self._plugins if p.slot is PluginSlot.SECURITY)
        rest = tuple(p for p in self._plugins if p.slot is not PluginSlot.SECURITY)
        return (*rest, *deferred)

    @staticmethod
    def _invoke(
        plugin: Plugin,
        hook: str,
        ctx: RequestContext | ResponseContext | ErrorContext,
    ) -> None:
        try:
            getattr(plugin, hook)(ctx)
        except Exception as exc:
            if plugin.best_effort:
                ctx._record_issue(PluginIssue(plugin.id, f"{type(exc).__name__}: {exc}"))
                return
            if isinstance(exc, DossierClientError):
                # A plugin deliberately raised a typed client error (for
                # example the read-only guard's PermissionDeniedError): keep it.
                raise
            raise PluginError(
                f"plugin {plugin.id!r} failed in {hook}: {exc}", plugin_id=plugin.id
            ) from exc
