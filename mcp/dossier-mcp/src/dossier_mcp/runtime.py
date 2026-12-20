"""Shared runtime state for dossier-mcp.

This module is the leaf dependency for tool helpers: it owns the single MCP
server instance, the injected Dossier client, the per-call correlation ID, the
tool annotations, the read-only gate, the coded error mapping and redaction.
Keeping it separate from server.py avoids the import cycle between the
entrypoint and the helper modules.
"""

from __future__ import annotations

import inspect
import logging
import re
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, Any

from dossier_client.errors import (
    ConfigurationError,
    DossierClientError,
    PermissionDeniedError,
    TransportError,
)
from dossier_client.registry import SAFE_METHODS
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from dossier_mcp import operations
from dossier_mcp._version import __version__

if TYPE_CHECKING:
    from dossier_client import Operation

    from dossier_mcp.client import DossierMcpClient

_NAME = "dossier-mcp"
DEFAULT_MAX_ROWS = 100

logger = logging.getLogger(__name__)

mcp = MCPServer(
    _NAME,
    title="Dossier",
    description=(
        "Dossier REST access over MCP: shows, seasons, episodes, people, "
        "identity, jobs, tracks, turns, transcript, stats, resources, exports "
        "and training."
    ),
    instructions=(
        "Dossier MCP. Use the list_/get_ tools to discover shows, seasons, "
        "episodes and people before acting; every tool name is the public API "
        "operation id. Paginated list tools return items, total, "
        "returned_count, has_more, next_offset and query_id. Write tools are "
        "only registered when DOSSIER_READ_ONLY=false and a token is "
        "configured; destructive tools additionally require confirm=true. "
        "Never invent UUIDs or cluster keys: query them first. Binary media, "
        "captions, file downloads, editor capability sessions, settings, "
        "setup and auth routes are deliberately not exposed."
    ),
    version=__version__,
)

READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=True,
)
WRITE_SAFE = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=True,
)
WRITE_DESTRUCTIVE = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=True,
)

correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)

#: Set by server.main from settings; also consulted by the client facade and the
#: ReadOnlyGuard plugin so a write cannot slip through while read-only.
READ_ONLY_MODE = True
MAX_ROWS = DEFAULT_MAX_ROWS

_client: DossierMcpClient | None = None
_secrets: tuple[str, ...] = ()
_registered_tools: set[str] = set()

#: HTTP status -> coded tool error. Dossier's RFC 9457 envelope keeps its own
#: code in the message; this table is the stable MCP-level classification.
STATUS_CODES: dict[int, str] = {
    400: "INVALID_INPUT",
    401: "AUTH_FAILED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    416: "RANGE_NOT_SATISFIABLE",
    422: "INVALID_INPUT",
    428: "PRECONDITION_REQUIRED",
    429: "RATE_LIMITED",
    500: "SERVER_ERROR",
    502: "UPSTREAM_ERROR",
    503: "UPSTREAM_ERROR",
    504: "UPSTREAM_ERROR",
}

_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_DOS_TOKEN = re.compile(r"\bdos_[A-Za-z0-9_-]+")
_SENSITIVE_VALUE = re.compile(
    r"(?i)\b(password|passwd|pwd|token|secret|credential|api_key|access_token)"
    r"\s*[:=]\s*[^\s,;&]+"
)
_URL_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^/\s:@]+):([^@\s/]+)@")
_SENSITIVE_KEY = re.compile(
    r"(?:^|_)(token|secret|password|passwd|pwd|credential|authorization|api_key)(?:$|_)",
    re.IGNORECASE,
)
_MAX_ARG_TEXT = 200


class DossierMcpError(ToolError):
    """An anticipated tool failure with a machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def status_code_for(status: int) -> str:
    """Classify one HTTP status into the stable MCP error code."""
    if status in STATUS_CODES:
        return STATUS_CODES[status]
    if 500 <= status < 600:
        return "SERVER_ERROR"
    return "HTTP_ERROR"


def annotation_for(operation: Operation) -> ToolAnnotations:
    """The MCP annotation implied by the registry metadata.

    Safe methods are READ_ONLY; unsafe methods are WRITE_DESTRUCTIVE exactly
    when the client registry marks them destructive, else WRITE_SAFE.
    """
    if operation.method in SAFE_METHODS:
        return READ_ONLY
    if operation.destructive:
        return WRITE_DESTRUCTIVE
    return WRITE_SAFE


def register_tool(fn: Callable[..., Any], operation_id: str) -> None:
    """Register one tool under its operation id with registry-derived metadata."""
    operation = operations.get(operation_id)
    if fn.__name__ != operation.id:
        raise ConfigurationError(
            f"tool function {fn.__name__!r} does not match operation {operation.id!r}"
        )
    if operation.id in _registered_tools:
        raise ConfigurationError(f"tool {operation.id!r} is already registered")
    _registered_tools.add(operation.id)
    mcp.tool(name=operation.id, annotations=annotation_for(operation))(fn)


def registered_tool_names() -> frozenset[str]:
    """Every tool registered so far (reads at import, writes only when enabled)."""
    return frozenset(_registered_tools)


def set_client(client: DossierMcpClient | None) -> None:
    """Inject the Dossier client. Production wiring does this in main()."""
    global _client
    _client = client


def get_client() -> DossierMcpClient:
    """Return the injected client, failing closed if none was wired."""
    if _client is None:
        raise DossierMcpError("CONFIG_ERROR", "Dossier client is not configured")
    return _client


def set_secrets(secrets: Iterable[str]) -> None:
    """Record secret values to redact verbatim from logs and tool errors."""
    global _secrets
    _secrets = tuple(secret for secret in secrets if secret)


def active_secrets() -> tuple[str, ...]:
    """The configured secret values (never logged or returned to the model)."""
    return _secrets


def set_read_only(value: bool) -> None:
    """Record whether the process is running read-only."""
    global READ_ONLY_MODE
    READ_ONLY_MODE = value


def ensure_writes_allowed() -> None:
    """Fail closed when a write reaches a read-only process."""
    if READ_ONLY_MODE:
        raise DossierMcpError(
            "READ_ONLY",
            "write operations are disabled; set DOSSIER_READ_ONLY=false to enable them",
        )


def set_max_rows(value: int) -> None:
    """Set the hard cap on rows returned by a list tool."""
    global MAX_ROWS
    MAX_ROWS = value


def get_max_rows() -> int:
    """Return the configured row cap for list tools."""
    return MAX_ROWS


def require_confirm(confirm: bool, action: str) -> None:
    """Require an explicit confirmation for a destructive operation."""
    if not confirm:
        raise DossierMcpError(
            "CONFIRMATION_REQUIRED",
            f"{action}: pass confirm=true to proceed",
        )


def new_correlation_id() -> str:
    """Generate a short ID used in logs and result envelopes."""
    return uuid.uuid4().hex[:12]


def get_correlation_id() -> str | None:
    """Return the correlation ID for the current tool call, if any."""
    return correlation_id.get()


def current_query_id() -> str:
    """Return the current correlation ID for result envelopes."""
    return get_correlation_id() or ""


class _CorrelationFilter(logging.Filter):
    """Give records from third-party libraries a correlation ID."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "correlation_id"):
            record.correlation_id = get_correlation_id() or "init"
        return True


def _redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Replace configured secret values verbatim, longest first."""
    for secret in sorted({secret for secret in secrets if secret}, key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
    return text


def safe_message(exc: BaseException, *, secrets: Iterable[str] = ()) -> str:
    """Redact credentials from a driver message before it reaches a log or the model."""
    text = str(exc).strip() or exc.__class__.__name__
    text = _redact_secrets(text, secrets)
    text = _URL_USERINFO.sub(r"\1:[REDACTED]@", text)
    text = _BEARER.sub("Bearer [REDACTED]", text)
    text = _DOS_TOKEN.sub("[REDACTED]", text)
    text = _SENSITIVE_VALUE.sub(lambda match: f"{match.group(1)}=[REDACTED]", text)
    return text[:300]


def _safe_args(
    fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Build a log-safe argument summary; secrets and payloads are hidden."""
    try:
        bound: dict[Any, Any] = inspect.signature(fn).bind_partial(*args, **kwargs).arguments
    except TypeError:
        bound = dict(enumerate(args)) | kwargs

    safe: dict[str, Any] = {}
    for key, value in bound.items():
        if key == "client":
            continue
        if _SENSITIVE_KEY.search(str(key)):
            safe[str(key)] = "[REDACTED]"
        elif isinstance(value, (bytes, bytearray)):
            safe[str(key)] = f"<{type(value).__name__} len={len(value)}>"
        elif isinstance(value, (Mapping, list, tuple, set, frozenset)):
            safe[str(key)] = f"<{type(value).__name__} len={len(value)}>"
        elif hasattr(value, "model_dump"):
            safe[str(key)] = f"<{type(value).__name__}>"
        else:
            safe[str(key)] = str(value)[:_MAX_ARG_TEXT]
    return safe


def error_from_client(exc: DossierClientError, *, secrets: Iterable[str] = ()) -> DossierMcpError:
    """Translate a typed dossier-client error into a coded DossierMcpError.

    The RFC 9457 members survive: the envelope code, detail (message),
    request_id and grouped errors view stay in the message while the HTTP
    status chooses the MCP code.
    """
    if isinstance(exc, TransportError):
        code = "UPSTREAM_ERROR"
    elif isinstance(exc, ConfigurationError):
        code = "CONFIG_ERROR"
    elif isinstance(exc, PermissionDeniedError) and exc.code == "read_only_violation":
        code = "READ_ONLY"
    elif exc.status is not None:
        code = status_code_for(exc.status)
    else:
        code = "HTTP_ERROR"

    parts: list[str] = []
    if exc.status is not None:
        parts.append(f"HTTP {exc.status}")
    if exc.code:
        parts.append(exc.code)
    message = exc.message or str(exc)
    text = ": ".join([*parts, message]) if parts else message
    if exc.request_id:
        text += f" (request_id={exc.request_id})"
    if exc.fields:
        text += f" fields={dict(exc.fields)!r}"
    return DossierMcpError(code, safe_message(RuntimeError(text), secrets=secrets))


def dossier_errors(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Map helper failures to ToolError so the model sees a coded message."""

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        cid = new_correlation_id()
        token = correlation_id.set(cid)
        logger.debug(
            "tool_call_start",
            extra={
                "correlation_id": cid,
                "tool": fn.__name__,
                "safe_args": _safe_args(fn, args, kwargs),
            },
        )
        try:
            result = fn(*args, **kwargs)
        except ToolError:
            logger.error(
                "tool_call_error",
                extra={"correlation_id": cid, "tool": fn.__name__},
            )
            raise
        except DossierClientError as exc:
            mapped = error_from_client(exc, secrets=_secrets)
            logger.error(
                "tool_call_error",
                extra={
                    "correlation_id": cid,
                    "tool": fn.__name__,
                    "error": f"{mapped.code}: {mapped.message}",
                },
            )
            raise mapped from exc
        except ValueError as exc:
            message = safe_message(exc, secrets=_secrets)
            logger.error(
                "tool_call_error",
                extra={"correlation_id": cid, "tool": fn.__name__, "error": message},
            )
            raise DossierMcpError("INVALID_INPUT", message) from exc
        except Exception as exc:  # unexpected bug: keep details server-side only
            message = safe_message(exc, secrets=_secrets)
            logger.error(
                "tool_call_crash",
                extra={
                    "correlation_id": cid,
                    "tool": fn.__name__,
                    "error": f"{type(exc).__name__}: {message}",
                },
            )
            raise DossierMcpError("INTERNAL_ERROR", f"{type(exc).__name__}: {message}") from exc
        else:
            logger.debug(
                "tool_call_end",
                extra={"correlation_id": cid, "tool": fn.__name__, "success": True},
            )
            return result
        finally:
            correlation_id.reset(token)

    return wrapper


__all__ = [
    "DEFAULT_MAX_ROWS",
    "DossierMcpError",
    "MAX_ROWS",
    "READ_ONLY",
    "READ_ONLY_MODE",
    "STATUS_CODES",
    "WRITE_DESTRUCTIVE",
    "WRITE_SAFE",
    "_CorrelationFilter",
    "active_secrets",
    "annotation_for",
    "current_query_id",
    "dossier_errors",
    "ensure_writes_allowed",
    "error_from_client",
    "get_client",
    "get_correlation_id",
    "get_max_rows",
    "logger",
    "mcp",
    "new_correlation_id",
    "register_tool",
    "registered_tool_names",
    "require_confirm",
    "safe_message",
    "set_client",
    "set_max_rows",
    "set_read_only",
    "set_secrets",
    "status_code_for",
]
