"""The MCP operation table, derived from the dossier-client registry.

There is exactly one route source: the public contract as encoded by
``dossier_client.operations.OPERATIONS``. This module filters that registry to
the operations an MCP tool may expose and re-applies the exclusion policy that
keeps settings, setup, auth lifecycle, token management, editor capability and
binary/media families unreachable. Every helper executes an operation id from
this table; no helper builds an HTTP request.

The table is deliberately strict: an operation that the client marks
``mcp_exposed=True`` but that hits an excluded family fails validation at
import time (the server refuses to start) instead of silently becoming a tool.
"""

from __future__ import annotations

from urllib.parse import unquote

from dossier_client import Operation, OperationRegistry, default_registry
from dossier_client.errors import ConfigurationError
from dossier_client.paths import is_editor_capability_path, is_token_forbidden_path
from dossier_client.registry import SAFE_METHODS, ResponseKind

__all__ = [
    "EXCLUDED_OPERATIONS",
    "MCP_OPERATIONS",
    "destructive_operations",
    "exclusion_reason",
    "get",
    "is_excluded_path",
    "mcp_registry",
    "read_operations",
    "resolve",
    "write_operations",
]

#: Response kinds the MCP can render: JSON objects, pages, bare arrays and
#: empty bodies. Anything else (a future binary kind) is not tool material.
_ALLOWED_RESPONSE_KINDS = frozenset(
    {ResponseKind.MODEL, ResponseKind.PAGE, ResponseKind.ARRAY, ResponseKind.NO_CONTENT}
)

#: Static path segments that are never tool material, as a second net behind
#: the client's token-forbidden policy: media/file/thumbnail/captions downloads,
#: editor capability sessions, settings, setup and the auth/token lifecycle.
_EXCLUDED_SEGMENTS = frozenset(
    {
        "auth",
        "bundle",
        "callback",
        "captions",
        "download",
        "edit",
        "editor",
        "file",
        "files",
        "login",
        "logout",
        "media",
        "oidc",
        "settings",
        "setup",
        "thumb",
        "thumbnail",
        "tokens",
    }
)

_MAX_DECODE_ROUNDS = 5


def _decoded_forms(path: str) -> tuple[str, ...]:
    """The path plus its repeatedly percent-decoded forms (bounded)."""
    forms = [path]
    current = path
    for _ in range(_MAX_DECODE_ROUNDS):
        try:
            following = unquote(current, errors="strict")
        except UnicodeDecodeError:
            break
        if following == current:
            break
        forms.append(following)
        current = following
    return tuple(forms)


def _has_excluded_segment(path: str) -> bool:
    for form in _decoded_forms(path):
        for segment in form.split("/"):
            if not segment or segment.startswith("{"):
                continue
            # A suffix never makes an excluded family safe: captions.srt is
            # still a captions download, settings.json still settings.
            if segment.split(".", 1)[0] in _EXCLUDED_SEGMENTS:
                return True
    return False


def _absolute(path: str) -> str:
    """The public /api/v1 form of a registry-relative operation path."""
    return "/api/v1" + path if path.startswith("/") else "/api/v1/" + path


#: The only exclusion reason an ``mcp_exposed=True`` operation may have.
_MCP_EXPOSED_REASON = "the client registry marks it mcp_exposed=False"


def exclusion_reason(operation: Operation) -> str | None:
    """Why ``operation`` must not become an MCP tool, or None when it may."""
    if not operation.mcp_exposed:
        return _MCP_EXPOSED_REASON
    if operation.path.startswith("/api/"):
        return "the path must be relative to /api/v1, not include the API prefix"
    absolute = _absolute(operation.path)
    if is_token_forbidden_path(absolute):
        return "token-forbidden path family (settings/setup/auth/tokens/editor)"
    if is_editor_capability_path(absolute):
        return "editor capability route"
    if _has_excluded_segment(absolute):
        return "excluded path segment (media/file/thumb/captions/settings/setup/auth/editor)"
    if operation.response_kind not in _ALLOWED_RESPONSE_KINDS:
        return f"response kind {operation.response_kind.value!r} is not tool material"
    return None


_ALL: tuple[Operation, ...] = tuple(default_registry())

MCP_OPERATIONS: tuple[Operation, ...] = tuple(
    operation for operation in _ALL if exclusion_reason(operation) is None
)
EXCLUDED_OPERATIONS: tuple[tuple[Operation, str], ...] = tuple(
    (operation, reason) for operation in _ALL if (reason := exclusion_reason(operation)) is not None
)


def _abort_on_exposed_exclusions(excluded: tuple[tuple[Operation, str], ...]) -> None:
    """Fail startup when an exposed operation is excluded for any other reason.

    ``mcp_exposed=False`` operations are quietly excluded on purpose: the
    client registry already decided they are not MCP material. But an operation
    the registry marks exposed and the MCP still drops (a forbidden family, a
    bad response kind) is a contract regression; silently losing a tool is
    worse than refusing to start.
    """
    for operation, reason in excluded:
        if operation.mcp_exposed and reason != _MCP_EXPOSED_REASON:
            raise ConfigurationError(
                f"operation {operation.id!r} is mcp_exposed but excluded: {reason}"
            )


_abort_on_exposed_exclusions(EXCLUDED_OPERATIONS)

_BY_ID: dict[str, Operation] = {operation.id: operation for operation in MCP_OPERATIONS}
if len(_BY_ID) != len(MCP_OPERATIONS):
    raise ConfigurationError("duplicate operation id in the MCP operation table")

READ_OPERATIONS: tuple[Operation, ...] = tuple(
    operation for operation in MCP_OPERATIONS if operation.method in SAFE_METHODS
)
WRITE_OPERATIONS: tuple[Operation, ...] = tuple(
    operation for operation in MCP_OPERATIONS if operation.method not in SAFE_METHODS
)
DESTRUCTIVE_OPERATIONS: tuple[Operation, ...] = tuple(
    operation for operation in MCP_OPERATIONS if operation.destructive
)


def get(operation_id: str) -> Operation:
    """Return the exposed operation with ``operation_id`` or raise."""
    try:
        return _BY_ID[operation_id]
    except KeyError:
        raise ConfigurationError(
            f"operation {operation_id!r} is not exposed by dossier-mcp"
        ) from None


def read_operations() -> tuple[Operation, ...]:
    """Every exposed safe-method operation (read tools)."""
    return READ_OPERATIONS


def write_operations() -> tuple[Operation, ...]:
    """Every exposed unsafe-method operation (write tools)."""
    return WRITE_OPERATIONS


def destructive_operations() -> tuple[Operation, ...]:
    """Every exposed operation the client registry marks destructive."""
    return DESTRUCTIVE_OPERATIONS


def mcp_registry() -> OperationRegistry:
    """The client registry restricted to the exposed operations, validated."""
    registry = OperationRegistry(MCP_OPERATIONS)
    registry.validate()
    return registry


def is_excluded_path(path: str) -> bool:
    """Whether a path belongs to an excluded family (raw or repeatedly encoded)."""
    candidate = path if path.startswith("/api") else _absolute(path)
    if is_token_forbidden_path(candidate):
        return True
    if is_editor_capability_path(candidate):
        return True
    return _has_excluded_segment(candidate)


def resolve(method: str, path: str) -> Operation | None:
    """Resolve a concrete method+path to an exposed operation, if any.

    A ``{placeholder}`` segment matches one non-empty path segment; static
    segments must match literally after the concrete path is decoded. Used by
    the exclusion tests to prove that forbidden paths (decoded or encoded) map
    to no operation.
    """
    wanted = method.upper()
    forms = _decoded_forms(path)
    for operation in MCP_OPERATIONS:
        if operation.method != wanted:
            continue
        template = _absolute(operation.path)
        for form in forms:
            if _match(template, form):
                return operation
    return None


def _match(template: str, path: str) -> bool:
    template_segments = template.split("/")
    path_segments = path.split("/")
    if len(template_segments) != len(path_segments):
        return False
    for wanted, given in zip(template_segments, path_segments, strict=True):
        if wanted.startswith("{") and wanted.endswith("}"):
            if not given:
                return False
        elif wanted != given:
            return False
    return True
