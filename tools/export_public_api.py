"""Export the committed public v1 OpenAPI contract for clients and MCP.

The public contract is the ``/api/v1`` allowlisted surface only (see
:mod:`app.api.public_v1`): settings, setup, auth/OIDC lifecycle, token
management, editor capability sessions, multipart uploads, binary downloads and
the WebSocket feed are never present. Every operation carries an explicit
operation id, a bearer/cookie security requirement and JSON-only bodies.

    python tools/export_public_api.py
    python tools/export_public_api.py --check   # committed contract freshness
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "api" / "public-v1.openapi.json"

_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})

_CONTRACT_DESCRIPTION = (
    "Dossier public programmatic API v1. Additive allowlisted surface under "
    "/api/v1: the same JSON business operations as the UI API, authenticated "
    "with a scoped dos_ Bearer API token (or a browser session cookie). "
    "Settings, setup, auth/OIDC, token management, editor capability sessions, "
    "multipart uploads, binary downloads and the WebSocket feed are excluded. "
    "Errors are RFC 9457 problem documents with a stable code member."
)


def _validate(contract: dict[str, Any]) -> None:
    from app.api.public_v1 import PUBLIC_OPERATION_IDS, V1_PREFIX
    from app.core.auth_tokens import is_editor_capability_path, is_token_forbidden_path

    paths: dict[str, Any] = contract.get("paths") or {}
    if not paths:
        raise SystemExit("public contract has no paths")
    seen: set[str] = set()
    for path, item in paths.items():
        if not path.startswith(V1_PREFIX + "/"):
            raise SystemExit(f"non-v1 path in public contract: {path}")
        # Explicit exclusions, independent of the token policy: an editor route
        # mints a capability token and captions are text/plain, never JSON.
        if is_editor_capability_path(path):
            raise SystemExit(f"editor capability path in public contract: {path}")
        if "captions" in path:
            raise SystemExit(f"non-JSON captions path in public contract: {path}")
        if is_token_forbidden_path(path):
            raise SystemExit(f"forbidden path family in public contract: {path}")
        for method, operation in item.items():
            if method not in _METHODS or not isinstance(operation, dict):
                continue
            operation_id = operation.get("operationId")
            if not isinstance(operation_id, str) or not operation_id:
                raise SystemExit(f"missing explicit operation id: {method} {path}")
            if operation_id not in PUBLIC_OPERATION_IDS:
                raise SystemExit(f"operation not in the public allowlist: {operation_id}")
            if operation_id in seen:
                raise SystemExit(f"duplicate operation id: {operation_id}")
            seen.add(operation_id)
            security = operation.get("security") or []
            schemes = {scheme for requirement in security for scheme in requirement}
            if "bearerAuth" not in schemes:
                raise SystemExit(f"operation lacks bearerAuth: {operation_id}")
            body = operation.get("requestBody") or {}
            for media in body.get("content") or {}:
                if media != "application/json":
                    raise SystemExit(f"non-JSON request body on {operation_id}: {media}")
            for status, response in (operation.get("responses") or {}).items():
                if not str(status).startswith("2"):
                    continue
                for media in (response or {}).get("content") or {}:
                    if media != "application/json":
                        raise SystemExit(f"non-JSON success response on {operation_id}: {media}")
    if seen != set(PUBLIC_OPERATION_IDS):
        missing = sorted(set(PUBLIC_OPERATION_IDS) - seen)
        raise SystemExit(f"allowlisted operations missing from the contract: {missing}")


def _collect_refs(node: Any, found: set[str]) -> None:
    """Collect component-schema names referenced anywhere under *node*."""

    if isinstance(node, dict):
        for key, value in node.items():
            if (
                key == "$ref"
                and isinstance(value, str)
                and value.startswith("#/components/schemas/")
            ):
                found.add(value.rsplit("/", 1)[-1])
            else:
                _collect_refs(value, found)
    elif isinstance(node, list):
        for item in node:
            _collect_refs(item, found)


def _prune_schemas(paths: dict[str, Any], schemas: dict[str, Any]) -> dict[str, Any]:
    """Keep only the component schemas reachable from the public operations."""

    needed: set[str] = set()
    _collect_refs(paths, needed)
    keep: set[str] = set()
    while needed:
        name = needed.pop()
        if name in keep or name not in schemas:
            continue
        keep.add(name)
        _collect_refs(schemas[name], needed)
    return {name: schema for name, schema in schemas.items() if name in keep}


def render_contract() -> str:
    """Serialize the committed public contract deterministically."""

    from app.main import app

    schema = app.openapi()
    from app.api.public_v1 import V1_PREFIX

    paths = {
        path: item
        for path, item in (schema.get("paths") or {}).items()
        if path.startswith(V1_PREFIX + "/")
    }
    contract: dict[str, Any] = {
        "openapi": schema.get("openapi", "3.1.0"),
        "info": {
            "title": "Dossier Public API",
            "version": "1.0.0",
            "description": _CONTRACT_DESCRIPTION,
        },
        "servers": [{"url": "/"}],
        "paths": paths,
        "components": {
            "securitySchemes": schema["components"]["securitySchemes"],
            "schemas": _prune_schemas(paths, schema["components"].get("schemas", {})),
        },
    }
    _validate(contract)
    return json.dumps(contract, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/export_public_api.py")
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the committed public contract differs from the app",
    )
    args = parser.parse_args(argv)

    rendered = render_contract()
    if args.check:
        existing = OUTPUT.read_text(encoding="utf-8") if OUTPUT.is_file() else ""
        if existing != rendered:
            print(
                f"{OUTPUT} is stale; run `uv run python tools/export_public_api.py`",
                file=sys.stderr,
            )
            return 1
        print(f"{OUTPUT} is up to date")
        return 0

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
