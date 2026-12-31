"""Export the committed public v1 OpenAPI contract for clients and MCP.

The public contract is the ``/api/v1`` allowlisted surface only (see
:mod:`app.api.public_v1`): settings, setup, auth/OIDC lifecycle, token
management, editor capability sessions, multipart uploads, binary downloads and
the WebSocket feed are never present. Every operation carries an explicit
operation id, a bearer/cookie security requirement and JSON-only bodies.

Deterministic JSON rendering, freshness, path selection, unreferenced schema
pruning and operation-ID/security validation come from
``quoin_devtools.openapi``; this host keeps the app import bootstrap, public
allowlist, path-family policy, JSON-media rules and contract metadata.

    python tools/export_public_api.py
    python tools/export_public_api.py --check   # committed contract freshness
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from quoin_devtools.openapi import (
    HTTP_METHOD_SET,
    build_openapi,
    export_openapi,
    prune_unreferenced_schemas,
    render_json,
    select_paths,
    validate_openapi,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "contracts" / "openapi-v1.json"

_CONTRACT_DESCRIPTION = (
    "Dossier public programmatic API v1. Additive allowlisted surface under "
    "/api/v1: the same JSON business operations as the UI API, authenticated "
    "with a scoped dos_ Bearer API token (or a browser session cookie). "
    "Settings, setup, auth/OIDC, token management, editor capability sessions, "
    "multipart uploads, binary downloads and the WebSocket feed are excluded. "
    "Errors are RFC 9457 problem documents with a stable code member."
)


def _load_app() -> Any:
    from app.main import app

    return app


def _expected_operation_ids() -> dict[str, str]:
    from app.api.public_v1 import PUBLIC_OPERATIONS, V1_PREFIX

    expected: dict[str, str] = {}
    for operation in PUBLIC_OPERATIONS:
        v1_path = V1_PREFIX + operation.source_path[len("/api") :]
        expected[f"{operation.method.upper()} {v1_path}"] = operation.operation_id
    return expected


def _validate(contract: dict[str, Any]) -> None:
    from app.api.public_v1 import V1_PREFIX
    from app.core.auth_tokens import is_editor_capability_path, is_token_forbidden_path

    paths: dict[str, Any] = contract.get("paths") or {}
    if not paths:
        raise SystemExit("public contract has no paths")
    for path in paths:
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

    problems = validate_openapi(
        contract,
        expected_operation_ids=_expected_operation_ids(),
        expected_exhaustive=True,
        required_schemes=("bearerAuth",),
        allowed_schemes=("bearerAuth", "cookieAuth"),
        require_operation_security=True,
    )
    if problems:
        raise SystemExit("invalid public contract: " + "; ".join(problems))

    for item in paths.values():
        for method, operation in item.items():
            if method not in HTTP_METHOD_SET or not isinstance(operation, dict):
                continue
            operation_id = operation["operationId"]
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


def build_contract() -> dict[str, Any]:
    """Build and validate the public contract mapping."""

    from app.api.public_v1 import V1_PREFIX

    schema = build_openapi(_load_app)
    select_paths(schema, included_prefix=V1_PREFIX + "/")
    paths: dict[str, Any] = schema.get("paths") or {}
    components: dict[str, Any] = schema["components"]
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
            "securitySchemes": components["securitySchemes"],
            "schemas": components.get("schemas", {}),
        },
    }
    prune_unreferenced_schemas(contract)
    _validate(contract)
    return contract


def render_contract() -> str:
    """Serialize the committed public contract deterministically."""

    return render_json(build_contract(), sort_keys=False, ensure_ascii=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/export_public_api.py")
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the committed public contract differs from the app",
    )
    args = parser.parse_args(argv)

    return export_openapi(
        OUTPUT,
        document_provider=build_contract,
        check=args.check,
        sort_keys=False,
        ensure_ascii=False,
    )


if __name__ == "__main__":
    sys.exit(main())
