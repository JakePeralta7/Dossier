"""Export the OpenAPI schema for the SPA's generated types.

This must work without a database or any optional backend. It only imports the
FastAPI application, which builds its schema at import time.

    python tools/export_openapi.py
    python tools/export_openapi.py --check        # committed JSON freshness
    python tools/export_openapi.py --check-types  # committed schema.d.ts freshness

Deterministic JSON rendering, freshness checks and write/check semantics come
from ``quoin_devtools.openapi``; this host keeps the app import bootstrap and
the local TypeScript codegen check.

``--check-types`` runs the pinned generator from ``web/codegen`` (install it
once with ``npm install`` there); it never reaches the network. The codegen
workspace carries its own TypeScript 5.x because this repo's web toolchain uses
TypeScript 7, which is outside the generator's peer range.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from quoin_devtools.openapi import build_openapi, export_openapi, render_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "web" / "src" / "api" / "openapi.json"
TYPES = ROOT / "web" / "src" / "api" / "schema.d.ts"
CODEGEN = ROOT / "web" / "codegen"
TYPES_GENERATOR = CODEGEN / "node_modules" / "openapi-typescript" / "bin" / "cli.js"


def _load_app() -> Any:
    from app.main import app

    return app


def render_schema() -> str:
    schema = build_openapi(_load_app)
    return render_json(schema, sort_keys=False, ensure_ascii=False)


def _node_command() -> str | None:
    for name in ("node.exe", "node"):
        found = shutil.which(name)
        if found:
            return found
    return None


def check_types(rendered: str) -> int:
    node = _node_command()
    if node is None or not TYPES_GENERATOR.is_file():
        print(
            "--check-types needs Node and the codegen workspace; run `npm install` in web/codegen",
            file=sys.stderr,
        )
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        schema_path = Path(tmp) / "openapi.json"
        types_path = Path(tmp) / "schema.d.ts"
        schema_path.write_text(rendered, encoding="utf-8")
        result = subprocess.run(
            [
                node,
                str(TYPES_GENERATOR),
                str(schema_path),
                "-o",
                str(types_path),
            ],
            cwd=CODEGEN,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            print(
                "openapi-typescript failed; run `npm install` in web/codegen",
                file=sys.stderr,
            )
            if result.stderr:
                print(result.stderr.strip(), file=sys.stderr)
            return 1

        generated = types_path.read_text(encoding="utf-8")
        existing = TYPES.read_text(encoding="utf-8") if TYPES.is_file() else ""
        if generated != existing:
            print(
                f"{TYPES} is stale; run `npm run gen:api` in web/",
                file=sys.stderr,
            )
            return 1

    print(f"{TYPES} is up to date")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/export_openapi.py")
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the committed schema differs from the application schema",
    )
    parser.add_argument(
        "--check-types",
        action="store_true",
        help="fail if web/src/api/schema.d.ts differs (needs local openapi-typescript)",
    )
    args = parser.parse_args(argv)

    if args.check_types and not args.check:
        return check_types(render_schema())

    return export_openapi(
        OUTPUT,
        load_app=_load_app,
        check=args.check,
        sort_keys=False,
        ensure_ascii=False,
    )


if __name__ == "__main__":
    sys.exit(main())
