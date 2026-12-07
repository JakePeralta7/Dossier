"""Export the OpenAPI schema for the SPA's generated types.

This must work without a database or any optional backend. It only imports the
FastAPI application, which builds its schema at import time.

    python tools/export_openapi.py
    python tools/export_openapi.py --check        # committed JSON freshness
    python tools/export_openapi.py --check-types  # committed schema.d.ts freshness

``--check-types`` uses ``npx --no-install openapi-typescript``; it never reaches
the network. Install the generator explicitly (global npm install, or a local
one-off ``npx --yes openapi-typescript@7.13.0``) because this repo's TypeScript 7
toolchain conflicts with the generator's TS 5 peer range, so it is not a
``package.json`` dependency. CI can run ``--check`` without Node; the type check
is a separate job.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "web" / "src" / "api" / "openapi.json"
TYPES = ROOT / "web" / "src" / "api" / "schema.d.ts"


def render_schema() -> str:
    from app.main import app

    return json.dumps(app.openapi(), indent=2, ensure_ascii=False) + "\n"


def _npx_command() -> str | None:
    for name in ("npx.cmd", "npx"):
        found = shutil.which(name)
        if found:
            return found
    return None


def check_types(rendered: str) -> int:
    npx = _npx_command()
    if npx is None:
        print("--check-types needs Node/npx on PATH", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        schema_path = Path(tmp) / "openapi.json"
        types_path = Path(tmp) / "schema.d.ts"
        schema_path.write_text(rendered, encoding="utf-8")
        result = subprocess.run(
            [
                npx,
                "--no-install",
                "openapi-typescript",
                str(schema_path),
                "-o",
                str(types_path),
            ],
            cwd=ROOT / "web",
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            print(
                "openapi-typescript is not available to `npx --no-install`; "
                "install it globally (npm install -g openapi-typescript@7.13.0) "
                "or refresh the types once with `npm run gen:api`.",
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

    rendered = render_schema()
    if args.check:
        existing = OUTPUT.read_text(encoding="utf-8") if OUTPUT.is_file() else ""
        if existing != rendered:
            print(
                f"{OUTPUT} is stale; run `uv run python tools/export_openapi.py`",
                file=sys.stderr,
            )
            return 1
        print(f"{OUTPUT} is up to date")
        return 0

    if args.check_types:
        return check_types(rendered)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
