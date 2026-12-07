"""Export the OpenAPI schema for the SPA's generated types.

This must work without a database or any optional backend. It only imports the
FastAPI application, which builds its schema at import time.

    python tools/export_openapi.py
    python tools/export_openapi.py --check   # CI freshness check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "web" / "src" / "api" / "openapi.json"


def render_schema() -> str:
    from app.main import app

    return json.dumps(app.openapi(), indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/export_openapi.py")
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the committed schema differs from the application schema",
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

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
