"""Generate the Dossier wire models from the committed public API contract.

Reads ``docs/api/public-v1.openapi.json`` from the Dossier repository root and
writes ``src/dossier_client/models/_generated.py`` with the pinned
``datamodel-code-generator``. The output is deterministic (no timestamp
header, explicit isolated ruff formatting), so ``--check`` can regenerate into
a temporary file and diff it against the committed one.

Requires the project's dev dependencies (``datamodel-code-generator`` and
``ruff``).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OPENAPI_PATH = ROOT / "docs" / "api" / "public-v1.openapi.json"
PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_DIR / "src" / "dossier_client" / "models" / "_generated.py"

GENERATOR_OPTIONS = (
    "--input-file-type",
    "openapi",
    "--output-model-type",
    "pydantic_v2.BaseModel",
    "--target-python-version",
    "3.14",
    "--use-standard-collections",
    "--use-union-operator",
    "--use-annotated",
    "--field-constraints",
    "--use-default",
    "--deserialize-default-values",
    "enum",
    "--allow-extra-fields",
    "--disable-timestamp",
    "--no-formatters",
)

RUFF_LINE_LENGTH = "100"
RUFF_SELECT = "E,W,F,I,UP,B,C4"


def build_command(output: Path) -> list[str]:
    """The exact generator command, independent of where it is run from."""
    return [
        sys.executable,
        "-m",
        "datamodel_code_generator",
        "--input",
        OPENAPI_PATH.relative_to(ROOT).as_posix(),
        *GENERATOR_OPTIONS,
        "--output",
        str(output),
    ]


def render(output: Path) -> None:
    """Regenerate ``output`` from the public contract.

    Formatting and lint fixes run with an explicit, isolated ruff
    configuration so the result does not depend on where ``output`` lives.
    """
    if not OPENAPI_PATH.is_file():
        raise FileNotFoundError(f"public OpenAPI contract not found: {OPENAPI_PATH}")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(build_command(output), cwd=ROOT, check=True)
    _ruff("format", "--isolated", "--line-length", RUFF_LINE_LENGTH, str(output))
    _ruff(
        "check",
        "--isolated",
        "--fix",
        "--line-length",
        RUFF_LINE_LENGTH,
        "--select",
        RUFF_SELECT,
        # Generated descriptions are the contract's own prose; wrapping them
        # would make the file depend on ruff's formatter heuristics.
        "--ignore",
        "E501",
        str(output),
    )
    _ruff("format", "--isolated", "--line-length", RUFF_LINE_LENGTH, str(output))


def _ruff(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "ruff", *args], cwd=ROOT, check=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="destination file (default: src/dossier_client/models/_generated.py)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the committed models are not exactly what regeneration produces",
    )
    args = parser.parse_args(argv)
    if args.check:
        if not args.output.is_file():
            print(f"{args.output} does not exist", file=sys.stderr)
            return 1
        with tempfile.TemporaryDirectory() as tmp:
            fresh = Path(tmp) / args.output.name
            render(fresh)
            if fresh.read_bytes() != args.output.read_bytes():
                print(
                    f"{args.output} is stale; run uv run python scripts/generate_models.py",
                    file=sys.stderr,
                )
                return 1
        print(f"{args.output} is up to date")
        return 0
    render(args.output)
    print(f"generated {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
