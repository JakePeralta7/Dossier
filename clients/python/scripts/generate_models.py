"""Generate the Dossier wire models from the committed public API contract.

Reads ``contracts/openapi-v1.json`` from the Dossier repository root and
writes ``src/dossier_client/models/_generated.py`` with the pinned
``datamodel-code-generator``. The output is deterministic (no timestamp
header, explicit isolated ruff formatting), so ``--check`` can regenerate into
a temporary file and diff it against the committed one.

Generic generator invocation, isolated ruff formatting/cleanup, freshness
checking and the ``--output``/``--check`` CLI come from the exact-pinned
``quoin_devtools.client`` package; this script keeps Dossier's paths,
generator options (including extra-field tolerance) and export policy. Requires
the project's dev dependencies (``datamodel-code-generator``, ``ruff`` and
``quoin-devtools``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from quoin_devtools.client import (
    CodegenConfig,
    build_generator_command,
    codegen_main,
    render_generated,
)

ROOT = Path(__file__).resolve().parents[3]
OPENAPI_PATH = ROOT / "contracts" / "openapi-v1.json"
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

CODEGEN_CONFIG = CodegenConfig(
    root=ROOT,
    input_path=OPENAPI_PATH.relative_to(ROOT),
    output_path=DEFAULT_OUTPUT,
    generator_options=GENERATOR_OPTIONS,
    ruff_line_length=int(RUFF_LINE_LENGTH),
    ruff_select=RUFF_SELECT,
    ruff_ignore=("E501",),
)


def build_command(output: Path) -> list[str]:
    """The exact generator command, independent of where it is run from."""
    return build_generator_command(CODEGEN_CONFIG, output)


def render(output: Path) -> None:
    """Regenerate ``output`` from the public contract."""
    render_generated(CODEGEN_CONFIG, output)


def main(argv: Sequence[str] | None = None) -> int:
    """Generate the wire models or verify the committed file with ``--check``."""
    return codegen_main(CODEGEN_CONFIG, argv)


if __name__ == "__main__":
    raise SystemExit(main())
