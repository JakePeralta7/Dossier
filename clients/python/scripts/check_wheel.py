"""Inspect the built wheel: shape, contents and metadata.

The wheel is the artifact that would be published, so it must contain the
package (with ``py.typed``) and nothing else: no tests, caches, dotenv files,
lockfile or scripts. The metadata must name ``dossier-client`` at the version
in ``pyproject.toml``, require Python >= 3.14 and depend only on httpx and
pydantic.

Generic wheel name/metadata/forbidden-entry/required-entry inspection and the
pyproject-derived distribution spec come from the exact-pinned
``quoin_devtools.client`` package; this script keeps Dossier's exact wheel
filename, duplicate-entry, source-tree exact contents, RECORD and CLI
policies (still wheel-only; the sdist is not inspected here).

    uv build --no-sources
    uv run python scripts/check_wheel.py            # newest dist/*.whl
    uv run python scripts/check_wheel.py path.whl
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

from quoin_devtools.client import (
    DistributionSpec,
    normalize_distribution_name,
    spec_from_pyproject,
)
from quoin_devtools.client import (
    check_wheel as shared_check_wheel,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DIST_DIR = PROJECT_DIR / "dist"
SRC_DIR = PROJECT_DIR / "src"
PACKAGE = "dossier_client"
REQUIRED_DEPENDENCIES = ("httpx", "pydantic", "quoin-client")

#: Dossier's publishable-wheel exclusions (path parts, exact names, suffixes).
FORBIDDEN_WHEEL = re.compile(
    r"(^|/)(tests|__pycache__|[.]venv|[.]env|scripts|dist|[.]git|[.]mypy_cache)(/|$)"
    r"|^(uv[.]lock|pyproject[.]toml)$"
    r"|[.](pyc|pyo|env)$"
)


def _source_files() -> frozenset[str]:
    """Every importable file in the package source tree (no caches).

    The wheel must carry all of them: a hand-maintained spot check would
    accept a wheel that is missing a deep module and cannot be imported.
    """
    files: set[str] = set()
    for candidate in (SRC_DIR / PACKAGE).rglob("*"):
        if not candidate.is_file():
            continue
        relative = candidate.relative_to(SRC_DIR)
        if "__pycache__" in relative.parts or candidate.suffix in {".pyc", ".pyo"}:
            continue
        files.add(relative.as_posix())
    return frozenset(files)


#: Files the wheel must carry (derived from the source tree above).
REQUIRED_FILES = _source_files()


def distribution_spec() -> DistributionSpec:
    """The publishable dossier-client wheel policy from ``pyproject.toml``."""
    spec = spec_from_pyproject(
        PROJECT_DIR,
        package=PACKAGE,
        required_wheel_entries=tuple(sorted(REQUIRED_FILES)),
        required_dependencies=REQUIRED_DEPENDENCIES,
        check_sdist=False,
    )
    return replace(spec, forbidden_wheel=FORBIDDEN_WHEEL)


def check_wheel(path: Path) -> list[str]:
    """Return every problem found in ``path``; an empty list means it is clean."""
    spec = distribution_spec()
    problems = list(shared_check_wheel(path, spec))
    prefix = f"{normalize_distribution_name(spec.distribution)}-{spec.version}-"
    expected_name = f"{prefix}py3-none-any.whl"
    if path.name.startswith(prefix) and path.name != expected_name:
        problems.append(f"wheel name {path.name!r} != {expected_name!r}")
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except OSError, zipfile.BadZipFile:
        return problems
    if len(names) != len(set(names)):
        problems.append("wheel contains duplicate entries")
    package_entries = {
        name for name in names if name.startswith(f"{PACKAGE}/") and not name.endswith("/")
    }
    unexpected = sorted(package_entries - REQUIRED_FILES)
    if unexpected:
        problems.append(f"wheel has unexpected package files: {unexpected}")
    metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
    if len(metadata_names) > 1:
        problems.append(f"expected one METADATA file, found {len(metadata_names)}")
    record_names = [name for name in names if name.endswith(".dist-info/RECORD")]
    if not record_names:
        problems.append("wheel has no RECORD")
    return problems


def _newest_wheel() -> Path | None:
    wheels = sorted(DIST_DIR.glob("*.whl"), key=lambda item: item.stat().st_mtime)
    return wheels[-1] if wheels else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", nargs="?", type=Path, help="wheel to inspect")
    args = parser.parse_args(argv)
    wheel = args.wheel if args.wheel is not None else _newest_wheel()
    if wheel is None:
        print(f"no wheel found in {DIST_DIR}; run uv build --no-sources", file=sys.stderr)
        return 1
    problems = check_wheel(wheel)
    for problem in problems:
        print(f"failure: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"{wheel.name} is clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
