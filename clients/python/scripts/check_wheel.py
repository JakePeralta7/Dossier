"""Inspect the built wheel: shape, contents and metadata.

The wheel is the artifact that would be published, so it must contain the
package (with ``py.typed``) and nothing else: no tests, caches, dotenv files,
lockfile or scripts. The metadata must name ``dossier-client`` at the version
in ``pyproject.toml``, require Python >= 3.14 and depend only on httpx and
pydantic.

    uv build --no-sources
    uv run python scripts/check_wheel.py            # newest dist/*.whl
    uv run python scripts/check_wheel.py path.whl
"""

from __future__ import annotations

import argparse
import sys
import tomllib
import zipfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DIST_DIR = PROJECT_DIR / "dist"
SRC_DIR = PROJECT_DIR / "src"
PACKAGE = "dossier_client"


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

#: Path fragments that must never reach PyPI.
FORBIDDEN_PARTS = frozenset(
    {"tests", "__pycache__", ".venv", ".env", "scripts", "dist", ".git", ".mypy_cache"}
)
FORBIDDEN_NAMES = frozenset({"uv.lock", "pyproject.toml"})
FORBIDDEN_SUFFIXES = (".pyc", ".pyo", ".env")


def project_version() -> str:
    """The single version source: pyproject.toml."""
    data = tomllib.loads((PROJECT_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def check_wheel(path: Path) -> list[str]:
    """Return every problem found in ``path``; an empty list means it is clean."""
    problems: list[str] = []
    expected_name = f"dossier_client-{project_version()}-py3-none-any.whl"
    if path.name != expected_name:
        problems.append(f"wheel name {path.name!r} != {expected_name!r}")
    try:
        archive = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as exc:
        return [f"not a readable wheel: {exc}"]
    with archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            problems.append("wheel contains duplicate entries")
        for name in names:
            parts = set(name.split("/"))
            forbidden = sorted((parts & FORBIDDEN_PARTS) | ({name} & FORBIDDEN_NAMES))
            if forbidden:
                problems.append(f"forbidden wheel entry {name!r} ({forbidden})")
            if name.endswith(FORBIDDEN_SUFFIXES):
                problems.append(f"forbidden wheel entry {name!r} (suffix)")
        missing = sorted(REQUIRED_FILES - set(names))
        if missing:
            problems.append(f"wheel is missing required files: {missing}")
        package_entries = {
            name for name in names if name.startswith(f"{PACKAGE}/") and not name.endswith("/")
        }
        unexpected = sorted(package_entries - REQUIRED_FILES)
        if unexpected:
            problems.append(f"wheel has unexpected package files: {unexpected}")
        metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1:
            problems.append(f"expected one METADATA file, found {len(metadata_names)}")
        else:
            metadata = archive.read(metadata_names[0]).decode("utf-8")
            problems.extend(_check_metadata(metadata))
        record_names = [name for name in names if name.endswith(".dist-info/RECORD")]
        if not record_names:
            problems.append("wheel has no RECORD")
    return problems


def _check_metadata(metadata: str) -> list[str]:
    problems: list[str] = []
    fields: dict[str, list[str]] = {}
    for line in metadata.splitlines():
        if not line or line.startswith(" "):
            continue
        key, _, value = line.partition(": ")
        fields.setdefault(key, []).append(value)
    if fields.get("Name") != ["dossier-client"]:
        problems.append(f"metadata Name != dossier-client: {fields.get('Name')}")
    if fields.get("Version") != [project_version()]:
        problems.append(f"metadata Version != {project_version()}: {fields.get('Version')}")
    if fields.get("Requires-Python") != [">=3.14"]:
        problems.append(f"metadata Requires-Python != >=3.14: {fields.get('Requires-Python')}")
    requires = " ".join(fields.get("Requires-Dist", []))
    for dependency in ("httpx", "pydantic"):
        if dependency not in requires:
            problems.append(f"metadata does not require {dependency}")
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
