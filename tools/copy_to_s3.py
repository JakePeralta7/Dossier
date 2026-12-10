"""One-way cutover: copy a local data tree into the S3 bucket, per root.

Generalizes ``tools/copy_resources_to_s3.py`` (which this tool reuses for
the verified per-object copy) to every migratable root::

    uv run python tools/copy_to_s3.py --root datasets
    uv run python tools/copy_to_s3.py --root models --src /data/models
    uv run python tools/copy_to_s3.py --root exports --check-config

Roots and bucket keys: ``resources`` keeps its historical prefix-free keys
(``<show>/<kind>/<sha256>/<file>``; the ``.staging`` scratch tree is
skipped), while ``datasets``/``exports``/``models``/``runs`` mirror the
local tree under their same-named top-level prefix. Symlinks are never
followed. Verification is per object (re-read SHA-256), re-runs are
idempotent (verified objects are skipped), reporting is counts plus the
relative keys of failures - never a credential value, never an absolute
host path. Manual and gated like ``tools/fetch_models.py``: tests never
call it against a real endpoint, and it never runs implicitly.

Exit codes: 0 = every object verified, 1 = at least one object failed,
2 = configuration incomplete or source root missing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import anyio

from app.config import Settings
from app.core.exceptions import StorageError
from app.storage import ObjectStore, create_s3_object_store

try:  # package import under pytest; sibling import as a plain script
    from tools.copy_resources_to_s3 import CopyResult, ScanError, copy_resources
except ModuleNotFoundError:  # pragma: no cover - script invocation
    from copy_resources_to_s3 import CopyResult, ScanError, copy_resources

_ACCESS_VAR = "DOSSIER_S3_ACCESS_KEY_FILE"
_SECRET_VAR = "DOSSIER_S3_SECRET_KEY_FILE"

#: root name -> (bucket key prefix, Settings attribute, skip .staging tree)
ROOTS: dict[str, tuple[str, str, bool]] = {
    "resources": ("", "resources_dir", True),
    "datasets": ("datasets", "datasets_dir", False),
    "exports": ("exports", "exports_dir", False),
    "models": ("models", "models_dir", False),
    "runs": ("runs", "runs_dir", False),
}


@dataclass(frozen=True, slots=True)
class CutoverConfig:
    root: str
    src_dir: Path
    endpoint_url: str = ""
    bucket: str = ""
    region: str = "us-east-1"
    access_key_file: Path | None = None
    secret_key_file: Path | None = None

    @property
    def key_prefix(self) -> str:
        return ROOTS[self.root][0]


def cutover_config_from_settings(current: Settings, root: str) -> CutoverConfig:
    _, attribute, _ = ROOTS[root]
    return CutoverConfig(
        root=root,
        src_dir=Path(getattr(current, attribute)),
        endpoint_url=current.s3_endpoint_url.strip(),
        bucket=current.s3_bucket.strip(),
        region=current.s3_region.strip() or "us-east-1",
        access_key_file=current.s3_access_key_file,
        secret_key_file=current.s3_secret_key_file,
    )


def config_problems(config: CutoverConfig) -> list[str]:
    """Missing configuration or source tree; file contents never appear."""

    problems: list[str] = []
    if not config.endpoint_url:
        problems.append("DOSSIER_S3_ENDPOINT_URL")
    if not config.bucket:
        problems.append("DOSSIER_S3_BUCKET")
    for variable, path in (
        (_ACCESS_VAR, config.access_key_file),
        (_SECRET_VAR, config.secret_key_file),
    ):
        if path is None:
            problems.append(variable)
            continue
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError:
            problems.append(f"{variable} (cannot be read)")
            continue
        if not value:
            problems.append(f"{variable} (empty)")
    if not config.src_dir.is_dir():
        problems.append("source root does not exist")
    return problems


def tree_files(root: Path, *, skip_staging: bool = False) -> list[tuple[str, Path]]:
    """Every regular file under ``root`` as (relative POSIX path, path).

    Symlinks and junctions are never followed. With ``skip_staging`` the
    top-level ``.staging`` scratch tree is skipped (the resources rule).
    An unlistable subtree (or unclassifiable entry, other than one that
    vanished mid-scan) raises ``ScanError``: the scan gates the copy, so
    a partial tree can never exit 0 looking complete.
    """

    base = Path(root)
    found: list[tuple[str, Path]] = []
    stack: list[Path] = [base]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            raise ScanError("source tree could not be read") from None
        for entry in entries:
            path = Path(entry.path)
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if path.is_junction():
                        continue
                    if skip_staging and path.relative_to(base).parts == (".staging",):
                        continue
                    stack.append(path)
                elif entry.is_file(follow_symlinks=False):
                    relative = path.relative_to(base).as_posix()
                    if skip_staging and relative.startswith(".staging/"):
                        continue
                    found.append((relative, path))
            except FileNotFoundError:
                continue  # vanished mid-scan: a benign race, not a skip
            except OSError:
                raise ScanError("source tree could not be read") from None
    return sorted(found)


def files_for_root(config: CutoverConfig) -> list[tuple[str, Path]]:
    """Local files mapped to their bucket keys for this root."""

    _, _, skip_staging = ROOTS[config.root]
    prefix = config.key_prefix
    files = tree_files(config.src_dir, skip_staging=skip_staging)
    if not prefix:
        return files
    return [(f"{prefix}/{relative}", path) for relative, path in files]


async def copy_root(store: ObjectStore, config: CutoverConfig) -> CopyResult:
    """Copy (or verify-and-skip) the configured root's whole tree."""

    files = await anyio.to_thread.run_sync(partial(files_for_root, config))
    return await copy_resources(store, files)


async def _run(config: CutoverConfig) -> int:
    store = create_s3_object_store(
        endpoint_url=config.endpoint_url,
        bucket=config.bucket,
        region=config.region,
        access_key_file=config.access_key_file,
        secret_key_file=config.secret_key_file,
    )
    result = await copy_root(store, config)
    for key, reason in result.failures:
        print(f"failed: {key} ({reason})", file=sys.stderr)
    print(
        f"root={config.root} scanned={result.scanned} copied={result.copied} "
        f"repaired={result.repaired} skipped_verified={result.skipped_verified} "
        f"failed={result.failed} bytes_copied={result.bytes_copied}"
    )
    return 1 if result.failed else 0


def main(argv: list[str] | None = None, *, config: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/copy_to_s3.py")
    parser.add_argument(
        "--root",
        choices=sorted(ROOTS),
        default="resources",
        help="which local tree to copy (default: resources)",
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=None,
        help="local tree to copy (default: the root's DOSSIER_*_DIR setting)",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="only validate endpoint/bucket/credential-file/root presence; no network",
    )
    args = parser.parse_args(argv)
    cutover = cutover_config_from_settings(
        config if config is not None else Settings(), args.root
    )
    if args.src is not None:
        cutover = replace(cutover, src_dir=Path(args.src))
    problems = config_problems(cutover)
    if args.check_config:
        print(
            json.dumps(
                {
                    "ready": not problems,
                    "missing": problems,
                    "root": cutover.root,
                    "endpoint_present": bool(cutover.endpoint_url),
                    "bucket_present": bool(cutover.bucket),
                    "access_key_file_present": cutover.access_key_file is not None,
                    "secret_key_file_present": cutover.secret_key_file is not None,
                },
                indent=2,
            )
        )
        return 2 if problems else 0
    if problems:
        print(
            "missing configuration: " + ", ".join(problems),
            file=sys.stderr,
        )
        return 2
    try:
        return asyncio.run(_run(cutover))
    except ScanError:
        # Fixed text: the scan failed, nothing was copied, never exit 0.
        print("copy failed: source tree could not be read", file=sys.stderr)
        return 1
    except StorageError as exc:
        print(f"copy failed: {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
