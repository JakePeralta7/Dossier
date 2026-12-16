"""Download the public detection/embedding artifacts into ``models_dir``.

The artifacts are not committed and tests never call this tool. Run it by hand
on a machine with network access:

    uv run python tools/fetch_models.py
    uv run python tools/fetch_models.py --force
    uv run python tools/fetch_models.py --models-dir /data/models
    uv run python tools/fetch_models.py --upload-to-s3

With ``--upload-to-s3`` every present, verified artifact (including a
locally exported manual one such as ``asd.onnx``) is also PUT to the
bucket's ``models/`` prefix at the same relative path, so workers in
workers materialize from the bucket instead of a shared volume. Uploads verify the streamed SHA-256 against the local
file before counting as uploaded; reporting stays counts plus relative
paths, never credential material.

The ASD artifact has no download URL: it is a pinned local export of the
vendored MIT Light-ASD checkpoint (``--check`` prints the export command when
it is absent). ArcFace weights are non-commercial and never downloaded here;
SFace (OpenCV Zoo, Apache-2.0) is the bundled face-identity artifact. The two
faster-whisper speech snapshots (MIT multilingual default, Apache-2.0 Hebrew
fine-tune) and the sherpa-onnx whisper fallback triple are plain pinned
files; ``--check`` reports each one missing or invalid.

The catalog and download/upload logic live in
:mod:`app.services.model_download` (shared with first-run setup); this
module re-exports them and keeps the CLI.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from app.config import settings
from app.core.exceptions import StorageError
from app.core.settings_errors import SettingsStoreError
from app.core.settings_sync import refresh_runtime_settings_sync
from app.services.model_download import (
    _DEFAULT_TIMEOUT_S,
    ARTIFACTS,
    ModelArtifact,
    UploadResult,
    _download,
    _sha256,
    _upload_one,
    _verify,
    fetch,
    missing_artifacts,
    upload_artifacts,
)
from app.storage import create_s3_object_store, resolve_s3_config

__all__ = [
    "ARTIFACTS",
    "ModelArtifact",
    "UploadResult",
    "_download",
    "_sha256",
    "_upload_one",
    "_verify",
    "fetch",
    "main",
    "missing_artifacts",
    "upload_artifacts",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/fetch_models.py")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help=(
            "destination directory (default: persisted PostgreSQL models_dir "
            "setting, else /data/models)"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="download even when the destination already exists",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="only report missing artifacts; never download",
    )
    parser.add_argument(
        "--upload-to-s3",
        action="store_true",
        help=(
            "after fetching, PUT every present verified artifact to the "
            "bucket models/ prefix (DOSSIER_S3_* must be configured)"
        ),
    )
    args = parser.parse_args(argv)

    if args.models_dir is not None:
        models_dir: Path = args.models_dir
    else:
        try:
            refresh_runtime_settings_sync(settings)
        except SettingsStoreError as exc:
            print(f"settings load failed: {exc}", file=sys.stderr)
            return 1
        models_dir = settings.models_dir
    if args.check:
        problems = 0
        for artifact in ARTIFACTS:
            path = models_dir / artifact.relative_path
            if not path.is_file():
                problems += 1
                print(f"missing: {artifact.name}: {path}", file=sys.stderr)
                if artifact.manual_hint:
                    print(f"  {artifact.manual_hint}", file=sys.stderr)
                continue
            try:
                _verify(artifact, path)
            except RuntimeError as exc:
                problems += 1
                print(f"invalid: {exc} ({path})", file=sys.stderr)
        if problems:
            return 1
        print(f"OK: all {len(ARTIFACTS)} artifacts are in {models_dir}")
        return 0

    failures = 0
    for artifact in ARTIFACTS:
        destination = models_dir / artifact.relative_path
        if artifact.url is None:
            # Local/manual artifacts are never downloaded.
            if destination.is_file():
                try:
                    _verify(artifact, destination)
                except RuntimeError as exc:
                    failures += 1
                    print(f"FAIL {artifact.name}: {exc}", file=sys.stderr)
                else:
                    print(f"{'present':>10}  {destination}")
            else:
                print(
                    f"{'manual':>10}  {destination} "
                    "(never downloaded; --check explains how to export it)"
                )
            continue
        try:
            status = fetch(
                artifact,
                models_dir,
                force=args.force,
                timeout_s=_DEFAULT_TIMEOUT_S,
            )
        except Exception as exc:  # noqa: BLE001 - report every artifact, keep going
            failures += 1
            print(f"FAIL {artifact.name}: {exc}", file=sys.stderr)
        else:
            print(f"{status:>10}  {destination}")

    if args.upload_to_s3:
        try:
            resolved = resolve_s3_config(settings)
            if resolved.secrets_error:
                raise StorageError("stored S3 credentials cannot be decrypted")
            store = create_s3_object_store(
                endpoint_url=resolved.endpoint_url,
                bucket=resolved.bucket,
                region=resolved.region,
                addressing_style=resolved.addressing_style,
                access_key=(
                    resolved.access_key.get_secret_value()
                    if resolved.access_key is not None
                    else None
                ),
                secret_key=(
                    resolved.secret_key.get_secret_value()
                    if resolved.secret_key is not None
                    else None
                ),
            )
        except StorageError as exc:
            print(f"upload failed: {exc.message}", file=sys.stderr)
            return 1
        upload = asyncio.run(upload_artifacts(store, models_dir))
        for key, reason in upload.failures:
            print(f"upload failed: {key} ({reason})", file=sys.stderr)
        print(
            f"uploaded={upload.uploaded} skipped_missing={upload.skipped_missing} "
            f"failed={upload.failed}"
        )
        failures += upload.failed

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
