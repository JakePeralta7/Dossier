"""Model artifact catalog, download, verification, and bucket upload.

Moved here from ``tools/fetch_models.py`` so the first-run setup wizard can
run the same pinned download+upload during setup completion (and via the
post-setup retry endpoint) instead of workers materializing an empty
bucket at startup. The CLI tool is now a thin wrapper re-exporting this
module; the catalog names, URLs, pins, and order are unchanged.

Manual (``url=None``) artifacts such as the pinned Light-ASD export are
copied from the bundled in-repo assets under ``app/model_assets/`` (plus
the ``.onnx.data`` external-data sidecar when present there); when no
bundled copy exists the failure carries the artifact's manual hint.

All failures surface as :class:`ModelDownloadError` with a closed code
vocabulary (``download_failed`` / ``upload_failed`` / ``verify_failed`` /
``not_configured``) and secret-free messages: provider exception text is
never propagated.
"""

from __future__ import annotations

import hashlib
import inspect
import shutil
import tarfile
import tempfile
import urllib.request
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import anyio

from app.config import (
    ASD_MODEL_FILENAME,
    ASR_HEBREW_MODEL_DIRNAME,
    ASR_MODEL_DIRNAME,
    DIARIZATION_EMBEDDING_FILENAME,
    DIARIZATION_SEGMENTATION_FILENAME,
    ECAPA_EXPORT_FILENAME,
    SFACE_MODEL_FILENAME,
    SHERPA_WHISPER_DECODER_FILENAME,
    SHERPA_WHISPER_ENCODER_FILENAME,
    SHERPA_WHISPER_TOKENS_FILENAME,
    YUNET_MODEL_FILENAME,
)
from app.core.exceptions import DomainError, StorageError
from app.storage.base import CHUNK_SIZE, read_up_to, reading

if TYPE_CHECKING:
    from app.storage import ObjectStore

_DEFAULT_TIMEOUT_S = 300.0
_USER_AGENT = "dossier-fetch-models/0.1"

#: In-repo bundled manual artifacts (the pinned ASD export and its
#: external-data sidecar). Tests monkeypatch this to a tmp directory.
BUNDLED_MODEL_ASSETS_DIR: Path = Path(__file__).resolve().parent.parent / "model_assets"


class ModelDownloadError(DomainError):
    """Secret-free model download/upload failure with a closed code set."""

    status_code = 422

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# ``(done_count, total, current_name)``; sync or async callables accepted.
ProgressCallback = Callable[[int, int, "str | None"], "Awaitable[None] | None"]


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    name: str
    # ``None`` marks a local/manual artifact: it is never downloaded.
    url: str | None
    relative_path: Path
    # Pinned for every catalog artifact; `_verify` skips a `None` value.
    sha256: str | None = None
    size_bytes: int | None = None
    # For tar archives, copy the member whose path ends with this suffix.
    archive_member_suffix: str | None = None
    # Pins on the downloaded archive bytes, enforced before extraction.
    archive_sha256: str | None = None
    archive_size_bytes: int | None = None
    # Printed by --check when a manual artifact is absent.
    manual_hint: str | None = None


def _asr_artifacts() -> tuple[ModelArtifact, ...]:
    """The pinned speech-recognition snapshots, five plain files each.

    Both faster-whisper snapshots are CTranslate2 conversions of Whisper
    large-v3-turbo. The default (``deepdml``, MIT) is multilingual; the Hebrew
    snapshot (``ivrit-ai``, Apache-2.0) is the fine-tune a Hebrew show selects.
    ``tokenizer.json`` and ``vocabulary.json`` are byte-identical in both. The
    sherpa-onnx fallback triple is pinned by size and sha256 alongside them.
    Every Hugging Face URL is pinned to a repo revision commit (not ``main``)
    and every pin below was computed from the bytes at that revision.
    """

    snapshots = (
        (
            "faster-whisper large-v3-turbo",
            "deepdml/faster-whisper-large-v3-turbo-ct2",
            "4df90f75321148c3a29a9e2351b7ddf8f5b115a8",
            ASR_MODEL_DIRNAME,
            {
                "model.bin": (
                    1_617_884_929,
                    "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
                ),
                "config.json": (
                    2263,
                    "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e",
                ),
                "preprocessor_config.json": (
                    340,
                    "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
                ),
                "tokenizer.json": (
                    2_710_337,
                    "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
                ),
                "vocabulary.json": (
                    1_068_114,
                    "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
                ),
            },
        ),
        (
            "faster-whisper large-v3-turbo (Hebrew)",
            "ivrit-ai/whisper-large-v3-turbo-ct2",
            "72ad623a37947395efcc3933132353790e5a12f5",
            ASR_HEBREW_MODEL_DIRNAME,
            {
                "model.bin": (
                    1_617_884_968,
                    "db2a2265aa012c16c7db9edda3d699c99f984efdd3f2e22a72a8ce7e9720f3a2",
                ),
                "config.json": (
                    1405,
                    "c805eff43fc2a1d00d5cfa315e4b2230895f34994257c185959808a116e7c4f0",
                ),
                "preprocessor_config.json": (
                    357,
                    "654cf18d3e163b948ceaf9766da56ce0b52de265d58673cf61c9376f126bd499",
                ),
                "tokenizer.json": (
                    2_710_337,
                    "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
                ),
                "vocabulary.json": (
                    1_068_114,
                    "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
                ),
            },
        ),
    )
    artifacts: list[ModelArtifact] = []
    for label, repo, revision, dirname, files in snapshots:
        for filename, (size_bytes, sha256) in files.items():
            artifacts.append(
                ModelArtifact(
                    name=f"{label} {filename}",
                    url=f"https://huggingface.co/{repo}/resolve/{revision}/{filename}",
                    relative_path=Path(dirname) / filename,
                    sha256=sha256,
                    size_bytes=size_bytes,
                )
            )
    sherpa_files = (
        (
            "encoder",
            SHERPA_WHISPER_ENCODER_FILENAME,
            112_442_483,
            "4cbe7b22fa9026b843b60a68640c747de05bafb1a11b57edc0e66c232d9f33a9",
        ),
        (
            "decoder",
            SHERPA_WHISPER_DECODER_FILENAME,
            262_226_114,
            "acad50b5c782696e91b55914cc5ab4f756f1532f76e22aa6fc615f39fb69a8ee",
        ),
        (
            "tokens",
            SHERPA_WHISPER_TOKENS_FILENAME,
            816_730,
            "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126",
        ),
    )
    for label, relative, size_bytes, sha256 in sherpa_files:
        artifacts.append(
            ModelArtifact(
                name=f"sherpa-onnx whisper small {label}",
                url=(
                    "https://huggingface.co/csukuangfj/"
                    "sherpa-onnx-whisper-small/resolve/"
                    f"8f3c18b358db4d1f2fc1eae49d75cd20989e4309/{Path(relative).name}"
                ),
                relative_path=Path(relative),
                sha256=sha256,
                size_bytes=size_bytes,
            )
        )
    return tuple(artifacts)


ARTIFACTS: tuple[ModelArtifact, ...] = (
    ModelArtifact(
        name="YuNet face detector",
        # Pinned to the commit that last touched this file upstream
        # (2023-06-06, "update yunet to v2"), not the mutable `main` branch.
        url=(
            "https://github.com/opencv/opencv_zoo/raw/"
            "f12e12798e8314f7c074a6656816c048dcc95b7a/models/"
            f"face_detection_yunet/{YUNET_MODEL_FILENAME}"
        ),
        relative_path=Path(YUNET_MODEL_FILENAME),
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        size_bytes=232_589,
    ),
    ModelArtifact(
        name="sherpa-onnx pyannote segmentation",
        url=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-segmentation-models/"
            "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
        ),
        relative_path=Path(DIARIZATION_SEGMENTATION_FILENAME),
        # `sha256`/`size_bytes` pin the extracted model.onnx member (what
        # `_verify` checks); `archive_*` pin the downloaded tar.bz2 itself
        # and are enforced before extraction, so a repacked tarball fails
        # even when its member would verify.
        sha256="220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
        size_bytes=5_992_913,
        archive_member_suffix="/model.onnx",
        archive_sha256="24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
        archive_size_bytes=6_958_444,
    ),
    ModelArtifact(
        name="ERes2Net speaker embeddings",
        url=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-recongition-models/"  # upstream spells it this way
            f"{DIARIZATION_EMBEDDING_FILENAME}"
        ),
        relative_path=Path(DIARIZATION_EMBEDDING_FILENAME),
        sha256="d4aa9d4b74dd8ed152d38690208b8033341cf14cc2b4f8f8fb8ec386cc3d2020",
        size_bytes=220_623_486,
    ),
    ModelArtifact(
        name="SFace face recognition",
        url=(
            "https://huggingface.co/opencv/face_recognition_sface/resolve/"
            f"3d7082438a6e4551e840c9b2bb60b71e8da4b524/{SFACE_MODEL_FILENAME}"
        ),
        relative_path=Path(SFACE_MODEL_FILENAME),
        # Verified against the OpenCV Zoo copy as well; both files are identical.
        sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        size_bytes=38_696_353,
    ),
    ModelArtifact(
        name="Light-ASD active speaker",
        url=None,
        relative_path=Path(ASD_MODEL_FILENAME),
        # The controller's export of the vendored MIT checkpoint under torch
        # 2.15.0+cpu / onnx 1.23.2 (opset 18). Verify these bytes; a different
        # toolchain can produce different bytes for the same checkpoint.
        sha256="14b9882c0f0970ce69eec8610c2d01015284735883271d988b247e69e7f3d4d5",
        size_bytes=283_290,
        manual_hint=(
            "export it from the vendored MIT checkpoint with "
            "`python -m dossier_training.run export-asd --checkpoint <best.pt> "
            "--models-dir <models_dir>` (a release asset is the distribution "
            "path; the local export is the fallback)"
        ),
    ),
    ModelArtifact(
        name="ECAPA-TDNN speaker embeddings (SpeechBrain export)",
        url=None,
        relative_path=Path(ECAPA_EXPORT_FILENAME),
        # Pinned local export of speechbrain/spkrec-ecapa-voxceleb
        # (Apache-2.0) under torch 2.15.0+cpu / onnx 1.23.2 (opset 17,
        # dynamo=False); eager-vs-ONNX parity 2.98e-07. Verify these bytes;
        # a different toolchain can produce different bytes for the same
        # checkpoint. No .onnx.data sidecar (83 MB is inline).
        sha256="5e53ed4fe12e4beb9e8d596ea1a16dde96a53070c03b6d9f1d1b13478b8599b4",
        size_bytes=83_631_339,
        manual_hint=(
            "export it from the pinned upstream SpeechBrain checkpoint with "
            "`python -m dossier_training.run export-ecapa --ecapa-fetch "
            "--ecapa-models-dir <models_dir>` (see docs/models.md)"
        ),
    ),
    *_asr_artifacts(),
)


def missing_artifacts(models_dir: Path) -> list[ModelArtifact]:
    return [
        artifact for artifact in ARTIFACTS if not (models_dir / artifact.relative_path).is_file()
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(artifact: ModelArtifact, path: Path) -> None:
    if artifact.size_bytes is not None and path.stat().st_size != artifact.size_bytes:
        raise RuntimeError(
            f"{artifact.name}: expected {artifact.size_bytes} bytes, got {path.stat().st_size}"
        )
    if artifact.sha256 is not None and _sha256(path) != artifact.sha256:
        raise RuntimeError(f"{artifact.name}: sha256 does not match the pinned value")


def _verify_archive(artifact: ModelArtifact, path: Path) -> None:
    """Pin-check the downloaded archive bytes before extraction.

    Raises :class:`ModelDownloadError` (``verify_failed``) on mismatch, so
    both the setup-wizard path (``_ensure_local`` passes it through) and
    `fetch` fail closed before any member reaches its destination: a
    repacked tarball whose member happens to match the member pin still
    fails here.
    """
    if (
        artifact.archive_size_bytes is not None
        and path.stat().st_size != artifact.archive_size_bytes
    ):
        raise ModelDownloadError(
            "verify_failed",
            f"{artifact.name}: archive expected {artifact.archive_size_bytes} bytes, "
            f"got {path.stat().st_size}",
        )
    if artifact.archive_sha256 is not None and _sha256(path) != artifact.archive_sha256:
        raise ModelDownloadError(
            "verify_failed",
            f"{artifact.name}: archive sha256 does not match the pinned value",
        )


_DOWNLOAD_SLACK_BYTES = 1024 * 1024  # 1 MiB slack over the pinned size


def _download(
    url: str, destination: Path, *, timeout_s: float, max_bytes: int | None = None
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial_path = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    downloaded = 0
    try:
        with (
            urllib.request.urlopen(request, timeout=timeout_s) as response,
            partial_path.open("wb") as handle,
        ):
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                downloaded += len(chunk)
                if max_bytes is not None and downloaded > max_bytes:
                    raise ModelDownloadError(
                        "download_failed",
                        "download exceeded the maximum allowed size",
                    )
                handle.write(chunk)
    except Exception:
        partial_path.unlink(missing_ok=True)
        raise
    return partial_path


def _extract_member(archive: Path, destination: Path, suffix: str) -> None:
    with tarfile.open(archive, "r:bz2") as bundle:
        members = [
            member
            for member in bundle.getmembers()
            if member.isfile() and member.name.replace("\\", "/").endswith(suffix)
        ]
        if len(members) != 1:
            raise RuntimeError(
                f"expected exactly one *{suffix} member in {archive.name}, found {len(members)}"
            )
        source = bundle.extractfile(members[0])
        if source is None:
            raise RuntimeError(f"cannot read {members[0].name} from {archive.name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source, destination.open("wb") as handle:
            shutil.copyfileobj(source, handle, length=1024 * 1024)


@dataclass(slots=True)
class UploadResult:
    """Bucket-upload outcome (counts plus relative-key failures only)."""

    uploaded: int = 0
    skipped_missing: int = 0
    failed: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)

    def record_failure(self, key: str, reason: str) -> None:
        self.failed += 1
        self.failures.append((key, reason))


async def _upload_one(store: ObjectStore, path: Path, key: str) -> tuple[bool, str]:
    """PUT one local file, verifying the streamed digest. (ok, reason)"""

    try:
        local_sha = await anyio.to_thread.run_sync(partial(_sha256, path))
        size = path.stat().st_size
    except OSError:
        return False, "local read failed"
    try:
        with path.open("rb") as handle:
            put = await store.put_stream(key, handle, size_hint=size)
    except OSError:
        return False, "local read failed"
    except StorageError:
        return False, "object storage operation failed"
    except Exception:  # noqa: BLE001 - a stream error fails this file only
        return False, "stream read failed"
    if put.sha256 != local_sha or put.size_bytes != size or put.key != key:
        return False, "sha256 mismatch"
    return True, ""


async def upload_artifacts(
    store: ObjectStore,
    models_dir: Path,
    artifacts: tuple[ModelArtifact, ...] = ARTIFACTS,
) -> UploadResult:
    """PUT every present, verified artifact to its ``models/`` bucket key.

    Verification is twofold: the local file passes the artifact's pinned
    size/SHA-256 checks first, and the PUT's streamed SHA-256 must match
    the local digest. One bad artifact never stops the rest; a mid-stream
    read error is that artifact's failure, counted and reported. An
    ``.onnx`` artifact's external-data sidecar (``<name>.data``, e.g. the
    exported ``asd.onnx.data``) uploads beside it when present: ONNX
    Runtime resolves external data beside the model file.
    """

    result = UploadResult()
    for artifact in artifacts:
        path = Path(models_dir) / artifact.relative_path
        key = f"models/{artifact.relative_path.as_posix()}"
        if not path.is_file():
            result.skipped_missing += 1
            continue
        try:
            _verify(artifact, path)
        except RuntimeError:
            result.record_failure(key, "local verification failed")
            continue
        ok, reason = await _upload_one(store, path, key)
        if not ok:
            result.record_failure(key, reason)
            continue
        result.uploaded += 1
        if path.suffix == ".onnx":
            sidecar = path.with_name(path.name + ".data")
            if sidecar.is_file():
                sidecar_key = f"{key}.data"
                ok, reason = await _upload_one(store, sidecar, sidecar_key)
                if ok:
                    result.uploaded += 1
                else:
                    result.record_failure(sidecar_key, reason)
    return result


def _download_to_destination(
    artifact: ModelArtifact, destination: Path, *, timeout_s: float
) -> None:
    """Download ``artifact`` into ``destination``.

    Archive artifacts are verified against their archive pin before
    extraction; the destination (member) pin is the caller's `_verify`.
    """

    if artifact.url is None:  # caller checked; defensive for direct reuse
        raise RuntimeError(f"{artifact.name} is a local/manual artifact and is never downloaded")
    download_size = (
        artifact.archive_size_bytes
        if artifact.archive_member_suffix is not None
        else artifact.size_bytes
    )
    max_bytes = (download_size + _DOWNLOAD_SLACK_BYTES) if download_size is not None else None
    with tempfile.TemporaryDirectory(prefix="dossier-model-") as tmp:
        partial = _download(
            artifact.url,
            Path(tmp) / destination.name,
            timeout_s=timeout_s,
            max_bytes=max_bytes,
        )
        if artifact.archive_member_suffix is not None:
            _verify_archive(artifact, partial)
            _extract_member(partial, destination, artifact.archive_member_suffix)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(partial, destination)


def fetch(
    artifact: ModelArtifact,
    models_dir: Path,
    *,
    force: bool = False,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> str:
    """Ensure one artifact exists. Returns ``present`` or ``downloaded``."""

    if artifact.url is None:
        raise RuntimeError(f"{artifact.name} is a local/manual artifact and is never downloaded")
    destination = models_dir / artifact.relative_path
    if destination.is_file() and not force:
        _verify(artifact, destination)
        return "present"

    _download_to_destination(artifact, destination, timeout_s=timeout_s)
    _verify(artifact, destination)
    return "downloaded"


def _copy_bundled(artifact: ModelArtifact, destination: Path, bundled_dir: Path) -> bool:
    """Copy a manual artifact (and its ``.data`` sidecar) from the bundle."""

    source = bundled_dir / artifact.relative_path
    if not source.is_file():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    bundled_sidecar = source.with_name(source.name + ".data")
    if bundled_sidecar.is_file():
        shutil.copyfile(bundled_sidecar, destination.with_name(destination.name + ".data"))
    return True


def _manual_missing_error(artifact: ModelArtifact) -> ModelDownloadError:
    hint = artifact.manual_hint or "provide the file locally"
    return ModelDownloadError(
        "verify_failed",
        f"{artifact.name}: no usable local or bundled copy; {hint}",
    )


def _ensure_local(
    artifact: ModelArtifact,
    models_dir: Path,
    *,
    force: bool,
    timeout_s: float,
    bundled_dir: Path,
) -> str:
    """Ensure ``artifact`` exists locally and matches its pin.

    Returns ``present`` / ``downloaded`` / ``copied``. Raises
    :class:`ModelDownloadError` secret-free: network/download problems are
    ``download_failed``; pin mismatches are ``verify_failed``.
    """

    destination = models_dir / artifact.relative_path
    if destination.is_file() and not force:
        try:
            _verify(artifact, destination)
            return "present"
        except RuntimeError:
            if artifact.url is not None:
                pass  # fall through and re-download over the invalid copy
            else:
                if _copy_bundled(artifact, destination, bundled_dir):
                    try:
                        _verify(artifact, destination)
                        return "copied"
                    except RuntimeError as exc:
                        raise ModelDownloadError("verify_failed", str(exc)) from None
                raise _manual_missing_error(artifact) from None

    if artifact.url is None:
        if _copy_bundled(artifact, destination, bundled_dir):
            try:
                _verify(artifact, destination)
            except RuntimeError as exc:
                raise ModelDownloadError("verify_failed", str(exc)) from None
            return "copied"
        raise _manual_missing_error(artifact)

    try:
        _download_to_destination(artifact, destination, timeout_s=timeout_s)
    except ModelDownloadError:
        raise
    except Exception:  # noqa: BLE001 - mapped secret-free below
        raise ModelDownloadError("download_failed", f"{artifact.name}: download failed") from None
    try:
        _verify(artifact, destination)
    except RuntimeError as exc:
        raise ModelDownloadError("verify_failed", str(exc)) from None
    return "downloaded"


@dataclass(slots=True)
class DownloadResult:
    """Outcome of :func:`download_and_upload_models` (counts only)."""

    total: int = 0
    downloaded: int = 0
    present: int = 0
    copied: int = 0
    uploaded: int = 0
    skipped_existing: int = 0


async def _remote_sha256(store: ObjectStore, key: str) -> str | None:
    """Stream a stored object and return its hex sha256, or None if unreadable."""

    try:
        streamed = await store.get_stream(key)
    except Exception:  # noqa: BLE001 - unreadable remote means cannot verify
        return None
    digest = hashlib.sha256()
    try:
        async with reading(streamed) as handle:
            while True:
                chunk = await anyio.to_thread.run_sync(read_up_to, handle, CHUNK_SIZE)
                if not chunk:
                    break
                digest.update(chunk)
    except Exception:  # noqa: BLE001 - cannot verify digest
        return None
    return digest.hexdigest()


async def _put_unless_present(
    store: ObjectStore,
    path: Path,
    key: str,
    label: str,
    *,
    expected_sha256: str | None = None,
) -> bool:
    """PUT ``path`` unless the bucket already holds a digest-verified copy.

    A same-size HEAD is only a fast precondition; when a remote object exists
    at the expected size its content is streamed and hashed and the upload is
    skipped only when the digest matches ``expected_sha256`` (defaulting to the
    local file's sha256). A digest mismatch or an unreadable remote object is
    treated as unverifiable and replaced. HEAD/PUT/storage read failures map to
    ``upload_failed`` (secret-free).
    """

    try:
        size = path.stat().st_size
        head = await store.head(key)
    except StorageError:
        raise ModelDownloadError(
            "upload_failed", f"{label}: object storage operation failed"
        ) from None
    except OSError:
        raise ModelDownloadError("upload_failed", f"{label}: local read failed") from None
    if head is not None and head.size_bytes == size:
        expected = expected_sha256
        if expected is None:
            try:
                expected = await anyio.to_thread.run_sync(partial(_sha256, path))
            except OSError:
                raise ModelDownloadError("upload_failed", f"{label}: local read failed") from None
        remote_sha = await _remote_sha256(store, key)
        if remote_sha is not None and remote_sha == expected:
            return False
        # mismatch or cannot verify -> upload/replace
    ok, reason = await _upload_one(store, path, key)
    if not ok:
        raise ModelDownloadError("upload_failed", f"{label}: upload failed ({reason})") from None
    return True


async def download_and_upload_models(
    store: ObjectStore | None,
    models_dir: Path | str,
    progress: ProgressCallback | None = None,
    *,
    artifacts: tuple[ModelArtifact, ...] = ARTIFACTS,
    force: bool = False,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    bundled_dir: Path | None = None,
) -> DownloadResult:
    """Ensure every artifact locally, verify its pin, and upload it.

    Per artifact: a present+verified local file skips the download; URL
    artifacts download (via the module-level ``_download`` seam) to a temp
    path, are verified, then moved into place; manual artifacts copy the
    bundled in-repo assets. The verified file uploads to ``models/<rel>``
    unless a bucket HEAD already reports an equal size; an ``.onnx``
    artifact's ``.data`` sidecar uploads likewise when present locally.
    ``progress(done, total, current_name)`` fires after each artifact.
    The first failure aborts with :class:`ModelDownloadError`.
    """

    if store is None:
        raise ModelDownloadError("not_configured", "object storage is not configured")
    models_path = Path(models_dir)
    bundled = Path(bundled_dir) if bundled_dir is not None else BUNDLED_MODEL_ASSETS_DIR
    result = DownloadResult(total=len(artifacts))
    for done, artifact in enumerate(artifacts, start=1):
        status = await anyio.to_thread.run_sync(
            partial(
                _ensure_local,
                artifact,
                models_path,
                force=force,
                timeout_s=timeout_s,
                bundled_dir=bundled,
            )
        )
        if status == "downloaded":
            result.downloaded += 1
        elif status == "copied":
            result.copied += 1
        else:
            result.present += 1

        destination = models_path / artifact.relative_path
        key = f"models/{artifact.relative_path.as_posix()}"
        if await _put_unless_present(
            store, destination, key, artifact.name, expected_sha256=artifact.sha256
        ):
            result.uploaded += 1
        else:
            result.skipped_existing += 1
        if destination.suffix == ".onnx":
            sidecar = destination.with_name(destination.name + ".data")
            if sidecar.is_file():
                if await _put_unless_present(store, sidecar, f"{key}.data", artifact.name):
                    result.uploaded += 1
                else:
                    result.skipped_existing += 1

        if progress is not None:
            outcome = progress(done, result.total, artifact.name)
            if inspect.isawaitable(outcome):
                await outcome
    return result


__all__ = [
    "ARTIFACTS",
    "BUNDLED_MODEL_ASSETS_DIR",
    "DownloadResult",
    "ModelArtifact",
    "ModelDownloadError",
    "ProgressCallback",
    "UploadResult",
    "_download",
    "_sha256",
    "_upload_one",
    "_verify",
    "_verify_archive",
    "download_and_upload_models",
    "fetch",
    "missing_artifacts",
    "upload_artifacts",
]
