"""Download the public detection/embedding artifacts into ``models_dir``.

The artifacts are not committed and tests never call this tool. Run it by hand
on a machine with network access:

    uv run python tools/fetch_models.py
    uv run python tools/fetch_models.py --force
    uv run python tools/fetch_models.py --models-dir /data/models

The ASD artifact has no download URL: it is a pinned local export of the
vendored MIT Light-ASD checkpoint (``--check`` prints the export command when
it is absent). ArcFace weights are non-commercial and never downloaded here;
SFace (OpenCV Zoo, Apache-2.0) is the bundled face-identity artifact. The two
faster-whisper speech snapshots (MIT multilingual default, Apache-2.0 Hebrew
fine-tune) and the sherpa-onnx whisper fallback triple are plain pinned
files; ``--check`` reports each one missing or invalid.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from app.config import (
    ASD_MODEL_FILENAME,
    ASR_HEBREW_MODEL_DIRNAME,
    ASR_MODEL_DIRNAME,
    DIARIZATION_EMBEDDING_FILENAME,
    DIARIZATION_SEGMENTATION_FILENAME,
    SFACE_MODEL_FILENAME,
    SHERPA_WHISPER_DECODER_FILENAME,
    SHERPA_WHISPER_ENCODER_FILENAME,
    SHERPA_WHISPER_TOKENS_FILENAME,
    YUNET_MODEL_FILENAME,
    settings,
)

_DEFAULT_TIMEOUT_S = 300.0
_USER_AGENT = "dossier-fetch-models/0.1"


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    name: str
    # ``None`` marks a local/manual artifact: it is never downloaded.
    url: str | None
    relative_path: Path
    # Fill these in when a release is pinned; unknown values are skipped.
    sha256: str | None = None
    size_bytes: int | None = None
    # For tar archives, copy the member whose path ends with this suffix.
    archive_member_suffix: str | None = None
    # Printed by --check when a manual artifact is absent.
    manual_hint: str | None = None


def _asr_artifacts() -> tuple[ModelArtifact, ...]:
    """The pinned speech-recognition snapshots, five plain files each.

    Both faster-whisper snapshots are CTranslate2 conversions of Whisper
    large-v3-turbo. The default (``deepdml``, MIT) is multilingual; the Hebrew
    snapshot (``ivrit-ai``, Apache-2.0) is the fine-tune a Hebrew show selects.
    ``tokenizer.json`` and ``vocabulary.json`` are byte-identical in both. The
    sherpa-onnx fallback triple is size-pinned only (its hashes are not
    recorded here).
    """

    snapshots = (
        (
            "faster-whisper large-v3-turbo",
            "deepdml/faster-whisper-large-v3-turbo-ct2",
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
    for label, repo, dirname, files in snapshots:
        for filename, (size_bytes, sha256) in files.items():
            artifacts.append(
                ModelArtifact(
                    name=f"{label} {filename}",
                    url=f"https://huggingface.co/{repo}/resolve/main/{filename}",
                    relative_path=Path(dirname) / filename,
                    sha256=sha256,
                    size_bytes=size_bytes,
                )
            )
    sherpa_files = (
        ("encoder", SHERPA_WHISPER_ENCODER_FILENAME, 112_442_483),
        ("decoder", SHERPA_WHISPER_DECODER_FILENAME, 262_226_114),
        ("tokens", SHERPA_WHISPER_TOKENS_FILENAME, 816_730),
    )
    for label, relative, size_bytes in sherpa_files:
        artifacts.append(
            ModelArtifact(
                name=f"sherpa-onnx whisper small {label}",
                url=(
                    "https://huggingface.co/csukuangfj/"
                    f"sherpa-onnx-whisper-small/resolve/main/{Path(relative).name}"
                ),
                relative_path=Path(relative),
                size_bytes=size_bytes,
            )
        )
    return tuple(artifacts)



ARTIFACTS: tuple[ModelArtifact, ...] = (
    ModelArtifact(
        name="YuNet face detector",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            f"face_detection_yunet/{YUNET_MODEL_FILENAME}"
        ),
        relative_path=Path(YUNET_MODEL_FILENAME),
    ),
    ModelArtifact(
        name="sherpa-onnx pyannote segmentation",
        url=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-segmentation-models/"
            "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
        ),
        relative_path=Path(DIARIZATION_SEGMENTATION_FILENAME),
        archive_member_suffix="/model.onnx",
    ),
    ModelArtifact(
        name="ERes2Net speaker embeddings",
        url=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
            "speaker-recongition-models/"  # upstream spells it this way
            f"{DIARIZATION_EMBEDDING_FILENAME}"
        ),
        relative_path=Path(DIARIZATION_EMBEDDING_FILENAME),
    ),
    ModelArtifact(
        name="SFace face recognition",
        url=(
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/"
            f"{SFACE_MODEL_FILENAME}"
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
    *_asr_artifacts(),
)


def missing_artifacts(models_dir: Path) -> list[ModelArtifact]:
    return [
        artifact
        for artifact in ARTIFACTS
        if not (models_dir / artifact.relative_path).is_file()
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
            f"{artifact.name}: expected {artifact.size_bytes} bytes, "
            f"got {path.stat().st_size}"
        )
    if artifact.sha256 is not None and _sha256(path) != artifact.sha256:
        raise RuntimeError(f"{artifact.name}: sha256 does not match the pinned value")


def _download(url: str, destination: Path, *, timeout_s: float) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with (
        urllib.request.urlopen(request, timeout=timeout_s) as response,
        partial.open("wb") as handle,
    ):
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    return partial


def _extract_member(archive: Path, destination: Path, suffix: str) -> None:
    with tarfile.open(archive, "r:bz2") as bundle:
        members = [
            member
            for member in bundle.getmembers()
            if member.isfile() and member.name.replace("\\", "/").endswith(suffix)
        ]
        if len(members) != 1:
            raise RuntimeError(
                f"expected exactly one *{suffix} member in {archive.name}, "
                f"found {len(members)}"
            )
        source = bundle.extractfile(members[0])
        if source is None:
            raise RuntimeError(f"cannot read {members[0].name} from {archive.name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source, destination.open("wb") as handle:
            shutil.copyfileobj(source, handle, length=1024 * 1024)


def fetch(
    artifact: ModelArtifact,
    models_dir: Path,
    *,
    force: bool = False,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> str:
    """Ensure one artifact exists. Returns ``present`` or ``downloaded``."""

    if artifact.url is None:
        raise RuntimeError(
            f"{artifact.name} is a local/manual artifact and is never downloaded"
        )
    destination = models_dir / artifact.relative_path
    if destination.is_file() and not force:
        _verify(artifact, destination)
        return "present"

    with tempfile.TemporaryDirectory(prefix="dossier-model-") as tmp:
        partial = _download(artifact.url, Path(tmp) / destination.name, timeout_s=timeout_s)
        if artifact.archive_member_suffix is not None:
            _extract_member(partial, destination, artifact.archive_member_suffix)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(partial, destination)
    _verify(artifact, destination)
    return "downloaded"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/fetch_models.py")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=settings.models_dir,
        help="destination directory (default: DOSSIER_MODELS_DIR)",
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
    args = parser.parse_args(argv)

    models_dir: Path = args.models_dir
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

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
