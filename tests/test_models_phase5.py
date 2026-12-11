"""Phase 5 models: download cache, fetch upload, Pensieve row resolution."""

from __future__ import annotations

import hashlib
import io
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

import pytest

from app.config import Settings
from app.core.exceptions import StorageError
from app.repositories.unit_of_work import UnitOfWork
from app.services.paths import pensieve_file_key
from app.services.pensieve import PensieveExportService, export_directory
from app.storage.base import (
    ObjectEntry,
    ObjectHead,
    PutResult,
    StorageCapabilities,
    StreamedObject,
)
from app.storage.models import (
    ModelDownloadCache,
    ensure_configured_models,
)
from tests.test_pensieve import _model, _person, _show

_CAPS = StorageCapabilities(
    conditional_put=True, multipart=True, server_side_copy=True, range_get=True, listing=True
)


class FakeModelStore:
    """Minimal in-memory ObjectStore for model artifacts."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    @property
    def capabilities(self) -> StorageCapabilities:
        return _CAPS

    def put(self, key: str, body: bytes) -> None:
        self.objects[key] = body

    async def head(self, key: str) -> ObjectHead | None:
        data = self.objects.get(key)
        if data is None:
            return None
        return ObjectHead(key=key, size_bytes=len(data), last_modified=datetime.now(UTC))

    async def get_stream(self, key: str) -> StreamedObject:
        data = self.objects[key]
        return StreamedObject(
            stream=io.BytesIO(data), size_bytes=len(data), total_size=len(data)
        )

    async def get_range(
        self, key: str, start: int, end: int | None = None
    ) -> StreamedObject:
        raise StorageError("object storage operation failed")

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        data = stream.read()
        self.objects[key] = data
        return PutResult(
            key=key, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)
        )

    async def put_conditional(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        return await self.put_stream(key, stream, size_hint=size_hint)

    async def list_objects(
        self, prefix: str = "", *, delimiter: str | None = None
    ) -> AsyncIterator[ObjectEntry]:
        for key in sorted(self.objects):
            if key.startswith(prefix):
                yield ObjectEntry(
                    key=key,
                    size_bytes=len(self.objects[key]),
                    last_modified=datetime.now(UTC),
                )

    async def delete(self, key: str) -> None:
        self.objects.pop(key, None)

    async def copy(self, source_key: str, destination_key: str) -> ObjectHead:
        self.objects[destination_key] = self.objects[source_key]
        head = await self.head(destination_key)
        assert head is not None
        return head


@pytest.fixture
def store() -> FakeModelStore:
    return FakeModelStore()


# The configured-model set a default Settings must materialize, pinned
# independently of ``configured_model_relatives``: if a default model path
# changes, this list (and the seeded bucket objects) must change with it in
# the same commit, instead of the test silently following the code.
EXPECTED_MODEL_FILES = (
    "face_detection_yunet_2023mar.onnx",
    "sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
    "3dspeaker_speech_eres2net_sv_zh-cn_16k-common.onnx",
    "asd.onnx",
    "face_recognition_sface_2021dec.onnx",
    "sherpa-onnx-whisper-small/small-encoder.int8.onnx",
    "sherpa-onnx-whisper-small/small-decoder.int8.onnx",
    "sherpa-onnx-whisper-small/small-tokens.txt",
)
EXPECTED_MODEL_TREES = (
    "faster-whisper-large-v3-turbo-ct2",
    "faster-whisper-large-v3-turbo-ct2-he",
)


def _seed_models(
    store: FakeModelStore, files: tuple[str, ...], trees: tuple[str, ...]
) -> None:
    for relative in files:
        store.put(f"models/{relative}", f"bytes:{relative}".encode())
    for relative in trees:
        store.put(f"models/{relative}/model.bin", b"snapshot-main")
        store.put(f"models/{relative}/config.json", b"{}")


async def test_ensure_configured_models_materializes_files_and_trees(
    tmp_path: Path, store: FakeModelStore
) -> None:
    config = Settings(_env_file=None, models_dir=tmp_path / "models")
    _seed_models(store, EXPECTED_MODEL_FILES, EXPECTED_MODEL_TREES)

    paths = await ensure_configured_models(store, config)

    for relative in EXPECTED_MODEL_FILES:
        local = tmp_path / "models" / relative
        assert local.is_file()
        assert local.read_bytes() == f"bytes:{relative}".encode()
    for relative in EXPECTED_MODEL_TREES:
        assert (tmp_path / "models" / relative / "model.bin").read_bytes() == b"snapshot-main"
        assert (tmp_path / "models" / relative / "config.json").is_file()
    # The returned paths are exactly the pinned set (files plus each tree's
    # two seeded objects), regardless of duplicate configured settings such
    # as diarization-embedding/voice sharing one file.
    expected_paths = set(EXPECTED_MODEL_FILES) | {
        f"{tree}/{name}" for tree in EXPECTED_MODEL_TREES for name in ("model.bin", "config.json")
    }
    models_root = (tmp_path / "models").resolve()
    assert {path.resolve().relative_to(models_root).as_posix() for path in paths} == expected_paths

    # Second run validates the cache by HEAD instead of refilling blindly.
    again = await ensure_configured_models(store, config)
    assert len(again) == len(paths)


async def test_ensure_skips_paths_outside_models_dir(
    tmp_path: Path, store: FakeModelStore
) -> None:
    outside = tmp_path / "host-only" / "face.onnx"
    config = Settings(
        _env_file=None,
        models_dir=tmp_path / "models",
        face_model_path=outside,
    )
    # Every pinned file except the face detector (now configured outside the
    # models dir, so it must not be fetched into it either).
    _seed_models(
        store,
        tuple(name for name in EXPECTED_MODEL_FILES if name != "face_detection_yunet_2023mar.onnx"),
        EXPECTED_MODEL_TREES,
    )

    await ensure_configured_models(store, config)

    assert not outside.exists()
    assert not (tmp_path / "models" / "face_detection_yunet_2023mar.onnx").exists()
    assert (tmp_path / "models" / "asd.onnx").is_file()


async def test_materialize_file_verifies_expected_sha256(
    tmp_path: Path, store: FakeModelStore
) -> None:
    store.put("models/voice.onnx", b"real-bytes")
    cache = ModelDownloadCache(tmp_path / "models", max_bytes=1024 * 1024)

    path = await cache.materialize_file(store, "voice.onnx")
    assert path.read_bytes() == b"real-bytes"

    wrong = hashlib.sha256(b"other").hexdigest()
    with pytest.raises(StorageError):
        await cache.materialize_file(store, "voice.onnx", expect_sha256=wrong)


async def test_materialize_file_fetches_onnx_external_data_sidecar(
    tmp_path: Path, store: FakeModelStore
) -> None:
    store.put("models/asd.onnx", b"graph-bytes")
    store.put("models/asd.onnx.data", b"weight-bytes")
    cache = ModelDownloadCache(tmp_path / "models", max_bytes=1024 * 1024)

    path = await cache.materialize_file(store, "asd.onnx")

    assert path.read_bytes() == b"graph-bytes"
    assert (tmp_path / "models" / "asd.onnx.data").read_bytes() == b"weight-bytes"


async def test_materialize_tree_missing_snapshot_fails_closed(
    tmp_path: Path, store: FakeModelStore
) -> None:
    cache = ModelDownloadCache(tmp_path / "models", max_bytes=1024 * 1024)
    with pytest.raises(StorageError):
        await cache.materialize_tree(store, "faster-whisper-large-v3-turbo-ct2")


async def test_fetch_upload_round_trip_with_hash_verification(
    tmp_path: Path, store: FakeModelStore
) -> None:
    from tools.fetch_models import ARTIFACTS, upload_artifacts

    yunet = next(a for a in ARTIFACTS if a.name == "YuNet face detector")
    sface = next(a for a in ARTIFACTS if a.name == "SFace face recognition")
    models_dir = tmp_path / "models"
    (models_dir / yunet.relative_path).parent.mkdir(parents=True, exist_ok=True)
    (models_dir / yunet.relative_path).write_bytes(b"yunet-bytes")
    (models_dir / sface.relative_path).write_bytes(b"wrong-bytes")  # pinned sha fails

    result = await upload_artifacts(store, models_dir, artifacts=(yunet, sface))

    assert result.uploaded == 1
    assert result.failed == 1
    key = f"models/{yunet.relative_path.as_posix()}"
    assert store.objects[key] == b"yunet-bytes"
    assert result.failures == [(f"models/{sface.relative_path.as_posix()}", "local verification failed")]


async def test_fetch_upload_includes_onnx_external_data_sidecar(
    tmp_path: Path, store: FakeModelStore
) -> None:
    from tools.fetch_models import ModelArtifact, upload_artifacts

    fake = ModelArtifact(
        name="Fake ONNX", url=None, relative_path=Path("fake.onnx")
    )
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "fake.onnx").write_bytes(b"graph-bytes")
    (models_dir / "fake.onnx.data").write_bytes(b"weight-bytes")

    result = await upload_artifacts(store, models_dir, artifacts=(fake,))

    assert result.uploaded == 2
    assert result.failed == 0
    assert store.objects["models/fake.onnx"] == b"graph-bytes"
    assert store.objects["models/fake.onnx.data"] == b"weight-bytes"


async def test_pensieve_resolves_bucket_relative_model_row(
    uow: UnitOfWork, tmp_path: Path, store: FakeModelStore
) -> None:
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    await _model(uow, "voice", name=f"bucket-voice-{uuid4().hex[:8]}", path="voice.onnx")
    store.put("models/voice.onnx", b"bucket-weight-bytes")

    service = PensieveExportService(
        uow,
        exports_dir=tmp_path / "exports",
        models_dir=tmp_path / "models",
        exports_store=store,
        models_store=store,
    )
    manifest = await service.export(show.id)

    assert manifest.generation is not None
    slug = export_directory(tmp_path / "exports", show.name).name
    weight_key = pensieve_file_key(slug, manifest.generation, "weights/voice.onnx")
    assert store.objects[weight_key] == b"bucket-weight-bytes"
    assert not [w for w in manifest.warnings if "voice.onnx was not written" in w]


async def test_pensieve_bucket_wins_over_stale_local_cache(
    uow: UnitOfWork, tmp_path: Path, store: FakeModelStore
) -> None:
    """A newer bucket artifact (just trained) beats a stale local copy."""
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "voice.onnx").write_bytes(b"stale-old-bytes")
    fresh_sha = hashlib.sha256(b"fresh-trained-bytes").hexdigest()
    await _model(
        uow,
        "voice",
        name=f"fresh-voice-{uuid4().hex[:8]}",
        path="voice.onnx",
        metrics={"sha256": fresh_sha},
    )
    store.put("models/voice.onnx", b"fresh-trained-bytes")

    service = PensieveExportService(
        uow,
        exports_dir=tmp_path / "exports",
        models_dir=models_dir,
        exports_store=store,
        models_store=store,
    )
    manifest = await service.export(show.id)

    assert manifest.generation is not None
    slug = export_directory(tmp_path / "exports", show.name).name
    weight_key = pensieve_file_key(slug, manifest.generation, "weights/voice.onnx")
    assert store.objects[weight_key] == b"fresh-trained-bytes"


async def test_pensieve_absolute_legacy_row_still_resolves_locally(
    uow: UnitOfWork, tmp_path: Path, store: FakeModelStore
) -> None:
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    host_file = tmp_path / "host" / "voice.onnx"
    host_file.parent.mkdir(parents=True)
    host_file.write_bytes(b"host-weight-bytes")
    await _model(
        uow, "voice", name=f"host-voice-{uuid4().hex[:8]}", path=str(host_file)
    )
    # Bucket is empty: an absolute row must never be looked up there.
    service = PensieveExportService(
        uow,
        exports_dir=tmp_path / "exports",
        models_dir=tmp_path / "models",
        exports_store=store,
        models_store=store,
    )
    manifest = await service.export(show.id)

    assert manifest.generation is not None
    slug = export_directory(tmp_path / "exports", show.name).name
    weight_key = pensieve_file_key(slug, manifest.generation, "weights/voice.onnx")
    assert store.objects[weight_key] == b"host-weight-bytes"
