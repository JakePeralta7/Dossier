"""Phase 5 models: download cache, fetch upload, RosterExportBundle row resolution."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from uuid import uuid4

import pytest

from app.config import Settings
from app.core.exceptions import StorageError
from app.repositories.unit_of_work import UnitOfWork
from app.services.paths import roster_bundle_file_key
from app.services.roster_export import RosterExportBundleService
from app.services.roster_export_bundle import export_directory
from app.storage.models import (
    ModelDownloadCache,
    ensure_configured_models,
)
from tests.fakes import FakeObjectStore
from tests.test_roster_export_bundle import _model, _person, _show


@pytest.fixture
def store() -> FakeObjectStore:
    return FakeObjectStore()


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


def _seed_models(store: FakeObjectStore, files: tuple[str, ...], trees: tuple[str, ...]) -> None:
    for relative in files:
        store.put(f"models/{relative}", f"bytes:{relative}".encode())
    for relative in trees:
        store.put(f"models/{relative}/model.bin", b"snapshot-main")
        store.put(f"models/{relative}/config.json", b"{}")


async def test_ensure_configured_models_materializes_files_and_trees(
    tmp_path: Path, store: FakeObjectStore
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
    tmp_path: Path, store: FakeObjectStore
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
    tmp_path: Path, store: FakeObjectStore
) -> None:
    store.put("models/voice.onnx", b"real-bytes")
    cache = ModelDownloadCache(tmp_path / "models", max_bytes=1024 * 1024)

    path = await cache.materialize_file(store, "voice.onnx")
    assert path.read_bytes() == b"real-bytes"

    wrong = hashlib.sha256(b"other").hexdigest()
    with pytest.raises(StorageError):
        await cache.materialize_file(store, "voice.onnx", expect_sha256=wrong)


async def test_materialize_file_fetches_onnx_external_data_sidecar(
    tmp_path: Path, store: FakeObjectStore
) -> None:
    store.put("models/asd.onnx", b"graph-bytes")
    store.put("models/asd.onnx.data", b"weight-bytes")
    cache = ModelDownloadCache(tmp_path / "models", max_bytes=1024 * 1024)

    path = await cache.materialize_file(store, "asd.onnx")

    assert path.read_bytes() == b"graph-bytes"
    assert (tmp_path / "models" / "asd.onnx.data").read_bytes() == b"weight-bytes"


async def test_materialize_tree_missing_snapshot_fails_closed(
    tmp_path: Path, store: FakeObjectStore
) -> None:
    cache = ModelDownloadCache(tmp_path / "models", max_bytes=1024 * 1024)
    with pytest.raises(StorageError):
        await cache.materialize_tree(store, "faster-whisper-large-v3-turbo-ct2")


async def test_fetch_upload_round_trip_with_hash_verification(
    tmp_path: Path, store: FakeObjectStore
) -> None:
    from dataclasses import replace

    from tools.fetch_models import ARTIFACTS, upload_artifacts

    yunet = next(a for a in ARTIFACTS if a.name == "YuNet face detector")
    # The catalog YuNet artifact is sha256/size pinned, so pin the synthetic
    # local bytes here; SFace keeps its real pin and its wrong bytes fail.
    yunet = replace(
        yunet,
        sha256=hashlib.sha256(b"yunet-bytes").hexdigest(),
        size_bytes=len(b"yunet-bytes"),
    )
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
    assert result.failures == [
        (f"models/{sface.relative_path.as_posix()}", "local verification failed")
    ]


async def test_fetch_upload_includes_onnx_external_data_sidecar(
    tmp_path: Path, store: FakeObjectStore
) -> None:
    from tools.fetch_models import ModelArtifact, upload_artifacts

    fake = ModelArtifact(name="Fake ONNX", url=None, relative_path=Path("fake.onnx"))
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "fake.onnx").write_bytes(b"graph-bytes")
    (models_dir / "fake.onnx.data").write_bytes(b"weight-bytes")

    result = await upload_artifacts(store, models_dir, artifacts=(fake,))

    assert result.uploaded == 2
    assert result.failed == 0
    assert store.objects["models/fake.onnx"] == b"graph-bytes"
    assert store.objects["models/fake.onnx.data"] == b"weight-bytes"


async def test_roster_export_bundle_resolves_bucket_relative_model_row(
    uow: UnitOfWork, tmp_path: Path, store: FakeObjectStore
) -> None:
    """Behavior: roster export resolves bucket-relative model rows from object store.
    Failure: bucket-stored model weights are missed and bundle export loses the weight file.
    """
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    await _model(uow, "voice", name=f"bucket-voice-{uuid4().hex[:8]}", path="voice.onnx")
    store.put("models/voice.onnx", b"bucket-weight-bytes")

    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        models_dir=tmp_path / "models",
        exports_store=store,
        models_store=store,
    )
    manifest = await service.export(show.id)

    assert manifest.generation is not None
    slug = export_directory(tmp_path / "exports", show.name).name
    weight_key = roster_bundle_file_key(slug, manifest.generation, "weights/voice.onnx")
    assert store.objects[weight_key] == b"bucket-weight-bytes"
    assert not [w for w in manifest.warnings if "voice.onnx was not written" in w]


async def test_roster_export_bundle_bucket_wins_over_stale_local_cache(
    uow: UnitOfWork, tmp_path: Path, store: FakeObjectStore
) -> None:
    """Behavior: roster export prefers fresh bucket model artifact over stale local cache.
    Failure: export packages an outdated local model instead of the trained bucket artifact.
    """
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

    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        models_dir=models_dir,
        exports_store=store,
        models_store=store,
    )
    manifest = await service.export(show.id)

    assert manifest.generation is not None
    slug = export_directory(tmp_path / "exports", show.name).name
    weight_key = roster_bundle_file_key(slug, manifest.generation, "weights/voice.onnx")
    assert store.objects[weight_key] == b"fresh-trained-bytes"


async def test_roster_export_bundle_absolute_legacy_row_still_resolves_locally(
    uow: UnitOfWork, tmp_path: Path, store: FakeObjectStore
) -> None:
    """Behavior: roster export resolves legacy absolute-path model rows from local filesystem.
    Failure: legacy configured model rows break export after bundle path refactor.
    """
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    models_dir = tmp_path / "models"
    host_file = models_dir / "legacy" / "voice.onnx"
    host_file.parent.mkdir(parents=True)
    host_file.write_bytes(b"host-weight-bytes")
    await _model(uow, "voice", name=f"host-voice-{uuid4().hex[:8]}", path=str(host_file))
    # Bucket is empty: an absolute row must never be looked up there.
    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        models_dir=models_dir,
        exports_store=store,
        models_store=store,
    )
    manifest = await service.export(show.id)

    assert manifest.generation is not None
    slug = export_directory(tmp_path / "exports", show.name).name
    weight_key = roster_bundle_file_key(slug, manifest.generation, "weights/voice.onnx")
    assert store.objects[weight_key] == b"host-weight-bytes"


async def test_roster_export_bundle_rejects_absolute_path_outside_models_dir(
    uow: UnitOfWork, tmp_path: Path, store: FakeObjectStore
) -> None:
    """Absolute DB paths outside the configured models root must not be copied."""
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    outside = tmp_path / "host" / "voice.onnx"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"host-weight-bytes")
    await _model(uow, "voice", name=f"host-voice-{uuid4().hex[:8]}", path=str(outside))

    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        models_dir=tmp_path / "models",
        exports_store=store,
        models_store=store,
    )
    manifest = await service.export(show.id)

    assert manifest.weights == ()
    assert any("was not written" in w for w in manifest.warnings)
    assert manifest.generation is not None
    slug = export_directory(tmp_path / "exports", show.name).name
    weight_key = roster_bundle_file_key(slug, manifest.generation, "weights/voice.onnx")
    assert weight_key not in store.objects


async def test_roster_export_bundle_absolute_path_verified_sha(
    uow: UnitOfWork, tmp_path: Path, store: FakeObjectStore
) -> None:
    """Absolute-path weights inside models root are accepted when SHA-256 matches."""
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    models_dir = tmp_path / "models"
    model_file = models_dir / "voice.onnx"
    model_file.parent.mkdir(parents=True)
    payload = b"verified-host-weight"
    model_file.write_bytes(payload)
    await _model(
        uow,
        "voice",
        name=f"host-voice-{uuid4().hex[:8]}",
        path=str(model_file),
        metrics={"sha256": hashlib.sha256(payload).hexdigest()},
    )

    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        models_dir=models_dir,
        exports_store=store,
        models_store=store,
    )
    manifest = await service.export(show.id)

    assert {w.kind for w in manifest.weights} == {"voice"}
    assert manifest.generation is not None
    slug = export_directory(tmp_path / "exports", show.name).name
    weight_key = roster_bundle_file_key(slug, manifest.generation, "weights/voice.onnx")
    assert store.objects[weight_key] == payload


async def test_roster_export_bundle_absolute_path_sha_mismatch_warns(
    uow: UnitOfWork, tmp_path: Path, store: FakeObjectStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Wrong SHA for an absolute-path model is rejected with warning, no export."""
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    models_dir = tmp_path / "models"
    model_file = models_dir / "voice.onnx"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"wrong-host-weight")
    await _model(
        uow,
        "voice",
        name=f"host-voice-{uuid4().hex[:8]}",
        path=str(model_file),
        metrics={"sha256": hashlib.sha256(b"expected").hexdigest()},
    )

    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        models_dir=models_dir,
        exports_store=store,
        models_store=store,
    )
    logging.getLogger("dossier.roster_export").disabled = False
    with caplog.at_level(logging.WARNING, logger="dossier.roster_export"):
        manifest = await service.export(show.id)

    assert manifest.weights == ()
    assert any("was not written" in w for w in manifest.warnings)
    assert any("sha256 mismatch" in r.getMessage().lower() for r in caplog.records)
    assert manifest.generation is not None
    slug = export_directory(tmp_path / "exports", show.name).name
    weight_key = roster_bundle_file_key(slug, manifest.generation, "weights/voice.onnx")
    assert weight_key not in store.objects


async def test_roster_export_bundle_download_sha_mismatch_warns_and_unlinks_temp(
    uow: UnitOfWork,
    tmp_path: Path,
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Streamed download SHA mismatch warns (redacted) and removes temp file."""
    show = await _show(uow)
    await _person(uow, show.id, "Dana", consent={"granted": True})
    payload = b"downloaded-weight"
    store.put("models/voice.onnx", payload)
    await _model(
        uow,
        "voice",
        name=f"bucket-voice-{uuid4().hex[:8]}",
        path="voice.onnx",
        metrics={"sha256": hashlib.sha256(b"expected-other").hexdigest()},
    )

    class _FailingCache:
        async def materialize_file(self, *args: object, **kwargs: object) -> Path:
            raise StorageError("cache miss forced")

    monkeypatch.setattr(
        "app.services.roster_export.shared_model_cache", lambda *_a, **_kw: _FailingCache()
    )
    service = RosterExportBundleService(
        uow,
        exports_dir=tmp_path / "exports",
        models_dir=tmp_path / "models",
        exports_store=store,
        models_store=store,
    )
    logging.getLogger("dossier.roster_export").disabled = False
    with caplog.at_level(logging.WARNING, logger="dossier.roster_export"):
        manifest = await service.export(show.id)

    assert manifest.weights == ()
    assert any("was not written" in w for w in manifest.warnings)
    assert any("sha256 mismatch" in r.getMessage().lower() for r in caplog.records)
    # temp file was unlinked immediately on mismatch
    assert not [p for p in service._temp_model_files if p.exists()]
