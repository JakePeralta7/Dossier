"""Cutover tooling (Phase 5): generalized roots, missing-root exit, and
per-object stream-failure accounting. Local adapter + fake s3 only."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO
from uuid import UUID, uuid4

import pytest

from app.config import Settings
from app.services.edit_projects import EditProjectService
from app.services.paths import export_marker_key, export_media_key, is_generation_id
from app.storage.base import (
    ObjectEntry,
    ObjectHead,
    PutResult,
    StorageCapabilities,
    StreamedObject,
)
from tests.fakes import FakeObjectStore

_CAPS = StorageCapabilities(
    conditional_put=True, multipart=True, server_side_copy=True, range_get=True, listing=True
)


class FakeCutoverStore:
    """Minimal store whose PUT can fail mid-stream for chosen keys."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.fail_put_keys: set[str] = set()
        self.fail_read_keys: set[str] = set()

    @property
    def capabilities(self) -> StorageCapabilities:
        return _CAPS

    async def head(self, key: str) -> ObjectHead | None:
        data = self.objects.get(key)
        if data is None:
            return None
        return ObjectHead(key=key, size_bytes=len(data), last_modified=datetime.now(UTC))

    async def get_stream(self, key: str) -> StreamedObject:
        data = self.objects[key]
        if key in self.fail_read_keys:
            class _Exploding(io.RawIOBase):
                def read(self, size: int = -1) -> bytes:
                    raise RuntimeError("stream exploded")

            return StreamedObject(stream=_Exploding(), size_bytes=len(data))  # type: ignore[arg-type]
        return StreamedObject(
            stream=io.BytesIO(data), size_bytes=len(data), total_size=len(data)
        )

    async def get_range(
        self, key: str, start: int, end: int | None = None
    ) -> StreamedObject:
        raise NotImplementedError

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        if key in self.fail_put_keys:
            stream.read(2)  # consume a little, then fail mid-stream
            raise RuntimeError("stream exploded")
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
                yield ObjectEntry(key=key, size_bytes=len(self.objects[key]))

    async def delete(self, key: str) -> None:
        self.objects.pop(key, None)

    async def copy(self, source_key: str, destination_key: str) -> ObjectHead:
        self.objects[destination_key] = self.objects[source_key]
        head = await self.head(destination_key)
        assert head is not None
        return head


def _valid_settings(tmp_path: Path, **overrides: object) -> Settings:
    secret = tmp_path / "secret.txt"
    secret.write_text("test-secret\n", encoding="utf-8")
    return Settings(
        _env_file=None,
        s3_endpoint_url="https://s3.example.test:9000",
        s3_bucket="bucket",
        s3_access_key_file=secret,
        s3_secret_key_file=secret,
        **overrides,  # type: ignore[arg-type]
    )


def test_missing_root_exits_nonzero_resources_tool(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tools.copy_resources_to_s3 import main

    config = _valid_settings(tmp_path, resources_dir=tmp_path / "missing")
    code = main([], config=config)

    assert code != 0
    assert "SECRET" not in capsys.readouterr().err.upper().replace("SECRET_KEY", "")


def test_missing_root_exits_nonzero_generalized_tool(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tools.copy_to_s3 import main

    config = _valid_settings(tmp_path, datasets_dir=tmp_path / "missing")
    assert main(["--root", "datasets"], config=config) == 2
    assert main(["--root", "datasets", "--check-config"], config=config) == 2
    err = capsys.readouterr().err
    assert "source root does not exist" in err


async def test_cutover_threads_resolved_addressing_style_to_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tools.copy_to_s3 as cutover_tool

    src = tmp_path / "datasets"
    src.mkdir()
    config = cutover_tool.cutover_config_from_settings(
        _valid_settings(
            tmp_path, datasets_dir=src, s3_addressing_style="virtual"
        ),
        "datasets",
    )
    assert config.addressing_style == "virtual"

    captured: dict[str, Any] = {}

    def fake_factory(**kwargs: Any) -> FakeCutoverStore:
        captured.update(kwargs)
        return FakeCutoverStore()

    monkeypatch.setattr(cutover_tool, "create_s3_object_store", fake_factory)
    assert await cutover_tool._run(config) == 0  # noqa: SLF001 - tool entry seam
    assert captured["addressing_style"] == "virtual"


async def test_copy_resources_threads_resolved_addressing_style_to_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tools.copy_resources_to_s3 as copy_tool

    src = tmp_path / "resources"
    src.mkdir()
    config = copy_tool.copy_config_from_settings(
        _valid_settings(tmp_path, resources_dir=src, s3_addressing_style="virtual")
    )
    assert config.addressing_style == "virtual"

    captured: dict[str, Any] = {}

    def fake_factory(**kwargs: Any) -> FakeCutoverStore:
        captured.update(kwargs)
        return FakeCutoverStore()

    monkeypatch.setattr(copy_tool, "create_s3_object_store", fake_factory)
    assert await copy_tool._run(config) == 0  # noqa: SLF001 - tool entry seam
    assert captured["addressing_style"] == "virtual"


async def test_stream_failure_is_per_object_accounting(tmp_path: Path) -> None:
    from tools.copy_resources_to_s3 import copy_resources, resource_files

    root = tmp_path / "resources"
    (root / "show/font/abc").mkdir(parents=True)
    (root / "show/font/abc/good.ttf").write_bytes(b"good")
    (root / "show/font/def").mkdir(parents=True)
    (root / "show/font/def/bad.ttf").write_bytes(b"bad-bytes")
    store = FakeCutoverStore()
    store.fail_put_keys = {"show/font/def/bad.ttf"}

    result = await copy_resources(store, resource_files(root))

    assert result.scanned == 2
    assert result.copied == 1
    assert result.failed == 1
    assert result.failures == [("show/font/def/bad.ttf", "stream read failed")]
    assert store.objects == {"show/font/abc/good.ttf": b"good"}


async def test_stored_stream_failure_is_per_object_accounting(tmp_path: Path) -> None:
    from tools.copy_resources_to_s3 import copy_resources, resource_files

    root = tmp_path / "resources"
    root.mkdir()
    (root / "one.ttf").write_bytes(b"one")
    (root / "two.ttf").write_bytes(b"two")
    store = FakeCutoverStore()
    store.objects["one.ttf"] = b"one"  # same size: verify path reads it back
    store.fail_read_keys = {"one.ttf"}

    result = await copy_resources(store, resource_files(root))

    assert result.failed == 1
    assert result.failures[0][0] == "one.ttf"
    assert result.copied == 1


async def test_generalized_datasets_copy_is_idempotent(tmp_path: Path) -> None:
    from tools.copy_resources_to_s3 import copy_resources
    from tools.copy_to_s3 import CutoverConfig, files_for_root

    src = tmp_path / "datasets"
    (src / "shows/s/ep/angles").mkdir(parents=True)
    (src / "shows/s/ep/angles/wide.mp4").write_bytes(b"video")
    (src / "shows/s/ep/episode.toml").write_bytes(b"toml")
    config = CutoverConfig(root="datasets", src_dir=src)
    files = files_for_root(config)
    assert [key for key, _ in files] == [
        "datasets/shows/s/ep/angles/wide.mp4",
        "datasets/shows/s/ep/episode.toml",
    ]

    store = FakeCutoverStore()
    first = await copy_resources(store, files)
    second = await copy_resources(store, files)

    assert first.copied == 2 and first.failed == 0
    assert second.copied == 0 and second.skipped_verified == 2
    assert store.objects["datasets/shows/s/ep/episode.toml"] == b"toml"


def test_unreadable_subtree_scan_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A subtree that cannot be listed fails the scan - never exit 0."""
    import os

    from tools.copy_resources_to_s3 import ScanError, resource_files
    from tools.copy_to_s3 import tree_files

    root = tmp_path / "datasets"
    (root / "locked").mkdir(parents=True)
    (root / "ok.txt").write_bytes(b"ok")
    real_scandir = os.scandir

    def flaky(path: str | Path = ".") -> Any:
        if str(path).endswith("locked"):
            raise PermissionError("denied")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", flaky)
    with pytest.raises(ScanError):
        tree_files(root)
    with pytest.raises(ScanError):
        resource_files(root)


def test_unreadable_subtree_main_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    import tools.copy_to_s3 as cutover

    root = tmp_path / "datasets"
    (root / "locked").mkdir(parents=True)
    (root / "ok.txt").write_bytes(b"ok")
    config = _valid_settings(tmp_path, datasets_dir=root)
    monkeypatch.setattr(
        cutover, "create_s3_object_store", lambda **_kw: FakeCutoverStore()
    )
    real_scandir = os.scandir

    def flaky(path: str | Path = ".") -> Any:
        if str(path).endswith("locked"):
            raise PermissionError("denied")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", flaky)
    assert cutover.main(["--root", "datasets"], config=config) == 1


async def test_generalized_copy_into_local_adapter(tmp_path: Path) -> None:
    """Round-trip into a fake bucket store (destination is always S3-shaped)."""

    from tools.copy_resources_to_s3 import copy_resources
    from tools.copy_to_s3 import CutoverConfig, files_for_root

    src = tmp_path / "models"
    (src / "faster-whisper-large-v3-turbo-ct2").mkdir(parents=True)
    (src / "faster-whisper-large-v3-turbo-ct2" / "model.bin").write_bytes(b"weights")
    (src / "asd.onnx").write_bytes(b"asd")
    store = FakeObjectStore()

    config = CutoverConfig(root="models", src_dir=src)
    result = await copy_resources(store, files_for_root(config))

    assert result.copied == 2 and result.failed == 0
    assert store.objects["models/asd.onnx"] == b"asd"
    again = await copy_resources(store, files_for_root(config))
    assert again.skipped_verified == 2


def _legacy_export_tree(tmp_path: Path, episode_id: UUID) -> tuple[Path, bytes, bytes]:
    """A local-mode export pair (media + generation-less sidecar)."""

    media = b"export-bytes"
    sidecar = {
        "version": 1,
        "episode_id": str(episode_id),
        "revision": 1,
        "name": "movie.mp4",
        "sha256": hashlib.sha256(media).hexdigest(),
        "size_bytes": len(media),
    }
    sidecar_bytes = (
        json.dumps(sidecar, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode()
    src = tmp_path / "exports"
    pair_dir = src / str(episode_id) / "1"
    pair_dir.mkdir(parents=True)
    (pair_dir / "movie.mp4").write_bytes(media)
    (pair_dir / "movie.mp4.json").write_bytes(sidecar_bytes)
    return src, media, sidecar_bytes


async def _resolve_through_s3_reader(store: FakeCutoverStore, episode_id: UUID) -> Any:
    service = EditProjectService(
        None,  # type: ignore[arg-type] - the store reader never touches the uow
        store=store,  # type: ignore[arg-type]
        exports_store=store,  # type: ignore[arg-type]
    )
    return await service._resolve_export_from_store(episode_id, 1, "movie.mp4")  # noqa: SLF001


async def test_exports_cutover_transforms_legacy_pair_and_is_idempotent(
    tmp_path: Path,
) -> None:
    from tools.copy_to_s3 import CutoverConfig, copy_root

    episode_id = uuid4()
    src, media, _sidecar_bytes = _legacy_export_tree(tmp_path, episode_id)
    store = FakeCutoverStore()
    config = CutoverConfig(root="exports", src_dir=src)

    first = await copy_root(store, config)

    assert first.failed == 0
    assert first.scanned == 2 and first.copied == 2
    marker_key = export_marker_key(episode_id, 1, "movie.mp4")
    marker = json.loads(store.objects[marker_key])
    assert is_generation_id(marker["generation"])
    media_key = export_media_key(episode_id, 1, "movie.mp4", marker["generation"])
    assert store.objects[media_key] == media
    assert f"exports/{episode_id}/1/movie.mp4" not in store.objects

    resolved = await _resolve_through_s3_reader(store, episode_id)
    assert resolved.key == media_key
    assert resolved.size_bytes == len(media)

    snapshot = dict(store.objects)
    second = await copy_root(store, config)
    assert second.failed == 0 and second.copied == 0
    assert second.skipped_verified == 2
    assert store.objects == snapshot  # same generation, never re-transformed


async def test_exports_cutover_repairs_preseeded_verbatim_pair(tmp_path: Path) -> None:
    """A bucket seeded by the old byte-for-byte tool transforms in place."""

    from tools.copy_to_s3 import CutoverConfig, copy_root

    episode_id = uuid4()
    src, media, sidecar_bytes = _legacy_export_tree(tmp_path, episode_id)
    store = FakeCutoverStore()
    store.objects[f"exports/{episode_id}/1/movie.mp4"] = media
    store.objects[export_marker_key(episode_id, 1, "movie.mp4")] = sidecar_bytes

    result = await copy_root(store, CutoverConfig(root="exports", src_dir=src))

    assert result.failed == 0
    marker = json.loads(store.objects[export_marker_key(episode_id, 1, "movie.mp4")])
    assert is_generation_id(marker["generation"])
    assert store.objects[
        export_media_key(episode_id, 1, "movie.mp4", marker["generation"])
    ] == media
    assert f"exports/{episode_id}/1/movie.mp4" not in store.objects
    resolved = await _resolve_through_s3_reader(store, episode_id)
    assert resolved.size_bytes == len(media)


async def test_exports_cutover_unpaired_media_fails_without_publishing(
    tmp_path: Path,
) -> None:
    from tools.copy_to_s3 import CutoverConfig, copy_root

    episode_id = uuid4()
    src = tmp_path / "exports"
    pair_dir = src / str(episode_id) / "1"
    pair_dir.mkdir(parents=True)
    (pair_dir / "movie.mp4").write_bytes(b"orphan")
    store = FakeCutoverStore()

    result = await copy_root(store, CutoverConfig(root="exports", src_dir=src))

    assert result.failed == 2
    assert store.objects == {}
