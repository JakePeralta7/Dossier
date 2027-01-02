"""Model download+upload service: stubbed downloader, fake bucket only.

No network and no real S3: ``_download`` is monkeypatched at the
``app.services.model_download`` seam and uploads land in FakeObjectStore.
"""

from __future__ import annotations

import hashlib
import io
import re
import tarfile
import urllib.error
from pathlib import Path

import pytest

from app.services import model_download
from app.services.model_download import (
    ARTIFACTS,
    ModelArtifact,
    ModelDownloadError,
    download_and_upload_models,
)
from tests.fakes import CountingStore, FakeObjectStore


def _artifact(
    name: str,
    filename: str,
    data: bytes,
    *,
    url: str | None = None,
    pin: bool = True,
    manual_hint: str | None = None,
) -> ModelArtifact:
    return ModelArtifact(
        name=name,
        url=url if url is not None else f"https://example.test/{filename}",
        relative_path=Path(filename),
        sha256=hashlib.sha256(data).hexdigest() if pin else None,
        size_bytes=len(data) if pin else None,
        manual_hint=manual_hint,
    )


async def test_download_upload_round_trip_with_sidecar_and_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FakeObjectStore()
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)

    plain = _artifact("Plain file", "plain.bin", b"plain-bytes")
    onnx = _artifact("Fake ONNX", "fake.onnx", b"graph-bytes")
    # The ONNX artifact (and its external-data sidecar) is already local.
    (models_dir / "fake.onnx").write_bytes(b"graph-bytes")
    (models_dir / "fake.onnx.data").write_bytes(b"weight-bytes")

    downloads: list[str] = []

    def fake_download(
        url: str, destination: Path, *, timeout_s: float, max_bytes: int | None = None
    ) -> Path:
        downloads.append(url)
        destination.write_bytes(b"plain-bytes")
        return destination

    monkeypatch.setattr(model_download, "_download", fake_download)

    progress: list[tuple[int, int, str | None]] = []

    def record(done: int, total: int, current: str | None) -> None:
        progress.append((done, total, current))

    result = await download_and_upload_models(
        store, models_dir, progress=record, artifacts=(plain, onnx)
    )

    assert downloads == [plain.url]
    assert (models_dir / "plain.bin").read_bytes() == b"plain-bytes"
    assert store.objects["models/plain.bin"] == b"plain-bytes"
    assert store.objects["models/fake.onnx"] == b"graph-bytes"
    assert store.objects["models/fake.onnx.data"] == b"weight-bytes"
    assert result.downloaded == 1
    assert result.present == 1
    assert result.uploaded == 3
    assert progress == [(1, 2, "Plain file"), (2, 2, "Fake ONNX")]


async def test_second_run_skips_download_and_upload_on_head_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = CountingStore()
    models_dir = tmp_path / "models"
    artifact = _artifact("Plain file", "plain.bin", b"plain-bytes")

    downloads: list[str] = []

    def fake_download(
        url: str, destination: Path, *, timeout_s: float, max_bytes: int | None = None
    ) -> Path:
        downloads.append(url)
        destination.write_bytes(b"plain-bytes")
        return destination

    monkeypatch.setattr(model_download, "_download", fake_download)

    first = await download_and_upload_models(store, models_dir, artifacts=(artifact,))
    assert first.downloaded == 1
    assert first.uploaded == 1
    puts_after_first = store.put_count

    second = await download_and_upload_models(store, models_dir, artifacts=(artifact,))
    assert downloads == [artifact.url]  # local verified: no re-download
    assert store.put_count == puts_after_first  # HEAD equal size: no re-upload
    assert second.present == 1
    assert second.uploaded == 0
    assert second.skipped_existing == 1


async def test_same_size_wrong_remote_object_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Behavior: same-size but wrong remote object is re-uploaded from verified local bytes.
    Failure: digest-proof skip accepts a corrupted/tampered object and leaves bad bytes in store.
    """
    store = FakeObjectStore()
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    data = b"correct-bytes!"
    (models_dir / "plain.bin").write_bytes(data)
    # Same size, different content: HEAD size matches but digest must not.
    store.put("models/plain.bin", b"XXXXXXX-bytes!")
    artifact = _artifact("Plain file", "plain.bin", data)

    result = await download_and_upload_models(store, models_dir, artifacts=(artifact,))

    assert result.present == 1
    assert result.uploaded == 1
    assert result.skipped_existing == 0
    assert store.objects["models/plain.bin"] == data


async def test_same_size_unverifiable_remote_object_is_replaced(tmp_path: Path) -> None:
    """Behavior: same-size remote object is replaced when its digest cannot be verified.
    Failure: unverifiable remote content is silently trusted, leaving wrong bytes in store.
    """
    store = FakeObjectStore()
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    data = b"correct-bytes!"
    (models_dir / "plain.bin").write_bytes(data)
    store.put("models/plain.bin", data)
    store.fail_get_keys.add("models/plain.bin")
    artifact = _artifact("Plain file", "plain.bin", data)

    result = await download_and_upload_models(store, models_dir, artifacts=(artifact,))

    assert result.present == 1
    assert result.uploaded == 1
    assert result.skipped_existing == 0
    assert store.objects["models/plain.bin"] == data


async def test_invalid_local_url_artifact_is_redownloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FakeObjectStore()
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "plain.bin").write_bytes(b"wrong-bytes")
    artifact = _artifact("Plain file", "plain.bin", b"right-bytes")

    def fake_download(
        url: str, destination: Path, *, timeout_s: float, max_bytes: int | None = None
    ) -> Path:
        destination.write_bytes(b"right-bytes")
        return destination

    monkeypatch.setattr(model_download, "_download", fake_download)

    result = await download_and_upload_models(store, models_dir, artifacts=(artifact,))

    assert result.downloaded == 1
    assert (models_dir / "plain.bin").read_bytes() == b"right-bytes"
    assert store.objects["models/plain.bin"] == b"right-bytes"


async def test_manual_asd_copies_bundled_files_and_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FakeObjectStore()
    bundled = tmp_path / "bundled"
    bundled.mkdir(parents=True)
    (bundled / "asd.onnx").write_bytes(b"graph-bytes")
    (bundled / "asd.onnx.data").write_bytes(b"weight-bytes")
    monkeypatch.setattr(model_download, "BUNDLED_MODEL_ASSETS_DIR", bundled)

    artifact = ModelArtifact(
        name="Light-ASD active speaker",
        url=None,
        relative_path=Path("asd.onnx"),
        sha256=hashlib.sha256(b"graph-bytes").hexdigest(),
        size_bytes=len(b"graph-bytes"),
        manual_hint="export-asd hint",
    )
    models_dir = tmp_path / "models"

    result = await download_and_upload_models(store, models_dir, artifacts=(artifact,))

    assert result.copied == 1
    assert (models_dir / "asd.onnx").read_bytes() == b"graph-bytes"
    assert (models_dir / "asd.onnx.data").read_bytes() == b"weight-bytes"
    assert store.objects["models/asd.onnx"] == b"graph-bytes"
    assert store.objects["models/asd.onnx.data"] == b"weight-bytes"


async def test_manual_asd_without_bundled_copy_fails_with_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FakeObjectStore()
    bundled = tmp_path / "bundled"
    bundled.mkdir(parents=True)
    monkeypatch.setattr(model_download, "BUNDLED_MODEL_ASSETS_DIR", bundled)

    artifact = ModelArtifact(
        name="Light-ASD active speaker",
        url=None,
        relative_path=Path("asd.onnx"),
        sha256=hashlib.sha256(b"graph-bytes").hexdigest(),
        size_bytes=len(b"graph-bytes"),
        manual_hint="export it with export-asd",
    )

    with pytest.raises(ModelDownloadError, match="export-asd") as caught:
        await download_and_upload_models(store, tmp_path / "models", artifacts=(artifact,))

    assert caught.value.code == "verify_failed"
    assert store.objects == {}


async def test_pin_verify_failure_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = FakeObjectStore()
    artifact = _artifact("Plain file", "plain.bin", b"expected-bytes")

    def fake_download(
        url: str, destination: Path, *, timeout_s: float, max_bytes: int | None = None
    ) -> Path:
        destination.write_bytes(b"wrong-bytes")
        return destination

    monkeypatch.setattr(model_download, "_download", fake_download)

    with pytest.raises(ModelDownloadError) as caught:
        await download_and_upload_models(store, tmp_path / "models", artifacts=(artifact,))

    assert caught.value.code == "verify_failed"
    assert store.objects == {}


async def test_download_failure_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = FakeObjectStore()
    artifact = _artifact("Plain file", "plain.bin", b"plain-bytes")

    def failing_download(
        url: str, destination: Path, *, timeout_s: float, max_bytes: int | None = None
    ) -> Path:
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(model_download, "_download", failing_download)

    with pytest.raises(ModelDownloadError) as caught:
        await download_and_upload_models(store, tmp_path / "models", artifacts=(artifact,))

    assert caught.value.code == "download_failed"
    assert store.objects == {}


async def test_oversized_stream_aborts_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Behavior: download stream aborts once bytes exceed pinned size plus slack.
    Failure: oversized response is written to disk or accepted, risking disk-fill/invalid artifact.
    """
    store = FakeObjectStore()
    models_dir = tmp_path / "models"
    data = b"ok"
    artifact = _artifact("Plain file", "plain.bin", data)

    class FakeResponse:
        def __init__(self) -> None:
            self.reads = 0

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def read(self, n: int = -1) -> bytes:
            self.reads += 1
            return b"x" * (1024 * 1024)

    resp = FakeResponse()
    monkeypatch.setattr(model_download.urllib.request, "urlopen", lambda req, timeout=None: resp)

    with pytest.raises(ModelDownloadError) as caught:
        await download_and_upload_models(store, models_dir, artifacts=(artifact,))

    assert caught.value.code == "download_failed"
    assert "exceeded" in str(caught.value)
    # cap is size_bytes (2) + 1 MiB slack, so the second 1 MiB chunk trips it.
    assert resp.reads == 2
    assert store.objects == {}
    assert not (models_dir / "plain.bin").exists()


@pytest.mark.parametrize(
    ("scenario", "expected_code"),
    [
        ("head_failure", "upload_failed"),
        ("put_failure", "upload_failed"),
        ("missing_store", "not_configured"),
    ],
)
async def test_upload_error_taxonomy(tmp_path: Path, scenario: str, expected_code: str) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "plain.bin").write_bytes(b"plain-bytes")
    artifact = _artifact("Plain file", "plain.bin", b"plain-bytes")

    store: FakeObjectStore | None
    if scenario == "head_failure":
        store = FakeObjectStore()
        store.fail_head = True
    elif scenario == "put_failure":
        store = CountingStore(fail_put_at=1)
    else:
        store = None

    with pytest.raises(ModelDownloadError) as caught:
        await download_and_upload_models(store, models_dir, artifacts=(artifact,))

    assert caught.value.code == expected_code
    if store is not None:
        assert store.objects == {}


def test_every_url_artifact_in_catalog_is_pinned() -> None:
    """Catalog completeness: every downloaded artifact carries a full pin.

    An artifact whose ``sha256``/``size_bytes`` is ``None`` passes ``_verify``
    trivially, so its unverified bytes would upload to the bucket unchecked.
    There are no exemptions: every URL artifact in the catalog is pinned by
    both sha256 and size (recorded from the bytes at the pinned URL), and
    every archive artifact additionally carries enforced archive pins
    (``archive_sha256``/``archive_size_bytes`` on the downloaded tarball,
    checked before extraction).
    """
    url_artifacts = [artifact for artifact in ARTIFACTS if artifact.url is not None]
    assert url_artifacts, "catalog lost its URL artifacts"
    for artifact in url_artifacts:
        assert artifact.sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", artifact.sha256), (
            f"{artifact.name}: URL artifact without a sha256 pin"
        )
        assert artifact.size_bytes is not None and artifact.size_bytes > 0, (
            f"{artifact.name}: URL artifact without a size pin"
        )
        if artifact.archive_member_suffix is not None:
            assert artifact.archive_sha256 is not None and re.fullmatch(
                r"[0-9a-f]{64}", artifact.archive_sha256
            ), f"{artifact.name}: archive artifact without an archive sha256 pin"
            assert artifact.archive_size_bytes is not None and artifact.archive_size_bytes > 0, (
                f"{artifact.name}: archive artifact without an archive size pin"
            )


def _tar_bz2(members: dict[str, bytes]) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:bz2") as bundle:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    return raw.getvalue()


def _archive_artifact(member_data: bytes, archive_data: bytes) -> ModelArtifact:
    return ModelArtifact(
        name="Fake archive",
        url="https://example.test/fake.tar.bz2",
        relative_path=Path("pkg/model.onnx"),
        sha256=hashlib.sha256(member_data).hexdigest(),
        size_bytes=len(member_data),
        archive_member_suffix="/model.onnx",
        archive_sha256=hashlib.sha256(archive_data).hexdigest(),
        archive_size_bytes=len(archive_data),
    )


async def test_tampered_archive_with_valid_member_fails_before_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repacked tarball whose member matches the member pin still fails.

    The tampered archive carries the exact pinned member (so extraction and
    member verification would pass) plus an extra file; the archive pin must
    reject it before extraction, leaving no destination file and no upload.
    """
    store = FakeObjectStore()
    member = b"valid-member-bytes"
    good_archive = _tar_bz2({"pkg/model.onnx": member})
    tampered_archive = _tar_bz2({"pkg/model.onnx": member, "pkg/extra.txt": b"extra"})
    artifact = _archive_artifact(member, good_archive)
    models_dir = tmp_path / "models"

    def fake_download(
        url: str, destination: Path, *, timeout_s: float, max_bytes: int | None = None
    ) -> Path:
        destination.write_bytes(tampered_archive)
        return destination

    monkeypatch.setattr(model_download, "_download", fake_download)

    with pytest.raises(ModelDownloadError) as caught:
        await download_and_upload_models(store, models_dir, artifacts=(artifact,))

    assert caught.value.code == "verify_failed"
    assert not (models_dir / "pkg" / "model.onnx").exists()
    assert store.objects == {}


async def test_archive_pin_accepts_the_pinned_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Positive control: the pinned archive extracts, verifies, and uploads."""
    store = FakeObjectStore()
    member = b"valid-member-bytes"
    good_archive = _tar_bz2({"pkg/model.onnx": member})
    artifact = _archive_artifact(member, good_archive)
    models_dir = tmp_path / "models"

    def fake_download(
        url: str, destination: Path, *, timeout_s: float, max_bytes: int | None = None
    ) -> Path:
        destination.write_bytes(good_archive)
        return destination

    monkeypatch.setattr(model_download, "_download", fake_download)

    result = await download_and_upload_models(store, models_dir, artifacts=(artifact,))

    assert result.downloaded == 1
    assert result.uploaded == 1
    assert (models_dir / "pkg" / "model.onnx").read_bytes() == member
    assert store.objects["models/pkg/model.onnx"] == member


def test_no_catalog_url_uses_a_mutable_branch() -> None:
    """Download URLs stay content-addressed (commit/revision/release tag).

    A ``main`` URL can silently serve different bytes after the pin has been
    recorded; the pins above then fail closed, but a pinned URL keeps the
    catalog reproducible instead of broken.
    """
    for artifact in ARTIFACTS:
        if artifact.url is not None:
            assert "/main/" not in artifact.url, (
                f"{artifact.name}: mutable-branch download URL {artifact.url}"
            )
