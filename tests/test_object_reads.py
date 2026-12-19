"""The shared cancellation-safe object-read primitive (app.storage.base).

DB-free: these tests drive the helpers with in-memory streams, so they run
without the Postgres/Alembic conftest harness (--noconftest).
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import cast
from uuid import uuid4

import anyio
import pytest

from app.core.exceptions import StorageNotFoundError
from app.repositories.unit_of_work import UnitOfWork
from app.services.edit_bundle_zip import ZipEntry, zip_archive
from app.services.track_audio import TrackAudio
from app.services.track_audit import TrackAudit
from app.services.track_reads import TrackReads
from app.storage.base import StreamedObject, get_bytes, get_text, read_stream, reading
from app.storage.cache import WorkingSetCache


class RecordingStream(io.BytesIO):
    """BytesIO that counts closes and can fail on close."""

    def __init__(self, data: bytes = b"", *, close_error: Exception | None = None) -> None:
        super().__init__(data)
        self.close_calls = 0
        self.close_error = close_error

    def close(self) -> None:
        self.close_calls += 1
        # One-shot error: the interpreter's finalizer closes again, and a
        # second raise would surface as an unraisable-exception warning.
        error, self.close_error = self.close_error, None
        if error is not None:
            raise error
        super().close()


class OneObjectStore:
    """Minimal store double: one object, served once per call."""

    def __init__(self, stream: RecordingStream) -> None:
        self._stream = stream

    async def get_stream(self, key: str) -> StreamedObject:
        return StreamedObject(stream=self._stream)


class MissingObjectStore:
    async def get_stream(self, key: str) -> StreamedObject:
        raise StorageNotFoundError("missing object")


async def test_get_bytes_reads_and_closes_once() -> None:
    stream = RecordingStream(b"payload")
    assert await get_bytes(OneObjectStore(stream), "k") == b"payload"
    assert stream.close_calls == 1


async def test_get_bytes_honours_limit() -> None:
    stream = RecordingStream(b"abcdef")
    assert await get_bytes(OneObjectStore(stream), "k", limit=4) == b"abcd"
    assert stream.close_calls == 1


async def test_get_bytes_propagates_storage_not_found() -> None:
    with pytest.raises(StorageNotFoundError):
        await get_bytes(MissingObjectStore(), "k")


async def test_get_text_decodes_utf8() -> None:
    stream = RecordingStream("h\u00e9".encode())
    assert await get_text(OneObjectStore(stream), "k") == "h\u00e9"
    assert stream.close_calls == 1


async def test_read_stream_limit_truncates() -> None:
    assert await read_stream(io.BytesIO(b"abcdef"), limit=4) == b"abcd"


async def test_read_stream_without_limit_reads_all() -> None:
    assert await read_stream(io.BytesIO(b"abcdef")) == b"abcdef"


async def test_reading_closes_on_body_error_and_suppresses_close_error() -> None:
    stream = RecordingStream(b"x", close_error=OSError("boom"))
    with pytest.raises(RuntimeError, match="body"):
        async with reading(StreamedObject(stream=stream)):
            raise RuntimeError("body")
    assert stream.close_calls == 1


async def test_reading_closes_when_cancelled() -> None:
    stream = RecordingStream(b"x")
    with anyio.CancelScope() as scope:
        async with reading(StreamedObject(stream=stream)):
            scope.cancel()
    assert stream.close_calls == 1


async def test_track_audit_mic_truth_cache_closes_stream() -> None:
    payload = {"fingerprint": "fp", "intervals": [[0.0, 1.0]]}
    stream = RecordingStream(json.dumps(payload).encode())
    audit = TrackAudit(
        cast(UnitOfWork, object()),
        store=OneObjectStore(stream),
        cache=cast(WorkingSetCache, object()),
        reads=cast(TrackReads, object()),
        audio=cast(TrackAudio, object()),
        workspace_ref=lambda episode, sources: None,  # type: ignore[arg-type,return-value]
        decode_audio=lambda *args, **kwargs: None,
        audit_min_detected_speech_s=lambda: 10.0,
    )

    assert await audit._read_mic_truth_cache("prefix", uuid4(), "fp") == [(0.0, 1.0)]
    assert stream.close_calls == 1


async def test_track_audio_download_flac_closes_stream_and_verifies(tmp_path: Path) -> None:
    body = b"flac-bytes"
    digest = hashlib.sha256(body).hexdigest()

    matching = RecordingStream(body)
    local = tmp_path / "matching.flac"
    audio = TrackAudio(store=OneObjectStore(matching), cache=None)  # type: ignore[arg-type]
    assert await audio._download_flac("prefix", uuid4(), local, digest) is True
    assert local.read_bytes() == body
    assert matching.close_calls == 1

    mismatched = RecordingStream(body)
    corrupt = tmp_path / "mismatched.flac"
    audio = TrackAudio(store=OneObjectStore(mismatched), cache=None)  # type: ignore[arg-type]
    assert await audio._download_flac("prefix", uuid4(), corrupt, "0" * 64) is False
    assert not corrupt.exists()
    assert mismatched.close_calls == 1


async def test_edit_bundle_zip_closes_entry_stream_when_consumer_closes() -> None:
    stream = RecordingStream(b"abcd")
    entry = ZipEntry(path="a.bin", size_bytes=4, store=OneObjectStore(stream), key="k")
    generator = zip_archive("p.fcproj", b"{}", [entry])

    # project local header, project bytes, descriptor, entry header, entry bytes
    for _ in range(5):
        await generator.__anext__()
    await generator.aclose()

    assert stream.close_calls == 1


MIGRATED = (
    "app/services/labels.py",
    "app/services/track_refs.py",
    "app/services/voiceprints.py",
    "app/services/media.py",
    "app/services/edit_build.py",
    "app/services/edit_projects.py",
    "app/services/edit_exports.py",
    "app/services/gc.py",
    "app/services/edit_bundle_zip.py",
    "app/services/track_audio.py",
    "app/services/track_audit.py",
)


def test_no_local_stream_close_copies() -> None:
    """Ratchet: the migrated modules keep no private read/close copy."""

    for name in MIGRATED:
        text = Path(name).read_text(encoding="utf-8")
        assert "def _read_all(" not in text, name
        assert "streamed.stream.close" not in text, name
        assert "partial(_close_quietly" not in text, name


def test_track_audit_reads_mic_truth_cache_through_get_text() -> None:
    """Ratchet: the audit cache read goes through the shared helper, not a raw handle."""

    text = Path("app/services/track_audit.py").read_text(encoding="utf-8")
    assert "handle.stream.read(" not in text
    assert "get_text(" in text
