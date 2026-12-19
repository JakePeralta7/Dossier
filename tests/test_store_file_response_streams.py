"""The API file-response helper closes store streams through the shared primitive.

DB-free: these tests drive ``_stream_chunks`` and ``store_file_response`` with
in-memory streams, so they run without the Postgres/Alembic conftest harness
(``--noconftest``). The source/AST ratchets keep the hand-rolled shielded
close from creeping back into ``app/api/responses.py``.
"""

from __future__ import annotations

import ast
import io
from pathlib import Path

import pytest
from fastapi import Request

from app.api import responses
from app.api.responses import _stream_chunks, store_file_response
from app.core.exceptions import StorageError
from app.storage.base import StreamedObject

RESPONSES_SOURCE = Path("app/api/responses.py")


class TrackingStream(io.BytesIO):
    """BytesIO that counts closes and can fail on read or close."""

    def __init__(
        self,
        data: bytes = b"",
        *,
        read_error: Exception | None = None,
        close_error: Exception | None = None,
    ) -> None:
        super().__init__(data)
        self.read_calls = 0
        self.close_calls = 0
        self.read_error = read_error
        self.close_error = close_error

    def read(self, size: int = -1) -> bytes:
        self.read_calls += 1
        # Fail on the first read after the first chunk was handed out.
        if self.read_calls > 1 and self.read_error is not None:
            error, self.read_error = self.read_error, None
            raise error
        return super().read(size)

    def close(self) -> None:
        self.close_calls += 1
        # One-shot error: the interpreter's finalizer closes again, and a
        # second raise would surface as an unraisable-exception warning.
        error, self.close_error = self.close_error, None
        if error is not None:
            raise error
        super().close()


class FakeObjectStore:
    """Minimal store double: one object, served whole or as a fixed slice."""

    def __init__(
        self,
        stream: io.BytesIO,
        *,
        size_bytes: int | None = None,
        total_size: int | None = None,
    ) -> None:
        self.stream = stream
        self.size_bytes = size_bytes
        self.total_size = total_size

    async def get_stream(self, key: str) -> StreamedObject:
        return StreamedObject(
            stream=self.stream,
            size_bytes=self.size_bytes,
            total_size=self.total_size,
        )

    async def get_range(self, key: str, start: int, end: int | None = None) -> StreamedObject:
        return StreamedObject(
            stream=self.stream,
            size_bytes=self.size_bytes,
            total_size=self.total_size,
        )


def _request(*, range_header: bytes | None = None) -> Request:
    headers = [] if range_header is None else [(b"range", range_header)]
    return Request({"type": "http", "method": "GET", "path": "/file", "headers": headers})


def _record_close_stream(monkeypatch: pytest.MonkeyPatch) -> list[io.BytesIO]:
    calls: list[io.BytesIO] = []
    real = responses.close_stream

    async def recorder(stream: io.BytesIO) -> None:
        calls.append(stream)
        await real(stream)

    monkeypatch.setattr(responses, "close_stream", recorder)
    return calls


def test_module_keeps_no_local_close_helper() -> None:
    """Ratchet: both close sites go through the shared helper, none is local."""

    source = RESPONSES_SOURCE.read_text(encoding="utf-8")
    assert "_close_quietly" not in source
    assert "partial(_close_quietly" not in source
    assert source.count("close_stream(") >= 2


def test_module_imports_no_close_boilerplate() -> None:
    """Ratchet: the shielded-close imports are gone from the module AST."""

    tree = ast.parse(RESPONSES_SOURCE.read_text(encoding="utf-8"))
    functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "_close_quietly" not in functions
    imported: set[tuple[str | None, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.update((node.module, alias.name) for alias in node.names)
    assert ("contextlib", "suppress") not in imported
    assert ("functools", "partial") not in imported


async def test_stream_chunks_closes_once_at_exhaustion() -> None:
    stream = TrackingStream(b"payload")
    chunks = [chunk async for chunk in _stream_chunks(stream)]

    assert b"".join(chunks) == b"payload"
    assert stream.close_calls == 1


async def test_stream_chunks_closes_once_when_abandoned() -> None:
    stream = TrackingStream(b"payload")
    generator = _stream_chunks(stream)

    assert await generator.__anext__() == b"payload"
    await generator.aclose()

    assert stream.close_calls == 1


async def test_stream_chunks_closes_once_and_propagates_read_error() -> None:
    stream = TrackingStream(b"payload", read_error=OSError("disk gone"))
    with pytest.raises(OSError, match="disk gone"):
        async for _ in _stream_chunks(stream):
            pass

    assert stream.close_calls == 1


async def test_stream_chunks_close_error_never_masks_the_chunks() -> None:
    stream = TrackingStream(b"payload", close_error=OSError("close boom"))
    chunks = [chunk async for chunk in _stream_chunks(stream)]

    assert b"".join(chunks) == b"payload"
    assert stream.close_calls == 1


async def test_mismatch_path_closes_through_the_shared_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = TrackingStream(b"0123456789")
    store = FakeObjectStore(stream, size_bytes=10)
    calls = _record_close_stream(monkeypatch)

    with pytest.raises(StorageError):
        await store_file_response(
            _request(range_header=b"bytes=2-5"),
            store,  # type: ignore[arg-type]
            "k.bin",
            media_type="application/octet-stream",
            size_bytes=10,
            etag='"abc"',
        )

    assert calls == [stream]


async def test_streaming_path_closes_through_the_shared_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = TrackingStream(b"0123456789")
    store = FakeObjectStore(stream, size_bytes=10)
    calls = _record_close_stream(monkeypatch)

    response = await store_file_response(
        _request(),
        store,  # type: ignore[arg-type]
        "k.bin",
        media_type="application/octet-stream",
        size_bytes=10,
        etag='"abc"',
    )
    body = b"".join([chunk async for chunk in response.body_iterator])  # type: ignore[attr-defined]

    assert body == b"0123456789"
    assert calls == [stream]
