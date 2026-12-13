"""The streaming zip writer behind the desktop editing bundle.

Covers the archive layout the desktop build reads, the zip64 records a master
larger than 4 GiB needs, and the guarantee that a source streams instead of
being buffered. No fixture is anywhere near a gigabyte: the writer's 32-bit
ceiling is a parameter, so the zip64 layout is exercised with a few kilobytes.
"""

from __future__ import annotations

import io
import struct
import zipfile
import zlib
from collections.abc import AsyncIterator

import pytest

from app.core.exceptions import StorageError
from app.services.edit_bundle_zip import ZipEntry, zip_archive
from app.storage.base import StreamedObject

PROJECT = b'{"format":"filmcraft.project","schema_version":19,"project":{}}'
LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
CENTRAL_HEADER = struct.Struct("<IHHHHHHIIIHHHHHII")
DATA_DESCRIPTOR = struct.Struct("<IIII")
DATA_DESCRIPTOR_64 = struct.Struct("<IIQQ")
ZIP64_EXTRA = 0x0001


class RecordingStream:
    """A store stream that records each read and whether it was closed."""

    def __init__(self, data: bytes) -> None:
        self._buffer = io.BytesIO(data)
        self.reads: list[int] = []
        self.bytes_read = 0
        self.closed = False

    def read(self, size: int) -> bytes:
        chunk = self._buffer.read(size)
        self.reads.append(size)
        self.bytes_read += len(chunk)
        return chunk

    def close(self) -> None:
        self.closed = True


class FakeStore:
    """The ``get_stream`` half of ``ObjectStore`` the writer uses."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.streams: dict[str, RecordingStream] = {}

    async def get_stream(self, key: str) -> StreamedObject:
        data = self.objects[key]
        stream = RecordingStream(data)
        self.streams[key] = stream
        return StreamedObject(
            stream=stream, size_bytes=len(data), total_size=len(data)
        )


async def read_archive(chunks: AsyncIterator[bytes]) -> bytes:
    parts = [chunk async for chunk in chunks]
    return b"".join(parts)


def local_header_at(archive: bytes, offset: int) -> tuple[int, ...]:
    return LOCAL_HEADER.unpack_from(archive, offset)


async def test_the_archive_holds_the_project_and_each_entry_verbatim() -> None:
    store = FakeStore(
        {"masters/cam.mov": b"a" * 10, "resources/Headline.ttf": b"font-bytes"}
    )
    entries = [
        ZipEntry("files/ds-abc-1-cam.mov", 10, store, "masters/cam.mov"),
        ZipEntry("files/ds-abc-2-Headline.ttf", 10, store, "resources/Headline.ttf"),
    ]

    archive = zipfile.ZipFile(
        io.BytesIO(
            await read_archive(zip_archive("episode-r3.fcproj", PROJECT, entries))
        )
    )

    assert archive.namelist() == [
        "episode-r3.fcproj",
        "files/ds-abc-1-cam.mov",
        "files/ds-abc-2-Headline.ttf",
    ]
    assert archive.testzip() is None
    assert archive.read("episode-r3.fcproj") == PROJECT
    assert archive.read("files/ds-abc-1-cam.mov") == b"a" * 10
    assert archive.read("files/ds-abc-2-Headline.ttf") == b"font-bytes"
    # Stored, not compressed: masters are already encoded video.
    assert {info.compress_type for info in archive.infolist()} == {
        zipfile.ZIP_STORED
    }


async def test_a_small_entry_uses_32_bit_records() -> None:
    store = FakeStore({"masters/cam.mov": b"master"})
    entries = [ZipEntry("files/cam.mov", 6, store, "masters/cam.mov")]

    data = await read_archive(zip_archive("cut.fcproj", PROJECT, entries))
    archive = zipfile.ZipFile(io.BytesIO(data))
    info = archive.getinfo("files/cam.mov")

    (
        signature,
        version,
        flag,
        method,
        _time,
        _date,
        crc,
        compressed,
        uncompressed,
        name_length,
        extra_length,
    ) = local_header_at(data, info.header_offset)
    assert signature == 0x04034B50
    assert version == 20
    assert flag & 0x0008  # the CRC arrives in the data descriptor
    assert method == zipfile.ZIP_STORED
    assert (crc, compressed, uncompressed) == (0, 0, 0)
    assert extra_length == 0
    descriptor_at = info.header_offset + 30 + name_length + len(b"master")
    assert DATA_DESCRIPTOR.unpack_from(data, descriptor_at) == (
        0x08074B50,
        zlib.crc32(b"master"),
        6,
        6,
    )
    # A small archive ends with the classic end record, never a zip64 one.
    assert b"PK\x06\x06" not in data
    assert data[-22:-18] == b"PK\x05\x06"


async def test_an_entry_at_the_32_bit_ceiling_is_declared_zip64() -> None:
    body = b"x" * 5000
    store = FakeStore({"masters/big.mov": body})
    entries = [ZipEntry("files/big.mov", len(body), store, "masters/big.mov")]

    data = await read_archive(
        zip_archive(
            "cut.fcproj",
            PROJECT,
            entries,
            chunk_bytes=1024,
            limit=4096,
        )
    )
    archive = zipfile.ZipFile(io.BytesIO(data))
    info = archive.getinfo("files/big.mov")

    (
        signature,
        version,
        flag,
        _method,
        _time,
        _date,
        crc,
        compressed,
        uncompressed,
        name_length,
        extra_length,
    ) = local_header_at(data, info.header_offset)
    assert signature == 0x04034B50
    assert version == 45
    assert flag & 0x0008
    # The unseekable local header cannot be patched: the sizes are sentinels
    # and the real ones live in the zip64 extra field, immediately.
    assert (crc, compressed, uncompressed) == (0, 0xFFFFFFFF, 0xFFFFFFFF)
    extra_at = info.header_offset + 30 + name_length
    extra_id, extra_size, extra_uncompressed, extra_compressed = struct.unpack_from(
        "<HHQQ", data, extra_at
    )
    assert (extra_id, extra_size) == (ZIP64_EXTRA, 16)
    assert extra_uncompressed == extra_compressed == len(body)
    # The data descriptor is the 64-bit form, right after the streamed bytes.
    descriptor_at = extra_at + extra_length + len(body)
    assert DATA_DESCRIPTOR_64.unpack_from(data, descriptor_at) == (
        0x08074B50,
        zlib.crc32(body),
        len(body),
        len(body),
    )
    # A >4 GiB central directory offset/end also takes the zip64 end record.
    assert b"PK\x06\x06" in data
    assert archive.read("files/big.mov") == body
    # The small project entry before it kept its 32-bit header.
    project_info = archive.getinfo("cut.fcproj")
    assert local_header_at(data, project_info.header_offset)[1] == 20


async def test_a_source_streams_in_bounded_chunks_instead_of_buffering() -> None:
    body = b"y" * (3 * 1024 * 1024 + 5)
    store = FakeStore({"masters/cam.mov": body})
    entries = [ZipEntry("files/cam.mov", len(body), store, "masters/cam.mov")]
    chunk_bytes = 1024 * 1024

    chunks: list[bytes] = []
    generator = zip_archive(
        "cut.fcproj", PROJECT, entries, chunk_bytes=chunk_bytes
    )
    async for chunk in generator:
        chunks.append(chunk)
        stream = store.streams.get("masters/cam.mov")
        if stream is not None and stream.bytes_read > chunk_bytes:
            break

    stream = store.streams["masters/cam.mov"]
    # The object was being read, not buffered whole: the reader stopped while
    # most of the source had never been touched.
    assert stream.bytes_read < len(body)
    assert all(0 < size <= chunk_bytes for size in stream.reads)
    assert all(len(chunk) <= chunk_bytes for chunk in chunks)

    await generator.aclose()
    assert stream.closed


async def test_a_source_that_disagrees_with_the_plan_fails_the_stream() -> None:
    store = FakeStore({"masters/cam.mov": b"short"})
    entries = [ZipEntry("files/cam.mov", 100, store, "masters/cam.mov")]

    with pytest.raises(StorageError):
        await read_archive(zip_archive("cut.fcproj", PROJECT, entries))

    assert store.streams["masters/cam.mov"].closed

async def test_a_non_ascii_name_is_flagged_utf8() -> None:
    store = FakeStore({"masters/cam.mov": b"master"})
    project_name = "עריכה-r3.fcproj"
    entry_name = "files/ds-abc-1-עריכה.mov"
    entries = [ZipEntry(entry_name, 6, store, "masters/cam.mov")]

    data = await read_archive(zip_archive(project_name, PROJECT, entries))

    archive = zipfile.ZipFile(io.BytesIO(data))
    # Without flag bit 11 every reader decodes these as CP437 (mojibake).
    assert archive.namelist() == [project_name, entry_name]
    assert archive.read(project_name) == PROJECT
    for name in (project_name, entry_name):
        info = archive.getinfo(name)
        assert local_header_at(data, info.header_offset)[2] & 0x0800
    central = 0
    while (central := data.find(b"PK\x01\x02", central)) != -1:
        assert struct.unpack_from("<H", data, central + 8)[0] & 0x0800
        central += 4


async def test_a_header_offset_past_the_limit_goes_into_the_central_extra() -> None:
    first = b"a" * 4096
    store = FakeStore({"masters/a.mov": first, "masters/b.mov": b"b"})
    entries = [
        ZipEntry("files/a.mov", len(first), store, "masters/a.mov"),
        ZipEntry("files/b.mov", 1, store, "masters/b.mov"),
    ]

    data = await read_archive(
        zip_archive("cut.fcproj", PROJECT, entries, chunk_bytes=1024, limit=512)
    )
    archive = zipfile.ZipFile(io.BytesIO(data))
    info = archive.getinfo("files/b.mov")
    assert info.header_offset > 512

    # The second entry's central record carries its offset in the zip64 extra
    # (only the offset overflows: the entry itself is one byte).
    central = data.rfind(b"PK\x01\x02")
    (
        _signature,
        _made_by,
        _needed,
        _flag,
        _method,
        _time,
        _date,
        _crc,
        _compressed,
        _uncompressed,
        name_length,
        extra_length,
        _comment_length,
        _disk,
        _internal,
        _external,
        offset_field,
    ) = CENTRAL_HEADER.unpack_from(data, central)
    assert offset_field == 0xFFFFFFFF
    name_at = central + CENTRAL_HEADER.size
    assert data[name_at : name_at + name_length] == b"files/b.mov"
    extra = data[name_at + name_length : name_at + name_length + extra_length]
    extra_id, extra_size, offset = struct.unpack("<HHQ", extra)
    assert (extra_id, extra_size) == (ZIP64_EXTRA, 8)
    assert offset == info.header_offset
    assert archive.read("files/a.mov") == first
    assert archive.read("files/b.mov") == b"b"


async def test_an_archive_with_no_bundle_files_still_reads_back() -> None:
    data = await read_archive(zip_archive("cut-r1.fcproj", PROJECT, []))

    archive = zipfile.ZipFile(io.BytesIO(data))
    assert archive.namelist() == ["cut-r1.fcproj"]
    assert archive.testzip() is None
    assert archive.read("cut-r1.fcproj") == PROJECT
