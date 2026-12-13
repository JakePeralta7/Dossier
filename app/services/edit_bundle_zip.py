"""A streaming ZIP writer for the desktop editing bundle.

The bundle is built as it is sent: the project bytes, then each stored master
or resource read in bounded chunks, then the central directory. Nothing is
staged on disk and no entry is ever held in memory, so a ~30 GiB bundle costs
one chunk of buffer per in-flight read.

Entries are stored, never compressed: masters are already encoded video, and
storing keeps the CPU (and the risk of an inconsistency between announced and
written bytes) out of the download path. Each entry is written with a data
descriptor because its CRC is only known once the bytes have streamed.

ZIP64 is declared in the local header up front when the plan says an entry can
reach the format's 32-bit limit: the local header of a stream cannot be
patched afterwards, so a late decision would corrupt the archive. Every
central-directory record and the end record follow the same rule, including a
local-header offset beyond 4 GiB in a large archive.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from typing import BinaryIO

import anyio

from app.core.exceptions import StorageError
from app.storage.base import ObjectStore

CHUNK_BYTES = 1024 * 1024
"""Bytes read from (and yielded for) one stored entry at a time."""

ZIP64_LIMIT = 0xFFFFFFFF
"""The format's 32-bit field ceiling; 0xFFFFFFFF itself is the sentinel."""

_LOCAL_SIGNATURE = 0x04034B50
_DESCRIPTOR_SIGNATURE = 0x08074B50
_CENTRAL_SIGNATURE = 0x02014B50
_END_SIGNATURE = 0x06054B50
_ZIP64_END_SIGNATURE = 0x06064B50
_ZIP64_LOCATOR_SIGNATURE = 0x07064B50
_ZIP64_EXTRA_ID = 0x0001
_STORED = 0
_VERSION = 20
_ZIP64_VERSION = 45
_DATA_DESCRIPTOR_FLAG = 0x0008
# Bit 11: the name is UTF-8. Without it every reader decodes the name as
# CP437, so a Hebrew episode title would arrive as box-drawing characters.
_UTF8_FLAG = 0x0800
_SENTINEL_16 = 0xFFFF
# 1980-01-01 00:00:00, the earliest DOS timestamp: a deterministic stamp for
# every entry instead of the object's Last-Modified (which a bundle copy does
# not need to preserve).
_DOS_TIME = 0
_DOS_DATE = 1 << 5 | 1

_LOCAL = struct.Struct("<IHHHHHIIIHH")
_DESCRIPTOR = struct.Struct("<IIII")
_DESCRIPTOR64 = struct.Struct("<IIQQ")
_CENTRAL = struct.Struct("<IHHHHHHIIIHHHHHII")
_END = struct.Struct("<IHHHHIIH")
_ZIP64_END = struct.Struct("<IQHHIIQQQQ")
_ZIP64_LOCATOR = struct.Struct("<IIQI")


@dataclass(frozen=True, slots=True)
class ZipEntry:
    """One stored object in the archive: its path, exact size and source."""

    path: str
    size_bytes: int
    store: ObjectStore = field(repr=False, compare=False)
    key: str


async def zip_archive(
    project_name: str,
    project_bytes: bytes,
    entries: Sequence[ZipEntry],
    *,
    chunk_bytes: int = CHUNK_BYTES,
    limit: int = ZIP64_LIMIT,
) -> AsyncIterator[bytes]:
    """Yield one complete zip archive without staging any of it.

    ``limit`` is the 32-bit ceiling (overridable only so a test can exercise
    the zip64 layout without a multi-gigabyte fixture). A source that reports a
    different size than the plan declared fails the stream instead of writing
    an archive whose records disagree.
    """

    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    directory: list[bytes] = []
    offset = 0

    # The project first: a reader gets the document before the media, and its
    # size is already in memory (it is one small revision).
    local = _local_header(project_name.encode("utf-8"), len(project_bytes), limit)
    crc = zlib.crc32(project_bytes)
    directory.append(
        _central_record(
            project_name.encode("utf-8"), crc, len(project_bytes), offset, limit
        )
    )
    offset += len(local)
    yield local
    offset += len(project_bytes)
    yield project_bytes
    descriptor = _descriptor(crc, len(project_bytes), limit)
    offset += len(descriptor)
    yield descriptor

    for entry in entries:
        name = entry.path.encode("utf-8")
        local = _local_header(name, entry.size_bytes, limit)
        header_offset = offset
        offset += len(local)
        yield local

        crc = 0
        written = 0
        streamed = await entry.store.get_stream(entry.key)
        try:
            while True:
                chunk = await anyio.to_thread.run_sync(
                    partial(streamed.stream.read, chunk_bytes)
                )
                if not chunk:
                    break
                crc = zlib.crc32(chunk, crc)
                written += len(chunk)
                offset += len(chunk)
                yield chunk
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(
                    partial(_close_quietly, streamed.stream)
                )
        if written != entry.size_bytes:
            raise StorageError(
                "the stored object size changed while it was streaming"
            )
        descriptor = _descriptor(crc, written, limit)
        offset += len(descriptor)
        yield descriptor
        directory.append(
            _central_record(name, crc, written, header_offset, limit)
        )

    start = offset
    central = b"".join(directory)
    offset += len(central)
    yield central
    yield _end_record(len(directory), len(central), start, offset, limit)


# ---------------------------------------------------------------------- records


def _local_header(name: bytes, size_bytes: int, limit: int) -> bytes:
    """One local file header; zip64 (sizes in the extra field) when required."""

    zip64 = _is_zip64(size_bytes, limit)
    extra = (
        struct.pack("<HHQQ", _ZIP64_EXTRA_ID, 16, size_bytes, size_bytes)
        if zip64
        else b""
    )
    sentinel = 0xFFFFFFFF if zip64 else 0
    return (
        _LOCAL.pack(
            _LOCAL_SIGNATURE,
            _ZIP64_VERSION if zip64 else _VERSION,
            _name_flags(name),
            _STORED,
            _DOS_TIME,
            _DOS_DATE,
            0,
            sentinel,
            sentinel,
            len(name),
            len(extra),
        )
        + name
        + extra
    )


def _descriptor(crc: int, size_bytes: int, limit: int) -> bytes:
    """The data descriptor that carries the sizes a stream could not announce."""

    if _is_zip64(size_bytes, limit):
        return _DESCRIPTOR64.pack(_DESCRIPTOR_SIGNATURE, crc, size_bytes, size_bytes)
    return _DESCRIPTOR.pack(_DESCRIPTOR_SIGNATURE, crc, size_bytes, size_bytes)


def _central_record(
    name: bytes, crc: int, size_bytes: int, header_offset: int, limit: int
) -> bytes:
    """One central-directory record, with a zip64 extra where a field overflows."""

    zip64 = _is_zip64(size_bytes, limit)
    overflowed_offset = header_offset >= limit
    fields: list[int] = []
    if zip64:
        fields.extend((size_bytes, size_bytes))
    if overflowed_offset:
        fields.append(header_offset)
    extra = (
        struct.pack(f"<HH{'Q' * len(fields)}", _ZIP64_EXTRA_ID, 8 * len(fields), *fields)
        if fields
        else b""
    )
    return _CENTRAL.pack(
        _CENTRAL_SIGNATURE,
        _ZIP64_VERSION if extra else _VERSION,
        _ZIP64_VERSION if extra else _VERSION,
        _name_flags(name),
        _STORED,
        _DOS_TIME,
        _DOS_DATE,
        crc,
        0xFFFFFFFF if zip64 else size_bytes,
        0xFFFFFFFF if zip64 else size_bytes,
        len(name),
        len(extra),
        0,
        0,
        0,
        0o600 << 16,
        0xFFFFFFFF if overflowed_offset else header_offset,
    ) + name + extra


def _end_record(
    count: int, central_size: int, central_offset: int, end_offset: int, limit: int
) -> bytes:
    """The end record, in its zip64 form when any 32-bit field would overflow."""

    if count < _SENTINEL_16 and central_size < limit and central_offset < limit:
        return _END.pack(
            _END_SIGNATURE, 0, 0, count, count, central_size, central_offset, 0
        )
    return (
        _ZIP64_END.pack(
            _ZIP64_END_SIGNATURE,
            44,
            _ZIP64_VERSION,
            _ZIP64_VERSION,
            0,
            0,
            count,
            count,
            central_size,
            central_offset,
        )
        + _ZIP64_LOCATOR.pack(_ZIP64_LOCATOR_SIGNATURE, 0, end_offset, 1)
        + _END.pack(
            _END_SIGNATURE,
            0,
            0,
            _SENTINEL_16,
            _SENTINEL_16,
            0xFFFFFFFF,
            0xFFFFFFFF,
            0,
        )
    )


def _name_flags(name: bytes) -> int:
    """The local/central flag bits: a data descriptor, and UTF-8 when needed."""

    flags = _DATA_DESCRIPTOR_FLAG
    if not name.isascii():
        flags |= _UTF8_FLAG
    return flags


def _is_zip64(size_bytes: int, limit: int) -> bool:
    """Whether a 32-bit size field cannot hold ``size_bytes`` (or would collide)."""

    return size_bytes >= limit


def _close_quietly(stream: BinaryIO) -> None:
    """A broken or already-closed stream must never mask the download outcome."""

    with suppress(Exception):
        stream.close()


__all__ = ["CHUNK_BYTES", "ZIP64_LIMIT", "ZipEntry", "zip_archive"]
