"""LocalObjectStore parity: today's filesystem semantics behind the protocol."""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
from pathlib import Path

import pytest

from app.core.exceptions import (
    StorageAlreadyExistsError,
    StorageError,
    StorageNotFoundError,
    StorageRangeNotSatisfiableError,
)
from app.storage import LocalObjectStore


@pytest.fixture
def store(tmp_path: Path) -> LocalObjectStore:
    return LocalObjectStore(tmp_path / "root")


async def _read_all(streamed: object) -> bytes:
    try:
        return streamed.stream.read()  # type: ignore[attr-defined]
    finally:
        streamed.stream.close()  # type: ignore[attr-defined]


async def test_stream_round_trip_hash_head_and_range(
    store: LocalObjectStore, tmp_path: Path
) -> None:
    body = b"0123456789abcdef" * 3

    result = await store.put_stream("show/font/abc/asset.ttf", io.BytesIO(body))

    assert result.sha256 == hashlib.sha256(body).hexdigest()
    assert result.size_bytes == len(body)
    assert (tmp_path / "root/show/font/abc/asset.ttf").read_bytes() == body

    head = await store.head("show/font/abc/asset.ttf")
    assert head is not None
    assert head.size_bytes == len(body)
    assert head.last_modified is not None and head.last_modified.tzinfo is not None
    assert await store.head("show/font/abc/missing.ttf") is None

    streamed = await store.get_stream("show/font/abc/asset.ttf")
    assert streamed.size_bytes == len(body)
    assert await _read_all(streamed) == body

    ranged = await store.get_range("show/font/abc/asset.ttf", 2, 5)
    assert ranged.size_bytes == 4
    assert ranged.content_range == f"bytes 2-5/{len(body)}"
    assert await _read_all(ranged) == body[2:6]

    clamped = await store.get_range("show/font/abc/asset.ttf", len(body) - 2, 10_000)
    assert await _read_all(clamped) == body[-2:]

    with pytest.raises(StorageRangeNotSatisfiableError):
        await store.get_range("show/font/abc/asset.ttf", len(body))
    with pytest.raises(StorageNotFoundError):
        await store.get_stream("show/font/abc/missing.ttf")


async def test_conditional_create_race_has_exactly_one_winner(
    store: LocalObjectStore,
) -> None:
    outcomes = await asyncio.gather(
        store.put_conditional("race/key.bin", io.BytesIO(b"first")),
        store.put_conditional("race/key.bin", io.BytesIO(b"second")),
        return_exceptions=True,
    )

    successes = [value for value in outcomes if not isinstance(value, BaseException)]
    failures = [value for value in outcomes if isinstance(value, BaseException)]
    assert len(successes) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], StorageAlreadyExistsError)

    streamed = await store.get_stream("race/key.bin")
    assert await _read_all(streamed) in {b"first", b"second"}


async def test_listing_shape_prefix_delimiter_and_sorting(
    store: LocalObjectStore,
) -> None:
    for key in ("a/1.txt", "a/b/2.txt", "a/b/c/3.txt", "a2.txt", "top.txt"):
        await store.put_stream(key, io.BytesIO(b"x"))

    everything = [entry.key async for entry in store.list_objects()]
    assert everything == ["a/1.txt", "a/b/2.txt", "a/b/c/3.txt", "a2.txt", "top.txt"]

    under_a = [entry.key async for entry in store.list_objects("a/")]
    assert under_a == ["a/1.txt", "a/b/2.txt", "a/b/c/3.txt"]

    delimited = [entry async for entry in store.list_objects("a/", delimiter="/")]
    assert [(entry.key, entry.is_prefix) for entry in delimited] == [
        ("a/1.txt", False),
        ("a/b/", True),
    ]
    assert delimited[0].size_bytes == 1
    assert delimited[0].last_modified is not None
    assert delimited[1].size_bytes is None


async def test_delete_missing_is_idempotent_and_prunes_empty_dirs(
    store: LocalObjectStore, tmp_path: Path
) -> None:
    await store.put_stream("a/b/c/blob.bin", io.BytesIO(b"blob"))

    await store.delete("a/b/c/blob.bin")
    await store.delete("a/b/c/blob.bin")  # missing: not an error
    await store.delete("never/existed.bin")

    assert not (tmp_path / "root/a").exists()
    assert (tmp_path / "root").is_dir()


async def test_copy_is_head_verified_and_missing_source_is_not_found(
    store: LocalObjectStore,
) -> None:
    await store.put_stream("src.bin", io.BytesIO(b"copy me"))

    head = await store.copy("src.bin", "deep/dst.bin")

    assert head.size_bytes == 7
    assert await _read_all(await store.get_stream("deep/dst.bin")) == b"copy me"
    with pytest.raises(StorageNotFoundError):
        await store.copy("missing.bin", "dst.bin")


@pytest.mark.parametrize(
    "key",
    ["", "../escape.bin", "/absolute.bin", "a//b.bin", "a/./b.bin", r"a\b.bin", "a/"],
)
async def test_invalid_keys_are_rejected(store: LocalObjectStore, key: str) -> None:
    with pytest.raises(StorageError):
        await store.head(key)
    with pytest.raises(StorageError):
        await store.put_stream(key, io.BytesIO(b"x"))


async def test_listing_never_follows_symlinks(
    store: LocalObjectStore, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.bin").write_bytes(b"keep")
    await store.put_stream("real.bin", io.BytesIO(b"real"))
    link = tmp_path / "root/linked.bin"
    try:
        link.symlink_to(outside / "precious.bin")
    except (OSError, NotImplementedError):
        pytest.skip("file symlinks are not available")

    keys = [entry.key async for entry in store.list_objects()]

    assert keys == ["real.bin"]
    assert (outside / "precious.bin").read_bytes() == b"keep"
    assert link.is_symlink()


def test_root_is_created(store: LocalObjectStore, tmp_path: Path) -> None:
    assert store.root == (tmp_path / "root").resolve()
    assert store.root.is_dir()
    assert os.path.isdir(store.root)
