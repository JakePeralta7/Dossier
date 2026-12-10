"""Train-profile object storage: listing discovery + per-episode materialize.

The fake boto3 client paginates at 2 keys so exhaustion is exercised, and
the discovery test runs the real ASD loader against the materialized tree.
"""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Any

import psycopg
import pytest

from app.core.ids import new_uuid7
from dossier_training import worker as train_worker
from dossier_training.asd.dataset import discover_episodes
from dossier_training.storage import (
    TrainingObjectStore,
    TrainingStorageError,
    materialize_prefix,
)


class FakeClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeS3Client:
    """Dict-backed boto3-shape client with tiny pages and upload failures."""

    def __init__(self, *, page_size: int = 2) -> None:
        self.objects: dict[str, bytes] = {}
        self.page_size = page_size
        self.fail_upload_keys: set[str] = set()

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise FakeClientError("NoSuchKey")
        return {"ContentLength": len(self.objects[Key])}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise FakeClientError("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[Key])}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        if key in self.fail_upload_keys:
            raise RuntimeError("boom")
        self.objects[key] = Path(filename).read_bytes()

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str = "", ContinuationToken: str | None = None
    ) -> dict[str, Any]:
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken) if ContinuationToken else 0
        page = keys[start : start + self.page_size]
        truncated = start + self.page_size < len(keys)
        result: dict[str, Any] = {
            "Contents": [{"Key": key} for key in page],
            "IsTruncated": truncated,
        }
        if truncated:
            result["NextContinuationToken"] = str(start + self.page_size)
        return result

    def delete_objects(self, *, Bucket: str, Delete: dict[str, Any]) -> dict[str, Any]:
        for entry in Delete["Objects"]:
            self.objects.pop(str(entry["Key"]), None)
        return {}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop(Key, None)
        return {}


@pytest.fixture
def client() -> FakeS3Client:
    return FakeS3Client()


@pytest.fixture
def store(client: FakeS3Client) -> TrainingObjectStore:
    return TrainingObjectStore(client, "test-bucket")


EPISODE_TOML = (
    '[[angles]]\nkey = "wide"\npath = "angles/wide.mp4"\nrole = "program"\n'
)


def seed_episode(client: FakeS3Client, workspace: str = "shows/s/ep1") -> None:
    client.objects[f"datasets/{workspace}/episode.toml"] = EPISODE_TOML.encode()
    client.objects[f"datasets/{workspace}/angles/wide.mp4"] = b"video-bytes"
    client.objects[f"datasets/{workspace}/labels/turns.rttm"] = b"turns"
    client.objects[f"datasets/{workspace}/labels/people.json"] = b"[]"


def test_list_keys_exhausts_pages(store: TrainingObjectStore, client: FakeS3Client) -> None:
    for index in range(5):
        client.objects[f"datasets/x/{index}"] = b"x"

    assert store.list_keys("datasets/") == [f"datasets/x/{i}" for i in range(5)]


def test_download_and_upload_round_trip(
    store: TrainingObjectStore, client: FakeS3Client, tmp_path: Path
) -> None:
    source = tmp_path / "best.pt"
    source.write_bytes(b"checkpoint-bytes")

    sha, size = store.upload(source, "runs/asd/run1/best.pt")
    assert sha == hashlib.sha256(b"checkpoint-bytes").hexdigest()
    assert size == len(b"checkpoint-bytes")

    dest = tmp_path / "restored" / "best.pt"
    sha2, size2 = store.download("runs/asd/run1/best.pt", dest)
    assert (sha2, size2) == (sha, size)
    assert dest.read_bytes() == b"checkpoint-bytes"
    assert store.exists("runs/asd/run1/best.pt")
    assert not store.exists("runs/asd/nope.pt")


def test_materialized_tree_feeds_real_discovery(
    store: TrainingObjectStore, client: FakeS3Client, tmp_path: Path
) -> None:
    seed_episode(client)
    scratch = tmp_path / "scratch"

    downloaded = materialize_prefix(store, "datasets", scratch)

    assert scratch / "shows/s/ep1/episode.toml" in downloaded
    specs = discover_episodes(scratch)
    assert [spec.key for spec in specs] == ["shows/s/ep1"]
    assert specs[0].angles[0].path.name == "wide.mp4"


def test_upload_tree_failure_then_shielded_cleanup(
    store: TrainingObjectStore, client: FakeS3Client, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "sub").mkdir(parents=True)
    (run_dir / "best.pt").write_bytes(b"best")
    (run_dir / "sub" / "metrics.json").write_bytes(b"{}")
    client.fail_upload_keys = {"runs/asd/r1/sub/metrics.json"}

    with pytest.raises(TrainingStorageError):
        train_worker._upload_tree(store, run_dir, "runs/asd/r1")
    # The first object landed before the failure; shielded cleanup removes it.
    assert "runs/asd/r1/best.pt" in client.objects

    train_worker._delete_prefix_quietly(store, "runs/asd/r1")
    assert client.objects == {}


def test_resolve_training_datasets_materializes_and_cleans_up(
    store: TrainingObjectStore, client: FakeS3Client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOSSIER_TRAINING_SCRATCH_DIR", str(tmp_path / "scratch-base"))
    seed_episode(client)
    cleanups: list[Path] = []

    root = train_worker._resolve_training_datasets(
        store, {"datasets": True, "models": False, "runs": False}, None, cleanups
    )

    try:
        assert (root / "shows/s/ep1/episode.toml").is_file()
        assert [spec.key for spec in discover_episodes(root)] == ["shows/s/ep1"]
    finally:
        for scratch in cleanups:
            train_worker._remove_scratch(scratch)
    assert not root.exists()


def test_episode_workspace_prefix_legacy_head_walk(
    store: TrainingObjectStore, client: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_episode(client, workspace="shows/s/ep1")
    monkeypatch.setenv(
        "DOSSIER_DATABASE_URL",
        os.environ.get("DOSSIER_TEST_DATABASE_URL", train_worker.database_dsn()),
    )
    show_id = episode_id = recorded_id = None
    with psycopg.connect(train_worker.database_dsn()) as conn, conn.cursor() as cursor:
        cursor.execute(
            "INSERT INTO show (name) VALUES (%s) RETURNING id",
            (f"Train storage {new_uuid7().hex[:8]}",),
        )
        show_id = cursor.fetchone()[0]
        cursor.execute(
            "INSERT INTO episode (show_id, title, status, workspace) "
            "VALUES (%s, 'Legacy', 'ready', '') RETURNING id",
            (show_id,),
        )
        episode_id = cursor.fetchone()[0]
        cursor.execute(
            "INSERT INTO source (episode_id, kind, key, path) "
            "VALUES (%s, 'angle', 'wide', 'shows/s/ep1/angles/wide.mp4')",
            (episode_id,),
        )
        cursor.execute(
            "INSERT INTO episode (show_id, title, status, workspace) "
            "VALUES (%s, 'Recorded', 'ready', 'shows/s/ep2') RETURNING id",
            (show_id,),
        )
        recorded_id = cursor.fetchone()[0]

    try:
        with psycopg.connect(train_worker.database_dsn()) as conn:
            assert (
                train_worker._episode_workspace_prefix(conn, episode_id, store)
                == "datasets/shows/s/ep1"
            )
            assert (
                train_worker._episode_workspace_prefix(conn, recorded_id, store)
                == "datasets/shows/s/ep2"
            )
    finally:
        with psycopg.connect(train_worker.database_dsn()) as conn, conn.cursor() as cursor:
            cursor.execute("DELETE FROM episode WHERE id IN (%s, %s)", (episode_id, recorded_id))
            cursor.execute("DELETE FROM show WHERE id = %s", (show_id,))
