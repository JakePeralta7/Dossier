"""Train-profile object storage: listing discovery + per-episode materialize.

The fake boto3 client paginates at 2 keys so exhaustion is exercised, and
the discovery test runs the real ASD loader against the materialized tree.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import sys
import types
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psycopg
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from app.core.ids import new_uuid7
from app.core.settings_crypto import encrypt_secret
from tests.conftest import TEST_DATABASE_URL, TEST_SETTINGS_KEY

pytest.importorskip("dossier_training")  # training/ is put on sys.path by conftest

from dossier_training import worker as train_worker  # noqa: E402
from dossier_training.asd.dataset import discover_episodes, load_turns  # noqa: E402
from dossier_training.storage import (  # noqa: E402
    TrainingObjectStore,
    TrainingStorageError,
    materialize_prefix,
    resolve_s3_settings,
)


def _database_reachable() -> bool:
    """Short TCP probe of the DSN the test would connect to (no auth attempt)."""

    parsed = urlparse(train_worker.database_dsn())
    try:
        with socket.create_connection(
            (parsed.hostname or "localhost", parsed.port or 5432), timeout=2
        ):
            return True
    except OSError:
        return False


DATABASE_REACHABLE = _database_reachable()
requires_database = pytest.mark.skipif(
    not DATABASE_REACHABLE,
    reason="test database is not reachable at the configured DSN host",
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
        self.delete_error_keys: set[str] = set()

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
            "Contents": [{"Key": key, "Size": len(self.objects[key])} for key in page],
            "IsTruncated": truncated,
        }
        if truncated:
            result["NextContinuationToken"] = str(start + self.page_size)
        return result

    def delete_objects(self, *, Bucket: str, Delete: dict[str, Any]) -> dict[str, Any]:
        errors = []
        for entry in Delete["Objects"]:
            key = str(entry["Key"])
            if key in self.delete_error_keys:
                errors.append({"Key": key, "Code": "AccessDenied"})
            else:
                self.objects.pop(key, None)
        return {"Errors": errors} if errors else {}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop(Key, None)
        return {}


@pytest.fixture
def client() -> FakeS3Client:
    return FakeS3Client()


@pytest.fixture
def store(client: FakeS3Client) -> TrainingObjectStore:
    return TrainingObjectStore(client, "test-bucket")


EPISODE_TOML = '[[angles]]\nkey = "wide"\npath = "angles/wide.mp4"\nrole = "program"\n'


def seed_episode(client: FakeS3Client, workspace: str = "shows/s/ep1") -> None:
    client.objects[f"datasets/{workspace}/episode.toml"] = EPISODE_TOML.encode()
    client.objects[f"datasets/{workspace}/angles/wide.mp4"] = b"video-bytes"
    client.objects[f"datasets/{workspace}/labels/turns.rttm"] = b"turns"
    client.objects[f"datasets/{workspace}/labels/people.json"] = b"[]"


GEN = "0123456789abcdef0123456789abcdef"
OLD_GEN = "fedcba9876543210fedcba9876543210"
GEN_TURNS = b"SPEAKER wide 0 1.000 2.000 <NA> <NA> person_1 <NA> <NA>\n"
GEN_PEOPLE = b'[{"id": "person_1", "name": "Ada"}]'


def seed_episode_generations(client: FakeS3Client, workspace: str = "shows/s/ep1") -> None:
    """S3-mode labels shape: generation tree + pointer, plus stale copies."""

    base = f"datasets/{workspace}"
    client.objects[f"{base}/episode.toml"] = EPISODE_TOML.encode()
    client.objects[f"{base}/angles/wide.mp4"] = b"video-bytes"
    # Stale verbatim top-level copies (e.g. a byte-for-byte datasets cutover)
    # and an older generation must never shadow the current generation.
    client.objects[f"{base}/labels/turns.rttm"] = b"STALE-TURNS"
    client.objects[f"{base}/labels/people.json"] = b'"stale"'
    client.objects[f"{base}/labels/{OLD_GEN}/turns.rttm"] = b"OLD-TURNS"
    client.objects[f"{base}/labels/current"] = GEN.encode()
    manifest = {"generation": GEN, "files": {"turns.rttm": {}, "people.json": {}}}
    client.objects[f"{base}/labels/manifest-{GEN}.json"] = json.dumps(manifest).encode()
    client.objects[f"{base}/labels/{GEN}/turns.rttm"] = GEN_TURNS
    client.objects[f"{base}/labels/{GEN}/people.json"] = GEN_PEOPLE
    client.objects[f"{base}/labels/{GEN}/faces.json"] = b"[]"
    client.objects[f"{base}/labels/{GEN}/turns.uem"] = b"uem"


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
    store: TrainingObjectStore,
    client: FakeS3Client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOSSIER_TRAINING_SCRATCH_DIR", str(tmp_path / "scratch-base"))
    seed_episode(client)
    cleanups: list[Path] = []

    root = train_worker._resolve_training_datasets(store, None, cleanups)

    try:
        assert (root / "shows/s/ep1/episode.toml").is_file()
        assert [spec.key for spec in discover_episodes(root)] == ["shows/s/ep1"]
    finally:
        for scratch in cleanups:
            train_worker._remove_scratch(scratch)
    assert not root.exists()


def test_delete_prefix_retries_per_object_errors(
    store: TrainingObjectStore, client: FakeS3Client
) -> None:
    client.objects["runs/asd/r1/best.pt"] = b"best"
    client.objects["runs/asd/r1/metrics.json"] = b"{}"
    client.delete_error_keys = {"runs/asd/r1/best.pt"}  # bulk fails, single succeeds

    deleted = store.delete_prefix("runs/asd/r1/")

    assert deleted == 2
    assert client.objects == {}


def test_models_upload_cleanup_on_sibling_failure(
    store: TrainingObjectStore, client: FakeS3Client, tmp_path: Path
) -> None:
    """Siblings first, artifact last; failure deletes keys + run prefix."""
    sibling = tmp_path / "thresholds.toml"
    sibling.write_bytes(b"thresholds")
    artifact = tmp_path / "voice.onnx"
    artifact.write_bytes(b"onnx")
    client.objects["runs/voice/r1/best.ckpt"] = b"ckpt"
    client.fail_upload_keys = {"models/voice.onnx"}  # artifact (last) fails

    with pytest.raises(train_worker.WorkerError, match="model upload failed"):
        train_worker._upload_models_or_cleanup(
            store,
            [(sibling, "models/thresholds.toml"), (artifact, "models/voice.onnx")],
            "runs/voice/r1",
        )

    assert client.objects == {}  # sibling and run prefix both cleaned


def test_materialize_episodes_skips_stray_objects_and_enforces_bound(
    store: TrainingObjectStore,
    client: FakeS3Client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOSSIER_TRAINING_SCRATCH_DIR", str(tmp_path / "scratch-base"))
    seed_episode(client)
    client.objects["datasets/stray/junk.bin"] = b"junk"  # no episode.toml above it
    cleanups: list[Path] = []

    root = train_worker._resolve_training_datasets(store, None, cleanups)
    try:
        assert (root / "shows/s/ep1/episode.toml").is_file()
        assert not (root / "stray" / "junk.bin").exists()
    finally:
        for scratch in cleanups:
            train_worker._remove_scratch(scratch)

    # Preflight bound: fail fast before downloading anything.
    monkeypatch.setenv("DOSSIER_TRAINING_SCRATCH_MAX_BYTES", "4")
    cleanups2: list[Path] = []
    with pytest.raises(train_worker.WorkerError, match="exceeds"):
        train_worker._resolve_training_datasets(store, None, cleanups2)
    for scratch in cleanups2:
        assert not list(scratch.rglob("*"))
        train_worker._remove_scratch(scratch)


def test_s3_mode_local_datasets_dir_does_not_shadow_bucket(
    store: TrainingObjectStore,
    client: FakeS3Client,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOSSIER_TRAINING_SCRATCH_DIR", str(tmp_path / "scratch-base"))
    seed_episode(client)
    local_root = tmp_path / "local-datasets"
    local_episode = local_root / "shows/s/ep1"
    local_episode.mkdir(parents=True)
    (local_episode / "episode.toml").write_text("LOCAL-ONLY", encoding="utf-8")
    (local_episode / "local-marker.txt").write_text("marker", encoding="utf-8")
    cleanups: list[Path] = []

    root = train_worker._resolve_training_datasets(store, str(local_root), cleanups)
    try:
        assert (root / "shows/s/ep1/episode.toml").read_text() == EPISODE_TOML
        assert not (root / "shows/s/ep1/local-marker.txt").exists()
    finally:
        for scratch in cleanups:
            train_worker._remove_scratch(scratch)


@requires_database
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


def test_materialize_episodes_flattens_current_labels_generation(
    store: TrainingObjectStore, client: FakeS3Client, tmp_path: Path
) -> None:
    seed_episode_generations(client)
    scratch = tmp_path / "scratch"

    train_worker._materialize_episodes(store, scratch)

    episode = scratch / "shows/s/ep1"
    assert (episode / "labels/turns.rttm").read_bytes() == GEN_TURNS
    assert (episode / "labels/people.json").read_bytes() == GEN_PEOPLE
    assert (episode / "labels/manifest.json").is_file()
    assert not (episode / "labels" / GEN).exists()
    assert not (episode / "labels" / OLD_GEN).exists()
    assert not (episode / "labels/current").exists()
    specs = discover_episodes(scratch)
    assert [turn.speaker for turn in load_turns(specs[0])] == ["person_1"]


def test_eval_materialization_resolves_labels_generation(
    store: TrainingObjectStore, client: FakeS3Client, tmp_path: Path
) -> None:
    seed_episode_generations(client)

    root, scratch = train_worker._resolve_eval_root(
        None,  # type: ignore[arg-type] - the override+s3 branch never uses conn
        None,
        {"dataset_dir": "shows/s/ep1"},
        store,
    )
    try:
        assert (root / "episode.toml").is_file()
        assert (root / "labels/turns.rttm").read_bytes() == GEN_TURNS
        assert not (root / "angles").exists()  # eval never materializes masters
        assert not (root / "labels" / GEN).exists()
    finally:
        train_worker._remove_scratch(scratch)


def test_labels_pointer_manifest_mismatch_fails_closed(
    store: TrainingObjectStore, client: FakeS3Client, tmp_path: Path
) -> None:
    seed_episode_generations(client)
    base = "datasets/shows/s/ep1"
    client.objects[f"{base}/labels/manifest-{GEN}.json"] = json.dumps(
        {"generation": OLD_GEN}
    ).encode()

    with pytest.raises(TrainingStorageError):
        train_worker._materialize_episodes(store, tmp_path / "scratch")


class _RepeatingTokenClient(FakeS3Client):
    def __init__(self) -> None:
        super().__init__()
        self.list_calls = 0

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]:
        self.list_calls += 1
        return {
            "Contents": [{"Key": "datasets/x", "Size": 1}],
            "IsTruncated": True,
            "NextContinuationToken": "same-token",
        }


def test_repeating_continuation_token_fails_closed() -> None:
    client = _RepeatingTokenClient()
    repeating_store = TrainingObjectStore(client, "test-bucket")

    with pytest.raises(TrainingStorageError):
        repeating_store.list_keys("datasets/")
    assert client.list_calls == 2  # bounded: no endless pagination loop

    client.list_calls = 0
    with pytest.raises(TrainingStorageError):
        repeating_store.list_objects("datasets/")
    assert client.list_calls == 2


def test_finalize_metric_paths_mixed_modes(tmp_path: Path) -> None:
    runs_root = tmp_path / "scratch" / "runs"
    models_root = tmp_path / "scratch" / "models"
    datasets_root = tmp_path / "scratch" / "datasets"
    durable = tmp_path / "durable-runs"
    metrics: dict[str, Any] = {
        "checkpoint": str(runs_root / "asd/r1/best.pt"),
        "artifact": str(models_root / "asd.pt"),
        "onnx": str(models_root / "asd.onnx"),
        "config_path": str(runs_root / "voice/r1/config.yaml"),
        "config": {
            "runs_dir": str(runs_root),
            "models_dir": str(models_root),
            "datasets_dir": str(datasets_root),
        },
        "history": [{"log": str(runs_root / "train.log")}],
        "local_checkpoint": str(durable / "best.pt"),
        "name": "asd",
    }

    # runs s3 only: checkpoint/run paths become bucket keys, model and
    # durable-local paths stay verbatim.
    out = train_worker._finalize_metric_paths(metrics, [(runs_root, "runs")])
    assert out["checkpoint"] == "runs/asd/r1/best.pt"
    assert out["config_path"] == "runs/voice/r1/config.yaml"
    assert out["config"]["runs_dir"] == "runs"
    assert out["config"]["datasets_dir"] == str(datasets_root)
    assert out["artifact"] == str(models_root / "asd.pt")
    assert out["local_checkpoint"] == str(durable / "best.pt")
    assert out["history"] == [{"log": "runs/train.log"}]

    replacements = train_worker._metric_path_replacements(
        datasets=datasets_root,
        runs=runs_root,
        models=models_root,
    )
    assert replacements == [
        (datasets_root, "datasets"),
        (runs_root, "runs"),
        (models_root, "models"),
    ]
    out = train_worker._finalize_metric_paths(metrics, replacements)
    assert out["artifact"] == "models/asd.pt"
    assert out["config"] == {
        "runs_dir": "runs",
        "models_dir": "models",
        "datasets_dir": "datasets",
    }
    # Local mode (no replacements) is byte-identical.
    assert train_worker._finalize_metric_paths(metrics, []) == metrics


# ------------------------------------------------- persisted settings reader


def _clear_s3_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in (
        "DOSSIER_S3_ENDPOINT_URL",
        "DOSSIER_S3_BUCKET",
        "DOSSIER_S3_REGION",
        "DOSSIER_S3_ADDRESSING_STYLE",
        "DOSSIER_S3_ACCESS_KEY_FILE",
        "DOSSIER_S3_SECRET_KEY_FILE",
        "DOSSIER_CONFIG_DIR",
    ):
        monkeypatch.delenv(variable, raising=False)


def _clear_settings_rows() -> None:
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(
                text("DELETE FROM settings_values WHERE updated_by = 'training-test'")
            )
            connection.execute(
                text("DELETE FROM settings_secrets WHERE updated_by = 'training-test'")
            )
    finally:
        engine.dispose()


@pytest.fixture
def training_db():
    _clear_settings_rows()

    def seed(values: dict[str, Any] | None = None, secrets: dict[str, str] | None = None) -> None:
        key = os.environ.get("DOSSIER_SETTINGS_KEY", TEST_SETTINGS_KEY)
        engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
        try:
            with engine.begin() as connection:
                for name, value in (values or {}).items():
                    connection.execute(
                        text(
                            "INSERT INTO settings_values (key, value, updated_by) "
                            "VALUES (:key, CAST(:value AS jsonb), 'training-test') "
                            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, "
                            "updated_at = now()"
                        ),
                        {"key": name, "value": json.dumps(value)},
                    )
                for name, plaintext in (secrets or {}).items():
                    connection.execute(
                        text(
                            "INSERT INTO settings_secrets (key, ciphertext, updated_by) "
                            "VALUES (:key, :ciphertext, 'training-test') "
                            "ON CONFLICT (key) DO UPDATE SET ciphertext = EXCLUDED.ciphertext, "
                            "updated_at = now()"
                        ),
                        {"key": name, "ciphertext": encrypt_secret(key, plaintext)},
                    )
        finally:
            engine.dispose()

    yield seed
    _clear_settings_rows()


@pytest.fixture
def training_legacy_db():
    from datetime import UTC, datetime

    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    keys = (
        "s3_endpoint_url",
        "s3_bucket",
        "s3_region",
        "s3_addressing_style",
        "datasets_dir",
        "models_dir",
    )
    try:
        with engine.begin() as connection:
            connection.execute(
                text("DELETE FROM settings_values WHERE key = ANY(:keys)"),
                {"keys": list(keys)},
            )
            connection.execute(
                text("DELETE FROM settings_secrets WHERE key = ANY(:keys)"),
                {"keys": ["s3_access_key", "s3_secret_key"]},
            )
            connection.execute(
                text("UPDATE settings_state SET legacy_imported_at = NULL WHERE id = 1")
            )
    finally:
        engine.dispose()
    yield
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(
                text("DELETE FROM settings_values WHERE key = ANY(:keys)"),
                {"keys": list(keys)},
            )
            connection.execute(
                text("DELETE FROM settings_secrets WHERE key = ANY(:keys)"),
                {"keys": ["s3_access_key", "s3_secret_key"]},
            )
            connection.execute(
                text(
                    "UPDATE settings_state SET legacy_imported_at = :marker, "
                    "revision = revision + 1 WHERE id = 1"
                ),
                {"marker": datetime(2026, 1, 1, tzinfo=UTC)},
            )
    finally:
        engine.dispose()


def test_training_sync_legacy_import_is_safe_and_never_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_legacy_db: Any,
    fake_boto3: dict[str, Any],
) -> None:
    config_dir = tmp_path / "config"
    secrets_dir = config_dir / "secrets"
    secrets_dir.mkdir(parents=True)
    access = secrets_dir / "s3_access_key"
    secret = secrets_dir / "s3_secret_key"
    access.write_text("LEGACY-AKID\n", encoding="utf-8")
    secret.write_text("LEGACY-SECRET\n", encoding="utf-8")
    settings_path = config_dir / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "setup_completed_at": "2026-12-10T00:00:00Z",
                "s3_endpoint_url": "https://legacy.example.test:9000",
                "s3_bucket": "legacy-bucket",
                "datasets_dir": "/legacy/datasets",
                "models_dir": "/legacy/models",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("DOSSIER_MODELS_DIR", "/env/legacy-models")
    # Seed one existing PostgreSQL value: it must never be overridden.
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO settings_values (key, value, updated_by) "
                    "VALUES ('s3_bucket', CAST(:value AS jsonb), 'training-test')"
                ),
                {"value": json.dumps("existing-bucket")},
            )
    finally:
        engine.dispose()

    resolved = resolve_s3_settings()

    assert resolved["bucket"] == "existing-bucket"
    assert resolved["endpoint_url"] == "https://legacy.example.test:9000"
    assert resolved["access_key"] == "LEGACY-AKID"
    assert resolved["secret_key"] == "LEGACY-SECRET"
    assert train_worker.datasets_root() == Path("/legacy/datasets")
    assert train_worker.models_root() == Path("/env/legacy-models")
    assert access.read_text(encoding="utf-8") == "LEGACY-AKID\n"
    assert settings_path.exists()

    # Idempotent: changing legacy sources does not override stored values.
    settings_path.write_text(
        json.dumps({"schema_version": 1, "s3_bucket": "changed-bucket"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_MODELS_DIR", "/env/changed-models")
    assert resolve_s3_settings()["bucket"] == "existing-bucket"
    assert train_worker.models_root() == Path("/env/legacy-models")


def test_training_sync_legacy_import_rejects_style_variants_and_app_loads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_legacy_db: Any,
) -> None:
    from app.config import Settings
    from app.core.settings_sync import read_snapshot_sync

    for style in ("PATH", "Virtual", " virtual "):
        config_dir = tmp_path / f"config-{style.strip() or 'blank'}-{len(style)}"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "settings.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "s3_endpoint_url": "https://legacy.example.test:9000",
                    "s3_bucket": "legacy-bucket",
                    "s3_addressing_style": style,
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(config_dir))
        # Clear imported rows between variant iterations (fixture only cleans at teardown).
        engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
        try:
            with engine.begin() as connection:
                connection.execute(
                    text(
                        "DELETE FROM settings_values WHERE key IN "
                        "('s3_endpoint_url', 's3_bucket', 's3_addressing_style')"
                    )
                )
        finally:
            engine.dispose()

        resolved = resolve_s3_settings()
        assert resolved["endpoint_url"] == "https://legacy.example.test:9000"
        assert resolved["bucket"] == "legacy-bucket"
        assert resolved["addressing_style"] == "path"
        # Invalid style variant is never persisted raw; the app snapshot loads cleanly.
        snapshot = read_snapshot_sync(Settings(_env_file=None))
        assert "s3_addressing_style" not in snapshot.values
        assert snapshot.values["s3_bucket"] == "legacy-bucket"

    # A valid style imports normalized and remains loadable through the app model.
    config_dir = tmp_path / "config-valid-style"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "settings.json").write_text(
        json.dumps({"schema_version": 1, "s3_addressing_style": "virtual"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(config_dir))
    assert resolve_s3_settings()["addressing_style"] == "virtual"
    snapshot = read_snapshot_sync(Settings(_env_file=None))
    assert snapshot.values["s3_addressing_style"] == "virtual"


@pytest.mark.parametrize(
    "case",
    [
        "oversized",
        "non_regular",
        "malformed",
        "wrong_schema",
        "non_string_marker",
    ],
)
def test_training_sync_legacy_import_mirrors_app_file_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_legacy_db: Any,
    case: str,
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    path = config_dir / "settings.json"
    if case == "oversized":
        payload = json.dumps({"schema_version": 1, "s3_bucket": "bucket"})
        path.write_text(payload + (" " * (1024 * 1024 + 1 - len(payload))), encoding="utf-8")
    elif case == "non_regular":
        path.mkdir()
    elif case == "malformed":
        path.write_text("{not-json", encoding="utf-8")
    elif case == "wrong_schema":
        path.write_text(json.dumps({"schema_version": 0, "s3_bucket": "bucket"}), encoding="utf-8")
    else:
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "setup_completed_at": 123,
                    "s3_bucket": "bucket",
                }
            ),
            encoding="utf-8",
        )
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(config_dir))
    monkeypatch.delenv("DOSSIER_S3_BUCKET", raising=False)

    resolved = resolve_s3_settings()
    assert resolved["bucket"] == ""
    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.connect() as connection:
            bucket = connection.execute(
                text("SELECT value FROM settings_values WHERE key = 's3_bucket'")
            ).fetchone()
            marker = connection.execute(
                text("SELECT setup_completed_at FROM settings_state WHERE id = 1")
            ).scalar_one()
            assert bucket is None
            assert marker is None or marker.year == 2026  # baseline marker untouched
    finally:
        engine.dispose()


def test_training_imported_values_validate_through_app_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_legacy_db: Any,
) -> None:
    from app.config import Settings
    from app.core.settings_sync import read_snapshot_sync

    config_dir = tmp_path / "config"
    secrets_dir = config_dir / "secrets"
    secrets_dir.mkdir(parents=True)
    (secrets_dir / "s3_access_key").write_text("AKID-APP-LOAD\n", encoding="utf-8")
    (secrets_dir / "s3_secret_key").write_text("SECRET-APP-LOAD\n", encoding="utf-8")
    (config_dir / "settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "s3_endpoint_url": "  https://legacy.example.test:9000  ",
                "s3_bucket": "  legacy-bucket  ",
                "s3_region": "   ",
                "s3_addressing_style": "",
                "datasets_dir": "/legacy/datasets",
                "models_dir": "/legacy/models",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(config_dir))

    resolved = resolve_s3_settings()
    assert resolved["endpoint_url"] == "https://legacy.example.test:9000"
    assert resolved["bucket"] == "legacy-bucket"
    assert resolved["region"] == "us-east-1"
    assert resolved["addressing_style"] == "path"
    snapshot = read_snapshot_sync(Settings(_env_file=None))
    assert snapshot.values["s3_endpoint_url"] == "https://legacy.example.test:9000"
    assert snapshot.values["s3_bucket"] == "legacy-bucket"
    assert snapshot.values["s3_region"] == "us-east-1"
    assert snapshot.values["s3_addressing_style"] == "path"
    assert snapshot.values["datasets_dir"] == Path("/legacy/datasets")
    assert snapshot.values["models_dir"] == Path("/legacy/models")
    assert snapshot.secrets["s3_access_key"] == "AKID-APP-LOAD"
    assert snapshot.secrets["s3_secret_key"] == "SECRET-APP-LOAD"


def test_training_sync_legacy_import_missing_key_fails_closed_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_legacy_db: Any,
) -> None:
    config_dir = tmp_path / "config"
    secrets_dir = config_dir / "secrets"
    secrets_dir.mkdir(parents=True)
    (secrets_dir / "s3_access_key").write_text("LEGACY-AKID\n", encoding="utf-8")
    (config_dir / "settings.json").write_text(
        json.dumps({"schema_version": 1, "datasets_dir": "/legacy/datasets"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(config_dir))
    monkeypatch.delenv("DOSSIER_SETTINGS_KEY", raising=False)

    with pytest.raises(TrainingStorageError, match="DOSSIER_SETTINGS_KEY"):
        resolve_s3_settings()

    engine = create_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        with engine.connect() as connection:
            count = connection.execute(
                text("SELECT count(*) FROM settings_values WHERE key = 'datasets_dir'")
            ).scalar_one()
            marker = connection.execute(
                text("SELECT legacy_imported_at FROM settings_state WHERE id = 1")
            ).scalar_one()
            assert count == 0
            assert marker is None
    finally:
        engine.dispose()


def test_training_cli_paths_read_postgres_and_ignore_env(
    monkeypatch: pytest.MonkeyPatch, training_db: Any
) -> None:
    import argparse

    from dossier_training.asd.config import (
        add_export_arguments,
        add_train_arguments,
        export_models_dir_from_args,
    )
    from dossier_training.asd.config import (
        train_config_from_args as asd_config_from_args,
    )
    from dossier_training.voice.config import (
        add_export_voice_arguments,
        add_train_voice_arguments,
        export_config_from_args,
    )
    from dossier_training.voice.config import (
        train_config_from_args as voice_config_from_args,
    )
    from dossier_training.voice.ecapa import (
        add_export_ecapa_arguments,
        ecapa_config_from_args,
    )

    monkeypatch.setenv("DOSSIER_DATASETS_DIR", "/env/datasets")
    monkeypatch.setenv("DOSSIER_MODELS_DIR", "/env/models")
    training_db({"datasets_dir": "/pg/datasets", "models_dir": "/pg/models"})

    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    args = parser.parse_args([])
    assert asd_config_from_args(args).datasets_dir == Path("/pg/datasets")
    explicit = parser.parse_args(["--datasets", "/cli/datasets"])
    assert asd_config_from_args(explicit).datasets_dir == Path("/cli/datasets")

    export_parser = argparse.ArgumentParser()
    add_export_arguments(export_parser)
    export_args = export_parser.parse_args([])
    assert export_models_dir_from_args(export_args) == Path("/pg/models")
    explicit_models = export_parser.parse_args(["--models-dir", "/cli/models"])
    assert export_models_dir_from_args(explicit_models) == Path("/cli/models")

    voice_parser = argparse.ArgumentParser()
    add_train_voice_arguments(voice_parser)
    voice_args = voice_parser.parse_args([])
    voice_cfg = voice_config_from_args(voice_args)
    assert voice_cfg.datasets_dir == Path("/pg/datasets")
    assert voice_cfg.models_dir == Path("/pg/models")

    voice_export_parser = argparse.ArgumentParser()
    add_export_voice_arguments(voice_export_parser)
    voice_export_args = voice_export_parser.parse_args(
        ["--export-voice-checkpoint", "/tmp/checkpoint.ckpt"]
    )
    assert export_config_from_args(voice_export_args).models_dir == Path("/pg/models")

    ecapa_parser = argparse.ArgumentParser()
    add_export_ecapa_arguments(ecapa_parser)
    ecapa_args = ecapa_parser.parse_args(["--ecapa-checkpoint", "/tmp/ckpt"])
    assert ecapa_config_from_args(ecapa_args).models_dir == Path("/pg/models")


def test_training_reader_defaults_and_ignores_env(
    monkeypatch: pytest.MonkeyPatch, training_db: Any
) -> None:
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv("DOSSIER_S3_ENDPOINT_URL", "https://env.example.test:9000")
    monkeypatch.setenv("DOSSIER_S3_BUCKET", "env-bucket")
    monkeypatch.setenv("DOSSIER_S3_REGION", "env-region-1")
    monkeypatch.setenv("DOSSIER_S3_ADDRESSING_STYLE", "virtual")

    resolved = resolve_s3_settings()

    assert resolved["endpoint_url"] == ""
    assert resolved["bucket"] == ""
    assert resolved["region"] == "us-east-1"
    assert resolved["addressing_style"] == "path"
    assert resolved["access_key"] is None
    assert resolved["secret_key"] is None


def test_training_reader_uses_postgres_values_and_secrets(
    monkeypatch: pytest.MonkeyPatch, training_db: Any, tmp_path: Path
) -> None:
    _clear_s3_env(monkeypatch)
    # A legacy file/env with different values must be ignored now.
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "s3_endpoint_url": "https://file.example.test:9000",
                "s3_bucket": "file-bucket",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("DOSSIER_S3_BUCKET", "env-bucket")
    training_db(
        {
            "s3_endpoint_url": "https://db.example.test:9000",
            "s3_bucket": "db-bucket",
            "s3_region": "eu-db-1",
            "s3_addressing_style": "virtual",
        },
        {"s3_access_key": "AKID-DB", "s3_secret_key": "SECRET-DB"},
    )

    resolved = resolve_s3_settings()

    assert resolved["endpoint_url"] == "https://db.example.test:9000"
    assert resolved["bucket"] == "db-bucket"
    assert resolved["region"] == "eu-db-1"
    assert resolved["addressing_style"] == "virtual"
    assert resolved["access_key"] == "AKID-DB"
    assert resolved["secret_key"] == "SECRET-DB"


def test_training_worker_roots_read_postgres_and_ignore_env(
    monkeypatch: pytest.MonkeyPatch, training_db: Any
) -> None:
    monkeypatch.setenv("DOSSIER_DATASETS_DIR", "/env/datasets")
    monkeypatch.setenv("DOSSIER_MODELS_DIR", "/env/models")
    training_db(
        {
            "datasets_dir": "/pg/datasets",
            "models_dir": "/pg/models",
        }
    )

    assert train_worker.datasets_root() == Path("/pg/datasets")
    assert train_worker.models_root() == Path("/pg/models")


def test_training_reader_missing_settings_key_fails_closed(
    monkeypatch: pytest.MonkeyPatch, training_db: Any
) -> None:
    _clear_s3_env(monkeypatch)
    training_db(
        {"s3_endpoint_url": "https://db.example.test:9000", "s3_bucket": "db-bucket"},
        {"s3_access_key": "AKID-DB", "s3_secret_key": "SECRET-DB"},
    )
    monkeypatch.delenv("DOSSIER_SETTINGS_KEY", raising=False)

    with pytest.raises(TrainingStorageError) as caught:
        resolve_s3_settings()

    assert "DOSSIER_SETTINGS_KEY" in str(caught.value)
    assert "AKID-DB" not in str(caught.value)
    assert "SECRET-DB" not in str(caught.value)


def test_training_reader_wrong_settings_key_fails_closed_without_leaking(
    monkeypatch: pytest.MonkeyPatch, training_db: Any
) -> None:
    _clear_s3_env(monkeypatch)
    training_db(
        {"s3_endpoint_url": "https://db.example.test:9000", "s3_bucket": "db-bucket"},
        {"s3_access_key": "AKID-DB", "s3_secret_key": "SECRET-DB"},
    )
    monkeypatch.setenv("DOSSIER_SETTINGS_KEY", "wrong-key-0123456789abcdef0123456789abcdef")

    with pytest.raises(TrainingStorageError) as caught:
        resolve_s3_settings()

    message = str(caught.value)
    assert "cannot be decrypted" in message
    assert "AKID-DB" not in message
    assert "SECRET-DB" not in message


def test_training_reader_store_unavailable_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_s3_env(monkeypatch)
    monkeypatch.setenv(
        "DOSSIER_DATABASE_URL",
        "postgresql+psycopg://dossier:invalid@127.0.0.1:1/nonexistent",
    )

    with pytest.raises(TrainingStorageError) as caught:
        resolve_s3_settings()

    assert "settings store is unavailable" in str(caught.value)


class _FakeBotocoreConfig:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


@pytest.fixture
def fake_boto3(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stub boto3/botocore in sys.modules; yields the captured client kwargs."""

    captured: dict[str, Any] = {}
    fake_client = FakeS3Client()
    boto3 = types.ModuleType("boto3")

    def client(service: str, **kwargs: Any) -> FakeS3Client:
        captured["service"] = service
        captured.update(kwargs)
        return fake_client

    boto3.client = client  # type: ignore[attr-defined]
    botocore = types.ModuleType("botocore")
    config_module = types.ModuleType("botocore.config")
    config_module.Config = _FakeBotocoreConfig  # type: ignore[attr-defined]
    botocore.config = config_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setitem(sys.modules, "botocore", botocore)
    monkeypatch.setitem(sys.modules, "botocore.config", config_module)
    return captured


@pytest.mark.parametrize(
    ("persisted_endpoint", "expected_endpoint"),
    [
        ("https://db.example.test:9000", "https://db.example.test:9000"),
        ("db.example.test:9000", "http://db.example.test:9000"),
    ],
    ids=["explicit-https", "schemesless-defaults-to-http"],
)
def test_training_from_env_reads_persisted_db(
    monkeypatch: pytest.MonkeyPatch,
    training_db: Any,
    fake_boto3: dict[str, Any],
    persisted_endpoint: str,
    expected_endpoint: str,
) -> None:
    _clear_s3_env(monkeypatch)
    training_db(
        {
            "s3_endpoint_url": persisted_endpoint,
            "s3_bucket": "db-bucket",
            "s3_addressing_style": "virtual",
        },
        {"s3_access_key": "AKID-DB", "s3_secret_key": "SECRET-DB"},
    )

    store = TrainingObjectStore.from_env()

    assert store._bucket == "db-bucket"  # noqa: SLF001 - no public accessor
    assert fake_boto3["service"] == "s3"
    assert fake_boto3["endpoint_url"] == expected_endpoint
    assert fake_boto3["aws_access_key_id"] == "AKID-DB"
    assert fake_boto3["aws_secret_access_key"] == "SECRET-DB"
    assert fake_boto3["config"].kwargs["s3"] == {"addressing_style": "virtual"}
