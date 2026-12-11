"""Train-worker helpers and a synthetic eval end-to-end proof.

The integration test writes committed rows to the disposable test database
because the worker uses its own psycopg connection (the app test fixture's
transaction is invisible to it). Every row it creates is deleted in ``finally``.
"""

from __future__ import annotations

import os
import socket
import uuid
from pathlib import Path
from urllib.parse import urlparse

import psycopg
import pytest

from app.core.ids import new_uuid7

pytest.importorskip("dossier_training")  # training/ is put on sys.path by conftest

from dossier_training import worker as train_worker  # noqa: E402
from dossier_training.eval import Segment, build_report  # noqa: E402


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


def _write_bundle(root: Path, reference: str) -> None:
    (root / "labels").mkdir(parents=True)
    (root / "angles").mkdir()
    (root / "episode.toml").write_text('kind = "bundle"\n', encoding="utf-8")
    (root / "labels" / "turns.rttm").write_text(reference, encoding="utf-8")


def test_worker_settings_use_the_train_queue() -> None:
    assert train_worker.WorkerSettings.queue_name == "train"
    assert train_worker.WorkerSettings.functions == [
        train_worker.eval_run,
        train_worker.train_asd,
        train_worker.train_voice,
    ]


def test_build_hypothesis_keeps_unknown_matches() -> None:
    hypothesis = train_worker.build_hypothesis(
        [
            train_worker.TurnRow(cluster="cluster_2", start_s=1.0, end_s=2.0),
            train_worker.TurnRow(cluster="cluster_1", start_s=0.0, end_s=1.0),
        ],
        [
            train_worker.MatchRow(cluster="cluster_1", person_id="person-a"),
            train_worker.MatchRow(cluster="cluster_2", person_id=None),
        ],
    )

    assert [(segment.speaker, segment.start_s) for segment in hypothesis.segments] == [
        ("cluster_1", 0.0),
        ("cluster_2", 1.0),
    ]
    assert hypothesis.mapping == {"cluster_1": "person-a", "cluster_2": None}


def test_derive_dataset_dir_finds_the_manifest(tmp_path: Path) -> None:
    datasets = tmp_path / "datasets"
    root = datasets / "shows" / "s" / "ep"
    _write_bundle(root, "")

    found = train_worker.derive_dataset_dir(
        datasets, ["shows/s/ep/angles/wide.mp4"]
    )
    assert found == root.resolve()
    assert train_worker.derive_dataset_dir(datasets, ["../outside/a.mp4"]) is None
    assert train_worker.derive_dataset_dir(datasets, ["shows/s/other/a.mp4"]) is None


def test_metrics_from_report_keeps_the_report_shape() -> None:
    episode_id = new_uuid7()
    report = build_report(
        [
            Segment(start_s=0.0, end_s=1.0, speaker="person-a"),
            Segment(start_s=1.0, end_s=2.0, speaker="person-b"),
        ],
        [
            Segment(start_s=0.0, end_s=2.0, speaker="cluster_1"),
        ],
        {"cluster_1": "person-a"},
    )

    metrics = train_worker.metrics_from_report(report, episode_id)

    assert metrics["der"]["der"] > 0
    assert metrics["identification"]["micro"]["f1"] < 1
    assert "confused with person" in metrics["worst_failure"]
    assert metrics["episode_id"] == str(episode_id)
    assert metrics["summary"].startswith("Dossier eval report")


@requires_database
async def test_eval_run_evaluates_and_stores_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = tmp_path / "datasets"
    root = datasets / "shows" / "s" / "ep"
    person_a = str(uuid.uuid4())
    person_b = str(uuid.uuid4())
    reference = (
        f"SPEAKER ep 1 0.000000 2.000000 <NA> <NA> {person_a} <NA> <NA>\n"
        f"SPEAKER ep 1 2.000000 2.000000 <NA> <NA> {person_b} <NA> <NA>\n"
    )
    _write_bundle(root, reference)
    monkeypatch.setenv("DOSSIER_DATASETS_DIR", str(datasets))

    from dossier_training.storage import TrainingObjectStore
    from tests.test_training_storage import FakeS3Client

    client = FakeS3Client()
    for path in root.rglob("*"):
        if path.is_file():
            key = f"datasets/{path.relative_to(datasets).as_posix()}"
            client.objects[key] = path.read_bytes()
    monkeypatch.setattr(
        train_worker, "create_store_from_env", lambda: TrainingObjectStore(client, "bucket")
    )
    monkeypatch.setenv(
        "DOSSIER_DATABASE_URL",
        os.environ.get("DOSSIER_TEST_DATABASE_URL", train_worker.database_dsn()),
    )

    show_id = episode_id = model_id = job_id = None
    with psycopg.connect(train_worker.database_dsn()) as conn, conn.cursor() as cursor:
        cursor.execute(
            "INSERT INTO show (name) VALUES (%s) RETURNING id",
            (f"Synthetic eval {new_uuid7().hex[:8]}",),
        )
        show_id = cursor.fetchone()[0]
        cursor.execute(
            "INSERT INTO person (id, show_id, name) VALUES (%s, %s, 'Synthetic host')",
            (uuid.UUID(person_a), show_id),
        )
        cursor.execute(
            "INSERT INTO episode (show_id, title, status) "
            "VALUES (%s, %s, 'ready') RETURNING id",
            (show_id, "Held out"),
        )
        episode_id = cursor.fetchone()[0]
        cursor.execute(
            "INSERT INTO source (episode_id, kind, key, path) "
            "VALUES (%s, 'angle', 'wide', 'shows/s/ep/angles/wide.mp4')",
            (episode_id,),
        )
        cursor.execute(
            "INSERT INTO model (kind, name, version, path) "
            "VALUES ('voice', %s, 'v1', '') RETURNING id",
            (f"synthetic-{new_uuid7().hex[:8]}",),
        )
        model_id = cursor.fetchone()[0]
        cursor.execute(
            "INSERT INTO job (episode_id, kind, status, progress, message, input_hash) "
            "VALUES (%s, 'eval_run', 'queued', 0, '', '') RETURNING id",
            (episode_id,),
        )
        job_id = cursor.fetchone()[0]
        cursor.executemany(
            "INSERT INTO speaker_turn "
            "(episode_id, cluster, start_s, end_s, origin, confidence) "
            "VALUES (%s, %s, %s, %s, 'model', 0.9)",
            [
                (episode_id, "cluster_1", 0.0, 2.0),
                (episode_id, "cluster_2", 2.0, 4.0),
            ],
        )
        cursor.executemany(
            "INSERT INTO person_match "
            "(episode_id, cluster, person_id, score, margin, method, confirmed) "
            "VALUES (%s, %s, %s, 0.9, 0.2, 'model', false)",
            [
                (episode_id, "cluster_1", uuid.UUID(person_a)),
                (episode_id, "cluster_2", uuid.UUID(person_a)),
            ],
        )

    try:
        metrics = await train_worker.eval_run(
            {"job_id": str(job_id)}, str(model_id), str(episode_id), {}
        )

        assert metrics["der"]["der"] > 0.0
        assert metrics["identification"]["micro"]["f1"] < 1.0
        assert "confused with person" in metrics["worst_failure"]
        assert person_b in metrics["worst_failure"]

        with psycopg.connect(train_worker.database_dsn()) as conn, conn.cursor() as cursor:
            cursor.execute(
                "SELECT metrics FROM model WHERE id = %s", (model_id,)
            )
            stored = cursor.fetchone()[0]
            cursor.execute(
                "SELECT status, message FROM job WHERE id = %s", (job_id,)
            )
            status, message = cursor.fetchone()

        assert stored["der"] == metrics["der"]
        assert stored["identification"]["micro"] == metrics["identification"]["micro"]
        assert "confused with person" in stored["worst_failure"]
        assert status == "succeeded"
        assert message
    finally:
        with psycopg.connect(train_worker.database_dsn()) as conn, conn.cursor() as cursor:
            cursor.execute("DELETE FROM job WHERE id = %s", (job_id,))
            cursor.execute("DELETE FROM model WHERE id = %s", (model_id,))
            cursor.execute("DELETE FROM show WHERE id = %s", (show_id,))


def test_eval_params_reject_bad_numbers() -> None:
    with pytest.raises(train_worker.WorkerError, match="frame_s"):
        train_worker._eval_params({"frame_s": 0})
    with pytest.raises(train_worker.WorkerError, match="collar_s"):
        train_worker._eval_params({"collar_s": -1})
    assert train_worker._eval_params({"keep_overlap": True})[
        "ignore_overlap"
    ] is False


@requires_database
def test_eval_needs_an_episode_or_dataset_dir() -> None:
    with (
        psycopg.connect(train_worker.database_dsn()) as conn,
        pytest.raises(train_worker.WorkerError, match="episode_id or params"),
    ):
        train_worker._resolve_eval_root(conn, None, {}, object())  # type: ignore[arg-type]


@requires_database
async def test_eval_failure_marks_the_job_failed_with_the_exception() -> None:
    with psycopg.connect(train_worker.database_dsn()) as conn, conn.cursor() as cursor:
        cursor.execute(
            "INSERT INTO job (episode_id, kind, status, progress, message, input_hash) "
            "VALUES (NULL, 'eval_run', 'queued', 0, '', '') RETURNING id"
        )
        job_id = cursor.fetchone()[0]

    try:
        with pytest.raises(train_worker.WorkerError, match="was not found"):
            await train_worker.eval_run(
                {"job_id": str(job_id)}, str(new_uuid7()), None, {}
            )

        with psycopg.connect(train_worker.database_dsn()) as conn, conn.cursor() as cursor:
            cursor.execute(
                "SELECT status, message FROM job WHERE id = %s", (job_id,)
            )
            status, message = cursor.fetchone()

        assert status == "failed"
        assert "WorkerError" in message
        assert "was not found" in message
    finally:
        with psycopg.connect(train_worker.database_dsn()) as conn, conn.cursor() as cursor:
            cursor.execute("DELETE FROM job WHERE id = %s", (job_id,))
