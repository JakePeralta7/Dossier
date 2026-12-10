"""Train-profile arq worker: evaluate a held-out episode and fine-tune models.

This module lives in the separate ``training/`` environment. ``app/`` never
imports it; it talks to Postgres through psycopg directly instead of the app's
ORM. Importing it is torch-free and OpenCV-free: the eval task is pure numpy and
the ASD/voice tasks import their trainers inside the task body.

The API creates the ``model`` row and the ``job`` row, then enqueues ``eval_run``,
``train_asd`` or ``train_voice`` on the ``train`` queue. This worker marks the
job running, does the work in a thread, writes ``model.path``/``model.metrics``,
and finishes the job. ``train_asd`` fine-tunes on the dataset and exports a
TorchScript artifact; ``train_voice`` fine-tunes ERes2Net, exports ``voice.onnx``,
calibrates ``match_floor``/``match_margin`` leave-one-episode-out, and records
the identification metrics and thresholds on the model row.

Run it with::

    PYTHONPATH=training python -m dossier_training.worker
    # or, in Compose
    docker compose --profile train up train
"""


from __future__ import annotations

import asyncio
import logging
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
from arq.connections import RedisSettings
from psycopg.types.json import Jsonb

from .eval import AsdFrame, Segment, build_report, load_asd, load_rttm
from .lineage import artifact_lineage
from .storage import (
    DATASETS_PREFIX,
    MODELS_PREFIX,
    RUNS_PREFIX,
    TrainingObjectStore,
    TrainingStorageError,
    create_store_from_env,
    materialize_prefix,
    materialized_relative,
    resolve_label_generations,
    s3_backends_from_env,
)

logger = logging.getLogger("dossier.train")

DEFAULT_DATABASE_URL = (
    "postgresql+psycopg://dossier:dossier@localhost:5432/dossier"
)
DEFAULT_VALKEY_URL = "redis://localhost:6379/0"
DEFAULT_DATASETS_DIR = Path("/data/datasets")
DEFAULT_MODELS_DIR = Path("/data/models")
DEFAULT_RUNS_DIR = Path("/data/runs")
DEFAULT_QUEUE_NAME = "train"
SPEC_NAME = "episode.toml"
LABELS_NAME = "turns.rttm"
_MAX_MESSAGE = 4000


class WorkerError(RuntimeError):
    """A run cannot proceed; the message is written to the job row."""


@dataclass(frozen=True, slots=True)
class TurnRow:
    """One ``speaker_turn`` row as the hypothesis builder needs it."""

    cluster: str
    start_s: float
    end_s: float


@dataclass(frozen=True, slots=True)
class MatchRow:
    """One ``person_match`` row; ``person_id`` ``None`` means unknown."""

    cluster: str
    person_id: str | None


@dataclass(frozen=True, slots=True)
class Hypothesis:
    """The RTTM-side segments plus the cluster-to-person mapping."""

    segments: tuple[Segment, ...]
    mapping: dict[str, str | None]


def database_dsn() -> str:
    """``DOSSIER_DATABASE_URL`` without the SQLAlchemy driver suffix."""

    url = os.environ.get("DOSSIER_DATABASE_URL", DEFAULT_DATABASE_URL)
    for prefix in ("postgresql+psycopg://", "postgresql+asyncpg://"):
        if url.startswith(prefix):
            return "postgresql://" + url[len(prefix) :]
    return url


def datasets_root() -> Path:
    return Path(os.environ.get("DOSSIER_DATASETS_DIR", str(DEFAULT_DATASETS_DIR)))


def models_root() -> Path:
    return Path(os.environ.get("DOSSIER_MODELS_DIR", str(DEFAULT_MODELS_DIR)))


def runs_root() -> Path:
    return Path(os.environ.get("DOSSIER_RUNS_DIR", str(DEFAULT_RUNS_DIR)))


# --------------------------------------------------------- object-store mode
#
# With a storage backend on s3 the bucket is authoritative and the local
# trees become scratch: datasets are discovered by listing ``datasets/``
# keys and materialized per episode (the loaders need seekable files, so a
# pure listing rewrite cannot feed OpenCV/ffmpeg - see docs/storage.md for
# the ruling), runs and exported models are staged locally, PUT to
# ``runs/``/``models/`` keys, and the staging trees are removed. Local
# mode below is byte-identical to the historical behavior.


def _training_store(
    store: TrainingObjectStore | None = None,
    backends: dict[str, bool] | None = None,
) -> tuple[TrainingObjectStore | None, dict[str, bool]]:
    """Resolve ``(store, backends)``; an injected store wins (tests)."""

    resolved = backends if backends is not None else s3_backends_from_env()
    if store is not None:
        return store, resolved
    if not any(resolved.values()):
        return None, resolved
    return create_store_from_env(), resolved


def _scratch_base() -> Path:
    override = os.environ.get("DOSSIER_TRAINING_SCRATCH_DIR", "").strip()
    if override:
        return Path(override)
    return runs_root() / ".training-scratch"


def _make_scratch() -> Path:
    base = _scratch_base()
    base.mkdir(parents=True, exist_ok=True)
    scratch = base / uuid4().hex
    scratch.mkdir()
    return scratch


def _remove_scratch(path: Path | None) -> None:
    if path is not None:
        shutil.rmtree(path, ignore_errors=True)


def _delete_prefix_quietly(store: TrainingObjectStore, prefix: str) -> None:
    """Best-effort partial-upload cleanup; never masks the real failure."""

    try:
        store.delete_prefix(prefix)
    except Exception:  # noqa: BLE001 - cleanup must not replace the error
        logger.warning("could not clean up partial bucket prefix %s", prefix)


def _upload_tree(
    store: TrainingObjectStore, local_dir: Path, key_prefix: str
) -> dict[str, tuple[str, str, int]]:
    """PUT one local tree under ``key_prefix``; returns rel -> (key, sha, size)."""

    uploaded: dict[str, tuple[str, str, int]] = {}
    base = Path(local_dir)
    for path in sorted(p for p in base.rglob("*") if p.is_file()):
        relative = path.relative_to(base).as_posix()
        key = f"{key_prefix}/{relative}"
        sha256, size = store.upload(path, key)
        uploaded[relative] = (key, sha256, size)
    return uploaded


def _finalize_metric_paths(
    metrics: Mapping[str, Any],
    replacements: Sequence[tuple[Path, str]],
) -> dict[str, Any]:
    """Rewrite scratch-staging paths in metrics to their stored location.

    Trainers record absolute paths (checkpoint, exported artifacts, run
    logs, config roots) captured while a root was staged in scratch. When
    that root is bucket-backed the stored location is its bucket key;
    when it is local the path is durable and kept verbatim. ``replacements``
    carries only the scratch-staged roots as ``(local root, bucket
    prefix)`` pairs, so every mode combination finalizes correctly and a
    mixed-mode run never persists a DB path into deleted scratch.
    """

    if not replacements:
        return dict(metrics)
    resolved = [(Path(root).resolve(), prefix.strip("/")) for root, prefix in replacements]

    def _rewrite(value: Any) -> Any:
        if isinstance(value, str):
            try:
                candidate = Path(value).resolve()
            except (OSError, RuntimeError, ValueError):
                return value
            for root, prefix in resolved:
                try:
                    relative = candidate.relative_to(root)
                except ValueError:
                    continue
                if relative == Path("."):
                    return prefix
                return f"{prefix}/{relative.as_posix()}"
            return value
        if isinstance(value, Mapping):
            return {key: _rewrite(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_rewrite(item) for item in value]
        return value

    rewritten = _rewrite(dict(metrics))
    assert isinstance(rewritten, dict)
    return rewritten


def _metric_path_replacements(
    store: TrainingObjectStore | None,
    backends: Mapping[str, bool],
    *,
    datasets: Path,
    runs: Path,
    models: Path,
) -> list[tuple[Path, str]]:
    """Scratch roots a finished run must rewrite to bucket keys in metrics."""

    replacements: list[tuple[Path, str]] = []
    if store is not None and backends.get("datasets", False):
        replacements.append((Path(datasets), DATASETS_PREFIX))
    if store is not None and backends.get("runs", False):
        replacements.append((Path(runs), RUNS_PREFIX))
    if store is not None and backends.get("models", False):
        replacements.append((Path(models), MODELS_PREFIX))
    return replacements


def _scratch_max_bytes() -> int:
    """The materialization bound (``DOSSIER_TRAINING_SCRATCH_MAX_BYTES``)."""

    raw = os.environ.get("DOSSIER_TRAINING_SCRATCH_MAX_BYTES", "").strip()
    if not raw:
        return 64 * 1024 * 1024 * 1024
    try:
        value = int(raw)
    except ValueError:
        raise WorkerError(
            "DOSSIER_TRAINING_SCRATCH_MAX_BYTES must be an integer byte count"
        ) from None
    if value <= 0:
        raise WorkerError("DOSSIER_TRAINING_SCRATCH_MAX_BYTES must be positive")
    return value


def _materialize_episodes(store: TrainingObjectStore, scratch: Path) -> int:
    """Download every discovered episode's tree into scratch (bounded).

    Discovery is the exhaustive ``datasets/`` listing; an episode is a
    prefix holding an ``episode.toml``. Only objects under discovered
    episode prefixes download - stray/orphan objects never enter the
    train container. The summed listing sizes are preflighted against
    ``DOSSIER_TRAINING_SCRATCH_MAX_BYTES`` *before* any download, so an
    over-bound corpus fails fast instead of filling the scratch volume.
    Returns the number of objects downloaded.
    """

    entries = store.list_objects(f"{DATASETS_PREFIX}/")
    prefixes = sorted(
        {
            key[: -len(f"/{SPEC_NAME}")]
            for key, _size in entries
            if key.endswith(f"/{SPEC_NAME}")
        }
    )

    def _selected(key: str) -> bool:
        return any(key.startswith(f"{prefix}/") for prefix in prefixes)

    # Resolve s3 label generations under discovered episodes only, then
    # map the current generation onto the flat layout the loaders read;
    # stale verbatim copies and non-current generations never land.
    generations = resolve_label_generations(
        store, [key for key, _size in entries if _selected(key)]
    )
    selected: list[tuple[str, Path]] = []
    total = 0
    for key, size in entries:
        if not _selected(key):
            continue
        relative = materialized_relative(
            key, f"{DATASETS_PREFIX}/", generations
        )
        if relative is None:
            continue
        selected.append((key, relative))
        total += size
    bound = _scratch_max_bytes()
    if total > bound:
        raise WorkerError(
            f"materializing {len(prefixes)} episode(s) needs {total} bytes, "
            f"which exceeds the DOSSIER_TRAINING_SCRATCH_MAX_BYTES bound "
            f"({bound}); raise it or train on a subset"
        )
    downloaded = 0
    for key, relative in selected:
        parts = relative.parts
        if not parts or any(part in {"", ".", ".."} for part in parts):
            raise WorkerError("dataset materialization failed: invalid object key")
        store.download(key, scratch.joinpath(*parts))
        downloaded += 1
    return downloaded


def _resolve_training_datasets(
    store: TrainingObjectStore | None,
    backends: dict[str, bool],
    explicit: Any,
    cleanups: list[Path],
) -> Path:
    """The local datasets root a training run reads (materializing on s3).

    In ``s3`` mode the bucket is authoritative: an explicit local
    ``datasets_dir`` never shadows it (it is still type-validated, then
    ignored), and discovered episodes are materialized per-episode into
    bounded scratch mirroring the local tree - episode keys and
    ``episode.toml``-relative media paths resolve exactly as on disk.
    In local mode the historical resolution is unchanged.
    """

    candidate: Path | None = None
    if explicit is not None:
        candidate = _resolve_dir(
            explicit, "datasets_dir", datasets_root(), datasets_root()
        )
    if not (store is not None and backends.get("datasets")):
        return candidate if candidate is not None else datasets_root()

    assert store is not None  # narrowed by the backend check above
    scratch = _make_scratch()
    cleanups.append(scratch)
    try:
        _materialize_episodes(store, scratch)
    except TrainingStorageError as exc:
        raise WorkerError(f"dataset materialization failed: {exc}") from exc
    return scratch


def _delete_key_quietly(store: TrainingObjectStore, key: str) -> None:
    """Best-effort single-object cleanup; never masks the real failure."""

    try:
        store.delete(key)
    except Exception:  # noqa: BLE001 - cleanup must not replace the error
        logger.warning("could not clean up partial bucket object %s", key)


def _upload_models_or_cleanup(
    store: TrainingObjectStore,
    uploads: Sequence[tuple[Path, str]],
    run_prefix: str | None,
) -> None:
    """PUT model files in order, artifact last; clean up on any failure.

    Callers list siblings before the artifact itself (the publish
    authority the model row points at), so the live key only flips once
    every sibling is in place - a mid-set failure can never leave a
    mixed generation serving. On failure every key uploaded so far and
    the run prefix (when the run tree was already PUT) are quietly
    deleted before the ``WorkerError`` propagates.
    """

    uploaded_keys: list[str] = []
    try:
        for path, key in uploads:
            store.upload(Path(path), key)
            uploaded_keys.append(key)
    except TrainingStorageError as exc:
        for key in uploaded_keys:
            _delete_key_quietly(store, key)
        if run_prefix is not None:
            _delete_prefix_quietly(store, run_prefix)
        raise WorkerError(f"model upload failed: {exc}") from exc


def build_hypothesis(
    turns: Sequence[TurnRow], matches: Sequence[MatchRow]
) -> Hypothesis:
    """Build hypothesis segments and the cluster mapping from DB rows.

    Segment order is deterministic ``(start_s, cluster)``; the mapping includes
    every matched cluster, including unconfirmed rows, and maps a NULL person to
    ``None`` (unknown).
    """

    segments = tuple(
        sorted(
            (
                Segment(
                    start_s=float(turn.start_s),
                    end_s=float(turn.end_s),
                    speaker=turn.cluster,
                )
                for turn in turns
            ),
            key=lambda segment: (segment.start_s, segment.speaker, segment.end_s),
        )
    )
    mapping: dict[str, str | None] = {}
    for match in sorted(matches, key=lambda row: row.cluster):
        mapping[match.cluster] = match.person_id
    return Hypothesis(segments=segments, mapping=mapping)


def derive_dataset_dir(
    root: Path, source_paths: Sequence[str]
) -> Path | None:
    """The nearest ancestor of a source with an ``episode.toml`` manifest."""

    base = Path(root).resolve()
    for raw in source_paths:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = base / candidate
        try:
            path = candidate.resolve()
        except OSError:  # pragma: no cover - Windows odd names
            continue
        if not path.is_relative_to(base):
            continue
        for parent in (path.parent, *path.parents):
            if not parent.is_relative_to(base):
                break
            if (parent / SPEC_NAME).is_file():
                return parent
    return None


def metrics_from_report(
    report: Mapping[str, Any], episode_id: UUID | None = None
) -> dict[str, Any]:
    """The JSONB payload for ``model.metrics``.

    The eval report is stored verbatim (its top-level ``der``,
    ``identification``, ``asd``, ``worst_failure`` and ``summary`` keys are what
    the metrics page reads); the episode id is additive context.
    """

    metrics: dict[str, Any] = dict(report)
    if episode_id is not None:
        metrics["episode_id"] = str(episode_id)
    return metrics


# ----------------------------------------------------------------- DB helpers


def _connect() -> psycopg.Connection[Any]:
    return psycopg.connect(database_dsn(), row_factory=psycopg.rows.dict_row)


def set_job_status(
    job_id: UUID | None,
    status: str,
    message: str = "",
    *,
    progress: float | None = None,
) -> None:
    """Apply the worker-side job transition; a cancelled row is left alone."""

    if job_id is None:
        return
    if status not in {"running", "succeeded", "failed"}:
        raise ValueError(f"invalid worker job status {status!r}")
    if progress is None:
        progress = 0.05 if status == "running" else 1.0 if status == "succeeded" else 0.0
    with _connect() as conn, conn.cursor() as cursor:
        if status == "running":
            cursor.execute(
                """
                UPDATE job
                   SET status = 'running', progress = %s, message = %s,
                       started_at = now(), finished_at = NULL
                 WHERE id = %s AND status = 'queued'
                """,
                (progress, message[:_MAX_MESSAGE], job_id),
            )
        elif status == "succeeded":
            cursor.execute(
                """
                UPDATE job
                   SET status = 'succeeded', progress = 1.0, message = %s,
                       finished_at = now()
                 WHERE id = %s AND status IN ('queued', 'running')
                """,
                (message[:_MAX_MESSAGE], job_id),
            )
        else:
            cursor.execute(
                """
                UPDATE job
                   SET status = 'failed', message = %s, finished_at = now()
                 WHERE id = %s AND status IN ('queued', 'running')
                """,
                (f"{message}"[:_MAX_MESSAGE], job_id),
            )


def _source_paths(conn: psycopg.Connection[Any], episode_id: UUID) -> list[str]:
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT path FROM source WHERE episode_id = %s ORDER BY kind, key",
            (episode_id,),
        )
        # Dict rows under the worker's own connections; tolerate plain
        # tuple rows from a caller-supplied connection.
        return [
            str(row["path"] if isinstance(row, dict) else row[0])
            for row in cursor.fetchall()
        ]


def _hypothesis_rows(
    conn: psycopg.Connection[Any], episode_id: UUID
) -> tuple[list[TurnRow], list[MatchRow]]:
    with conn.cursor() as cursor:
        cursor.execute(
            """
            SELECT cluster, start_s, end_s
              FROM speaker_turn
             WHERE episode_id = %s
             ORDER BY start_s, id
            """,
            (episode_id,),
        )
        turns = [
            TurnRow(
                cluster=str(row["cluster"]),
                start_s=float(row["start_s"]),
                end_s=float(row["end_s"]),
            )
            for row in cursor.fetchall()
        ]
        cursor.execute(
            """
            SELECT cluster, person_id
              FROM person_match
             WHERE episode_id = %s
             ORDER BY cluster, id
            """,
            (episode_id,),
        )
        matches = [
            MatchRow(
                cluster=str(row["cluster"]),
                person_id=(
                    None if row["person_id"] is None else str(row["person_id"])
                ),
            )
            for row in cursor.fetchall()
        ]
    return turns, matches


def _require_model(conn: psycopg.Connection[Any], model_id: UUID) -> None:
    with conn.cursor() as cursor:
        cursor.execute("SELECT 1 FROM model WHERE id = %s", (model_id,))
        if cursor.fetchone() is None:
            raise WorkerError(f"model {model_id} was not found")


def _dataset_dir(
    conn: psycopg.Connection[Any],
    episode_id: UUID | None,
    params: Mapping[str, Any],
) -> Path:
    override = params.get("dataset_dir")
    if override is not None:
        if not isinstance(override, str) or not override:
            raise WorkerError("params.dataset_dir must be a non-empty string")
        candidate = Path(override)
        if not candidate.is_absolute():
            candidate = datasets_root() / candidate
        root = candidate.resolve()
        if not root.is_dir():
            raise WorkerError(f"dataset_dir {root} does not exist")
        return root
    if episode_id is None:
        raise WorkerError(
            "eval_run needs an episode_id or params.dataset_dir to find labels"
        )
    derived = derive_dataset_dir(datasets_root(), _source_paths(conn, episode_id))
    if derived is None:
        raise WorkerError(
            f"episode {episode_id} has no dataset directory with {SPEC_NAME}; "
            "re-ingest it or pass params.dataset_dir"
        )
    return derived


def _eval_params(params: Mapping[str, Any]) -> dict[str, Any]:
    frame_s = _number(params.get("frame_s", 0.01), "frame_s", positive=True)
    collar_s = _number(params.get("collar_s", 0.25), "collar_s")
    ignore_overlap = params.get("ignore_overlap", True)
    if "keep_overlap" in params:
        ignore_overlap = not bool(params["keep_overlap"])
    if not isinstance(ignore_overlap, bool):
        raise WorkerError("params.ignore_overlap must be a boolean")
    return {
        "frame_s": frame_s,
        "collar_s": collar_s,
        "ignore_overlap": ignore_overlap,
    }


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkerError(f"params.{label} must be a number")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise WorkerError(f"params.{label} must be finite")
    if positive and number <= 0.0:
        raise WorkerError(f"params.{label} must be positive")
    if not positive and number < 0.0:
        raise WorkerError(f"params.{label} must not be negative")
    return number


def _episode_workspace_prefix(
    conn: psycopg.Connection[Any], episode_id: UUID, store: TrainingObjectStore
) -> str:
    """One episode's bucket workspace prefix (recorded value or HEAD walk)."""

    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT workspace FROM episode WHERE id = %s", (episode_id,)
        )
        row = cursor.fetchone()
    workspace = ""
    if row is not None:
        workspace = str(row["workspace"] if isinstance(row, dict) else row[0])
    cleaned = workspace.strip().strip("/")
    if cleaned:
        parts = cleaned.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise WorkerError(f"episode {episode_id} has an unusable workspace")
        return f"{DATASETS_PREFIX}/{cleaned}"
    for raw in _source_paths(conn, episode_id):
        parts = [part for part in raw.replace("\\", "/").split("/") if part]
        if any(part in {".", ".."} for part in parts) or raw.startswith("/"):
            continue
        dir_parts = parts[:-1]
        for depth in range(len(dir_parts), -1, -1):
            ancestor = "/".join(dir_parts[:depth])
            candidate = f"{DATASETS_PREFIX}/{ancestor}" if ancestor else DATASETS_PREFIX
            if store.exists(f"{candidate}/{SPEC_NAME}"):
                return candidate
    raise WorkerError(
        f"episode {episode_id} has no workspace in object storage; "
        "re-ingest it or pass params.dataset_dir"
    )


def _resolve_eval_root(
    conn: psycopg.Connection[Any],
    episode_id: UUID | None,
    params: Mapping[str, Any],
    store: TrainingObjectStore | None,
    backends: dict[str, bool],
) -> tuple[Path, Path | None]:
    """The local episode root eval reads, plus scratch to clean up (or None).

    Only ``episode.toml`` + confirmed labels are materialized: eval reads
    nothing else, so masters never enter the train container for it.
    """

    override = params.get("dataset_dir")
    if override is not None and not (
        store is not None and backends.get("datasets")
    ):
        return _dataset_dir(conn, episode_id, params), None
    if override is not None:
        if not isinstance(override, str) or not override:
            raise WorkerError("params.dataset_dir must be a non-empty string")
        # In s3 mode a local directory never shadows the bucket: the
        # override is a bucket-relative workspace (with or without the
        # prefix), exactly like the episode-derived path below.
        cleaned = override.strip().strip("/")
        if cleaned.startswith(f"{DATASETS_PREFIX}/"):
            cleaned = cleaned[len(DATASETS_PREFIX) + 1 :]
        prefix = f"{DATASETS_PREFIX}/{cleaned}" if cleaned else DATASETS_PREFIX
    elif store is not None and backends.get("datasets") and episode_id is not None:
        assert store is not None
        prefix = _episode_workspace_prefix(conn, episode_id, store)
    else:
        return _dataset_dir(conn, episode_id, params), None

    assert store is not None
    scratch = _make_scratch()
    try:
        # Generation-shaped label keys (``labels/<gen>/turns.rttm``) match
        # here too; materialize_prefix resolves labels/current and lands
        # only the current generation at ``labels/turns.rttm``.
        materialize_prefix(
            store,
            prefix,
            scratch,
            include=lambda key: key.endswith("episode.toml")
            or ("/labels/" in key and key.endswith(f"/{LABELS_NAME}")),
        )
    except TrainingStorageError as exc:
        _remove_scratch(scratch)
        raise WorkerError(f"dataset materialization failed: {exc}") from exc
    return scratch, scratch


def evaluate(
    conn: psycopg.Connection[Any],
    model_id: UUID,
    episode_id: UUID | None,
    params: Mapping[str, Any],
    *,
    store: TrainingObjectStore | None = None,
    backends: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Load labels and hypothesis rows, evaluate, and return the metrics."""

    _require_model(conn, model_id)
    resolved_store, resolved_backends = _training_store(store, backends)
    root, scratch = _resolve_eval_root(
        conn, episode_id, params, resolved_store, resolved_backends
    )
    try:
        return _evaluate_at(conn, model_id, episode_id, params, root)
    finally:
        _remove_scratch(scratch)


def _evaluate_at(
    conn: psycopg.Connection[Any],
    model_id: UUID,
    episode_id: UUID | None,
    params: Mapping[str, Any],
    root: Path,
) -> dict[str, Any]:
    labels = root / "labels" / LABELS_NAME
    if not labels.is_file():
        raise WorkerError(
            f"missing reference labels at {labels}; export labels for the "
            "episode first (POST /api/episodes/{id}/export)"
        )
    reference = load_rttm(labels)

    turns: list[TurnRow] = []
    matches: list[MatchRow] = []
    if episode_id is not None:
        turns, matches = _hypothesis_rows(conn, episode_id)
    hypothesis = build_hypothesis(turns, matches)

    asd_frames: list[AsdFrame] | None = None
    asd_path = params.get("asd")
    if asd_path is not None:
        if not isinstance(asd_path, str) or not asd_path:
            raise WorkerError("params.asd must be a non-empty path")
        asd_frames = load_asd(asd_path)

    report = build_report(
        reference,
        hypothesis.segments,
        hypothesis.mapping,
        asd_frames,
        **_eval_params(params),
    )
    return metrics_from_report(report, episode_id)


def evaluate_and_store(
    model_id: UUID,
    episode_id: UUID | None,
    params: Mapping[str, Any],
    *,
    store: TrainingObjectStore | None = None,
    backends: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Evaluate on one connection and merge the report into ``model.metrics``.

    The merge (JSONB ``||``) preserves lineage keys written by a training run;
    the eval report's own top-level keys are replaced with the new measurement.
    """

    with _connect() as conn:
        metrics = evaluate(conn, model_id, episode_id, params, store=store, backends=backends)
        with conn.cursor() as cursor:
            cursor.execute(
                "UPDATE model SET metrics = COALESCE(metrics, '{}'::jsonb) || %s "
                "WHERE id = %s",
                (Jsonb(metrics), model_id),
            )
            if cursor.rowcount == 0:
                raise WorkerError(f"model {model_id} disappeared during evaluation")
    return metrics


def _uuid_or_none(value: Any) -> UUID | None:
    if value is None or value == "":
        return None
    return UUID(str(value))


# --------------------------------------------------------------- ASD training


def _model_row(conn: psycopg.Connection[Any], model_id: UUID) -> dict[str, Any]:
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT kind, name, version FROM model WHERE id = %s", (model_id,)
        )
        row = cursor.fetchone()
    if row is None:
        raise WorkerError(f"model {model_id} was not found")
    return row


def _store_model_row(
    model_id: UUID,
    *,
    path: str,
    metrics: dict[str, Any],
    dim: int | None = None,
    normalized: bool | None = None,
) -> None:
    """Write path/metrics once; never overwrite a different artifact's metrics.

    Re-running the identical artifact (same ``sha256``) is idempotent and keeps
    the stored metrics. A row that already holds metrics for different bytes is
    a conflict: the operator must create a new model version.
    """

    sha = str(metrics.get("sha256") or "")
    with _connect() as conn, conn.cursor() as cursor:
        cursor.execute("SELECT metrics FROM model WHERE id = %s FOR UPDATE", (model_id,))
        row = cursor.fetchone()
        if row is None:
            raise WorkerError(f"model {model_id} disappeared during training")
        existing = dict(row["metrics"] or {})
        if sha and existing.get("sha256") == sha:
            return
        if existing:
            raise WorkerError(
                f"model {model_id} already has metrics for artifact sha256 "
                f"{existing.get('sha256')!r}; create a new model version instead "
                "of overwriting it"
            )
        cursor.execute(
            """
            UPDATE model
               SET path = %s,
                   dim = COALESCE(%s, dim),
                   normalized = COALESCE(%s, normalized),
                   metrics = %s
             WHERE id = %s
            """,
            (path, dim, normalized, Jsonb(metrics), model_id),
        )


def _int(value: Any, label: str, *, positive: bool = True) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkerError(f"params.{label} must be an integer")
    if positive and value <= 0:
        raise WorkerError(f"params.{label} must be positive")
    return value


def _flag(params: Mapping[str, Any], key: str, *, default: bool = False) -> bool:
    """Parse a boolean param: a bool or ``'true'``/``'false'``.

    A plain ``bool(...)`` would treat the string ``'false'`` as true, so an
    explicit parser rejects every other type instead.
    """

    if key not in params:
        return default
    value = params[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise WorkerError(f"params.{key} must be a boolean or 'true'/'false'")


def _string_list(value: Any, label: str) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise WorkerError(f"params.{label} must be a string or a list of strings")
    return list(value)


def _train_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the arq ``params`` for one ASD fine-tune."""

    holdout = _string_list(
        params.get("holdout_episode", params.get("holdout_episodes")),
        "holdout_episode",
    )
    fraction = _number(params.get("holdout_fraction", 0.0), "holdout_fraction")
    if fraction > 1.0:
        raise WorkerError("params.holdout_fraction must be at most 1")
    run_name = params.get("run_name", "")
    if not isinstance(run_name, str):
        raise WorkerError("params.run_name must be a string")
    device = params.get("device", "auto")
    if not isinstance(device, str):
        raise WorkerError("params.device must be a string")
    filename = params.get("filename", "asd.pt")
    if not isinstance(filename, str) or not filename.endswith((".pt", ".pth", ".torchscript")):
        raise WorkerError("params.filename must end in .pt/.pth/.torchscript")
    weights = params.get("weights")
    if weights is not None and (not isinstance(weights, str) or not weights):
        raise WorkerError("params.weights must be a non-empty path")
    stride = params.get("stride")
    return {
        "datasets_dir": params.get("datasets_dir"),
        "runs_dir": params.get("runs_dir"),
        "holdout_episodes": holdout,
        "holdout_fraction": fraction,
        "epochs": _int(params.get("epochs", 5), "epochs"),
        "batch_size": _int(params.get("batch_size", 2), "batch_size"),
        "lr": _number(params.get("lr", 1e-4), "lr", positive=True),
        "device": device,
        "run_name": run_name,
        "weights": None if weights is None else Path(weights),
        "window_frames": _int(params.get("window_frames", 100), "window_frames"),
        "stride": None if stride is None else _int(stride, "stride"),
        "min_frames": _int(params.get("min_frames", 1), "min_frames"),
        "num_workers": _int(params.get("num_workers", 0), "num_workers", positive=False),
        "seed": _int(params.get("seed", 0), "seed", positive=False),
        "limit_windows": _int(
            params.get("limit_windows", 0), "limit_windows", positive=False
        ),
        "filename": filename,
        "onnx": bool(params.get("onnx", True)),
        "models_dir": params.get("models_dir"),
    }


def _resolve_dir(value: Any, label: str, default: Path, base: Path) -> Path:
    if value is None:
        return default
    if not isinstance(value, str) or not value:
        raise WorkerError(f"params.{label} must be a non-empty string")
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate.resolve()


def train_asd_and_store(
    model_id: UUID,
    params: Mapping[str, Any],
    *,
    store: TrainingObjectStore | None = None,
    backends: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Fine-tune, export the artifact, and update the model row.

    In s3 mode the run tree and exported artifact are staged locally, PUT
    to ``runs/asd/<run>/…`` and ``models/<filename>``, and the staging
    trees removed; metrics and the model row then carry bucket keys (the
    row path is the ``models/``-relative filename). A failed upload deletes
    the partial run prefix before the error propagates.
    """

    from .asd.config import VENDOR_WEIGHTS, TrainConfig
    from .asd.dataset import AsdDataError
    from .asd.export import ONNX_OPSET, ExportError, export_checkpoint
    from .asd.train import AsdTrainError, asd_config_dict, run_training

    with _connect() as conn:
        row = _model_row(conn, model_id)
    if row["kind"] != "asd":
        raise WorkerError(
            f"model {model_id} has kind {row['kind']!r}; train_asd needs kind 'asd'"
        )

    clean = _train_params(params)
    resolved_store, resolved_backends = _training_store(store, backends)
    runs_s3 = resolved_store is not None and resolved_backends.get("runs", False)
    models_s3 = resolved_store is not None and resolved_backends.get("models", False)
    cleanups: list[Path] = []
    try:
        datasets = _resolve_training_datasets(
            resolved_store, resolved_backends, clean["datasets_dir"], cleanups
        )
        runs = _resolve_dir(clean["runs_dir"], "runs_dir", runs_root(), runs_root())
        models = _resolve_dir(
            clean["models_dir"], "models_dir", models_root(), models_root()
        )
        if runs_s3:
            runs_stage = _make_scratch()
            cleanups.append(runs_stage)
            runs = runs_stage / "runs"
        if models_s3:
            models_stage = _make_scratch()
            cleanups.append(models_stage)
            models = models_stage / "models"
        if not datasets.is_dir():
            raise WorkerError(f"dataset root does not exist: {datasets}")
        if clean["weights"] is not None and not clean["weights"].is_file():
            raise WorkerError(f"pretrained weights are missing: {clean['weights']}")

        config = TrainConfig(
            datasets_dir=datasets,
            runs_dir=runs,
            holdout_episodes=tuple(clean["holdout_episodes"]),
            holdout_fraction=clean["holdout_fraction"],
            epochs=clean["epochs"],
            batch_size=clean["batch_size"],
            lr=clean["lr"],
            device=clean["device"],
            run_name=clean["run_name"],
            weights=clean["weights"] or VENDOR_WEIGHTS,
            window_frames=clean["window_frames"],
            stride=clean["stride"],
            min_frames=clean["min_frames"],
            num_workers=clean["num_workers"],
            seed=clean["seed"],
            limit_windows=clean["limit_windows"],
        )
        try:
            result = run_training(config)
            exported = export_checkpoint(
                result.checkpoint, models, filename=clean["filename"], onnx=clean["onnx"]
            )
        except (AsdTrainError, AsdDataError, ExportError, OSError) as exc:
            raise WorkerError(str(exc)) from exc

        metrics = dict(result.metrics)
        metrics.update(
            {
                "checkpoint": str(result.checkpoint),
                "artifact": str(exported.artifact),
                "torchscript": str(exported.torchscript),
                "onnx": None if exported.onnx is None else str(exported.onnx),
                "dynamic_time_axis": exported.dynamic_time_axis,
            }
        )
        artifact_row_path = str(exported.artifact)
        run_prefix: str | None = None
        if runs_s3:
            assert resolved_store is not None
            run_prefix = (
                f"{RUNS_PREFIX}/{result.run_dir.relative_to(runs).as_posix()}"
            )
            try:
                uploaded = _upload_tree(resolved_store, result.run_dir, run_prefix)
            except TrainingStorageError as exc:
                _delete_prefix_quietly(resolved_store, run_prefix)
                raise WorkerError(f"run upload failed: {exc}") from exc
            checkpoint_key = uploaded.get(Path(result.checkpoint).name)
            if checkpoint_key is not None:
                metrics["checkpoint"] = checkpoint_key[0]
            metrics["run_key"] = run_prefix
        if models_s3:
            assert resolved_store is not None
            artifact_key = f"{MODELS_PREFIX}/{Path(exported.artifact).name}"
            # Siblings first, artifact (the publish authority) last: the
            # live key flips only once the whole set is in place, and a
            # failure cleans up every uploaded key plus the run prefix.
            uploads: list[tuple[Path, str]] = []
            sibling_keys: dict[str, str] = {}
            for field_name, sibling in (
                ("torchscript", exported.torchscript),
                ("onnx", exported.onnx),
            ):
                if sibling is not None and Path(sibling).is_file():
                    sibling_key = f"{MODELS_PREFIX}/{Path(sibling).name}"
                    uploads.append((Path(sibling), sibling_key))
                    sibling_keys[field_name] = sibling_key
            uploads.append((Path(exported.artifact), artifact_key))
            _upload_models_or_cleanup(resolved_store, uploads, run_prefix)
            metrics.update(sibling_keys)
            metrics["artifact"] = artifact_key
            artifact_row_path = Path(exported.artifact).name
        metrics.update(
            artifact_lineage(
                exported.artifact,
                config=asd_config_dict(config),
                seed=config.seed,
                dataset_manifest=_dataset_manifest(datasets),
                opset=ONNX_OPSET if exported.onnx is not None else None,
            )
        )
        if exported.warnings:
            metrics["warnings"] = list(exported.warnings)
        metrics = _finalize_metric_paths(
            metrics,
            _metric_path_replacements(
                resolved_store,
                resolved_backends,
                datasets=datasets,
                runs=runs,
                models=models,
            ),
        )
        _store_model_row(model_id, path=artifact_row_path, metrics=metrics)
        return metrics
    finally:
        for scratch in cleanups:
            _remove_scratch(scratch)


def _dataset_manifest(root: Path) -> tuple[Path, ...]:
    """Every episode spec and confirmed-turn file under a dataset root."""

    return tuple(sorted(root.glob("**/episode.toml"))) + tuple(
        sorted(root.glob("**/labels/turns.rttm"))
    )


# --------------------------------------------------------------- voice training


def _voice_train_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the arq ``params`` for one voice fine-tune and calibration."""

    holdout = _string_list(
        params.get("holdout_episode", params.get("holdout_episodes")),
        "holdout_episode",
    )
    fraction = _number(params.get("holdout_fraction", 0.0), "holdout_fraction")
    if fraction > 1.0:
        raise WorkerError("params.holdout_fraction must be at most 1")
    run_name = params.get("run_name", "")
    if not isinstance(run_name, str):
        raise WorkerError("params.run_name must be a string")
    device = params.get("device", "auto")
    if not isinstance(device, str):
        raise WorkerError("params.device must be a string")
    filename = params.get("filename", "voice.onnx")
    if not isinstance(filename, str) or not filename.endswith(".onnx"):
        raise WorkerError("params.filename must end in .onnx")
    weights = params.get("weights")
    if weights is not None and (not isinstance(weights, str) or not weights):
        raise WorkerError("params.weights must be a non-empty path")
    aug_prob = _number(params.get("aug_prob", 0.0), "aug_prob")
    if aug_prob > 1.0:
        raise WorkerError("params.aug_prob must be at most 1")
    precision_floor = _number(
        params.get("precision_floor", 0.8), "precision_floor"
    )
    if precision_floor > 1.0:
        raise WorkerError("params.precision_floor must be at most 1")
    return {
        "datasets_dir": params.get("datasets_dir"),
        "runs_dir": params.get("runs_dir"),
        "models_dir": params.get("models_dir"),
        "holdout_episodes": holdout,
        "holdout_fraction": fraction,
        "epochs": _int(params.get("epochs", 7), "epochs"),
        "batch_size": _int(params.get("batch_size", 16), "batch_size"),
        "lr": _number(params.get("lr", 1e-4), "lr", positive=True),
        "fbank_dim": _int(params.get("fbank_dim", 80), "fbank_dim"),
        "embedding_size": _int(params.get("embedding_size", 192), "embedding_size"),
        "m_channels": _int(params.get("m_channels", 32), "m_channels"),
        "device": device,
        "run_name": run_name,
        "weights": None if weights is None else Path(weights),
        "seed": _int(params.get("seed", 0), "seed", positive=False),
        "num_workers": _int(params.get("num_workers", 0), "num_workers", positive=False),
        "wav_len_s": _number(params.get("wav_len_s", 6.0), "wav_len_s", positive=True),
        "aug_prob": aug_prob,
        "filename": filename,
        "windows": _int(params.get("windows", 300), "windows"),
        "precision_floor": precision_floor,
        "limit_utterances": _int(
            params.get("limit_utterances", 0), "limit_utterances", positive=False
        ),
        "speed_perturb": _flag(params, "speed_perturb"),
        "spec_augment": _flag(params, "spec_augment"),
    }


def train_voice_and_store(
    model_id: UUID,
    params: Mapping[str, Any],
    *,
    store: TrainingObjectStore | None = None,
    backends: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Fine-tune, export ``voice.onnx``, calibrate thresholds and update the row.

    In s3 mode the run tree is staged locally and PUT to ``runs/voice/<run>/…``
    and the exported ONNX plus calibration/threshold files to ``models/…``;
    metrics and the model row then carry bucket keys. A failed run upload
    deletes the partial prefix before the error propagates.
    """

    from .voice.calibrate import AsdConfig, FramingConfig, calibrate, write_outputs
    from .voice.config import VoiceExportConfig, VoiceTrainConfig
    from .voice.dataset import VoiceDataError
    from .voice.export import ExportError, export_checkpoint
    from .voice.train import VoiceTrainError, run_training

    with _connect() as conn:
        row = _model_row(conn, model_id)
    if row["kind"] != "voice":
        raise WorkerError(
            f"model {model_id} has kind {row['kind']!r}; train_voice needs kind 'voice'"
        )

    clean = _voice_train_params(params)
    resolved_store, resolved_backends = _training_store(store, backends)
    runs_s3 = resolved_store is not None and resolved_backends.get("runs", False)
    models_s3 = resolved_store is not None and resolved_backends.get("models", False)
    cleanups: list[Path] = []
    try:
        datasets = _resolve_training_datasets(
            resolved_store, resolved_backends, clean["datasets_dir"], cleanups
        )
        runs = _resolve_dir(clean["runs_dir"], "runs_dir", runs_root(), runs_root())
        models = _resolve_dir(
            clean["models_dir"], "models_dir", models_root(), models_root()
        )
        if runs_s3:
            runs_stage = _make_scratch()
            cleanups.append(runs_stage)
            runs = runs_stage / "runs"
        if models_s3:
            models_stage = _make_scratch()
            cleanups.append(models_stage)
            models = models_stage / "models"
        if not datasets.is_dir():
            raise WorkerError(f"dataset root does not exist: {datasets}")
        if clean["weights"] is not None and not clean["weights"].exists():
            raise WorkerError(f"pretrained weights are missing: {clean['weights']}")

        config = VoiceTrainConfig(
            datasets_dir=datasets,
            runs_dir=runs,
            models_dir=models,
            holdout_episodes=tuple(clean["holdout_episodes"]),
            holdout_fraction=clean["holdout_fraction"],
            epochs=clean["epochs"],
            batch_size=clean["batch_size"],
            lr=clean["lr"],
            fbank_dim=clean["fbank_dim"],
            embedding_size=clean["embedding_size"],
            m_channels=clean["m_channels"],
            device=clean["device"],
            run_name=clean["run_name"],
            weights=clean["weights"],
            seed=clean["seed"],
            num_workers=clean["num_workers"],
            wav_len_s=clean["wav_len_s"],
            aug_prob=clean["aug_prob"],
            filename=clean["filename"],
            windows=clean["windows"],
            precision_floor=clean["precision_floor"],
            limit_utterances=clean["limit_utterances"],
            speed_perturb=clean["speed_perturb"],
            spec_augment=clean["spec_augment"],
        )
        try:
            result = run_training(config)
        except (VoiceTrainError, VoiceDataError, OSError) as exc:
            raise WorkerError(str(exc)) from exc

        try:
            calibration = calibrate(
                result.samples,
                report_samples=result.val_samples,
                selection_split="train",
                report_split="val",
                precision_floor=clean["precision_floor"],
            )
            thresholds, calibration_path = write_outputs(
                models,
                calibration,
                framing=FramingConfig(),
                asd=AsdConfig(),
            )
        except (ValueError, OSError) as exc:
            raise WorkerError(f"threshold calibration failed: {exc}") from exc

        try:
            export = export_checkpoint(
                VoiceExportConfig(
                    checkpoint=result.checkpoint,
                    models_dir=models,
                    filename=clean["filename"],
                    embedding_size=clean["embedding_size"],
                    fbank_dim=clean["fbank_dim"],
                    m_channels=clean["m_channels"],
                    windows=clean["windows"],
                )
            )
        except (ExportError, VoiceTrainError, OSError) as exc:
            raise WorkerError(f"voice ONNX export failed: {exc}") from exc
        metrics = dict(result.metrics)
        metrics.update(
            {
                "identification": dict(calibration.identification),
                "thresholds": calibration.thresholds(),
                "precision_floor_met": calibration.precision_floor_met,
                "worst_failure": calibration.worst_failure,
                "calibration": str(calibration_path),
                "thresholds_path": str(thresholds),
                "onnx": str(export.onnx),
                "onnx_metadata": dict(export.metadata),
                "calibration_clusters": calibration.n,
                "calibration_splits": {
                    "selection": calibration.selection_split,
                    "report": calibration.report_split,
                },
            }
        )
        row_path = str(export.onnx)
        run_prefix: str | None = None
        if runs_s3:
            assert resolved_store is not None
            run_prefix = (
                f"{RUNS_PREFIX}/{result.run_dir.relative_to(runs).as_posix()}"
            )
            try:
                uploaded = _upload_tree(resolved_store, result.run_dir, run_prefix)
            except TrainingStorageError as exc:
                _delete_prefix_quietly(resolved_store, run_prefix)
                raise WorkerError(f"run upload failed: {exc}") from exc
            checkpoint_key = uploaded.get(Path(result.checkpoint).name)
            if checkpoint_key is not None:
                metrics["checkpoint"] = checkpoint_key[0]
            metrics["run_key"] = run_prefix
        if models_s3:
            assert resolved_store is not None
            onnx_key = f"{MODELS_PREFIX}/{Path(export.onnx).name}"
            # Siblings first, artifact last (see _upload_models_or_cleanup).
            uploads: list[tuple[Path, str]] = []
            sibling_keys: dict[str, str] = {}
            for field_name, sibling in (
                ("thresholds_path", thresholds),
                ("calibration", calibration_path),
            ):
                if sibling is not None and Path(sibling).is_file():
                    sibling_key = f"{MODELS_PREFIX}/{Path(sibling).name}"
                    uploads.append((Path(sibling), sibling_key))
                    sibling_keys[field_name] = sibling_key
            uploads.append((Path(export.onnx), onnx_key))
            _upload_models_or_cleanup(resolved_store, uploads, run_prefix)
            metrics.update(sibling_keys)
            metrics["onnx"] = onnx_key
            row_path = Path(export.onnx).name
        metrics.update(
            artifact_lineage(
                export.onnx,
                config=_voice_config_dict(config),
                seed=config.seed,
                dataset_manifest=(
                    result.dataset.manifest,
                    result.dataset.train_csv,
                    result.dataset.val_csv,
                ),
            )
        )
        if export.warnings:
            metrics["warnings"] = list(export.warnings)
        metrics = _finalize_metric_paths(
            metrics,
            _metric_path_replacements(
                resolved_store,
                resolved_backends,
                datasets=datasets,
                runs=runs,
                models=models,
            ),
        )
        _store_model_row(
            model_id,
            path=row_path,
            metrics=metrics,
            dim=int(clean["embedding_size"]),
            normalized=True,
        )
        return metrics
    finally:
        for scratch in cleanups:
            _remove_scratch(scratch)


def _voice_config_dict(config: Any) -> dict[str, Any]:
    """The full voice training configuration as JSON-safe lineage."""

    return {
        "datasets_dir": str(config.datasets_dir),
        "runs_dir": str(config.runs_dir),
        "models_dir": str(config.models_dir),
        "holdout_episodes": list(config.holdout_episodes),
        "holdout_fraction": config.holdout_fraction,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "lr": config.lr,
        "fbank_dim": config.fbank_dim,
        "embedding_size": config.embedding_size,
        "m_channels": config.m_channels,
        "device": config.device,
        "weights": None if config.weights is None else str(config.weights),
        "seed": config.seed,
        "num_workers": config.num_workers,
        "wav_len_s": config.wav_len_s,
        "aug_prob": config.aug_prob,
        "filename": config.filename,
        "windows": config.windows,
        "precision_floor": config.precision_floor,
        "limit_utterances": config.limit_utterances,
        "speed_perturb": config.speed_perturb,
        "spec_augment": config.spec_augment,
    }


# -------------------------------------------------------------------- arq task


async def eval_run(
    ctx: dict[str, Any],
    model_id: str,
    episode_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one episode and persist the report on the model row."""

    job_id = _uuid_or_none(ctx.get("job_id"))
    run_params = dict(params or {})
    try:
        if job_id is not None:
            await asyncio.to_thread(
                set_job_status, job_id, "running", "evaluating held-out episode"
            )
        metrics = await asyncio.to_thread(
            evaluate_and_store,
            UUID(str(model_id)),
            _uuid_or_none(episode_id),
            run_params,
        )
        if job_id is not None:
            await asyncio.to_thread(
                set_job_status, job_id, "succeeded", "eval report stored"
            )
        return metrics
    except Exception as exc:
        if job_id is not None:
            try:
                await asyncio.to_thread(
                    set_job_status,
                    job_id,
                    "failed",
                    f"{type(exc).__name__}: {exc}",
                )
            except Exception:  # noqa: BLE001 - keep the task's real failure
                logger.exception("could not mark eval job %s failed", job_id)
        raise


async def train_asd(
    ctx: dict[str, Any],
    model_id: str,
    episode_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fine-tune ASD on the dataset, export the artifact, and store the metrics.

    ``episode_id`` is part of the shared run-task signature; ASD training is
    dataset-wide, so the episode is selected by ``params.holdout_episode``.
    """

    del episode_id
    job_id = _uuid_or_none(ctx.get("job_id"))
    run_params = dict(params or {})
    try:
        if job_id is not None:
            await asyncio.to_thread(
                set_job_status, job_id, "running", "fine-tuning ASD"
            )
        metrics = await asyncio.to_thread(
            train_asd_and_store, UUID(str(model_id)), run_params
        )
        if job_id is not None:
            await asyncio.to_thread(
                set_job_status,
                job_id,
                "succeeded",
                "ASD fine-tune and export stored",
            )
        return metrics
    except Exception as exc:
        if job_id is not None:
            try:
                await asyncio.to_thread(
                    set_job_status,
                    job_id,
                    "failed",
                    f"{type(exc).__name__}: {exc}",
                )
            except Exception:  # noqa: BLE001 - keep the task's real failure
                logger.exception("could not mark train_asd job %s failed", job_id)
        raise


async def train_voice(
    ctx: dict[str, Any],
    model_id: str,
    episode_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fine-tune ERes2Net, export and calibrate, then store path and metrics.

    ``episode_id`` is part of the shared run-task signature; voice training is
    dataset-wide, so episodes are selected by the holdout parameters.
    """

    del episode_id
    job_id = _uuid_or_none(ctx.get("job_id"))
    run_params = dict(params or {})
    try:
        if job_id is not None:
            await asyncio.to_thread(
                set_job_status, job_id, "running", "fine-tuning voice embeddings"
            )
        metrics = await asyncio.to_thread(
            train_voice_and_store, UUID(str(model_id)), run_params
        )
        if job_id is not None:
            await asyncio.to_thread(
                set_job_status,
                job_id,
                "succeeded",
                "voice fine-tune, export and calibration stored",
            )
        return metrics
    except Exception as exc:
        if job_id is not None:
            try:
                await asyncio.to_thread(
                    set_job_status,
                    job_id,
                    "failed",
                    f"{type(exc).__name__}: {exc}",
                )
            except Exception:  # noqa: BLE001 - keep the task's real failure
                logger.exception("could not mark train_voice job %s failed", job_id)
        raise


class WorkerSettings:
    """arq settings for the ``train`` queue."""

    functions = [eval_run, train_asd, train_voice]
    queue_name = DEFAULT_QUEUE_NAME
    redis_settings = RedisSettings.from_dsn(
        os.environ.get("DOSSIER_VALKEY_URL", DEFAULT_VALKEY_URL)
    )
    allow_abort_jobs = True
    max_jobs = 1
    keep_result = 0
    job_completion_wait = 30


def main() -> None:
    from arq.worker import run_worker

    # arq types this argument as WorkerSettingsType (a structural protocol);
    # the conventional class-of-attributes form is what every arq app uses.
    run_worker(WorkerSettings)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
