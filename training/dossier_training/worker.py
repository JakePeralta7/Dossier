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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from arq.connections import RedisSettings
from psycopg.types.json import Jsonb

from .eval import AsdFrame, Segment, build_report, load_asd, load_rttm
from .lineage import artifact_lineage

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
        return [str(row["path"]) for row in cursor.fetchall()]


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


def evaluate(
    conn: psycopg.Connection[Any],
    model_id: UUID,
    episode_id: UUID | None,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Load labels and hypothesis rows, evaluate, and return the metrics."""

    _require_model(conn, model_id)
    root = _dataset_dir(conn, episode_id, params)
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
) -> dict[str, Any]:
    """Evaluate on one connection and merge the report into ``model.metrics``.

    The merge (JSONB ``||``) preserves lineage keys written by a training run;
    the eval report's own top-level keys are replaced with the new measurement.
    """

    with _connect() as conn:
        metrics = evaluate(conn, model_id, episode_id, params)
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
    model_id: UUID, params: Mapping[str, Any]
) -> dict[str, Any]:
    """Fine-tune, export the artifact, and update the model row."""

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
    datasets = _resolve_dir(
        clean["datasets_dir"], "datasets_dir", datasets_root(), datasets_root()
    )
    runs = _resolve_dir(clean["runs_dir"], "runs_dir", runs_root(), runs_root())
    models = _resolve_dir(
        clean["models_dir"], "models_dir", models_root(), models_root()
    )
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
    _store_model_row(model_id, path=str(exported.artifact), metrics=metrics)
    return metrics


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
    model_id: UUID, params: Mapping[str, Any]
) -> dict[str, Any]:
    """Fine-tune, export ``voice.onnx``, calibrate thresholds and update the row."""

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
    datasets = _resolve_dir(
        clean["datasets_dir"], "datasets_dir", datasets_root(), datasets_root()
    )
    runs = _resolve_dir(clean["runs_dir"], "runs_dir", runs_root(), runs_root())
    models = _resolve_dir(
        clean["models_dir"], "models_dir", models_root(), models_root()
    )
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
    _store_model_row(
        model_id,
        path=str(export.onnx),
        metrics=metrics,
        dim=int(clean["embedding_size"]),
        normalized=True,
    )
    return metrics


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
