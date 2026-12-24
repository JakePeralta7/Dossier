"""Fine-tune 3D-Speaker ERes2Net on a Dossier episode dataset.

This module is torch-free at import time. ``run_training`` imports torch,
prepares the utterance wavs, writes a generated 3D-Speaker config, and runs the
vendored ``speakerlab/bin/train.py`` through ``torch.distributed.run`` with one
process. The vendor recipe hard-codes CUDA/NCCL, so training needs the train
image's GPU; preparing data and configs does not.

After training the best vendor checkpoint is copied to ``<run>/best.ckpt`` and
the fine-tuned embedder is run over every prepared utterance to produce
leave-one-episode-out calibration samples. The training log stays in the run
directory next to the generated ``config.yaml`` and ``data/`` manifests.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calibrate import ClusterSample
from .config import (
    TRAIN_SCRIPT,
    VENDOR_DIR,
    VoiceTrainConfig,
    build_vendor_config,
    write_vendor_config,
)
from .dataset import DatasetResult, UtteranceRow, extract_rows, prepare_dataset
from .verification import (
    cross_split_metrics,
)

#: Primary validation metric for checkpoint selection (lower is better).
SELECTION_METRIC = "min_dcf"


class VoiceTrainError(RuntimeError):
    """The voice fine-tune cannot start or did not finish."""


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    """One saved epoch scored on the validation split."""

    epoch: int
    eer: float | None
    min_dcf: float | None
    cllr: float | None
    n_target: int
    n_non_target: int

    def as_dict(self) -> dict[str, Any]:
        def value(number: float | None) -> float | None:
            return None if number is None else round(number, 6)

        return {
            "epoch": self.epoch,
            "eer": value(self.eer),
            "min_dcf": value(self.min_dcf),
            "cllr": value(self.cllr),
            "n_target": self.n_target,
            "n_non_target": self.n_non_target,
        }


@dataclass(frozen=True, slots=True)
class VoiceTrainResult:
    run_dir: Path
    checkpoint: Path
    config_path: Path
    log_path: Path
    dataset: DatasetResult
    samples: tuple[ClusterSample, ...]
    metrics: dict[str, Any]
    val_samples: tuple[ClusterSample, ...] = ()
    selection: EpochMetrics | None = None


def run_training(config: VoiceTrainConfig) -> VoiceTrainResult:
    """Prepare the dataset, fine-tune, select an epoch, and embed the splits.

    Every saved vendor epoch is scored on ``val.csv`` (EER, minDCF, Cllr) and
    the checkpoint with the best ``min_dcf`` is kept; ties go to the earliest
    epoch. Without validation episodes the run fails before training instead of
    silently keeping the last epoch.
    """

    _torch()
    dataset = _prepare(config)
    require_validation(dataset)
    # Cut the audio only after validation exists: a no-val run must not spend
    # ffmpeg time on a dataset it is about to reject.
    extract_rows(dataset.root, dataset.rows)
    run_dir = dataset.root.parent

    num_speakers = len(dataset.speakers)
    if num_speakers < 2:
        raise VoiceTrainError(
            "the dataset has fewer than two confirmed speakers; voice fine-tuning "
            "needs at least two"
        )
    payload = build_vendor_config(
        config,
        data_csv=dataset.train_csv,
        exp_dir=run_dir,
        num_classes=num_speakers,
    )
    config_path = write_vendor_config(payload, run_dir / "config.yaml")
    if config.weights is not None:
        if not config.weights.exists():
            raise VoiceTrainError(f"pretrained weights are missing: {config.weights}")
        prepare_finetune_checkpoint(config.weights, run_dir / "models")

    log_path = run_dir / "train.subprocess.log"
    _run_vendor(config, config_path, dataset.root, log_path)
    epochs = evaluate_epochs(run_dir / "models", dataset, config)
    selection = select_epoch(epochs)
    best = checkpoint_for_epoch(run_dir / "models", selection.epoch)
    checkpoint = run_dir / "best.ckpt"
    shutil.copyfile(best / "embedding_model.ckpt", checkpoint)

    samples = embed_dataset(checkpoint, dataset, config)
    val_samples = embed_rows(
        checkpoint, dataset, config, episodes=dataset.val_episodes, split="val"
    )
    if not val_samples:
        raise VoiceTrainError(
            f"validation episodes produced no embeddings; check {dataset.val_csv}"
        )
    metrics: dict[str, Any] = {
        "train_episodes": list(dataset.train_episodes),
        "val_episodes": list(dataset.val_episodes),
        "train_utterances": len(dataset.train_rows),
        "val_utterances": len(dataset.rows) - len(dataset.train_rows),
        "speakers": num_speakers,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "lr": config.lr,
        "fbank_dim": config.fbank_dim,
        "embedding_size": config.embedding_size,
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": selection.epoch,
        "selection": {
            "metric": SELECTION_METRIC,
            "tie_break": "earliest epoch",
            "best": selection.as_dict(),
            "epochs": [record.as_dict() for record in epochs],
        },
        "config_path": str(config_path),
        "log": str(log_path),
        "dataset_manifest": str(dataset.manifest),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return VoiceTrainResult(
        run_dir=run_dir,
        checkpoint=checkpoint,
        config_path=config_path,
        log_path=log_path,
        dataset=dataset,
        samples=tuple(samples),
        metrics=metrics,
        val_samples=tuple(val_samples),
        selection=selection,
    )


def require_validation(dataset: DatasetResult) -> None:
    """Fail loudly when there is nothing to validate on."""

    val_episodes = set(dataset.val_episodes)
    val_rows = [row for row in dataset.rows if row.episode in val_episodes]
    if not dataset.val_episodes or not val_rows:
        raise VoiceTrainError(
            f"no validation episodes: {dataset.val_csv} is empty "
            f"({len(dataset.val_episodes)} episodes, {len(val_rows)} utterances). "
            "Hold out at least one episode with --voice-holdout-episode or "
            "--voice-holdout-fraction; the trainer never silently keeps the "
            "last epoch."
        )


def evaluate_epochs(
    models_dir: Path | str, dataset: DatasetResult, config: VoiceTrainConfig
) -> list[EpochMetrics]:
    """Score every trained vendor epoch on the validation split.

    Epoch 0 (the pretrained initialisation) is not a trained epoch and is
    excluded; duplicate checkpoint directories for one epoch are an error.
    """

    checkpoints = _epoch_checkpoints(models_dir)
    if not checkpoints:
        raise VoiceTrainError(f"no usable CKPT-EPOCH-* checkpoint below {models_dir}")
    val_episodes = set(dataset.val_episodes)
    val_rows = tuple(row for row in dataset.rows if row.episode in val_episodes)
    records: list[EpochMetrics] = []
    for epoch, path in sorted(checkpoints.items()):
        parameter = path / "embedding_model.ckpt"
        model = load_embedding_model(
            parameter,
            fbank_dim=config.fbank_dim,
            embedding_size=config.embedding_size,
            m_channels=config.m_channels,
        )
        train_samples = _embed_rows_with_model(
            model, dataset, config, dataset.train_rows, split="train"
        )
        val_samples = _embed_rows_with_model(
            model, dataset, config, val_rows, split="val"
        )
        records.append(epoch_record(epoch, train_samples, val_samples))
    return records


def _epoch_checkpoints(models_dir: Path | str) -> dict[int, Path]:
    """Usable trained checkpoints by epoch, excluding the epoch-0 init.

    Duplicate directories for one epoch are an error: epoch selection and the
    best-checkpoint lookup must agree on exactly one artifact.
    """

    root = Path(models_dir)
    found: dict[int, Path] = {}
    for path in sorted(root.glob("CKPT-EPOCH-*")):
        epoch = _epoch_of(path.name)
        if epoch <= 0:
            continue
        if not (path / "embedding_model.ckpt").is_file():
            continue
        if epoch in found:
            raise VoiceTrainError(
                f"duplicate checkpoints for epoch {epoch}: {found[epoch]} and {path}"
            )
        found[epoch] = path
    return found


def epoch_record(
    epoch: int, train_samples: Sequence[ClusterSample], val_samples: Sequence[ClusterSample]
) -> EpochMetrics:
    """Validation metrics for one epoch's checkpoint.

    Trials are validation clusters scored against person centroids built from
    the training split only, so the validation episodes never vote for
    themselves.
    """

    metrics = cross_split_metrics(train_samples, val_samples)
    return EpochMetrics(
        epoch=epoch,
        eer=metrics.eer,
        min_dcf=metrics.min_dcf,
        cllr=metrics.cllr,
        n_target=metrics.n_target,
        n_non_target=metrics.n_non_target,
    )


def select_epoch(
    records: Sequence[EpochMetrics], *, metric: str = SELECTION_METRIC
) -> EpochMetrics:
    """The record with the lowest ``metric``; ties go to the earliest epoch.

    A missing metric value (not enough target/non-target trials) counts as
    ``+inf`` so an epoch that can be measured always wins. If **every** epoch is
    missing the metric, selection fails instead of silently keeping the
    earliest epoch.
    """

    if not records:
        raise VoiceTrainError("no checkpoint epochs to select from")
    if metric not in {"min_dcf", "eer", "cllr"}:
        raise VoiceTrainError(f"unsupported selection metric {metric!r}")
    chosen = min(
        records,
        key=lambda record: (
            math.inf if getattr(record, metric) is None else float(getattr(record, metric)),
            record.epoch,
        ),
    )
    if getattr(chosen, metric) is None:
        raise VoiceTrainError(
            f"no epoch has a computable {metric}: validation produced no target "
            "or no non-target trials. Add at least two confirmed people across "
            "the training and validation episodes."
        )
    return chosen


def checkpoint_for_epoch(models_dir: Path | str, epoch: int) -> Path:
    """The exact ``CKPT-EPOCH-*`` directory ``evaluate_epochs`` scored."""

    checkpoints = _epoch_checkpoints(models_dir)
    if epoch not in checkpoints:
        raise VoiceTrainError(f"no trained checkpoint for epoch {epoch} below {models_dir}")
    return checkpoints[epoch]


def _prepare(config: VoiceTrainConfig) -> DatasetResult:
    """Plan the run and write manifests, but do not cut audio yet."""

    name = config.run_name.strip() or time.strftime("%Y%m%d-%H%M%S")
    run_dir = config.runs_dir.resolve() / "voice" / name
    return prepare_dataset(
        config.datasets_dir,
        run_dir / "data",
        holdout_episodes=config.holdout_episodes,
        holdout_fraction=config.holdout_fraction,
        limit=config.limit_utterances,
        cut=False,
    )


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise VoiceTrainError(
            "the voice trainer needs torch and torchaudio; run it in the train "
            "image (docker compose -f compose.yaml --profile train up train) or install them"
        ) from exc
    return torch


def _device_index(device: str, torch: Any) -> str:
    value = device.strip().lower()
    if value in ("", "auto"):
        if not torch.cuda.is_available():
            raise VoiceTrainError(
                "the vendored 3D-Speaker trainer requires CUDA/NCCL; no CUDA "
                "device is available in this environment"
            )
        return "0"
    if value == "cpu":
        raise VoiceTrainError(
            "the vendored 3D-Speaker trainer requires CUDA; use --device cuda:0 "
            "in the train image instead of cpu"
        )
    if value.startswith("cuda"):
        _, _, index = value.partition(":")
        return index or "0"
    if value.isdigit():
        return value
    raise VoiceTrainError(f"unsupported --device {device!r}")


def _run_vendor(
    config: VoiceTrainConfig,
    config_path: Path,
    data_root: Path,
    log_path: Path,
) -> None:
    if not TRAIN_SCRIPT.is_file():
        raise VoiceTrainError(f"vendored 3D-Speaker trainer is missing: {TRAIN_SCRIPT}")
    torch = _torch()
    gpu = _device_index(config.device, torch)
    environment = os.environ.copy()
    # The vendored trainer imports ``speakerlab`` from VENDOR_DIR and, when
    # SpecAugment is enabled, ``dossier_training.voice.augment`` from the
    # training package root.
    training_root = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(VENDOR_DIR), training_root, environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    environment["LOCAL_RANK"] = "0"
    environment["WORLD_SIZE"] = "1"
    environment["MASTER_ADDR"] = "127.0.0.1"
    environment["MASTER_PORT"] = str(29_500 + (os.getpid() % 500))
    argv = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=1",
        "--master_addr",
        environment["MASTER_ADDR"],
        "--master_port",
        environment["MASTER_PORT"],
        str(TRAIN_SCRIPT),
        "--config",
        str(config_path),
        "--seed",
        str(config.seed),
        "--gpu",
        gpu,
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(" ".join(argv) + "\n")
        log.flush()
        try:
            completed = subprocess.run(
                argv,
                cwd=str(VENDOR_DIR),
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise VoiceTrainError(f"could not start the vendor trainer: {exc}") from exc
    if completed.returncode != 0:
        tail = _tail(log_path)
        raise VoiceTrainError(
            f"the vendor trainer exited with {completed.returncode}; see "
            f"{log_path}\n{tail}"
        )
    del data_root


def prepare_finetune_checkpoint(weights: Path | str, models_dir: Path | str) -> Path:
    """Place a pretrained ERes2Net state in the vendor checkpointer layout.

    ``weights`` may be a 3D-Speaker ``CKPT-*`` directory or a raw
    ``embedding_model.ckpt`` state dict. The vendor trainer recovers the most
    recent ``CKPT-*`` under ``<exp_dir>/models`` before the first epoch.
    """

    source = Path(weights)
    target = Path(models_dir) / "CKPT-EPOCH-0-00"
    target.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        candidates = sorted(source.glob("embedding_model.ckpt"))
        if not candidates:
            candidates = sorted(source.glob("**/embedding_model.ckpt"))
        if not candidates:
            raise VoiceTrainError(
                f"no embedding_model.ckpt below the checkpoint directory {source}"
            )
        parameter = candidates[0]
    elif source.is_file():
        parameter = source
    else:
        raise VoiceTrainError(f"pretrained weights are missing: {source}")
    shutil.copyfile(parameter, target / "embedding_model.ckpt")
    (target / "CKPT.yaml").write_text(
        "epoch: 0\nunixtime: 0.0\n", encoding="utf-8", newline="\n"
    )
    return target


def _epoch_of(name: str) -> int:
    _, _, remainder = name.partition("CKPT-EPOCH-")
    digits = remainder.split("-", 1)[0]
    try:
        return int(digits)
    except ValueError:
        return -1


def _tail(path: Path, lines: int = 20) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


# -------------------------------------------------------- calibration embeddings


def embed_dataset(
    checkpoint: Path | str,
    dataset: DatasetResult,
    config: VoiceTrainConfig,
) -> list[ClusterSample]:
    """Calibration samples from the **training** episodes only.

    Validation episodes are embedded separately (:func:`embed_rows` with
    ``split="val"``) so threshold selection and reporting never share data.
    """

    return embed_rows(
        checkpoint,
        dataset,
        config,
        episodes=dataset.train_episodes,
        split="train",
    )


def embed_rows(
    checkpoint: Path | str,
    dataset: DatasetResult,
    config: VoiceTrainConfig,
    *,
    episodes: Sequence[str],
    split: str,
) -> list[ClusterSample]:
    """Average unit embeddings per ``(episode, person)`` for the named episodes."""

    model = load_embedding_model(
        checkpoint,
        fbank_dim=config.fbank_dim,
        embedding_size=config.embedding_size,
        m_channels=config.m_channels,
    )
    selected = set(episodes)
    rows = tuple(row for row in dataset.rows if row.episode in selected)
    return _embed_rows_with_model(model, dataset, config, rows, split=split)


def _embed_rows_with_model(
    model: Any,
    dataset: DatasetResult,
    config: VoiceTrainConfig,
    rows: Sequence[UtteranceRow],
    *,
    split: str,
) -> list[ClusterSample]:
    vectors: dict[tuple[str, str], list[np.ndarray]] = {}
    for row in rows:
        vector = embed_utterance(model, dataset.root / row.wav, config)
        vectors.setdefault((row.episode, row.person_id), []).append(vector)
    samples: list[ClusterSample] = []
    for (episode, person), items in sorted(vectors.items()):
        mean = np.mean(items, axis=0)
        norm = float(np.linalg.norm(mean))
        if norm == 0.0:
            continue
        samples.append(
            ClusterSample(
                episode_id=episode,
                # Split-qualified so train and val clusters can never collide
                # in a calibration key even when they share a person id.
                cluster=f"{split}:{person}",
                person_id=person,
                vector=mean / norm,
            )
        )
    return samples


def load_embedding_model(
    checkpoint: Path | str,
    *,
    fbank_dim: int = 80,
    embedding_size: int = 192,
    m_channels: int = 32,
) -> Any:
    """Instantiate the vendored ERes2Net and load a state dict into it.

    Checkpoints are plain state dicts (or nested dicts of tensors), so
    ``weights_only=True`` is safe and rejects arbitrary pickled objects. A
    legacy checkpoint that embeds optimizer/config objects fails loudly here;
    store the config separately instead of relaxing the load.
    """

    torch = _torch()
    model = eres2net(fbank_dim, embedding_size, m_channels)
    source = Path(checkpoint)
    if not source.is_file():
        raise VoiceTrainError(f"checkpoint is missing: {source}")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if isinstance(state, Mapping) and "embedding_model" in state:
        state = state["embedding_model"]
    if isinstance(state, Mapping) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, Mapping):
        raise VoiceTrainError(f"{source} is not a state dict")
    cleaned = {
        str(key).removeprefix("module."): value
        for key, value in state.items()
    }
    try:
        model.load_state_dict(cleaned)
    except RuntimeError as exc:
        raise VoiceTrainError(f"{source} does not match ERes2Net: {exc}") from exc
    model.eval()
    return model


def eres2net(fbank_dim: int, embedding_size: int, m_channels: int) -> Any:
    """Build the vendored ERes2Net after adding the vendor tree to ``sys.path``."""

    _import_vendor()
    from speakerlab.models.eres2net.ERes2Net import ERes2Net

    return ERes2Net(
        feat_dim=int(fbank_dim),
        embedding_size=int(embedding_size),
        m_channels=int(m_channels),
    )


def _import_vendor() -> None:
    path = str(VENDOR_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)


def embed_utterance(model: Any, wav: Path, config: VoiceTrainConfig) -> np.ndarray:
    """Kaldi fbank + mean normalisation + one ERes2Net forward pass."""

    import torch
    import torchaudio
    import torchaudio.compliance.kaldi as kaldi

    waveform, sample_rate = torchaudio.load(str(wav))
    if sample_rate != 16_000:
        raise VoiceTrainError(f"{wav} is {sample_rate} Hz; expected 16000")
    mono = waveform.mean(dim=0, keepdim=True)
    features = kaldi.fbank(
        mono,
        num_mel_bins=int(config.fbank_dim),
        sample_frequency=16_000,
        dither=0,
    )
    features = features - features.mean(0, keepdim=True)
    with torch.no_grad():
        embedding = model(features.unsqueeze(0))
    vector = embedding.reshape(-1).cpu().numpy().astype(np.float64)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise VoiceTrainError(f"{wav} produced a zero embedding")
    return vector / norm


__all__ = [
    "SELECTION_METRIC",
    "EpochMetrics",
    "VoiceTrainError",
    "VoiceTrainResult",
    "checkpoint_for_epoch",
    "embed_dataset",
    "embed_rows",
    "embed_utterance",
    "epoch_record",
    "eres2net",
    "evaluate_epochs",
    "load_embedding_model",
    "prepare_finetune_checkpoint",
    "require_validation",
    "run_training",
    "select_epoch",
]
