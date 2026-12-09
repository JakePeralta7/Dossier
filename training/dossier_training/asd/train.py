"""Fine-tune the vendored Light-ASD network on Dossier labels (M6).

Run it through the package entrypoint::

    PYTHONPATH=training python -m dossier_training.run train-asd \
        --datasets /data/datasets --holdout-episode shows/s/ep12 --epochs 10

The trainer is deliberately offline: no wandb, no downloads, no dataset
fetches. It requires torch and OpenCV (for the clip loader) and the CLI reports
a clear message when either is missing. Tests import this module only behind an
``importorskip('torch')`` guard.

Validation is per frame on held-out episodes using
:func:`dossier_training.eval.asd.compute_asd` (average precision, ROC AUC and
per-video AP/AUC). The epoch is selected by validation average precision, with
validation loss and then the earliest epoch as deterministic tie-breaks; the F1
decision threshold is calibrated afterwards on the **training** split so it is
never chosen and reported on the same frames. The checkpoint stores the model
state plus the metrics the train worker writes to ``model.metrics``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..eval.asd import AsdFrame, compute_asd, per_video_metrics
from .config import (
    TrainConfig,
    add_train_arguments,
    train_config_from_args,
)
from .dataset import (
    AsdDataError,
    ClipData,
    ClipWindow,
    EpisodeSpec,
    discover_episodes,
    load_clip,
    load_face_clips,
    load_turns,
    pad_window_batch,
    split_episodes,
    windows_for_clip,
)
from .model import LightAsdModel, load_checkpoint, load_pretrained, save_checkpoint
from .selection import (
    THRESHOLD_TIE_BREAK,
    calibrate_threshold,
    prf_at,
    select_best_epoch,
)

CACHE_LIMIT = 32


class AsdTrainError(RuntimeError):
    """The fine-tune cannot start or continue."""


@dataclass(frozen=True, slots=True)
class TrainResult:
    run_dir: Path
    checkpoint: Path
    metrics: dict[str, Any]
    train_episodes: tuple[str, ...]
    val_episodes: tuple[str, ...]
    train_windows: int
    val_windows: int


@dataclass(frozen=True, slots=True)
class _Batch:
    audio: Any
    video: Any
    labels: Any
    lengths: Any
    keys: tuple[str, ...]


def run_training(config: TrainConfig) -> TrainResult:
    """Discover episodes, split by episode, fine-tune, and checkpoint the best epoch."""

    import torch

    config = _validate_config(config)
    specs = _select_episodes(discover_episodes(config.datasets_dir), config.episodes)
    train_keys, val_keys = split_episodes(
        [spec.key for spec in specs],
        holdout_episodes=config.holdout_episodes,
        holdout_fraction=config.holdout_fraction,
    )
    by_key = {spec.key: spec for spec in specs}
    train_specs = [by_key[key] for key in train_keys]
    val_specs = [by_key[key] for key in val_keys]
    turns = {spec.key: load_turns(spec) for spec in specs}

    train_windows = _collect_windows(train_specs, config)
    val_windows = _collect_windows(val_specs, config)
    if not train_windows:
        raise AsdTrainError("no confirmed face tracks produced training windows")
    if not val_windows:
        raise AsdTrainError("held-out episodes produced no validation windows")

    device = _resolve_device(config.device)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    random.seed(config.seed)
    np.random.seed(config.seed)

    model = LightAsdModel()
    if config.weights is not None:
        report = load_pretrained(model, config.weights)
        print(f"pretrained: {report.summary}")
        if report.loaded == 0:
            raise AsdTrainError(f"no usable tensors in {config.weights}")
    else:
        print("pretrained: skipped (random initialisation)")
    model.to(device)

    train_dataset = AsdWindowDataset(train_windows, turns)
    val_dataset = AsdWindowDataset(val_windows, turns)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=_collate,
        generator=generator,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=_collate,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    run_name = config.run_name or time.strftime("asd-%Y%m%d-%H%M%S")
    run_dir = Path(config.runs_dir) / "asd" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_checkpoint = run_dir / "best.pt"
    last_checkpoint = run_dir / "last.pt"
    for epoch in range(1, config.epochs + 1):
        loss = _train_epoch(model, train_loader, optimizer, device)
        if loss is None:
            raise AsdTrainError("every training window failed to decode")
        validation = _evaluate(model, val_loader, device)
        record = {
            "train_loss": round(loss, 6),
            "val_ap": round(validation["ap"], 6),
            "val_auc": (
                None if validation["auc"] is None else round(validation["auc"], 6)
            ),
            "val_loss": round(validation["loss"], 6),
            "val_frames": validation["n_frames"],
            "epoch": epoch,
        }
        history.append(record)
        print(
            f"epoch {epoch}/{config.epochs} "
            f"train_loss={record['train_loss']:.4f} "
            f"val_ap={record['val_ap']:.4f} val_loss={record['val_loss']:.4f}"
        )
        save_checkpoint(
            last_checkpoint,
            model,
            metrics=record,
            config=asd_config_dict(config),
        )
        if select_best_epoch(history) is record:
            save_checkpoint(
                best_checkpoint,
                model,
                metrics=record,
                config=asd_config_dict(config),
            )

    best = select_best_epoch(history)
    # The F1 threshold is calibrated on the training split of the selected
    # epoch, then only applied to validation: never selected and reported on
    # the same frames.
    best_model, _, _ = load_checkpoint(best_checkpoint, device=device)
    train_frames = _predict_frames(best_model, train_loader, device)
    threshold = calibrate_threshold(train_frames)
    final = _evaluate(best_model, val_loader, device, threshold=threshold)
    metrics: dict[str, Any] = {
        **best,
        "val_f1": round(final["f1"], 6),
        "val_precision": round(final["precision"], 6),
        "val_recall": round(final["recall"], 6),
        "val_auc": None if final["auc"] is None else round(final["auc"], 6),
        "val_per_video": final["per_video"],
        "threshold": round(threshold, 6),
        "threshold_source": "train",
        "threshold_tie_break": THRESHOLD_TIE_BREAK,
        "selection_metric": "val_ap",
        "selection_tie_break": "val_loss, then earliest epoch",
        "best_epoch": best["epoch"],
        "epochs": history,
        "heldout_episodes": list(val_keys),
        "heldout_episode": val_keys[0] if len(val_keys) == 1 else None,
        "train_episodes": list(train_keys),
        "val_episodes": list(val_keys),
        "train_windows": len(train_windows),
        "val_windows": len(val_windows),
        "device": device,
        "lr": config.lr,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return TrainResult(
        run_dir=run_dir,
        checkpoint=best_checkpoint,
        metrics=metrics,
        train_episodes=tuple(train_keys),
        val_episodes=tuple(val_keys),
        train_windows=len(train_windows),
        val_windows=len(val_windows),
    )


class AsdWindowDataset:
    """Lazily decoded fixed-length windows with a small LRU cache."""

    def __init__(self, windows: list[ClipWindow], turns: dict[str, tuple[Any, ...]]) -> None:
        self.windows = windows
        self.turns = turns
        self._cache: OrderedDict[tuple[str, int, int], ClipData | None] = OrderedDict()

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(
        self, index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
        window = self.windows[index]
        key = (window.clip.track_id, window.start_frame, window.end_frame)
        if key in self._cache:
            data = self._cache.pop(key)
            self._cache[key] = data
        else:
            try:
                data = load_clip(
                    window.clip,
                    self.turns[window.clip.episode],
                    window,
                )
            except AsdDataError as exc:
                print(f"skipping {window.clip.track_id}: {exc}", file=sys.stderr)
                data = None
            self._cache[key] = data
            while len(self._cache) > CACHE_LIMIT:
                self._cache.popitem(last=False)
        if data is None:
            return None
        name = (
            f"{window.clip.episode}/{window.clip.track_id}:"
            f"{window.start_frame}-{window.end_frame}"
        )
        return data.audio, data.video, data.labels, name


def _collate(
    batch: list[tuple[np.ndarray, np.ndarray, np.ndarray, str] | None],
) -> _Batch | None:
    import torch

    items = [item for item in batch if item is not None]
    if not items:
        return None
    padded = pad_window_batch([(item[0], item[1], item[2]) for item in items])
    return _Batch(
        audio=torch.from_numpy(padded.audio),
        video=torch.from_numpy(padded.video).unsqueeze(2),  # [B,T,1,H,W]
        labels=torch.from_numpy(padded.labels),
        lengths=torch.from_numpy(padded.lengths),
        keys=tuple(item[3] for item in items),
    )


def _frame_mask(lengths: Any, frames: int, device: str) -> Any:
    import torch

    positions = torch.arange(frames, device=device).unsqueeze(0)
    return (positions < lengths.to(device).unsqueeze(1)).float()


def _train_epoch(
    model: LightAsdModel,
    loader: Any,
    optimizer: Any,
    device: str,
) -> float | None:
    import torch.nn.functional as functional

    model.train()
    total_loss = 0.0
    total_frames = 0
    for batch in loader:
        if batch is None:
            continue
        audio = batch.audio.to(device)
        video = batch.video.to(device)
        labels = batch.labels.to(device).float()
        mask = _frame_mask(batch.lengths, labels.shape[1], device)
        optimizer.zero_grad()
        logits = model.forward_logits(audio, video)
        elementwise = functional.binary_cross_entropy_with_logits(
            logits, labels, reduction="none"
        )
        loss = (elementwise * mask).sum() / mask.sum().clamp_min(1)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * int(mask.sum())
        total_frames += int(mask.sum())
    if total_frames == 0:
        return None
    return total_loss / total_frames


def _predict_frames(model: LightAsdModel, loader: Any, device: str) -> list[AsdFrame]:
    frames, _videos = _collect_frames(model, loader, device)
    return frames


def _collect_frames(
    model: LightAsdModel, loader: Any, device: str
) -> tuple[list[AsdFrame], dict[str, list[AsdFrame]]]:
    """Per-frame scores and their per-window grouping."""

    import torch

    model.eval()
    frames: list[AsdFrame] = []
    videos: dict[str, list[AsdFrame]] = {}
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            audio = batch.audio.to(device)
            video = batch.video.to(device)
            scores = torch.sigmoid(model.forward_logits(audio, video)).cpu().numpy()
            labels = batch.labels.numpy()
            for row, (name, length) in enumerate(
                zip(batch.keys, batch.lengths.tolist(), strict=True)
            ):
                for index in range(int(length)):
                    frame = AsdFrame(
                        t=index / 25.0,
                        ref=int(labels[row, index]),
                        score=float(scores[row, index]),
                    )
                    frames.append(frame)
                    videos.setdefault(name, []).append(frame)
    return frames, videos


def _evaluate(
    model: LightAsdModel,
    loader: Any,
    device: str,
    *,
    threshold: float | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as functional

    model.eval()
    frames: list[AsdFrame] = []
    videos: dict[str, list[AsdFrame]] = {}
    total_loss = 0.0
    total_frames = 0
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            audio = batch.audio.to(device)
            video = batch.video.to(device)
            labels = batch.labels.to(device).float()
            mask = _frame_mask(batch.lengths, labels.shape[1], device)
            logits = model.forward_logits(audio, video)
            elementwise = functional.binary_cross_entropy_with_logits(
                logits, labels, reduction="none"
            )
            total_loss += float((elementwise * mask).sum().cpu())
            total_frames += int(mask.sum())
            scores = torch.sigmoid(logits).cpu().numpy()
            label_rows = labels.cpu().numpy()
            for row, (name, length) in enumerate(
                zip(batch.keys, batch.lengths.tolist(), strict=True)
            ):
                for index in range(int(length)):
                    frame = AsdFrame(
                        t=index / 25.0,
                        ref=int(label_rows[row, index]),
                        score=float(scores[row, index]),
                    )
                    frames.append(frame)
                    videos.setdefault(name, []).append(frame)
    if not frames:
        return {
            "ap": 0.0,
            "auc": None,
            "n_frames": 0,
            "positives": 0,
            "loss": 0.0,
            "per_video": [],
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
        }
    result = compute_asd(frames)
    payload: dict[str, Any] = {
        "ap": result.average_precision,
        "auc": result.roc_auc,
        "n_frames": result.n_frames,
        "positives": result.positives,
        "loss": total_loss / total_frames if total_frames else 0.0,
        "per_video": per_video_metrics(videos),
    }
    if threshold is not None:
        precision, recall, f1 = prf_at(frames, threshold)
        payload.update({"f1": f1, "precision": precision, "recall": recall})
    return payload


def _collect_windows(specs: list[EpisodeSpec], config: TrainConfig) -> list[ClipWindow]:
    windows: list[ClipWindow] = []
    for spec in specs:
        for clip in load_face_clips(spec):
            windows.extend(
                windows_for_clip(
                    clip,
                    window_frames=config.window_frames,
                    stride=config.stride,
                    min_frames=config.min_frames,
                )
            )
    if config.limit_windows > 0:
        windows = windows[: config.limit_windows]
    return windows


def _select_episodes(specs: list[EpisodeSpec], requested: tuple[str, ...]) -> list[EpisodeSpec]:
    if not requested:
        return specs
    selected: list[EpisodeSpec] = []
    missing: list[str] = []
    for name in requested:
        matches = [
            spec
            for spec in specs
            if spec.key == name or spec.key.rsplit("/", 1)[-1] == name
        ]
        if not matches:
            missing.append(name)
        selected.extend(spec for spec in matches if spec not in selected)
    if missing:
        raise AsdTrainError(f"episode(s) not found: {', '.join(missing)}")
    return selected


def _resolve_device(requested: str) -> str:
    import torch

    if requested in ("", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise AsdTrainError(
            f"device {requested!r} was requested but this interpreter has no CUDA"
        )
    return requested


def _validate_config(config: TrainConfig) -> TrainConfig:
    if config.epochs <= 0:
        raise AsdTrainError("epochs must be positive")
    if config.batch_size <= 0:
        raise AsdTrainError("batch_size must be positive")
    if config.lr <= 0:
        raise AsdTrainError("lr must be positive")
    if config.window_frames <= 0:
        raise AsdTrainError("window_frames must be positive")
    if config.stride is not None and config.stride <= 0:
        raise AsdTrainError("stride must be positive")
    if config.weights is not None and not Path(config.weights).is_file():
        raise AsdTrainError(f"pretrained weights are missing: {config.weights}")
    return config


def asd_config_dict(config: TrainConfig) -> dict[str, Any]:
    return {
        "datasets_dir": str(config.datasets_dir),
        "holdout_episodes": list(config.holdout_episodes),
        "holdout_fraction": config.holdout_fraction,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "lr": config.lr,
        "device": config.device,
        "window_frames": config.window_frames,
        "stride": config.stride,
        "min_frames": config.min_frames,
        "seed": config.seed,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dossier_training.asd.train",
        description="Fine-tune Light-ASD on a Dossier dataset.",
    )
    add_train_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import torch  # noqa: F401 - produce the clear missing-dependency message
    except ImportError:
        print(
            "train-asd: torch is not installed; run this in the train image "
            "(docker compose --profile train up train) or install torch",
            file=sys.stderr,
        )
        return 1
    try:
        result = run_training(train_config_from_args(args))
    except (AsdTrainError, AsdDataError, OSError) as exc:
        print(f"train-asd: {exc}", file=sys.stderr)
        return 1
    print(f"best checkpoint: {result.checkpoint}")
    print(json.dumps(result.metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "AsdTrainError",
    "AsdWindowDataset",
    "TrainResult",
    "asd_config_dict",
    "build_parser",
    "main",
    "run_training",
]
