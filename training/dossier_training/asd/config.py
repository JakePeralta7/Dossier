"""Torch-free option parsing shared by the trainer, exporter, and ``run.py``.

Keeping the argument definitions here means ``python -m dossier_training.run
train-asd --help`` and ``... export-asd --help`` never import torch, OpenCV, or
the network. The actual recipes import the heavy packages inside their entry
points.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..storage import persisted_path_setting

DEFAULT_DATASETS_DIR = Path("/data/datasets")
DEFAULT_RUNS_DIR = Path("/data/runs")
DEFAULT_MODELS_DIR = Path("/data/models")
VENDOR_WEIGHTS = (
    Path(__file__).resolve().parent / "vendor" / "light_asd" / "weight" / "pretrain_ava_cvpr.pt"
)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Everything one fine-tune run needs; paths are resolved by the trainer."""

    datasets_dir: Path
    runs_dir: Path
    episodes: tuple[str, ...] = ()
    holdout_episodes: tuple[str, ...] = ()
    holdout_fraction: float = 0.0
    epochs: int = 5
    batch_size: int = 2
    lr: float = 1e-4
    device: str = "auto"
    run_name: str = ""
    weights: Path | None = VENDOR_WEIGHTS
    window_frames: int = 100
    stride: int | None = None
    min_frames: int = 1
    num_workers: int = 0
    seed: int = 0
    limit_windows: int = 0


def add_train_arguments(parser: argparse.ArgumentParser, *, group_name: str = "train-asd") -> None:
    group = parser.add_argument_group(group_name)
    group.add_argument(
        "--datasets",
        metavar="DIR",
        default=None,
        help=(
            "dataset root containing shows/<show>/<episode>/episode.toml "
            "(default: persisted datasets_dir setting, else /data/datasets)"
        ),
    )
    group.add_argument(
        "--episode",
        action="append",
        default=[],
        dest="episode",
        metavar="KEY",
        help="restrict training to this episode key or directory name (repeatable)",
    )
    group.add_argument(
        "--holdout-episode",
        action="append",
        default=[],
        dest="holdout_episode",
        metavar="KEY",
        help="episode key or directory name kept for validation (repeatable)",
    )
    group.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.0,
        metavar="FRACTION",
        help="deterministic tail fraction of episodes held out (default: 0)",
    )
    group.add_argument("--epochs", type=int, default=5)
    group.add_argument("--batch-size", type=int, default=2)
    group.add_argument("--lr", type=float, default=1e-4)
    group.add_argument("--device", default="auto", help="cpu, cuda, cuda:0, or auto (default)")
    group.add_argument("--run-name", default="", help="runs/asd/<name> (default: timestamp)")
    group.add_argument(
        "--runs-dir",
        default=os.environ.get("DOSSIER_RUNS_DIR", str(DEFAULT_RUNS_DIR)),
        metavar="DIR",
    )
    group.add_argument(
        "--weights",
        default=str(VENDOR_WEIGHTS),
        metavar="PATH",
        help="pretrained checkpoint (default: the vendored AVA weights)",
    )
    group.add_argument("--window-frames", type=int, default=100)
    group.add_argument(
        "--stride", type=int, default=None, help="window stride in frames (default: window)"
    )
    group.add_argument("--min-frames", type=int, default=1)
    group.add_argument("--num-workers", type=int, default=0)
    group.add_argument("--seed", type=int, default=0)
    group.add_argument(
        "--limit-windows",
        type=int,
        default=0,
        metavar="N",
        help="debug cap on training windows (0 means no cap)",
    )


def train_config_from_args(args: argparse.Namespace) -> TrainConfig:
    datasets = getattr(args, "datasets", None)
    return TrainConfig(
        datasets_dir=(
            Path(datasets)
            if datasets
            else persisted_path_setting("datasets_dir", DEFAULT_DATASETS_DIR)
        ),
        runs_dir=Path(args.runs_dir),
        episodes=tuple(args.episode or ()),
        holdout_episodes=tuple(args.holdout_episode or ()),
        holdout_fraction=args.holdout_fraction,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        run_name=args.run_name,
        weights=Path(args.weights) if args.weights else None,
        window_frames=args.window_frames,
        stride=args.stride,
        min_frames=args.min_frames,
        num_workers=args.num_workers,
        seed=args.seed,
        limit_windows=args.limit_windows,
    )


def asd_config_dict(config: TrainConfig) -> dict[str, Any]:
    """Every :class:`TrainConfig` field as JSON-safe lineage."""

    return {
        "datasets_dir": str(config.datasets_dir),
        "runs_dir": str(config.runs_dir),
        "episodes": list(config.episodes),
        "holdout_episodes": list(config.holdout_episodes),
        "holdout_fraction": config.holdout_fraction,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "lr": config.lr,
        "device": config.device,
        "run_name": config.run_name,
        "weights": None if config.weights is None else str(config.weights),
        "window_frames": config.window_frames,
        "stride": config.stride,
        "min_frames": config.min_frames,
        "num_workers": config.num_workers,
        "seed": config.seed,
        "limit_windows": config.limit_windows,
    }


def add_export_arguments(
    parser: argparse.ArgumentParser, *, group_name: str = "export-asd"
) -> None:
    group = parser.add_argument_group(group_name)
    group.add_argument("--checkpoint", required=False, metavar="PATH")
    group.add_argument(
        "--models-dir",
        default=None,
        metavar="DIR",
        help="destination directory (default: persisted models_dir setting)",
    )
    group.add_argument("--filename", default="asd.pt", metavar="NAME")
    group.add_argument("--name", help="model row name (default: light-asd-dossier)")
    group.add_argument("--version", help="model row version (default: v1)")
    group.add_argument("--no-onnx", action="store_true", help="skip the optional ONNX export")
    group.add_argument("--register", action="store_true", help="insert/update the model row")
    group.add_argument(
        "--database-url", help="psycopg URL for --register (default: DOSSIER_DATABASE_URL)"
    )


def export_models_dir_from_args(args: argparse.Namespace) -> Path:
    value = getattr(args, "models_dir", None)
    return Path(value) if value else persisted_path_setting("models_dir", DEFAULT_MODELS_DIR)


__all__ = [
    "DEFAULT_MODELS_DIR",
    "DEFAULT_RUNS_DIR",
    "VENDOR_WEIGHTS",
    "TrainConfig",
    "add_export_arguments",
    "add_train_arguments",
    "asd_config_dict",
    "export_models_dir_from_args",
    "train_config_from_args",
]
