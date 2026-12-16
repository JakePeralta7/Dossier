"""Torch-free options, paths and config generation for the voice recipe.

``python -m dossier_training.run train-voice --help`` and ``export-voice
--help`` must work in the base environment, so this module imports only
``argparse``, ``os``, ``dataclasses`` and (inside the config builder) PyYAML.
The trainer/exporter import torch inside their entry points.

The vendored 3D-Speaker recipe uses ``<placeholder>`` interpolation resolved by
``speakerlab.utils.config.build_config``. We start from the checked-in
``eres2net_lm.yaml`` (large-margin fine-tune), set the run-specific top-level
keys, and disable noise/reverb augmentation because Dossier has no MUSAN/RIR
corpora and nothing may be downloaded at training time.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..storage import persisted_path_setting

DEFAULT_DATASETS_DIR = Path("/data/datasets")
DEFAULT_RUNS_DIR = Path("/data/runs")
DEFAULT_MODELS_DIR = Path("/data/models")
DEFAULT_FILENAME = "voice.onnx"
DEFAULT_WINDOWS = 300  # fixed input frames exported by M7 (3.0 s at 10 ms hop)

VENDOR_DIR = Path(__file__).resolve().parent / "vendor" / "3d_speaker"
BASELINE_CONFIG = VENDOR_DIR / "egs" / "3dspeaker" / "sv-eres2net" / "conf" / "eres2net_lm.yaml"
TRAIN_SCRIPT = VENDOR_DIR / "speakerlab" / "bin" / "train.py"
EXPORT_SCRIPT = VENDOR_DIR / "speakerlab" / "bin" / "export_speaker_embedding_onnx.py"

# A torch-free/no-PyYAML fallback for the vendored large-margin recipe. The
# train image installs PyYAML, so it normally reads the real YAML; the base app
# test environment still needs to prove config generation. A test compares this
# mapping to the YAML whenever PyYAML is available.
_FALLBACK_BASELINE: dict[str, Any] = {
    "data": None,
    "noise": None,
    "reverb": None,
    "exp_dir": None,
    "num_epoch": 7,
    "save_epoch_freq": 1,
    "log_batch_freq": 100,
    "wav_len": 6.0,
    "sample_rate": 16_000,
    "aug_prob": 0.8,
    "speed_pertub": True,
    "lm": False,
    "lr": 1e-4,
    "min_lr": 2e-5,
    "batch_size": 128,
    "num_workers": 16,
    "fbank_dim": 80,
    "m_channels": 32,
    "embedding_size": 192,
    "num_classes": 10_000,
    "wav_reader": {
        "obj": "speakerlab.process.processor.WavReader",
        "args": {
            "duration": "<wav_len>",
            "sample_rate": "<sample_rate>",
            "speed_pertub": "<speed_pertub>",
            "lm": "<lm>",
        },
    },
    "label_encoder": {
        "obj": "speakerlab.process.processor.SpkLabelEncoder",
        "args": {"data_file": "<data>"},
    },
    "feature_extractor": {
        "obj": "speakerlab.process.processor.FBank",
        "args": {
            "n_mels": "<fbank_dim>",
            "sample_rate": "<sample_rate>",
            "mean_nor": True,
        },
    },
    "augmentations": {
        "obj": "speakerlab.process.processor.SpkVeriAug",
        "args": {
            "aug_prob": "<aug_prob>",
            "noise_file": "<noise>",
            "reverb_file": "<reverb>",
        },
    },
    "preprocessor": {
        "wav_reader": "<wav_reader>",
        "label_encoder": "<label_encoder>",
        "augmentations": "<augmentations>",
        "feature_extractor": "<feature_extractor>",
    },
    "epoch_counter": {
        "obj": "speakerlab.utils.epoch.EpochCounter",
        "args": {"limit": "<num_epoch>"},
    },
    "dataset": {
        "obj": "speakerlab.dataset.dataset.WavSVDataset",
        "args": {"data_file": "<data>", "preprocessor": "<preprocessor>"},
    },
    "dataloader": {
        "obj": "torch.utils.data.DataLoader",
        "args": {
            "dataset": "<dataset>",
            "batch_size": "<batch_size>",
            "num_workers": "<num_workers>",
            "pin_memory": True,
            "drop_last": True,
        },
    },
    "embedding_model": {
        "obj": "speakerlab.models.eres2net.ERes2Net.ERes2Net",
        "args": {
            "feat_dim": "<fbank_dim>",
            "embedding_size": "<embedding_size>",
            "m_channels": "<m_channels>",
        },
    },
    "classifier": {
        "obj": "speakerlab.models.campplus.classifier.CosineClassifier",
        "args": {"input_dim": "<embedding_size>", "out_neurons": "<num_classes>"},
    },
    "optimizer": {
        "obj": "torch.optim.SGD",
        "args": {
            "params": None,
            "lr": "<lr>",
            "momentum": 0.9,
            "nesterov": True,
            "weight_decay": 1e-4,
        },
    },
    "lr_scheduler": {
        "obj": "speakerlab.process.scheduler.WarmupCosineScheduler",
        "args": {
            "optimizer": "<optimizer>",
            "min_lr": "<min_lr>",
            "max_lr": "<lr>",
            "warmup_epoch": 1,
            "fix_epoch": "<num_epoch>",
            "step_per_epoch": None,
        },
    },
    "loss": {
        "obj": "speakerlab.loss.margin_loss.ArcMarginLoss",
        "args": {"scale": 32.0, "margin": 0.5, "easy_margin": False},
    },
    "margin_scheduler": {
        "obj": "speakerlab.process.scheduler.MarginScheduler",
        "args": {
            "criterion": "<loss>",
            "initial_margin": 0.5,
            "final_margin": 0.5,
            "increase_start_epoch": 0,
            "fix_epoch": 0,
            "step_per_epoch": None,
        },
    },
    "checkpointer": {
        "obj": "speakerlab.utils.checkpoint.Checkpointer",
        "args": {
            "checkpoints_dir": "<exp_dir>/models",
            "recoverables": {
                "embedding_model": "<embedding_model>",
                "classifier": "<classifier>",
                "epoch_counter": "<epoch_counter>",
            },
        },
    },
}


class VoiceConfigError(ValueError):
    """The voice recipe cannot be configured from these arguments."""


@dataclass(frozen=True, slots=True)
class VoiceTrainConfig:
    """Everything one voice fine-tune needs; paths are resolved by the trainer."""

    datasets_dir: Path
    runs_dir: Path
    models_dir: Path = DEFAULT_MODELS_DIR
    holdout_episodes: tuple[str, ...] = ()
    holdout_fraction: float = 0.0
    epochs: int = 7
    batch_size: int = 16
    lr: float = 1e-4
    fbank_dim: int = 80
    embedding_size: int = 192
    m_channels: int = 32
    device: str = "auto"
    run_name: str = ""
    weights: Path | None = None
    seed: int = 0
    num_workers: int = 0
    wav_len_s: float = 6.0
    aug_prob: float = 0.0
    filename: str = DEFAULT_FILENAME
    windows: int = DEFAULT_WINDOWS
    precision_floor: float = 0.8
    limit_utterances: int = 0
    speed_perturb: bool = False
    spec_augment: bool = False


@dataclass(frozen=True, slots=True)
class VoiceExportConfig:
    checkpoint: Path
    models_dir: Path = DEFAULT_MODELS_DIR
    filename: str = DEFAULT_FILENAME
    embedding_size: int = 192
    fbank_dim: int = 80
    m_channels: int = 32
    windows: int = DEFAULT_WINDOWS


def add_train_voice_arguments(
    parser: argparse.ArgumentParser, *, group_name: str = "train-voice"
) -> None:
    group = parser.add_argument_group(group_name)
    group.add_argument(
        "--voice-datasets",
        dest="datasets",
        metavar="DIR",
        default=None,
        help=(
            "dataset root containing shows/<show>/<episode>/episode.toml "
            "(default: persisted datasets_dir setting)"
        ),
    )
    group.add_argument(
        "--voice-runs-dir",
        dest="runs_dir",
        default=os.environ.get("DOSSIER_RUNS_DIR", str(DEFAULT_RUNS_DIR)),
        metavar="DIR",
    )
    group.add_argument(
        "--voice-models-dir",
        dest="models_dir",
        default=None,
        metavar="DIR",
        help="models directory (default: persisted models_dir setting)",
    )
    group.add_argument(
        "--voice-holdout-episode",
        action="append",
        default=[],
        dest="holdout_episode",
        metavar="KEY",
        help="episode key or directory name kept for validation (repeatable)",
    )
    group.add_argument(
        "--voice-holdout-fraction",
        dest="holdout_fraction",
        type=float,
        default=0.0,
        metavar="FRACTION",
        help="deterministic tail fraction of episodes held out (default: 0)",
    )
    group.add_argument("--voice-epochs", dest="epochs", type=int, default=7)
    group.add_argument("--voice-batch-size", dest="batch_size", type=int, default=16)
    group.add_argument("--voice-lr", dest="lr", type=float, default=1e-4)
    group.add_argument("--voice-fbank-dim", dest="fbank_dim", type=int, default=80)
    group.add_argument("--voice-embedding-size", dest="embedding_size", type=int, default=192)
    group.add_argument("--voice-m-channels", dest="m_channels", type=int, default=32)
    group.add_argument(
        "--voice-device",
        dest="device",
        default="auto",
        help="cpu, cuda, cuda:0, or auto (default)",
    )
    group.add_argument(
        "--voice-run-name",
        dest="run_name",
        default="",
        help="runs/voice/<name> (default: timestamp)",
    )
    group.add_argument(
        "--voice-weights",
        dest="weights",
        default=None,
        metavar="PATH",
        help="pretrained ERes2Net state_dict or 3D-Speaker CKPT-* directory",
    )
    group.add_argument("--voice-seed", dest="seed", type=int, default=0)
    group.add_argument("--voice-num-workers", dest="num_workers", type=int, default=0)
    group.add_argument("--voice-wav-len", dest="wav_len_s", type=float, default=6.0)
    group.add_argument(
        "--voice-aug-prob",
        dest="aug_prob",
        type=float,
        default=0.0,
        help="noise/reverb augmentation probability (default: 0, no corpora needed)",
    )
    group.add_argument(
        "--voice-filename", dest="filename", default=DEFAULT_FILENAME, metavar="NAME"
    )
    group.add_argument(
        "--voice-windows",
        dest="windows",
        type=int,
        default=DEFAULT_WINDOWS,
        help="fixed ONNX input frames (default: 300)",
    )
    group.add_argument(
        "--voice-precision-floor",
        dest="precision_floor",
        type=float,
        default=0.8,
        help="minimum precision for threshold selection (default: 0.8)",
    )
    group.add_argument(
        "--voice-limit-utterances",
        dest="limit_utterances",
        type=int,
        default=0,
        metavar="N",
        help="debug cap on prepared utterances (0 means no cap)",
    )
    group.add_argument(
        "--voice-speed-perturb",
        dest="speed_perturb",
        action="store_true",
        help="enable speed perturbation (the vendor needs lm=true too; off by default)",
    )
    group.add_argument(
        "--voice-spec-augment",
        dest="spec_augment",
        action="store_true",
        help="apply SpecAugment to the training features (off by default)",
    )


def add_export_voice_arguments(
    parser: argparse.ArgumentParser, *, group_name: str = "export-voice"
) -> None:
    group = parser.add_argument_group(group_name)
    group.add_argument(
        "--export-voice-checkpoint",
        dest="voice_checkpoint",
        metavar="PATH",
        help="runs/voice/<run>/best.ckpt",
    )
    group.add_argument(
        "--export-voice-models-dir",
        dest="voice_models_dir",
        default=None,
        metavar="DIR",
        help="destination directory (default: persisted models_dir setting)",
    )
    group.add_argument(
        "--export-voice-filename",
        dest="voice_filename",
        default=DEFAULT_FILENAME,
        metavar="NAME",
    )
    group.add_argument(
        "--export-voice-embedding-size",
        dest="voice_embedding_size",
        type=int,
        default=192,
    )
    group.add_argument("--export-voice-fbank-dim", dest="voice_fbank_dim", type=int, default=80)
    group.add_argument("--export-voice-m-channels", dest="voice_m_channels", type=int, default=32)
    group.add_argument(
        "--export-voice-windows", dest="voice_windows", type=int, default=DEFAULT_WINDOWS
    )
    group.add_argument("--export-voice-name", dest="voice_name", help="model row name")
    group.add_argument("--export-voice-version", dest="voice_version", help="model row version")
    group.add_argument(
        "--export-voice-register",
        dest="voice_register",
        action="store_true",
        help="insert/update the voice model row",
    )
    group.add_argument(
        "--export-voice-database-url",
        dest="voice_database_url",
        help="psycopg URL for --export-voice-register",
    )


def train_config_from_args(args: argparse.Namespace) -> VoiceTrainConfig:
    datasets = getattr(args, "datasets", None)
    models = getattr(args, "models_dir", None)
    return VoiceTrainConfig(
        datasets_dir=(
            Path(datasets)
            if datasets
            else persisted_path_setting("datasets_dir", DEFAULT_DATASETS_DIR)
        ),
        runs_dir=Path(args.runs_dir),
        models_dir=(
            Path(models) if models else persisted_path_setting("models_dir", DEFAULT_MODELS_DIR)
        ),
        holdout_episodes=tuple(args.holdout_episode or ()),
        holdout_fraction=args.holdout_fraction,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        fbank_dim=args.fbank_dim,
        embedding_size=args.embedding_size,
        m_channels=args.m_channels,
        device=args.device,
        run_name=args.run_name,
        weights=Path(args.weights) if args.weights else None,
        seed=args.seed,
        num_workers=args.num_workers,
        wav_len_s=args.wav_len_s,
        aug_prob=args.aug_prob,
        filename=args.filename,
        windows=args.windows,
        precision_floor=args.precision_floor,
        limit_utterances=args.limit_utterances,
        speed_perturb=args.speed_perturb,
        spec_augment=args.spec_augment,
    )


def export_config_from_args(args: argparse.Namespace) -> VoiceExportConfig:
    if not args.voice_checkpoint:
        raise VoiceConfigError("export-voice: --export-voice-checkpoint is required")
    models = getattr(args, "voice_models_dir", None)
    return VoiceExportConfig(
        checkpoint=Path(args.voice_checkpoint),
        models_dir=(
            Path(models) if models else persisted_path_setting("models_dir", DEFAULT_MODELS_DIR)
        ),
        filename=args.voice_filename,
        embedding_size=args.voice_embedding_size,
        fbank_dim=args.voice_fbank_dim,
        m_channels=args.voice_m_channels,
        windows=args.voice_windows,
    )


def load_baseline_config(path: Path | str = BASELINE_CONFIG) -> dict[str, Any]:
    """Load the vendored YAML without resolving its ``<placeholder>`` values.

    PyYAML is a training dependency; when it is absent (the base API test
    environment) the checked fallback mapping above is used instead.
    """

    source = Path(path)
    if not source.is_file():
        raise VoiceConfigError(f"vendored 3D-Speaker config is missing: {source}")
    try:
        import yaml
    except ImportError:
        return copy.deepcopy(_FALLBACK_BASELINE)
    try:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise VoiceConfigError(f"cannot read {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise VoiceConfigError(f"{source} is not a mapping")
    return payload


def build_vendor_config(
    config: VoiceTrainConfig,
    *,
    data_csv: Path,
    exp_dir: Path,
    num_classes: int,
) -> dict[str, Any]:
    """Return the generated 3D-Speaker config mapping for one run."""

    if num_classes <= 0:
        raise VoiceConfigError("num_classes must be positive")
    if config.epochs <= 0:
        raise VoiceConfigError("epochs must be positive")
    if config.batch_size <= 0:
        raise VoiceConfigError("batch_size must be positive")
    if config.lr <= 0.0:
        raise VoiceConfigError("lr must be positive")
    if config.windows <= 0:
        raise VoiceConfigError("windows must be positive")

    payload = load_baseline_config()
    speed_perturb = bool(config.speed_perturb)
    payload.update(
        {
            "data": str(data_csv),
            "exp_dir": str(exp_dir),
            "num_epoch": int(config.epochs),
            "batch_size": int(config.batch_size),
            "lr": float(config.lr),
            "num_classes": int(num_classes),
            "fbank_dim": int(config.fbank_dim),
            "embedding_size": int(config.embedding_size),
            "m_channels": int(config.m_channels),
            "wav_len": float(config.wav_len_s),
            "sample_rate": 16_000,
            "aug_prob": float(config.aug_prob),
            "num_workers": int(config.num_workers),
            # Dossier ships no MUSAN/RIR corpora and never downloads them.
            "noise": None,
            "reverb": None,
            # One process in the train image; the vendor trainer recomputes
            # num_classes from the label encoder when speed perturbation is on.
            "speed_pertub": speed_perturb,
        }
    )
    # WavReader only applies speed perturbation when BOTH speed_pertub and lm
    # are true, while train.py triples num_classes on speed_pertub alone. Keep
    # the two switches equal so the classifier and the data agree.
    wav_reader = payload.get("wav_reader")
    if isinstance(wav_reader, dict):
        reader_args = wav_reader.setdefault("args", {})
        if isinstance(reader_args, dict):
            reader_args["lm"] = speed_perturb
    if config.spec_augment:
        feature_extractor = payload.get("feature_extractor")
        if isinstance(feature_extractor, dict):
            feature_extractor["obj"] = "dossier_training.voice.augment.SpecAugmentFBank"
    # Only the embedder is needed for export; dropping the classifier and epoch
    # counter also lets a raw pretrained embedding_model.ckpt initialise the run
    # without a full vendor checkpoint directory.
    checkpointer = payload.get("checkpointer")
    if isinstance(checkpointer, dict):
        args = checkpointer.setdefault("args", {})
        if isinstance(args, dict):
            args["recoverables"] = {"embedding_model": "<embedding_model>"}
    return payload


def write_vendor_config(payload: dict[str, Any], path: Path) -> Path:
    """Write the generated config deterministically (sorted keys).

    JSON is valid YAML, so the base environment can still produce a config the
    vendor's ``yaml.load`` reads; the train image uses PyYAML's block style.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yaml
    except ImportError:
        body = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    else:
        body = yaml.safe_dump(payload, sort_keys=True, allow_unicode=True)
    path.write_text(body, encoding="utf-8", newline="\n")
    return path


__all__ = [
    "BASELINE_CONFIG",
    "DEFAULT_DATASETS_DIR",
    "DEFAULT_FILENAME",
    "DEFAULT_MODELS_DIR",
    "DEFAULT_RUNS_DIR",
    "DEFAULT_WINDOWS",
    "EXPORT_SCRIPT",
    "TRAIN_SCRIPT",
    "VENDOR_DIR",
    "VoiceConfigError",
    "VoiceExportConfig",
    "VoiceTrainConfig",
    "add_export_voice_arguments",
    "add_train_voice_arguments",
    "build_vendor_config",
    "export_config_from_args",
    "load_baseline_config",
    "train_config_from_args",
    "write_vendor_config",
]
