"""Dossier training entrypoint.

This package lives in its own environment and is never imported by ``app/``.
The commands are the M5a evaluation harness, the M6 ASD fine-tune/export, and
the M7 voice fine-tune/export/calibration:

Evaluation usage::

    python -m dossier_training.run eval \
        --reference turns.rttm \
        [--hypothesis hypothesis.rttm] \
        [--mapping clusters.json] \
        [--asd asd.json] \
        [--out report.json] \
        [--frame-s 0.01] [--collar-s 0.25] [--keep-overlap] [--print]

``--hypothesis`` defaults to the reference, which is the reference-against-
itself smoke test. ``--out`` writes the deterministic JSON report; ``--print``
also writes it to stdout (stdout is used when neither flag is given). Exit
status is 0 for a report and 2 for malformed input.

ASD fine-tune and export (M6)::

    python -m dossier_training.run train-asd --datasets /data/datasets ...
    python -m dossier_training.run export-asd --checkpoint runs/asd/<run>/best.pt ...

Voice fine-tune, export and calibration (M7)::

    python -m dossier_training.run train-voice --voice-datasets /data/datasets ...
    python -m dossier_training.run export-voice --export-voice-checkpoint runs/voice/<run>/best.ckpt
    python -m dossier_training.run calibrate --clusters clusters.json --calibrate-out exports/show

SpeechBrain ECAPA-TDNN export (Apache-2.0 upstream artifact)::

    python -m dossier_training.run export-ecapa --ecapa-fetch --ecapa-models-dir /data/models

``--help`` works without torch or OpenCV because the recipes import them inside
the command handlers; ``calibrate`` is pure numpy.

The legacy ``--task``/``--dry-run`` environment report is unchanged:

    python -m dossier_training.run --dry-run
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from .asd.config import (
    add_export_arguments,
    add_train_arguments,
    train_config_from_args,
)
from .asd.dataset import AsdDataError
from .eval import (
    EvalInputError,
    build_report,
    dumps_report,
    load_asd,
    load_mapping,
    load_rttm,
)
from .voice.config import (
    add_export_voice_arguments,
    add_train_voice_arguments,
    export_config_from_args,
)
from .voice.config import (
    train_config_from_args as voice_config_from_args,
)
from .voice.ecapa import add_export_ecapa_arguments, ecapa_config_from_args


def _torch_report() -> str:
    try:
        import torch
    except ImportError:  # local interpreter without the training extras
        return "torch not installed"
    cuda = "cuda available" if torch.cuda.is_available() else "cuda unavailable"
    return f"torch {torch.__version__} ({cuda})"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dossier_training.run",
        description="Dossier training and evaluation entrypoint.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=[
            "eval",
            "train-asd",
            "export-asd",
            "train-voice",
            "export-voice",
            "export-ecapa",
            "calibrate",
        ],
        help="optional command; omit it for the environment report",
    )
    parser.add_argument(
        "--task",
        choices=["asd", "voice", "eval"],
        default="eval",
        help="legacy environment-report task (M0 surface)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report the environment and exit (legacy)",
    )
    eval_group = parser.add_argument_group("eval")
    eval_group.add_argument("--reference", metavar="PATH", help="reference turns RTTM")
    eval_group.add_argument(
        "--hypothesis",
        metavar="PATH",
        help="hypothesis turns RTTM (default: the reference itself)",
    )
    eval_group.add_argument(
        "--mapping",
        metavar="PATH",
        help='JSON object mapping hypothesis clusters to person ids or null',
    )
    eval_group.add_argument(
        "--asd", metavar="PATH", help="JSON ASD frames with t/ref/score"
    )
    eval_group.add_argument(
        "--out", metavar="PATH", help="write the deterministic JSON report here"
    )
    eval_group.add_argument(
        "--print",
        dest="print_report",
        action="store_true",
        help="write the JSON report to stdout",
    )
    eval_group.add_argument(
        "--frame-s",
        type=float,
        default=0.01,
        metavar="SECONDS",
        help="frame length in seconds (default: 0.01)",
    )
    eval_group.add_argument(
        "--collar-s",
        type=float,
        default=0.25,
        metavar="SECONDS",
        help="reference collar in seconds (default: 0.25)",
    )
    eval_group.add_argument(
        "--keep-overlap",
        dest="ignore_overlap",
        action="store_false",
        help="score reference-overlap frames instead of ignoring them",
    )
    add_train_arguments(parser)
    add_export_arguments(parser)
    add_train_voice_arguments(parser)
    add_export_voice_arguments(parser)
    add_export_ecapa_arguments(parser)
    _add_calibrate_arguments(parser)
    return parser


def _add_calibrate_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("calibrate")
    group.add_argument(
        "--clusters",
        metavar="PATH",
        help="JSON list of {episode_id, cluster, person_id, vector} records",
    )
    group.add_argument(
        "--report-clusters",
        metavar="PATH",
        help=(
            "JSON list for the held-out report split; without it the scores are "
            "out-of-fold on --clusters"
        ),
    )
    group.add_argument(
        "--calibrate-out",
        dest="calibrate_out",
        metavar="DIR",
        help="write thresholds.toml and calibration.json into this directory",
    )
    group.add_argument(
        "--precision-floor",
        type=float,
        default=0.8,
        help="minimum precision for threshold selection (default: 0.8)",
    )
    group.add_argument("--min-score", type=float, default=0.8)
    group.add_argument("--min-face-width", type=float, default=0.03)
    group.add_argument("--max-cy", type=float, default=0.68)
    group.add_argument("--min-track-support", type=float, default=0.25)
    group.add_argument("--asd-floor", type=float, default=0.5)
    group.add_argument("--asd-ratio", type=float, default=1.4)
    group.add_argument("--asd-hold-s", type=float, default=0.4)
    group.add_argument("--asd-min-run-s", type=float, default=0.3)


def _run_eval(args: argparse.Namespace) -> int:
    if not args.reference:
        print("eval: --reference is required", file=sys.stderr)
        return 2
    try:
        reference = load_rttm(args.reference)
        hypothesis = (
            load_rttm(args.hypothesis) if args.hypothesis else reference
        )
        mapping = load_mapping(args.mapping) if args.mapping else None
        asd_frames = load_asd(args.asd) if args.asd else None
        report = build_report(
            reference,
            hypothesis,
            mapping,
            asd_frames,
            frame_s=args.frame_s,
            collar_s=args.collar_s,
            ignore_overlap=args.ignore_overlap,
        )
        payload = dumps_report(report)
    except EvalInputError as exc:
        print(f"eval: {exc}", file=sys.stderr)
        return 2

    if args.out:
        try:
            Path(args.out).write_text(payload, encoding="utf-8")
        except OSError as exc:
            print(f"eval: cannot write {args.out}: {exc}", file=sys.stderr)
            return 1
    if args.print_report or not args.out:
        sys.stdout.write(payload)
    return 0


def _run_train_asd(args: argparse.Namespace) -> int:
    try:
        from .asd.train import AsdTrainError, run_training
    except ImportError as exc:
        print(
            "train-asd: the trainer needs torch and OpenCV; run it in the train "
            f"image or install them ({exc})",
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


def _run_export_asd(args: argparse.Namespace) -> int:
    if not args.checkpoint:
        print("export-asd: --checkpoint is required", file=sys.stderr)
        return 2
    try:
        from .asd.export import ONNX_OPSET, ExportError, export_checkpoint, register_artifact
    except ImportError as exc:
        print(f"export-asd: the exporter needs torch ({exc})", file=sys.stderr)
        return 1
    try:
        result = export_checkpoint(
            args.checkpoint,
            args.models_dir,
            filename=args.filename,
            onnx=not args.no_onnx,
        )
    except ImportError as exc:
        print(
            "export-asd: torch is not installed; run this in the train image "
            f"({exc})",
            file=sys.stderr,
        )
        return 1
    except (ExportError, OSError) as exc:
        print(f"export-asd: {exc}", file=sys.stderr)
        return 1

    print(f"artifact:    {result.artifact}")
    print(f"torchscript: {result.torchscript} (legacy fallback)")
    if result.onnx is not None:
        print(f"onnx:        {result.onnx} (primary)")
    print(f"dynamic time axis: {str(result.dynamic_time_axis).lower()}")
    if result.parity_max_abs_diff is not None:
        print(f"onnx parity: max abs diff {result.parity_max_abs_diff:.3g}")
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(json.dumps(result.metrics, indent=2, sort_keys=True))

    if args.register:
        try:
            model_id = register_artifact(
                result.artifact,
                name=args.name or "light-asd-dossier",
                version=args.version or "v1",
                metrics=result.metrics,
                config=result.config or {},
                opset=ONNX_OPSET if result.onnx is not None else None,
                database_url=args.database_url,
            )
        except Exception as exc:  # noqa: BLE001 - psycopg errors are operator-facing
            print(f"export-asd: could not register the model row: {exc}", file=sys.stderr)
            return 1
        print(f"model row:   {model_id}")
    return 0


def _run_train_voice(args: argparse.Namespace) -> int:
    try:
        from .voice.config import VoiceConfigError
        from .voice.dataset import VoiceDataError
        from .voice.train import VoiceTrainError, run_training
    except ImportError as exc:
        print(f"train-voice: {exc}", file=sys.stderr)
        return 1
    try:
        result = run_training(voice_config_from_args(args))
    except (VoiceConfigError, VoiceDataError, VoiceTrainError, OSError) as exc:
        print(f"train-voice: {exc}", file=sys.stderr)
        return 1
    print(f"run:        {result.run_dir}")
    print(f"checkpoint: {result.checkpoint}")
    print(f"config:     {result.config_path}")
    print(f"log:        {result.log_path}")
    print(f"clusters:   {len(result.samples)}")
    print(json.dumps(result.metrics, indent=2, sort_keys=True))
    return 0


def _run_export_voice(args: argparse.Namespace) -> int:
    try:
        from .voice.config import VoiceConfigError
        from .voice.export import ExportError, export_checkpoint, register_artifact
        from .voice.train import VoiceTrainError
    except ImportError as exc:
        print(f"export-voice: {exc}", file=sys.stderr)
        return 1
    try:
        config = export_config_from_args(args)
    except VoiceConfigError as exc:
        print(f"export-voice: {exc}", file=sys.stderr)
        return 2
    try:
        result = export_checkpoint(config)
    except (ExportError, VoiceTrainError, OSError) as exc:
        print(f"export-voice: {exc}", file=sys.stderr)
        return 1

    print(f"onnx:       {result.onnx}")
    print(f"metadata:   {json.dumps(result.metadata, sort_keys=True)}")
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if args.voice_register:
        try:
            model_id = register_artifact(
                result.onnx,
                name=args.voice_name or "eres2net-dossier",
                version=args.voice_version or "v1",
                metrics=result.metrics,
                database_url=args.voice_database_url,
            )
        except Exception as exc:  # noqa: BLE001 - psycopg errors are operator-facing
            print(f"export-voice: could not register the model row: {exc}", file=sys.stderr)
            return 1
        print(f"model row:  {model_id}")
    return 0


def _run_export_ecapa(args: argparse.Namespace) -> int:
    try:
        from .voice.ecapa import EcapaExportError, export_ecapa, register_artifact
    except ImportError as exc:
        print(f"export-ecapa: {exc}", file=sys.stderr)
        return 1
    try:
        config = ecapa_config_from_args(args)
    except EcapaExportError as exc:
        print(f"export-ecapa: {exc}", file=sys.stderr)
        return 2
    try:
        result = export_ecapa(config)
    except (EcapaExportError, OSError) as exc:
        print(f"export-ecapa: {exc}", file=sys.stderr)
        return 1

    print(f"onnx:       {result.onnx}")
    print(f"metadata:   {json.dumps(result.metadata, sort_keys=True)}")
    if result.parity_max_abs_diff is not None:
        print(f"onnx parity: max abs diff {result.parity_max_abs_diff:.3g}")
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if args.ecapa_register:
        try:
            model_id = register_artifact(
                result.onnx,
                name=args.ecapa_name or "ecapa-tdnn-speechbrain",
                version=args.ecapa_version or "v1",
                metrics={"parity_max_abs_diff": result.parity_max_abs_diff},
                database_url=args.ecapa_database_url,
            )
        except Exception as exc:  # noqa: BLE001 - psycopg errors are operator-facing
            print(f"export-ecapa: could not register the model row: {exc}", file=sys.stderr)
            return 1
        print(f"model row:  {model_id}")
    return 0


def _run_calibrate(args: argparse.Namespace) -> int:
    from .voice.calibrate import (
        AsdConfig,
        CalibrationError,
        FramingConfig,
        calibrate,
        load_samples,
        render_calibration_json,
        write_outputs,
    )

    if not args.clusters:
        print("calibrate: --clusters is required", file=sys.stderr)
        return 2
    try:
        samples = load_samples(args.clusters)
        if args.report_clusters:
            result = calibrate(
                samples,
                report_samples=load_samples(args.report_clusters),
                selection_split="selection",
                report_split="report",
                precision_floor=args.precision_floor,
            )
        else:
            result = calibrate(samples, precision_floor=args.precision_floor)
    except CalibrationError as exc:
        print(f"calibrate: {exc}", file=sys.stderr)
        return 2

    framing = FramingConfig(
        min_score=args.min_score,
        min_face_width=args.min_face_width,
        max_cy=args.max_cy,
        min_track_support=args.min_track_support,
    )
    asd = AsdConfig(
        floor=args.asd_floor,
        ratio=args.asd_ratio,
        hold_s=args.asd_hold_s,
        min_run_s=args.asd_min_run_s,
    )
    if args.calibrate_out:
        try:
            thresholds, calibration = write_outputs(
                args.calibrate_out, result, framing=framing, asd=asd
            )
        except OSError as exc:
            print(f"calibrate: cannot write {args.calibrate_out}: {exc}", file=sys.stderr)
            return 1
        print(f"thresholds: {thresholds}")
        print(f"calibration: {calibration}")
    sys.stdout.write(render_calibration_json(result))
    return 0


def _environment_report(args: argparse.Namespace) -> int:
    print("Dossier training environment")
    print(f"python: {platform.python_version()} ({sys.executable})")
    print(f"torch:  {_torch_report()}")
    print(f"task:   {args.task}")
    if args.dry_run:
        print("dry run: no training started")
        return 0

    print("training recipes: eval, train-asd/export-asd (M6), "
          "train-voice/export-voice/calibrate (M7)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "eval":
        return _run_eval(args)
    if args.command == "train-asd":
        return _run_train_asd(args)
    if args.command == "export-asd":
        return _run_export_asd(args)
    if args.command == "train-voice":
        return _run_train_voice(args)
    if args.command == "export-voice":
        return _run_export_voice(args)
    if args.command == "export-ecapa":
        return _run_export_ecapa(args)
    if args.command == "calibrate":
        return _run_calibrate(args)
    return _environment_report(args)


if __name__ == "__main__":
    sys.exit(main())
