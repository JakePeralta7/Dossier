"""Dossier training entrypoint.

This package lives in its own environment and is never imported by ``app/``.
The commands are the M5a evaluation harness, the M6 ASD fine-tune/export, and
the M7 voice recipe (not implemented yet):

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

``--help`` works without torch or OpenCV because the recipes import them inside
the command handlers.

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
        choices=["eval", "train-asd", "export-asd"],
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
    return parser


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
        from .asd.export import ExportError, export_checkpoint, register_artifact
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

    print(f"torchscript: {result.torchscript}")
    if result.onnx is not None:
        print(f"onnx:        {result.onnx}")
    print(f"dynamic time axis: {str(result.dynamic_time_axis).lower()}")
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(json.dumps(result.metrics, indent=2, sort_keys=True))

    if args.register:
        try:
            model_id = register_artifact(
                result.torchscript,
                name=args.name or "light-asd-dossier",
                version=args.version or "v1",
                metrics=result.metrics,
                database_url=args.database_url,
            )
        except Exception as exc:  # noqa: BLE001 - psycopg errors are operator-facing
            print(f"export-asd: could not register the model row: {exc}", file=sys.stderr)
            return 1
        print(f"model row:   {model_id}")
    return 0


def _environment_report(args: argparse.Namespace) -> int:
    print("Dossier training environment")
    print(f"python: {platform.python_version()} ({sys.executable})")
    print(f"torch:  {_torch_report()}")
    print(f"task:   {args.task}")
    if args.dry_run:
        print("dry run: no training started")
        return 0

    print("training recipes: train-asd/export-asd (M6); voice is M7")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "eval":
        return _run_eval(args)
    if args.command == "train-asd":
        return _run_train_asd(args)
    if args.command == "export-asd":
        return _run_export_asd(args)
    return _environment_report(args)


if __name__ == "__main__":
    sys.exit(main())
