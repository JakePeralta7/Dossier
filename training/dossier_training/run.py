"""Dossier training entrypoint.

This package lives in its own environment and is never imported by ``app/``.
The ``eval`` command below is the M5a evaluation harness; the Light-ASD and
3D-Speaker recipes land in M6 and M7.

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

The legacy ``--task``/``--dry-run`` environment report is unchanged:

    python -m dossier_training.run --dry-run
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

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
        choices=["eval"],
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


def _environment_report(args: argparse.Namespace) -> int:
    print("Dossier training environment")
    print(f"python: {platform.python_version()} ({sys.executable})")
    print(f"torch:  {_torch_report()}")
    print(f"task:   {args.task}")
    if args.dry_run:
        print("dry run: no training started")
        return 0

    # TODO(M6/M7): dispatch to dossier_training.asd/voice recipes.
    print("training recipes are not wired yet (M6/M7)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "eval":
        return _run_eval(args)
    return _environment_report(args)


if __name__ == "__main__":
    sys.exit(main())
