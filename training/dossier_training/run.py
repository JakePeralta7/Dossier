"""Dossier training entrypoint.

This package lives in its own environment and is never imported by ``app/``.
M0 provides the image and command surface; the Light-ASD and 3D-Speaker recipes
land in M6 and M7.
"""

from __future__ import annotations

import argparse
import platform
import sys


def _torch_report() -> str:
    try:
        import torch
    except ImportError:  # local interpreter without the training extras
        return "torch not installed"
    cuda = "cuda available" if torch.cuda.is_available() else "cuda unavailable"
    return f"torch {torch.__version__} ({cuda})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dossier_training.run")
    parser.add_argument("--task", choices=["asd", "voice", "eval"], default="eval")
    parser.add_argument("--dry-run", action="store_true", help="report the environment and exit")
    args = parser.parse_args(argv)

    print("Dossier training environment")
    print(f"python: {platform.python_version()} ({sys.executable})")
    print(f"torch:  {_torch_report()}")
    print(f"task:   {args.task}")
    if args.dry_run:
        print("dry run: no training started")
        return 0

    # TODO(M6/M7): dispatch to dossier_training.asd/voice/eval recipes.
    print("training recipes are not wired yet (M6/M7)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
