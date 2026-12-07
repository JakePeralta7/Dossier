"""Export a fine-tuned Light-ASD checkpoint for the Dossier app.

The artifact contract is the app's ``LightAsdScorer._run_torch`` call:

    module(audio [B,T,13], video [B,T,1,112,112]) -> scores [B,T]

``LightAsdScorer`` clips the output to ``[0,1]`` and treats a value outside that
range as a logit, but the export already applies ``sigmoid`` so both paths agree.

TorchScript is the primary artifact. The wrapper is *scripted* first so the time
axis stays dynamic; if scripting fails the exporter falls back to tracing with a
fixed example length and records that in :class:`ExportResult`. ONNX is written
too when the optional ``onnx`` package is installed, with dynamic time axes.

The module is torch-free at import time: torch/onnx are imported inside the
functions so ``python -m dossier_training.run --help`` works in the base env.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

DEFAULT_MODELS_DIR = Path("/data/models")
DEFAULT_FILENAME = "asd.pt"
EXAMPLE_FRAMES = 16


class ExportError(RuntimeError):
    """The checkpoint cannot be exported."""


@dataclass(frozen=True, slots=True)
class ExportResult:
    checkpoint: Path
    torchscript: Path
    onnx: Path | None
    dynamic_time_axis: bool
    metrics: dict[str, Any]
    warnings: tuple[str, ...] = ()

    @property
    def artifact(self) -> Path:
        return self.torchscript


def export_checkpoint(
    checkpoint: Path | str,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    *,
    filename: str = DEFAULT_FILENAME,
    onnx: bool = True,
) -> ExportResult:
    """Export ``checkpoint`` to TorchScript (and ONNX when available)."""

    import torch

    from .model import AsdExportModule, load_checkpoint

    source = Path(checkpoint)
    if not source.is_file():
        raise ExportError(f"checkpoint is missing: {source}")
    target_dir = Path(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if not filename.endswith((".pt", ".pth", ".torchscript")):
        raise ExportError("the TorchScript filename must end in .pt/.pth/.torchscript")

    model, metrics, _config = load_checkpoint(source, device="cpu")
    module = AsdExportModule(model).eval()
    example_audio = torch.zeros(1, EXAMPLE_FRAMES * 4, 13)
    example_video = torch.zeros(1, EXAMPLE_FRAMES, 1, 112, 112)

    warnings: list[str] = []
    dynamic = True
    scripted = None
    try:
        scripted = torch.jit.script(module)
        with torch.no_grad():
            scripted(example_audio, example_video)
            # A second, longer length proves the traced/scripted time axis is
            # dynamic; a traced module cannot pass this check.
            scripted(
                torch.zeros(1, EXAMPLE_FRAMES * 8, 13),
                torch.zeros(1, EXAMPLE_FRAMES * 2, 1, 112, 112),
            )
    except Exception as exc:  # noqa: BLE001 - any scripting failure means trace
        warnings.append(f"TorchScript scripting failed ({type(exc).__name__}: {exc}); traced")
        dynamic = False
        scripted = torch.jit.trace(
            module, (example_audio, example_video), check_trace=False
        )

    torchscript = target_dir / filename
    scripted.save(str(torchscript))
    _verify_load(torchscript)

    onnx_path: Path | None = None
    if onnx:
        onnx_path = _export_onnx(module, example_audio, example_video, target_dir, warnings)

    return ExportResult(
        checkpoint=source,
        torchscript=torchscript,
        onnx=onnx_path,
        dynamic_time_axis=dynamic,
        metrics=dict(metrics),
        warnings=tuple(warnings),
    )


def _export_onnx(
    module: Any,
    audio: Any,
    video: Any,
    target_dir: Path,
    warnings: list[str],
) -> Path | None:
    try:
        import onnx  # noqa: F401 - torch.onnx.export imports its checker
    except ImportError:
        warnings.append("onnx is not installed; skipped the ONNX export")
        return None

    import torch

    target = target_dir / "asd.onnx"
    try:
        torch.onnx.export(
            module,
            (audio, video),
            str(target),
            input_names=["audio", "video"],
            output_names=["scores"],
            dynamic_axes={
                "audio": {0: "batch", 1: "audio_time"},
                "video": {0: "batch", 1: "time"},
                "scores": {0: "batch", 1: "time"},
            },
            opset_version=17,
        )
    except Exception as exc:  # noqa: BLE001 - ONNX export is optional
        warnings.append(f"ONNX export failed ({type(exc).__name__}: {exc})")
        return None
    return target


def _verify_load(path: Path) -> None:
    import torch

    module = torch.jit.load(str(path), map_location="cpu")
    module.eval()
    with torch.no_grad():
        output = module(
            torch.zeros(1, 4 * EXAMPLE_FRAMES, 13),
            torch.zeros(1, EXAMPLE_FRAMES, 1, 112, 112),
        )
    if tuple(output.shape) != (1, EXAMPLE_FRAMES):
        raise ExportError(
            f"exported artifact returned {tuple(output.shape)}, "
            f"expected (1, {EXAMPLE_FRAMES})"
        )


def database_dsn(url: str | None = None) -> str:
    """Strip the SQLAlchemy driver suffix for a psycopg connection."""

    value = url or os.environ.get(
        "DOSSIER_DATABASE_URL", "postgresql+psycopg://dossier:dossier@localhost:5432/dossier"
    )
    for prefix in ("postgresql+psycopg://", "postgresql+asyncpg://"):
        if value.startswith(prefix):
            return "postgresql://" + value[len(prefix) :]
    return value


def register_artifact(
    path: Path | str,
    *,
    name: str,
    version: str,
    metrics: dict[str, Any] | None = None,
    database_url: str | None = None,
) -> UUID:
    """Insert or update the ``model`` row for an exported ASD artifact."""

    import psycopg
    from psycopg.types.json import Jsonb

    artifact = Path(path).resolve()
    if not artifact.is_file():
        raise ExportError(f"cannot register a missing artifact: {artifact}")
    if not name or not version:
        raise ExportError("a model row needs a non-empty name and version")
    payload = dict(metrics or {})
    payload.setdefault("artifact", artifact.name)
    with psycopg.connect(database_dsn(database_url)) as conn, conn.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO model (kind, name, version, path, metrics)
            VALUES ('asd', %s, %s, %s, %s)
            ON CONFLICT (kind, name, version)
            DO UPDATE SET path = EXCLUDED.path, metrics = EXCLUDED.metrics
            RETURNING id
            """,
            (name, version, str(artifact), Jsonb(payload)),
        )
        row = cursor.fetchone()
    if row is None:  # pragma: no cover - RETURNING always yields a row
        raise ExportError("the model row was not written")
    return UUID(str(row[0]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dossier_training.run export-asd",
        description="Export a fine-tuned Light-ASD checkpoint for app.detect.asd.",
    )
    parser.add_argument("--checkpoint", required=True, help="runs/asd/<run>/best.pt")
    parser.add_argument(
        "--models-dir",
        default=os.environ.get("DOSSIER_MODELS_DIR", str(DEFAULT_MODELS_DIR)),
        help="destination directory (default: /data/models or DOSSIER_MODELS_DIR)",
    )
    parser.add_argument("--filename", default=DEFAULT_FILENAME, help="TorchScript name")
    parser.add_argument("--name", help="model row name (default: checkpoint config)")
    parser.add_argument("--version", help="model row version (default: checkpoint config)")
    parser.add_argument(
        "--no-onnx", action="store_true", help="skip the optional ONNX export"
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="insert/update the model row through psycopg",
    )
    parser.add_argument(
        "--database-url",
        help="psycopg URL for --register (default: DOSSIER_DATABASE_URL)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import torch  # noqa: F401 - the clear missing-dependency message
    except ImportError:
        print(
            "export-asd: torch is not installed; run this in the train image "
            "(docker compose --profile train up train) or install torch",
            file=sys.stderr,
        )
        return 1

    try:
        result = export_checkpoint(
            args.checkpoint,
            args.models_dir,
            filename=args.filename,
            onnx=not args.no_onnx,
        )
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
        name = args.name or "light-asd-dossier"
        version = args.version or "v1"
        try:
            model_id = register_artifact(
                result.torchscript,
                name=name,
                version=version,
                metrics=result.metrics,
                database_url=args.database_url,
            )
        except Exception as exc:  # noqa: BLE001 - surface psycopg errors cleanly
            print(f"export-asd: could not register the model row: {exc}", file=sys.stderr)
            return 1
        print(f"model row:   {model_id}")
    return 0


__all__ = [
    "DEFAULT_FILENAME",
    "DEFAULT_MODELS_DIR",
    "ExportError",
    "ExportResult",
    "build_parser",
    "database_dsn",
    "export_checkpoint",
    "main",
    "register_artifact",
]
