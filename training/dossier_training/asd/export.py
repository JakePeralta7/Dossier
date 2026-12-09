"""Export a fine-tuned Light-ASD checkpoint for the Dossier app.

The artifact contract is the app's ``LightAsdScorer`` call:

    module(audio [B,T,13], video [B,T,1,112,112]) -> scores [B,T]

``LightAsdScorer`` clips the output to ``[0,1]`` and treats a value outside that
range as a logit, but the export already applies ``sigmoid`` so both paths agree.

ONNX is the primary artifact, exported with dynamic batch/time axes. After
writing it the exporter runs an eager-vs-ONNX parity check on a fixed,
deterministic input: the sigmoid scores must agree within
``PARITY_TOLERANCE`` (max absolute difference) and their 0.5 decisions must be
identical. TorchScript is kept as a legacy fallback (scripted when possible,
traced otherwise) for environments without ``onnx``/``onnxruntime``.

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

from ..lineage import artifact_lineage, register_model_row

DEFAULT_MODELS_DIR = Path("/data/models")
DEFAULT_FILENAME = "asd.pt"
EXAMPLE_FRAMES = 16
#: Max absolute difference between eager and ONNX sigmoid scores on the fixed
#: parity input; the 0.5 decisions must also match exactly.
PARITY_TOLERANCE = 1e-4
ONNX_OPSET = 17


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
    config: dict[str, Any] | None = None
    parity_max_abs_diff: float | None = None

    @property
    def artifact(self) -> Path:
        """The preferred artifact: ONNX when it was exported, else TorchScript."""

        return self.onnx if self.onnx is not None else self.torchscript

    @property
    def torchscript_legacy(self) -> bool:
        return self.onnx is not None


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

    model, metrics, config = load_checkpoint(source, device="cpu")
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
    parity: float | None = None
    if onnx:
        onnx_path, parity = _export_onnx(
            module, example_audio, example_video, target_dir, warnings
        )

    return ExportResult(
        checkpoint=source,
        torchscript=torchscript,
        onnx=onnx_path,
        dynamic_time_axis=dynamic,
        metrics=dict(metrics),
        warnings=tuple(warnings),
        config=dict(config),
        parity_max_abs_diff=parity,
    )


def _export_onnx(
    module: Any,
    audio: Any,
    video: Any,
    target_dir: Path,
    warnings: list[str],
) -> tuple[Path | None, float | None]:
    try:
        import onnx  # noqa: F401 - torch.onnx.export imports its checker
    except ImportError:
        warnings.append("onnx is not installed; skipped the ONNX export")
        return None, None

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
            opset_version=ONNX_OPSET,
        )
    except Exception as exc:  # noqa: BLE001 - ONNX export is optional
        warnings.append(f"ONNX export failed ({type(exc).__name__}: {exc})")
        return None, None
    return target, _verify_onnx_parity(module, target, warnings)


def _verify_onnx_parity(module: Any, target: Path, warnings: list[str]) -> float | None:
    """Eager vs ONNX scores on a fixed input, within :data:`PARITY_TOLERANCE`."""

    import numpy as np
    import torch

    torch.manual_seed(0)
    audio = torch.randn(1, EXAMPLE_FRAMES * 4, 13)
    video = torch.randn(1, EXAMPLE_FRAMES, 1, 112, 112)
    with torch.no_grad():
        expected = module(audio, video).cpu().numpy()
    actual = _onnx_scores(target, audio, video, warnings)
    if actual is None:
        return None
    if expected.shape != actual.shape:
        raise ExportError(
            f"ONNX parity failed: eager {expected.shape} vs ONNX {actual.shape}"
        )
    difference = float(np.abs(expected - actual).max())
    if difference > PARITY_TOLERANCE:
        raise ExportError(
            f"ONNX parity failed: max abs difference {difference:.3g} exceeds "
            f"the {PARITY_TOLERANCE:g} tolerance"
        )
    if not np.array_equal(expected >= 0.5, actual >= 0.5):
        raise ExportError("ONNX parity failed: the 0.5 decisions disagree")
    return difference


def _onnx_scores(target: Path, audio: Any, video: Any, warnings: list[str]) -> Any:
    try:
        import onnxruntime
    except ImportError:
        try:
            from onnx.reference import ReferenceEvaluator
        except ImportError:
            warnings.append(
                "neither onnxruntime nor onnx.reference is installed; skipped "
                "the ONNX parity check"
            )
            return None
        evaluator = ReferenceEvaluator(str(target))
        outputs = evaluator.run(
            None, {"audio": audio.numpy(), "video": video.numpy()}
        )
        return outputs[0]
    session = onnxruntime.InferenceSession(
        str(target), providers=["CPUExecutionProvider"]
    )
    names = [item.name for item in session.get_inputs()]
    feeds = {names[0]: audio.numpy(), names[1]: video.numpy()}
    return session.run(None, feeds)[0]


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
    config: dict[str, Any] | None = None,
    seed: int | None = None,
    dataset_manifest: tuple[Path | str, ...] = (),
    opset: int | None = None,
) -> UUID:
    """Insert the ``model`` row once and never overwrite its stored metrics.

    The row carries the lineage keys documented in
    :mod:`dossier_training.lineage`. Registering the same
    ``(kind, name, version)`` with different artifact bytes raises
    :class:`~dossier_training.lineage.RegistrationConflict`; identical bytes
    return the existing row untouched.
    """

    lineage = artifact_lineage(
        Path(path),
        config=config,
        seed=seed,
        dataset_manifest=dataset_manifest,
        opset=opset,
    )
    return register_model_row(
        path,
        kind="asd",
        name=name,
        version=version,
        metrics=metrics,
        lineage=lineage,
        database_url=database_url,
        default_database_url=(
            "postgresql+psycopg://dossier:dossier@localhost:5432/dossier"
        ),
    )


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
        name = args.name or "light-asd-dossier"
        version = args.version or "v1"
        try:
            model_id = register_artifact(
                result.artifact,
                name=name,
                version=version,
                metrics=result.metrics,
                config=result.config or {},
                opset=ONNX_OPSET if result.onnx is not None else None,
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
    "ONNX_OPSET",
    "PARITY_TOLERANCE",
    "build_parser",
    "database_dsn",
    "export_checkpoint",
    "main",
    "register_artifact",
]
