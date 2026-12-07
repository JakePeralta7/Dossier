"""Export a fine-tuned ERes2Net checkpoint to the app's ``voice.onnx``.

The graph contract is the app's ``Eres2NetOnnxEmbedder``: input ``feature`` of
shape ``(batch, input_frames, 80)`` and output ``embedding`` of shape
``(batch, 192)``, already L2-normalised inside the graph. The input frame axis
is fixed (default 300 frames, 3.0 s) so the exported shape is reproducible; the
backend pads or truncates features to the metadata's ``input_frames``.

ONNX metadata records what the app needs: ``model_type=eres2net``,
``sample_rate=16000``, ``normalize=true``, ``output_dim=192``, ``fbank_dim=80``,
``mean_norm=true`` and ``input_frames``. The exporter verifies the file with
onnxruntime when it is installed. Torch/onnx are imported inside the functions,
so ``export-voice --help`` works in the base environment.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from .config import DEFAULT_FILENAME, DEFAULT_MODELS_DIR, DEFAULT_WINDOWS, VoiceExportConfig
from .train import load_embedding_model


class ExportError(RuntimeError):
    """The checkpoint cannot be exported."""


@dataclass(frozen=True, slots=True)
class VoiceExportResult:
    checkpoint: Path
    onnx: Path
    metadata: dict[str, str]
    metrics: dict[str, Any]
    warnings: tuple[str, ...] = ()


def export_checkpoint(config: VoiceExportConfig) -> VoiceExportResult:
    """Export ``config.checkpoint`` to a fixed-shape, normalised ONNX graph."""

    try:
        import torch
    except ImportError as exc:
        raise ExportError(
            "export-voice needs torch and torchaudio; run it in the train image "
            "or install them"
        ) from exc

    source = Path(config.checkpoint)
    if not source.is_file():
        raise ExportError(f"checkpoint is missing: {source}")
    if not config.filename.endswith(".onnx"):
        raise ExportError("the voice filename must end in .onnx")
    if config.windows <= 0:
        raise ExportError("windows must be positive")
    target_dir = Path(config.models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    model = load_embedding_model(
        source,
        fbank_dim=config.fbank_dim,
        embedding_size=config.embedding_size,
        m_channels=config.m_channels,
    )
    module = _export_module(model, torch).eval()
    example = torch.zeros(1, int(config.windows), int(config.fbank_dim))
    target = target_dir / config.filename

    warnings: list[str] = []
    try:
        torch.onnx.export(
            module,
            example,
            str(target),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["feature"],
            output_names=["embedding"],
            dynamic_axes={
                "feature": {0: "batch_size"},
                "embedding": {0: "batch_size"},
            },
        )
    except Exception as exc:  # noqa: BLE001 - torch raises many export errors
        raise ExportError(f"torch.onnx.export failed: {exc}") from exc

    metadata = {
        "model_type": "eres2net",
        "sample_rate": "16000",
        "normalize": "true",
        "output_dim": str(int(config.embedding_size)),
        "fbank_dim": str(int(config.fbank_dim)),
        "mean_norm": "true",
        "input_frames": str(int(config.windows)),
        "frontend": "kaldi-fbank",
        "version": "dossier-m7",
    }
    if not _write_metadata(target, metadata, warnings):
        warnings.append(
            "onnx is not installed; the graph still has fixed metadata defaults "
            "but the metadata_props were not written"
        )

    _verify(target, int(config.windows), int(config.fbank_dim), metadata, warnings)
    _write_export_metadata(target_dir, target, metadata)

    return VoiceExportResult(
        checkpoint=source,
        onnx=target,
        metadata=metadata,
        metrics=_checkpoint_metrics(source),
        warnings=tuple(warnings),
    )


def _export_module(model: Any, torch: Any) -> Any:
    class VoiceExportModule(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, feature: Any) -> Any:
            embedding = self.inner(feature)
            return torch.nn.functional.normalize(embedding, p=2, dim=1)

    return VoiceExportModule(model)


def _write_metadata(target: Path, metadata: dict[str, str], warnings: list[str]) -> bool:
    try:
        import onnx
    except ImportError:
        return False
    try:
        model = onnx.load(str(target))
        onnx.helper.set_model_props(model, metadata)
        onnx.save(model, str(target))
    except Exception as exc:  # noqa: BLE001 - metadata is best-effort
        warnings.append(f"could not write ONNX metadata ({type(exc).__name__}: {exc})")
        return False
    return True


def _verify(
    target: Path,
    windows: int,
    fbank_dim: int,
    metadata: dict[str, str],
    warnings: list[str],
) -> None:
    try:
        import onnxruntime
    except ImportError:
        warnings.append("onnxruntime is not installed; skipped the load check")
        return
    import numpy as np

    try:
        session = onnxruntime.InferenceSession(
            str(target), providers=["CPUExecutionProvider"]
        )
        output = session.run(
            None,
            {
                session.get_inputs()[0].name: np.zeros(
                    (1, windows, fbank_dim), dtype=np.float32
                )
            },
        )[0]
    except Exception as exc:  # noqa: BLE001 - report a broken export clearly
        raise ExportError(f"the exported ONNX graph does not run: {exc}") from exc
    shape = tuple(int(value) for value in output.shape)
    expected = (1, int(metadata["output_dim"]))
    if shape != expected:
        raise ExportError(f"the exported graph returned {shape}, expected {expected}")


def _write_export_metadata(target_dir: Path, target: Path, metadata: dict[str, str]) -> Path:
    payload = {"artifact": target.name, "metadata": dict(sorted(metadata.items()))}
    path = target_dir / f"{target.stem}.meta.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def _checkpoint_metrics(source: Path) -> dict[str, Any]:
    for candidate in (source.parent / "metrics.json", source.parent.parent / "metrics.json"):
        if candidate.is_file():
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                return payload
    return {}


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
    """Insert or update the ``model`` row for an exported voice artifact."""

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
            VALUES ('voice', %s, %s, %s, %s)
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


__all__ = [
    "DEFAULT_FILENAME",
    "DEFAULT_MODELS_DIR",
    "DEFAULT_WINDOWS",
    "ExportError",
    "VoiceExportResult",
    "database_dsn",
    "export_checkpoint",
    "register_artifact",
]
