"""Optional ArcFace face-identity embeddings.

InsightFace's pretrained weights are non-commercial, so Dossier ships none and
enables this backend only when ``DOSSIER_FACE_EMBED_MODEL_PATH`` points at an
ONNX artifact. The class is import-time registered like every other backend, but
constructing it without a path raises a clear "not enabled" error; nothing loads
until an operator opts in. The v1 path is seats plus manual mapping.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anyio
import numpy as np

from app.core.registry import register
from app.embed.registry import FACE_EMBEDDERS

FACE_EMBEDDING_DIMENSION = 512
FACE_INPUT_SIZE = (112, 112)


@register(FACE_EMBEDDERS, "arcface")
class ArcFaceEmbedder:
    """Thin ONNX wrapper around an ArcFace recognition model (512-d)."""

    name = "arcface"
    dimension = FACE_EMBEDDING_DIMENSION

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        name: str = "arcface",
    ) -> None:
        self.name = name
        if model_path is None:
            raise RuntimeError(
                "face identity is not enabled; set "
                "DOSSIER_FACE_EMBED_MODEL_PATH to an ArcFace ONNX artifact and "
                "DOSSIER_FACE_EMBED_BACKEND=arcface"
            )
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise RuntimeError(f"ArcFace model file is missing: {self.model_path}")

        try:
            import onnxruntime
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is not installed; install the Dossier worker extra "
                "(`uv sync --extra worker`)"
            ) from exc

        self._session: Any = onnxruntime.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        inputs = self._session.get_inputs()
        if not inputs:
            raise RuntimeError(f"ArcFace model has no inputs: {self.model_path}")
        self._input_name = str(inputs[0].name)
        self._lock = threading.Lock()

    async def embed(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        batch = list(samples)
        if not batch:
            return []
        return await anyio.to_thread.run_sync(self.embed_blocking, batch)

    def embed_blocking(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        """Embed aligned face crops on the calling thread.

        Crops are BGR ``uint8`` arrays, normally 112x112. Alignment (five
        landmarks) is the caller's job; this wrapper only normalises and runs
        the network.
        """

        if not samples:
            return []
        blob = np.stack([_prepare_crop(crop) for crop in samples], axis=0)
        with self._lock:
            outputs = self._session.run(None, {self._input_name: blob})
        if not outputs:
            raise RuntimeError("ArcFace model returned no output")

        embeddings = np.asarray(outputs[0], dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.shape[1] != FACE_EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"ArcFace returned {embeddings.shape[1]} dimensions, expected "
                f"{FACE_EMBEDDING_DIMENSION}"
            )

        vectors: list[list[float]] = []
        for raw in embeddings:
            norm = float(np.linalg.norm(raw))
            if norm == 0.0:
                raise RuntimeError("ArcFace returned a zero vector")
            vectors.append((raw / norm).tolist())
        return vectors


def _prepare_crop(crop: np.ndarray) -> np.ndarray:
    image = np.asarray(crop)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("face crops must be HxW or HxWx3/HxWx4 images")
    if image.shape[:2] != FACE_INPUT_SIZE:
        raise ValueError(
            f"face crops must be {FACE_INPUT_SIZE[0]}x{FACE_INPUT_SIZE[1]}, "
            f"got {image.shape[1]}x{image.shape[0]}"
        )
    # OpenCV crops are BGR; ArcFace/InsightFace expects RGB.
    rgb = image[:, :, 2::-1].astype(np.float32)
    blob = (rgb - 127.5) / 127.5
    return np.ascontiguousarray(blob.transpose(2, 0, 1))


__all__ = ["FACE_EMBEDDING_DIMENSION", "ArcFaceEmbedder"]
