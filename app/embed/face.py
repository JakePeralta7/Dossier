"""Face-identity embeddings: bundled SFace and optional ArcFace.

SFace (OpenCV Zoo, Apache-2.0) is the default backend. It emits 128-d vectors
that are L2-normalised and zero-padded to the 512-d ``face_track.embedding``
column, so the existing cosine matching works unchanged. ArcFace stays
registered but inert unless an operator supplies its non-commercial weights:
constructing it without ``DOSSIER_FACE_EMBED_MODEL_PATH`` raises a clear "not
enabled" error, and nothing loads until then. Alignment (five landmarks) is the
caller's job for both backends; they share the 112x112 input contract.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anyio
import numpy as np

from app.config import SFACE_MODEL_FILENAME
from app.core.registry import register
from app.embed.registry import FACE_EMBEDDERS

FACE_EMBEDDING_DIMENSION = 512
FACE_INPUT_SIZE = (112, 112)
SFACE_OUTPUT_DIMENSION = 128
# Raw (pre-padding) output width per registered face-embed backend. Provenance
# gates compare a track's stored ``embedding_dim`` against this so a same-name
# artifact swap cannot silently mix embedding semantics.
FACE_EMBED_OUTPUT_DIMENSIONS: dict[str, int] = {
    "sface": SFACE_OUTPUT_DIMENSION,
    "arcface": FACE_EMBEDDING_DIMENSION,
}


def _load_session(model_path: Path) -> Any:
    """Open an ONNX Runtime session on CPU, importing the library lazily."""

    try:
        import onnxruntime
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is not installed; install the Dossier worker extra "
            "(`uv sync --extra worker`)"
        ) from exc
    return onnxruntime.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )


@register(FACE_EMBEDDERS, "arcface")
class ArcFaceEmbedder:
    """Thin ONNX wrapper around an ArcFace recognition model (512-d)."""

    name = "arcface"
    dimension = FACE_EMBEDDING_DIMENSION
    # Raw output width before storage; ArcFace is already 512-d.
    output_dimension = FACE_EMBEDDING_DIMENSION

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

        self._session: Any = _load_session(self.model_path)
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
        blob = np.stack([_prepare_arcface_crop(crop) for crop in samples], axis=0)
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


@register(FACE_EMBEDDERS, "sface")
class SFaceEmbedder:
    """ONNX wrapper around OpenCV's SFace recognizer.

    The artifact emits 128-d vectors; ``dimension`` is the 512-d storage width
    because every vector is L2-normalised and zero-padded before it is returned.
    The ONNX graph is batch-1, so crops run one at a time.
    """

    name = "sface"
    dimension = FACE_EMBEDDING_DIMENSION
    # Raw output width before zero-padding to ``dimension``. A 512-d variant
    # artifact replaces this with its true width in ``embed_blocking``.
    output_dimension = SFACE_OUTPUT_DIMENSION

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        name: str = "sface",
    ) -> None:
        self.name = name
        if model_path is None:
            raise RuntimeError(
                "face identity is not enabled; set "
                "DOSSIER_FACE_EMBED_MODEL_PATH to the bundled SFace ONNX "
                f"artifact ({SFACE_MODEL_FILENAME})"
            )
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise RuntimeError(f"SFace model file is missing: {self.model_path}")

        self._session: Any = _load_session(self.model_path)
        inputs = self._session.get_inputs()
        if not inputs:
            raise RuntimeError(f"SFace model has no inputs: {self.model_path}")
        _check_sface_input(inputs[0], self.model_path)
        self._input_name = str(inputs[0].name)
        self._lock = threading.Lock()

    async def embed(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        batch = list(samples)
        if not batch:
            return []
        return await anyio.to_thread.run_sync(self.embed_blocking, batch)

    def embed_blocking(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        """Embed aligned 112x112 BGR crops one at a time."""

        vectors: list[list[float]] = []
        for crop in samples:
            blob = np.ascontiguousarray(
                _prepare_sface_crop(crop)[None], dtype=np.float32
            )
            with self._lock:
                outputs = self._session.run(None, {self._input_name: blob})
            if not outputs:
                raise RuntimeError("SFace model returned no output")
            raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            if raw.size not in (SFACE_OUTPUT_DIMENSION, FACE_EMBEDDING_DIMENSION):
                raise RuntimeError(
                    f"SFace returned {raw.size} dimensions, expected "
                    f"{SFACE_OUTPUT_DIMENSION} (or {FACE_EMBEDDING_DIMENSION})"
                )
            self.output_dimension = int(raw.size)
            if not np.all(np.isfinite(raw)):
                raise RuntimeError("SFace returned a non-finite vector")
            norm = float(np.linalg.norm(raw))
            if norm == 0.0:
                raise RuntimeError("SFace returned a zero vector")
            unit = raw / norm
            if unit.size < FACE_EMBEDDING_DIMENSION:
                unit = np.pad(unit, (0, FACE_EMBEDDING_DIMENSION - unit.size))
            vectors.append(unit.tolist())
        return vectors


def _check_sface_input(spec: Any, model_path: Path) -> None:
    """Reject an artifact whose static channel/height/width is not 3x112x112."""

    shape = getattr(spec, "shape", None)
    if not isinstance(shape, (list, tuple)) or len(shape) != 4:
        return
    tail = shape[1:]
    if all(isinstance(dim, int) for dim in tail) and tuple(tail) != (
        3,
        *FACE_INPUT_SIZE,
    ):
        raise RuntimeError(
            f"SFace model input is {tuple(tail)}, expected (3, 112, 112): "
            f"{model_path}"
        )


def _validated_crop(crop: np.ndarray) -> np.ndarray:
    """Check a face crop is a 112x112 HxW/HxWx3/HxWx4 image."""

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
    return image


def _prepare_arcface_crop(crop: np.ndarray) -> np.ndarray:
    image = _validated_crop(crop)
    # OpenCV crops are BGR; ArcFace/InsightFace expects RGB in [-1, 1].
    rgb = image[:, :, 2::-1].astype(np.float32)
    blob = (rgb - 127.5) / 127.5
    return np.ascontiguousarray(blob.transpose(2, 0, 1))


def _prepare_sface_crop(crop: np.ndarray) -> np.ndarray:
    """SFace preprocessing, verified against ``cv2.FaceRecognizerSF.feature``.

    OpenCV feeds the aligned crop as RGB with no mean subtraction or scaling
    (the network sees 0..255 values) in CHW layout. ArcFace's
    ``(RGB - 127.5) / 127.5`` normalization must not be reused here: it does not
    match the reference output.
    """

    image = _validated_crop(crop)
    rgb = image[:, :, 2::-1].astype(np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


__all__ = [
    "FACE_EMBEDDING_DIMENSION",
    "FACE_EMBED_OUTPUT_DIMENSIONS",
    "ArcFaceEmbedder",
    "SFaceEmbedder",
    "SFACE_OUTPUT_DIMENSION",
]
