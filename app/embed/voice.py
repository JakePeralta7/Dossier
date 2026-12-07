"""ERes2Net speaker embeddings through sherpa-onnx.

The extractor is the same ONNX model Pensieve uses
(``3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx``, 192-d).
sherpa-onnx is imported lazily; blocking inference runs in a worker thread.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anyio
import numpy as np

from app.core.registry import register
from app.embed.registry import VOICE_EMBEDDERS
from app.media.audio import DEFAULT_SAMPLE_RATE, decode_audio_async


@register(VOICE_EMBEDDERS, "eres2net")
class Eres2NetEmbedder:
    """``Embedder`` backed by sherpa-onnx's speaker-embedding extractor."""

    name = "eres2net"

    def __init__(
        self,
        model_path: Path | str,
        *,
        name: str = "eres2net",
        num_threads: int = 1,
    ) -> None:
        self.name = name
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise RuntimeError(
                f"ERes2Net model file is missing: {self.model_path}; run "
                "`uv run python tools/fetch_models.py`"
            )

        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx is not installed; install the Dossier worker extra "
                "(`uv sync --extra worker`)"
            ) from exc

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.model_path),
            num_threads=int(num_threads),
        )
        self._extractor: Any = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        if hasattr(self._extractor, "is_ready") and not self._extractor.is_ready():
            raise RuntimeError(f"ERes2Net model is not ready: {self.model_path}")
        self.dimension = int(self._extractor.dim)
        self._lock = threading.Lock()

    async def embed(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        batch = list(samples)
        if not batch:
            return []
        return await anyio.to_thread.run_sync(self.embed_blocking, batch)

    def embed_blocking(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        """Embed on the calling thread; one unit-norm vector per sample."""

        return [self._embed_one(sample) for sample in samples]

    def _embed_one(self, sample: np.ndarray) -> list[float]:
        waveform = np.asarray(sample, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            raise ValueError("cannot embed an empty audio segment")

        with self._lock:
            stream = self._extractor.create_stream()
            stream.accept_waveform(DEFAULT_SAMPLE_RATE, waveform)
            stream.input_finished()
            vector = np.asarray(self._extractor.compute(stream), dtype=np.float32).reshape(-1)

        if vector.size != self.dimension:
            raise RuntimeError(
                f"ERes2Net returned {vector.size} dimensions, expected {self.dimension}"
            )
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise RuntimeError("ERes2Net returned a zero vector")
        return (vector / norm).tolist()

    async def embed_file(self, path: Path | str) -> list[float]:
        """Decode a media file to 16 kHz mono and embed it."""

        samples = await decode_audio_async(path, sample_rate=DEFAULT_SAMPLE_RATE)
        vectors = await self.embed([samples])
        return vectors[0]


__all__ = ["Eres2NetEmbedder"]
