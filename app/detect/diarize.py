"""Offline speaker diarization through sherpa-onnx.

The segmentation model (pyannote) and the speaker-embedding model (ERes2Net)
are configured in ``__init__``. sherpa-onnx is imported lazily so importing
this module in the API image is free.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import anyio

from app.core.protocols import SpeakerTurnData
from app.core.registry import register
from app.detect.registry import DIARIZERS
from app.media.audio import DEFAULT_SAMPLE_RATE, decode_audio

DEFAULT_THRESHOLD = 0.5
DEFAULT_MIN_DURATION_ON = 0.3
DEFAULT_MIN_DURATION_OFF = 0.5


@register(DIARIZERS, "sherpa")
class SherpaDiarizer:
    """``Diarizer`` backed by sherpa-onnx's offline speaker diarization API."""

    name = "sherpa"

    def __init__(
        self,
        segmentation_model: Path | str,
        embedding_model: Path | str,
        num_speakers: int | None = None,
        *,
        name: str = "sherpa",
        threshold: float = DEFAULT_THRESHOLD,
        min_duration_on: float = DEFAULT_MIN_DURATION_ON,
        min_duration_off: float = DEFAULT_MIN_DURATION_OFF,
    ) -> None:
        self.name = name
        self.segmentation_model = Path(segmentation_model)
        self.embedding_model = Path(embedding_model)
        if num_speakers is not None and num_speakers < 1:
            raise ValueError("num_speakers must be positive or None")
        self.num_speakers = num_speakers
        self.threshold = float(threshold)
        self.min_duration_on = float(min_duration_on)
        self.min_duration_off = float(min_duration_off)

        for label, path in (
            ("segmentation", self.segmentation_model),
            ("embedding", self.embedding_model),
        ):
            if not path.is_file():
                raise RuntimeError(
                    f"sherpa-onnx {label} model is missing: {path}; run "
                    "`uv run python tools/fetch_models.py`"
                )

        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx is not installed; install the Dossier worker extra "
                "(`uv sync --extra worker`)"
            ) from exc

        self._sherpa_onnx: Any = sherpa_onnx
        self._lock = threading.Lock()
        self._diarizers: dict[int | None, Any] = {}
        self._diarizer_for(num_speakers)

    def _diarizer_for(self, speakers: int | None) -> Any:
        cached = self._diarizers.get(speakers)
        if cached is not None:
            return cached

        sherpa_onnx = self._sherpa_onnx
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(self.segmentation_model)
                )
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(self.embedding_model)
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=-1 if speakers is None else int(speakers),
                threshold=self.threshold,
            ),
            min_duration_on=self.min_duration_on,
            min_duration_off=self.min_duration_off,
        )
        diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
        if int(getattr(diarizer, "sample_rate", DEFAULT_SAMPLE_RATE)) != DEFAULT_SAMPLE_RATE:
            raise RuntimeError(
                "sherpa-onnx diarization expects a different sample rate; "
                "the pipeline decodes at 16 kHz"
            )
        self._diarizers[speakers] = diarizer
        return diarizer

    async def turns(
        self, audio: Path, *, speakers: int | None = None
    ) -> list[SpeakerTurnData]:
        return await anyio.to_thread.run_sync(self.turns_blocking, Path(audio), speakers)

    def turns_blocking(
        self, audio: Path, speakers: int | None = None
    ) -> list[SpeakerTurnData]:
        """Decode and diarize on the calling thread."""

        if speakers is not None and speakers < 1:
            raise ValueError("speakers must be positive or None")
        samples = decode_audio(audio, sample_rate=DEFAULT_SAMPLE_RATE)
        if samples.size == 0:
            return []

        diarizer = self._diarizer_for(speakers if speakers is not None else self.num_speakers)
        with self._lock:
            segments = diarizer.process(samples).sort_by_start_time()

        turns: list[SpeakerTurnData] = []
        for segment in segments:
            start_s = float(segment.start)
            end_s = float(segment.end)
            if end_s <= start_s:
                continue
            turns.append(
                SpeakerTurnData(
                    cluster=f"S{int(segment.speaker)}",
                    start_s=start_s,
                    end_s=end_s,
                )
            )
        return turns


__all__ = ["SherpaDiarizer"]
