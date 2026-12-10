"""sherpa-onnx whisper fallback.

``sherpa-onnx`` is already a worker dependency (diarization and voice
embeddings). Its offline whisper recognizer takes an encoder, a decoder and a
tokens file, and it decodes one stream as one utterance without timestamps, so
this backend segments the audio itself: the energy VAD in :mod:`app.media.audio`
finds the speech runs, a run longer than whisper's 30 s window is cut at its
quietest window, and the pieces are decoded together in one batch.

The recognizer is built for one language, so this backend cannot detect it:
``transcribe`` needs an explicit language code. ``sherpa_onnx`` is imported
inside the constructor; importing this module needs no model and no library.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.asr.base import (
    TRANSCRIBERS,
    AsrArtifacts,
    AsrBackendError,
    Transcript,
    TranscriptSegment,
    failure,
)
from app.core.redact import redact_paths
from app.core.registry import register
from app.media.audio import DEFAULT_SAMPLE_RATE, energy_vad, read_pcm16_wav

# Whisper's encoder window. A longer stream is cut before it is decoded.
MAX_CHUNK_S = 30.0
_CUT_WINDOW_S = 0.03


@register(TRANSCRIBERS, "sherpa")
class SherpaWhisperTranscriber:
    """``Transcriber`` backed by sherpa-onnx's offline whisper recognizer."""

    name = "sherpa"

    def __init__(self, artifacts: AsrArtifacts, *, device: str = "cpu") -> None:
        self._paths = {
            "encoder": Path(artifacts.sherpa_encoder),
            "decoder": Path(artifacts.sherpa_decoder),
            "tokens": Path(artifacts.sherpa_tokens),
        }
        missing = [
            label for label, path in self._paths.items() if not path.is_file()
        ]
        if missing:
            raise AsrBackendError(
                "the sherpa-onnx whisper model is incomplete: "
                f"{', '.join(missing)} missing; see docs/models.md"
            )
        # The directory that holds the three files labels the model; a path
        # never leaves this class.
        self.model = self._paths["encoder"].parent.name or "sherpa-onnx-whisper"
        self._provider = "cuda" if device == "cuda" else "cpu"

        try:
            import sherpa_onnx
        except ImportError as exc:
            raise AsrBackendError(
                "sherpa-onnx is not installed; install the Dossier worker extra "
                "(`uv sync --extra worker`)"
            ) from exc
        self._sherpa_onnx: Any = sherpa_onnx
        self._recognizers: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _recognizer(self, language: str) -> Any:
        """The recognizer for ``language``, built once and reused."""

        cached = self._recognizers.get(language)
        if cached is not None:
            return cached
        try:
            cached = self._sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=str(self._paths["encoder"]),
                decoder=str(self._paths["decoder"]),
                tokens=str(self._paths["tokens"]),
                language=language,
                task="transcribe",
                num_threads=1,
                provider=self._provider,
            )
        except Exception as exc:  # noqa: BLE001 - the runtime raises many types
            raise AsrBackendError(
                failure("load", self.model, exc, *self._paths.values())
            ) from None
        self._recognizers[language] = cached
        return cached

    def transcribe(self, audio: Path, *, language: str | None) -> Transcript:
        if not language:
            raise AsrBackendError(
                "the sherpa-onnx whisper backend cannot detect the language; "
                "set DOSSIER_ASR_LANGUAGE"
            )
        recognizer = self._recognizer(language)
        try:
            sample_rate, samples = read_pcm16_wav(audio)
        except (OSError, ValueError) as exc:
            raise AsrBackendError(
                f"cannot read the extracted audio: {redact_paths(str(exc), audio)}"
            ) from None
        if samples.size == 0:
            return Transcript(language=language, duration_s=0.0, segments=())

        duration_s = samples.size / sample_rate
        pieces = speech_chunks(
            samples, sample_rate=sample_rate, max_chunk_s=MAX_CHUNK_S
        )
        segments: list[TranscriptSegment] = []
        with self._lock:
            streams: list[tuple[float, float, Any]] = []
            for start_s, end_s in pieces:
                stream = recognizer.create_stream()
                stream.accept_waveform(
                    sample_rate,
                    samples[int(start_s * sample_rate) : int(end_s * sample_rate)],
                )
                streams.append((start_s, end_s, stream))
            try:
                recognizer.decode_streams([stream for _, _, stream in streams])
                texts = [
                    str(getattr(stream.result, "text", "") or "").strip()
                    for _, _, stream in streams
                ]
            except Exception as exc:  # noqa: BLE001 - the runtime raises many types
                raise AsrBackendError(
                    failure("transcribe", self.model, exc, audio)
                ) from None
        for (start_s, end_s, _stream), text in zip(streams, texts, strict=True):
            if text:
                segments.append(TranscriptSegment(start_s=start_s, end_s=end_s, text=text))
        return Transcript(
            language=language, duration_s=duration_s, segments=tuple(segments)
        )


def speech_chunks(
    samples: np.ndarray, *, sample_rate: int = DEFAULT_SAMPLE_RATE, max_chunk_s: float = MAX_CHUNK_S
) -> list[tuple[float, float]]:
    """The speech runs to decode, none longer than ``max_chunk_s``.

    A long run is halved at the quietest 30 ms window of its middle third, so
    the cut usually lands in a pause rather than inside a word.
    """

    if max_chunk_s <= 0:
        raise ValueError("max_chunk_s must be positive")
    wave = np.asarray(samples, dtype=np.float32).reshape(-1)
    chunks: list[tuple[float, float]] = []
    for start_s, end_s in energy_vad(wave, sample_rate=sample_rate):
        chunks.extend(_split(wave, sample_rate, start_s, end_s, max_chunk_s))
    return chunks


def _split(
    wave: np.ndarray, sample_rate: int, start_s: float, end_s: float, max_chunk_s: float
) -> list[tuple[float, float]]:
    if end_s - start_s <= max_chunk_s:
        return [(start_s, end_s)]
    window = max(1, round(sample_rate * _CUT_WINDOW_S))
    first = int(start_s * sample_rate)
    last = min(wave.size, int(end_s * sample_rate))
    frames = wave[first:last]
    frames = np.pad(frames, (0, (-frames.size) % window)).reshape(-1, window)
    levels = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    # Index of the first window of the middle third.
    low = levels.size // 3
    quietest = low + int(np.argmin(levels[low : levels.size - low]))
    cut = (first + quietest * window) / sample_rate
    if not start_s < cut < end_s:  # pragma: no cover - a padded tail keeps this rare
        cut = (start_s + end_s) / 2
    return _split(wave, sample_rate, start_s, cut, max_chunk_s) + _split(
        wave, sample_rate, cut, end_s, max_chunk_s
    )


__all__ = ["MAX_CHUNK_S", "SherpaWhisperTranscriber", "speech_chunks"]
