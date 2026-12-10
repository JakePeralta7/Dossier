"""faster-whisper backend (the default).

The model is a CTranslate2 snapshot directory: five files pinned by
``tools/fetch_models.py``. It is opened from disk with ``local_files_only=True``,
so there is no model-hub call at run time. ``faster_whisper`` itself is imported
inside the constructor; importing this module in the API image is free.

Transcription is blocking and releases the GIL inside CTranslate2, so the
service runs :meth:`FasterWhisperTranscriber.transcribe` on a worker thread.
"""

from __future__ import annotations

from pathlib import Path

from app.asr.base import (
    TRANSCRIBERS,
    AsrArtifacts,
    AsrBackendError,
    Transcript,
    TranscriptSegment,
    failure,
)
from app.core.registry import register

# The files a complete snapshot holds (the same set tools/fetch_models.py pins).
SNAPSHOT_FILES = (
    "model.bin",
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
)
_BEAM_SIZE = 5


@register(TRANSCRIBERS, "faster-whisper")
class FasterWhisperTranscriber:
    """``Transcriber`` backed by faster-whisper's Whisper implementation."""

    name = "faster-whisper"

    def __init__(self, artifacts: AsrArtifacts, *, device: str = "cpu") -> None:
        self.model_path = Path(artifacts.whisper)
        # The snapshot's directory name labels the model; it is not a path.
        self.model = self.model_path.name
        self.device = device or "cpu"
        # int8 is the portable CPU quantisation; float16 needs a CUDA device.
        # Only an explicit CUDA device qualifies: "auto" on a CPU-only worker
        # would otherwise select float16 and fail at load.
        self.compute_type = (
            "float16" if self.device.startswith("cuda") else "int8"
        )

        missing = [
            name for name in SNAPSHOT_FILES if not (self.model_path / name).is_file()
        ]
        if missing:
            raise AsrBackendError(
                "the faster-whisper model snapshot is incomplete: "
                f"{', '.join(missing)} missing; run "
                "`uv run python tools/fetch_models.py`"
            )
        try:
            import faster_whisper
        except ImportError as exc:
            raise AsrBackendError(
                "faster-whisper is not installed; install the Dossier asr extra "
                "(`uv sync --extra asr`)"
            ) from exc

        try:
            self._model = faster_whisper.WhisperModel(
                str(self.model_path),
                device=self.device,
                compute_type=self.compute_type,
                local_files_only=True,
            )
        except Exception as exc:  # noqa: BLE001 - the runtime raises many types
            # ``from None``: the original message quotes the model path, and the
            # worker logs the exception chain.
            raise AsrBackendError(
                failure("load", self.model, exc, self.model_path)
            ) from None

    def transcribe(self, audio: Path, *, language: str | None) -> Transcript:
        """Transcribe the whole file; faster-whisper segments and timestamps it."""

        try:
            # The VAD gate keeps whisper from inventing text over music and
            # silence, and not conditioning on previous text stops a repetition
            # loop from swallowing the rest of a long episode.
            segments, info = self._model.transcribe(
                str(audio),
                language=language,
                beam_size=_BEAM_SIZE,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            collected = [
                TranscriptSegment(
                    start_s=float(segment.start or 0.0),
                    end_s=float(segment.end or 0.0),
                    text=str(segment.text).strip(),
                )
                for segment in segments
                if str(segment.text).strip()
            ]
            detected = getattr(info, "language", None)
            duration_s = float(getattr(info, "duration", 0.0) or 0.0)
        except Exception as exc:  # noqa: BLE001 - the runtime raises many types
            raise AsrBackendError(
                failure("transcribe", self.model, exc, self.model_path, audio)
            ) from None
        return Transcript(
            language=language or (str(detected) if detected else None),
            duration_s=duration_s,
            segments=tuple(collected),
        )


__all__ = ["SNAPSHOT_FILES", "FasterWhisperTranscriber"]
