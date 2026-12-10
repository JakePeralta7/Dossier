"""Local speech-recognition backends.

``faster-whisper`` is the default; ``sherpa`` is the fallback that reuses the
worker's sherpa-onnx install. Like ``app.detect`` and ``app.embed``, importing
this package registers the backends but loads no library and no model: those
stay inside each backend's constructor, so the API image (which installs no
``asr`` extra) can import the task registry.
"""

from __future__ import annotations

from app.asr.base import (
    TRANSCRIBERS,
    AsrArtifacts,
    AsrBackendError,
    Transcriber,
    Transcript,
    TranscriptSegment,
    create_transcriber,
)


def _load_backends() -> None:
    import app.asr.faster_whisper  # noqa: F401  (register faster-whisper)
    import app.asr.sherpa  # noqa: F401  (register sherpa)


_load_backends()

__all__ = [
    "TRANSCRIBERS",
    "AsrArtifacts",
    "AsrBackendError",
    "Transcript",
    "TranscriptSegment",
    "Transcriber",
    "create_transcriber",
]
