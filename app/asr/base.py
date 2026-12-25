"""Contracts for the local speech-recognition backends.

A :class:`Transcriber` is one loaded model: the ``transcribe`` service hands it
a 16 kHz mono WAV file and receives timestamped text. The concrete backends in
:mod:`app.asr.faster_whisper` and :mod:`app.asr.sherpa` register by name in
:data:`TRANSCRIBERS` and import their runtime libraries inside their
constructor, so importing this package (and therefore ``app.queue.tasks`` in
the API image) needs neither faster-whisper nor sherpa-onnx.

Every failure the backends raise is a :class:`AsrBackendError`: a domain error
whose message describes the problem for the operator and never quotes a host
path, because the queue wrapper copies it into the job row.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.core.exceptions import InvalidOperationError
from app.core.redact import redact_paths
from app.core.registry import Registry, UnknownRegistration

TRANSCRIBERS: Registry[str, type] = Registry("transcribers")


def cuda_requested(device: str) -> bool:
    """Whether a device string explicitly asks for CUDA (``cuda``, ``cuda:0``...)."""

    return device.strip().lower().startswith("cuda")


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    """One recognised stretch of speech. ``start_s``/``end_s`` are seconds in the audio."""

    start_s: float
    end_s: float
    text: str


@dataclass(frozen=True, slots=True)
class Transcript:
    """The result of one run.

    ``language`` is the code the backend detected or was given. It is ``None``
    when the backend cannot tell, which only the sherpa-onnx fallback reports.
    """

    language: str | None
    duration_s: float
    segments: tuple[TranscriptSegment, ...]


@dataclass(frozen=True, slots=True)
class AsrArtifacts:
    """Where the local models live.

    These are host paths. They are opened, never written to an output file, a
    job result or an error message.
    """

    # The faster-whisper snapshot directory the caller selected.
    whisper: Path
    sherpa_encoder: Path
    sherpa_decoder: Path
    sherpa_tokens: Path


class AsrBackendError(InvalidOperationError):
    """A speech-recognition backend is unusable or failed. Never quotes a host path."""


class Transcriber(Protocol):
    """One loaded local model.

    ``name`` is the registry key and ``model`` is the label recorded in
    ``transcript.json``; neither is a path.
    """

    name: str
    model: str

    def transcribe(self, audio: Path, *, language: str | None) -> Transcript:
        """Transcribe ``audio`` (16 kHz mono WAV).

        ``language`` is a Whisper language code, or ``None`` to let the backend
        detect it. Blocking: callers run it on a worker thread.
        """
        ...


def create_transcriber(
    backend: str, artifacts: AsrArtifacts, *, device: str = "cpu"
) -> Transcriber:
    """Load one registered backend. Blocking and expensive: call it on a thread.

    An unknown name is an :class:`InvalidOperationError`. A missing artifact,
    a missing runtime library or a model that cannot be loaded is an
    :class:`AsrBackendError`. None of the messages contains a host path.
    """

    try:
        transcriber_type = TRANSCRIBERS.get(backend)
    except UnknownRegistration:
        names = sorted(key for key, _ in TRANSCRIBERS.items())
        raise InvalidOperationError(
            f"unsupported ASR backend {backend!r}; expected one of {names}"
        ) from None
    # Construction (including the AsrArtifacts bundle + device constructor
    # shape) lives in the composition root's transcriber catalog closure.
    # Resolve dynamically so importing the registry (for settings validation
    # and metadata) never pulls the composition root into lower layers.
    composition = importlib.import_module("app.composition")
    return composition.build_transcriber(backend, transcriber_type, artifacts, device=device)


def failure(action: str, model: str, exc: BaseException, *paths: object) -> str:
    """The message for a backend failure: what happened, never where.

    The original text is kept because it usually names the cause (an unreadable
    model, an unsupported operator), with every host path redacted.
    """

    detail = redact_paths(f"{exc}".strip(), *paths) or "no detail"
    return f"could not {action} the {model} model: {type(exc).__name__}: {detail}"


__all__ = [
    "TRANSCRIBERS",
    "AsrArtifacts",
    "AsrBackendError",
    "Transcript",
    "TranscriptSegment",
    "Transcriber",
    "create_transcriber",
    "cuda_requested",
    "failure",
]
