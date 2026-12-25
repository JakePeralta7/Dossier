"""Voice-activity detection: registered backends (Silero, adaptive energy).

Silero runs through sherpa-onnx, an optional worker dependency, so it is
imported lazily inside :func:`_silero_intervals`. Backends register in
:data:`VAD_BACKENDS` (``silero`` and ``energy``) and are constructed through
the composition-root plugin catalog; settings validation resolves
``vad_backend`` against this registry. This module reads the pure settings
object (:mod:`app.config`) lazily inside the selected backend, so like the
rest of ``app.media`` it never imports the API, services, repositories or
models, and tests replace :func:`silero_available` / :func:`_silero_intervals`
so no model is needed.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from app.core.plugin_names import VAD_SETTINGS_FIELD
from app.core.registry import Registry, register
from app.media.audio import DEFAULT_SAMPLE_RATE, energy_vad

if TYPE_CHECKING:
    from app.config import Settings

logger = logging.getLogger("dossier.vad")


class VadBackend(Protocol):
    """One registered voice-activity detector implementation."""

    name: str

    def speech_intervals(
        self, samples: np.ndarray, *, sample_rate: int = DEFAULT_SAMPLE_RATE
    ) -> list[tuple[float, float]]: ...


def _resolve_settings(config: Settings | None) -> Settings:
    if config is not None:
        return config
    from app.config import settings

    return settings


#: Backend name -> implementation class; populated at import for the two
#: first-party backends below. Tests/plugins may thaw-add fakes.
VAD_BACKENDS: Registry[str, type] = Registry("vad backends")

# Reasons already logged at warning level. A worker without the model falls
# back on every call, so one warning per reason is enough.
_warned: set[str] = set()


def silero_available() -> bool:
    """Whether sherpa-onnx, the Silero VAD runtime, is importable."""

    return importlib.util.find_spec("sherpa_onnx") is not None


def _warn_once(reason: str) -> None:
    if reason in _warned:
        return
    _warned.add(reason)
    logger.warning("falling back to the energy VAD: %s", reason)


def _silero_intervals(
    samples: np.ndarray,
    model_path: Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """Run the Silero VAD ONNX model over 16 kHz mono samples.

    The model is trained at 16 kHz only; another rate is a clear ``ValueError``
    rather than silently resampled audio the caller did not ask for.
    """

    if sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError(
            f"Silero VAD expects {DEFAULT_SAMPLE_RATE} Hz mono audio, got {sample_rate}"
        )
    wave = np.asarray(samples, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        return []

    import sherpa_onnx

    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(model_path)
    config.silero_vad.threshold = 0.5
    config.silero_vad.min_silence_duration = 0.25
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = 20.0
    config.sample_rate = sample_rate
    window = int(getattr(config.silero_vad, "window_size", 512) or 512)
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)

    intervals: list[tuple[float, float]] = []

    def drain() -> None:
        while not vad.empty():
            segment = vad.front
            start_s = float(segment.start) / sample_rate
            end_s = start_s + float(len(segment.samples)) / sample_rate
            if end_s > start_s:
                intervals.append((round(start_s, 3), round(end_s, 3)))
            vad.pop()

    for offset in range(0, wave.size, window):
        vad.accept_waveform(wave[offset : offset + window])
        drain()
    vad.flush()
    drain()
    return intervals


def _energy_intervals(
    samples: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    fixed_db: float | None,
    margin_db: float,
) -> list[tuple[float, float]]:
    return energy_vad(
        samples,
        sample_rate=sample_rate,
        threshold_db=fixed_db,
        margin_db=margin_db,
    )


@register(VAD_BACKENDS, "silero")
class SileroVadBackend:
    """Silero ONNX backend with the historical fail-soft energy fallback.

    ``silero`` uses the model only when ``vad_model_path`` is set and
    sherpa-onnx is importable; otherwise (or when the model fails to load) it
    logs why once and uses the adaptive energy VAD.
    """

    name = "silero"

    def __init__(self, *, config: Settings | None = None) -> None:
        self._config = config

    def speech_intervals(
        self, samples: np.ndarray, *, sample_rate: int = DEFAULT_SAMPLE_RATE
    ) -> list[tuple[float, float]]:
        settings = _resolve_settings(self._config)
        model_path = settings.vad_model_path
        if model_path is None:
            _warn_once("DOSSIER_VAD_MODEL_PATH is not set")
        elif not silero_available():
            _warn_once("sherpa-onnx is not installed")
        else:
            if sample_rate != DEFAULT_SAMPLE_RATE:
                raise ValueError(
                    f"Silero VAD expects {DEFAULT_SAMPLE_RATE} Hz mono audio, got {sample_rate}"
                )
            try:
                return _silero_intervals(samples, model_path, sample_rate=sample_rate)
            except Exception as exc:  # a bad model must not fail diarization
                _warn_once(f"the Silero model could not be loaded ({exc})")
        return _energy_intervals(
            samples,
            sample_rate=sample_rate,
            fixed_db=settings.vad_energy_fixed_db,
            margin_db=settings.vad_energy_margin_db,
        )


@register(VAD_BACKENDS, "energy")
class EnergyVadBackend:
    """Adaptive energy VAD; never loads or probes a Silero model."""

    name = "energy"

    def __init__(self, *, config: Settings | None = None) -> None:
        self._config = config

    def speech_intervals(
        self, samples: np.ndarray, *, sample_rate: int = DEFAULT_SAMPLE_RATE
    ) -> list[tuple[float, float]]:
        settings = _resolve_settings(self._config)
        return _energy_intervals(
            samples,
            sample_rate=sample_rate,
            fixed_db=settings.vad_energy_fixed_db,
            margin_db=settings.vad_energy_margin_db,
        )


def speech_intervals(
    samples: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    config: Settings | None = None,
) -> list[tuple[float, float]]:
    """Return speech intervals with the configured registered VAD backend.

    The backend is selected by ``settings.vad_backend`` (or the injected
    ``config``) and constructed through the composition plugin catalog
    (``create_vad_backend``), so a registry entry added by a test or plugin
    needs no branch edit here.
    """

    composition = importlib.import_module("app.composition")
    backend = composition.create_vad_backend(config=config)
    if hasattr(backend, "speech_intervals"):
        return list(backend.speech_intervals(samples, sample_rate=sample_rate))
    if callable(backend):
        return list(backend(samples, sample_rate=sample_rate))
    raise TypeError(f"VAD backend {backend!r} does not expose speech_intervals")


__all__ = [
    "EnergyVadBackend",
    "SileroVadBackend",
    "VAD_BACKENDS",
    "VAD_SETTINGS_FIELD",
    "VadBackend",
    "silero_available",
    "speech_intervals",
]
