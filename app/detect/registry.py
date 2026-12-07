"""Backend registries for face detection, diarization and active-speaker scoring.

Importing this module imports each implementation for its registration side
effect. The implementations keep OpenCV, sherpa-onnx, ONNX Runtime and torch
inside ``__init__``/methods, so importing this module (and therefore
``app.main``) never requires the worker extra.

The imports live in :func:`_load_backends` rather than at the bottom of the
module because the implementations import the registries from here; running the
function after the registries exist breaks the circular import cleanly.
"""

from __future__ import annotations

from app.core.registry import Registry

FACE_DETECTORS: Registry[str, type] = Registry("face detectors")
DIARIZERS: Registry[str, type] = Registry("diarizers")
ASD_BACKENDS: Registry[str, type] = Registry("asd backends")


def _load_backends() -> None:
    import app.detect.asd  # noqa: F401  (register light-asd)
    import app.detect.diarize  # noqa: F401  (register sherpa)
    import app.detect.faces  # noqa: F401  (register yunet)


_load_backends()

__all__ = ["ASD_BACKENDS", "DIARIZERS", "FACE_DETECTORS"]
