"""Registries for voice and face embedding backends.

Like :mod:`app.detect.registry`, importing this module imports the
implementations for registration. Heavy libraries stay lazy inside each
implementation, so the API image can import the package without ONNX Runtime,
sherpa-onnx or torch installed.
"""

from __future__ import annotations

from app.core.registry import Registry

VOICE_EMBEDDERS: Registry[str, type] = Registry("voice embedders")
FACE_EMBEDDERS: Registry[str, type] = Registry("face embedders")


def _load_backends() -> None:
    import app.embed.face  # noqa: F401  (register arcface)
    import app.embed.voice  # noqa: F401  (register eres2net)


_load_backends()

__all__ = ["FACE_EMBEDDERS", "VOICE_EMBEDDERS"]
