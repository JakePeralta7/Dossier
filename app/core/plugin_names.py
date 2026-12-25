"""Stable catalog and settings identifiers shared by registries/composition.

Kept dependency-free so ``app.config`` and registry modules can share one
settings-field name and catalog id without importing the composition root or
the backend implementations.
"""

from __future__ import annotations

VAD_CATALOG_NAME = "vad-backends"
VAD_SETTINGS_FIELD = "vad_backend"

__all__ = ["VAD_CATALOG_NAME", "VAD_SETTINGS_FIELD"]
