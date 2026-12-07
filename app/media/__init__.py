"""Media probing, bundle discovery and storage helpers.

This package is deliberately infrastructure-only: it imports neither the API,
the services, the repositories nor the ORM models. It deals in paths and plain
value objects so the same discovery/hash/store code can be called by an HTTP
request in M2 and by a worker task in M3.
"""

from __future__ import annotations

from app.media.bundle import (
    Bundle,
    BundleError,
    BundlePathError,
    BundleSource,
    discover,
    discover_async,
)
from app.media.probe import AudioInfo, MediaError, ProbeResult, VideoInfo, probe, probe_async

__all__ = [
    "AudioInfo",
    "Bundle",
    "BundleError",
    "BundlePathError",
    "BundleSource",
    "MediaError",
    "ProbeResult",
    "VideoInfo",
    "discover",
    "discover_async",
    "probe",
    "probe_async",
]
